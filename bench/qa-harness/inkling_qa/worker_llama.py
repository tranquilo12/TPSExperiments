"""Isolated llama.cpp (`llama-server`) worker for GGUF baseline arms."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from .arms import ARMS, TARGET_REPO, resolve_first_glob
from .datasets_loader import load_manifest
from .graders import grade_item, strip_thinking


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_tokenizer():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(TARGET_REPO, local_files_only=True)
    except Exception:
        return None


def _encode_prompt_ids(tok, msgs: list[dict[str, str]], reasoning_effort: str) -> list[int]:
    if tok is None:
        return []
    try:
        r = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
    except (TypeError, ValueError):
        r = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if isinstance(r, dict):
        r = r.get("input_ids", [])
    return [int(x) for x in r]


def _load_completed_keys(jsonl_path: Path) -> set[tuple[str, float, int]]:
    done: set[tuple[str, float, int]] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((str(rec["item_id"]), float(rec["temperature"]), int(rec["seed"])))
            except Exception:
                continue
    return done


def run_llama_worker(
    arm_id: str,
    manifest_path: Path,
    out_dir: Path,
    *,
    reasoning_effort: str = "none",
    max_tokens: int = 1024,
    temperatures: list[float] | None = None,
    seeds_t1: list[int] | None = None,
    resume: bool = True,
) -> Path:
    """Spawn `llama-server` for `arm_id`, evaluate manifest items, and tear down cleanly."""
    arm = ARMS[arm_id]
    lkw = arm.loader_kwargs
    bin_path = Path(lkw["gguf_bin"])
    model_path = resolve_first_glob(lkw["gguf_model"])
    if not bin_path.is_file() or not model_path:
        raise FileNotFoundError(f"Missing binary ({bin_path}) or GGUF model ({lkw['gguf_model']})")

    cmd = [
        str(bin_path),
        "-m", str(model_path),
        "--alias", "Inkling-2-Mini",
        "--offline",
        "--no-webui",
        "--host", "127.0.0.1",
    ]
    drafter_pat = lkw.get("gguf_drafter")
    if drafter_pat:
        drafter_path = resolve_first_glob(drafter_pat)
        if not drafter_path:
            raise FileNotFoundError(f"Missing GGUF drafter matching {drafter_pat}")
        cmd.extend(["--model-draft", str(drafter_path)])
    cmd.extend(list(lkw.get("gguf_extra_args") or []))

    port = _free_port()
    cmd.extend(["--port", str(port)])

    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    done_keys = _load_completed_keys(responses_path) if resume else set()
    temps = temperatures if temperatures is not None else [0.0]
    t1_seeds = seeds_t1 if seeds_t1 is not None else [42, 137, 999]
    items = load_manifest(manifest_path)
    tok = _load_tokenizer()

    log_path = out_dir / "llama_server.log"
    t_load0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                        if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.4)
            if not ready:
                raise RuntimeError("llama-server failed to become ready within 180s")
            load_seconds = round(time.perf_counter() - t_load0, 3)

            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            # Warmup once
            _ = _http_post_json(
                url,
                {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": "Say ok."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "seed": 42,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                },
            )

            mode_flag = "a" if (resume and responses_path.is_file()) else "w"
            with responses_path.open(mode_flag, encoding="utf-8") as fout:
                for item in items:
                    msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
                    prompt_ids = _encode_prompt_ids(tok, msgs, reasoning_effort)
                    for temp in temps:
                        run_seeds = [42] if temp <= 0.0 else (t1_seeds if item.get("t1_sample_subset", True) else [])
                        for sd in run_seeds:
                            key = (str(item["item_id"]), float(temp), int(sd))
                            if key in done_keys:
                                continue
                            t0 = time.perf_counter()
                            resp = _http_post_json(
                                url,
                                {
                                    "model": "Inkling-2-Mini",
                                    "messages": msgs,
                                    "max_tokens": max_tokens,
                                    "temperature": float(temp),
                                    "seed": int(sd),
                                    "cache_prompt": False,
                                    "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                                },
                            )
                            wall_s = time.perf_counter() - t0
                            msg = resp["choices"][0]["message"]
                            content = msg.get("content") or ""
                            reasoning_c = msg.get("reasoning_content") or ""
                            raw_text = (
                                f"<think>\n{reasoning_c}\n</think>\n{content}" if reasoning_c else content
                            )
                            ans_text, thk_text = strip_thinking(raw_text)
                            grade = grade_item(item, raw_text)

                            tm = resp.get("timings", {})
                            pred_n = int(tm.get("predicted_n") or 0)
                            pred_ms = float(tm.get("predicted_ms") or 0.0)
                            prompt_ms = float(tm.get("prompt_ms") or 0.0)
                            prompt_n = int(tm.get("prompt_n") or len(prompt_ids))
                            decode_tps = float(tm.get("predicted_per_second") or 0.0) or (
                                pred_n * 1000.0 / max(pred_ms, 1e-6)
                            )
                            draft_n = tm.get("draft_n")
                            draft_acc = tm.get("draft_n_accepted")
                            accept_len = (
                                1.0 + (float(draft_acc) / max(float(draft_n), 1.0))
                                if (draft_n and draft_acc is not None)
                                else 1.0
                            )
                            out_ids = (
                                [int(x) for x in tok.encode(raw_text, add_special_tokens=False)]
                                if tok is not None
                                else []
                            )

                            record = {
                                "arm_id": arm.arm_id,
                                "item_id": item["item_id"],
                                "dataset": item["dataset"],
                                "category": item["category"],
                                "temperature": float(temp),
                                "seed": int(sd),
                                "prompt_tokens": prompt_n,
                                "output_tokens": pred_n or len(out_ids),
                                "prompt_ids": prompt_ids,
                                "token_ids": out_ids,
                                "raw_text": raw_text,
                                "answer_text": ans_text,
                                "thinking_text": thk_text,
                                "decode_tps": round(decode_tps, 3),
                                "e2e_tps": round((pred_n / max(wall_s, 1e-6)), 3),
                                "prefill_s": round(prompt_ms / 1000.0, 4),
                                "decode_s": round(pred_ms / 1000.0, 4),
                                "wall_s": round(wall_s, 4),
                                "mean_accept_len": round(accept_len, 4),
                                "num_rounds": int(tm.get("draft_n") or pred_n),
                                "oracle_exact_ids": False,
                                "grade": grade.to_dict(),
                            }
                            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                            fout.flush()
                            done_keys.add(key)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    meta_info = {
        "arm_id": arm.arm_id,
        "backend": arm.backend,
        "load_seconds": load_seconds,
        "cmd": cmd,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperatures": temps,
        "seeds_t1": t1_seeds,
        "completed_records": len(done_keys),
    }
    (out_dir / "arm_meta.json").write_text(json.dumps(meta_info, indent=2) + "\n", encoding="utf-8")
    return responses_path


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser(description="Isolated llama-server arm QA worker")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperatures", default="0.0")
    ap.add_argument("--seeds", default="42,137,999")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    temps = [float(x) for x in args.temperatures.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    run_llama_worker(
        args.arm,
        args.manifest,
        args.out_dir,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        temperatures=temps,
        seeds_t1=seeds,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
