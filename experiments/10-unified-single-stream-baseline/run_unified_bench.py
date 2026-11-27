"""Unified Apples-to-Apples Single-Stream Benchmark & Visual KL Distribution Capture.

Measures EVERY milestone of the Inkling-2-Mini M3 Max throughput journey on ONE identical anchor:
  - 4 prompts: THROUGHPUT_PROMPTS (short_code, long_code, math_reasoning, chat_prose)
  - Chat template: reasoning_effort="none"
  - Output budget: 256 tokens
  - T = 0.0: 2 warmed passes (median/mean decode tok/s, ms/round, acceptance length)
  - T = 1.0: 3 fixed seeds [42, 137, 999] (mean/std decode tok/s, ms/round, acceptance length)

Also captures real teacher-forced token probability distributions on PPL_TEXTS["systems_prose"]
comparing Stock bf16 vs Naive 8-bit (target_bits=8) vs Cand C + k_proj 8-bit vs Shipped Cand C
(qvgo8, k_proj bf16) vs Cand B (head8) for the visual KL divergence figure.
"""
from __future__ import annotations

import os

# CRITICAL: Load pure untouched bf16 weights before installing any scoped Turbo / precision patches.
os.environ["MLX_DSPARK_INKLING_TURBO"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import contextlib
import gc
import json
import math
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

TPS_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TPS_ROOT / "bench" / "inkling-bench"))
sys.path.insert(0, str(TPS_ROOT / "bench" / "inkling-bench" / "scripts"))

from inkling_bench.tasks import PPL_TEXTS, THROUGHPUT_PROMPTS

LLAMA_B12629_BIN = Path.home() / ".local/share/llama.cpp/b12629/llama-server"
GGUF_MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--AtomicChat--Inkling-2-Mini-Uncensored-GGUF"
    / "snapshots/8da1bfa3bfd1a7c5f2533f4b758f2400047d980c"
    / "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"
)
EXP07_PATH = TPS_ROOT / "experiments/07-unsloth-b12649-comparison/runs/unsloth_b12649_m3max.json"
PROMPT_NAMES = ("short_code", "long_code", "math_reasoning", "chat_prose")
SEEDS_T1 = (42, 137, 999)


def sys_telemetry() -> dict[str, Any]:
    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""

    la1, la5, la15 = os.getloadavg()
    batt_lines = _cmd(["pmset", "-g", "batt"]).splitlines()
    mem_free = ""
    for line in _cmd(["memory_pressure", "-Q"]).splitlines():
        if "free percentage" in line.lower():
            mem_free = line.strip()
            break
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "loadavg_1m": round(la1, 2),
        "loadavg_5m": round(la5, 2),
        "loadavg_15m": round(la15, 2),
        "swap": _cmd(["sysctl", "-n", "vm.swapusage"]),
        "power": batt_lines[0].strip() if batt_lines else "",
        "memory_pressure": mem_free,
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_llama_b12629_ngram(max_tokens: int = 256, trials_t0: int = 2) -> dict[str, Any]:
    """Run Unsloth Desktop's exact llama.cpp b12629 AD-Q4_K + ngram-mod baseline."""
    if not LLAMA_B12629_BIN.is_file() or not GGUF_MODEL_PATH.is_file():
        return {"skipped": True, "reason": "b12629 binary or GGUF weights missing"}

    port = _free_port()
    cmd = [
        str(LLAMA_B12629_BIN),
        "-m", str(GGUF_MODEL_PATH),
        "--alias", "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        "--offline", "--no-webui",
        "--parallel", "4",
        "--flash-attn", "on",
        "--no-context-shift",
        "-c", "65536",
        "--kv-unified",
        "--jinja",
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q4_0",
        "--n-gpu-layers", "all",
        "--no-mmproj-auto",
        "--spec-type", "ngram-mod",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"\n=== [1/3] Running llama.cpp b12629 (AD-Q4_K + ngram-mod) on port {port} ===", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t_start = time.time()
        ready = False
        while time.time() - t_start < 120.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.4)
        if not ready:
            raise RuntimeError("llama-server b12629 failed to start within 120s")

        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        # Warmup
        _ = _http_post_json(url, {
            "model": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
            "messages": [{"role": "user", "content": THROUGHPUT_PROMPTS["chat_prose"]}],
            "max_tokens": 32,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": False,
            "chat_template_kwargs": {"reasoning_effort": "none"},
        })

        def _query(prompt_text: str, temp: float, seed: int) -> dict[str, Any]:
            t0 = time.perf_counter()
            resp = _http_post_json(url, {
                "model": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_tokens,
                "temperature": temp,
                "seed": seed,
                "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_effort": "none"},
            })
            wall_s = time.perf_counter() - t0
            tm = resp.get("timings", {})
            pred_n = int(tm.get("predicted_n", 0))
            pred_ms = float(tm.get("predicted_ms", 0.0))
            prompt_ms = float(tm.get("prompt_ms", 0.0))
            tps = float(tm.get("predicted_per_second", 0.0)) or (
                pred_n * 1000.0 / max(pred_ms, 1e-6)
            )
            draft_n = tm.get("draft_n")
            draft_acc = tm.get("draft_n_accepted")
            return {
                "seed": seed,
                "tps": round(tps, 2),
                "prompt_n": int(tm.get("prompt_n", 0)),
                "tokens": pred_n,
                "prompt_s": round(prompt_ms / 1000.0, 3),
                "decode_s": round(pred_ms / 1000.0, 3),
                "wall_s": round(wall_s, 3),
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
            }

        out_t0: dict[str, Any] = {}
        for p in PROMPT_NAMES:
            runs = [_query(THROUGHPUT_PROMPTS[p], 0.0, 42) for _ in range(trials_t0)]
            out_t0[p] = {
                "tps": round(statistics.mean(r["tps"] for r in runs), 2),
                "tps_median": round(statistics.median(r["tps"] for r in runs), 2),
                "prompt_n": runs[0]["prompt_n"],
                "prompt_s": round(statistics.mean(r["prompt_s"] for r in runs), 3),
                "runs": runs,
            }
        out_t0["mean_tps"] = round(statistics.mean(out_t0[p]["tps"] for p in PROMPT_NAMES), 2)
        print(
            f"  [b12629 ngram T=0] MEAN={out_t0['mean_tps']:5.2f} | "
            + " | ".join(f"{p[:4]}={out_t0[p]['tps']:5.2f}" for p in PROMPT_NAMES),
            flush=True,
        )

        out_t1: dict[str, Any] = {}
        for p in PROMPT_NAMES:
            runs = [_query(THROUGHPUT_PROMPTS[p], 1.0, sd) for sd in SEEDS_T1]
            out_t1[p] = {
                "tps": round(statistics.mean(r["tps"] for r in runs), 2),
                "tps_std": round(statistics.stdev(r["tps"] for r in runs), 2),
                "prompt_n": runs[0]["prompt_n"],
                "prompt_s": round(statistics.mean(r["prompt_s"] for r in runs), 3),
                "runs": runs,
            }
        out_t1["mean_tps"] = round(statistics.mean(out_t1[p]["tps"] for p in PROMPT_NAMES), 2)
        print(
            f"  [b12629 ngram T=1] MEAN={out_t1['mean_tps']:5.2f} | "
            + " | ".join(f"{p[:4]}={out_t1[p]['tps']:5.2f}" for p in PROMPT_NAMES),
            flush=True,
        )
        return {
            "label": "Unsloth Desktop (llama.cpp b12629, AD-Q4_K, ngram-mod)",
            "binary": str(LLAMA_B12629_BIN),
            "model": GGUF_MODEL_PATH.name,
            "t0": out_t0,
            "t1": out_t1,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        time.sleep(1.5)


def extract_exp07_b12649() -> dict[str, Any]:
    """Pull exact quiet-host Exp 07 b12649 measurements (same 4 prompts, 256 tok, reasoning=none)."""
    if not EXP07_PATH.is_file():
        return {}
    raw = json.loads(EXP07_PATH.read_text(encoding="utf-8"))
    out = {}
    for mode_key, label in (
        ("b12649_dspark_off", "Unsloth llama.cpp b12649 (AD-Q4_K, no drafter)"),
        ("b12649_dspark_on", "Unsloth llama.cpp b12649 (AD-Q4_K + DSpark n_max=2)"),
    ):
        ib = raw.get("modes", {}).get(mode_key, {}).get("inkling_bench")
        if not ib:
            continue
        entry = {"label": label, "source": str(EXP07_PATH.relative_to(TPS_ROOT)), "t0": {}, "t1": {}}
        for tk in ("t0", "t1"):
            td = ib[tk]
            for p in PROMPT_NAMES:
                entry[tk][p] = {
                    "tps": td[p]["decode_tps_mean"],
                    "tps_median": td[p]["decode_tps_median"],
                    "accept": td[p].get("mean_accept_len_mean"),
                    "prompt_n": td[p]["prompt_n"],
                    "prompt_s": td[p]["prompt_s_median"],
                }
            entry[tk]["mean_tps"] = td["mean_of_means_tps"]
            entry[tk]["mean_of_medians_tps"] = td["mean_of_medians_tps"]
            entry[tk]["mean_accept"] = td.get("mean_accept_len")
        out[mode_key] = entry
    return out


def _np_log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True))


def _kl_profile(ref_np: np.ndarray, cand_np: np.ndarray, next_ids: list[int]) -> dict[str, Any]:
    """Compute per-position KL(P_ref || P_cand), top-1 flips, and margins on CPU float32."""
    L = ref_np.shape[0]
    ref_lp = _np_log_softmax(ref_np)
    cand_lp = _np_log_softmax(cand_np)
    ref_p = np.exp(ref_lp)
    kl = np.maximum(np.sum(ref_p * (ref_lp - cand_lp), axis=-1), 0.0)

    ref_t1 = np.argmax(ref_np, axis=-1)
    cand_t1 = np.argmax(cand_np, axis=-1)
    idx = np.arange(L)
    margins = np.where(ref_t1 != cand_t1, ref_np[idx, ref_t1] - ref_np[idx, cand_t1], 0.0)

    nxt = np.asarray(next_ids[:L], dtype=np.int64)
    ref_nll = float(np.mean(-ref_lp[idx, nxt]))
    cand_nll = float(np.mean(-cand_lp[idx, nxt]))
    rel_ppl_pct = (math.exp(cand_nll - ref_nll) - 1.0) * 100.0

    flips = [
        {
            "pos": int(i),
            "ref_id": int(ref_t1[i]),
            "cand_id": int(cand_t1[i]),
            "margin": round(float(margins[i]), 5),
            "kl": round(float(kl[i]), 6),
        }
        for i in range(L)
        if ref_t1[i] != cand_t1[i]
    ]
    return {
        "positions": L,
        "kl_mean": round(float(np.mean(kl)), 7),
        "kl_max": round(float(np.max(kl)), 6),
        "kl_max_pos": int(np.argmax(kl)),
        "max_margin": round(float(np.max(margins)), 5),
        "max_margin_pos": int(np.argmax(margins)),
        "rel_ppl_delta_pct": round(rel_ppl_pct, 4),
        "top1_mismatches": len(flips),
        "large_margin_mismatches": sum(1 for f in flips if f["margin"] > 0.5),
        "flips": flips,
        "kl_per_pos": [round(float(v), 6) for v in kl],
    }


def _topk_dist_at(logits_row: np.ndarray, token_ids: list[int], tok) -> list[dict[str, Any]]:
    lp = _np_log_softmax(logits_row)
    probs = np.exp(lp)
    out = []
    for tid in token_ids:
        out.append({
            "id": int(tid),
            "text": tok.decode([int(tid)]),
            "prob": round(float(probs[tid]), 6),
            "logit": round(float(logits_row[tid]), 4),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=TPS_ROOT
        / "experiments/10-unified-single-stream-baseline/runs/unified_m3max.json",
    )
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--trials-t0", type=int, default=2)
    ap.add_argument("--skip-llama", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": "Apple M3 Max (16-core CPU, 40-core GPU, 128 GB unified memory)",
        "protocol": {
            "prompts": list(PROMPT_NAMES),
            "reasoning_effort": "none",
            "max_new_tokens": args.max_tokens,
            "trials_t0": args.trials_t0,
            "seeds_t1": list(SEEDS_T1),
        },
        "telemetry_start": sys_telemetry(),
        "arms": {},
        "reference_b12649": extract_exp07_b12649(),
        "kl_visual": {},
    }

    # 1. Unsloth Desktop llama.cpp b12629 baseline
    if not args.skip_llama:
        report["arms"]["llama_b12629_ngram"] = run_llama_b12629_ngram(
            max_tokens=args.max_tokens, trials_t0=args.trials_t0
        )

    # 2. Load MLX stack with pure released bf16 weights (TURBO=0 already set above!)
    print("\n=== [2/3] Loading Pure Released bf16 Inkling-2-Mini + DSpark + DFlash 2 ===", flush=True)
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_dspark import inkling_fused as F
    from mlx_dspark.generate import (
        dflash_generate,
        encode_messages,
        greedy_generate,
        speculative_generate,
    )
    from mlx_dspark.load import load_drafter
    from inkling_bench import turbo_kernels as TK
    from inkling_bench.cli import DFLASH2_DEFAULT, MODEL_DEFAULT, _load_stack
    from inkling_bench.quality import _teacher_force_logits
    from inkling_bench.tree_sampling import dflash_generate_sampled_tree
    from run_turbo_gates import precision_scope

    _, target, tok, dflash_drafter, _, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 0)
    dspark_drafter, _ = load_drafter(MODEL_DEFAULT)
    lm = target.model.language_model

    prompts = {
        p: encode_messages(tok, [{"role": "user", "content": THROUGHPUT_PROMPTS[p]}], reasoning_effort="none")
        for p in PROMPT_NAMES
    }
    report["protocol"]["prompt_token_counts"] = {p: len(prompts[p]) for p in PROMPT_NAMES}
    print("  Prompt token counts:", report["protocol"]["prompt_token_counts"], flush=True)

    def _run_arm(
        arm_id: str,
        label: str,
        gen_fn_t0,
        gen_fn_t1,
        *,
        ctx_factory=contextlib.nullcontext,
        t0_trials: int | None = None,
    ) -> dict[str, Any]:
        trials = args.trials_t0 if t0_trials is None else t0_trials
        out_t0: dict[str, Any] = {}
        out_t1: dict[str, Any] = {}
        mx.clear_cache()
        time.sleep(1.5)
        with ctx_factory():
            # Warmup once on short_code
            _ = gen_fn_t0(prompts["chat_prose"], 16)
            mx.clear_cache()

            for p in PROMPT_NAMES:
                runs = []
                for _ in range(trials):
                    mx.clear_cache()
                    r = gen_fn_t0(prompts[p], args.max_tokens)
                    runs.append({
                        "tps": round(r.decode_tokens_per_sec, 2),
                        "e2e_tps": round(r.tokens_per_sec, 2),
                        "accept": round(r.mean_accept_len, 3),
                        "ms_per_round": round(1000.0 * r.decode_seconds / max(r.num_rounds, 1), 2),
                        "rounds": r.num_rounds,
                        "target_forwards": r.target_forwards,
                        "tokens": r.num_tokens,
                        "prefill_s": round(r.prefill_seconds, 3),
                        "decode_s": round(r.decode_seconds, 3),
                        "tree_rounds": r.tree_rounds,
                    })
                out_t0[p] = {
                    "tps": round(statistics.mean(x["tps"] for x in runs), 2),
                    "accept": round(statistics.mean(x["accept"] for x in runs), 3),
                    "ms_per_round": round(statistics.mean(x["ms_per_round"] for x in runs), 2),
                    "rounds": round(statistics.mean(x["rounds"] for x in runs), 1),
                    "prefill_s": round(statistics.mean(x["prefill_s"] for x in runs), 3),
                    "runs": runs,
                }
            out_t0["mean_tps"] = round(statistics.mean(out_t0[p]["tps"] for p in PROMPT_NAMES), 2)
            out_t0["mean_accept"] = round(statistics.mean(out_t0[p]["accept"] for p in PROMPT_NAMES), 3)
            out_t0["mean_ms_per_round"] = round(
                statistics.mean(out_t0[p]["ms_per_round"] for p in PROMPT_NAMES), 2
            )
            print(
                f"  [{arm_id:24s} T=0] MEAN={out_t0['mean_tps']:6.2f} "
                f"(acc={out_t0['mean_accept']:.2f}, {out_t0['mean_ms_per_round']:.1f}ms) | "
                + " | ".join(f"{p[:4]}={out_t0[p]['tps']:5.1f}" for p in PROMPT_NAMES),
                flush=True,
            )

            # Warmup T=1 once
            _ = gen_fn_t1(prompts["chat_prose"], 16, 42)
            mx.clear_cache()

            for p in PROMPT_NAMES:
                runs = []
                for sd in SEEDS_T1:
                    mx.clear_cache()
                    r = gen_fn_t1(prompts[p], args.max_tokens, sd)
                    runs.append({
                        "seed": sd,
                        "tps": round(r.decode_tokens_per_sec, 2),
                        "e2e_tps": round(r.tokens_per_sec, 2),
                        "accept": round(r.mean_accept_len, 3),
                        "ms_per_round": round(1000.0 * r.decode_seconds / max(r.num_rounds, 1), 2),
                        "rounds": r.num_rounds,
                        "target_forwards": r.target_forwards,
                        "tokens": r.num_tokens,
                        "prefill_s": round(r.prefill_seconds, 3),
                        "decode_s": round(r.decode_seconds, 3),
                        "tree_rounds": r.tree_rounds,
                    })
                out_t1[p] = {
                    "tps": round(statistics.mean(x["tps"] for x in runs), 2),
                    "tps_std": round(statistics.stdev(x["tps"] for x in runs), 2),
                    "accept": round(statistics.mean(x["accept"] for x in runs), 3),
                    "ms_per_round": round(statistics.mean(x["ms_per_round"] for x in runs), 2),
                    "rounds": round(statistics.mean(x["rounds"] for x in runs), 1),
                    "prefill_s": round(statistics.mean(x["prefill_s"] for x in runs), 3),
                    "runs": runs,
                }
            out_t1["mean_tps"] = round(statistics.mean(out_t1[p]["tps"] for p in PROMPT_NAMES), 2)
            out_t1["mean_accept"] = round(statistics.mean(out_t1[p]["accept"] for p in PROMPT_NAMES), 3)
            out_t1["mean_ms_per_round"] = round(
                statistics.mean(out_t1[p]["ms_per_round"] for p in PROMPT_NAMES), 2
            )
            print(
                f"  [{arm_id:24s} T=1] MEAN={out_t1['mean_tps']:6.2f} "
                f"(acc={out_t1['mean_accept']:.2f}, {out_t1['mean_ms_per_round']:.1f}ms) | "
                + " | ".join(f"{p[:4]}={out_t1[p]['tps']:5.1f}" for p in PROMPT_NAMES),
                flush=True,
            )

        mx.clear_cache()
        return {"label": label, "t0": out_t0, "t1": out_t1}

    # --- 2a. Stock MLX (no drafter) ---
    report["arms"]["stock_mlx_no_draft"] = _run_arm(
        "stock_mlx_no_draft",
        "Stock mlx-vlm (bf16, no fused kernels, no drafter)",
        lambda pids, mt: greedy_generate(target, tok, prompt_ids=pids, max_new_tokens=mt, temperature=0.0),
        lambda pids, mt, sd: greedy_generate(target, tok, prompt_ids=pids, max_new_tokens=mt, temperature=1.0, seed=sd),
        ctx_factory=lambda: F.stock(lm),
    )

    # --- 2b. Stock MLX + DSpark (isolates drafter-only gain) ---
    report["arms"]["stock_mlx_dspark"] = _run_arm(
        "stock_mlx_dspark",
        "Stock mlx-vlm (bf16, no fused kernels) + DSpark (cap=5)",
        lambda pids, mt: speculative_generate(
            target, tok, dspark_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=5, lookup_drafts=False, tree=None, temperature=0.0,
        ),
        lambda pids, mt, sd: speculative_generate(
            target, tok, dspark_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=5, lookup_drafts=False, tree=None, temperature=1.0, seed=sd,
        ),
        ctx_factory=lambda: F.stock(lm),
    )

    # --- 2c. Fused Metal (no drafter, isolates Metal-only gain) ---
    F.set_packed(lm, True, min_keys=1024)
    report["arms"]["fused_metal_no_draft"] = _run_arm(
        "fused_metal_no_draft",
        "mlx-dspark Fused Metal kernels (bf16, no drafter)",
        lambda pids, mt: greedy_generate(target, tok, prompt_ids=pids, max_new_tokens=mt, temperature=0.0),
        lambda pids, mt, sd: greedy_generate(target, tok, prompt_ids=pids, max_new_tokens=mt, temperature=1.0, seed=sd),
    )

    # --- 2d. Fused Metal + DSpark ---
    report["arms"]["fused_metal_dspark"] = _run_arm(
        "fused_metal_dspark",
        "mlx-dspark Fused Metal kernels (bf16) + DSpark (cap=5)",
        lambda pids, mt: speculative_generate(
            target, tok, dspark_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=5, lookup_drafts=False, tree=None, temperature=0.0,
        ),
        lambda pids, mt, sd: speculative_generate(
            target, tok, dspark_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=5, lookup_drafts=False, tree=None, temperature=1.0, seed=sd,
        ),
    )
    del dspark_drafter
    mx.clear_cache()

    # --- 2e. Fused Metal + DFlash 2 (bf16 baseline before Turbo) ---
    F.set_packed(lm, True, min_keys=1024)
    report["arms"]["fused_metal_dflash2"] = _run_arm(
        "fused_metal_dflash2",
        "mlx-dspark Fused Metal kernels (bf16) + DFlash 2 (cap=7, chain)",
        lambda pids, mt: dflash_generate(
            target, tok, dflash_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=7, tree=0, temperature=0.0,
        ),
        lambda pids, mt, sd: dflash_generate(
            target, tok, dflash_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=7, temperature=1.0, seed=sd,
        ),
    )

    # Helper context manager combining precision_scope + TK.turbo_scope
    @contextlib.contextmanager
    def _turbo_cand(pmode: str):
        F.set_packed(lm, True, min_keys=64)
        with precision_scope(lm, pmode):
            with TK.turbo_scope(
                target, dflash_drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True
            ):
                yield

    def _dflash_t0(pids, mt):
        return dflash_generate(
            target, tok, dflash_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=7, tree=0, temperature=0.0,
        )

    def _dflash_t1_chain(pids, mt, sd):
        return dflash_generate(
            target, tok, dflash_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=7, temperature=1.0, seed=sd,
        )

    def _dflash_t1_tree(pids, mt, sd):
        return dflash_generate_sampled_tree(
            target, tok, dflash_drafter, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=7, n_tree_nodes=7, max_branch=3,
            branch_alpha=0.72, proposal_temp_scale=0.85,
            temperature=1.0, seed=sd,
        )

    # --- 2f. Candidate A: bf16 + Turbo (both chain and tree at T=1) ---
    cand_a = _run_arm(
        "turbo_cand_a_bf16",
        "Candidate A: Untouched bf16 + Turbo L2-MegaMoE + DFlash 2 (T=1 GPU Sampled Tree)",
        _dflash_t0,
        _dflash_t1_tree,
        ctx_factory=lambda: _turbo_cand("bf16"),
    )
    # Also measure Candidate A chain at T=1 so tree vs chain gain decomposes cleanly on same host!
    with _turbo_cand("bf16"):
        t1_chain = {}
        for p in PROMPT_NAMES:
            runs = []
            for sd in SEEDS_T1:
                mx.clear_cache()
                r = _dflash_t1_chain(prompts[p], args.max_tokens, sd)
                runs.append({
                    "seed": sd,
                    "tps": round(r.decode_tokens_per_sec, 2),
                    "accept": round(r.mean_accept_len, 3),
                    "ms_per_round": round(1000.0 * r.decode_seconds / max(r.num_rounds, 1), 2),
                    "rounds": r.num_rounds,
                })
            t1_chain[p] = {
                "tps": round(statistics.mean(x["tps"] for x in runs), 2),
                "accept": round(statistics.mean(x["accept"] for x in runs), 3),
                "ms_per_round": round(statistics.mean(x["ms_per_round"] for x in runs), 2),
                "runs": runs,
            }
        t1_chain["mean_tps"] = round(statistics.mean(t1_chain[p]["tps"] for p in PROMPT_NAMES), 2)
        t1_chain["mean_accept"] = round(statistics.mean(t1_chain[p]["accept"] for p in PROMPT_NAMES), 3)
        t1_chain["mean_ms_per_round"] = round(
            statistics.mean(t1_chain[p]["ms_per_round"] for p in PROMPT_NAMES), 2
        )
        cand_a["t1_chain"] = t1_chain
        print(
            f"  [{'turbo_cand_a_bf16_chain':24s} T=1] MEAN={t1_chain['mean_tps']:6.2f} "
            f"(acc={t1_chain['mean_accept']:.2f}, {t1_chain['mean_ms_per_round']:.1f}ms)",
            flush=True,
        )
    report["arms"]["turbo_cand_a_bf16"] = cand_a

    # --- 2g. Candidate B: head8 gs64 + Turbo ---
    report["arms"]["turbo_cand_b_head8"] = _run_arm(
        "turbo_cand_b_head8",
        "Candidate B: head8 (gs64, fp32 scales) + Turbo L2-MegaMoE + DFlash 2",
        _dflash_t0,
        _dflash_t1_tree,
        ctx_factory=lambda: _turbo_cand("head_only"),
    )

    # --- 2h. Candidate C (SHIPPED): head8 gs64 + qvgo8 gs32 (k_proj bf16) + Turbo ---
    report["arms"]["turbo_cand_c_qvgo8"] = _run_arm(
        "turbo_cand_c_qvgo8",
        "Candidate C (Shipped): head8 + qvgo8 (k_proj bf16) + Turbo L2-MegaMoE + DFlash 2",
        _dflash_t0,
        _dflash_t1_tree,
        ctx_factory=lambda: _turbo_cand("head_qvgo"),
    )

    # --- 2i. Real Token Probability Distributions for Figure 3 (systems_prose, M=1) ---
    print("\n=== Capturing Visual KL Divergence Distributions (systems_prose, M=1) ===", flush=True)
    tok_raw = getattr(tok, "tokenizer", tok)
    sp_ids = tok_raw.encode(PPL_TEXTS["systems_prose"])[:128]
    with F.stock(lm):
        ref_logits_np = np.array(_teacher_force_logits(target, sp_ids, width=1), dtype=np.float32)

    with _turbo_cand("head_only"):
        cand_b_np = np.array(_teacher_force_logits(target, sp_ids, width=1), dtype=np.float32)

    with _turbo_cand("head_qvgo"):
        cand_c_np = np.array(_teacher_force_logits(target, sp_ids, width=1), dtype=np.float32)

    # Now test Candidate C + quantizing k_proj to 8-bit gs32 as well!
    with precision_scope(lm, "head_qvgo"):
        saved_k = []
        try:
            for layer in lm.model.layers:
                attn = layer.self_attn
                orig_k = attn.k_proj
                saved_k.append((attn, orig_k))
                qk = nn.QuantizedLinear.from_linear(orig_k, group_size=32, bits=8)
                mx.eval(qk.parameters())
                attn.k_proj = qk
            with TK.turbo_scope(
                target, dflash_drafter, mega_moe=True, mega_internal_router=False, fuse_qrsg=True
            ):
                cand_ck_np = np.array(_teacher_force_logits(target, sp_ids, width=1), dtype=np.float32)
        finally:
            for attn, orig_k in saved_k:
                attn.k_proj = orig_k
            mx.clear_cache()

    # Free bf16 target & drafter BEFORE loading target_bits=8 so unified memory stays clean!
    del target, dflash_drafter, lm
    gc.collect()
    mx.clear_cache()

    # 3. Naive 8-bit target (target_bits=8) + DFlash 2 (cap=3) + KL capture
    print("\n=== [3/3] Loading Naive 8-bit Target (target_bits=8) + DFlash 2 ===", flush=True)
    _, target8, tok8, dflash8, cap8, _ = _load_stack(MODEL_DEFAULT, "dflash", DFLASH2_DEFAULT, 8)
    eff_cap8 = cap8 or 3
    print(f"  Naive tb8 calibrated cap={eff_cap8}", flush=True)
    report["arms"]["naive_tb8_dflash2"] = _run_arm(
        "naive_tb8_dflash2",
        f"Naive 8-bit Target (target_bits=8, all layers) + DFlash 2 (cap={eff_cap8})",
        lambda pids, mt: dflash_generate(
            target8, tok8, dflash8, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=eff_cap8, tree=0, temperature=0.0,
        ),
        lambda pids, mt, sd: dflash_generate(
            target8, tok8, dflash8, prompt_ids=pids, max_new_tokens=mt,
            max_draft_tokens=eff_cap8, temperature=1.0, seed=sd,
        ),
    )
    naive_tb8_np = np.array(_teacher_force_logits(target8, sp_ids, width=1), dtype=np.float32)

    del target8, dflash8
    gc.collect()
    mx.clear_cache()

    # Analyze & record KL profiles and spotlight token positions!
    next_ids = sp_ids[1:]
    prof_tb8 = _kl_profile(ref_logits_np, naive_tb8_np, next_ids)
    prof_ck = _kl_profile(ref_logits_np, cand_ck_np, next_ids)
    prof_c = _kl_profile(ref_logits_np, cand_c_np, next_ids)
    prof_b = _kl_profile(ref_logits_np, cand_b_np, next_ids)

    spotlight_positions = sorted({
        prof_tb8["max_margin_pos"],
        prof_tb8["kl_max_pos"],
        prof_ck["max_margin_pos"],
        prof_ck["kl_max_pos"],
    })
    spotlights = []
    for pos in spotlight_positions:
        # Union of top-6 tokens from ref and naive_tb8 and cand_ck, ranked by ref prob
        top_ref = np.argsort(-ref_logits_np[pos])[:6].tolist()
        top_tb8 = np.argsort(-naive_tb8_np[pos])[:4].tolist()
        top_ck = np.argsort(-cand_ck_np[pos])[:4].tolist()
        union_ids = list(dict.fromkeys(top_ref + top_tb8 + top_ck))[:8]
        spotlights.append({
            "pos": int(pos),
            "prefix_text": tok_raw.decode(sp_ids[max(0, pos - 12) : pos + 1]),
            "actual_next_id": int(next_ids[pos]),
            "actual_next_text": tok_raw.decode([int(next_ids[pos])]),
            "kl": {
                "naive_tb8": prof_tb8["kl_per_pos"][pos],
                "cand_c_plus_kproj8": prof_ck["kl_per_pos"][pos],
                "cand_c_qvgo8": prof_c["kl_per_pos"][pos],
                "cand_b_head8": prof_b["kl_per_pos"][pos],
            },
            "distributions": {
                "stock_bf16": _topk_dist_at(ref_logits_np[pos], union_ids, tok_raw),
                "naive_tb8": _topk_dist_at(naive_tb8_np[pos], union_ids, tok_raw),
                "cand_c_plus_kproj8": _topk_dist_at(cand_ck_np[pos], union_ids, tok_raw),
                "cand_c_qvgo8": _topk_dist_at(cand_c_np[pos], union_ids, tok_raw),
                "cand_b_head8": _topk_dist_at(cand_b_np[pos], union_ids, tok_raw),
            },
        })

    report["kl_visual"] = {
        "corpus": "systems_prose",
        "num_positions": len(next_ids),
        "tokens": [tok_raw.decode([i]) for i in sp_ids],
        "profiles": {
            "naive_tb8": prof_tb8,
            "cand_c_plus_kproj8": prof_ck,
            "cand_c_qvgo8": prof_c,
            "cand_b_head8": prof_b,
        },
        "spotlights": spotlights,
    }

    report["telemetry_end"] = sys_telemetry()
    report["elapsed_seconds"] = round(time.time() - t_all, 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ UNIFIED SINGLE-STREAM SUMMARY ================", flush=True)
    print(f"{'Arm':26s} | {'T=0 Mean':>9s} | {'T=1 Mean':>9s} | {'T=0 Acc':>7s} | {'T=1 Acc':>7s}")
    print("-" * 70)
    for k, v in report["arms"].items():
        if v.get("skipped"):
            continue
        t0m = v["t0"]["mean_tps"]
        t1m = v["t1"]["mean_tps"]
        t0a = v["t0"].get("mean_accept")
        t1a = v["t1"].get("mean_accept")
        a0 = f"{t0a:7.2f}" if t0a is not None else "      —"
        a1 = f"{t1a:7.2f}" if t1a is not None else "      —"
        print(f"{k:26s} | {t0m:9.2f} | {t1m:9.2f} | {a0} | {a1}")
    print("\nKL Visual Summary (systems_prose, M=1):")
    for k, prof in report["kl_visual"]["profiles"].items():
        print(
            f"  {k:20s}: mean_kl={prof['kl_mean']:.5f} max_kl={prof['kl_max']:.5f} "
            f"max_margin={prof['max_margin']:.4f} large={prof['large_margin_mismatches']}"
        )
    print(f"\nSaved {args.out} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
