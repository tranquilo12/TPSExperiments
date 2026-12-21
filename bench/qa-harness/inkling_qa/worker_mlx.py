"""Isolated MLX subprocess worker for a single Inkling-2-Mini optimization arm.

Applies the arm's exact environment controls BEFORE importing `mlx` or `mlx_dspark`,
streams per-item graded responses to JSONL with `--resume` support, and optionally
computes exact fp32 full-vocab KL divergence against `stock_mlx_bf16` reference logits.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _apply_arm_env(arm_id: str) -> None:
    from .arms import ARMS

    arm = ARMS[arm_id]
    for k, v in arm.env.items():
        os.environ[k] = str(v)


def _load_kl_segments(kl_corpus_path: Path, tok) -> list[dict[str, Any]]:
    data = json.loads(kl_corpus_path.read_text(encoding="utf-8"))
    tok_raw = getattr(tok, "tokenizer", tok)
    out: list[dict[str, Any]] = []
    for seg in data.get("segments", []):
        ids = seg.get("token_ids")
        if not ids:
            ids = [int(x) for x in tok_raw.encode(seg["text"])]
        if len(ids) >= 16:
            out.append(
                {
                    "segment_id": str(seg["segment_id"]),
                    "domain": str(seg["domain"]),
                    "token_ids": [int(x) for x in ids],
                }
            )
    return out


def _teacher_force_logits_np(target, token_ids: list[int], width: int):
    import mlx.core as mx
    import numpy as np

    cache = target.make_cache()
    seq = token_ids[:-1]
    parts = []
    for off in range(0, len(seq), width):
        sl = seq[off : off + width]
        logits, _ = target.prefill(
            mx.array([sl], dtype=mx.int32),
            cache,
            None,
            want_logits=True,
            head_last_row=False,
        )
        chunk = logits[0].astype(mx.float32)
        mx.eval(chunk)
        parts.append(np.array(chunk, dtype=np.float32))
    del cache
    mx.clear_cache()
    return np.concatenate(parts, axis=0)


def _run_kl_phase(
    arm,
    target,
    tok,
    kl_corpus_path: Path,
    kl_ref_dir: Path,
    out_dir: Path,
    widths: list[int],
) -> None:
    import numpy as np
    from mlx_dspark import inkling_fused as F
    from .metrics import compare_logit_arrays

    if not arm.supports_kl:
        return

    segments = _load_kl_segments(kl_corpus_path, tok)
    if not segments:
        return

    lm = target.model.language_model
    ctx = F.stock(lm) if arm.backend == "mlx_stock" else contextlib.nullcontext()

    if arm.arm_id == "stock_mlx_bf16":
        kl_ref_dir.mkdir(parents=True, exist_ok=True)
        total_pos = 0
        with ctx:
            for seg in segments:
                arr = _teacher_force_logits_np(target, seg["token_ids"], width=1)
                np.save(kl_ref_dir / f"{seg['segment_id']}.npy", arr)
                total_pos += int(arr.shape[0])
                del arr
        summary = {
            "arm_id": arm.arm_id,
            "reference": True,
            "total_positions": total_pos,
            "segments": len(segments),
        }
        (out_dir / "kl_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return

    if not kl_ref_dir.is_dir():
        return

    by_width: dict[str, Any] = {}
    with ctx:
        for w in widths:
            per_seg: dict[str, Any] = {}
            tot_pos = 0
            kl_sum = 0.0
            ref_nll_sum = 0.0
            cand_nll_sum = 0.0
            top5_sum = 0.0
            rmse_sum = 0.0
            kl_max = 0.0
            kl_p99_max = 0.0
            max_margin = 0.0
            tot_mism = 0
            tot_near = 0
            tot_large = 0

            for seg in segments:
                ref_file = kl_ref_dir / f"{seg['segment_id']}.npy"
                if not ref_file.is_file():
                    continue
                ref_np = np.load(ref_file)
                cand_np = _teacher_force_logits_np(target, seg["token_ids"], width=w)
                st = compare_logit_arrays(ref_np, cand_np, seg["token_ids"][1:])
                per_seg[seg["segment_id"]] = {
                    k: round(v, 7) if isinstance(v, float) else v
                    for k, v in st.items()
                    if not k.endswith("_sum")
                }
                n = st["positions"]
                tot_pos += n
                kl_sum += st["kl_sum"]
                ref_nll_sum += st["ref_nll_sum"]
                cand_nll_sum += st["cand_nll_sum"]
                top5_sum += st["top5_sum"]
                rmse_sum += st["rmse_sum"]
                kl_max = max(kl_max, st["kl_max"])
                kl_p99_max = max(kl_p99_max, st["kl_p99"])
                max_margin = max(max_margin, st["max_disagree_margin"])
                tot_mism += st["top1_mismatches"]
                tot_near += st["near_tie_mismatches"]
                tot_large += st["large_margin_mismatches"]
                del ref_np, cand_np

            if tot_pos > 0:
                import math

                dnll = (cand_nll_sum - ref_nll_sum) / tot_pos
                rel_ppl_pct = (math.exp(min(max(dnll, -20.0), 20.0)) - 1.0) * 100.0
                by_width[f"M={w}"] = {
                    "positions": tot_pos,
                    "kl_mean": round(kl_sum / tot_pos, 7),
                    "kl_p99_max_seg": round(kl_p99_max, 6),
                    "kl_max": round(kl_max, 6),
                    "ref_ppl": round(math.exp(ref_nll_sum / tot_pos), 4),
                    "cand_ppl": round(math.exp(cand_nll_sum / tot_pos), 4),
                    "rel_ppl_delta_pct": round(rel_ppl_pct, 4),
                    "logit_rmse": round(rmse_sum / tot_pos, 6),
                    "top1_agree_rate": round(1.0 - tot_mism / tot_pos, 6),
                    "top1_mismatches": tot_mism,
                    "near_tie_mismatches": tot_near,
                    "large_margin_mismatches": tot_large,
                    "max_disagree_margin": round(max_margin, 5),
                    "top5_overlap": round(top5_sum / tot_pos, 6),
                    "per_segment": per_seg,
                }

    out = {"arm_id": arm.arm_id, "by_width": by_width}
    (out_dir / "kl_metrics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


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


def run_mlx_worker(
    arm_id: str,
    manifest_path: Path,
    out_dir: Path,
    *,
    reasoning_effort: str = "none",
    max_tokens: int = 1024,
    temperatures: list[float] | None = None,
    seeds_t1: list[int] | None = None,
    kl_corpus_path: Path | None = None,
    kl_ref_dir: Path | None = None,
    kl_widths: list[int] | None = None,
    resume: bool = True,
) -> Path:
    """Execute one MLX arm across all manifest prompts and optionally KL segments."""
    _apply_arm_env(arm_id)

    from importlib import metadata
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_dspark import inkling_fused as F
    from mlx_dspark import inkling_turbo as T
    from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
    from mlx_dspark.generate import (
        dflash_generate,
        encode_messages,
        greedy_generate,
        speculative_generate,
    )
    from mlx_dspark.load import load_dflash, load_drafter, load_target

    from .arms import ARMS
    from .datasets_loader import load_manifest
    from .graders import grade_item, strip_thinking

    arm = ARMS[arm_id]
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    done_keys = _load_completed_keys(responses_path) if resume else set()

    temps = temperatures if temperatures is not None else [0.0]
    t1_seeds = seeds_t1 if seeds_t1 is not None else [42, 137, 999]
    widths = kl_widths if kl_widths is not None else [1, 8]

    lkw = dict(arm.loader_kwargs)
    gkw = dict(arm.gen_kwargs)
    kproj_ablation = bool(lkw.get("kproj_q8_ablation", False))
    if kproj_ablation:
        # Must apply k_proj 8-bit BEFORE install_turbo_target builds krs_pack!
        os.environ["MLX_DSPARK_INKLING_TURBO"] = "0"

    t_load0 = time.perf_counter()
    drafter_mode = str(lkw.get("drafter_mode", "none"))
    tgt, tok = load_target(
        lkw["target_repo"],
        require_tap=(drafter_mode in ("dspark", "dflash")),
        kv_bits=int(lkw.get("kv_bits") or 0),
        target_bits=int(lkw.get("target_bits") or 0),
    )
    lm = tgt.model.language_model

    if kproj_ablation:
        os.environ["MLX_DSPARK_INKLING_TURBO"] = "1"
        T.install_turbo_precision(lm, mode="qvgo8")
        for layer in lm.model.layers:
            attn = layer.self_attn
            qk = nn.QuantizedLinear.from_linear(attn.k_proj, group_size=32, bits=8)
            mx.eval(qk.parameters())
            attn.k_proj = qk
        tgt.inkling_turbo = T.install_turbo_target(lm)

    drafter = None
    drafter_repo = lkw.get("drafter_repo")
    if drafter_mode == "dspark" and drafter_repo:
        drafter, _ = load_drafter(drafter_repo)
    elif drafter_mode == "dflash" and drafter_repo:
        q8_on = os.environ.get("MLX_DSPARK_DRAFTER_Q8", "0").strip().lower() not in ("0", "false", "off", "no")
        quantize_dflash = not q8_on
        drafter, _ = load_dflash(drafter_repo, quantize=quantize_dflash, bits=4)
        drafter.bind(tgt.model)
        if T.turbo_enabled() and T.install_turbo_drafter(drafter):
            if getattr(tgt, "inkling_turbo", None) is not None:
                tgt.inkling_turbo["drafter_turbo"] = True

    if lkw.get("apply_calibrations"):
        apply_small_m(tgt, drafter, target_repo=lkw["target_repo"], drafter_repo=drafter_repo, verbose=False)
        apply_sdpa_split(tgt, target_repo=lkw["target_repo"], verbose=False)
        apply_multirow_attn(tgt, drafter, verbose=False)

    load_seconds = round(time.perf_counter() - t_load0, 3)

    # Run KL fidelity phase first while caches are clean
    if kl_corpus_path is not None and kl_ref_dir is not None and arm.supports_kl:
        _run_kl_phase(arm, tgt, tok, kl_corpus_path, kl_ref_dir, out_dir, widths)
        gc.collect()
        mx.clear_cache()

    items = load_manifest(manifest_path)

    def _encode(item: dict[str, Any]) -> list[int]:
        msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
        if reasoning_effort == "none":
            return encode_messages(tok, msgs, enable_thinking=False, reasoning_effort="none")
        return encode_messages(tok, msgs, reasoning_effort=reasoning_effort)

    def _generate_one(prompt_ids: list[int], temp: float, seed: int):
        if drafter_mode == "none":
            return greedy_generate(
                tgt, tok, prompt_ids=prompt_ids, max_new_tokens=max_tokens,
                temperature=temp, seed=seed,
            )
        if drafter_mode == "dspark":
            return speculative_generate(
                tgt, tok, drafter, prompt_ids=prompt_ids, max_new_tokens=max_tokens,
                max_draft_tokens=gkw.get("max_draft_tokens"),
                tree=gkw.get("tree"),
                lookup_drafts=bool(gkw.get("lookup_drafts", False)),
                temperature=temp, seed=seed,
            )
        if drafter_mode == "dflash":
            return dflash_generate(
                tgt, tok, drafter, prompt_ids=prompt_ids, max_new_tokens=max_tokens,
                max_draft_tokens=gkw.get("max_draft_tokens"),
                tree=gkw.get("tree"),
                lookup_drafts=bool(gkw.get("lookup_drafts", False)),
                temperature=temp, seed=seed,
            )
        raise ValueError(f"Unsupported drafter_mode: {drafter_mode}")

    ctx_scope = F.stock(lm) if arm.backend == "mlx_stock" else contextlib.nullcontext()
    with ctx_scope:
        # Warmup once
        warm_ids = encode_messages(tok, [{"role": "user", "content": "Say ok."}], reasoning_effort="none")
        _ = _generate_one(warm_ids, 0.0, 42)
        mx.clear_cache()

        mode_flag = "a" if (resume and responses_path.is_file()) else "w"
        with responses_path.open(mode_flag, encoding="utf-8") as fout:
            for idx, item in enumerate(items):
                prompt_ids = _encode(item)
                for temp in temps:
                    run_seeds = [42] if temp <= 0.0 else (t1_seeds if item.get("t1_sample_subset", True) else [])
                    for sd in run_seeds:
                        key = (str(item["item_id"]), float(temp), int(sd))
                        if key in done_keys:
                            continue
                        mx.clear_cache()
                        t0 = time.perf_counter()
                        res = _generate_one(prompt_ids, float(temp), int(sd))
                        wall_s = time.perf_counter() - t0

                        raw_text = tok.decode(res.token_ids, skip_special_tokens=False)
                        ans_text, thk_text = strip_thinking(raw_text)
                        grade = grade_item(item, raw_text)

                        record = {
                            "arm_id": arm.arm_id,
                            "item_id": item["item_id"],
                            "dataset": item["dataset"],
                            "category": item["category"],
                            "temperature": float(temp),
                            "seed": int(sd),
                            "prompt_tokens": len(prompt_ids),
                            "output_tokens": int(res.num_tokens),
                            "prompt_ids": prompt_ids,
                            "token_ids": [int(x) for x in res.token_ids],
                            "raw_text": raw_text,
                            "answer_text": ans_text,
                            "thinking_text": thk_text,
                            "decode_tps": round(float(res.decode_tokens_per_sec), 3),
                            "e2e_tps": round(float(res.tokens_per_sec), 3),
                            "prefill_s": round(float(res.prefill_seconds), 4),
                            "decode_s": round(float(res.decode_seconds), 4),
                            "wall_s": round(float(wall_s), 4),
                            "mean_accept_len": round(float(res.mean_accept_len), 4),
                            "num_rounds": int(res.num_rounds),
                            "oracle_exact_ids": True,
                            "grade": grade.to_dict(),
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_keys.add(key)
                        if (idx + 1) % 10 == 0:
                            gc.collect()
                            mx.clear_cache()

    meta_info = {
        "arm_id": arm.arm_id,
        "backend": arm.backend,
        "mlx_version": metadata.version("mlx"),
        "arch": mx.device_info().get("architecture"),
        "load_seconds": load_seconds,
        "inkling_fused": getattr(tgt, "inkling_fused", None),
        "inkling_turbo": getattr(tgt, "inkling_turbo", None),
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperatures": temps,
        "seeds_t1": t1_seeds,
        "completed_records": len(done_keys),
    }
    (out_dir / "arm_meta.json").write_text(json.dumps(meta_info, indent=2) + "\n", encoding="utf-8")
    return responses_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated MLX arm QA worker")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperatures", default="0.0")
    ap.add_argument("--seeds", default="42,137,999")
    ap.add_argument("--kl-corpus", type=Path, default=None)
    ap.add_argument("--kl-ref-dir", type=Path, default=None)
    ap.add_argument("--kl-widths", default="1,8")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    temps = [float(x) for x in args.temperatures.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    widths = [int(x) for x in args.kl_widths.split(",") if x.strip()]

    run_mlx_worker(
        args.arm,
        args.manifest,
        args.out_dir,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        temperatures=temps,
        seeds_t1=seeds,
        kl_corpus_path=args.kl_corpus,
        kl_ref_dir=args.kl_ref_dir,
        kl_widths=widths,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
