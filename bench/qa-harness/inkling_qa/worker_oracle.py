"""Clean-room Stock Oracle scorer (`mlx_vlm` only; zero `mlx_dspark` imports).

Scores every arm's committed token trajectory under unmodified `thinkingmachines/Inkling-2-Mini`
using deduplicated SHA-256 sequence keys so identical greedy outputs are scored only once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from .arms import TARGET_REPO


def _score_path(lm, prompt_ids: list[int], output_ids: list[int], width: int) -> dict[str, Any]:
    import mlx.core as mx

    if not prompt_ids or not output_ids:
        raise ValueError("Oracle scoring requires non-empty prompt_ids and output_ids")

    cache = lm.make_cache()
    row = None
    for off in range(0, len(prompt_ids), 512):
        row = lm(mx.array([prompt_ids[off : off + 512]], dtype=mx.int32), cache=cache).logits[0, -1:]
        mx.eval(row)

    nlls: list[float] = []
    near_ties = 0
    large_margins = 0
    disagreements = 0
    max_gap = 0.0

    def _add(logits_rows, tokens: list[int]) -> None:
        nonlocal near_ties, large_margins, disagreements, max_gap
        logits = logits_rows.astype(mx.float32)
        chosen = mx.take_along_axis(logits, mx.array(tokens, dtype=mx.int32)[:, None], axis=1)[:, 0]
        loss = mx.logsumexp(logits, axis=1) - chosen
        gap = mx.max(logits, axis=1) - chosen
        top = mx.argmax(logits, axis=1)
        mx.eval(loss, gap, top)
        nlls.extend(float(x) for x in loss.tolist())
        for expected, actual, g in zip(top.tolist(), tokens, gap.tolist(), strict=True):
            if actual != expected:
                disagreements += 1
                gf = float(g)
                max_gap = max(max_gap, gf)
                if gf <= 0.25:
                    near_ties += 1
                elif gf > 0.50:
                    large_margins += 1

    _add(row, output_ids[:1])
    for off in range(0, len(output_ids) - 1, width):
        sl = output_ids[off : min(len(output_ids) - 1, off + width)]
        logits = lm(mx.array([sl], dtype=mx.int32), cache=cache).logits[0]
        _add(logits, output_ids[off + 1 : off + 1 + len(sl)])

    del cache
    mx.clear_cache()
    nll_sum = float(sum(nlls))
    return {
        "tokens": len(output_ids),
        "nll_sum": round(nll_sum, 6),
        "mean_nll": round(nll_sum / max(len(output_ids), 1), 6),
        "disagreements": disagreements,
        "near_tie_count": near_ties,
        "large_margin_count": large_margins,
        "max_gap": round(max_gap, 5),
        "width": width,
    }


def score_run_dir(run_dir: Path, *, max_oracle_prompt_tokens: int = 16384) -> Path:
    """Score all arm responses in `run_dir` using unmodified `mlx_vlm.load`."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if any(name == "mlx_dspark" or name.startswith("mlx_dspark.") for name in sys.modules):
        raise RuntimeError("mlx_dspark must never be imported into the clean-room Stock Oracle")

    from huggingface_hub import snapshot_download
    from mlx_vlm import load

    snap = snapshot_download(TARGET_REPO, local_files_only=True)
    lm = load(snap)[0].language_model

    scores_by_key: dict[str, dict[str, Any]] = {}
    records_index: list[dict[str, Any]] = []

    arm_dirs = sorted(p for p in (run_dir / "arms").iterdir() if p.is_dir())
    for adir in arm_dirs:
        rfile = adir / "responses.jsonl"
        if not rfile.is_file():
            continue
        with rfile.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                p_ids = rec.get("prompt_ids") or []
                t_ids = rec.get("token_ids") or []
                if not p_ids or not t_ids or len(p_ids) > max_oracle_prompt_tokens:
                    continue
                temp = float(rec["temperature"])
                width = 1 if temp <= 0.0 else 16
                key = hashlib.sha256(json.dumps([width, p_ids, t_ids]).encode()).hexdigest()
                if key not in scores_by_key:
                    scores_by_key[key] = _score_path(lm, p_ids, t_ids, width)
                records_index.append(
                    {
                        "arm_id": rec["arm_id"],
                        "item_id": rec["item_id"],
                        "temperature": temp,
                        "seed": int(rec["seed"]),
                        "oracle_exact_ids": bool(rec.get("oracle_exact_ids", True)),
                        "score_key": key,
                    }
                )

    if any(name == "mlx_dspark" or name.startswith("mlx_dspark.") for name in sys.modules):
        raise RuntimeError("mlx_dspark contaminated the clean-room Stock Oracle process")

    out_path = run_dir / "oracle_scores.json"
    out_path.write_text(
        json.dumps(
            {
                "target_repo": TARGET_REPO,
                "snapshot": snap,
                "unique_sequences_scored": len(scores_by_key),
                "total_entries": len(records_index),
                "scores": scores_by_key,
                "entries": records_index,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room Stock Oracle scorer")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--max-prompt-tokens", type=int, default=16384)
    args = ap.parse_args(argv)
    score_run_dir(args.run_dir, max_oracle_prompt_tokens=args.max_prompt_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
