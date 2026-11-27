"""Compare the target's verification logits with independent stock autoregressive logits."""

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

from .stock_oracle import TARGET_REVISION

WIDTHS = (1, 4, 6, 7, 8)
OFFSETS = (16, 96)


def prompts_and_continuations():
    from transformers import AutoTokenizer

    from ._paths import find_artifact
    from .tasks import THROUGHPUT_PROMPTS

    continuations = json.loads(find_artifact("council_stock_192.json").read_text())["rows"]
    snapshot = (
        Path.home()
        / ".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots"
        / TARGET_REVISION
    )
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    records = []
    for case, text in THROUGHPUT_PROMPTS.items():
        ids = tokenizer.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="high",
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        history = continuations[case]["tokens"]
        for offset in OFFSETS:
            records.append((case, offset, ids + history[:offset], history[offset : offset + 9]))
    return snapshot, records


def stock(directory):
    import mlx.core as mx
    import numpy as np
    from mlx_vlm import load

    snapshot, records = prompts_and_continuations()
    lm = load(str(snapshot))[0].language_model
    for case, offset, prefix, suffix in records:
        cache = lm.make_cache()
        for start in range(0, len(prefix), 512):
            mx.eval(lm(mx.array([prefix[start : start + 512]]), cache=cache).logits)
        rows = []
        for token in suffix[:-1]:
            row = lm(mx.array([[token]]), cache=cache).logits[0].astype(mx.float32)
            mx.eval(row)
            rows.append(np.asarray(row))
        np.save(directory / f"{case}-{offset}.npy", np.concatenate(rows))
    if any(n == "mlx_dspark" or n.startswith("mlx_dspark.") for n in sys.modules):
        raise RuntimeError("Independent reference imported candidate code")


def compare(directory, output):
    import mlx.core as mx
    import numpy as np
    from mlx_dspark.load import load_target
    from mlx_dspark.multirow_attn import MultirowConfig, Window
    from mlx_dspark.sdpa_split import SplitConfig

    from .experiment import DRAFT_REVISION
    from .quality import _compare_logit_blocks

    snapshot, records = prompts_and_continuations()
    model, _ = load_target(str(snapshot), require_tap=True, target_bits=None)
    from ._paths import find_artifact

    dispatch = json.loads(find_artifact("council_protocol.json").read_text())["target_dispatch"]
    draft_config = (
        snapshot.parents[2]
        / "models--incoai--Inkling-2-Mini-DFlash2/snapshots"
        / DRAFT_REVISION
        / "config.json"
    )
    taps = json.loads(draft_config.read_text())["dflash_config"]["target_layer_ids"]
    gen = importlib.import_module("mlx_dspark.generate")
    rows = []
    with (
        gen._sdpa_split_scope(SplitConfig(**dispatch["sdpa_split"])),
        gen._multirow_scope(
            MultirowConfig(tuple(Window(**w) for w in dispatch["attention_windows"]))
        ),
    ):
        for case, offset, prefix, suffix in records:
            ref = mx.array(np.load(directory / f"{case}-{offset}.npy"))
            for width in WIDTHS:
                cache = model.make_cache()
                for start in range(0, len(prefix), 512):
                    logits, features = model.prefill(
                        mx.array([prefix[start : start + 512]]), cache, taps, want_logits=True
                    )
                    mx.eval(logits, features)
                logits, features = model.verify(mx.array([suffix[:width]]), cache, taps)
                mx.eval(logits, features)
                stats = _compare_logit_blocks(
                    ref[:width], logits[0].astype(mx.float32), suffix[1 : 1 + width]
                )
                rows.append(
                    dict(workload=case, offset=offset, width=width, context=len(prefix), **stats)
                )
                del cache
    summary = {}
    for width in WIDTHS:
        values = [r for r in rows if r["width"] == width]
        kl = sum(r["kl_mean"] for r in values) / len(values)
        delta = sum(r["cand_nll"] - r["ref_nll"] for r in values) / len(values)
        ppl_pct = float(np.expm1(delta)) * 100
        margins = sum(r["large_margin_mismatches"] for r in values)
        summary[width] = dict(
            positions=sum(r["positions"] for r in values),
            kl=kl,
            ppl_percent=ppl_pct,
            large_margin=margins,
            passed=kl <= 0.005 and abs(ppl_pct) <= 0.5 and margins == 0,
        )
    result = dict(
        target_revision=TARGET_REVISION,
        target_dispatch=dispatch,
        stock_loader="mlx_vlm.load",
        reference_width=1,
        prefill_chunk=512,
        anchor_offsets=OFFSETS,
        rows=rows,
        summary=summary,
    )
    output.write_text(json.dumps(result, indent=2) + "\n")


def main():
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference_dir:
        stock(args.reference_dir)
        return
    with tempfile.TemporaryDirectory(prefix="inkling-logits-") as temp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "inkling_bench.verify_widths",
                str(args.output),
                "--reference-dir",
                temp,
            ],
            check=True,
        )
        compare(Path(temp), args.output)


if __name__ == "__main__":
    main()
