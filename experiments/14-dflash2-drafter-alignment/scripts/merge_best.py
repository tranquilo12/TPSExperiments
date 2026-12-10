"""Export the validation-selected master weights and check the reloaded model."""

from pathlib import Path
import sys
from benchmark import DRAFT, e12, mx, load_dflash, snapshot, inkling_turbo
from distill import attach, diffs, forward, merge_to_safetensors, parity_scores
from train import binding, example, read, STEPS
from host import save
from mlx.utils import tree_flatten


def export(run):
    report = read(run / "val_eval.json")
    assert [r["step"] for r in report["evaluations"]] == list(range(0, STEPS + 1, 100))
    step = max(report["evaluations"][1:], key=lambda r: r["selection_score"])["step"]
    assert report["best_step"] == step
    source = Path(snapshot(DRAFT, e12.DRAFTER))
    draft, _ = load_dflash(str(source), quantize=False)
    draft.share_block_window(True)
    attach(draft)
    weights = mx.load(str(run / "checkpoints" / f"step-{step}.safetensors"))
    assert (
        set(weights) == set(dict(tree_flatten(draft.trainable_parameters())))
        and len(weights) == 95
    )
    assert all(w.dtype == mx.float32 for w in weights.values())
    draft.load_weights(list(weights.items()), strict=False)
    dest = run / "aligned_dflash2"
    merged = merge_to_safetensors(draft, source, dest)
    merged.share_block_window(True)
    assert (source / "config.json").read_bytes() == (dest / "config.json").read_bytes()
    val = [r for r in read(run / "corpus_manifest.json")["rows"] if r["split"] == "val"]
    checks = []
    for key in ("base", "uncensored"):
        row = next(r for r in val if r["target"] == key)
        head, mask, vocab = binding(run / "teacher_cache", key)
        ex = example(run / "teacher_cache", row, mask)
        for b, t in enumerate(ex["positions"]):
            args = (
                ex["embedded"][b : b + 1],
                ex["context"][:, :t],
                int(ex["anchors"][b].item()),
                head,
                vocab,
            )
            a, z = forward(draft, *args), forward(merged, *args)
            checks.append(
                dict(
                    id=row["id"],
                    position=t,
                    unary_max_abs=diffs(a["unary"], z["unary"]),
                    **parity_scores(a, z),
                )
            )
    assert all(
        r["unary_max_abs"] == r["hidden_max_abs"] == r["score_max_abs"] == 0.0
        and r["matched_top16_slots"] == r["greedy_matches"] == 7
        for r in checks
    )
    assert inkling_turbo.install_turbo_drafter(merged) and merged.fc.bits == 8
    save(
        run / "merge_best.json",
        dict(
            selected_step=step,
            source=str(source),
            output=str(dest),
            tensor_count=81,
            dtype="bfloat16",
            config_verbatim=True,
            turbo_bits=merged.fc.bits,
            checks=checks,
        ),
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
