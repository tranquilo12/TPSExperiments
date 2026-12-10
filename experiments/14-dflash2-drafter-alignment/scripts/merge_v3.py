"""Export the Run 3 checkpoint that passed the gate and check the reloaded model."""

from pathlib import Path
import sys

from benchmark import DRAFT, e12, inkling_turbo, mx, snapshot
from distill import attach, diffs, forward, merge_to_safetensors, parity_scores
from distill_v3 import master_weights
from host import save
from train import binding, example, read
from train_v3 import CACHE, corpus, drafter


def export(run):
    report = read(run / "val_eval.json")
    assert report["gate"]["passed"]
    name = f"{report['winner']}-{report['best_step']}.safetensors"
    weights = mx.load(str(run / "checkpoints" / name))
    draft = drafter()
    attach(draft)
    assert set(weights) == set(master_weights(draft))
    draft.load_weights(list(weights.items()), strict=False)
    source, dest = Path(snapshot(DRAFT, e12.DRAFTER)), run / "aligned_dflash2"
    merged = merge_to_safetensors(draft, source, dest)
    merged.share_block_window(True)
    assert (source / "config.json").read_bytes() == (dest / "config.json").read_bytes()
    _, val = corpus()
    checks = []
    for key in ("base", "uncensored"):
        row = next(r for r in val if r["target"] == key)
        head, mask, vocab = binding(CACHE, key)
        ex = example(CACHE, row, mask)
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
    assert sum(r["slots"] for r in checks) == 112
    assert all(
        r["unary_max_abs"] == r["hidden_max_abs"] == r["score_max_abs"] == 0.0
        and r["matched_top16_slots"] == r["greedy_matches"] == 7
        for r in checks
    )
    assert inkling_turbo.install_turbo_drafter(merged) and merged.fc.bits == 8
    save(
        run / "merge_best.json",
        dict(
            checkpoint=name,
            source=str(source),
            output=str(dest),
            tensor_count=81,
            dtype="bfloat16",
            config_verbatim=True,
            turbo_bits=merged.fc.bits,
            checks=checks,
        ),
    )
    print("merged", name, "slots", 112, flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
