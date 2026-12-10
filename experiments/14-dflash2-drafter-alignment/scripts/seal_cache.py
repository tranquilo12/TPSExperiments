"""Validate every teacher shard and record the observed corpus before training."""

from collections import Counter
import json
from pathlib import Path
import struct
import sys
from host import save


def header(path):
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        data = json.loads(file.read(size))
    meta = json.loads(data.pop("__metadata__")["record"])
    assert path.stat().st_size == 8 + size + max(
        v["data_offsets"][1] for v in data.values()
    )
    return meta, data


def seal(run):
    path = run / "corpus_manifest.json"
    manifest = json.loads(path.read_text())
    totals = Counter()
    lengths = []
    records = {}
    for row in manifest["rows"]:
        relative = f"teacher_cache/{row['id']}.safetensors"
        meta, h = header(run / relative)
        assert row == meta["row"] and 300 <= meta["generated"] <= 450
        n = meta["n"]
        spec = {
            "fused_hidden": ("BF16", [n, 9216]),
            "tokens": ("I32", [n + 1]),
            "embedded": ("BF16", [n, 2304]),
            "y_prob": ("F32", [n]),
            "top_ids": ("I32", [n, 64]),
            "top_probs": ("F32", [n, 64]),
        }
        assert set(h) == set(spec) and all(
            (h[k]["dtype"], h[k]["shape"]) == v for k, v in spec.items()
        )
        spans = meta["spans"]
        assert (
            sum(b - a for a, b in spans) == meta["generated"] and spans[-1][1] == n + 1
        )
        records[row["id"]] = dict(
            file=relative,
            generated=meta["generated"],
            rows=n,
            spans=spans,
            thinking_seen=meta["thinking_seen"],
        )
        lengths.append(meta["generated"])
        totals[(row["split"], row["target"])] += 1
    assert totals == {
        ("train", "base"): 380,
        ("train", "uncensored"): 120,
        ("val", "base"): 24,
        ("val", "uncensored"): 8,
    }
    heads = {}
    for k in ("base", "uncensored"):
        rel = f"teacher_cache/lm_head-{k}.safetensors"
        meta, h = header(run / rel)
        assert (
            set(h) == {"weight", "scales", "biases", "mask_embedding"}
            and meta["bits"] == 8
        )
        heads[k] = dict(file=rel, metadata=meta, weights=h)
    manifest.update(
        cache=records,
        heads=heads,
        generated_token_range=[min(lengths), max(lengths)],
        frozen_target_outputs=True,
        rows_predict_next_token=True,
    )
    save(path, manifest)


if __name__ == "__main__":
    seal(Path(sys.argv[1]))
