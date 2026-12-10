"""Write the packaged empirical FR-Spec table for mlx-dspark (src/mlx_dspark/data/frspec_empirical_v1.npz).

Usage: python3 build_frspec_table.py <run> <out.npz> <default_v>

Format (np.savez_compressed, allow_pickle=False):
  rank_deltas : int32 [B, 256]. The measured rank (pinned ids first, then weighted-frequency score
                desc, id asc), cut into 256-id buckets; each bucket sorted ascending and
                delta-encoded (first value absolute). frspec_vocab_size() is always a multiple
                of 256, so the shortlist at any size V is exactly the first V/256 buckets.
  meta        : JSON string (version, name, default_v, vocab_out, sha256 of the decoded ids,
                pinned count, provenance).
Only ids with a positive score (or pinned) are stored; the runtime fills any larger V from
the stock FR-Spec list.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402
from shortlist_eval import CONFIGS, pinned_mask  # noqa: E402

V = 200058


def main():
    run, out, default_v = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), int(sys.argv[3])
    chosen = C.read(run / "f1_dev_selection.json")["chosen"]
    order = np.load(run / f"shortlists/empirical_{chosen}_rank.npy").astype(np.int64)
    counts = dict(np.load(run / "corpus_counts.npz"))
    from shortlist_eval import onpolicy_counts

    counts["onpolicy"] = onpolicy_counts(run)
    score = np.zeros(V)
    for d, w in CONFIGS[chosen].items():
        score += w * counts[d] / max(counts[d].sum(), 1)
    pin = pinned_mask()
    keep = int((score[order] > 0).sum() + 0)
    useful = np.array([pin[t] or score[t] > 0 for t in order])
    n = int(useful.sum())
    assert useful[:n].all(), "rank must list pinned/positive ids before zero-score ids"
    n = min((n // 256) * 256, 131072)
    ranked = order[:n]
    buckets = np.sort(ranked.reshape(-1, 256), axis=1).astype(np.int64)
    deltas = np.concatenate([buckets[:, :1], np.diff(buckets, axis=1)], axis=1).astype(np.int32)
    decoded = np.cumsum(deltas.astype(np.int64), axis=1).reshape(-1).astype(np.int32)
    assert np.array_equal(np.sort(decoded[:default_v]), np.sort(ranked[:default_v].astype(np.int32)))
    meta = dict(
        version=1, name="exp15f-empirical-v1", default_v=default_v, vocab_out=V, buckets=int(deltas.shape[0]),
        ids=int(decoded.size), pinned=int(pin.sum()), positive_score_ids=keep,
        sha256=hashlib.sha256(decoded.tobytes()).hexdigest(),
        weights=CONFIGS[chosen], weight_config=chosen,
        provenance=("TPSExperiments experiments/15-upstream-and-drafter-audit run " + run.name +
                    ": corpus_manifest.json (license-clean, multi-domain, Inkling-2-Mini tokenizer), "
                    "shortlist_eval.py rank; pinned = tid<256, tid>=199998, ASCII digit/whitespace/punctuation-only"),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rank_deltas=deltas, meta=np.array(json.dumps(meta, sort_keys=True)))
    raw = out.read_bytes()
    print(json.dumps(dict(meta, file=str(out), bytes=len(raw), file_sha256=hashlib.sha256(raw).hexdigest()), indent=1))


if __name__ == "__main__":
    main()
