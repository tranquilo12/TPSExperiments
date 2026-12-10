"""Audit sidecar for the local code sources of the F1 build corpus.

Usage: venv python -B corpus_audit.py <run>
Re-runs shortlist_corpus.documents() with a wrapper on text_files() that records the path and
sha256 (file bytes) of every local file read (CPython Lib, MLX headers, npm packages, crates,
Homebrew). Re-counts every domain and compares with corpus_counts.npz (must be identical).
Writes <run>/corpus_local_sources.json.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402
import shortlist_corpus as SC  # noqa: E402


def main():
    run = Path(sys.argv[1]).resolve()
    SC.RUN_SOURCES = run / "sources"
    files = {}
    orig = SC.text_files

    def recording(root, patterns, **kw):
        out = orig(root, patterns, **kw)
        for p, _ in out:
            files[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        return out

    SC.text_files = recording
    tok = SC.tokenizer()
    counts = {d: np.zeros(SC.V, dtype=np.int64) for d in SC.DOMAINS}
    batch, doms = [], []

    def flush():
        for d, e in zip(doms, tok.encode_batch(batch, add_special_tokens=False), strict=True):
            ids = np.asarray(e.ids, dtype=np.int64)
            counts[d] += np.bincount(ids[ids < SC.V], minlength=SC.V)
        batch.clear()
        doms.clear()

    for dom, _, text in SC.documents():
        batch.append(text)
        doms.append(dom)
        if len(batch) >= 256:
            flush()
    if batch:
        flush()
    ref = dict(np.load(run / "corpus_counts.npz"))
    same = {d: bool(np.array_equal(counts[d], ref[d])) for d in SC.DOMAINS}
    roots = {"cpython": str(SC.PYLIB), "mlx_include": str(SC.MLX_INC), "npm": str(SC.NODE),
             "crates": str(SC.CARGO), "homebrew": str(SC.BREW)}
    by_root = {k: sorted((p, h) for p, h in files.items() if p.startswith(r)) for k, r in roots.items()}
    out = dict(
        note="local (non-dataset) sources read by shortlist_corpus.documents(); path + sha256 of file bytes",
        roots=roots, file_counts={k: len(v) for k, v in by_root.items()},
        recount_identical_per_domain=same, recount_identical=all(same.values()),
        tokens_recount={d: int(counts[d].sum()) for d in SC.DOMAINS},
        files={k: [dict(path=p, sha256=h) for p, h in v] for k, v in by_root.items()},
    )
    C.save(run / "corpus_local_sources.json", out)
    print(json.dumps({k: out[k] for k in ("file_counts", "recount_identical", "recount_identical_per_domain")}, indent=1))


if __name__ == "__main__":
    main()
