"""F2 replay validation: is the first-anchor candidate difference a prefill-chunking (numeric) effect?

Usage: venv python -B f2_validate.py <run> <tree>   (MLX_DSPARK_FRSPEC=0)
For the first N held-out greedy prompts: (1) real dflash_generate, first _lattice candidates;
(2) replay with prompt taps from a prompt-ONLY tapped prefill (as the real run does);
(3) replay with prompt taps cut from a prompt+generation prefill (as f2_worker does).
(1)==(2) shows the replay semantics are exact; (1) vs (3) measures the numeric effect.
"""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C

RUN, TREE = Path(sys.argv[1]), sys.argv[2]


def main():
    import mlx.core as mx
    import numpy as np

    from engine_stack import load_stack
    from mlx_dspark.generate import _make_target_cache, _prefill_tapped, dflash_generate

    target, tok, draft, _ = load_stack(RUN, "base", TREE)
    assert draft.__dict__.get("_turbo_frspec") is None
    cfg = draft.config
    tap, mask_id = list(cfg.target_layer_ids), int(cfg.mask_token_id)
    rows = [r for r in C.read(RUN / "gen_outputs.json")["rows"]
            if r["split"] == "heldout_codemath" and r["temperature"] == 0.0][:6]
    out = []
    for r in rows:
        captured = []
        orig = draft._lattice

        def hook(block, th, cache, cap, anchor_id, orig=orig, captured=captured):
            res = orig(block, th, cache, cap, anchor_id)
            if not captured:
                mx.eval(res[0])
                captured.append(np.asarray(res[0]))
            return res

        object.__setattr__(draft, "_lattice", hook)
        try:
            g = dflash_generate(target, tok, draft, prompt_ids=r["prompt_ids"], max_new_tokens=8, temperature=0.0,
                                tree=0, max_draft_tokens=7, top_p=1.0, top_k=0, lookup_drafts=False)
        finally:
            object.__delattr__(draft, "_lattice")
        real = captured[0]
        a = len(r["prompt_ids"])
        anchor = int(g.token_ids[0])
        assert anchor == r["ids"][0]
        res = {}
        for name, ids in (("prompt_only", r["prompt_ids"]), ("prompt_plus_gen", (r["prompt_ids"] + r["ids"])[:-1])):
            cache = _make_target_cache(target)
            target.reset_spec()
            _, fused = _prefill_tapped(target, ids, cache, tap)
            ctx = fused[:, :a]
            dcache = draft.make_cache()
            block = mx.array([[anchor] + [mask_id] * 7], dtype=mx.int32)
            cand, _, _ = draft._lattice(block, ctx, dcache, 7, anchor)
            mx.eval(cand)
            c = np.asarray(cand)
            res[name] = dict(rows_equal=int(sum(set(c[j].tolist()) == set(real[j].tolist()) for j in range(7))),
                             overlap=[len(set(c[j].tolist()) & set(real[j].tolist())) for j in range(7)])
        out.append(dict(id=r["id"], prompt_len=a, **res))
        print(out[-1], flush=True)
    C.save(RUN / "f2_replay_validation.json", dict(rows=out, note=__doc__))


if __name__ == "__main__":
    main()
