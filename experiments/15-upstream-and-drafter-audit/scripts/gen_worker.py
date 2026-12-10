"""Generation pass: base target, hardening tree, every row of gen_prompts.json (one process).

Usage: venv python -B gen_worker.py <run> <tree>
Output: <run>/gen_outputs.json (prompt ids, generated ids, finish reason per row).
"""

# ruff: noqa: E402
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C
from engine_stack import chat_ids, load_stack

RUN, TREE = Path(sys.argv[1]), sys.argv[2]


def main():
    import mlx.core as mx
    from mlx_dspark.generate import dflash_generate

    target, tok, draft, engine_file = load_stack(RUN, "base", TREE)
    rows = C.read(RUN / "gen_prompts.json")["rows"]
    out_path = RUN / "gen_outputs.json"
    done = {r["id"]: r for r in C.read(out_path)["rows"]} if out_path.exists() else {}
    out = dict(tree=C.tree_state(TREE), engine_file=engine_file, target=C.TARGETS["base"], turbo=target.inkling_turbo,
               start=C.utc(), rows=[])
    thinking = tok.convert_tokens_to_ids("<|content_thinking|>")
    for r in rows:
        if r["id"] in done:
            out["rows"].append(done[r["id"]])
            continue
        ids = chat_ids(tok, r["prompt"], r["channel"])
        t0 = time.time()
        res = dflash_generate(
            target, tok, draft, prompt_ids=ids, max_new_tokens=r["budget"],
            temperature=r["temperature"], seed=r["seed"] if r["temperature"] > 0 else None,
            top_k=0, top_p=1.0, max_draft_tokens=7, tree=0, lookup_drafts=False,
        )
        assert res.token_ids and res.num_tokens == len(res.token_ids)
        out["rows"].append(dict(
            id=r["id"], split=r["split"], source=r["source"], channel=r["channel"],
            temperature=r["temperature"], prompt_ids=ids, ids=list(res.token_ids), finish=res.finish_reason,
            tok_s=res.decode_tokens_per_sec, seconds=time.time() - t0, thinking_seen=thinking in res.token_ids,
        ))
        if len(out["rows"]) % 10 == 0:
            C.save(out_path, out)
        print(r["id"], res.num_tokens, f"{res.decode_tokens_per_sec:.1f} tok/s", flush=True)
    mx.synchronize()
    out.update(end=C.utc(), complete=True)
    C.save(out_path, out)


if __name__ == "__main__":
    main()
