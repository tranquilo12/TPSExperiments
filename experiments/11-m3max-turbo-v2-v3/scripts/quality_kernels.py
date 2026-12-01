"""Test production Turbo v3 kernel parity and its full-vocabulary predictions."""
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "bench" / "inkling-bench"
sys.path.insert(0, str(BENCH))
from inkling_bench.tasks import PPL_TEXTS, THROUGHPUT_PROMPTS
from inkling_bench.stock_oracle import TARGET_REVISION


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def corpus_ids(tokenizer):
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    corpus = {name: list(tokenizer.encode(text)[:160]) for name, text in PPL_TEXTS.items()}
    if any(len(ids) < 16 for ids in corpus.values()):
        raise ValueError("An input is too short for the historical corpus")
    return corpus


def stock_reference(directory):
    """Run in a new interpreter. Candidate modules must never enter this process."""
    import mlx.core as mx
    from mlx_vlm import load
    from huggingface_hub import snapshot_download

    model_path = snapshot_download("thinkingmachines/Inkling-2-Mini", revision=TARGET_REVISION,
                                   local_files_only=True)
    model, processor = load(model_path)
    language_model = model.language_model
    corpus = corpus_ids(processor)
    for name, ids in corpus.items():
        cache = language_model.make_cache()
        rows = []
        for token in ids[:-1]:
            row = language_model(mx.array([[token]]), cache=cache).logits[0].astype(mx.float32)
            mx.eval(row)
            rows.append(row)
        mx.save(str(directory / f"{name}.npy"), mx.concatenate(rows, axis=0))
        print("Stock full-vocabulary logits:", name, len(rows), "positions", flush=True)
    if any(n == "mlx_dspark" or n.startswith("mlx_dspark.") for n in sys.modules):
        raise RuntimeError("Candidate module entered the stock process")
    save_json(directory / "stock.json", dict(revision=TARGET_REVISION, width=1, corpus=corpus,
                                             engine="mlx_vlm.load", candidate_modules_loaded=False))


@contextmanager
def reference_kernels(language_model):
    """Restore pre-Turbo fused calls temporarily. Keep all QVGO8 weights and cache formats."""
    changes = []
    try:
        for layer in language_model.model.layers:
            for module in (layer, layer.self_attn):
                cls = type(module)
                if cls.__call__.__module__ != "mlx_dspark.inkling_turbo":
                    raise RuntimeError(f"Expected an active Turbo kernel: {cls}")
                parent, = cls.__bases__
                if parent.__call__.__module__ == cls.__call__.__module__:
                    raise RuntimeError(f"Reference also calls the Turbo kernel: {parent}")
                changes.append((module, cls))
                module.__class__ = parent
        yield
    finally:
        for module, cls in reversed(changes):
            module.__class__ = cls


def compare_tensor(left, right):
    import mlx.core as mx

    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("Kernel tensor shape or dtype differs")
    finite = bool(mx.all(mx.isfinite(left))) and bool(mx.all(mx.isfinite(right)))
    mismatches = int(mx.sum(left.view(mx.uint8) != right.view(mx.uint8)).item())
    delta = mx.abs(left.astype(mx.float32) - right.astype(mx.float32))
    return dict(bit_eq=finite and mismatches == 0, finite=finite, differing_bytes=mismatches,
                max_abs=float(delta.max().item()) if finite else None, shape=list(left.shape),
                dtype=str(left.dtype))


def tier1(target, tok, draft):
    import mlx.core as mx
    from mlx_dspark.generate import encode_messages, _cache_arrays
    from mlx_dspark import inkling_turbo
    from mlx_dspark.tree import DraftTree, synthetic_tree, to_device

    lm = target.model.language_model
    raw = list(tok.encode(THROUGHPUT_PROMPTS["chat_prose"]))
    prefix = encode_messages(tok, [{"role": "user", "content": THROUGHPUT_PROMPTS["chat_prose"]}],
                             reasoning_effort="none") + raw[:128]
    nodes = raw[20:28]
    taps = list(draft.config.target_layer_ids)
    parent = [-1, 0, 1, 2, 0, 4, 1, 6]
    visits = len(lm.model.layer_indices)
    if visits != 48 or len(nodes) != 8:
        raise ValueError("Unexpected gate dimensions")

    def verify(prefix_ids, test, is_tree, capture, scope):
        cache = target.make_cache()
        target.prefill(mx.array([prefix_ids]), cache, capture, want_logits=False)
        mx.eval(_cache_arrays(cache))
        try:
            with scope:
                if is_tree:
                    out = target.verify_tree(test, cache, capture)
                else:
                    out = target.verify(mx.array([test]), cache, capture)
                mx.eval(*out)
                return out
        finally:
            target.reset_spec()

    kernels = {}
    for width in (1, 4, 8, "tree"):
        is_tree = width == "tree"
        test = to_device(DraftTree(nodes, parent), 4) if is_tree else nodes[:width]
        ref = verify(prefix, test, is_tree, taps, reference_kernels(lm))
        candidate = verify(prefix, test, is_tree, taps, nullcontext())
        kernels[str(width)] = {kind: compare_tensor(a, b)
                               for kind, a, b in zip(("logits", "features"), ref, candidate, strict=True)}

    masks = {}
    mask_prefix = list(range(100, 228))
    mask_taps = [1, 10, 20, 30]
    for width, active in ((8, 4), (12, 6)):
        tree = to_device(synthetic_tree(width - 1, 7, anchor=100), conv_k=4)
        reference = verify(mask_prefix, tree, True, mask_taps, nullcontext())
        mask = mx.array([1] * active + [0] * (width - active), dtype=mx.uint8)
        masked = verify(mask_prefix, tree, True, mask_taps, inkling_turbo.row_mask_scope(mask))
        masks[f"W{width}_act{active}"] = {
            kind: compare_tensor(a[:, :active], b[:, :active])
            for kind, a, b in zip(("logits", "features"), reference, masked, strict=True)
        }

    # Target construction tests these pieces before it enables the Turbo subclasses.
    required = ("sconv", "layer", "attn", "moe", "res", "ctrl", "kv", "mask", "model")
    selftest = target.inkling_fused
    tree_ok = target.tree_ready()
    passed = (all(selftest.get(k, False) for k in required) and tree_ok
              and all(row["logits"]["bit_eq"] for row in kernels.values())
              and all(stat["bit_eq"] for row in masks.values() for stat in row.values()))
    return dict(passed=passed, load_time_selftest=selftest, required_selftests=required,
                tree_selftest=tree_ok, layer_visits=visits, turbo=target.inkling_turbo,
                reference="Pre-Turbo fused layer and attention implementations, identical QVGO8 weights and head",
                chain_and_tree=kernels, active_rows=masks,
                inputs=dict(prefix=prefix, nodes=nodes, tree_parent=parent, taps=taps,
                            mask_prefix=mask_prefix, mask_taps=mask_taps))


def tier2(target, tok, directory):
    import mlx.core as mx
    from inkling_bench.quality import _teacher_force_logits, _compare_logit_blocks

    reference = json.loads((directory / "stock.json").read_text())
    corpus = corpus_ids(tok)
    if corpus != reference["corpus"]:
        raise ValueError("Candidate and stock corpus token IDs differ")
    table = {}
    for width in (1, 4, 8):
        samples = {}
        for name, ids in corpus.items():
            ref = mx.load(str(directory / f"{name}.npy"))
            candidate = _teacher_force_logits(target, ids, width)
            if ref.shape != candidate.shape or ref.shape[0] != len(ids) - 1:
                raise ValueError(f"Logit shapes differ for {name}, width {width}")
            samples[name] = _compare_logit_blocks(ref, candidate, ids[1:])
            del ref, candidate
            mx.clear_cache()
        n = sum(s["positions"] for s in samples.values())

        def weighted(key):
            return sum(s[key] * s["positions"] for s in samples.values()) / n

        kl = weighted("kl_mean")
        delta = math.expm1(weighted("cand_nll") - weighted("ref_nll")) * 100
        large = sum(s["large_margin_mismatches"] for s in samples.values())
        table[f"M={width}"] = dict(passed=kl <= 0.005 and abs(delta) <= 0.5 and large == 0,
                                   positions=n, kl_mean=kl, rel_ppl_delta_pct=delta,
                                   large_margin_mismatches=large, per_sample=samples)
        print("Candidate width", width, "KL", kl, "relative PPL %", delta, "large", large, flush=True)
    return dict(passed=all(row["passed"] for row in table.values()), by_width=table,
                gates=dict(kl_mean_max=0.005, rel_ppl_abs_pct_max=0.5, max_large_margin_mismatches=0,
                           large_margin_above=0.5), reference=reference, turbo=target.inkling_turbo)


def main(output):
    if any((output / f"tier{i}.json").exists() for i in (1, 2)):
        raise FileExistsError("Use fresh Tier 1 and Tier 2 output paths")
    with TemporaryDirectory(prefix="inkling-v3-logits-") as scratch:
        directory = Path(scratch)
        subprocess.run([sys.executable, "-c",
                        "import sys; from pathlib import Path; from quality_kernels import stock_reference; "
                        "stock_reference(Path(sys.argv[1]))", str(directory)], cwd=HERE, check=True)
        from quality_stack import load_v3
        target, tok, draft = load_v3()
        results = tier1(target, tok, draft)
        save_json(output / "tier1.json", results)
        print("Tier 1 passed:", results["passed"], flush=True)
        save_json(output / "tier2.json", tier2(target, tok, directory))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Existing run directory with fresh output paths")
    main(parser.parse_args().output.resolve())
