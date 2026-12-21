"""Configure QSA and count the dispatch branches that execute."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from mlx_lm.kernels import sparse_attention
from mlx_lm.models.qwen4_exp import layers

MODES = {
    "fused": (True, True, 32768),
    "dense": (False, False, 0),
    "gather": (True, False, 0),
}


@contextmanager
def audit_dispatch(target, mode):
    sparse, fused, minimum = MODES[mode]
    counts = Counter()
    with ExitStack() as stack:
        for block in target.layers:
            if block.layer_type == "full_attention":
                attn = block.self_attn
                for name, value in (
                    ("sparse_attention", sparse),
                    ("sparse_prefill_fused", fused),
                    ("sparse_prefill_min_context", minimum),
                ):
                    stack.enter_context(patch.object(attn, name, value))
        stock_indexed = sparse_attention.indexed_attention
        stock_sparse = layers.Attention._sparse_attention
        stock_dense = layers.scaled_dot_product_attention

        def indexed(*args, **kwargs):
            out = stock_indexed(*args, **kwargs)
            if out is not None:
                counts["fused"] += 1
            return out

        def selected(*args, **kwargs):
            before = counts["fused"]
            out = stock_sparse(*args, **kwargs)
            if counts["fused"] == before:
                counts["gather"] += 1
            return out

        def dense(*args, **kwargs):
            counts["dense"] += 1
            return stock_dense(*args, **kwargs)

        stack.enter_context(
            patch.object(sparse_attention, "indexed_attention", indexed)
        )
        stack.enter_context(
            patch.object(layers.Attention, "_sparse_attention", selected)
        )
        stack.enter_context(patch.object(layers, "scaled_dot_product_attention", dense))
        yield counts
