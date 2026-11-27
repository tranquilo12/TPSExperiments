"""Process-local M3 Max experiment for the pinned Inkling checkpoint and soft caps."""

from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from mlx_dspark import inkling_kernels as K

SHADER = Path(__file__).with_suffix(".metal")
ARMS = ("installed", "shared_input", "split_simd", "joined_grid")
BODY = """
    threadgroup T scratch[32];
    int first = threadgroup_position_in_grid.z;
    int expert = eids[first];
    if (first && eids[first-1] == expert) return;
    int end = first+1;
    while (end < eids_shape[0] && eids[end] == expert) ++end;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int row = threadgroup_position_in_grid.y*8 + (sg%2)*4;
    float fu = HAS_SCALE ? ug[expert]/2688.0f : 1.0f;
    float fg = HAS_SCALE ? gg[expert]/2688.0f : 1.0f;
    int k = x_shape[x_ndim-1];
    for (int i=first; i<end; i+=4) {
        switch (min(4,end-i)) {
            CALLS
        }
    }
"""
ARGS = "x,uw,us,fu,gw,gs,fg,src,i,expert,k,lane,sg,row,scratch,out"


@lru_cache(maxsize=1)
def kernel():
    cases = [
        f"case {v}: pair_tile<T,B,GS,FAST,HAS_SCALE,N,{v},SPLIT>({ARGS}); break;"
        for v in range(1, 5)
    ]
    return mx.fast.metal_kernel(
        name="inkling_paired_expert_activation",
        input_names=["x", "uw", "us", "ug", "gw", "gs", "gg", "eids", "src"],
        output_names=["out"],
        header=K._HEADER + SHADER.read_text(),
        source=BODY.replace("CALLS", "\n".join(cases)),
        compile_options={"math_mode": "safe"},
    )


def prepare(sw):
    up, gate = sw.up_proj, sw.gate_proj
    spec = K.layer_spec(up)
    if (
        not spec
        or spec != K.layer_spec(gate)
        or up.weight.shape != gate.weight.shape
        or up.scales.shape != gate.scales.shape
        or sw.activation.gate_cap != 4
        or sw.activation.up_cap != 25
    ):
        raise ValueError("Unsupported projection layout or activation")
    bits, group, _ = spec
    n, k = up.weight.shape[-2], up.scales.shape[-1] * group
    fu, fg = K.global_factor(up), K.global_factor(gate)
    if (fu is None) != (fg is None):
        raise ValueError("Incompatible global scales")
    factors = [K._no_factor() if f is None else f for f in (fu, fg)]
    bound = [*K._bound(up), factors[0], *K._bound(gate), factors[1]]
    template = [
        ("B", bits),
        ("GS", group),
        ("FAST", K.fast_variant(bits, k)),
        ("N", n),
        ("HAS_SCALE", fu is not None),
    ]
    return bound, template, n, k, sw.activation


@lru_cache(maxsize=1)
def joined_kernel():
    # Two independent output tiles share one dispatch. Keep the original qmv arithmetic.
    source = K._SOURCE_RUN.replace(
        "int(threadgroup_position_in_grid.y) * 8",
        "int(threadgroup_position_in_grid.y % (OUT_N / 8)) * 8",
    )
    aliases = """
        const bool gate = threadgroup_position_in_grid.y >= OUT_N / 8;
        const device uint* w = gate ? gw : uw;
        const device uchar* s = gate ? gs : us;
        const device float* g = gate ? gg : ug;
        device T* out = gate ? gate_out : up_out;
    """
    return mx.fast.metal_kernel(
        name="inkling_joined_expert_grid",
        header=K._HEADER,
        source=aliases + source,
        input_names=["x", "uw", "us", "ug", "gw", "gs", "gg", "eids", "src", "dst"],
        output_names=["up_out", "gate_out"],
        compile_options={"math_mode": "safe"},
    )


def activated(plan, x, eids, src, arm):
    bound, template, n, k, activation = plan
    if x.dtype != mx.bfloat16 or x.shape[1] != k or arm not in ARMS[1:]:
        raise ValueError("Unsupported fused input")
    if arm == "joined_grid":
        r = eids.shape[0]
        names = {"N": "OUT_N", "B": "BITS", "HAS_SCALE": "HAS_GS"}
        up, gate = joined_kernel()(
            inputs=[x, *bound, eids, src, K._arange(r)],
            template=[(names.get(key, key), value) for key, value in template] + [("T", x.dtype)],
            grid=(32, n // 8 * 4, r),
            threadgroup=(32, 2, 1),
            output_shapes=[(r, n), (r, n)],
            output_dtypes=[x.dtype, x.dtype],
        )
        return activation(up, gate)
    groups = 4 if arm == "split_simd" else 2
    r = eids.shape[0]
    return kernel()(
        inputs=[x, *bound, eids, src],
        template=template + [("T", x.dtype), ("SPLIT", groups == 4)],
        grid=(32, n // 8 * groups, r),
        threadgroup=(32, groups, 1),
        output_shapes=[(r, n)],
        output_dtypes=[x.dtype],
    )[0]


class Arms:
    def __init__(self, model):
        self.layers = [layer.mlp for layer in model.model.language_model.model.layers]
        self.plans = {id(layer): prepare(layer.switch_mlp) for layer in self.layers}
        self.original = K.fused_moe

    @contextmanager
    def use(self, arm):
        counts = Counter()

        def forward(layer, x):
            b, m, h = x.shape
            if b != 1 or not 1 <= m <= 8:
                return self.original(layer, x)
            counts[m] += 1
            if arm == "installed":
                return self.original(layer, x)
            logits = (K._gate_f32(layer) @ x.astype(mx.float32).reshape(m, h, 1)).reshape(m, -1)
            e, src, order, w = K.fused_route(
                logits, layer.e_score_correction_bias, layer.top_k, layer.route_scale
            )
            a = activated(self.plans[id(layer)], x.reshape(m, h), e, src, arm)
            sw = layer.switch_mlp
            down = K.run_qmv(a, sw.down_proj, e, K._arange(m * layer.top_k), order)
            return K.combine_routes(down, w, layer.top_k).reshape(b, m, h)

        with patch.object(K, "fused_moe", forward):
            yield counts
