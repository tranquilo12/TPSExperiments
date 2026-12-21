"""Exp 18 Metal epilogue for GDN's per-head gated RMSNorm."""

import mlx.core as mx


def gated_rms(x, gate, weight, eps=1e-6):
    if x.shape != gate.shape or x.shape[-1] != 128 or weight.shape != (128,):
        raise ValueError("Expected 128 values per GDN head")
    kernel = mx.fast.metal_kernel(
        name="qwen4_gdn_gated_rms",
        input_names=["x", "z", "w", "epsilon"],
        output_names=["y"],
        source="""
        uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.x;
        uint start = row * 128 + lane;
        float sum = 0;
        for (uint d = 0; d < 128; d += 32) {
            float v = float(x[start + d]);
            sum += v * v;
        }
        float inv = rsqrt(simd_sum(sum) / 128.0f + epsilon[0]);
        for (uint d = 0; d < 128; d += 32) {
            uint i = start + d;
            y[i] = float(x[i]) * inv * float(w[lane + d]) / (1.0f + exp(-float(z[i])));
        }
        """,
    )
    return kernel(
        inputs=[x, gate, weight, mx.array(eps, mx.float32)],
        grid=(x.size // 4, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
