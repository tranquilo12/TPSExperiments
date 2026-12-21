"""Exp 18 HC reduction after group RMSNorm and the two stock projections."""

import mlx.core as mx


def mix_streams(normed, gates):
    """Use the output of the module's post-sanitize hc_norm as the input."""
    streams, width = gates.shape[-2:]
    if normed.shape[:-1] != gates.shape[:-2] or normed.shape[-1] != streams * width:
        raise ValueError("HC stream dimensions disagree")
    shape = (*gates.shape[:-2], width)
    kernel = mx.fast.metal_kernel(
        name="qwen4_hc_mix",
        input_names=["x", "w"],
        output_names=["y"],
        source="""
        uint i = thread_position_in_grid.x, row = i / D, d = i % D;
        float sum = 0;
        for (uint s = 0; s < S; ++s) {
            uint j = (row * S + s) * D + d;
            sum += float(x[j]) * float(w[j]);
        }
        y[i] = sum / S;
        """,
    )
    return kernel(
        inputs=[normed, gates],
        template=[("S", streams), ("D", width)],
        grid=(gates.size // streams, 1, 1),
        threadgroup=(min(256, width), 1, 1),
        output_shapes=[shape],
        output_dtypes=[normed.dtype],
    )[0]
