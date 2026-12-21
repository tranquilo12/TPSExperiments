"""Measure routed expert reuse. Build the union mask on Metal for Exp 18."""

import mlx.core as mx


def expert_ids(router_logits, top_k):
    return mx.argpartition(-router_logits, top_k - 1, axis=-1)[..., :top_k]


def union_mask(indices, num_experts, row_mask=None):
    rows = indices.reshape(-1, indices.shape[-1])
    if row_mask is None:
        row_mask = mx.ones((rows.shape[0],), mx.bool_)
    # One thread owns each expert bit. No cross-thread writes or atomics.
    kernel = mx.fast.metal_kernel(
        name="qwen4_expert_membership",
        input_names=["ids", "active"],
        output_names=["membership"],
        source="""
        uint e = thread_position_in_grid.x;
        bool hit = false;
        for (uint r = 0; r < ids_shape[0]; ++r)
            if (active[r])
                for (uint k = 0; k < ids_shape[1]; ++k)
                    hit |= (ids[r * ids_shape[1] + k] == e);
        membership[e] = hit;
        """,
    )
    return kernel(
        inputs=[rows, row_mask],
        output_shapes=[(num_experts,)],
        output_dtypes=[mx.bool_],
        grid=(num_experts, 1, 1),
        threadgroup=(min(256, num_experts), 1, 1),
    )[0]
