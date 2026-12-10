"""Check whether the vector attention primitive can run on a detached branch."""
import mlx.core as mx

def main():
    q = mx.random.normal((1, 32, 8, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 8, 75, 128)).astype(mx.bfloat16)
    def forward(q):
        q32 = q.astype(mx.float32).reshape(1, 8, 4, 8, 128)
        k32 = k.astype(mx.float32)[:, :, None]
        p = mx.softmax((q32 @ k32.swapaxes(-1, -2)) * 128**-0.5, axis=-1)
        explicit = (p @ k32).reshape(q.shape)
        native = mx.fast.scaled_dot_product_attention(mx.stop_gradient(q), mx.stop_gradient(k), mx.stop_gradient(k), scale=128**-0.5)
        return (native.astype(mx.float32) + (explicit - mx.stop_gradient(explicit))).astype(mx.bfloat16)
    val, grad = mx.value_and_grad(lambda q: forward(q).astype(mx.float32).sum())(q)
    print(val.item(), mx.linalg.norm(grad).item(), flush=True)

if __name__ == '__main__':
    main()
