
import os
def pytest_sessionstart(session):
    import mlx_dspark, mlx.core as mx
    src = os.environ["EXP15F_SRC"]
    assert mlx_dspark.__file__.startswith(src + "/src/"), (mlx_dspark.__file__, src)
    assert mx.metal.is_available() and mx.default_device() == mx.gpu, mx.default_device()
    print("EXP15F_GUARD", mlx_dspark.__file__, mx.default_device(), flush=True)
