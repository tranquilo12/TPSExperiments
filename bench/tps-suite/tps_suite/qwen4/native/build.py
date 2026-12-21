"""Build the isolated Qwen4 C++/Metal single-primitive extension (_qwen4_turbo)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def _find_nanobind_cmake_dir(env: dict[str, str]) -> str:
    res = subprocess.run(
        [sys.executable, "-m", "nanobind", "--cmake_dir"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    uv_arch = Path.home() / ".cache" / "uv" / "archive-v0"
    if uv_arch.exists():
        for dist in sorted(uv_arch.glob("*/nanobind-3.*.dist-info"), reverse=True):
            cmake_dir = dist.parent / "nanobind" / "cmake"
            if (cmake_dir / "nanobind-config.cmake").exists():
                return str(cmake_dir)
        for dist in sorted(uv_arch.glob("*/nanobind-*.dist-info"), reverse=True):
            cmake_dir = dist.parent / "nanobind" / "cmake"
            if (cmake_dir / "nanobind-config.cmake").exists():
                return str(cmake_dir)
    raise RuntimeError("nanobind cmake directory not found; install nanobind 3.x")


def main() -> None:
    import mlx

    source = Path(__file__).resolve().parent
    build = Path(tempfile.gettempdir()) / "qwen4-turbo-native-build"
    build.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    nb_dir = _find_nanobind_cmake_dir(env)
    mlx_dir = Path(next(iter(mlx.__path__))) / "share" / "cmake" / "MLX"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nb_dir}",
            f"-DMLX_DIR={mlx_dir}",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build), "--parallel", "4"], env=env, check=True
    )
    ext_name = "_qwen4_turbo" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    with tempfile.TemporaryDirectory(dir=source) as tmp:
        staged = Path(tmp) / ext_name
        shutil.copy2(build / ext_name, staged)
        staged.replace(source / ext_name)
    print(source / ext_name)


if __name__ == "__main__":
    main()
