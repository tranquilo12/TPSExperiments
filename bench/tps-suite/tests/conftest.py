"""Shared pytest fixtures and host-environment invariants for tps-suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FORBIDDEN_HOST_MODULES = ("mlx", "scipy")


def _assert_host_modules_clean(node_path: Path) -> None:
    """Enforce zero mlx/scipy imports in core and adapter unit tests."""
    rel = node_path.as_posix()
    if "/tests/qwen4_gpu/" in rel:
        return
    leaked = [mod for mod in FORBIDDEN_HOST_MODULES if mod in sys.modules]
    if leaked:
        raise AssertionError(f"Forbidden module(s) loaded during host test {node_path}: {leaked}")


@pytest.fixture(autouse=True)
def enforce_clean_host_sys_modules(request: pytest.FixtureRequest) -> None:
    """Guard every core and adapter test before and after execution."""
    node_path = Path(str(request.path))
    _assert_host_modules_clean(node_path)
    yield
    _assert_host_modules_clean(node_path)
