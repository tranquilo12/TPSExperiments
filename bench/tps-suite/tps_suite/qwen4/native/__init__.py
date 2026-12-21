"""Optional native C++/Metal primitive loader for Qwen4-35B-A3B."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sysconfig

_MOD = None
_TRIED = False


def load_native():
    """Return the compiled _qwen4_turbo extension module, or None if unavailable."""
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    here = Path(__file__).resolve().parent
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    candidates = [here / f"_qwen4_turbo{suffix}", *sorted(here.glob("_qwen4_turbo*.so"))]
    for path in candidates:
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(
            "tps_suite.qwen4.native._qwen4_turbo", path
        )
        if spec is None or spec.loader is None:
            continue
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _MOD = mod
            return _MOD
        except Exception:
            continue
    return None
