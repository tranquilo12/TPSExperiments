"""Lazy CLI router for ``python -m tps_suite``.

Each subcommand imports only its target module so ``core/`` stays free of ``mlx``
and missing optional workers never block unrelated commands.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Sequence

_SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "guard": ("tps_suite.core.gpu_guard", "main"),
    "audit": ("tps_suite.core.checkpoint_audit", "main"),
    "roofline": ("tps_suite.core.roofline", "main"),
    "run": ("tps_suite.core.runner", "main"),
    "qa": ("tps_suite.adapters.inkling_qa_bridge", "main"),
    "figures": ("tps_suite.core.figures", "main"),
    "publish": ("tps_suite.core.publish", "main"),
}


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser listing supported subcommands."""
    parser = argparse.ArgumentParser(
        prog="tps_suite",
        description="Apple Silicon throughput benchmarking, verification, and publishing CLI.",
    )
    parser.add_argument(
        "subcommand",
        choices=sorted(_SUBCOMMANDS),
        help="Subcommand to execute lazily.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded verbatim to the subcommand.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI execution lazily to the selected subcommand ``main(argv)``."""
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if not arg_list or arg_list[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    subcommand = arg_list[0]
    if subcommand not in _SUBCOMMANDS:
        build_parser().error(f"unknown subcommand: {subcommand!r}")
    mod_name, fn_name = _SUBCOMMANDS[subcommand]
    mod = importlib.import_module(mod_name)
    entry = getattr(mod, fn_name)
    rest = arg_list[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    rc = entry(rest)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
