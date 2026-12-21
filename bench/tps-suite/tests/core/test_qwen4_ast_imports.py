"""Check the worker import boundary and resolve installed symbols without imports."""

import ast
from importlib.util import resolve_name
import json
from pathlib import Path
import sys

SUITE = Path(__file__).resolve().parents[2]
PACKAGE = SUITE / "tps_suite"
ROOT = SUITE.parents[1]
SITE = Path.home() / ".local/share/qwen4-mlx/venv/lib/python3.13/site-packages"


def resolve(module, root):
    path = root.joinpath(*module.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def exported(module, symbol, root):
    if resolve(f"{module}.{symbol}", root):
        return True
    path = resolve(module, root)
    if path is None:
        return False
    for node in ast.parse(path.read_text()).body:
        if getattr(node, "name", None) == symbol:
            return True
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            if any((a.asname or a.name) == symbol for a in node.names):
                return True
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == symbol for t in node.targets
        ):
            return True
    return False


def test_worker_imports_match_pinned_sources():
    (pin,) = SITE.glob("mlx_lm-*.dist-info/direct_url.json")
    assert json.loads(pin.read_text())["vcs_info"]["commit_id"].startswith("7b35ab5")
    scripts = [
        d
        for number in (16, 17)
        for d in (ROOT / "experiments").glob(f"{number}-*/scripts")
    ]
    assert len(scripts) == 2
    for directory in (PACKAGE / "qwen4", PACKAGE / "workers", *scripts):
        files = list(directory.rglob("*.py"))
        assert files, directory
        for path in files:
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                module = ""
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        package = ".".join(path.parent.relative_to(SUITE).parts)
                        module = resolve_name("." * node.level + module, package)
                for alias in node.names:
                    parts = (module + "." + alias.name).split(".")
                    assert "inkling" not in parts, (path, node.lineno, parts)
                    full = module or alias.name
                    assert full.split(".")[0] not in {"core", "adapters"}, (
                        path,
                        node.lineno,
                    )
                    if full.startswith(("mlx_lm", "tps_suite.")):
                        root = SITE if full.startswith("mlx_lm") else SUITE
                        assert resolve(full, root), (path, node.lineno, full)
                        if module and alias.name != "*":
                            assert exported(module, alias.name, root), (
                                path,
                                node.lineno,
                                module,
                                alias.name,
                            )
    assert "mlx" not in sys.modules


def test_qwen4_attribution():
    notice = (PACKAGE / "qwen4/NOTICE").read_text()
    for credit in ("MIT License", "Apache-2.0", "SGLang", "DFlash 2", "Z Lab"):
        assert credit in notice
