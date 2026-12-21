"""Read-only audit of the Qwen4 target and DFlash 2 drafter checkpoints (no mlx).

The audit reads safetensors headers and a few weight payloads by byte offset. It
never writes to a checkpoint directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tps_suite.core.roofline import DRAFTER_BYTES, VOCAB_SIZE

HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DEFAULT_MODEL_DIR = (
    HF_HUB
    / "models--orcarouter--Qwen4-35B-A3B-abliterated-MLX"
    / "snapshots/63990e58ce78c2362c87aa97c7dceefa2e0858ce/Qwen4-35B-A3B-abliterated-MLX-43GB"
)
DEFAULT_RADIXARK_DIR = (
    HF_HUB / "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
)
DEFAULT_EXALANDRU_DIR = (
    HF_HUB
    / "models--exalandru--Qwen4-35B-A3B-Dflash2-MLX-8bit/snapshots/02723d99256e6e393e225d6d7f530c02131eff80"
)
DEFAULT_LOADER_PATH = (
    Path.home()
    / ".local/share/qwen4-mlx/venv/lib/python3.13/site-packages/mlx_lm/models/qwen4_exp/checkpoint.py"
)

EXPECTED_SHARDS = 9
EXPECTED_HC_NORMS = 81
EXPECTED_SAMPLING = {"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95}
DRAFTERS = {
    "bf16": {"name": "RadixArk", "tensors": 81, "codebook_suffix": ""},
    "q8": {"name": "exalandru", "tensors": 175, "codebook_suffix": ".weight"},
}
CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
CODEBOOK_SHAPE = [VOCAB_SIZE, 256]

_DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4"}

# Source text of the fold rule in qwen4_exp/checkpoint.py lines 95-99.
_LOADER_FOLD_RULE = """
    fold = any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in weights
    )
"""


def read_safetensors_header(path: Path | str) -> tuple[int, dict[str, Any]]:
    """Return the header length and the parsed JSON header of a safetensors file."""
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{p.name}: shorter than the 8-byte length prefix")
        (length,) = struct.unpack("<Q", prefix)
        if not 0 < length <= size - 8:
            raise ValueError(f"{p.name}: header length {length} does not fit in {size} bytes")
        header = json.loads(fh.read(length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{p.name}: header is not a JSON object")
    return length, header


def _tensors(header: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in header.items() if k != "__metadata__"}


def read_tensor(
    path: Path | str, header_len: int, entry: Mapping[str, Any], *, max_elements: int | None = None
) -> np.ndarray:
    """Decode a tensor (or its leading elements) by byte offset into float64."""
    dtype = entry["dtype"]
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype}")
    item = np.dtype(_DTYPES[dtype]).itemsize
    count = math.prod(entry["shape"])
    begin, end = entry["data_offsets"]
    if end - begin != count * item:
        raise ValueError(f"offset span {end - begin} does not match {count} x {item} bytes")
    wanted = count if max_elements is None else min(count, max_elements)
    with Path(path).open("rb") as fh:
        fh.seek(8 + header_len + begin)
        raw = fh.read(wanted * item)
    if len(raw) != wanted * item:
        raise ValueError(f"{Path(path).name}: payload is truncated")
    values = np.frombuffer(raw, dtype=_DTYPES[dtype])
    if dtype == "BF16":
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float64)


def resolve_model_dir(path: Path | str) -> Path:
    """Return ``path``, or its single subdirectory that holds ``config.json``."""
    base = Path(path)
    if (base / "config.json").is_file():
        return base
    found = sorted(p.parent for p in base.glob("*/config.json"))
    if len(found) != 1:
        raise ValueError(f"{base}: expected one model directory with config.json, found {len(found)}")
    return found[0]


def find_blobs_dir(model_dir: Path) -> Path | None:
    """Locate the Hugging Face ``blobs`` directory above a snapshot."""
    for parent in model_dir.parents:
        if (parent / "blobs").is_dir():
            return parent / "blobs"
    return None


def _check(name: str, fn: Callable[[], tuple[bool, Any]]) -> dict[str, Any]:
    """Run one check; a read or parse error is a failed check, not a crash."""
    try:
        ok, detail = fn()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    return {"name": name, "ok": bool(ok), "detail": detail}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_fold_rule(keys: Sequence[str]) -> bool:
    """Replay ``qwen4_exp/checkpoint.py`` lines 95-99 over the indexed keys."""
    return any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in keys
    )


def loader_rule_status(loader_path: Path) -> str:
    """Compare the installed loader source with the rule that the audit replays."""
    if not loader_path.is_file():
        return "unavailable"
    return "match" if _LOADER_FOLD_RULE.strip() in loader_path.read_text(encoding="utf-8") else "drift"


def parse_chat_template(template: str) -> dict[str, Any]:
    """Extract the reasoning-effort contract and the generation prefill."""
    allowed = re.search(r"reasoning_effort not in \(([^)]*)\)", template)
    default = re.search(r"reasoning_effort is not none else '(\w+)'", template)
    prompt = re.search(r"if add_generation_prompt\s*-?%\}(.*)", template, re.DOTALL)
    tail = prompt.group(1) if prompt else ""
    return {
        "reasoning_efforts": re.findall(r"'(\w+)'", allowed.group(1)) if allowed else [],
        "default_effort": default.group(1) if default else None,
        "think_prefill": "'<think>'" in tail,
        "closes_think_when_off": bool(re.search(r"effort == 'off'.*?'</think>'", tail, re.DOTALL)),
    }


def audit_target(
    model_dir: Path | str, *, loader_path: Path | str = DEFAULT_LOADER_PATH
) -> dict[str, Any]:
    """Audit shard completeness, the fold rule, norms and sampling defaults."""
    try:
        root = resolve_model_dir(model_dir)
        weight_map = _load_json(root / "model.safetensors.index.json")["weight_map"]
    except (OSError, ValueError, KeyError) as exc:
        detail = f"{type(exc).__name__}: {exc}"
        return {"path": str(model_dir), "checks": [{"name": "model_index", "ok": False, "detail": detail}]}

    headers: dict[str, tuple[int, dict[str, Any]]] = {}
    broken: dict[str, str] = {}
    for shard in sorted(set(weight_map.values())):
        try:
            length, header = read_safetensors_header(root / shard)
            tensors = _tensors(header)
            end = max((t["data_offsets"][1] for t in tensors.values()), default=0)
            if (root / shard).stat().st_size < 8 + length + end:
                raise ValueError("payload is truncated")
            headers[shard] = (length, tensors)
        except (OSError, ValueError, KeyError) as exc:
            broken[shard] = f"{type(exc).__name__}: {exc}"

    fold = replay_fold_rule(list(weight_map))

    def shards() -> tuple[bool, Any]:
        total = len(set(weight_map.values()))
        detail = {"present": len(headers), "indexed": total, "expected": EXPECTED_SHARDS, "broken": broken}
        return len(headers) == total == EXPECTED_SHARDS, detail

    def index_keys() -> tuple[bool, Any]:
        missing = [k for k, s in weight_map.items() if k not in headers.get(s, (0, {}))[1]]
        return not missing, {"indexed_keys": len(weight_map), "missing": missing[:5], "missing_count": len(missing)}

    def tokenizer() -> tuple[bool, Any]:
        path = root / "tokenizer.json"
        return path.is_file() and path.stat().st_size > 0, str(path.name)

    def blobs() -> tuple[bool, Any]:
        directory = find_blobs_dir(root)
        if directory is None:
            return False, "no blobs directory above the model directory"
        found = sorted(p.name for p in directory.glob("*.incomplete"))
        return not found, {"incomplete": len(found)}

    def fold_rule() -> tuple[bool, Any]:
        return fold is False, {"fold": fold, "keys_checked": len(weight_map)}

    def loader() -> tuple[bool, Any]:
        status = loader_rule_status(Path(loader_path))
        return status != "drift", {"status": status, "path": str(loader_path)}

    def hc_norm() -> tuple[bool, Any]:
        names = sorted(k for k in weight_map if k.endswith("hc_norm.weight"))
        values = []
        for name in names:
            shard = weight_map[name]
            length, tensors = headers[shard]
            values.append(read_tensor(root / shard, length, tensors[name]))
        flat = np.concatenate(values)
        median = float(np.median(flat))
        convention = "1+w" if median > 0.5 else "raw_w"
        # Without a fold the stored values must already hold 1 + w.
        ok = len(names) == EXPECTED_HC_NORMS and np.all(np.isfinite(flat)) and (convention == "1+w") != fold
        return ok, {
            "tensors": len(names),
            "elements": int(flat.size),
            "mean": float(flat.mean()),
            "std": float(flat.std()),
            "median": median,
            "min": float(flat.min()),
            "max": float(flat.max()),
            "stored_convention": convention,
        }

    def generation() -> tuple[bool, Any]:
        cfg = _load_json(root / "generation_config.json")
        seen = {k: cfg.get(k) for k in EXPECTED_SAMPLING}
        return seen == EXPECTED_SAMPLING, {**seen, "eos_token_id": cfg.get("eos_token_id")}

    def reasoning() -> tuple[bool, Any]:
        cfg = _load_json(root / "tokenizer_config.json")
        text = json.dumps(cfg)
        embedded = cfg.get("chat_template")
        jinja = root / "chat_template.jinja"
        if embedded:
            source, template = "tokenizer_config.json", str(embedded)
        else:
            source, template = "chat_template.jinja", jinja.read_text(encoding="utf-8")
        parsed = parse_chat_template(template)
        ok = bool(parsed["reasoning_efforts"]) and parsed["think_prefill"]
        return ok, {
            "template_source": source,
            "tokenizer_config": {
                "has_chat_template": bool(embedded),
                "mentions_reasoning_effort": "reasoning_effort" in text,
                "mentions_think_tag": "<think>" in text,
            },
            **parsed,
        }

    named = (
        ("shards_present", shards),
        ("index_matches_headers", index_keys),
        ("tokenizer_json", tokenizer),
        ("no_incomplete_blobs", blobs),
        ("norm_fold_rule", fold_rule),
        ("loader_fold_rule_source", loader),
        ("hc_norm_payload", hc_norm),
        ("generation_config", generation),
        ("reasoning_prefill", reasoning),
    )
    return {"path": str(root), "checks": [_check(name, fn) for name, fn in named]}


def audit_drafter(drafter_dir: Path | str, variant: str) -> dict[str, Any]:
    """Audit one DFlash 2 drafter against its expected tensor layout."""
    spec = DRAFTERS[variant]
    path = Path(drafter_dir) / "model.safetensors"
    try:
        length, header = read_safetensors_header(path)
        tensors = _tensors(header)
    except (OSError, ValueError) as exc:
        detail = f"{type(exc).__name__}: {exc}"
        return {"path": str(drafter_dir), "checks": [{"name": "header", "ok": False, "detail": detail}]}

    books = [name + spec["codebook_suffix"] for name in CODEBOOKS]
    packed = sorted(k for k, v in tensors.items() if v["dtype"] == "U32")
    scales = sorted(k for k in tensors if k.endswith(".scales"))

    def count() -> tuple[bool, Any]:
        dtypes: dict[str, int] = {}
        for entry in tensors.values():
            dtypes[entry["dtype"]] = dtypes.get(entry["dtype"], 0) + 1
        ok = len(tensors) == spec["tensors"] and set(dtypes) <= {"BF16", "U32"}
        return ok, {"tensors": len(tensors), "expected": spec["tensors"], "dtypes": dtypes}

    def codebooks() -> tuple[bool, Any]:
        detail, ok = {}, True
        for name in books:
            entry = tensors[name]
            stem = name.removesuffix(".weight")
            dense = entry["dtype"] == "BF16" and entry["shape"] == CODEBOOK_SHAPE and f"{stem}.scales" not in tensors
            sample = read_tensor(path, length, entry, max_elements=4096)
            ok = ok and dense and bool(np.all(np.isfinite(sample))) and bool(np.any(sample))
            detail[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "dense": dense}
        return ok, detail

    def quantization() -> tuple[bool, Any]:
        stems = {k.removesuffix(".weight") for k in packed}
        incomplete = sorted(s for s in stems if f"{s}.scales" not in tensors or f"{s}.biases" not in tensors)
        stray = sorted(k for k in scales if k.removesuffix(".scales") not in stems)
        expected_packed = variant == "q8"
        ok = not incomplete and not stray and bool(packed) == expected_packed
        return ok, {"quantized_linears": len(stems), "missing_scales": incomplete[:5], "stray_scales": stray[:5]}

    def payload() -> tuple[bool, Any]:
        size = path.stat().st_size - 8 - length
        return size == DRAFTER_BYTES[variant], {"bytes": size, "roofline_bytes": DRAFTER_BYTES[variant]}

    named = (
        ("tensor_count_and_dtypes", count),
        ("dense_codebooks", codebooks),
        ("quantized_layout", quantization),
        ("payload_matches_roofline", payload),
    )
    return {"path": str(drafter_dir), "checks": [_check(name, fn) for name, fn in named]}


def run_audit(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    *,
    radixark_dir: Path | str = DEFAULT_RADIXARK_DIR,
    exalandru_dir: Path | str = DEFAULT_EXALANDRU_DIR,
    loader_path: Path | str = DEFAULT_LOADER_PATH,
) -> dict[str, Any]:
    """Audit the target and both drafters."""
    sections = {
        "target": audit_target(model_dir, loader_path=loader_path),
        "drafter_radixark": audit_drafter(radixark_dir, "bf16"),
        "drafter_exalandru": audit_drafter(exalandru_dir, "q8"),
    }
    ok = all(c["ok"] for section in sections.values() for c in section["checks"])
    return {"ok": ok, **sections}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: exit 0 only when every check passes."""
    parser = argparse.ArgumentParser(prog="tps_suite audit", description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["audit"], help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--radixark-dir", type=Path, default=DEFAULT_RADIXARK_DIR)
    parser.add_argument("--exalandru-dir", type=Path, default=DEFAULT_EXALANDRU_DIR)
    parser.add_argument("--loader", type=Path, default=DEFAULT_LOADER_PATH)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    report = run_audit(
        args.model_dir,
        radixark_dir=args.radixark_dir,
        exalandru_dir=args.exalandru_dir,
        loader_path=args.loader,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for name, section in report.items():
            if name == "ok":
                continue
            print(f"{name}: {section['path']}")
            for check in section["checks"]:
                detail = json.dumps(check["detail"], sort_keys=True)
                print(f"  {'PASS' if check['ok'] else 'FAIL'}  {check['name']:<26} {detail}")
        print(f"audit: {'PASS' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1
