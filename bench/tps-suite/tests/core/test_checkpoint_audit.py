"""Tests for the checkpoint audit, on small synthetic safetensors files."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from tps_suite.core import checkpoint_audit as audit

TEMPLATE = """{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
"""


def bf16(values: list[float]) -> bytes:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32) >> 16
    return bits.astype("<u2").tobytes()


def write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a safetensors file from ``name -> (dtype, shape, payload)``."""
    header: dict = {"__metadata__": {"format": "test"}}
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
    blob = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(t[2] for t in tensors.values()))


@pytest.fixture(autouse=True)
def small_expectations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the real checkpoint shape to the synthetic one."""
    monkeypatch.setattr(audit, "EXPECTED_SHARDS", 2)
    monkeypatch.setattr(audit, "EXPECTED_HC_NORMS", 2)
    monkeypatch.setattr(audit, "CODEBOOK_SHAPE", [4, 2])
    monkeypatch.setitem(audit.DRAFTERS["bf16"], "tensors", 3)
    monkeypatch.setitem(audit.DRAFTERS["q8"], "tensors", 5)


def make_target(tmp_path: Path, *, norm: float = 1.0, prefix: str = "model.") -> Path:
    """A two-shard target inside a Hugging Face style repo layout."""
    repo = tmp_path / "models--x--y"
    (repo / "blobs").mkdir(parents=True)
    root = repo / "snapshots" / "abc" / "inner"
    names = [f"{prefix}layers.0.a.hc_norm.weight", f"{prefix}layers.1.a.hc_norm.weight"]
    for i, name in enumerate(names, 1):
        write_st(root / f"model-{i}.safetensors", {name: ("BF16", [4], bf16([norm] * 4))})
    index = {"weight_map": {n: f"model-{i}.safetensors" for i, n in enumerate(names, 1)}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "config.json").write_text("{}")
    (root / "tokenizer.json").write_text("{}")
    (root / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95, "eos_token_id": [1]})
    )
    (root / "tokenizer_config.json").write_text(json.dumps({"extra_special_tokens": ["<think>"]}))
    (root / "chat_template.jinja").write_text(TEMPLATE)
    return root


def make_drafters(tmp_path: Path) -> tuple[Path, Path]:
    dense = ("BF16", [4, 2], bf16([0.5] * 8))
    radix, exa = tmp_path / "radix", tmp_path / "exa"
    write_st(
        radix / "model.safetensors",
        {**{n: dense for n in audit.CODEBOOKS}, "norm.weight": ("BF16", [2], bf16([1, 1]))},
    )
    write_st(
        exa / "model.safetensors",
        {
            **{f"{n}.weight": dense for n in audit.CODEBOOKS},
            "fc.weight": ("U32", [2], np.arange(2, dtype="<u4").tobytes()),
            "fc.scales": ("BF16", [2], bf16([1, 1])),
            "fc.biases": ("BF16", [2], bf16([0, 0])),
        },
    )
    return radix, exa


@pytest.fixture(autouse=True)
def fake_payload_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    radix, exa = make_drafters(tmp_path)
    for variant, root in (("bf16", radix), ("q8", exa)):
        path = root / "model.safetensors"
        length, _ = audit.read_safetensors_header(path)
        monkeypatch.setitem(audit.DRAFTER_BYTES, variant, path.stat().st_size - 8 - length)


def by_name(section: dict) -> dict:
    return {c["name"]: c for c in section["checks"]}


def test_full_audit_passes(tmp_path: Path) -> None:
    root = make_target(tmp_path)
    loader = tmp_path / "checkpoint.py"
    loader.write_text("def sanitize(model, weights):\n" + audit._LOADER_FOLD_RULE)
    report = audit.run_audit(
        root.parent, radixark_dir=tmp_path / "radix", exalandru_dir=tmp_path / "exa", loader_path=loader
    )
    assert report["ok"], report
    checks = by_name(report["target"])
    assert checks["hc_norm_payload"]["detail"]["stored_convention"] == "1+w"
    assert checks["hc_norm_payload"]["detail"]["mean"] == 1.0
    assert checks["loader_fold_rule_source"]["detail"]["status"] == "match"
    reasoning = checks["reasoning_prefill"]["detail"]
    assert reasoning["template_source"] == "chat_template.jinja"
    assert reasoning["default_effort"] == "high" and reasoning["closes_think_when_off"]
    assert reasoning["reasoning_efforts"] == ["xhigh", "high", "low", "off"]
    assert reasoning["tokenizer_config"] == {
        "has_chat_template": False,
        "mentions_reasoning_effort": False,
        "mentions_think_tag": True,
    }


def test_embedded_template_wins(tmp_path: Path) -> None:
    root = make_target(tmp_path)
    (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE}))
    detail = by_name(audit.audit_target(root, loader_path=tmp_path / "none"))["reasoning_prefill"]["detail"]
    assert detail["template_source"] == "tokenizer_config.json"


def test_norms_near_zero_are_flagged(tmp_path: Path) -> None:
    root = make_target(tmp_path, norm=0.0)
    checks = by_name(audit.audit_target(root, loader_path=tmp_path / "none"))
    assert checks["norm_fold_rule"]["ok"]
    assert not checks["hc_norm_payload"]["ok"]
    assert checks["hc_norm_payload"]["detail"]["stored_convention"] == "raw_w"


def test_fold_prefix_and_loader_drift(tmp_path: Path) -> None:
    root = make_target(tmp_path, norm=0.0, prefix="model.language_model.")
    loader = tmp_path / "checkpoint.py"
    loader.write_text("fold = True\n")
    checks = by_name(audit.audit_target(root, loader_path=loader))
    assert checks["norm_fold_rule"]["detail"]["fold"] is True
    assert not checks["norm_fold_rule"]["ok"]
    # raw w with a fold is self-consistent.
    assert checks["hc_norm_payload"]["ok"]
    assert checks["loader_fold_rule_source"] == {
        "name": "loader_fold_rule_source",
        "ok": False,
        "detail": {"status": "drift", "path": str(loader)},
    }


def test_replay_fold_rule_cases() -> None:
    assert not audit.replay_fold_rule(["model.layers.0.x", "language_model.layers.0.x"])
    assert audit.replay_fold_rule(["language_model.a.ngram_embedding.shards.0.weight"])


def test_broken_symlink_truncation_and_incomplete_blob(tmp_path: Path) -> None:
    root = make_target(tmp_path)
    shard = root / "model-1.safetensors"
    shard.unlink()
    shard.symlink_to(tmp_path / "gone")
    other = root / "model-2.safetensors"
    other.write_bytes(other.read_bytes()[:-2])
    (tmp_path / "models--x--y" / "blobs" / "abc.incomplete").write_bytes(b"")
    checks = by_name(audit.audit_target(root, loader_path=tmp_path / "none"))
    assert not checks["shards_present"]["ok"]
    assert set(checks["shards_present"]["detail"]["broken"]) == {"model-1.safetensors", "model-2.safetensors"}
    assert checks["index_matches_headers"]["detail"]["missing_count"] == 2
    assert checks["no_incomplete_blobs"]["detail"] == {"incomplete": 1}
    assert "KeyError" in checks["hc_norm_payload"]["detail"]


def test_missing_blobs_dir_and_missing_model(tmp_path: Path) -> None:
    root = make_target(tmp_path)
    (tmp_path / "models--x--y" / "blobs").rmdir()
    checks = by_name(audit.audit_target(root, loader_path=tmp_path / "none"))
    assert not checks["no_incomplete_blobs"]["ok"]
    missing = audit.audit_target(tmp_path / "nothing")
    assert missing["checks"][0]["name"] == "model_index" and not missing["checks"][0]["ok"]


def test_resolve_model_dir_ambiguity(tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="found 2"):
        audit.resolve_model_dir(tmp_path)


@pytest.mark.parametrize(
    ("blob", "message"),
    [
        (b"123", "length prefix"),
        (struct.pack("<Q", 99) + b"{}", "does not fit"),
        (struct.pack("<Q", 2) + b"[]", "not a JSON object"),
    ],
)
def test_bad_headers(tmp_path: Path, blob: bytes, message: str) -> None:
    path = tmp_path / "bad.safetensors"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match=message):
        audit.read_safetensors_header(path)


def test_read_tensor_dtypes_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "t.safetensors"
    write_st(
        path,
        {
            "b": ("BF16", [3], bf16([1.0, -2.5, 0.5])),
            "h": ("F16", [2], np.array([0.25, 4.0], "<f2").tobytes()),
            "f": ("F32", [1], np.array([3.5], "<f4").tobytes()),
        },
    )
    length, header = audit.read_safetensors_header(path)
    assert audit.read_tensor(path, length, header["b"]).tolist() == [1.0, -2.5, 0.5]
    assert audit.read_tensor(path, length, header["h"]).tolist() == [0.25, 4.0]
    assert audit.read_tensor(path, length, header["f"]).tolist() == [3.5]
    assert audit.read_tensor(path, length, header["b"], max_elements=1).tolist() == [1.0]
    with pytest.raises(ValueError, match="unsupported dtype"):
        audit.read_tensor(path, length, {**header["b"], "dtype": "I8"})
    with pytest.raises(ValueError, match="does not match"):
        audit.read_tensor(path, length, {**header["b"], "shape": [4]})
    with pytest.raises(ValueError, match="truncated"):
        audit.read_tensor(path, length, {"dtype": "F32", "shape": [1], "data_offsets": [999, 1003]})


def test_drafter_failures(tmp_path: Path) -> None:
    dense = ("BF16", [4, 2], bf16([0.0] * 8))
    root = tmp_path / "bad"
    write_st(
        root / "model.safetensors",
        {
            **{f"{n}.weight": dense for n in audit.CODEBOOKS},
            "fc.weight": ("U32", [2], np.zeros(2, "<u4").tobytes()),
            "other.scales": ("BF16", [1], bf16([1])),
        },
    )
    checks = by_name(audit.audit_drafter(root, "q8"))
    assert not any(c["ok"] for c in checks.values())
    assert checks["quantized_layout"]["detail"]["missing_scales"] == ["fc"]
    assert checks["quantized_layout"]["detail"]["stray_scales"] == ["other.scales"]
    missing = audit.audit_drafter(tmp_path / "nothing", "bf16")
    assert missing["checks"][0]["name"] == "header"


def test_main_text_json_and_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = make_target(tmp_path)
    args = [
        "--model-dir", str(root),
        "--radixark-dir", str(tmp_path / "radix"),
        "--exalandru-dir", str(tmp_path / "exa"),
        "--loader", str(tmp_path / "none"),
    ]
    assert audit.main(args) == 0
    assert "audit: PASS" in capsys.readouterr().out
    assert audit.main(["audit", *args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    (root / "tokenizer.json").unlink()
    assert audit.main(args) == 1
    assert "FAIL  tokenizer_json" in capsys.readouterr().out
