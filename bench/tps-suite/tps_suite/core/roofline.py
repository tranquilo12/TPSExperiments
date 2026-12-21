"""Memory-bandwidth roofline for Qwen4-35B-A3B (6-bit MoE) plus DFlash 2 on M3 Max.

The model counts bytes read for each forward pass and divides by the sustained
bandwidth. Routed-expert, ``lm_head`` and drafter terms follow from tensor shapes.
The other target terms are the Phase 0 plan budget. No term is a measurement of
throughput, and every result is an upper bound.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

BANDWIDTH_GB_S = 329.1

# Target structure (config.json and safetensors headers).
N_LAYERS = 40
N_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
HIDDEN_SIZE = 2048
EXPERT_HIDDEN = 512
VOCAB_SIZE = 248_320
MOE_BITS = 6
LM_HEAD_BITS = 6
GROUP_SIZE = 64

# Phase 0 plan budget for the terms that do not follow from one tensor shape.
FIXED_TARGET_BYTES = {
    "gdn_30l_8b": 1_076_000_000,
    "hyper_connections_81": 366_000_000,
    "qsa_10l_8b": 304_000_000,
    "shared_state_ple": 324_000_000,
}

# Planning value for the expert union at M=8. Experiment 16 must measure u(M).
PLANNED_UNION_U_M8 = 36

# DFlash 2 tensor payload bytes (file size minus safetensors header).
CODEBOOK_BYTES = 2 * VOCAB_SIZE * 256 * 2  # two dense BF16 codebooks
DRAFTER_BYTES = {
    "bf16": 790_317_568,  # RadixArk, 81 BF16 tensors
    "q8": 539_150_848,  # exalandru, 8-bit linears
}
FRSPEC_ROWS = 65_536


def quantized_linear_bytes(out_dim: int, in_dim: int, bits: int, group_size: int = GROUP_SIZE) -> int:
    """Bytes of one quantized linear: packed weights plus BF16 scales and biases."""
    weights = out_dim * in_dim * bits // 8
    scales_and_biases = out_dim * (in_dim // group_size) * 2 * 2
    return weights + scales_and_biases


def expert_bytes(bits: int = MOE_BITS) -> int:
    """Bytes of one routed expert (gate, up and down projections) in one layer."""
    gate_up = 2 * quantized_linear_bytes(EXPERT_HIDDEN, HIDDEN_SIZE, bits)
    down = quantized_linear_bytes(HIDDEN_SIZE, EXPERT_HIDDEN, bits)
    return gate_up + down


def lm_head_bytes(rows: int = VOCAB_SIZE) -> int:
    """Bytes of the quantized output head restricted to ``rows`` vocabulary rows."""
    if not 0 < rows <= VOCAB_SIZE:
        raise ValueError(f"rows must be in (0, {VOCAB_SIZE}], got {rows}")
    return quantized_linear_bytes(rows, HIDDEN_SIZE, LM_HEAD_BITS)


def routed_moe_bytes(expert_loads: int) -> int:
    """Bytes read by the routed experts when each layer loads ``expert_loads``."""
    return N_LAYERS * expert_loads * expert_bytes()


def active_bytes_m1() -> dict[str, int]:
    """Active byte budget of one single-token target forward pass."""
    budget = dict(FIXED_TARGET_BYTES)
    budget["routed_moe_6b"] = routed_moe_bytes(EXPERTS_PER_TOKEN)
    budget["lm_head_248k"] = lm_head_bytes()
    return budget


def time_ms(n_bytes: float, bandwidth_gb_s: float = BANDWIDTH_GB_S) -> float:
    """Milliseconds needed to read ``n_bytes`` at the sustained bandwidth."""
    if bandwidth_gb_s <= 0:
        raise ValueError("bandwidth must be positive")
    return n_bytes / (bandwidth_gb_s * 1e9) * 1000.0


def verify_bytes(m: int, *, u: int | None = None) -> int:
    """Bytes of one target verify pass over ``m`` positions.

    With ``u`` omitted the experts are read unmerged (``m * 8`` loads for each
    layer). With ``u`` given, each layer loads only the ``u`` unique experts.
    All other terms are read once, independent of ``m``.
    """
    if m < 1:
        raise ValueError("m must be at least 1")
    unmerged = m * EXPERTS_PER_TOKEN
    loads = unmerged if u is None else u
    if u is not None and not EXPERTS_PER_TOKEN <= u <= min(unmerged, N_EXPERTS):
        raise ValueError(f"u must be in [{EXPERTS_PER_TOKEN}, {min(unmerged, N_EXPERTS)}] for m={m}, got {u}")
    others = sum(active_bytes_m1().values()) - routed_moe_bytes(EXPERTS_PER_TOKEN)
    return others + routed_moe_bytes(loads)


def drafter_bytes(variant: str, *, head_rows: int = VOCAB_SIZE, row_gathered: bool = True) -> int:
    """Bytes of one DFlash 2 draft pass, including the shared ``lm_head``.

    A row-gathered selector reads only a few codebook rows (under 0.1 MB), which
    this model ignores. A dense selector reads both codebooks in full.
    """
    if variant not in DRAFTER_BYTES:
        raise ValueError(f"unknown drafter variant {variant!r}; use one of {sorted(DRAFTER_BYTES)}")
    total = DRAFTER_BYTES[variant] - CODEBOOK_BYTES + lm_head_bytes(head_rows)
    return total if row_gathered else total + CODEBOOK_BYTES


def break_even_acceptance(t_verify_ms: float, t_draft_ms: float, t_stock_m1_ms: float) -> float:
    """Accepted tokens for each cycle needed to equal stock single-token decode."""
    if min(t_verify_ms, t_stock_m1_ms) <= 0 or t_draft_ms < 0:
        raise ValueError("verify and stock times must be positive; draft time non-negative")
    return (t_verify_ms + t_draft_ms) / t_stock_m1_ms


def roofline_capture(
    measured_tps: float,
    E_meas: float,  # noqa: N803 - the paper symbol for measured acceptance
    t_verify_roof_ms: float,
    t_draft_roof_ms: float,
) -> float:
    """Fraction (kappa) of the roofline throughput that a measurement reaches."""
    cycle_ms = t_verify_roof_ms + t_draft_roof_ms
    if measured_tps < 0 or E_meas <= 0 or cycle_ms <= 0:
        raise ValueError("measured_tps must be >= 0, E_meas and the cycle time must be > 0")
    return measured_tps / (E_meas * 1000.0 / cycle_ms)


def build_report(
    *, bandwidth_gb_s: float = BANDWIDTH_GB_S, m: int = 8, u: int | None = None
) -> dict[str, Any]:
    """Assemble the roofline tables for one bandwidth, draft width and union."""
    budget = active_bytes_m1()
    total_m1 = sum(budget.values())
    if u is None:
        u = PLANNED_UNION_U_M8 if m == 8 else min(m * EXPERTS_PER_TOKEN, N_EXPERTS)
    t_stock = time_ms(total_m1, bandwidth_gb_s)
    stock_verify = verify_bytes(m)
    union_verify = verify_bytes(m, u=u)
    t_verify = time_ms(union_verify, bandwidth_gb_s)
    drafters = {}
    for name, variant, rows in (
        ("bf16_full_head", "bf16", VOCAB_SIZE),
        ("q8_full_head", "q8", VOCAB_SIZE),
        ("q8_frspec_65536", "q8", FRSPEC_ROWS),
    ):
        n_bytes = drafter_bytes(variant, head_rows=rows)
        t_draft = time_ms(n_bytes, bandwidth_gb_s)
        drafters[name] = {
            "gb": n_bytes / 1e9,
            "ms": t_draft,
            "break_even_acceptance": break_even_acceptance(t_verify, t_draft, t_stock),
        }
    return {
        "bandwidth_gb_s": bandwidth_gb_s,
        "m1": {
            "bytes": budget,
            "gb": total_m1 / 1e9,
            "ms": t_stock,
            "tok_per_s": 1000.0 / t_stock,
        },
        "verify": {
            "m": m,
            "u": u,
            "stock_unmerged_gb": stock_verify / 1e9,
            "stock_unmerged_ms": time_ms(stock_verify, bandwidth_gb_s),
            "union_gb": union_verify / 1e9,
            "union_ms": t_verify,
        },
        "drafter": drafters,
        "assumptions": [
            "upper bound from bytes read; kernel and arithmetic time are not included",
            "break-even acceptance = (verify ms + draft ms) / stock M=1 ms",
            f"u(M=8)={PLANNED_UNION_U_M8} is a planning value, not a measurement",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: print the roofline tables as text or JSON."""
    parser = argparse.ArgumentParser(prog="tps_suite roofline", description=__doc__.splitlines()[0])
    parser.add_argument("--bandwidth", type=float, default=BANDWIDTH_GB_S, help="sustained GB/s")
    parser.add_argument("--m", type=int, default=8, help="verify width")
    parser.add_argument("--u", type=int, default=None, help="unique experts for each layer")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    try:
        report = build_report(bandwidth_gb_s=args.bandwidth, m=args.m, u=args.u)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    m1, verify = report["m1"], report["verify"]
    print(f"bandwidth {report['bandwidth_gb_s']:.1f} GB/s")
    print(f"M=1   {m1['gb']:.3f} GB  {m1['ms']:.2f} ms  {m1['tok_per_s']:.1f} tok/s")
    print(f"M={verify['m']}   unmerged {verify['stock_unmerged_gb']:.2f} GB  {verify['stock_unmerged_ms']:.2f} ms")
    print(f"M={verify['m']}   u={verify['u']}     {verify['union_gb']:.2f} GB  {verify['union_ms']:.2f} ms")
    for name, row in report["drafter"].items():
        print(f"draft {name:<16} {row['ms']:.2f} ms  break-even E {row['break_even_acceptance']:.2f}")
    return 0
