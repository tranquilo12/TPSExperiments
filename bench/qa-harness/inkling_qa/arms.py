"""Chronological & ablation lineage registry of all Inkling-2-Mini optimization arms.

Every arm specifies its exact backend, environment controls, model/drafter loader arguments,
generation parameters, and whether the configuration is expected to be distributionally lossless
against the unmodified bf16 reference (`stock_mlx_bf16`).
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

TARGET_REPO = "thinkingmachines/Inkling-2-Mini"
DSPARK_REPO = "thinkingmachines/Inkling-2-Mini"
DFLASH2_REPO = "incoai/Inkling-2-Mini-DFlash2"

LLAMA_B12629_BIN = Path.home() / ".local/share/llama.cpp/b12629/llama-server"
LLAMA_B12651_BIN = Path.home() / ".unsloth/llama.cpp/llama-server"

GGUF_OFFICIAL_UD_Q4KM_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/Inkling-2-Mini-UD-Q4_K_M.gguf"
)
GGUF_DSPARK_OLD_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/dspark-Inkling-2-Mini-Q8_0_Old.gguf"
)
GGUF_UNCENSORED_AD_Q4K_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/models--AtomicChat--Inkling-2-Mini-Uncensored-GGUF/snapshots/*/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"
)

BackendKind = Literal["mlx_stock", "mlx_dspark", "llama_server"]


def resolve_first_glob(pattern: str) -> str | None:
    """Return the newest sorted path matching `pattern`, or None if absent."""
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


@dataclass(frozen=True)
class ArmSpec:
    """Declarative specification for one optimization step / control arm."""

    arm_id: str
    stage_order: int
    phase: str
    label: str
    backend: BackendKind
    description: str
    expected_lossless: bool
    supports_kl: bool
    env: dict[str, str] = field(default_factory=dict)
    loader_kwargs: dict[str, Any] = field(default_factory=dict)
    gen_kwargs: dict[str, Any] = field(default_factory=dict)


def _base_mlx_env(**overrides: str) -> dict[str, str]:
    """Return clean isolated MLX env defaults with deterministic offline safety."""
    env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MLX_DSPARK_INKLING_FUSED": "1",
        "MLX_DSPARK_INKLING_FAST_HEAD": "1",
        "MLX_DSPARK_INKLING_GROUPED_MOE": "1",
        "MLX_DSPARK_INKLING_KV_CACHE": "1",
        "MLX_DSPARK_INKLING_MASK": "1",
        "MLX_DSPARK_INKLING_VERIFY_ATTN": "1",
        "MLX_DSPARK_INKLING_WIDE_ROWS": "1",
        "MLX_DSPARK_INKLING_CHUNK_ROWS": "1",
        "MLX_DSPARK_INKLING_EXPERT_VIEWS": "1",
        "MLX_DSPARK_INKLING_TURBO": "0",
        "MLX_DSPARK_INKLING_TURBO_PRECISION": "bf16",
        "MLX_DSPARK_DRAFTER_Q8": "0",
        "MLX_DSPARK_FRSPEC": "0",
        "MLX_DSPARK_METAL_TREE": "0",
        "MLX_DSPARK_DCUT": "0",
        "MLX_DSPARK_SAMPLED_TREE": "0",
        "MLX_DSPARK_SMART_LOOKUP": "0",
        "MLX_DSPARK_INKLING_MXFP8_TO_NVFP4": "0",
        "MLX_DSPARK_INKLING_KV_BITS": "0",
    }
    env.update(overrides)
    return env


def _build_arms() -> dict[str, ArmSpec]:
    arms_list: list[ArmSpec] = [
        ArmSpec(
            arm_id="stock_mlx_bf16",
            stage_order=0,
            phase="0. Reference Anchor",
            label="Stock mlx-vlm (bf16, no fused, no drafter)",
            backend="mlx_stock",
            description=(
                "Unmodified released bf16 Inkling-2-Mini executed directly via mlx_vlm "
                "stock forward. Ground-truth anchor for accuracy, diff, KL, and Stock Oracle NLL."
            ),
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_FUSED="0",
                MLX_DSPARK_INKLING_FAST_HEAD="0",
                MLX_DSPARK_INKLING_EXPERT_VIEWS="0",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "none",
                "drafter_repo": None,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": None,
                "tree": None,
                "sampled_tree": False,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="gguf_b12629_ud_q4km_ngram",
            stage_order=1,
            phase="1. GGUF Baselines",
            label="llama.cpp b12629 (UD-Q4_K_M + q4_0 KV + ngram-mod)",
            backend="llama_server",
            description="Starting Unsloth Desktop llama.cpp b12629 baseline on official Inkling-2-Mini-UD-Q4_K_M.",
            expected_lossless=False,
            supports_kl=False,
            env={},
            loader_kwargs={
                "gguf_bin": str(LLAMA_B12629_BIN),
                "gguf_model": GGUF_OFFICIAL_UD_Q4KM_GLOB,
                "gguf_drafter": None,
                "gguf_extra_args": [
                    "--cache-type-k", "q4_0",
                    "--cache-type-v", "q4_0",
                    "--flash-attn", "on",
                    "--n-gpu-layers", "all",
                    "--no-mmproj-auto",
                    "--no-context-shift",
                    "--jinja",
                    "--spec-type", "ngram-mod",
                    "-c", "65536",
                    "--parallel", "1",
                ],
            },
            gen_kwargs={},
        ),
        ArmSpec(
            arm_id="gguf_b12651_ud_q4km_dspark",
            stage_order=2,
            phase="1. GGUF Baselines",
            label="llama.cpp b12651 (UD-Q4_K_M + DSpark n_max=2)",
            backend="llama_server",
            description="Updated Unsloth llama.cpp b12651 with fused Q8_0 DSpark drafter (n_max=2).",
            expected_lossless=False,
            supports_kl=False,
            env={},
            loader_kwargs={
                "gguf_bin": str(LLAMA_B12651_BIN),
                "gguf_model": GGUF_OFFICIAL_UD_Q4KM_GLOB,
                "gguf_drafter": GGUF_DSPARK_OLD_GLOB,
                "gguf_extra_args": [
                    "--cache-type-k", "q4_0",
                    "--cache-type-v", "q4_0",
                    "--flash-attn", "on",
                    "--n-gpu-layers", "all",
                    "--no-mmproj-auto",
                    "--no-context-shift",
                    "--jinja",
                    "--n-gpu-layers-draft", "all",
                    "--spec-type", "draft-dspark",
                    "--spec-draft-n-max", "2",
                    "-c", "65536",
                    "--parallel", "1",
                ],
            },
            gen_kwargs={},
        ),
        ArmSpec(
            arm_id="fused_bf16_no_draft",
            stage_order=3,
            phase="2. MLX Fused Metal & Drafters",
            label="mlx-dspark Fused Metal (bf16, no drafter)",
            backend="mlx_dspark",
            description="Isolates Fused Metal kernels + SinkKVCache + fast bf16 head without speculative decoding.",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "none",
                "drafter_repo": None,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": None,
                "tree": None,
                "sampled_tree": False,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="fused_bf16_dspark",
            stage_order=4,
            phase="2. MLX Fused Metal & Drafters",
            label="mlx-dspark Fused Metal (bf16) + DSpark (cap=5)",
            backend="mlx_dspark",
            description="Fused Metal bf16 target paired with Thinking Machines bundled DSpark head (cap=5).",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dspark",
                "drafter_repo": DSPARK_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 5,
                "tree": None,
                "sampled_tree": False,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="fused_bf16_dflash2",
            stage_order=5,
            phase="2. MLX Fused Metal & Drafters",
            label="mlx-dspark Fused Metal (bf16) + DFlash 2 (cap=7, tree=0)",
            backend="mlx_dspark",
            description="Fused Metal bf16 target with incoai DFlash 2 block-diffusion drafter and greedy tree verify.",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": False,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_cand_a_bf16",
            stage_order=6,
            phase="3. Turbo v1 Candidates (MegaMoE + QRSG + Sampled Tree)",
            label="Turbo Candidate A (bf16 + MegaMoE + QRSG + Sampled Tree)",
            backend="mlx_dspark",
            description="Untouched bf16 target with L2-MegaMoE C++ Primitive, QRSG packing, and T>0 sampled tree.",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="bf16",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_cand_b_head8",
            stage_order=7,
            phase="3. Turbo v1 Candidates (MegaMoE + QRSG + Sampled Tree)",
            label="Turbo Candidate B (head8 gs64 + MegaMoE + Sampled Tree)",
            backend="mlx_dspark",
            description="Candidate A + shared 8-bit gs64 lm_head with fp32 scales (-521 MB).",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="head8",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_cand_c_qvgo8",
            stage_order=8,
            phase="3. Turbo v1 Candidates (MegaMoE + QRSG + Sampled Tree)",
            label="Turbo Candidate C (head8 + qvgo8 gs32, k_proj bf16)",
            backend="mlx_dspark",
            description="Candidate B + 8-bit gs32 q/v/gate/o_proj with k_proj strictly preserved in bf16.",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_v2",
            stage_order=9,
            phase="4. Turbo v2 & Turbo v3",
            label="Turbo v2 (Cand C + Q8 drafter + flat D-cut + calibrations)",
            backend="mlx_dspark",
            description="Candidate C + Q8 DFlash 2 drafter + flat D-cut (tau_t0=0.25, tau_t1=0.12) + calibrations.",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_DRAFTER_Q8="1",
                MLX_DSPARK_FRSPEC="0",
                MLX_DSPARK_METAL_TREE="0",
                MLX_DSPARK_DCUT="1",
                MLX_DSPARK_DCUT_TAU_T0="0.25",
                MLX_DSPARK_DCUT_GAMMA_T0="1.0",
                MLX_DSPARK_DCUT_TAU_T1="0.12",
                MLX_DSPARK_DCUT_GAMMA_T1="1.0",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": True,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_v3",
            stage_order=10,
            phase="4. Turbo v2 & Turbo v3",
            label="Turbo v3 Live (FR-Spec 65k + Metal tree + depth D-cut)",
            backend="mlx_dspark",
            description=(
                "Current live default runtime: Turbo v2 + FR-Spec 65k shortlist, 1-launch Metal tree, "
                "MegaMoE v3, and depth-dependent D-cut (tau_t0=0.20/1.0, tau_t1=0.08/1.35)."
            ),
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_DRAFTER_Q8="1",
                MLX_DSPARK_FRSPEC="1",
                MLX_DSPARK_METAL_TREE="1",
                MLX_DSPARK_DCUT="1",
                MLX_DSPARK_DCUT_TAU_T0="0.20",
                MLX_DSPARK_DCUT_GAMMA_T0="1.0",
                MLX_DSPARK_DCUT_TAU_T1="0.08",
                MLX_DSPARK_DCUT_GAMMA_T1="1.35",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": True,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_v3_kv8",
            stage_order=11,
            phase="5. Opt-In Levers",
            label="Turbo v3 + Global KV8 (--kv-bits 8)",
            backend="mlx_dspark",
            description="Turbo v3 with 8-bit quantized global KV caches (-31% KV RAM at 16k).",
            expected_lossless=True,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_DRAFTER_Q8="1",
                MLX_DSPARK_FRSPEC="1",
                MLX_DSPARK_METAL_TREE="1",
                MLX_DSPARK_DCUT="1",
                MLX_DSPARK_DCUT_TAU_T0="0.20",
                MLX_DSPARK_DCUT_GAMMA_T0="1.0",
                MLX_DSPARK_DCUT_TAU_T1="0.08",
                MLX_DSPARK_DCUT_GAMMA_T1="1.35",
                MLX_DSPARK_SAMPLED_TREE="1",
                MLX_DSPARK_INKLING_KV_BITS="8",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 8,
                "target_bits": 0,
                "apply_calibrations": True,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="turbo_v3_nvfp4",
            stage_order=12,
            phase="5. Opt-In Levers",
            label="Turbo v3 + Opt-in MXFP8->NVFP4 (L20-23, lossy)",
            backend="mlx_dspark",
            description="Opt-in lossy lever converting layers 20..23 MXFP8 experts to NVFP4.",
            expected_lossless=False,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_DRAFTER_Q8="1",
                MLX_DSPARK_FRSPEC="1",
                MLX_DSPARK_METAL_TREE="1",
                MLX_DSPARK_DCUT="1",
                MLX_DSPARK_DCUT_TAU_T0="0.20",
                MLX_DSPARK_DCUT_GAMMA_T0="1.0",
                MLX_DSPARK_DCUT_TAU_T1="0.08",
                MLX_DSPARK_DCUT_GAMMA_T1="1.35",
                MLX_DSPARK_SAMPLED_TREE="1",
                MLX_DSPARK_INKLING_MXFP8_TO_NVFP4="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": True,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="ctrl_naive_tb8",
            stage_order=90,
            phase="6. Negative Controls",
            label="Negative Control: Naive 8-bit Target (target_bits=8, cap=3)",
            backend="mlx_dspark",
            description="Quantizes all target dense/attention projections including k_proj via target_bits=8.",
            expected_lossless=False,
            supports_kl=True,
            env=_base_mlx_env(),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 8,
                "apply_calibrations": False,
                "kproj_q8_ablation": False,
            },
            gen_kwargs={
                "max_draft_tokens": 3,
                "tree": 0,
                "sampled_tree": False,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="ctrl_cand_c_kproj8",
            stage_order=91,
            phase="6. Negative Controls",
            label="Negative Control: Cand C + k_proj 8-bit gs32",
            backend="mlx_dspark",
            description="Ablation proving k_proj quantization causes peak KL spikes and top-1 flips.",
            expected_lossless=False,
            supports_kl=True,
            env=_base_mlx_env(
                MLX_DSPARK_INKLING_TURBO="1",
                MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                MLX_DSPARK_SAMPLED_TREE="1",
            ),
            loader_kwargs={
                "target_repo": TARGET_REPO,
                "drafter_mode": "dflash",
                "drafter_repo": DFLASH2_REPO,
                "kv_bits": 0,
                "target_bits": 0,
                "apply_calibrations": False,
                "kproj_q8_ablation": True,
            },
            gen_kwargs={
                "max_draft_tokens": 7,
                "tree": 0,
                "sampled_tree": True,
                "lookup_drafts": False,
            },
        ),
        ArmSpec(
            arm_id="ctrl_gguf_b12629_uncensored",
            stage_order=92,
            phase="6. Negative Controls",
            label="Optional Exp 10 Ref: llama.cpp b12629 (Uncensored AD-Q4_K)",
            backend="llama_server",
            description="Exp 10 Unsloth Desktop reference checkpoint (AtomicChat Uncensored AD-Q4_K + ngram-mod).",
            expected_lossless=False,
            supports_kl=False,
            env={},
            loader_kwargs={
                "gguf_bin": str(LLAMA_B12629_BIN),
                "gguf_model": GGUF_UNCENSORED_AD_Q4K_GLOB,
                "gguf_drafter": None,
                "gguf_extra_args": [
                    "--cache-type-k", "q4_0",
                    "--cache-type-v", "q4_0",
                    "--flash-attn", "on",
                    "--n-gpu-layers", "all",
                    "--no-mmproj-auto",
                    "--no-context-shift",
                    "--jinja",
                    "--spec-type", "ngram-mod",
                    "-c", "65536",
                    "--parallel", "1",
                ],
            },
            gen_kwargs={},
        ),
    ]
    return {a.arm_id: a for a in arms_list}


ARMS: dict[str, ArmSpec] = _build_arms()

ARM_SUITES: dict[str, tuple[str, ...]] = {
    "journey": (
        "stock_mlx_bf16",
        "gguf_b12629_ud_q4km_ngram",
        "gguf_b12651_ud_q4km_dspark",
        "fused_bf16_no_draft",
        "fused_bf16_dspark",
        "fused_bf16_dflash2",
        "turbo_cand_a_bf16",
        "turbo_cand_b_head8",
        "turbo_cand_c_qvgo8",
        "turbo_v2",
        "turbo_v3",
    ),
    "full": (
        "stock_mlx_bf16",
        "gguf_b12629_ud_q4km_ngram",
        "gguf_b12651_ud_q4km_dspark",
        "fused_bf16_no_draft",
        "fused_bf16_dspark",
        "fused_bf16_dflash2",
        "turbo_cand_a_bf16",
        "turbo_cand_b_head8",
        "turbo_cand_c_qvgo8",
        "turbo_v2",
        "turbo_v3",
        "turbo_v3_kv8",
        "turbo_v3_nvfp4",
        "ctrl_naive_tb8",
        "ctrl_cand_c_kproj8",
    ),
    "endpoints": (
        "stock_mlx_bf16",
        "gguf_b12629_ud_q4km_ngram",
        "fused_bf16_dflash2",
        "turbo_cand_c_qvgo8",
        "turbo_v3",
        "turbo_v3_nvfp4",
        "ctrl_naive_tb8",
    ),
    "mlx_only": (
        "stock_mlx_bf16",
        "fused_bf16_no_draft",
        "fused_bf16_dspark",
        "fused_bf16_dflash2",
        "turbo_cand_a_bf16",
        "turbo_cand_b_head8",
        "turbo_cand_c_qvgo8",
        "turbo_v2",
        "turbo_v3",
        "turbo_v3_kv8",
        "turbo_v3_nvfp4",
        "ctrl_naive_tb8",
        "ctrl_cand_c_kproj8",
    ),
}


def resolve_arm_list(suite: str | None = None, arm_ids: list[str] | None = None) -> list[ArmSpec]:
    """Resolve a suite name or explicit list of arm IDs into ordered ArmSpec objects."""
    if arm_ids:
        unknown = [aid for aid in arm_ids if aid not in ARMS]
        if unknown:
            raise KeyError(f"Unknown arm ID(s): {unknown}. Available: {list(ARMS)}")
        specs = [ARMS[aid] for aid in arm_ids]
    else:
        sname = suite or "journey"
        if sname not in ARM_SUITES:
            raise KeyError(f"Unknown suite {sname!r}. Available: {list(ARM_SUITES)}")
        specs = [ARMS[aid] for aid in ARM_SUITES[sname]]

    # Always ensure stock_mlx_bf16 runs first if included so reference artifacts exist early.
    specs.sort(key=lambda a: (0 if a.arm_id == "stock_mlx_bf16" else 1, a.stage_order))
    return specs


def _hf_snapshot_exists(repo_id: str) -> tuple[bool, str]:
    """Check whether a HuggingFace model snapshot exists in local cache without loading weights."""
    slug = repo_id.replace("/", "--")
    snaps = sorted(glob.glob(str(Path.home() / f".cache/huggingface/hub/models--{slug}/snapshots/*")))
    for s in reversed(snaps):
        p = Path(s)
        if p.is_dir() and (p / "config.json").is_file():
            return True, str(p)
    return False, f"missing cached snapshot for {repo_id}"


def check_arm_availability(arm: ArmSpec) -> tuple[bool, str]:
    """Verify local binaries/checkpoints exist for `arm` without loading model weights into RAM."""
    if arm.backend == "llama_server":
        bin_path = Path(arm.loader_kwargs["gguf_bin"])
        if not bin_path.is_file():
            return False, f"missing llama-server binary: {bin_path}"
        model_pat = arm.loader_kwargs["gguf_model"]
        model_path = resolve_first_glob(model_pat)
        if not model_path or not Path(model_path).is_file():
            return False, f"missing GGUF model matching {model_pat}"
        drafter_pat = arm.loader_kwargs.get("gguf_drafter")
        if drafter_pat:
            drafter_path = resolve_first_glob(drafter_pat)
            if not drafter_path or not Path(drafter_path).is_file():
                return False, f"missing GGUF drafter matching {drafter_pat}"
            return True, f"bin={bin_path.name}, model={Path(model_path).name}, drafter={Path(drafter_path).name}"
        return True, f"bin={bin_path.name}, model={Path(model_path).name}"

    target_repo = arm.loader_kwargs["target_repo"]
    ok_t, msg_t = _hf_snapshot_exists(target_repo)
    if not ok_t:
        return False, msg_t

    drafter_mode = arm.loader_kwargs.get("drafter_mode", "none")
    drafter_repo = arm.loader_kwargs.get("drafter_repo")
    if drafter_mode != "none" and drafter_repo:
        ok_d, msg_d = _hf_snapshot_exists(drafter_repo)
        if not ok_d:
            return False, msg_d
        return True, f"target={Path(msg_t).name}, drafter={Path(msg_d).name}"
    return True, f"target={Path(msg_t).name}"
