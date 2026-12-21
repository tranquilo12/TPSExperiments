"""Load the local Qwen4 target and either pinned DFlash 2 checkpoint."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_model

from .dflash2 import DFlash2DraftModel

HUB = Path.home() / ".cache/huggingface/hub"
TARGET = HUB / (
    "models--orcarouter--Qwen4-35B-A3B-abliterated-MLX/snapshots/"
    "63990e58ce78c2362c87aa97c7dceefa2e0858ce/Qwen4-35B-A3B-abliterated-MLX-43GB"
)
DRAFTS = {
    "bf16": HUB
    / (
        "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/"
        "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
    ),
    "8bit": HUB
    / (
        "models--exalandru--Qwen4-35B-A3B-Dflash2-MLX-8bit/snapshots/"
        "02723d99256e6e393e225d6d7f530c02131eff80"
    ),
}
EOS_IDS = (248046, 248044)
VOCAB_SIZE = 248320
MASK_ID = 248077


def load_target(path=TARGET):
    path = Path(path)
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("The Qwen4 experiments require the Metal GPU")
    generation = json.loads((path / "generation_config.json").read_text())
    if (
        tuple(generation["eos_token_id"]),
        generation["temperature"],
        generation["top_p"],
        generation["top_k"],
    ) != (EOS_IDS, 1.0, 0.95, 20):
        raise ValueError("Unexpected target sampling contract")
    model, _ = load_model(path)
    if model.args.text.vocab_size != VOCAB_SIZE:
        raise ValueError("Unexpected target vocabulary")
    model.eval()
    return model


def load_drafter(path, target):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    draft = DFlash2DraftModel(config)
    weights = mx.load(str(path / "model.safetensors"))
    for name in ("predecessor_codebook", "successor_codebook"):
        prefix = "candidate_selector." + name
        if prefix + ".weight" in weights:
            if any(prefix + ext in weights for ext in ("", ".scales", ".biases")):
                raise ValueError(f"Unexpected codebook format at {prefix}")
            weights[prefix] = weights.pop(prefix + ".weight")
        table = weights[prefix]
        if table.dtype != mx.bfloat16 or table.shape != (VOCAB_SIZE, 256):
            raise ValueError(f"Unexpected codebook dtype or shape at {prefix}")
    if quant := config.get("quantization"):
        nn.quantize(
            draft,
            group_size=quant["group_size"],
            bits=quant["bits"],
            mode=quant.get("mode", "affine"),
            class_predicate=lambda p, m: hasattr(m, "to_quantized")
            and p + ".scales" in weights,
        )
    draft.load_weights(list(weights.items()), strict=True)
    draft.eval()
    mx.eval(draft.parameters())
    draft.embed_tokens = target.model.embed_tokens
    draft.lm_head = target.lm_head
    return draft
