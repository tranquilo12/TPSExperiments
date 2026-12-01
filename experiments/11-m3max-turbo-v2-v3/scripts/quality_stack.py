"""Load the archived Experiment 11 configuration for candidate measurements."""
import gzip
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

EXPERIMENT = Path(__file__).resolve().parents[1]
REPLAY = EXPERIMENT / "runs/20261130T1740Z-code-replay.json.gz"


def load_v3():
    from mlx_dspark import inkling_turbo
    from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
    from mlx_dspark.load import load_dflash, load_target
    from replay_code import DRAFTER_REPO, TARGET_REPO, set_arm

    with gzip.open(REPLAY, "rt") as stream:
        replay = json.load(stream)
    os.environ.update(MLX_DSPARK_INKLING_TURBO="1", MLX_DSPARK_INKLING_TURBO_PRECISION="qvgo8",
                      MLX_DSPARK_DRAFTER_Q8="1", MLX_DSPARK_DCUT="1", MLX_DSPARK_SMART_LOOKUP="0",
                      MLX_DSPARK_INKLING_MXFP8_TO_NVFP4="0")
    set_arm("v3")
    target_path = snapshot_download(TARGET_REPO, revision=replay["target_snapshot"], local_files_only=True)
    draft_path = snapshot_download(DRAFTER_REPO, revision=replay["drafter_snapshot"], local_files_only=True)
    target, tok = load_target(target_path, require_tap=True, kv_bits=0, target_bits=0)
    if not target.tree_ready() or target.inkling_turbo != replay["turbo"]:
        raise RuntimeError(f"Experiment 11 target configuration differs: {target.inkling_turbo}")
    draft, _ = load_dflash(draft_path, quantize=False, bits=4)
    draft.bind(target.model)
    if not inkling_turbo.install_turbo_drafter(draft) or getattr(draft.fc, "bits", None) != 8:
        raise RuntimeError("The 8-bit Turbo drafter did not load")
    apply_small_m(target, draft, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(target, target_repo=TARGET_REPO)
    apply_multirow_attn(target, draft)
    return target, tok, draft
