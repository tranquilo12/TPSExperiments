"""Replay the two greedy code prompts on the two Experiment 11 arms."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_dspark import inkling_turbo
from mlx_dspark.calibrate import apply_multirow_attn, apply_sdpa_split, apply_small_m
from mlx_dspark.generate import dflash_generate
from mlx_dspark.load import load_target, load_dflash

from bench_m3max_turbo2 import TARGET_REPO, DRAFTER_REPO, build_throughput_prompts, format_prompt

EXPERIMENT = Path(__file__).resolve().parents[1]
RUNTIME = EXPERIMENT.parents[1] / "mlx-dspark"
CASES = ("short_code", "long_code")


def set_arm(arm):
    v3 = arm == "v3"
    settings = {
        "MLX_DSPARK_FRSPEC": "1" if v3 else "0",
        "MLX_DSPARK_METAL_TREE": "1" if v3 else "0",
        "MLX_DSPARK_DCUT_TAU_T0": "0.20" if v3 else "0.25",
        "MLX_DSPARK_DCUT_GAMMA_T0": "1.0",
        "MLX_DSPARK_DCUT_TAU_T1": "0.08" if v3 else "0.12",
        "MLX_DSPARK_DCUT_GAMMA_T1": "1.35" if v3 else "1.0",
    }
    os.environ.update(settings)
    return settings


def main(output):
    os.environ.update(MLX_DSPARK_FRSPEC="1", MLX_DSPARK_DRAFTER_Q8="1",
                      MLX_DSPARK_DCUT="1", MLX_DSPARK_SMART_LOOKUP="0",
                      MLX_DSPARK_INKLING_MXFP8_TO_NVFP4="0")
    target_path = snapshot_download(TARGET_REPO, local_files_only=True)
    draft_path = snapshot_download(DRAFTER_REPO, local_files_only=True)
    archive = json.loads((EXPERIMENT / "runs/m3max_turbo3_final.json").read_text())
    target, tok = load_target(target_path, require_tap=True, kv_bits=0, target_bits=0)
    if not target.tree_ready() or target.inkling_turbo != archive["turbo"]:
        raise RuntimeError(f"Target setup differs from Experiment 11: {target.inkling_turbo}")
    draft, _ = load_dflash(draft_path, quantize=False, bits=4)
    draft.bind(target.model)
    inkling_turbo.install_turbo_drafter(draft)
    apply_small_m(target, draft, target_repo=TARGET_REPO, drafter_repo=DRAFTER_REPO)
    apply_sdpa_split(target, target_repo=TARGET_REPO)
    apply_multirow_attn(target, draft)

    texts = build_throughput_prompts()
    prompts = {name: format_prompt(tok, texts[name]) for name in CASES}
    rows = []
    settings = {}
    for arm in ("v2", "v3"):
        settings[arm] = set_arm(arm)
        for name, prompt in prompts.items():
            result = dflash_generate(target, tok, draft, prompt_ids=prompt, max_new_tokens=256,
                                     max_draft_tokens=7, temperature=0.0, tree=0, lookup_drafts=False)
            ids = list(result.token_ids)
            rows.append(dict(arm=arm, workload=name, temp=0.0, seed=None, prompt_ids=prompt, ids=ids))
            print(arm, name, len(ids), "output tokens", flush=True)

    splits = {}
    for name in CASES:
        a, b = [row["ids"] for row in rows if row["workload"] == name]
        k = next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), None)
        if k is None and len(a) != len(b):
            k = min(len(a), len(b))
        pieces = {}
        if k is not None:
            for arm, ids in (("v2", a), ("v3", b)):
                pieces[arm] = tok.decode(ids[k:k+1]) if k < len(ids) else None
        splits[name] = dict(first_diff_index=k, token_text=pieces,
                            archived_index=archive["t0_summary"]["match_stats"][name]["first_diff_pos"])

    def git(*args):
        return subprocess.check_output(["git", "-C", str(RUNTIME), *args])

    data = dict(timestamp=datetime.now(timezone.utc).isoformat(), rows=rows, splits=splits,
                turbo=target.inkling_turbo, settings=settings, target_snapshot=Path(target_path).name,
                drafter_snapshot=Path(draft_path).name, runtime_head=git("rev-parse", "HEAD").decode().strip(),
                runtime_diff_sha256=hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest(),
                architecture=mx.device_info()["architecture"],
                versions={p: version(p) for p in ("mlx", "mlx-vlm", "mlx-dspark")})
    with gzip.open(output, "xt") as stream:
        json.dump(data, stream)
    print(json.dumps(splits), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh .json.gz file for the stock oracle")
    main(parser.parse_args().output)
