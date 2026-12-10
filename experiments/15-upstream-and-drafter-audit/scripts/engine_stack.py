"""Load the locked Turbo v3 stack (target + incoai DFlash 2 drafter) inside a worker process.

Same steps as Exp 14 benchmark.stack(), minus its live-checkout assertion. The caller must
already run with PYTHONPATH=<tree>/src; assert_engine() checks it.
"""

from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402


def load_stack(run: Path, key: str, tree: str):
    engine_file = C.assert_engine(tree)
    from mlx_dspark import inkling_turbo
    from mlx_dspark.load import load_dflash, load_target

    cal = import_module("mlx_dspark.calibrate")
    cal.CACHE_DIR = str(run / "calibration")
    assert Path(cal.CACHE_DIR, "calibration.json").is_file()
    repo, rev = C.TARGETS[key]
    target, tok = load_target(C.snapshot(repo, rev), require_tap=True, kv_bits=0, target_bits=0)
    draft, _ = load_dflash(C.snapshot(*C.DRAFTER), quantize=False)
    draft.bind(target.model)
    assert inkling_turbo.install_turbo_drafter(draft) and draft.fc.bits == 8
    target.inkling_turbo["drafter_turbo"] = True
    assert target.tree_ready() and target.inkling_turbo["mega_moe_v3"]
    assert target.inkling_turbo["precision"] == "qvgo8"
    cal.apply_small_m(target, draft, target_repo=repo, drafter_repo=C.DRAFTER[0])
    cal.apply_sdpa_split(target, target_repo=repo)
    cal.apply_multirow_attn(target, draft)
    return target, tok, draft, engine_file


def chat_ids(tok, prompt: str, channel: str) -> list[int]:
    """Exp 14 rollout format: effort none + visible opener, or effort high (natural channel)."""
    visible = channel == "visible"
    text = tok.apply_chat_template(
        [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True,
        reasoning_effort="none" if visible else "high",
    )
    opener = "<|message_model|><|content_text|>" if visible else ""
    return list(tok.encode(text + opener))
