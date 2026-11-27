"""Isolated DFlash experiment worker. Output is an append-only JSONL evidence log."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

TARGET_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DRAFT_REVISION = "4f9088ea66c21f2b99ed657d1941c306b03e84d2"
ARMS = {"fixed7": 7, "fixed5": 5, "lagged": 7, "auto": None}


class LaggedController:
    def __init__(self):
        self.cap = 7
        self.history = deque(maxlen=4)

    def set_depth(self, depth):
        pass

    def update(self, accepted, offered):
        if offered <= 0:
            raise ValueError("A neural round must offer at least one token")
        self.history.append(accepted / offered)
        if len(self.history) == 4:
            mean = sum(self.history) / 4
            if mean <= .50:
                self.cap = 5
            elif mean >= .75:
                self.cap = 7


def resolved_settings(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    return {"max_draft_tokens": 7 if arm == "lagged" else ARMS[arm],
            "tree": 0, "lookup_drafts": False, "top_p": 1.0, "top_k": 0}


def generate(target, tokenizer, drafter, row, auto_template=None):
    """Use this same function for timing and quality generation."""
    from mlx_dspark.generate import dflash_generate, encode_messages
    from .tasks import THROUGHPUT_PROMPTS

    if "prompt_ids" in row:
        ids = list(row["prompt_ids"])
    else:
        messages = row.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": THROUGHPUT_PROMPTS[row["workload"]]}]
        ids = encode_messages(tokenizer, messages, reasoning_effort=row.get("reasoning_effort", "high"))
    arm = row["arm"]
    controller = LaggedController() if arm == "lagged" else copy.deepcopy(auto_template) if arm == "auto" else None
    if arm == "auto" and controller is None:
        raise ValueError("Stock auto requires a calibrated controller")
    rounds = []
    result = dflash_generate(target, tokenizer, drafter, prompt_ids=ids,
        max_new_tokens=int(row["budget"]), temperature=float(row["temp"]),
        seed=int(row["seed"]), cap_controller=controller,
        on_round=lambda **event: rounds.append(event), **resolved_settings(arm))
    return result, ids, rounds


def environment(server):
    from mlx_dspark.roofline import system_memory
    data = {"time": datetime.now(timezone.utc).isoformat(), "memory": system_memory()}
    for endpoint in ("health", "metrics"):
        try:
            with urlopen(server.rstrip("/") + "/" + endpoint, timeout=5) as response:
                body = response.read().decode()
                try:
                    data[endpoint] = json.loads(body)
                except ValueError:
                    data[endpoint] = body
        except Exception as exc:
            data[endpoint] = {"error": str(exc)}
    return data


def append(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run(args):
    os.environ["MLX_DSPARK_INKLING_DFLASH_HEAD_BITS"] = "8"
    from mlx_dspark import calibrate as calibrate_function
    import importlib
    cal = importlib.import_module("mlx_dspark.calibrate")
    from mlx_dspark.load import _resolve, load_dflash, load_target
    from mlx_dspark.multirow_attn import MultirowConfig, Window
    from mlx_dspark.sdpa_split import SplitConfig
    import importlib.metadata

    schedule_bytes = Path(args.schedule).read_bytes()
    schedule = json.loads(schedule_bytes)
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("Schedule must be a nonempty JSON array")
    for row in schedule:
        resolved_settings(row["arm"])
        if not row.get("tag") or not all(k in row for k in ("seed", "temp", "budget")):
            raise ValueError("Every row requires tag, arm, seed, temp, and budget")
        if sum(k in row for k in ("workload", "messages", "prompt_ids")) != 1:
            raise ValueError("Specify exactly one of workload, messages, or prompt_ids")
    if len({row["tag"] for row in schedule}) != len(schedule):
        raise ValueError("Schedule tags must be unique")
    digest = hashlib.sha256(schedule_bytes).hexdigest()
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            record = json.loads(line)
            if record.get("schedule_sha256") != digest or record.get("precision") != args.precision:
                raise ValueError("Output belongs to a different schedule or precision")
            if record.get("event") == "result":
                done.add(record["row"]["tag"])
    if len(done) == len(schedule):
        return
    cache = Path(args.cache_dir).expanduser().resolve()
    if cache == Path(cal.CACHE_DIR).resolve() or Path(cal.CACHE_DIR).resolve() in cache.parents:
        raise ValueError("Use a private cache outside the production calibration directory")
    marker = cache / "experiment-precision.json"
    if marker.exists():
        if json.loads(marker.read_text()) != {"precision": args.precision, "target_revision": TARGET_REVISION}:
            raise ValueError("Cache belongs to another precision or target")
    else:
        if cache.exists() and any(cache.iterdir()):
            raise ValueError("A new private cache must be empty")
        cache.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"precision": args.precision, "target_revision": TARGET_REVISION}))
    cal.CACHE_DIR = str(cache)
    from mlx_dspark import inkling
    if inkling.DFLASH_HEAD_BITS != 8:
        raise RuntimeError("DFlash head was initialized with a different precision")
    target_path = Path(_resolve(args.model)).resolve()
    if target_path.name != TARGET_REVISION:
        raise ValueError(f"Target must resolve to released revision {TARGET_REVISION}; got {target_path}")
    draft_path = Path(_resolve(args.drafter)).resolve()
    if draft_path.name != DRAFT_REVISION:
        raise ValueError(f"Drafter must resolve to release {DRAFT_REVISION}")
    target, tokenizer = load_target(str(target_path), require_tap=True, target_bits=None)
    drafter, _ = load_dflash(str(draft_path), quantize=args.precision != "bf16", bits=8 if args.precision == "8bit" else 4)
    drafter.bind(target.model)
    # All precision arms use the verified live target dispatch. Only the auto
    # policy measures a new cost curve, in its private cache.
    generator = importlib.import_module("mlx_dspark.generate")
    from ._paths import find_artifact

    protocol_path = find_artifact("council_protocol.json")
    dispatch = json.loads(protocol_path.read_text())["target_dispatch"]
    if dispatch["small_m"]:
        raise ValueError("This experiment requires the released target kernel scope")
    generator.SMALL_M_IDS = None
    generator.SDPA_SPLIT_CFG = SplitConfig(**dispatch["sdpa_split"])
    generator.MULTIROW_CFG = MultirowConfig(tuple(Window(**w) for w in dispatch["attention_windows"]))
    auto = None
    if any(r["arm"] == "auto" for r in schedule):
        auto = calibrate_function(target, drafter, mode="dflash", target_repo=args.model,
                                  drafter_repo=args.drafter, cache_dir=str(cache), verbose=False)
    source_path = Path(generator.__file__).resolve()
    common = {"generator_source": str(source_path), "generator_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "schedule_sha256": digest, "precision": args.precision, "target": args.model,
              "target_path": str(target_path), "target_revision": TARGET_REVISION,
              "drafter": args.drafter, "drafter_path": str(draft_path), "head_bits": 8,
              "cache_dir": str(cache), "dispatch": dispatch, "drafter_revision": DRAFT_REVISION,
              "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "versions": {p: importlib.metadata.version(p) for p in ("mlx", "mlx-metal", "mlx-dspark", "mlx-vlm")}}
    # Warm every arm with a separate request before collecting any timed rows.
    for arm, temp in dict.fromkeys((r["arm"], float(r["temp"])) for r in schedule if r["tag"] not in done):
        warm = {"arm": arm, "workload": "short_code", "seed": 1, "temp": temp, "budget": 16}
        generate(target, tokenizer, drafter, warm, auto)
    for row in schedule:
        if row["tag"] in done:
            continue
        before = environment(args.server)
        append(out, {**common, "event": "start", "row": row, "environment": before})
        result, ids, rounds = generate(target, tokenizer, drafter, row, auto)
        after = environment(args.server)
        append(out, {**common, "event": "result", "row": row, "reasoning_effort": row.get("reasoning_effort", "high"), "settings": resolved_settings(row["arm"]),
            "prompt_ids": ids, "before": before, "after": after, "rounds": rounds,
            "chosen_caps": dict(Counter(str(r["cap"]) for r in rounds)),
            "output_ids": result.token_ids, "text": result.text, "finish_reason": result.finish_reason,
            "num_tokens": result.num_tokens, "prefill_seconds": result.prefill_seconds,
            "seconds": result.seconds, "decode_seconds": result.decode_seconds,
            "accept_lengths": result.accept_lengths, "target_forwards": result.target_forwards})
