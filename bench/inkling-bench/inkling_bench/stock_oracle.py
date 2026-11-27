"""Score recorded Inkling outputs in a separate stock mlx-vlm process."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

TARGET_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def score_path(model, prompt, output, width):
    import mlx.core as mx

    if not prompt or not output:
        raise ValueError("Each trial requires prompt and output token IDs")
    cache = model.make_cache()
    for start in range(0, len(prompt), 512):
        row = model(mx.array([prompt[start : start + 512]]), cache=cache).logits[0, -1:]
        mx.eval(row)
    nlls = []
    disagreements = []

    def add(rows, tokens):
        start = len(nlls)
        logits = rows.astype(mx.float32)
        chosen = mx.take_along_axis(logits, mx.array(tokens)[:, None], axis=1)[:, 0]
        loss = mx.logsumexp(logits, axis=1) - chosen
        margin = mx.max(logits, axis=1) - chosen
        top = mx.argmax(logits, axis=1)
        mx.eval(loss, margin, top)
        nlls.extend(loss.tolist())
        for offset, (expected, actual, gap) in enumerate(
            zip(top.tolist(), tokens, margin.tolist(), strict=True)
        ):
            if actual != expected:
                disagreements.append(
                    dict(position=start + offset + 1, actual=actual, top=expected, gap=gap)
                )

    add(row, output[:1])
    for start in range(0, len(output) - 1, width):
        tokens = output[start : min(len(output) - 1, start + width)]
        logits = model(mx.array([tokens]), cache=cache).logits[0]
        add(logits, output[start + 1 : start + 1 + len(tokens)])
    if len(nlls) != len(output):
        raise ValueError("Stock scorer did not evaluate every committed token")
    mx.clear_cache()
    return dict(
        tokens=len(output),
        nll_sum=sum(nlls),
        mean_nll=sum(nlls) / len(output),
        width=width,
        disagreements=disagreements,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="JSON with normalized rows and exact prompt and output IDs"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=Path.home()
        / ".cache/huggingface/hub"
        / "models--thinkingmachines--Inkling-2-Mini/snapshots"
        / TARGET_REVISION,
    )
    args = parser.parse_args()
    if args.snapshot.resolve().name != TARGET_REVISION:
        raise ValueError("Use the pinned target snapshot")
    from mlx_vlm import load

    from .compare import read_trials

    lm = load(str(args.snapshot))[0].language_model
    samples = read_trials(args.input)
    if not samples:
        raise ValueError("Empty artifact")
    source_digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    scores = {}
    refs = []
    for trial in samples:
        width = 1 if trial["temp"] == 0 else 16
        prompt, output = trial["prompt_ids"], trial["ids"]
        key = hashlib.sha256(json.dumps([width, prompt, output]).encode()).hexdigest()
        if key not in scores:
            scores[key] = score_path(lm, prompt, output, width)
        refs.append(
            dict(
                arm=trial["arm"],
                case=trial["workload"],
                temperature=trial["temp"],
                seed=trial["seed"],
                score_key=key,
            )
        )
    if any(name == "mlx_dspark" or name.startswith("mlx_dspark.") for name in sys.modules):
        raise RuntimeError("Candidate code entered the stock reference process")
    data = dict(
        target_revision=TARGET_REVISION,
        source_sha256=source_digest,
        prefill_chunk=512,
        engine="mlx_vlm",
        rows=refs,
        scores=scores,
    )
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
