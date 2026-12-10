"""Record the evidence at a failed Stage 2 gate without starting another GPU job."""

from pathlib import Path
import json
import subprocess
import sys
from host import HERE, ROOT, PLIST, digest, engine, health, save


def read(path):
    return json.loads(path.read_text())


def close(run):
    baseline = read(run / "baseline_dual_target.json")
    parity = read(run / "parity_check.json")
    assert parity["status"] == "failed_merge"
    receipts = [read(p) for p in sorted(run.glob("*-host.json"))]
    assert all(
        s["restored"]["ready_backends"] == 1 and s["config_end"] == s["config_start"] == digest(PLIST)
        for s in receipts
    )
    verified = read(run / "target_files_verified.json")
    assert len(verified) == 4 and all(s["actual_sha256"] == s["expected_sha256"] for s in verified.values())
    primary, router = health(18129), health(18128)
    assert (
        primary["target"] == read(run / "baseline-host.json")["original"]["target"]
        and router["ready_backends"] == 1
    )
    anchor, merge = parity["anchors"], parity["merge"]
    tensors = parity["max_gradient_norm_by_tensor"]
    source = (
        Path.home()
        / ".cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2/config.json"
    )
    assert source.read_bytes() == (run / "micro_merged/config.json").read_bytes()
    state = subprocess.check_output(
        [sys.executable, Path.home() / ".claude/skills/work-handoff/scripts/state.py", "--repo", ROOT],
        text=True,
    )
    d = dict(
        experiment=14,
        run=str(run),
        locked_options=["opt-3a", "opt-4a", "opt-5a", "opt-6a"],
        summary="The stock baseline and micro-overfit passed. The bf16 merge exceeded the permitted difference.",
        stage_status={
            "1": "complete",
            "2": "stopped at failed merge",
            "3": "not started",
            "4": "not started",
            "5": "not started",
        },
        option_6a=dict(
            promotion=False,
            performance_gate="not evaluated",
            aligned_checkpoint=None,
            paired_observations=0,
        ),
        baseline=baseline,
        parity=dict(
            anchors=len(anchor),
            slots=sum(z["slots"] for z in anchor),
            max_hidden_abs=max(z["hidden_max_abs"] for z in anchor),
            max_lattice_abs=max(z["score_max_abs"] for z in anchor),
            greedy_matches=sum(z["greedy_matches"] for z in anchor),
            top16_matches=sum(z["matched_top16_slots"] for z in anchor),
        ),
        micro_fit=dict(
            steps=len(parity["steps"]),
            initial_loss=parity["steps"][0]["loss"],
            final_loss=parity["final_loss"],
            nonzero_tensors=sum(x > 0 for x in tensors.values()),
            trainable_tensors=len(tensors),
            attention_gradient_max_abs=parity["attention_gradient_max_abs"],
        ),
        merge=dict(
            required_max_abs=0.01,
            bf16_tensors=parity["merged_bf16_tensor_count"],
            config_matches_source=True,
            sequences=len(merge),
            slots=sum(m["slots"] for m in merge),
            top16_matches=sum(m["matched_top16_slots"] for m in merge),
            greedy_matches=sum(m["greedy_matches"] for m in merge),
            hidden_max_abs=max(m["hidden_max_abs"] for m in merge),
            unary_max_abs=max(m["unary_max_abs"] for m in merge),
            common_candidate_lattice_max_abs=max(m["common_candidate_score_max_abs"] for m in merge),
        ),
        implementation=dict(
            training="Separate LoRA branch with bf16 linear weights. Merge computes W + 2*B@A in fp32 and stores bf16.",
            kernel="Two attempts stopped before the first optimizer update. The final run saved each attention output before autodiff and used the checked grouped-attention derivative.",
            target_hash_check="The verifier uses the snapshot symlink for its SHA-256. The second symlink in the shared cache names a storage object. The first check used that storage name.",
        ),
        safeguards=dict(
            engine=engine(),
            target_files=verified,
            live_target=primary["target"],
            router_ready=router["ready_backends"],
            configuration_sha256=digest(PLIST),
            repo_state=state,
        ),
        handoff=dict(
            stop_condition="The fail-fast instruction ends this run at Stage 2. A new attempt requires a separate decision.",
            read_results=f"cat '{run}/parity_check.json'",
            micro_checkpoint=str(run / "micro_merged"),
            pending_evidence="A qualifying merge must precede the teacher cache, training, paired timings, and Option 6A evaluation.",
        ),
        artifacts={
            name: str(run / name)
            for name in [
                "baseline_dual_target.json",
                "stock-base.json",
                "stock-uncensored.json",
                "baseline-hardware.jsonl",
                "baseline-host.json",
                "parity_check.json",
                "parity-saved-host.json",
                "target_files_verified.json",
                "micro_merged",
                "stock_throughput.html",
            ]
        },
        scripts={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
    )
    save(run / "summary.json", d)


if __name__ == "__main__":
    close(Path(sys.argv[1]).resolve())
