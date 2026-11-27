"""Summarize measured windows with time-weighted fan samples."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
blocks = json.loads((root/"blocks.json").read_text())
fan = [json.loads(line) for line in (root/"fan.jsonl").read_text().splitlines()]
requests = [json.loads(line) for line in (root/"requests.jsonl").read_text().splitlines()]
groups = defaultdict(list)
for b in blocks:
    if b["phase"] != "measured":
        continue
    start, end = b["t_start_mono"], b["t_end_mono"]
    fan_secs = Counter()
    rpm = Counter()
    samples = []
    for a,z in zip(fan,fan[1:]):
        dt = max(0,min(end,z["t"])-max(start,a["t"]))
        if dt == 0 or "error" in a or z["t"]-a["t"]>6:
            continue
        samples.append(a)
        fan_secs[a["policy"]]+=dt
        for f in a["fans"]:
            rpm[f["index"]]+=dt*f["actual_rpm"]
    seconds = sum(fan_secs.values())
    own = [r for r in requests if start-.01 <= r["t_send"] < end]
    assert len(own)==b["requests_total"]
    by_port=dict(Counter(str(r["backend_port"]) for r in own))
    delta=b["server_delta"]
    assert by_port == {p: v["requests_delta"] for p,v in delta.items()}, "Concurrent external traffic"
    assert b["completion_tokens_total"] == sum(v["completion_tokens_delta"] for v in delta.values())
    assert b["cached_tokens_total"] == sum(v["prefix_reused_tokens_delta"] for v in delta.values()) == 0
    assert not b["errors"] and b["requests_ok"]==b["requests_total"]
    assert seconds/(end-start) >= .97, "Fan samples missing"
    groups[b["arm"]].append(dict(block=b["block"],seconds=b["wall_s"],
        tps=b["aggregate_output_tps"],tokens=b["completion_tokens_total"],requests=len(own),
        cached_tokens=b["cached_tokens_total"],errors=b["errors"],ports=by_port,
        server_delta=delta,fan_seconds=fan_secs,rpm=[v/seconds for _,v in sorted(rpm.items())],
        sample_coverage=seconds/b["wall_s"],peak_c=max(a["peak_c"] for a in samples),
        watts=b["hardware"]["gpu_watts_mean"],gpu_mhz=b["hardware"]["gpu_freq_mhz_mean"],
        gpu_j=b["hardware"]["gpu_energy_j"],ttft_ms=b["ttft_ms"]["p50"],
        input_tokens=b["prompt_tokens_total"],gpu_sample_coverage=b["hardware"]["telemetry_covered_s"]/b["wall_s"]))
summary={}
for arm,rows in groups.items():
    wall=sum(r["seconds"] for r in rows)
    tokens=sum(r["tokens"] for r in rows)
    fan_secs=Counter()
    for r in rows: fan_secs.update(r["fan_seconds"])
    summary[arm]=dict(blocks=rows,seconds=wall,tokens=tokens,pooled_tps=tokens/wall,
        fan_time_pct={label:100*s/sum(fan_secs.values()) for label,s in fan_secs.items()},
        mean_rpm=[sum(r["rpm"][i]*r["seconds"] for r in rows)/wall for i in range(2)],
        mean_gpu_mhz=sum(r["gpu_mhz"]*r["seconds"] for r in rows)/wall,
        gpu_watts=sum(r["gpu_j"] for r in rows)/wall,
        gpu_tokens_j=tokens/sum(r["gpu_j"] for r in rows))
if set(summary)=={"policy","automatic"}:
    summary["change_pct"]=100*(summary["policy"]["pooled_tps"]/summary["automatic"]["pooled_tps"]-1)
if (root/"prearmed"/"blocks.json").exists():
    extra=json.loads((root/"prearmed"/"blocks.json").read_text())
    if len(extra)==2:
        first,last=extra
        trace=[json.loads(l) for l in (root/"prearmed"/"fan.jsonl").read_text().splitlines()]
        start=first["t_start_mono"]
        valid=[r for r in trace if r["t"]>=start and "fans" in r]
        manual=lambda r: all(f["mode"]=="manual" for f in r["fans"])
        first_auto=next(r for r in valid if not manual(r))
        last_manual=next((r for r in reversed(valid) if r["t"]<first_auto["t"] and manual(r)),None)
        steady=[r for r in valid if last["t_start_mono"]<=r["t"]<=last["t_end_mono"]]
        assert all(r["requests_ok"]==r["requests_total"] and not r["errors"] and r["cached_tokens_total"]==0 for r in extra)
        assert all(r["backend_distribution"]=={p:d["requests_delta"] for p,d in r["server_delta"].items()} for r in extra)
        summary["idle_start_check"]={"starting_fans":json.loads((root/"prearmed"/"start.json").read_text())["hardware"]["fans"],
            "manual_last_s":last_manual["t"]-start if last_manual else 0,
            "automatic_first_s":first_auto["t"]-start,
            "reference_settle_tps":blocks[0]["aggregate_output_tps"],"policy_settle_tps":first["aggregate_output_tps"],
            "reference_measured_tps":blocks[1]["aggregate_output_tps"],"policy_measured_tps":last["aggregate_output_tps"],
            "steady_fan_samples":len(steady),"steady_manual_samples":sum(map(manual,steady)),
            "policy_state_counts":dict(Counter(r["policy"] for r in steady))}
(root/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({k:{n:v for n,v in val.items() if n!="blocks"} if isinstance(val,dict) else val for k,val in summary.items()},indent=2))
