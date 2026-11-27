"""Compare automatic cooling with MLX Spark under the same two-request load."""
import asyncio
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import httpx
from fan_control import request as fan_request

OUT = Path(__file__).resolve().parent
from benchmark import (TelemetryCollector, build_cold_prompt, run_closed_loop_round,
                       ROUTER_URL, MODEL_ID, REPLICA_URLS)

def save(path, obj):
    (OUT / path).write_text(json.dumps(obj, indent=2))

def clock():
    return time.clock_gettime(time.CLOCK_UPTIME_RAW)

async def main(prearmed=False):
    arms = ["policy"] if prearmed else ["automatic", "policy", "policy", "automatic"]
    state = {"arm": arms[0], "block": 0}
    signal = OUT / "automatic.signal"
    telemetry = TelemetryCollector(OUT / "gpu.jsonl", OUT / "server.jsonl")
    results = []
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
        async def samples():
            with (OUT / "fan.jsonl").open("w", buffering=1) as log:
                while True:
                    if state["arm"] == "automatic":
                        signal.touch()
                    else:
                        signal.unlink(missing_ok=True)
                    try:
                        r = (await client.get(ROUTER_URL + "/health", timeout=3)).json()
                        h = json.loads((await fan_request("status"))["statusJSON"])
                        temps = [v for k,v in h["temperatures"].items() if k.startswith(("Tp","Te","TC","TG","Tg"))]
                        rec = dict(t=clock(), **state, policy=r["fan_control"]["label"],
                                   fans=h["fans"], peak_c=max(temps), ready=r["ready_backends"])
                    except Exception as err:
                        rec = dict(t=clock(), **state, error=str(err))
                    log.write(json.dumps(rec) + "\n")
                    await asyncio.sleep(2)

        sampler = asyncio.create_task(samples())
        try:
            await telemetry.start()
            assert telemetry.hw_samples, "No GPU telemetry"
            config = {p:(await client.get(u+"/health")).json() for p,u in REPLICA_URLS.items()}
            assert all(x["status"]=="ok" and x["active_requests"]==0 for x in config.values()), config
            save("replicas.json",config)
            if prearmed:
                # Start from idle. Require a cool sensor reading and both tachometers
                # near their targets before the first inference request.
                idle_since = time.monotonic()
                while time.monotonic() - idle_since < 360:
                    h = (await client.get(ROUTER_URL+"/health")).json()
                    s = json.loads((await fan_request("status"))["statusJSON"])
                    peak = max(v for k,v in s["temperatures"].items() if k.startswith(("TC","Tp","Te","TG","Tg")))
                    if (time.monotonic() - idle_since >= 90 and peak <= 65 and h["fan_control"]["label"] == "60% active"
                        and all(f["mode"]=="manual" and abs(f["actual_rpm"]/f["max_rpm"]-.60)<.03 for f in s["fans"])):
                        save("start.json", {"health": h, "hardware": s, "idle_s":time.monotonic()-idle_since})
                        break
                    await asyncio.sleep(2)
                else:
                    raise RuntimeError("Could not verify an idle 60% starting condition")
            for block,arm in enumerate(arms,5 if prearmed else 1):
                state.update(block=block,arm=arm)
                for _ in range(30):
                    await asyncio.sleep(1)
                    h = (await client.get(ROUTER_URL+"/health")).json()
                    is_auto = h["fan_control"]["label"] == "Benchmark: macOS automatic"
                    if h["ready_backends"]==2 and is_auto==(arm=="automatic"):
                        if is_auto:
                            fs=json.loads((await fan_request("status"))["statusJSON"])["fans"]
                            if not all(f["mode"] in ("system","auto") for f in fs):
                                continue
                        break
                else:
                    raise RuntimeError(f"Failed to confirm {arm}: {h}")
                for phase,count in [("settle",32),("measured",64)]:
                    # Same task, context, and length order for every arm. Vary only
                    # the system nonce to keep the prefix cache cold across blocks.
                    items=[]
                    for i in range(count):
                        uid=f"{phase}-{i:03d}"
                        rng=random.Random(76190+i+(1000 if phase=="settle" else 0))
                        nonce=hashlib.sha256(f"20261127-fan-{block}-{uid}".encode()).hexdigest()
                        messages=build_cold_prompt(rng,uid,"medium" if i%2==0 else "long")
                        messages[0]["content"]=nonce+" "+messages[0]["content"]
                        items.append((f"{block}-{uid}",messages))
                    print(f"Block {block} {arm}, {phase} start",flush=True)
                    requests,summary=await run_closed_loop_round(client,telemetry,ROUTER_URL,arm,block,2,items,0.0,MODEL_ID)
                    summary.update(block=block,arm=arm,phase=phase)
                    results.append(summary)
                    save("blocks.json",results)
                    with (OUT / "requests.jsonl").open("a") as log:
                        for row in requests:
                            log.write(json.dumps(asdict(row))+"\n")
                    print(f"{summary['requests_ok']}/{count}, {summary['wall_s']} s, {summary['aggregate_output_tps']} tok/s, {summary['cached_tokens_total']} cached tokens, {summary['backend_distribution']}",flush=True)
                    if summary['requests_ok'] != count or len(summary['backend_distribution'])!=2:
                        raise RuntimeError("Request or routing failure")
        finally:
            sampler.cancel()
            await asyncio.gather(sampler,return_exceptions=True)
            signal.unlink(missing_ok=True)
            await telemetry.stop()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prearmed", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    cli_args = ap.parse_args()
    OUT = cli_args.out_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if cli_args.prearmed:
        OUT = OUT / "prearmed"
        OUT.mkdir(exist_ok=False)
    asyncio.run(main(cli_args.prearmed))
