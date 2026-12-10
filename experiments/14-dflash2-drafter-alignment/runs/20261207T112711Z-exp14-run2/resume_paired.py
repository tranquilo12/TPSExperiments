"""Resume the interrupted paired run after restoration of the original service."""
from pathlib import Path
import json
import sys
import time
import traceback

run = Path(__file__).resolve().parent
sys.path.insert(0,str(run.parents[1]/"scripts"))
from host import run_quiet, wait_for, health, engine, PLIST, digest, save
from result_chart import paired_chart
from paired_report import finish

try:
    old = json.loads((run/"paired-host.json").read_text())
    def restored():
        primary, router = health(18129), health(18128)
        return router if (primary.get("status")=="ok" and primary.get("target")==old["original"]["target"] and
                          router.get("ready_backends")==1 and router["backends"][0]["pid"]==primary["pid"]) else None
    router = wait_for(restored,420)
    assert digest(PLIST) == old["config_start"]
    if "end" not in old:
        old.update(interrupted=True,worker_success=False,recovery="The host processes stopped during A1. The next turn restored the original LaunchAgent and verified both health endpoints.",
                   completed_rows=len(json.loads((run/"A1-base.json").read_text())["rows"]),restored=router,
                   end=time.time(),engine_end=engine(),config_end=digest(PLIST))
        save(run/"paired-host.json",old)
    workers=[["benchmark.py",k+"/"+a] for a in ("A1","B1","B2","A2") for k in ("base","uncensored")]
    run_quiet(run,"paired-resume",workers)
    run_quiet(run,"greedy",[["greedy_audit.py",k] for k in ("base","uncensored")])
    finish(run)
    paired_chart(run)
except BaseException:
    (run/"resume-error.log").write_text(traceback.format_exc())
    raise
