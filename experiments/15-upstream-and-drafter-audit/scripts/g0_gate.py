"""Gate G0 for Experiment 15F: compile, ruff, GPU pytest, selective-sync checks.

Usage (run with any python3; children use the venv interpreter):
  g0_gate.py static  <run> <label> <tree>
  g0_gate.py pytest  <run> <label> <tree>
  g0_gate.py compare <run> <base_label> <new_label>
  g0_gate.py sync    <run> <tree> <branch>
"""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402

COMPILE = r"""
import sys, pathlib
bad = []
files = sorted(pathlib.Path(sys.argv[1], "src/mlx_dspark").glob("*.py"))
files.append(pathlib.Path(sys.argv[1], "scripts/selective_upstream_sync.py"))
for f in files:
    try:
        compile(f.read_text(), str(f), "exec")
    except SyntaxError as e:
        bad.append(f"{f}: {e}")
print({"files": len(files), "errors": bad})
"""

GUARD = '''
import os
def pytest_sessionstart(session):
    import mlx_dspark, mlx.core as mx
    src = os.environ["EXP15F_SRC"]
    assert mlx_dspark.__file__.startswith(src + "/src/"), (mlx_dspark.__file__, src)
    assert mx.metal.is_available() and mx.default_device() == mx.gpu, mx.default_device()
    print("EXP15F_GUARD", mlx_dspark.__file__, mx.default_device(), flush=True)
'''


def static(run: Path, label: str, tree: str) -> None:
    out = {"label": label, "tree": C.tree_state(tree)}
    res = subprocess.run([str(C.PYTHON), "-I", "-B", "-c", COMPILE, tree], capture_output=True, text=True)
    out["compile"] = dict(rc=res.returncode, stdout=res.stdout.strip(), stderr=res.stderr.strip()[-2000:])
    rf = subprocess.run(
        ["ruff", "check", "--no-cache", "--output-format", "json", "--exit-zero", "."],
        capture_output=True, text=True, cwd=tree,
    )
    findings = json.loads(rf.stdout or "[]")
    norm = sorted(
        (str(Path(f["filename"]).resolve().relative_to(Path(tree).resolve())), f["code"] or "", f["message"])
        for f in findings
    )
    out["ruff"] = dict(version=C.cmd("ruff", "--version"), count=len(norm), findings=norm)
    C.save(run / f"g0-static-{label}.json", out)
    print(label, "compile rc", res.returncode, res.stdout.strip(), "ruff", len(norm))


def pytest(run: Path, label: str, tree: str) -> None:
    guard_dir = run / "pytest_guard"
    guard_dir.mkdir(exist_ok=True)
    (guard_dir / "exp15f_guard.py").write_text(GUARD)
    env = C.worker_env(tree)
    # The test suite controls its own MLX_DSPARK_* flags; do not inject engine settings.
    env = {k: v for k, v in env.items() if not k.startswith("MLX_DSPARK_")}
    env["PYTHONPATH"] = f"{tree}/src:{C.PYTEST_DIR}:{guard_dir}"
    env["EXP15F_SRC"] = tree
    xml = run / f"g0-pytest-{label}.xml"
    log = run / f"g0-pytest-{label}.log"
    argv = [str(C.PYTHON), "-B", "-m", "pytest", "-p", "no:cacheprovider", "-p", "exp15f_guard",
            "-q", "-rfEs", f"--junitxml={xml}", "tests"]
    start = C.utc()
    with log.open("w") as fh:
        rc = subprocess.run(argv, cwd=tree, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    outcomes = {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        tid = f"{case.get('classname')}::{case.get('name')}"
        kind = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                kind = child.tag
            elif child.tag == "skipped":
                kind = "skipped"
        outcomes[tid] = kind
    summary = dict(Counter(outcomes.values()))
    C.save(run / f"g0-pytest-{label}.json", dict(
        label=label, tree=C.tree_state(tree), argv=argv, start=start, end=C.utc(), rc=rc,
        summary=summary, outcomes=outcomes,
    ))
    print(label, "pytest rc", rc, summary)


def compare(run: Path, a: str, b: str) -> None:
    sa, sb = C.read(run / f"g0-static-{a}.json"), C.read(run / f"g0-static-{b}.json")
    new_ruff = Counter(map(tuple, sb["ruff"]["findings"])) - Counter(map(tuple, sa["ruff"]["findings"]))
    gone_ruff = Counter(map(tuple, sa["ruff"]["findings"])) - Counter(map(tuple, sb["ruff"]["findings"]))
    pa, pb = C.read(run / f"g0-pytest-{a}.json"), C.read(run / f"g0-pytest-{b}.json")
    oa, ob = pa["outcomes"], pb["outcomes"]
    bad = ("failure", "error")
    new_fail = sorted(t for t, o in ob.items() if o in bad and oa.get(t) not in bad)
    fixed = sorted(t for t, o in oa.items() if o in bad and ob.get(t) not in bad)
    added = sorted(set(ob) - set(oa))
    removed = sorted(set(oa) - set(ob))
    focus = {t: {"base": oa.get(t), "new": ob.get(t)} for t in sorted(set(oa) | set(ob))
             if "tree_gdn" in t.lower() or "dspine" in t.lower() or "gdn" in t.lower()}
    res = dict(
        base=a, new=b,
        compile_ok=all("'errors': []" in s["compile"]["stdout"] and s["compile"]["rc"] == 0 for s in (sa, sb)),
        ruff_base=sa["ruff"]["count"], ruff_new=sb["ruff"]["count"],
        ruff_new_findings=[list(k) + [v] for k, v in new_ruff.items()],
        ruff_removed_findings=[list(k) + [v] for k, v in gone_ruff.items()],
        pytest_base=pa["summary"], pytest_new=pb["summary"],
        pytest_new_failures=new_fail, pytest_fixed=fixed,
        tests_added=added, tests_removed=removed,
        base_failures=sorted(t for t, o in oa.items() if o in bad),
        new_failures=sorted(t for t, o in ob.items() if o in bad),
        tree_gdn_dspine=focus,
    )
    res["pass"] = bool(res["compile_ok"] and not new_ruff and not new_fail)
    C.save(run / f"g0-compare-{a}-vs-{b}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tree_gdn_dspine",)}, indent=1)[:4000])


def sync(run: Path, tree: str, branch: str) -> None:
    """(1) literal --check (recorded once), (2) wrapper with local_branch=<branch>,
    scratch state and no second fetch, (3) invariants + verify_worktree (SMOKE_OK),
    (4) unittest tests/test_selective_sync.py."""
    out = {"tree": C.tree_state(tree)}
    repo = str(C.LIVE)
    refs_before = C.cmd("git", "-C", repo, "show-ref", "refs/remotes/upstream/main", "refs/heads/main")
    state_before = C.sha256(C.LIVE_STATE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLX_DSPARK_")}
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    lit = subprocess.run(
        [str(C.PYTHON), "-B", f"{tree}/scripts/selective_upstream_sync.py", "--check", "--repo", tree],
        capture_output=True, text=True, env=env,
    )
    out["literal_check"] = dict(
        argv=["selective_upstream_sync.py", "--check", "--repo", tree], rc=lit.returncode,
        stdout=lit.stdout, stderr=lit.stderr[-3000:],
        note=("Policy local_branch is 'main': imported trailers and the temp worktree come from "
              "main, so 6793828 is classified here, not recognized. The literal run fetches "
              "'upstream' into the shared git dir and reads the live upgrade-state.json."),
    )
    out["refs_before"] = refs_before
    out["refs_after_literal"] = C.cmd("git", "-C", repo, "show-ref", "refs/remotes/upstream/main", "refs/heads/main")
    out["upgrade_state_unchanged_after_literal"] = C.sha256(C.LIVE_STATE) == state_before

    wrapper = r"""
import json, sys, importlib.util, pathlib
tree, branch, scratch, run = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("sync_under_test", tree + "/scripts/selective_upstream_sync.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert m.__file__.startswith(tree + "/scripts/"), m.__file__
policy = m.load_policy(pathlib.Path(tree))
policy["local_branch"] = branch
m.fetch_upstream_safe = lambda *a, **k: (True, "")   # literal run already fetched; no second network call
res_json = pathlib.Path(run) / "g0-sync-wrapper-result.json"
rc = m.cmd_upgrade(pathlib.Path(tree), policy, pathlib.Path(sys.executable), apply=False, ci_mode=False,
    target_ref=None, allow_commits=set(), include_hotpath=False, include_non_runtime=False,
    no_restart=True, state_path=pathlib.Path(scratch), log_path=None, summary_path=None, json_out=res_json)
imported = sorted(m.already_imported_shas(pathlib.Path(tree), branch))
inv = m.check_invariants(pathlib.Path(tree), m.load_policy(pathlib.Path(tree)))
ok, errs = m.verify_worktree(pathlib.Path(tree), pathlib.Path(tree), m.load_policy(pathlib.Path(tree)),
                             pathlib.Path(sys.executable), ci_mode=False)
print(json.dumps({"rc": rc, "imported_trailers": imported, "invariant_errors": inv,
                  "verify_worktree_ok": ok, "verify_errors": errs}))
"""
    scratch = run / "sync_scratch_state.json"
    scratch.write_text(C.LIVE_STATE.read_text())
    wr = subprocess.run(
        [str(C.PYTHON), "-B", "-c", wrapper, tree, branch, str(scratch), str(run)],
        capture_output=True, text=True, env=env,
    )
    out["wrapper"] = dict(rc=wr.returncode, stdout=wr.stdout[-6000:], stderr=wr.stderr[-3000:])
    last = wr.stdout.strip().splitlines()[-1] if wr.stdout.strip() else "{}"
    try:
        summary = json.loads(last)
    except json.JSONDecodeError:
        summary = {}
    out["wrapper_summary"] = summary
    smoke = subprocess.run(
        [str(C.PYTHON), "-B", "-c",
         "import mlx_dspark, mlx_dspark.inkling_turbo as T, mlx_dspark.tree_sampling as TS, "
         "mlx_dspark._inkling_turbo_moe as TM, mlx_dspark.target as TG, mlx_dspark.generate as G, "
         "mlx_dspark.server as S, mlx_dspark.cli as Cl; "
         f"assert mlx_dspark.__file__.startswith({tree + '/src/'!r}), mlx_dspark.__file__; "
         "assert T.turbo_enabled() and T.turbo_precision_mode() in ('qvgo8','head8','bf16'); "
         "assert hasattr(TM, 'TurboMoELayer') and hasattr(TS, 'device_sampled_tree'); "
         "print('SMOKE_OK', mlx_dspark.__file__)"],
        capture_output=True, text=True, env=C.worker_env(tree),
    )
    out["smoke"] = dict(rc=smoke.returncode, stdout=smoke.stdout.strip()[-2000:], stderr=smoke.stderr[-1500:])
    ut = subprocess.run(
        [str(C.PYTHON), "-B", "-m", "unittest", "-v", "tests/test_selective_sync.py"],
        capture_output=True, text=True, cwd=tree, env=C.worker_env(tree),
    )
    out["unittest"] = dict(rc=ut.returncode, tail=ut.stderr[-4000:])
    res_file = run / "g0-sync-wrapper-result.json"
    results = C.read(res_file)["results"] if res_file.exists() else []
    status = {r["sha"][:7]: r["status"] for r in results}
    out["statuses"] = status
    out["checks"] = dict(
        smoke_ok=("SMOKE_OK" in out["smoke"]["stdout"]) and summary.get("verify_worktree_ok") is True,
        required_invariants_ok=summary.get("invariant_errors") == [],
        subsumed_2ebe3ed=status.get("2ebe3ed") == "SUBSUMED",
        imported_6793828=any(s.startswith("6793828") for s in summary.get("imported_trailers", []))
        and "6793828" not in status,
        unittest_ok=ut.returncode == 0 and "Ran 9 tests" in ut.stderr and "OK" in ut.stderr.splitlines()[-1],
        live_main_unchanged=C.cmd("git", "-C", repo, "rev-parse", "main") == C.REV,
        upgrade_state_unchanged=C.sha256(C.LIVE_STATE) == state_before,
    )
    out["refs_after"] = C.cmd("git", "-C", repo, "show-ref", "refs/remotes/upstream/main", "refs/heads/main")
    C.save(run / f"g0-sync-{branch}.json", out)
    print(json.dumps(out["checks"], indent=1), status)


if __name__ == "__main__":
    mode, run = sys.argv[1], Path(sys.argv[2])
    if mode == "static":
        static(run, sys.argv[3], sys.argv[4])
    elif mode == "pytest":
        pytest(run, sys.argv[3], sys.argv[4])
    elif mode == "compare":
        compare(run, sys.argv[3], sys.argv[4])
    elif mode == "sync":
        sync(run, sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
