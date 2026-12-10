"""Paired analysis of ABBA benchmark passes (Gate G1 and Gate F3).

Usage: python3 paired_analysis.py <run> <phase> <out.json> A=<label,label..> B=<label,label..> [--archive KEY]

A unit is (target, suite, workload, seed). Per arm, a unit's TPS pools its passes
(sum tokens / sum decode seconds). A suite's paired gain pools the suite's units per arm.
95% CIs: bootstrap over units (prompt x seed), 10,000 resamples, fixed seed.
"""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402

FLAGS = ("enabled", "precision", "mega_moe_v3", "frspec", "dcut", "drafter_turbo")


def suites_of(row):
    s, seed = row["suite"], row["seed"]
    out = []
    if s == "anchor":
        out.append("exp11_anchor_t0" if seed is None else "exp11_anchor_t1")
    out.append("exp14_heldout_t0" if seed is None else "exp14_heldout_t1")
    if s in ("direct", "external"):
        out.append("exp14_direct_external_t0" if seed is None else "exp14_direct_external_t1")
    return out


def pooled(rows):
    tok = sum(r["tokens"] for r in rows)
    sec = sum(r["decode_s"] for r in rows)
    rnd = sum(r["rounds"] for r in rows)
    return dict(tokens=tok, decode_s=sec, rounds=rnd, tps=tok / sec, accept=tok / rnd, ms_rd=1000 * sec / rnd)


def bootstrap(units, a, b, n=10000, seed=15):
    rng = random.Random(seed)
    keys = list(units)
    vals = []
    for _ in range(n):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        ta = sum(a[k]["tokens"] for k in pick) / sum(a[k]["decode_s"] for k in pick)
        tb = sum(b[k]["tokens"] for k in pick) / sum(b[k]["decode_s"] for k in pick)
        vals.append(100 * (tb / ta - 1))
    vals.sort()
    return [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]


def analyse(run, phase, arms, archive=False):
    passes = {}
    for arm, labels in arms.items():
        for lab in labels:
            ph, _, short = lab.rpartition(":")
            d = C.read(run / f"{ph or phase}-{short}.json")
            assert d.get("complete"), lab
            passes[lab] = (arm, d)
    keys_all = sorted({d["key"] for _, d in passes.values()})
    report = dict(phase=phase, arms=arms, targets={})
    for key in keys_all:
        P = {lab: v for lab, v in passes.items() if v[1]["key"] == key}
        rows = defaultdict(lambda: defaultdict(list))           # unit -> arm -> [rows]
        for lab, (arm, d) in P.items():
            for r in d["rows"]:
                rows[(r["suite"], r["workload"], r["seed"])][arm].append(dict(r, label=lab))
        tr = dict(passes={lab: dict(arm=arm, tree=d["tree"], pid=d["pid"], turbo={f: d["turbo"].get(f) for f in FLAGS},
                                    frspec_v=d["turbo"].get("frspec_v"), frspec=d["frspec"], load_s=d["load_s"],
                                    peak_gb=d["memory_end"]["peak_gb"], start=d["start"], end=d["end"])
                          for lab, (arm, d) in P.items()})
        flags = {json.dumps(v["turbo"], sort_keys=True) for v in tr["passes"].values()}
        tr["turbo_flags_identical"] = len(flags) == 1
        # Greedy (T=0) identity across every pass of both arms; T=1 identity per seed.
        greedy, sampled = [], []
        for unit, by_arm in sorted(rows.items(), key=lambda x: str(x[0])):
            allr = [r for arm in by_arm for r in by_arm[arm]]
            ids = {json.dumps(r["ids"]) for r in allr}
            commits = {json.dumps(r["commits"]) for r in allr}
            entry = dict(unit=list(unit), passes=len(allr), ids_identical=len(ids) == 1,
                         commits_identical=len(commits) == 1,
                         first_divergence=None)
            if len(ids) > 1:
                ref = allr[0]["ids"]
                for r in allr[1:]:
                    if r["ids"] != ref:
                        j = next((i for i, (x, y) in enumerate(zip(ref, r["ids"])) if x != y), min(len(ref), len(r["ids"])))
                        entry["first_divergence"] = dict(label=r["label"], index=j)
                        break
            (greedy if unit[2] is None else sampled).append(entry)
        tr["greedy"] = dict(units=len(greedy), mismatched_units=sum(not e["ids_identical"] for e in greedy),
                            commit_mismatched_units=sum(not e["commits_identical"] for e in greedy), detail=greedy)
        tr["sampled_same_seed"] = dict(units=len(sampled), mismatched_units=sum(not e["ids_identical"] for e in sampled),
                                       commit_mismatched_units=sum(not e["commits_identical"] for e in sampled),
                                       detail=sampled)
        if archive:
            arch = C.read(C.E14_RUN1 / f"stock-{key}.json")
            ref = {(r["suite"], r["workload"]): r for r in arch["rows"] if r["seed"] is None and r["pass_index"] == 0}
            arch_cmp = []
            for unit, by_arm in rows.items():
                if unit[2] is None and (unit[0], unit[1]) in ref:
                    for arm, rs in by_arm.items():
                        for r in rs:
                            arch_cmp.append(dict(unit=list(unit), label=r["label"],
                                                 ids_equal=r["ids"] == ref[(unit[0], unit[1])]["ids"],
                                                 commits_equal=r["commits"] == ref[(unit[0], unit[1])]["commits"]))
            tr["exp14_archive_pass0"] = dict(compared=len(arch_cmp), ids_equal=sum(x["ids_equal"] for x in arch_cmp),
                                             commits_equal=sum(x["commits_equal"] for x in arch_cmp), detail=arch_cmp)
        # Throughput, per suite.
        suites = defaultdict(dict)
        for unit, by_arm in rows.items():
            if not {"A", "B"} <= set(by_arm):
                continue
            for s in suites_of(dict(suite=unit[0], seed=unit[2])):
                suites[s][unit] = {arm: pooled(by_arm[arm]) for arm in ("A", "B")}
        tr["suites"] = {}
        for s, units in sorted(suites.items()):
            a = {u: v["A"] for u, v in units.items()}
            b = {u: v["B"] for u, v in units.items()}
            pa, pb = pooled(list(a.values())), pooled(list(b.values()))
            per_unit = {"|".join(map(str, u)): dict(A_tps=a[u]["tps"], B_tps=b[u]["tps"],
                                                     gain_pct=100 * (b[u]["tps"] / a[u]["tps"] - 1),
                                                     A_accept=a[u]["accept"], B_accept=b[u]["accept"],
                                                     A_ms_rd=a[u]["ms_rd"], B_ms_rd=b[u]["ms_rd"])
                        for u in units}
            # Block noise: per-pass pooled TPS of this suite, in pass order.
            per_pass = {}
            for lab, (arm, d) in P.items():
                rr = [r for r in d["rows"] if s in suites_of(r) and (r["suite"], r["workload"], r["seed"]) in units]
                if rr:
                    per_pass[lab] = dict(arm=arm, **pooled(rr))
            tr["suites"][s] = dict(
                units=len(units), A=pa, B=pb, gain_pct=100 * (pb["tps"] / pa["tps"] - 1),
                ms_rd_delta=pb["ms_rd"] - pa["ms_rd"], accept_delta=pb["accept"] - pa["accept"],
                ci95_gain_pct=bootstrap(units, a, b), per_pass=per_pass, per_unit=per_unit,
            )
        report["targets"][key] = tr
    return report


def main():
    run, phase, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
    arms = {}
    archive = "--archive" in sys.argv
    for a in sys.argv[4:]:
        if "=" in a:
            k, v = a.split("=", 1)
            arms[k] = v.split(",")
    rep = analyse(run, phase, arms, archive)
    C.save(out, rep)
    for key, tr in rep["targets"].items():
        print(key, "flags_identical", tr["turbo_flags_identical"], "greedy mismatched",
              tr["greedy"]["mismatched_units"], "/", tr["greedy"]["units"], "T1 same-seed mismatched",
              tr["sampled_same_seed"]["mismatched_units"], "/", tr["sampled_same_seed"]["units"])
        if "exp14_archive_pass0" in tr:
            x = tr["exp14_archive_pass0"]
            print("   archive pass0 ids_equal", x["ids_equal"], "/", x["compared"], "commits_equal", x["commits_equal"])
        for s, v in tr["suites"].items():
            print(f"   {s:28s} n={v['units']:2d} A={v['A']['tps']:7.2f} B={v['B']['tps']:7.2f} "
                  f"gain={v['gain_pct']:+.2f}% CI[{v['ci95_gain_pct'][0]:+.2f},{v['ci95_gain_pct'][1]:+.2f}] "
                  f"ms_rd {v['A']['ms_rd']:.2f}->{v['B']['ms_rd']:.2f} acc {v['A']['accept']:.3f}->{v['B']['accept']:.3f}")


if __name__ == "__main__":
    main()
