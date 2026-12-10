"""Gate F3 analysis (amended rule, f1_f2_f3_amendment.json): block-level inference.

Usage: python3 f3_analysis.py <run>
Writes <run>/shortlist_paired_eval.json.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402
from paired_analysis import analyse, pooled, suites_of  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def interval(gains):
    m = statistics.fmean(gains)
    if len(gains) < 2:
        return dict(n=len(gains), mean=m, lo=None, hi=None, min=m, max=m)
    se = statistics.stdev(gains) / math.sqrt(len(gains))
    t = T95[len(gains) - 1]
    return dict(n=len(gains), mean=m, sd=statistics.stdev(gains), lo=m - t * se, hi=m + t * se,
                min=min(gains), max=max(gains), t=t)


def block_gain(run, a_labels, b_labels, suite=None):
    rows = {"A": [], "B": []}
    for arm, labs in (("A", a_labels), ("B", b_labels)):
        for lab in labs:
            ph, _, short = lab.rpartition(":")
            d = C.read(run / f"{ph}-{short}.json")
            rows[arm] += [r for r in d["rows"] if suite is None or suite in suites_of(r)]
    pa, pb = pooled(rows["A"]), pooled(rows["B"])
    return 100 * (pb["tps"] / pa["tps"] - 1), pa, pb


def branch(run):
    blocks = {"base": [(["f3:A1", "f3:A2"], ["f3:B1", "f3:B2"]), (["f3:A3", "f3:A4"], ["f3:B3", "f3:B4"])],
              "uncensored": [(["f3:Au1", "f3:Au2"], ["f3:Bu1", "f3:Bu2"])]}
    out = dict(blocks=[], per_target={})
    gains = []
    for key, bl in blocks.items():
        for i, (a, b) in enumerate(bl):
            g, pa, pb = block_gain(run, a, b)
            gains.append(g)
            out["blocks"].append(dict(target=key, block=i + 1, A=a, B=b, gain_pct=g, A_tps=pa["tps"], B_tps=pb["tps"],
                                      A_accept=pa["accept"], B_accept=pb["accept"], A_ms_rd=pa["ms_rd"], B_ms_rd=pb["ms_rd"]))
    out["across_blocks"] = interval(gains)
    labels = {"base": (["A1", "A2", "A3", "A4"], ["B1", "B2", "B3", "B4"]), "uncensored": (["Au1", "Au2"], ["Bu1", "Bu2"])}
    for key, (a, b) in labels.items():
        rep = analyse(run, "f3", {"A": a, "B": b})["targets"][key]
        out["per_target"][key] = dict(
            greedy=dict(units=rep["greedy"]["units"], mismatched_units=rep["greedy"]["mismatched_units"],
                        detail=[d for d in rep["greedy"]["detail"] if not d["ids_identical"]]),
            sampled_same_seed=dict(units=rep["sampled_same_seed"]["units"],
                                   ids_differ=rep["sampled_same_seed"]["mismatched_units"]),
            turbo={k: v["turbo"] for k, v in rep["passes"].items()},
            frspec={k: v["frspec"] for k, v in rep["passes"].items()},
            frspec_v={k: v["frspec_v"] for k, v in rep["passes"].items()},
            trees={k: [v["tree"]["branch"], v["tree"]["head"][:7], v["tree"]["status"]] for k, v in rep["passes"].items()},
            suites={s: dict(gain_pct=v["gain_pct"], A_tps=v["A"]["tps"], B_tps=v["B"]["tps"],
                            accept=[v["A"]["accept"], v["B"]["accept"]], ms_rd=[v["A"]["ms_rd"], v["B"]["ms_rd"]],
                            per_pass_tps={k: x["tps"] for k, x in v["per_pass"].items()}, units=v["units"],
                            ci95_gain_pct_unit_bootstrap=v["ci95_gain_pct"],
                            per_unit_paired=v["per_unit"])
                    for s, v in rep["suites"].items()},
            note_unit_bootstrap=("ci95_gain_pct_unit_bootstrap resamples units (prompt x seed), 10,000 times; it "
                                 "UNDERSTATES pass-level noise (on bit-identical G1 work it excluded zero). The "
                                 "decision statistic is the block-level interval in across_blocks."))
    return out


def null_calibration(run):
    """The same block statistic on the G1 passes (bit-identical work)."""
    gains = []
    det = []
    for a, b in ((["g1:A1", "g1:A2"], ["g1:B1", "g1:B2"]), (["g1b2:A3", "g1b2:A4"], ["g1b2:B3", "g1b2:B4"]),
                 (["g1:Au"], ["g1:Bu"])):
        g, _, _ = block_gain(run, a, b)
        gains.append(g)
        det.append(dict(A=a, B=b, gain_pct=g))
    iv = interval(gains)
    return dict(blocks=det, across_blocks=iv, includes_zero=iv["lo"] <= 0 <= iv["hi"])


def inproc(run, key="base"):
    p = run / f"f3-inproc-{key}.json"
    if not p.exists():
        return None
    d = C.read(p)
    S = next(n for n in d["v_short"] if n.startswith("stock"))
    E = next(n for n in d["v_short"] if n.startswith("empirical"))
    rows = d["rows"]
    by_block = defaultdict(list)
    for r in rows:
        by_block[r["block"]].append(r)
    gains, aa_s, aa_e, per_block = [], [], [], []
    for b, rs in sorted(by_block.items()):
        ps, pe = pooled([r for r in rs if r["arm"] == S]), pooled([r for r in rs if r["arm"] == E])
        g = 100 * (pe["tps"] / ps["tps"] - 1)
        gains.append(g)
        s0, s3 = pooled([r for r in rs if r["slot"] == 0]), pooled([r for r in rs if r["slot"] == 3])
        e1, e2 = pooled([r for r in rs if r["slot"] == 1]), pooled([r for r in rs if r["slot"] == 2])
        aa_s.append(100 * (s3["tps"] / s0["tps"] - 1))
        aa_e.append(100 * (e2["tps"] / e1["tps"] - 1))
        per_block.append(dict(block=b, gain_pct=g, S=ps, E=pe, aa_stock_slot3_vs_slot0_pct=aa_s[-1],
                              aa_emp_slot2_vs_slot1_pct=aa_e[-1]))
    # Greedy identity: every T0 unit, every slot and block, one token sequence.
    t0 = defaultdict(set)
    t1 = defaultdict(lambda: defaultdict(set))
    for r in rows:
        k = (r["suite"], r["workload"], r["seed"])
        if r["seed"] is None:
            t0[k].add(json.dumps(r["ids"]))
        else:
            t1[k][r["arm"]].add(json.dumps(r["ids"]))
    # Stock state vs the hardening branch tokens (G1 B passes, same prompts, T0).
    g1b = C.read(run / "g1-B1.json") if key == "base" else C.read(run / "g1-Bu.json")
    hard = {(r["suite"], r["workload"]): r["ids"] for r in g1b["rows"] if r["seed"] is None}
    stock_vs_hardening = sum(
        json.dumps(hard[(k[0], k[1])]) in v for k, v in t0.items() if (k[0], k[1]) in hard)
    suites = {}
    for s in ("exp11_anchor_t1", "exp14_heldout_t0", "exp14_heldout_t1"):
        ps = pooled([r for r in rows if r["arm"] == S and s in suites_of(r)])
        pe = pooled([r for r in rows if r["arm"] == E and s in suites_of(r)])
        suites[s] = dict(gain_pct=100 * (pe["tps"] / ps["tps"] - 1), S_tps=ps["tps"], E_tps=pe["tps"],
                         accept=[ps["accept"], pe["accept"]], ms_rd=[ps["ms_rd"], pe["ms_rd"]])
    allS, allE = pooled([r for r in rows if r["arm"] == S]), pooled([r for r in rows if r["arm"] == E])
    return dict(key=key, sids_sha256=d["sids_sha256"], v_short=d["v_short"], blocks=len(by_block),
                per_block=per_block, across_blocks=interval(gains),
                aa_null_stock=interval(aa_s), aa_null_empirical=interval(aa_e),
                greedy_units=len(t0), greedy_mismatched_units=sum(len(v) > 1 for v in t0.values()),
                stock_state_equals_hardening_tokens=f"{stock_vs_hardening}/{len(hard)}",
                sampled_units=len(t1), sampled_units_arms_differ=sum(len(v[S] | v[E]) > 1 for v in t1.values()),
                pooled=dict(S=allS, E=allE, gain_pct=100 * (allE["tps"] / allS["tps"] - 1),
                            accept_delta=allE["accept"] - allS["accept"], ms_rd_delta=allE["ms_rd"] - allS["ms_rd"]),
                suites=suites)


def main():
    run = Path(sys.argv[1]).resolve()
    br = branch(run)
    nc = null_calibration(run)
    ip = inproc(run)
    mb = C.read(run / "lattice_microbench.json")
    greedy_ok = all(t["greedy"]["mismatched_units"] == 0 for t in br["per_target"].values()) and \
        (ip is None or ip["greedy_mismatched_units"] == 0)
    b_ok = ip is not None and ip["across_blocks"]["mean"] >= 0.5 and ip["across_blocks"]["lo"] > 0
    worst = min(v["gain_pct"] for t in br["per_target"].values() for v in t["suites"].values())
    c_ok = br["across_blocks"]["mean"] >= 0 and worst >= -1.0
    ties = {}
    for key in ("base", "uncensored"):
        p = run / f"f3-greedy-tie-audit-{key}.json"
        if p.exists():
            t = C.read(p)
            ties[key] = dict(units_compared=t["units_compared"], differing_units=t["differing_units"],
                             verified_ties=t["verified_ties"], criterion=t["criterion"],
                             differences=[{k: v for k, v in d.items() if k not in ("stock_ids", "emp_ids")}
                                          for d in t["differences"]])
    res = dict(
        greedy_tie_audit=ties,
        rule=C.read(run / "f1_f2_f3_amendment.json")["F3_amendment"],
        arms=dict(A="exp15f-hardening (stock FR-Spec 65,536)", B="exp15f-shortlist (empirical 49,152)"),
        branch_abba=br, g1_null_calibration=nc, in_process=ip,
        microbench=dict(sids_sha256=mb["sids_sha256"], arms=mb["arms"], fallback_identical=mb["fallback_identical"],
                        fallback_fired=mb["fallback_fired"]),
        decision=dict(a_greedy_zero_mismatch=greedy_ok, b_inprocess_gain=b_ok, c_branch_no_regression=c_ok,
                      branch_worst_suite_gain_pct=worst, null_calibration_includes_zero=nc["includes_zero"],
                      F3="PASS" if (greedy_ok and b_ok and c_ok) else "NOT MET"),
    )
    C.save(run / "shortlist_paired_eval.json", res)
    print(json.dumps(res["decision"], indent=1))
    print("branch blocks", [(b["target"], b["block"], round(b["gain_pct"], 3)) for b in br["blocks"]],
          {k: round(v, 3) if isinstance(v, float) else v for k, v in br["across_blocks"].items()})
    print("G1 null", [round(b["gain_pct"], 3) for b in nc["blocks"]], nc["includes_zero"])
    if ip:
        print("inproc blocks", [round(b["gain_pct"], 3) for b in ip["per_block"]],
              {k: round(v, 3) if isinstance(v, float) else v for k, v in ip["across_blocks"].items()},
              "AA stock", [round(x, 3) for x in [b["aa_stock_slot3_vs_slot0_pct"] for b in ip["per_block"]]],
              "greedy mism", ip["greedy_mismatched_units"], "stock==hardening", ip["stock_state_equals_hardening_tokens"])
        print("inproc pooled", {k: round(v, 4) for k, v in ip["pooled"].items() if isinstance(v, float)})
    for key, t in br["per_target"].items():
        print(key, "greedy mismatched", t["greedy"]["mismatched_units"], "/", t["greedy"]["units"])
        for s, v in t["suites"].items():
            print(f"   {s:28s} gain {v['gain_pct']:+.3f}%  acc {v['accept'][0]:.3f}->{v['accept'][1]:.3f} "
                  f"ms_rd {v['ms_rd'][0]:.2f}->{v['ms_rd'][1]:.2f}")


if __name__ == "__main__":
    main()
