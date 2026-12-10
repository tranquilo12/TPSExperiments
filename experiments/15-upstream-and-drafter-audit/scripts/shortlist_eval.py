"""Exp 15F Gate F1 (part 2): rank empirical shortlists, select weights on dev, score sealed sets.

Usage (PYTHONPATH=<staging>/src, venv python):
  shortlist_eval.py <run> stock      # stock FR-Spec lists (staging _build_inkling_frspec_ids) + is_ascii
  shortlist_eval.py <run> rank       # empirical rankings for every declared weight config
  shortlist_eval.py <run> dev        # choose the weight config on the dev split ONLY
  shortlist_eval.py <run> sealed     # score sealed sets once; leakage audit; write shortlist_offline_eval.json

Coverage definitions (per generated span; prompt = every token before the span):
  static  : generated token in the shortlist
  merged  : exact prepare_frspec_prompt emulation: >5% non-ASCII prompt tokens -> full head (covered);
            else shortlist + sorted(prompt ids not in shortlist)[:2048]
  audit   : shortlist + all prompt ids (no cap, no fallback) - reproduces the Exp 15 audit column
"""

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402

V = 200058
SIZES = (24576, 32768, 49152)
STOCK_SIZES = (32768, 49152, 65536)
PUBLIC = dict(chat_en=.36, tech_en=.08, code_py=.15, code_js=.06, code_cpp=.03, code_rust=.03, code_sh=.02,
              math=.15, json=.07, multi=.05)
CONFIGS = {
    "public": dict(PUBLIC),
    "mix15": {**{k: v * 0.85 for k, v in PUBLIC.items()}, "onpolicy": 0.15},
    "mix30": {**{k: v * 0.70 for k, v in PUBLIC.items()}, "onpolicy": 0.30},
}
E11_T4 = C.E11 / "runs/20261130T1745Z-v3-quality/tier4-generations.jsonl.gz"
E11_REPLAY = C.E11 / "runs/20261130T1740Z-code-replay.json.gz"


def ids_sha(ids) -> str:
    return hashlib.sha256(",".join(map(str, np.asarray(ids).tolist())).encode()).hexdigest()


def sl_dir(run):
    d = run / "shortlists"
    d.mkdir(exist_ok=True)
    return d


# ----------------------------------------------------------------------------------- stock
def stock(run: Path) -> None:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    C.assert_engine(C.STAGING)
    from mlx_dspark.inkling_turbo import _build_inkling_frspec_ids

    snap = Path(C.snapshot(*C.DRAFTER))
    files = sorted(snap.glob("*.safetensors"))
    key, cb = None, None
    for f in files:
        w = mx.load(str(f))
        for k, v in w.items():
            if k.endswith("successor_codebook"):
                key, cb = k, v
    assert cb is not None
    snorm = np.asarray(mx.sqrt((cb[:V].astype(mx.float32) ** 2).sum(axis=-1)))
    out = dict(codebook_key=key, codebook_shape=list(cb.shape), lists={})
    for v in STOCK_SIZES:
        ids, is_ascii = _build_inkling_frspec_ids(snorm, v, vocab_out=V)
        np.save(sl_dir(run) / f"stock_frspec_{v}.npy", ids.astype(np.int32))
        out["lists"][f"stock_frspec_{v}"] = dict(size=int(len(ids)), sha256=ids_sha(ids))
    np.save(sl_dir(run) / "is_ascii.npy", is_ascii)
    out["is_ascii_true"] = int(is_ascii.sum())
    C.save(run / "shortlists/stock_lists.json", out)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------ rank
def pinned_mask() -> np.ndarray:
    import base64
    import string

    from shortlist_corpus import TOK_MODEL

    raw = [b""] * V
    for line in TOK_MODEL.read_bytes().splitlines():
        a = line.strip().split(b" ")
        if len(a) == 2 and int(a[1]) < V:
            raw[int(a[1])] = base64.b64decode(a[0])
    ws, dig, pun = set(b" \t\n\r\x0b\x0c"), set(b"0123456789"), set(string.punctuation.encode())
    m = np.zeros(V, dtype=bool)
    for t in range(V):
        b = raw[t]
        if t < 256 or t >= 199998 or not b or set(b) <= (ws | dig | pun):
            m[t] = True
    return m


def onpolicy_counts(run: Path) -> np.ndarray:
    g = C.read(run / "gen_outputs.json")
    assert g.get("complete")
    c = np.zeros(V, dtype=np.int64)
    for r in g["rows"]:
        if r["split"] == "build_onpolicy":
            ids = np.asarray(r["ids"], dtype=np.int64)
            c += np.bincount(ids[ids < V], minlength=V)
    return c


def rank(run: Path) -> None:
    counts = dict(np.load(run / "corpus_counts.npz"))
    counts["onpolicy"] = onpolicy_counts(run)
    pin = pinned_mask()
    out = dict(pinned=int(pin.sum()), domain_tokens={k: int(v.sum()) for k, v in counts.items()}, configs={})
    for name, w in CONFIGS.items():
        assert abs(sum(w.values()) - 1) < 1e-9, name
        score = np.zeros(V, dtype=np.float64)
        for d, wd in w.items():
            score += wd * counts[d] / max(counts[d].sum(), 1)
        ids = np.arange(V)
        # pinned first (by score desc, id asc), then the rest by score desc, id asc
        order = np.lexsort((ids, -score, ~pin))
        np.save(sl_dir(run) / f"empirical_{name}_rank.npy", order.astype(np.int32))
        out["configs"][name] = dict(weights=w, seen_ids=int((score > 0).sum()),
                                    rank_sha256=ids_sha(order), top20=order[:20].tolist())
    C.save(run / "shortlists/empirical_rankings.json", out)
    print(json.dumps({k: (v["seen_ids"], v["rank_sha256"][:12]) for k, v in out["configs"].items()}))


def empirical(run: Path, name: str, size: int) -> np.ndarray:
    order = np.load(sl_dir(run) / f"empirical_{name}_rank.npy")
    return np.sort(order[:size]).astype(np.int32)


# ---------------------------------------------------------------------------- eval sets
def st_tokens(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        a, b = h["tokens"]["data_offsets"]
        assert h["tokens"]["dtype"] == "I32"
        f.seek(8 + n + a)
        return np.frombuffer(f.read(b - a), dtype=np.int32).copy()


def set1():
    """Exp 14 sealed teacher cache: 532 rollouts, 680 spans, 206,451 generated tokens."""
    man = C.read(C.E14_RUN2 / "corpus_manifest.json")
    seqs = []
    for rid, rec in man["cache"].items():
        toks = st_tokens(C.E14_RUN2 / rec["file"])
        row = next(r for r in man["rows"] if r["id"] == rid)
        seqs.append(dict(id=rid, target=row["target"], category=row["category"], channel=row["channel"],
                         tokens=toks, spans=[tuple(s) for s in rec["spans"]]))
    return seqs


def set2(run):
    import gzip

    seqs = []
    for line in gzip.open(E11_T4):
        r = json.loads(line)
        if r["id"].split("_")[0] in ("code", "math", "struct"):
            t = np.asarray(r["prompt_ids"] + r["ids"], dtype=np.int32)
            seqs.append(dict(id="e11-" + r["id"], kind=r["id"].split("_")[0], tokens=t,
                             spans=[(len(r["prompt_ids"]), len(t))]))
    for r in json.load(gzip.open(E11_REPLAY))["rows"]:
        if r["arm"] == "v3":
            t = np.asarray(r["prompt_ids"] + r["ids"], dtype=np.int32)
            seqs.append(dict(id="e11-replay-" + r["workload"], kind="code", tokens=t,
                             spans=[(len(r["prompt_ids"]), len(t))]))
    for r in C.read(run / "gen_outputs.json")["rows"]:
        if r["split"] == "heldout_codemath":
            t = np.asarray(r["prompt_ids"] + r["ids"], dtype=np.int32)
            kind = "math" if ("MATH" in r["source"] or "gsm8k" in r["source"]) else "code"
            seqs.append(dict(id=r["id"], kind=kind, tokens=t, spans=[(len(r["prompt_ids"]), len(t))]))
    return seqs


def set_split(run, split):
    seqs = []
    for r in C.read(run / "gen_outputs.json")["rows"]:
        if r["split"] == split:
            t = np.asarray(r["prompt_ids"] + r["ids"], dtype=np.int32)
            seqs.append(dict(id=r["id"], kind=r["source"], tokens=t, spans=[(len(r["prompt_ids"]), len(t))]))
    return seqs


def mmmlu_text(run):
    import csv

    from shortlist_corpus import tokenizer

    tok = tokenizer()
    texts = []
    for f in sorted((run / "sources/mmmlu").glob("mmlu_*.csv")):
        with f.open(newline="", encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                if i % 2 == 1 and i < 2000:
                    texts.append(f"{r['Question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n")
    ids = np.concatenate([np.asarray(e.ids, dtype=np.int32) for e in tok.encode_batch(texts, add_special_tokens=False)])
    return ids[ids < V]


# ------------------------------------------------------------------------------ coverage
def coverage(seqs, lists, is_ascii):
    """lists: name -> sorted int32 ids. Returns per-list static/merged/audit coverage + fallback counts."""
    member = {}
    for name, ids in lists.items():
        m = np.zeros(V, dtype=bool)
        m[ids] = True
        member[name] = m
    res = {n: dict(gen=0, static=0, merged=0, audit=0, fallback_spans=0, extras_capped_spans=0) for n in lists}
    spans = 0
    for s in seqs:
        t = s["tokens"]
        for a, b in s["spans"]:
            gen = t[a:b]
            gen = gen[gen < V]
            prompt = t[:a]
            prompt = prompt[(prompt >= 0) & (prompt < V)]
            spans += 1
            non_ascii = int((~is_ascii[prompt]).sum())
            fallback = non_ascii * 20 > len(prompt)
            pset = np.unique(prompt)
            for n, m in member.items():
                r = res[n]
                r["gen"] += gen.size
                hit = m[gen]
                r["static"] += int(hit.sum())
                extra_all = pset[~m[pset]]
                aud = hit | np.isin(gen, extra_all)
                r["audit"] += int(aud.sum())
                if fallback:
                    r["merged"] += gen.size
                    r["fallback_spans"] += 1
                else:
                    extra = extra_all[:2048]                    # np.unique is sorted: same as sorted()[:2048]
                    r["extras_capped_spans"] += int(extra_all.size > 2048)
                    r["merged"] += int((hit | np.isin(gen, extra)).sum())
    for n, r in res.items():
        g = max(r["gen"], 1)
        r.update(static_cov=r["static"] / g, merged_cov=r["merged"] / g, audit_cov=r["audit"] / g)
    return dict(spans=spans, sequences=len(seqs), lists=res)


def static_text(ids, lists):
    return {n: float(np.isin(ids, l).mean()) for n, l in lists.items()}


def stock_lists(run):
    return {f"stock_frspec_{v}": np.load(sl_dir(run) / f"stock_frspec_{v}.npy") for v in STOCK_SIZES}


def dev(run: Path) -> None:
    is_ascii = np.load(sl_dir(run) / "is_ascii.npy")
    seqs = set_split(run, "dev")
    lists = dict(stock_lists(run))
    for name in CONFIGS:
        for s in SIZES:
            lists[f"empirical_{name}_{s}"] = empirical(run, name, s)
    cov = coverage(seqs, lists, is_ascii)
    pre = C.read(run / "f1_f2_preregistration.json")
    scores = {n: cov["lists"][f"empirical_{n}_32768"]["merged_cov"] for n in CONFIGS}
    best = max(scores.values())
    order = ["public", "mix15", "mix30"]                      # tie -> less on-policy weight
    chosen = next(n for n in order if best - scores[n] <= pre["dev_tie_tolerance"])
    out = dict(rule=pre["dev_selection_rule"], dev_merged_32k=scores, chosen=chosen, coverage=cov)
    C.save(run / "f1_dev_selection.json", out)
    print("dev merged@32k", {k: round(100 * v, 3) for k, v in scores.items()}, "chosen", chosen)
    for n, r in cov["lists"].items():
        print(f"  {n:28s} static {100 * r['static_cov']:.3f}  merged {100 * r['merged_cov']:.3f}")


def leakage(run, sets):
    from shortlist_corpus import SCRATCH, gram13

    build = np.load(SCRATCH / "corpus_13gram_hashes.npy")
    pow13 = np.array([pow(1000003, k, 1 << 64) for k in range(13)], dtype=np.uint64)
    ons = []
    for r in C.read(run / "gen_outputs.json")["rows"]:
        if r["split"] == "build_onpolicy":
            t = np.asarray(r["ids"])                   # the frequency build counts generated ids only
            if t.size >= 13:
                ons.append(gram13(t, pow13))
    build = np.union1d(build, np.concatenate(ons))
    from shortlist_corpus import tokenizer

    tok = tokenizer()
    out = {}
    for name, seqs in sets.items():
        tot = hits = 0
        prompt_hits = gen_hits = 0
        examples = {}
        for s in seqs:
            t = s["tokens"]
            a = s["spans"][0][0]
            if t.size < 13:
                continue
            g = gram13(t, pow13)
            k = np.minimum(np.searchsorted(build, g), build.size - 1)   # build is sorted unique
            hit = build[k] == g
            tot += g.size
            hits += int(hit.sum())
            prompt_hits += int(hit[: max(a - 12, 0)].sum())
            gen_hits += int(hit[max(a - 12, 0):].sum())
            for i in np.flatnonzero(hit):
                key = (tok.decode(t[i: i + 13].tolist(), skip_special_tokens=False),
                       "prompt" if i < a - 12 else "generated")
                examples[key] = examples.get(key, 0) + 1
        top = sorted(examples.items(), key=lambda kv: -kv[1])
        out[name] = dict(grams=tot, hits=hits, rate=hits / max(tot, 1), prompt_region_hits=prompt_hits,
                         generated_region_hits=gen_hits, distinct_matched_13grams=len(examples),
                         matched_13grams=[dict(text=k[0], region=k[1], count=v) for k, v in top])
    return out


def leakage_only(run: Path) -> None:
    """Recompute only the leakage section of shortlist_offline_eval.json (coverage untouched)."""
    res = C.read(run / "shortlist_offline_eval.json")
    sets = dict(S1_teacher_cache=set1(), S2_code_math=set2(run), S3_multilingual=set_split(run, "heldout_multi"))
    res["leakage_13gram_v1_superseded"] = {k: {x: v[x] for x in ("grams", "hits", "rate")}
                                           for k, v in res["leakage_13gram"].items() if isinstance(v, dict)}
    res["leakage_13gram"] = leakage(run, sets)
    res["leakage_13gram"]["note"] = ("v2: on-policy build hashes use generated ids only (the frequency build "
                                     "counts generated ids only); v1 also hashed on-policy prompt_ids, whose chat "
                                     "template repeats in every eval prompt")
    C.save(run / "shortlist_offline_eval.json", res)
    for k, v in res["leakage_13gram"].items():
        if isinstance(v, dict):
            print(k, {x: v[x] for x in ("grams", "hits", "rate", "prompt_region_hits", "generated_region_hits",
                                        "distinct_matched_13grams")})
            for e in v["matched_13grams"][:12]:
                print("    ", e["count"], e["region"], repr(e["text"])[:150])


def sealed(run: Path) -> None:
    pre = C.read(run / "f1_f2_preregistration.json")
    chosen = C.read(run / "f1_dev_selection.json")["chosen"]
    is_ascii = np.load(sl_dir(run) / "is_ascii.npy")
    lists = dict(stock_lists(run))
    for s in SIZES:
        lists[f"empirical_{s}"] = empirical(run, chosen, s)
    sets = dict(S1_teacher_cache=set1(), S2_code_math=set2(run), S3_multilingual=set_split(run, "heldout_multi"))
    res = dict(chosen_config=chosen, weights=CONFIGS[chosen], preregistration=pre,
               lists={n: dict(size=int(len(l)), sha256=ids_sha(l)) for n, l in lists.items()}, sets={})
    for name, seqs in sets.items():
        res["sets"][name] = coverage(seqs, lists, is_ascii)
        res["sets"][name]["generated_tokens"] = int(sum(b - a for s in seqs for a, b in s["spans"]))
        if name == "S2_code_math":
            for kind in ("code", "math", "struct"):
                sub = [s for s in seqs if s.get("kind") == kind]
                if sub:
                    res["sets"][name][f"by_kind_{kind}"] = coverage(sub, lists, is_ascii)
        if name == "S1_teacher_cache":
            for cat in ("chat", "anchor"):
                sub = [s for s in seqs if s["category"] == cat]
                res["sets"][name][f"by_category_{cat}"] = coverage(sub, lists, is_ascii)
        if name == "S3_multilingual":
            native = [s for s in seqs if "MMMLU" in s["kind"]]
            ascii_p = [s for s in seqs if "ascii" in s["kind"]]
            res["sets"][name]["native_prompts"] = coverage(native, lists, is_ascii)
            res["sets"][name]["ascii_prompts_nonascii_output"] = coverage(ascii_p, lists, is_ascii)
    res["sets"]["S3_multilingual"]["mmmlu_odd_text_static"] = static_text(mmmlu_text(run), lists)
    res["leakage_13gram"] = leakage(run, sets)
    # F1 decision per size, by the pre-registered rule.
    ref = "stock_frspec_65536"
    f1 = {}
    for s in SIZES:
        n = f"empirical_{s}"
        checks = {}
        for sn in ("S1_teacher_cache", "S2_code_math", "S3_multilingual"):
            L = res["sets"][sn]["lists"]
            checks[f"{sn}_merged"] = L[n]["merged_cov"] >= L[ref]["merged_cov"]
            if sn != "S3_multilingual":
                checks[f"{sn}_static"] = L[n]["static_cov"] >= L[ref]["static_cov"]
        nat = res["sets"]["S3_multilingual"]["native_prompts"]
        checks["S3_native_fallback_all"] = nat["lists"][n]["fallback_spans"] == nat["spans"]
        f1[n] = dict(checks=checks, pass_=all(checks.values()))
    res["F1"] = f1
    C.save(run / "shortlist_offline_eval.json", res)
    for sn, sv in res["sets"].items():
        print(sn, "spans", sv["spans"], "gen", sv.get("generated_tokens"))
        for n, r in sv["lists"].items():
            print(f"  {n:24s} static {100 * r['static_cov']:.3f} merged {100 * r['merged_cov']:.3f} "
                  f"audit {100 * r['audit_cov']:.3f} fallback {r['fallback_spans']}")
    print(json.dumps(res["leakage_13gram"], indent=1))
    print(json.dumps(f1, indent=1))


if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    {"stock": stock, "rank": rank, "dev": dev, "sealed": sealed, "leakage": leakage_only}[sys.argv[2]](run)
