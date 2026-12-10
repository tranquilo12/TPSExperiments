"""Exp 15F Gate F1 (part 1): build the license-clean, multi-domain frequency corpus.

Usage: venv python -B shortlist_corpus.py <run> {tokcheck|corpus}

tokcheck: prove tokenizer.json id->bytes == tiktoken/tokenizer.model for all 200,058 ids.
corpus:   assemble build-side documents per domain, tokenize with the Inkling-2-Mini
          tokenizer, write per-domain token counts (corpus_counts.npz), a source manifest
          (corpus_manifest.json: dataset ids, revisions, licenses, file sha256, doc and token
          counts) and the 13-gram fingerprint set for the leakage audit.

Build-side only. Excluded on purpose: Exp 14 teacher_cache and its prompts, the Exp 14
12 held-out prompts, the Exp 11 4 benchmark prompts and outputs, gsm8k test, HumanEval+,
MATH-500 (no license line), MMMLU odd rows (held out), wikitext (CC BY-SA).
"""

import base64
import csv
import glob
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402

V = 200058
HF = Path.home() / ".cache/huggingface"
BASE_SNAP = HF / "hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / C.TARGETS["base"][1]
TOK_JSON = BASE_SNAP / "tokenizer.json"
TOK_MODEL = BASE_SNAP / "tiktoken/tokenizer.model"
PYLIB = Path.home() / ".local/share/uv/python/cpython-3.13.15-macos-aarch64-none/lib/python3.13"
MLX_INC = Path.home() / ".local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx/include/mlx"
NODE = Path.home() / ".local/share/inkling-t3/pi/node_modules"
CARGO = Path.home() / ".cargo/registry/src/index.crates.io-1949cf8c6b5b557f"
BREW = Path("/opt/homebrew/Library/Homebrew")
PERMISSIVE = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "MIT OR Apache-2.0",
              "Apache-2.0 OR MIT", "MIT/Apache-2.0", "Apache-2.0/MIT", "(MIT OR Apache-2.0)",
              "Unlicense OR MIT", "MIT OR Unlicense", "Zlib OR Apache-2.0 OR MIT",
              "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT", "BlueOak-1.0.0"}

# Declared before any evaluation. Approximate mix of an assistant's chat/code/math traffic.
DOMAINS = ("chat_en", "tech_en", "code_py", "code_js", "code_cpp", "code_rust", "code_sh",
           "math", "json", "multi")


SCRATCH = Path("/private/tmp/claude-501/-Users-shriramsunder-Projects-MLResearch-TPSExperiments/"
               "df5ae0ed-6650-4481-b8dc-0286463cfc91/scratchpad/exp15f")


def gram13(ids, pow13):
    """uint64 hashes of every 13-token window (polynomial, wraps mod 2^64)."""
    win = np.lib.stride_tricks.sliding_window_view(np.asarray(ids, dtype=np.uint64), 13)
    return (win * pow13[None, :]).sum(axis=1, dtype=np.uint64)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TOK_JSON))


def tokcheck(run: Path) -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOK_JSON))
    raw = {}
    for line in TOK_MODEL.read_bytes().splitlines():
        a = line.strip().split(b" ")
        if len(a) == 2:
            raw[int(a[1])] = base64.b64decode(a[0])
    # GPT-2 byte <-> unicode table used by the ByteLevel pre-tokenizer/decoder.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    special = {i: t.content for i, t in tok.get_added_tokens_decoder().items()}
    vocab = tok.get_vocab(with_added_tokens=False)
    by_id = {i: s for s, i in vocab.items()}
    mism, checked = [], 0
    for i in range(V):
        if i in special:
            hb = special[i].encode()
        else:
            s = by_id.get(i)
            hb = None if s is None else bytes(inv[ch] for ch in s)
        if hb != raw.get(i):
            mism.append([i, None if hb is None else hb.hex(), None if raw.get(i) is None else raw[i].hex()])
        checked += 1
    # Round trip on mixed text: encode (tokenizer.json) and decode by tokenizer.model bytes.
    sample = ("def f(x):\n    return {'a': [1, 2, 3]}  # café naïve 東京 Привет 123456\n\n**Bold** — "
              "$\\frac{a}{b}$ ✓ <|end_message|>")
    ids = tok.encode(sample, add_special_tokens=False).ids
    rt = b"".join(raw[i] for i in ids).decode("utf-8") == sample
    out = dict(
        tokenizer_json=str(TOK_JSON), tokenizer_json_sha256=sha_file(TOK_JSON),
        tokenizer_model=str(TOK_MODEL), tokenizer_model_sha256=sha_file(TOK_MODEL),
        snapshots={k: dict(json=sha_file(p / "tokenizer.json"), model=sha_file(p / "tiktoken/tokenizer.model"))
                   for k, p in (("base_7a67ae2", BASE_SNAP.parent / "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"),
                                ("base_c9d0283", BASE_SNAP),
                                ("uncensored_4e5f06d", HF / "hub/models--OpenUncensored--Inkling-2-Mini-Uncensored/snapshots" / C.TARGETS["uncensored"][1]))},
        ids_checked=checked, special_ids=len(special), mismatches=len(mism), mismatch_examples=mism[:10],
        roundtrip_ok=rt,
    )
    out["pass"] = out["mismatches"] == 0 and rt and len({v["json"] for v in out["snapshots"].values()}) == 1 \
        and len({v["model"] for v in out["snapshots"].values()}) == 1
    C.save(run / "tokenizer_check.json", out)
    print(json.dumps({k: out[k] for k in ("ids_checked", "special_ids", "mismatches", "roundtrip_ok", "pass")}))


def arrow_rows(path: str):
    import pyarrow as pa

    with pa.memory_map(path) as src:
        try:
            table = pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(src).read_all()
    return table.to_pylist()


def hf_arrow(name: str, split_file: str):
    paths = sorted(glob.glob(str(HF / "datasets" / name / "**" / split_file), recursive=True))
    assert len(paths) == 1, (name, split_file, paths)
    return paths[0], arrow_rows(paths[0])


def card_license(repo_dir: str) -> str:
    p = sorted(glob.glob(str(HF / "hub" / repo_dir / "snapshots/*/README.md")))
    for line in Path(p[0]).read_text().splitlines():
        if line.lower().startswith("license:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def text_files(root: Path, patterns, max_bytes=300_000, minified_guard=True):
    out = []
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if not p.is_file() or p.is_symlink() or p.stat().st_size > max_bytes or p.stat().st_size == 0:
                continue
            try:
                t = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if minified_guard:
                lines = t.splitlines() or [""]
                if max(len(x) for x in lines) > 400 or len(t) / max(len(lines), 1) > 120:
                    continue
            out.append((p, t))
    return out


def node_packages():
    pk = []
    for pj in sorted(NODE.glob("**/package.json")):
        if "/test" in str(pj) or "/fixtures" in str(pj):
            continue
        try:
            d = json.loads(pj.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(d, dict) or "name" not in d or "version" not in d:
            continue
        lic = d.get("license")
        lic = lic.get("type") if isinstance(lic, dict) else lic
        if lic in PERMISSIVE:
            pk.append((pj.parent, d["name"], d["version"], lic))
    # Keep the outermost directory per package root (nested node_modules are separate entries).
    return pk


def cargo_crates():
    out = []
    for ct in sorted(CARGO.glob("*/Cargo.toml")):
        lic = None
        for line in ct.read_text().splitlines():
            if line.strip().startswith("license ") or line.strip().startswith("license="):
                lic = line.split("=", 1)[1].strip().strip('"')
                break
        if lic and any(x in lic for x in ("MIT", "Apache-2.0", "BSD", "Zlib")) and "GPL" not in lic:
            out.append((ct.parent, ct.parent.name, lic))
    return out


def documents():
    """Yield (domain, source_id, doc_text). Deterministic order. Records the manifest."""
    manifest = {}

    def rec(key, **kw):
        manifest.setdefault(key, dict(docs=0, files=[], **kw))
        return manifest[key]

    # --- chat_en: MRCR conversations (MIT), unique messages, deterministic hash order.
    mrcr = sorted(glob.glob(str(HF / "hub/datasets--openai--mrcr/snapshots/*/*/*.parquet")))
    import pyarrow.parquet as pq

    m = rec("openai/mrcr", revision=Path(mrcr[0]).parents[1].name, license=card_license("datasets--openai--mrcr"),
            domain="chat_en", use="all 800 rows; unique user+assistant messages, sha256 order, char cap")
    seen = {}
    for f in mrcr:
        m["files"].append(dict(path=f, sha256=sha_file(f)))
        for row in pq.read_table(f, columns=["prompt"]).to_pylist():
            for msg in json.loads(row["prompt"]):
                c = msg.get("content") or ""
                if isinstance(c, str) and len(c) > 40:
                    seen.setdefault(hashlib.sha256(c.encode()).hexdigest(), (msg.get("role"), c))
    budget = 22_000_000                                     # characters (~5M tokens)
    for h in sorted(seen):
        role, c = seen[h]
        if budget <= 0:
            break
        budget -= len(c)
        m["docs"] += 1
        yield "chat_en", "openai/mrcr", c
    m["unique_messages_available"] = len(seen)

    # --- chat_en: IFEval prompts (Apache-2.0)
    p, rows = hf_arrow("google___if_eval", "if_eval-train.arrow")
    m = rec("google/IFEval", revision=Path(p).parent.name, license=card_license("datasets--google--IFEval"),
            domain="chat_en", use="train prompts")
    m["files"].append(dict(path=p, sha256=sha_file(p)))
    for r in rows:
        m["docs"] += 1
        yield "chat_en", "google/IFEval", r["prompt"]

    # --- tech_en: MMLU-Pro (MIT): questions+options (test) and CoT (validation)
    for split in ("mmlu-pro-test.arrow", "mmlu-pro-validation.arrow"):
        p, rows = hf_arrow("TIGER-Lab___mmlu-pro", split)
        m = rec("TIGER-Lab/MMLU-Pro:" + split.split("-")[-1].split(".")[0], revision=Path(p).parent.name,
                license=card_license("datasets--TIGER-Lab--MMLU-Pro"), domain="tech_en",
                use="question + lettered options (+ cot_content)")
        m["files"].append(dict(path=p, sha256=sha_file(p)))
        for r in rows:
            opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
            t = f"Question: {r['question']}\nOptions:\n{opts}\n"
            if r.get("cot_content"):
                t += r["cot_content"]
            m["docs"] += 1
            yield "tech_en", "TIGER-Lab/MMLU-Pro", t

    # --- math: gsm8k train (MIT); hendrycks MATH train (MIT, downloaded, pinned)
    p, rows = hf_arrow("openai___gsm8k", "gsm8k-train.arrow")
    m = rec("openai/gsm8k:train", revision=Path(p).parent.name, license=card_license("datasets--openai--gsm8k"),
            domain="math", use="train question + answer (test split held out)")
    m["files"].append(dict(path=p, sha256=sha_file(p)))
    for r in rows:
        m["docs"] += 1
        yield "math", "openai/gsm8k", r["question"] + "\n" + r["answer"]
    m = rec("EleutherAI/hendrycks_math:train", revision="21a5633873b6a120296cce3e2df9d5550074f4a3",
            license="mit", domain="math", use="7 subject train splits; problem + solution (LaTeX)")
    for f in sorted(RUN_SOURCES.glob("hendrycks_math/*-train.parquet")):
        m["files"].append(dict(path=str(f), sha256=sha_file(f)))
        for r in pq.read_table(f).to_pylist():
            m["docs"] += 1
            yield "math", "EleutherAI/hendrycks_math", r["problem"] + "\n" + r["solution"]

    # --- code_py: MBPP+ (Apache-2.0) and CPython 3.13 stdlib top-level modules (PSF-2.0)
    p, rows = hf_arrow("evalplus___mbppplus", "mbppplus-test.arrow")
    m = rec("evalplus/mbppplus", revision=Path(p).parent.name, license=card_license("datasets--evalplus--mbppplus"),
            domain="code_py", use="prompt + code + test")
    m["files"].append(dict(path=p, sha256=sha_file(p)))
    for r in rows:
        m["docs"] += 1
        yield "code_py", "evalplus/mbppplus", f"# {r['prompt']}\n{r['code']}\n\n{r['test']}"
    m = rec("cpython-3.13.15:Lib", revision="uv cpython-3.13.15-macos-aarch64-none", license="PSF-2.0",
            domain="code_py", use="top-level Lib/*.py, files <= 300 kB")
    m["files"].append(dict(path=str(PYLIB / "LICENSE.txt"), sha256=sha_file(PYLIB / "LICENSE.txt")))
    for f, t in text_files(PYLIB, ["*.py"], minified_guard=False):
        m["docs"] += 1
        yield "code_py", "cpython", t

    # --- code_cpp: MLX headers (MIT)
    m = rec("mlx-0.32.5:include", revision="venv site-packages mlx 0.32.5", license="MIT", domain="code_cpp",
            use="include/mlx/**/*.h")
    for f, t in text_files(MLX_INC, ["**/*.h"], minified_guard=False):
        m["docs"] += 1
        yield "code_cpp", "mlx", t

    # --- code_js / json / code_sh: permissive npm packages of the pi agent install
    pk = node_packages()
    m_js = rec("npm:pi-node_modules", revision="local install", license="per-package (permissive only)",
               domain="code_js", use="*.js/*.mjs/*.cjs/*.ts, not minified")
    m_js["packages"] = [dict(name=n, version=v, license=lic) for _, n, v, lic in pk]
    m_json = rec("npm:pi-node_modules:json", revision="local install", license="per-package (permissive only)",
                 domain="json", use="*.json <= 100 kB (package.json, tsconfig, data)")
    m_sh = rec("npm+homebrew:shell", revision="local install", license="per-package permissive; Homebrew BSD-2-Clause",
               domain="code_sh", use="*.sh")
    done = set()
    js_budget = 9_000_000
    for root, name, ver, lic in pk:
        for f, t in text_files(root, ["*.js", "*.mjs", "*.cjs", "*.ts", "lib/**/*.js", "src/**/*.js",
                                      "src/**/*.ts", "dist/**/*.js", "dist/**/*.d.ts"]):
            if f in done or "node_modules" in str(f.relative_to(root)) or js_budget <= 0:
                continue
            done.add(f)
            js_budget -= len(t)
            m_js["docs"] += 1
            yield "code_js", f"npm:{name}", t
        for f, t in text_files(root, ["*.json", "**/*.json"], max_bytes=100_000, minified_guard=False):
            if f in done or "node_modules" in str(f.relative_to(root)):
                continue
            done.add(f)
            m_json["docs"] += 1
            yield "json", f"npm:{name}", t
        for f, t in text_files(root, ["**/*.sh"], minified_guard=False):
            if f in done or "node_modules" in str(f.relative_to(root)):
                continue
            done.add(f)
            m_sh["docs"] += 1
            yield "code_sh", f"npm:{name}", t
    m_sh["files"].append(dict(path="/opt/homebrew/LICENSE.txt", sha256=sha_file(Path("/opt/homebrew/LICENSE.txt"))))
    for f, t in text_files(BREW, ["*.sh", "**/*.sh"], minified_guard=False):
        m_sh["docs"] += 1
        yield "code_sh", "homebrew", t

    # --- code_rust (+ json/toml): cargo registry crates with permissive licenses
    m_rs = rec("crates.io:local-registry", revision="~/.cargo/registry/src", license="per-crate (MIT/Apache)",
               domain="code_rust", use="src/**/*.rs")
    crates = cargo_crates()
    m_rs["crates"] = [dict(name=n, license=lic) for _, n, lic in crates]
    rs_budget = 9_000_000
    for root, name, lic in crates:
        for f, t in text_files(root, ["src/**/*.rs", "*.rs"]):
            if rs_budget <= 0:
                break
            rs_budget -= len(t)
            m_rs["docs"] += 1
            yield "code_rust", f"crate:{name}", t
        for f, t in text_files(root, ["Cargo.toml"], minified_guard=False):
            m_json["docs"] += 1
            yield "json", f"crate:{name}", t

    # --- multi: MMMLU (MIT, downloaded, pinned). Even row indices only; odd rows held out.
    m = rec("openai/MMMLU:test", revision="325a01dc3e173cac1578df94120499aaca2e2504", license="mit",
            domain="multi", use="even row index only (odd rows = held-out eval set 3); question + options")
    for f in sorted(RUN_SOURCES.glob("mmmlu/mmlu_*.csv")):
        m["files"].append(dict(path=str(f), sha256=sha_file(f)))
        with f.open(newline="", encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                if i % 2 == 0 and i < 8000:
                    m["docs"] += 1
                    yield "multi", f"MMMLU:{f.stem}", f"{r['Question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n"
    documents.manifest = manifest


def corpus(run: Path) -> None:
    global RUN_SOURCES
    SCRATCH.mkdir(parents=True, exist_ok=True)
    RUN_SOURCES = run / "sources"
    tok = tokenizer()
    counts = {d: np.zeros(V, dtype=np.int64) for d in DOMAINS}
    docs = {d: 0 for d in DOMAINS}
    per_source = {}
    grams = []
    pow13 = np.array([pow(1000003, k, 1 << 64) for k in range(13)], dtype=np.uint64)
    batch, meta = [], []

    def flush():
        enc = tok.encode_batch(batch, add_special_tokens=False)
        for (dom, src), e in zip(meta, enc):
            ids = np.asarray(e.ids, dtype=np.int64)
            ids = ids[ids < V]
            counts[dom] += np.bincount(ids, minlength=V)
            docs[dom] += 1
            ps = per_source.setdefault(src.split(":")[0] if src.startswith(("npm", "crate", "MMMLU")) else src,
                                       dict(docs=0, tokens=0))
            ps["docs"] += 1
            ps["tokens"] += int(ids.size)
            # 13-token fingerprints (hashed) of every build document for the leakage audit.
            if ids.size >= 13:
                grams.append(gram13(ids, pow13))
        batch.clear()
        meta.clear()

    for dom, src, text in documents():
        batch.append(text)
        meta.append((dom, src))
        if len(batch) >= 256:
            flush()
    if batch:
        flush()
    np.savez_compressed(run / "corpus_counts.npz", **counts)
    uniq = np.unique(np.concatenate(grams)) if grams else np.zeros(0, np.uint64)
    np.save(SCRATCH / "corpus_13gram_hashes.npy", uniq)
    tokens = {d: int(counts[d].sum()) for d in DOMAINS}
    out = dict(
        tokenizer=dict(json=str(TOK_JSON), sha256=sha_file(TOK_JSON), model_sha256=sha_file(TOK_MODEL)),
        domains=list(DOMAINS), docs=docs, tokens=tokens, total_tokens=int(sum(tokens.values())),
        unique_ids={d: int((counts[d] > 0).sum()) for d in DOMAINS},
        unique_ids_all=int((sum(counts.values()) > 0).sum()),
        per_source=per_source, sources=documents.manifest,
        counts_file="corpus_counts.npz", counts_sha256=sha_file(run / "corpus_counts.npz"),
        gram13=dict(file=str(SCRATCH / "corpus_13gram_hashes.npy"), unique=int(uniq.size),
                    sha256=sha_file(SCRATCH / "corpus_13gram_hashes.npy"),
                    note="uint64 polynomial hash (base 1000003, mod 2^64) of every 13-token window; "
                         "kept outside the run folder for size; rebuilt by re-running this script"),
        script=str(Path(__file__).resolve()), script_sha256=sha_file(Path(__file__)),
        excluded=["Exp 14 teacher_cache and corpus_manifest prompts", "Exp 14 12 held-out prompts",
                  "Exp 11 4 benchmark prompts and all Exp 11 outputs", "openai/gsm8k test",
                  "evalplus/humanevalplus", "HuggingFaceH4/MATH-500 (no license line on card)",
                  "MMMLU odd rows", "Salesforce/wikitext (CC BY-SA 4.0)", "LookAtMyQuant shortlist_freq_32k.npy"],
    )
    C.save(run / "corpus_manifest.json", out)
    print(json.dumps({k: out[k] for k in ("docs", "tokens", "total_tokens", "unique_ids_all")}, indent=1))


RUN_SOURCES = None

if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    {"tokcheck": tokcheck, "corpus": corpus}[sys.argv[2]](run)
