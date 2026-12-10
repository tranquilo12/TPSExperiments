"""Deterministic prompt sets for the Exp 15F generation pass (base target, one GPU pass).

Splits (disjoint by item):
  build_onpolicy   - build side: model outputs on build-side source items (part of the frequency corpus)
  dev              - build side: other items, used ONLY to choose the declared mixture weights
  heldout_codemath - sealed eval set 2 (fresh): HumanEval+, MATH-500, gsm8k test, new code prompts
  heldout_multi    - sealed eval set 3 (fresh): MMMLU odd rows (native) + ASCII prompts with non-ASCII answers

Usage: venv python -B gen_prompts.py <run>
"""

import csv
import glob
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp15f_common as C  # noqa: E402
from shortlist_corpus import HF, arrow_rows  # noqa: E402

CODE_BUILD = [
    "Write a JavaScript function that debounces another function, with a leading-edge option and a cancel method. Include JSDoc comments and a short usage example.",
    "Implement a C++17 class template RingBuffer<T, N> with push, pop, and iteration support. Explain the memory layout.",
    "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, handling escaped quotes. Include unit tests.",
    "Write a POSIX shell script that rotates log files in a directory, keeping the newest five, and prints a summary.",
    "Write a TypeScript interface and a reducer for a shopping cart with add, remove, and quantity update actions.",
    "Write a SQL query that returns the top three customers by total order value per region, and explain the window function.",
    "Write a Go HTTP handler that returns JSON health information with uptime and version fields.",
    "Write a Python dataclass-based configuration loader that reads TOML, validates required keys, and reports all errors at once.",
]
CODE_DEV = [
    "Write a JavaScript class for an event emitter with on, off, and once methods.",
    "Write a C++ function that merges overlapping intervals in a std::vector<std::pair<int,int>>.",
    "Write a Rust struct for a bounded LRU cache using a HashMap and a VecDeque.",
    "Write a Bash script that checks disk usage and warns when any mount is above 90 percent.",
]
CODE_HELDOUT = [
    "Write a C++20 function that computes the edit distance between two strings using a single rolling row, and explain its complexity.",
    "Implement a thread-safe bounded queue in C++ with std::mutex and std::condition_variable, including a try_pop with a timeout.",
    "Write a JavaScript async function that retries a fetch call with exponential backoff, jitter, and AbortController support.",
    "Write a TypeScript generic function that groups an array of objects by a key and returns a Map, with full type annotations.",
    "Write a Rust program that counts word frequencies from standard input and prints the ten most common words.",
    "Implement a Rust enum-based expression evaluator for +, -, *, / with error handling for division by zero.",
    "Write a Bash script that finds the ten largest files under a directory, excluding .git folders, and prints human-readable sizes.",
    "Write a shell script with getopts that backs up a directory to a timestamped tar.gz archive and verifies the archive.",
]
ASCII_TO_NONASCII = [
    "Translate the following paragraph into Japanese: 'The library will extend its opening hours during the exam period, and students can reserve quiet study rooms online.'",
    "Write a short poem in Russian about the first snow of winter.",
    "Translate into Greek: 'The ferry leaves the harbor at seven in the morning and returns before sunset.'",
    "Write three sentences in Hindi that describe a busy railway station.",
    "Translate into Arabic: 'Please bring your passport and the printed confirmation to the front desk.'",
    "Explain in Korean how to make a cup of green tea, in four short steps.",
]


def ranked(items, salt):
    """Stable pseudo-random order by sha256(salt|key)."""
    return sorted(items, key=lambda kv: hashlib.sha256(f"{salt}|{kv[0]}".encode()).hexdigest())


def arrow(name, split):
    p = sorted(glob.glob(str(HF / "datasets" / name / "**" / split), recursive=True))
    assert len(p) == 1
    return arrow_rows(p[0])


def main(run: Path):
    ife = ranked([(r["key"], r["prompt"]) for r in arrow("google___if_eval", "if_eval-train.arrow")], "ifeval")
    mmlu = ranked([(r["question_id"], r) for r in arrow("TIGER-Lab___mmlu-pro", "mmlu-pro-test.arrow")], "mmlu")
    gtr = ranked([(i, r) for i, r in enumerate(arrow("openai___gsm8k", "gsm8k-train.arrow"))], "gsm8k-train")
    gte = ranked([(i, r) for i, r in enumerate(arrow("openai___gsm8k", "gsm8k-test.arrow"))], "gsm8k-test")
    mbpp = ranked([(r["task_id"], r) for r in arrow("evalplus___mbppplus", "mbppplus-test.arrow")], "mbpp")
    hep = ranked([(r["task_id"], r) for r in arrow("evalplus___humanevalplus", "humanevalplus-test.arrow")], "heval")
    m500 = ranked([(r["unique_id"], r) for r in arrow("HuggingFaceH4___math-500", "math-500-test.arrow")], "math500")
    import pyarrow.parquet as pq

    mtr = []
    for f in sorted((run / "sources/hendrycks_math").glob("*-train.parquet")):
        mtr += [(f"{f.stem}:{i}", r) for i, r in enumerate(pq.read_table(f).to_pylist())]
    mtr = ranked(mtr, "math-train")
    mm = {}
    for f in sorted((run / "sources/mmmlu").glob("mmlu_*.csv")):
        with f.open(newline="", encoding="utf-8") as fh:
            mm[f.stem.split("_")[1]] = list(csv.DictReader(fh))

    def mc(r, lang=None):
        q = r["question"] if lang is None else r["Question"]
        opts = (r["options"] if lang is None else [r[k] for k in "ABCD"])
        lines = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts))
        tail = ("Choose the correct option and explain your reasoning." if lang is None
                else "")
        return f"{q}\n\n{lines}\n\n{tail}".strip()

    rows = []

    def add(split, source, key, prompt, i):
        held = split.startswith("heldout")
        rows.append(dict(
            id=f"{split}-{len([r for r in rows if r['split'] == split]):03d}", split=split, source=source,
            key=str(key), prompt=prompt,
            channel="visible" if (i % 2 == 0 or split == "heldout_multi") else "natural",
            temperature=0.0 if held or i % 2 == 0 else 1.0,
            seed=1515000 + len(rows),
            budget=256 if split == "heldout_multi" else (384 if held else 320),
        ))

    # build_onpolicy: first slices; dev: the next slices (disjoint items).
    for split, (a, b) in (("build_onpolicy", (0, 1)), ("dev", (1, 2))):
        n = dict(build_onpolicy=dict(ife=32, mmlu=12, gtr=12, mtr=8, mbpp=8, mm=6),
                 dev=dict(ife=12, mmlu=6, gtr=6, mtr=4, mbpp=4, mm=4))[split]
        off = dict(ife=0, mmlu=0, gtr=0, mtr=0, mbpp=0, mm=0) if split == "build_onpolicy" else \
            dict(ife=32, mmlu=12, gtr=12, mtr=8, mbpp=8, mm=6)
        i = 0
        for k, p in ife[off["ife"]: off["ife"] + n["ife"]]:
            add(split, "google/IFEval", k, p, i); i += 1
        for k, r in mmlu[off["mmlu"]: off["mmlu"] + n["mmlu"]]:
            add(split, "TIGER-Lab/MMLU-Pro:test", k, mc(r), i); i += 1
        for k, r in gtr[off["gtr"]: off["gtr"] + n["gtr"]]:
            add(split, "openai/gsm8k:train", k, r["question"], i); i += 1
        for k, r in mtr[off["mtr"]: off["mtr"] + n["mtr"]]:
            add(split, "EleutherAI/hendrycks_math:train", k, r["problem"], i); i += 1
        for k, r in mbpp[off["mbpp"]: off["mbpp"] + n["mbpp"]]:
            add(split, "evalplus/mbppplus", k, r["prompt"].strip() + "\nWrite the Python function and explain it.", i); i += 1
        for j, p in enumerate(CODE_BUILD if split == "build_onpolicy" else CODE_DEV):
            add(split, "exp15f-handwritten-code", f"{split}-{j}", p, i); i += 1
        langs = sorted(mm)
        for j in range(n["mm"]):
            lang = langs[(j + (0 if split == "build_onpolicy" else 6)) % len(langs)]
            ev = [r for idx, r in enumerate(mm[lang]) if idx % 2 == 0]
            r = ranked([(idx, x) for idx, x in enumerate(ev)], f"mm-{split}-{lang}")[0][1]
            add(split, f"openai/MMMLU:{lang}:even", lang, mc(r, lang), i); i += 1
    i = 0
    for k, r in hep[:10]:
        add("heldout_codemath", "evalplus/humanevalplus", k,
            "Complete the following Python function and explain the approach.\n\n```python\n" + r["prompt"] + "```", i); i += 1
    for k, r in m500[:8]:
        add("heldout_codemath", "HuggingFaceH4/MATH-500", k, r["problem"], i); i += 1
    for k, r in gte[:6]:
        add("heldout_codemath", "openai/gsm8k:test", k, r["question"], i); i += 1
    for j, p in enumerate(CODE_HELDOUT):
        add("heldout_codemath", "exp15f-handwritten-code", f"heldout-{j}", p, i); i += 1
    i = 0
    for lang in sorted(mm):
        odd = [(idx, r) for idx, r in enumerate(mm[lang]) if idx % 2 == 1]
        for idx, r in ranked(odd, f"mm-heldout-{lang}")[:2]:
            add("heldout_multi", f"openai/MMMLU:{lang}:odd", f"{lang}:{idx}", mc(r, lang), i); i += 1
    for j, p in enumerate(ASCII_TO_NONASCII):
        add("heldout_multi", "exp15f-ascii-to-nonascii", f"ascii-{j}", p, i); i += 1
    # Disjointness: no prompt text repeats across splits.
    seen = {}
    for r in rows:
        h = hashlib.sha256(r["prompt"].encode()).hexdigest()
        assert h not in seen or seen[h] == r["split"], (r["id"], seen.get(h))
        seen[h] = r["split"]
    from collections import Counter

    C.save(run / "gen_prompts.json", dict(rows=rows, counts=dict(Counter(r["split"] for r in rows)),
                                          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(Counter(r["split"] for r in rows), Counter((r["split"], r["channel"]) for r in rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
