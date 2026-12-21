"""Public HuggingFace dataset loaders & deterministic manifest freezer for inkling_qa."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SEED = 20261130
HARNESS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_DIR = HARNESS_ROOT / "manifests"
TARGET_REPO = "thinkingmachines/Inkling-2-Mini"

PROFILES: dict[str, dict[str, Any]] = {
    "smoke": {
        "coding_humanevalplus": 4,
        "coding_mbppplus": 4,
        "math_math500": 4,
        "math_gsm8k": 4,
        "knowledge_mmlu_pro": 8,
        "instruction_ifeval": 8,
        "longctx_longbench_v2": 2,
        "longctx_mrcr": 2,
        "longbench_max_chars": 75_000,
        "mrcr_max_chars": 96_000,
        "t1_per_dataset": 1,
        "kl_tokens": {"wikitext": 512, "code": 256, "math": 256},
    },
    "standard": {
        "coding_humanevalplus": 32,
        "coding_mbppplus": 32,
        "math_math500": 40,
        "math_gsm8k": 30,
        "knowledge_mmlu_pro": 70,
        "instruction_ifeval": 60,
        "longctx_longbench_v2": 20,
        "longctx_mrcr": 16,
        "longbench_max_chars": 75_000,
        "mrcr_max_chars": 96_000,
        "t1_per_dataset": 3,
        "kl_tokens": {"wikitext": 4096, "code": 2048, "math": 2048},
    },
    "full": {
        "coding_humanevalplus": 164,
        "coding_mbppplus": 378,
        "math_math500": 500,
        "math_gsm8k": 300,
        "knowledge_mmlu_pro": 420,
        "instruction_ifeval": 541,
        "longctx_longbench_v2": 80,
        "longctx_mrcr": 40,
        "longbench_max_chars": 96_000,
        "mrcr_max_chars": 96_000,
        "t1_per_dataset": 6,
        "kl_tokens": {"wikitext": 8192, "code": 4096, "math": 4096},
    },
}

DATASET_PROVENANCE = {
    "coding_humanevalplus": {"repo": "evalplus/humanevalplus", "split": "test", "category": "coding"},
    "coding_mbppplus": {"repo": "evalplus/mbppplus", "split": "test", "category": "coding"},
    "math_math500": {"repo": "HuggingFaceH4/MATH-500", "split": "test", "category": "math"},
    "math_gsm8k": {"repo": "openai/gsm8k", "config": "main", "split": "test", "category": "math"},
    "knowledge_mmlu_pro": {"repo": "TIGER-Lab/MMLU-Pro", "split": "test", "category": "knowledge"},
    "instruction_ifeval": {"repo": "google/IFEval", "split": "train", "category": "instruction"},
    "longctx_longbench_v2": {"repo": "zai-org/LongBench-v2", "file": "data.json", "category": "long_context"},
    "longctx_mrcr": {
        "repo": "openai/mrcr",
        "files": ["2needle/2needle_0.parquet", "4needle/4needle_0.parquet"],
        "category": "long_context",
    },
    "kl_wikitext": {"repo": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "test"},
}


@dataclass
class EvalItem:
    """Normalized benchmark item stored in a frozen JSONL manifest."""

    item_id: str
    dataset: str
    category: str
    grader: str
    prompt: str
    messages: list[dict[str, str]]
    meta: dict[str, Any]
    t1_sample_subset: bool = False
    approx_chars: int = 0
    tags: list[str] = field(default_factory=list)


def _stratified_sample(
    rows: list[tuple[str, Any]],
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Deterministically sample `n` items balanced across strata `(stratum_key, item)`."""
    if n >= len(rows):
        return [item for _, item in rows]
    buckets: dict[str, list[Any]] = defaultdict(list)
    for k, item in rows:
        buckets[str(k)].append(item)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[Any] = []
    idx_map = {k: 0 for k in keys}
    while len(chosen) < n:
        progressed = False
        for k in keys:
            pos = idx_map[k]
            if pos < len(buckets[k]):
                chosen.append(buckets[k][pos])
                idx_map[k] = pos + 1
                progressed = True
                if len(chosen) >= n:
                    break
        if not progressed:
            break
    return chosen


def _extract_mbpp_signature(code: str, test_list: list[str]) -> tuple[str, str]:
    """Extract function signature `def foo(...)` and entry_point from MBPP+ canonical code."""
    m = re.search(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*:", code, flags=re.M)
    if m:
        fn_name = m.group(1)
        sig = f"def {fn_name}({m.group(2).strip()}):"
        return fn_name, sig
    for t in test_list:
        m2 = re.search(r"assert\s+(?:set\()?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", t)
        if m2:
            fn_name = m2.group(1)
            return fn_name, f"def {fn_name}(...):"
    return "solution", "def solution(...):"


def _extract_gsm8k_answer(raw_answer: str) -> str:
    m = re.search(r"####\s*([^\n]+)", raw_answer)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw_answer.replace(",", ""))
    return nums[-1] if nums else ""


def _load_local_tokenizer():
    """Load cached Inkling-2-Mini tokenizer offline if present, else return None."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(TARGET_REPO, local_files_only=True)
    except Exception:
        return None


def _build_humaneval_items(n: int, rng: random.Random) -> tuple[list[EvalItem], list[dict[str, Any]]]:
    from datasets import load_dataset

    ds = load_dataset("evalplus/humanevalplus", split="test")
    all_rows = list(ds)
    sampled = _stratified_sample([(i % 8, r) for i, r in enumerate(all_rows)], n, rng)
    items: list[EvalItem] = []
    chosen_ids: set[str] = set()
    for r in sampled:
        tid = str(r["task_id"])
        chosen_ids.add(tid)
        prompt = (
            "Complete the following Python function cleanly and accurately. "
            "Include all necessary imports and the full function definition inside a single "
            "```python``` code block.\n\n"
            f"```python\n{r['prompt'].rstrip()}\n```"
        )
        items.append(
            EvalItem(
                item_id=f"heplus_{tid.replace('/', '_')}",
                dataset="coding_humanevalplus",
                category="coding",
                grader="humanevalplus",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "task_id": tid,
                    "entry_point": str(r["entry_point"]),
                    "prompt_prefix": str(r["prompt"]),
                    "test": str(r["test"]),
                },
                approx_chars=len(prompt),
                tags=["python", "evalplus"],
            )
        )
    # Return unused rows (or all rows sorted from end) for disjoint KL code corpus
    kl_pool = [r for r in reversed(all_rows) if str(r["task_id"]) not in chosen_ids]
    if len(kl_pool) < 20:
        kl_pool = list(reversed(all_rows))
    return items, kl_pool


def _build_mbpp_items(n: int, rng: random.Random) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("evalplus/mbppplus", split="test")
    all_rows = list(ds)
    sampled = _stratified_sample([(i % 8, r) for i, r in enumerate(all_rows)], n, rng)
    items: list[EvalItem] = []
    for r in sampled:
        tid = str(r["task_id"])
        test_list = [str(x) for x in (r.get("test_list") or [])]
        test_imports = [str(x) for x in (r.get("test_imports") or [])]
        fn_name, sig = _extract_mbpp_signature(str(r.get("code", "")), test_list)
        example = test_list[0] if test_list else ""
        prompt = (
            f"Implement the Python function `{sig}` to solve the following task.\n\n"
            f"Task: {str(r['prompt']).strip()}\n"
            + (f"Example assertion: `{example}`\n" if example else "")
            + "\nOutput ONLY valid Python code inside a single ```python``` block."
        )
        items.append(
            EvalItem(
                item_id=f"mbppplus_{tid}",
                dataset="coding_mbppplus",
                category="coding",
                grader="mbppplus",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "task_id": tid,
                    "entry_point": fn_name,
                    "signature": sig,
                    "test_imports": test_imports,
                    "test_list": test_list,
                    "test": str(r["test"]),
                },
                approx_chars=len(prompt),
                tags=["python", "evalplus"],
            )
        )
    return items


def _build_math500_items(n: int, rng: random.Random) -> tuple[list[EvalItem], list[dict[str, Any]]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    all_rows = list(ds)
    sampled = _stratified_sample([(f"L{r.get('level', 0)}", r) for r in all_rows], n, rng)
    items: list[EvalItem] = []
    chosen_ids: set[str] = set()
    for idx, r in enumerate(sampled):
        uid = str(r.get("unique_id") or f"math500_{idx}")
        chosen_ids.add(uid)
        prompt = (
            f"{str(r['problem']).strip()}\n\n"
            "Show your reasoning step by step, put your final answer inside `\\boxed{...}`, "
            "and end the last line with `FINAL_ANSWER: <answer>`."
        )
        items.append(
            EvalItem(
                item_id=f"math500_{idx:03d}",
                dataset="math_math500",
                category="math",
                grader="math",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "unique_id": uid,
                    "answer": str(r["answer"]),
                    "level": int(r.get("level") or 0),
                    "subject": str(r.get("subject") or ""),
                },
                approx_chars=len(prompt),
                tags=[f"level_{r.get('level', 0)}", str(r.get("subject", ""))],
            )
        )
    kl_pool = [r for r in reversed(all_rows) if str(r.get("unique_id")) not in chosen_ids]
    if len(kl_pool) < 20:
        kl_pool = list(reversed(all_rows))
    return items, kl_pool


def _build_gsm8k_items(n: int, rng: random.Random) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    all_rows = list(ds)
    sampled = _stratified_sample([(i % 10, r) for i, r in enumerate(all_rows)], n, rng)
    items: list[EvalItem] = []
    for idx, r in enumerate(sampled):
        prompt = (
            f"{str(r['question']).strip()}\n\n"
            "Solve step by step and end the last line with `FINAL_ANSWER: <number>`."
        )
        items.append(
            EvalItem(
                item_id=f"gsm8k_{idx:04d}",
                dataset="math_gsm8k",
                category="math",
                grader="math",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "answer": _extract_gsm8k_answer(str(r["answer"])),
                },
                approx_chars=len(prompt),
                tags=["gsm8k"],
            )
        )
    return items


def _build_mmlu_pro_items(n: int, rng: random.Random) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    all_rows = list(ds)
    sampled = _stratified_sample([(str(r.get("category", "other")), r) for r in all_rows], n, rng)
    letters = "ABCDEFGHIJ"
    items: list[EvalItem] = []
    for r in sampled:
        options = [str(x) for x in (r.get("options") or [])]
        opt_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options) if i < len(letters))
        cat = str(r.get("category", "general"))
        prompt = (
            f"Subject: {cat}\n\n"
            f"Question: {str(r['question']).strip()}\n\n"
            f"Options:\n{opt_lines}\n\n"
            "Think concisely, then end the last line with `FINAL_ANSWER: <LETTER>`."
        )
        items.append(
            EvalItem(
                item_id=f"mmlupro_{r['question_id']}",
                dataset="knowledge_mmlu_pro",
                category="knowledge",
                grader="mcq",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "question_id": int(r["question_id"]),
                    "category": cat,
                    "answer": str(r["answer"]).strip().upper(),
                    "answer_index": int(r["answer_index"]),
                    "num_options": len(options),
                },
                approx_chars=len(prompt),
                tags=[cat],
            )
        )
    return items


def _build_ifeval_items(n: int, rng: random.Random) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    all_rows = list(ds)
    # Stratify by primary instruction constraint so every constraint family gets coverage
    sampled = _stratified_sample(
        [(r["instruction_id_list"][0] if r.get("instruction_id_list") else "unknown", r) for r in all_rows],
        n,
        rng,
    )
    items: list[EvalItem] = []
    for r in sampled:
        prompt = str(r["prompt"])
        inst_ids = [str(x) for x in r["instruction_id_list"]]
        # Strip None values cleanly for compact serialization while preserving all keys
        kwargs_list = [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]
        items.append(
            EvalItem(
                item_id=f"ifeval_{r['key']}",
                dataset="instruction_ifeval",
                category="instruction",
                grader="ifeval",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "key": int(r["key"]),
                    "instruction_id_list": inst_ids,
                    "kwargs": kwargs_list,
                },
                approx_chars=len(prompt),
                tags=inst_ids,
            )
        )
    return items


def _build_longbench_v2_items(n: int, max_chars: int, rng: random.Random) -> list[EvalItem]:
    from huggingface_hub import hf_hub_download

    lb_path = hf_hub_download("zai-org/LongBench-v2", "data.json", repo_type="dataset")
    raw = json.loads(Path(lb_path).read_text(encoding="utf-8"))
    filtered = [r for r in raw if len(str(r.get("context", ""))) <= max_chars]
    sampled = _stratified_sample([(str(r.get("domain", "other")), r) for r in filtered], n, rng)
    items: list[EvalItem] = []
    for r in sampled:
        ctx = str(r["context"])
        prompt = (
            "Read the context carefully and answer the multiple-choice question.\n\n"
            f"<context>\n{ctx}\n</context>\n\n"
            f"Question: {str(r['question']).strip()}\n\n"
            f"A. {str(r['choice_A']).strip()}\n"
            f"B. {str(r['choice_B']).strip()}\n"
            f"C. {str(r['choice_C']).strip()}\n"
            f"D. {str(r['choice_D']).strip()}\n\n"
            "End the last line with `FINAL_ANSWER: <A|B|C|D>`."
        )
        items.append(
            EvalItem(
                item_id=f"lbv2_{r['_id']}",
                dataset="longctx_longbench_v2",
                category="long_context",
                grader="mcq",
                prompt=prompt,
                messages=[{"role": "user", "content": prompt}],
                meta={
                    "lb_id": str(r["_id"]),
                    "domain": str(r.get("domain", "")),
                    "sub_domain": str(r.get("sub_domain", "")),
                    "difficulty": str(r.get("difficulty", "")),
                    "length": str(r.get("length", "")),
                    "answer": str(r["answer"]).strip().upper(),
                    "context_chars": len(ctx),
                },
                approx_chars=len(prompt),
                tags=[str(r.get("domain", "")), str(r.get("difficulty", ""))],
            )
        )
    return items


def _build_mrcr_items(n: int, max_chars: int, rng: random.Random) -> list[EvalItem]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows_by_needle: list[tuple[str, dict[str, Any]]] = []
    for needle_tag, fname in (("2needle", "2needle/2needle_0.parquet"), ("4needle", "4needle/4needle_0.parquet")):
        fpath = hf_hub_download("openai/mrcr", fname, repo_type="dataset")
        tbl = pq.read_table(fpath)
        cols = tbl.schema.names
        n_rows = tbl.num_rows
        n_chars_col = tbl["n_chars"].to_pylist()
        for i in range(n_rows):
            if int(n_chars_col[i]) <= max_chars:
                rec = {c: tbl[c][i].as_py() for c in cols}
                rec["_needle_tag"] = needle_tag
                rec["_row_idx"] = i
                rows_by_needle.append((needle_tag, rec))

    sampled = _stratified_sample(rows_by_needle, n, rng)
    items: list[EvalItem] = []
    for rec in sampled:
        raw_prompt = rec["prompt"]
        if isinstance(raw_prompt, str):
            parsed_msgs = json.loads(raw_prompt)
        else:
            parsed_msgs = list(raw_prompt)
        messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in parsed_msgs]
        last_user = messages[-1]["content"] if messages else ""
        total_chars = sum(len(m["content"]) for m in messages)
        items.append(
            EvalItem(
                item_id=f"mrcr_{rec['_needle_tag']}_{rec['_row_idx']:03d}",
                dataset="longctx_mrcr",
                category="long_context",
                grader="mrcr",
                prompt=last_user,
                messages=messages,
                meta={
                    "n_needles": int(rec["n_needles"]),
                    "desired_msg_index": int(rec["desired_msg_index"]),
                    "total_messages": int(rec["total_messages"]),
                    "n_chars": int(rec["n_chars"]),
                    "random_string_to_prepend": str(rec["random_string_to_prepend"]),
                    "answer": str(rec["answer"]),
                },
                approx_chars=total_chars,
                tags=[rec["_needle_tag"]],
            )
        )
    return items


def _assign_t1_subset(items: list[EvalItem], per_dataset: int) -> None:
    """Deterministically tag `per_dataset` items per dataset for T=1.0 multi-seed evaluation."""
    counts: dict[str, int] = defaultdict(int)
    for it in items:
        if counts[it.dataset] < per_dataset:
            it.t1_sample_subset = True
            counts[it.dataset] += 1


def _chunk_text_tokens(
    name_prefix: str,
    domain: str,
    text: str,
    target_tokens: int,
    tokenizer,
    chunk_size: int = 512,
) -> list[dict[str, Any]]:
    """Build deterministic ~512-token segments from `text` up to `target_tokens`."""
    chunks: list[dict[str, Any]] = []
    if tokenizer is not None:
        raw_tok = getattr(tokenizer, "tokenizer", tokenizer)
        ids = [int(x) for x in raw_tok.encode(text)]
        ids = ids[:target_tokens]
        for off in range(0, len(ids), chunk_size):
            sl = ids[off : off + chunk_size]
            if len(sl) >= 32:
                chunks.append(
                    {
                        "segment_id": f"{name_prefix}_{len(chunks):02d}",
                        "domain": domain,
                        "num_tokens": len(sl),
                        "token_ids": sl,
                        "text": raw_tok.decode(sl),
                    }
                )
        return chunks

    # Fallback when tokenizer is absent: ~4 chars per token
    target_chars = target_tokens * 4
    clipped = text[:target_chars]
    char_step = chunk_size * 4
    for off in range(0, len(clipped), char_step):
        part = clipped[off : off + char_step].strip()
        if len(part) >= 128:
            chunks.append(
                {
                    "segment_id": f"{name_prefix}_{len(chunks):02d}",
                    "domain": domain,
                    "num_tokens": None,
                    "token_ids": None,
                    "text": part,
                }
            )
    return chunks


def _build_kl_corpus(
    profile: str,
    kl_spec: dict[str, int],
    he_kl_pool: list[dict[str, Any]],
    math_kl_pool: list[dict[str, Any]],
) -> dict[str, Any]:
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(str(r["text"]).strip() for r in wt if len(str(r["text"]).strip()) > 80)

    code_parts = []
    for r in he_kl_pool[:30]:
        code_parts.append(f"{r['prompt'].rstrip()}\n{r['canonical_solution'].rstrip()}")
    code_text = "\n\n".join(code_parts)

    math_parts = []
    for r in math_kl_pool[:40]:
        math_parts.append(f"Problem: {r['problem'].strip()}\nSolution: {r['solution'].strip()}")
    math_text = "\n\n".join(math_parts)

    tok = _load_local_tokenizer()
    segments: list[dict[str, Any]] = []
    segments.extend(_chunk_text_tokens("wikitext", "prose", wt_text, kl_spec["wikitext"], tok))
    segments.extend(_chunk_text_tokens("humaneval_sol", "code", code_text, kl_spec["code"], tok))
    segments.extend(_chunk_text_tokens("math500_sol", "math", math_text, kl_spec["math"], tok))

    return {
        "profile": profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_repo": TARGET_REPO if tok is not None else None,
        "total_segments": len(segments),
        "total_tokens": sum(s["num_tokens"] for s in segments if s["num_tokens"] is not None),
        "segments": segments,
    }


def prepare_manifest(
    profile: str,
    *,
    out_dir: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Download public HuggingFace benchmarks and freeze deterministic JSONL + KL manifests."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {list(PROFILES)}")
    cfg = PROFILES[profile]
    rng = random.Random(seed)
    dest = out_dir or DEFAULT_MANIFEST_DIR
    dest.mkdir(parents=True, exist_ok=True)

    he_items, he_kl_pool = _build_humaneval_items(cfg["coding_humanevalplus"], rng)
    mbpp_items = _build_mbpp_items(cfg["coding_mbppplus"], rng)
    math_items, math_kl_pool = _build_math500_items(cfg["math_math500"], rng)
    gsm_items = _build_gsm8k_items(cfg["math_gsm8k"], rng)
    mmlu_items = _build_mmlu_pro_items(cfg["knowledge_mmlu_pro"], rng)
    ifeval_items = _build_ifeval_items(cfg["instruction_ifeval"], rng)
    lb_items = _build_longbench_v2_items(
        cfg["longctx_longbench_v2"], cfg["longbench_max_chars"], rng
    )
    mrcr_items = _build_mrcr_items(cfg["longctx_mrcr"], cfg["mrcr_max_chars"], rng)

    all_items: list[EvalItem] = (
        he_items
        + mbpp_items
        + math_items
        + gsm_items
        + mmlu_items
        + ifeval_items
        + lb_items
        + mrcr_items
    )
    _assign_t1_subset(all_items, cfg["t1_per_dataset"])

    jsonl_path = dest / f"{profile}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")

    kl_corpus = _build_kl_corpus(profile, cfg["kl_tokens"], he_kl_pool, math_kl_pool)
    kl_path = dest / f"kl_corpus_{profile}.json"
    kl_path.write_text(json.dumps(kl_corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sha256 = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    kl_sha256 = hashlib.sha256(kl_path.read_bytes()).hexdigest()

    counts_by_dataset: dict[str, int] = defaultdict(int)
    counts_by_category: dict[str, int] = defaultdict(int)
    for it in all_items:
        counts_by_dataset[it.dataset] += 1
        counts_by_category[it.category] += 1

    meta_obj = {
        "profile": profile,
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_items": len(all_items),
        "t1_subset_items": sum(1 for it in all_items if it.t1_sample_subset),
        "counts_by_dataset": dict(counts_by_dataset),
        "counts_by_category": dict(counts_by_category),
        "manifest_file": jsonl_path.name,
        "manifest_sha256": sha256,
        "kl_corpus_file": kl_path.name,
        "kl_corpus_sha256": kl_sha256,
        "kl_total_tokens": kl_corpus["total_tokens"],
        "provenance": DATASET_PROVENANCE,
    }
    meta_path = dest / f"{profile}.meta.json"
    meta_path.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
    return jsonl_path, meta_path


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Load an EvalItem JSONL manifest into a list of dicts."""
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
