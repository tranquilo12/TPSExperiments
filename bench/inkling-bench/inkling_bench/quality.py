"""4-Tier Airtight Quality Verification Gate for Inkling-2-Mini kernel & drafter changes.

Tier 1: Kernel Unit Parity & Causality (`inkling_fused.selftest` + `tree_selftest`)
Tier 2: Full-Vocab Logit Distribution Fidelity (KL divergence at T=1.0, NLL/PPL delta,
        logit RMSE, top-1/top-5 agreement, disagreement margin distribution across M=1,4,7)
Tier 3: Speculative Losslessness Gate (SpecPilot §3.3 `token_force` judged strictly by
        the unmodified stock mlx-vlm forward on released bf16 weights)
Tier 4: Downstream Capability Eval Suite (executable Python coding, multi-step math,
        strict JSON/tool-use, and >4k long-context multi-needle retrieval)
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import mlx.core as mx

from .tasks import (
    CODING_TASKS,
    LONG_CONTEXT_TASKS,
    MATH_TASKS,
    PPL_TEXTS,
    STRUCTURED_TASKS,
    THROUGHPUT_PROMPTS,
)


# --------------------------------------------------------------------------- Tier 1: Unit selftest

def run_tier1_selftest(target) -> dict[str, Any]:
    """Run mlx-dspark's built-in bit-exact & causality selftests on the loaded Inkling model."""
    from mlx_dspark import inkling_fused as F

    lm = target.model.language_model
    t0 = time.perf_counter()
    results = F.selftest(lm, rows=2, seed=0)
    tree_ok = F.tree_selftest(lm, seed=0) if F.tree_supported(lm) else None
    dt = time.perf_counter() - t0
    required = ("sconv", "layer", "attn", "moe", "res", "ctrl", "kv", "mask", "model")
    passed = all(results.get(k, False) for k in required) and (tree_ok is not False)
    return {
        "passed": passed,
        "seconds": round(dt, 2),
        "kinds": results,
        "tree_selftest": tree_ok,
        "enabled_kinds": list(F.enabled_kinds(lm)),
    }


# --------------------------------------------------------------------------- Tier 2: Logit fidelity

def _teacher_force_logits(target, token_ids: list[int], width: int) -> mx.array:
    """Run teacher-forced forwards over `token_ids[:-1]` in chunks of `width`, returning fp32 [L, V]."""
    cache = target.make_cache()
    seq = token_ids[:-1]
    chunks: list[mx.array] = []
    for i in range(0, len(seq), width):
        sl = seq[i : i + width]
        logits, _ = target.prefill(
            mx.array([sl]), cache, None, want_logits=True, head_last_row=False
        )
        # Keep fp32 logits [chunk, V]
        out = logits[0].astype(mx.float32)
        mx.eval(out)
        chunks.append(out)
    del cache
    mx.clear_cache()
    return mx.concatenate(chunks, axis=0)


def _compare_logit_blocks(
    ref_logits: mx.array,
    cand_logits: mx.array,
    target_next_ids: list[int],
    near_tie_delta: float = 0.25,
) -> dict[str, Any]:
    """Compare [L, V] fp32 reference vs candidate logits: KL(P_ref || P_cand), PPL, margins."""
    L = int(ref_logits.shape[0])
    next_arr = mx.array(target_next_ids[:L], dtype=mx.int32)

    # Log-softmax in fp32
    ref_lse = mx.logsumexp(ref_logits, axis=-1, keepdims=True)
    cand_lse = mx.logsumexp(cand_logits, axis=-1, keepdims=True)
    ref_logp = ref_logits - ref_lse
    cand_logp = cand_logits - cand_lse
    ref_p = mx.exp(ref_logp)

    # KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand), clamped >= 0 for fp noise
    kl_pos = mx.maximum(mx.sum(ref_p * (ref_logp - cand_logp), axis=-1), 0.0)

    # NLL on ground-truth next token
    ref_nll = -mx.take_along_axis(ref_logp, next_arr[:, None], axis=-1)[:, 0]
    cand_nll = -mx.take_along_axis(cand_logp, next_arr[:, None], axis=-1)[:, 0]

    # Logit diffs
    diff = cand_logits - ref_logits
    rmse_pos = mx.sqrt(mx.mean(mx.square(diff), axis=-1))
    max_abs = mx.max(mx.abs(diff))

    # Argmax agreement & reference margin at disagreements
    ref_top1 = mx.argmax(ref_logits, axis=-1)
    cand_top1 = mx.argmax(cand_logits, axis=-1)
    ref_top1_val = mx.take_along_axis(ref_logits, ref_top1[:, None], axis=-1)[:, 0]
    ref_at_cand = mx.take_along_axis(ref_logits, cand_top1[:, None], axis=-1)[:, 0]
    disagree_margin = ref_top1_val - ref_at_cand  # 0 when equal

    # Top-5 overlap
    ref_top5 = mx.argpartition(-ref_logits, 4, axis=-1)[:, :5]
    cand_top5 = mx.argpartition(-cand_logits, 4, axis=-1)[:, :5]

    mx.eval(
        kl_pos, ref_nll, cand_nll, rmse_pos, max_abs,
        ref_top1, cand_top1, disagree_margin, ref_top5, cand_top5,
    )

    kl_list = sorted(float(x) for x in kl_pos.tolist())
    nll_ref_mean = float(mx.mean(ref_nll).item())
    nll_cand_mean = float(mx.mean(cand_nll).item())
    r_t1 = ref_top1.tolist()
    c_t1 = cand_top1.tolist()
    m_list = [float(m) for r, c, m in zip(r_t1, c_t1, disagree_margin.tolist()) if r != c]
    r_t5 = ref_top5.tolist()
    c_t5 = cand_top5.tolist()
    top5_overlap = sum(len(set(a) & set(b)) / 5.0 for a, b in zip(r_t5, c_t5)) / max(L, 1)

    near_ties = sum(1 for m in m_list if m <= near_tie_delta)
    large_events = sum(1 for m in m_list if m > 2.0 * near_tie_delta)
    p99_idx = min(L - 1, int(math.floor(0.99 * L)))

    return {
        "positions": L,
        "kl_mean": sum(kl_list) / max(L, 1),
        "kl_p99": kl_list[p99_idx] if kl_list else 0.0,
        "kl_max": kl_list[-1] if kl_list else 0.0,
        "ref_nll": nll_ref_mean,
        "cand_nll": nll_cand_mean,
        "delta_nll": nll_cand_mean - nll_ref_mean,
        "ref_ppl": math.exp(min(nll_ref_mean, 50.0)),
        "cand_ppl": math.exp(min(nll_cand_mean, 50.0)),
        "rel_ppl_delta_pct": (math.exp(nll_cand_mean - nll_ref_mean) - 1.0) * 100.0,
        "logit_rmse": float(mx.mean(rmse_pos).item()),
        "logit_max_abs": float(max_abs.item()),
        "top1_agree_rate": 1.0 - (len(m_list) / max(L, 1)),
        "top1_mismatches": len(m_list),
        "near_tie_mismatches": near_ties,
        "large_margin_mismatches": large_events,
        "max_disagree_margin": max(m_list, default=0.0),
        "top5_overlap": top5_overlap,
    }


def run_tier2_logit_fidelity(
    ref_target,
    cand_target,
    tokenizer,
    *,
    widths: tuple[int, ...] = (1, 4, 7),
    max_tokens_per_text: int = 160,
    kl_mean_gate: float = 5e-3,
    rel_ppl_gate_pct: float = 0.5,
) -> dict[str, Any]:
    """Compare full-vocab logits & PPL of `cand_target` vs stock `ref_target` across verify widths.

    `ref_target` MUST be a released bf16 model evaluated inside `inkling_fused.stock(...)`.
    `cand_target` can be the same model (with fused kernels enabled) or a separate modified/quantized
    target instance.
    """
    from mlx_dspark import inkling_fused as F

    tok = getattr(tokenizer, "tokenizer", tokenizer)
    samples: list[tuple[str, list[int]]] = []
    for name, text in PPL_TEXTS.items():
        ids = tok.encode(text)[:max_tokens_per_text]
        if len(ids) >= 16:
            samples.append((name, ids))

    # Compute true stock reference logits at width=1 (canonical autoregressive ground truth)
    ref_lm = ref_target.model.language_model
    ref_by_sample: dict[str, mx.array] = {}
    with F.stock(ref_lm):
        for name, ids in samples:
            ref_by_sample[name] = _teacher_force_logits(ref_target, ids, width=1)

    by_width: dict[str, Any] = {}
    all_passed = True
    for w in widths:
        per_sample: dict[str, Any] = {}
        total_pos = 0
        weighted_kl = 0.0
        weighted_ref_nll = 0.0
        weighted_cand_nll = 0.0
        max_kl = 0.0
        max_margin = 0.0
        total_mismatches = 0
        total_large = 0

        for name, ids in samples:
            cand_logits = _teacher_force_logits(cand_target, ids, width=w)
            stats = _compare_logit_blocks(ref_by_sample[name], cand_logits, ids[1:])
            per_sample[name] = stats
            n = stats["positions"]
            total_pos += n
            weighted_kl += stats["kl_mean"] * n
            weighted_ref_nll += stats["ref_nll"] * n
            weighted_cand_nll += stats["cand_nll"] * n
            max_kl = max(max_kl, stats["kl_max"])
            max_margin = max(max_margin, stats["max_disagree_margin"])
            total_mismatches += stats["top1_mismatches"]
            total_large += stats["large_margin_mismatches"]
            del cand_logits
            mx.clear_cache()

        kl_mean = weighted_kl / max(total_pos, 1)
        delta_nll = (weighted_cand_nll - weighted_ref_nll) / max(total_pos, 1)
        rel_ppl_pct = (math.exp(delta_nll) - 1.0) * 100.0
        w_passed = (kl_mean <= kl_mean_gate) and (abs(rel_ppl_pct) <= rel_ppl_gate_pct) and (total_large == 0)
        if not w_passed:
            all_passed = False
        by_width[f"M={w}"] = {
            "passed": w_passed,
            "positions": total_pos,
            "kl_mean": kl_mean,
            "kl_max": max_kl,
            "ref_ppl": math.exp(weighted_ref_nll / max(total_pos, 1)),
            "cand_ppl": math.exp(weighted_cand_nll / max(total_pos, 1)),
            "rel_ppl_delta_pct": rel_ppl_pct,
            "top1_agree_rate": 1.0 - total_mismatches / max(total_pos, 1),
            "top1_mismatches": total_mismatches,
            "large_margin_mismatches": total_large,
            "max_disagree_margin": max_margin,
            "per_sample": per_sample,
        }

    # Free cached reference tensors
    ref_by_sample.clear()
    mx.clear_cache()

    return {
        "passed": all_passed,
        "gates": {"kl_mean_max": kl_mean_gate, "rel_ppl_abs_pct_max": rel_ppl_gate_pct, "large_margin_max": 0},
        "by_width": by_width,
    }


# --------------------------------------------------------------------------- Tier 3: Token-forcing gate

def run_tier3_token_force(
    ref_target,
    cand_target,
    tokenizer,
    *,
    mode: str = "dflash",
    drafter=None,
    max_draft: int | None = None,
    tree: int | None = None,
    max_new_tokens: int = 192,
    prompt_keys: tuple[str, ...] = ("short_code", "math_reasoning", "chat_prose"),
) -> dict[str, Any]:
    """Run SpecPilot §3.3 token-forcing lossless gate: candidate generation vs stock greedy reference."""
    from mlx_dspark import inkling_fused as F
    from mlx_dspark.generate import dflash_generate, encode_prompt, greedy_generate, speculative_generate
    from mlx_dspark.token_force import force_stats, gate, score_forced

    ref_lm = ref_target.model.language_model
    ref_scores = []
    cand_scores = []
    details = []

    for key in prompt_keys:
        prompt = THROUGHPUT_PROMPTS[key]
        prompt_ids = encode_prompt(tokenizer, prompt, use_chat=True)

        # 1. Reference generation on stock forward (unmodified bf16)
        with F.stock(ref_lm):
            ref_gen = greedy_generate(
                ref_target, tokenizer, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, temperature=0.0,
            )
            r_sc = score_forced(ref_target, prompt_ids, ref_gen.token_ids)
        ref_scores.append(r_sc)

        # 2. Candidate generation
        if mode == "baseline":
            cand_gen = greedy_generate(
                cand_target, tokenizer, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, temperature=0.0,
            )
        elif mode == "dflash":
            cand_gen = dflash_generate(
                cand_target, tokenizer, drafter, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, max_draft_tokens=max_draft,
                tree=tree, temperature=0.0,
            )
        elif mode == "dspark":
            cand_gen = speculative_generate(
                cand_target, tokenizer, drafter, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, max_draft_tokens=max_draft,
                tree=tree, lookup_drafts=False, temperature=0.0,
            )
        else:
            raise ValueError(f"Unsupported mode for token_force: {mode}")

        # 3. Judge candidate tokens strictly with the unmodified stock forward
        with F.stock(ref_lm):
            c_sc = score_forced(ref_target, prompt_ids, cand_gen.token_ids)
        cand_scores.append(c_sc)

        # Exact prefix match length before first divergence (diagnostic only)
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(ref_gen.token_ids, cand_gen.token_ids)) if a != b),
            min(len(ref_gen.token_ids), len(cand_gen.token_ids)),
        )
        details.append({
            "prompt": key,
            "ref_tokens": len(ref_gen.token_ids),
            "cand_tokens": len(cand_gen.token_ids),
            "exact_prefix_match": first_diff,
            "cand_decode_tps": round(cand_gen.decode_tokens_per_sec, 2),
            "cand_accept_len": round(cand_gen.mean_accept_len, 2),
        })

    ref_st = force_stats(ref_scores)
    cand_st = force_stats(cand_scores)
    verdict = gate(cand_st, ref_st)
    return {
        "passed": verdict.passed,
        "verdict": verdict.to_dict(),
        "reference": {k: v for k, v in ref_st.to_dict().items() if k != "list"},
        "candidate": {k: v for k, v in cand_st.to_dict().items() if k != "list"},
        "candidate_mismatches_sample": cand_st.to_dict()["list"][:10],
        "prompts": details,
    }


# --------------------------------------------------------------------------- Tier 4: Capability evals

def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> or Inkling reasoning blocks if present before grading."""
    if "<|content_" in text or "<|message_model|>" in text:
        try:
            from mlx_dspark.anthropic_api import InklingChannelParser
            p = InklingChannelParser()
            chunks = p.feed(text, final=True)
            ans = "".join(t for ch, t in chunks if ch == "answer")
            ans = re.sub(r"<\|[^|]+\|>", "", ans).strip()
            if ans:
                return ans
        except Exception:
            pass
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    cleaned = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", cleaned, flags=re.S).strip()
    cleaned = re.sub(r"<\|channel>thought\n.*?<channel\|>", "", cleaned, flags=re.S).strip()
    return cleaned


def _extract_python_code(text: str) -> str:
    cleaned = _strip_thinking(text)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.S)
    if blocks:
        return blocks[-1].strip()
    return cleaned.strip()


def _grade_coding(response: str, test_code: str, timeout_sec: int = 8) -> tuple[bool, str]:
    code = _extract_python_code(response)
    script = f"{code}\n\n{textwrap.dedent(test_code)}\nprint('__ALL_TESTS_PASSED__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
        tf.write(script)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", tf.name],
                capture_output=True, text=True, timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0 and "__ALL_TESTS_PASSED__" in proc.stdout:
        return True, "ok"
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return False, (err[-1] if err else f"exit={proc.returncode}")[:200]


def _grade_math(response: str, expected: str) -> tuple[bool, str]:
    cleaned = _strip_thinking(response)
    m = re.search(r"FINAL_ANSWER\s*:\s*([^\s\n.,;]+)", cleaned)
    if not m:
        m = re.search(r"\\boxed\{([^}]+)\}", cleaned)
    if not m:
        # Fallback: last token looking like integer or fraction
        nums = re.findall(r"-?\d+(?:/\d+)?", cleaned)
        got = nums[-1] if nums else ""
    else:
        got = m.group(1).strip().strip("`$*")
    ok = got == expected
    return ok, f"got={got!r} expected={expected!r}"


def _extract_json(response: str) -> Any:
    cleaned = _strip_thinking(response).strip()
    # Strip optional markdown code fences
    m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.S)
    candidate = m.group(1).strip() if m else cleaned
    return json.loads(candidate)


def _grade_structured(response: str, check_kind: str, spec: dict[str, Any]) -> tuple[bool, str]:
    try:
        obj = _extract_json(response)
    except Exception as e:
        return False, f"json_parse_error: {e}"
    if check_kind == "json_tool_plan":
        calls = obj.get("calls") if isinstance(obj, dict) else None
        ok = calls == spec["expected_calls"]
        return ok, "ok" if ok else f"got={calls!r}"
    if check_kind == "json_schema_constraints":
        if not isinstance(obj, dict) or set(obj.keys()) != set(spec["keys"]):
            return False, f"keys_mismatch: {list(obj.keys()) if isinstance(obj, dict) else type(obj)}"
        ok = (
            obj["model"] == "Inkling-2-Mini"
            and isinstance(obj["target_tps"], int) and not isinstance(obj["target_tps"], bool)
            and obj["target_tps"] >= 100
            and isinstance(obj["gates"], list) and len(obj["gates"]) == 3
            and all(isinstance(g, str) and g == g.lower() and g.strip() for g in obj["gates"])
            and len(set(obj["gates"])) == 3
            and obj["lossless"] is True
        )
        return ok, "ok" if ok else f"constraint_fail: {obj!r}"
    if check_kind == "exact_keys":
        ok = obj == spec["expected"]
        return ok, "ok" if ok else f"got={obj!r}"
    return False, f"unknown check_kind {check_kind}"


def _grade_long_context(response: str, expected_substrings: tuple[str, ...]) -> tuple[bool, str]:
    cleaned = _strip_thinking(response)
    missing = [s for s in expected_substrings if s not in cleaned]
    return (len(missing) == 0), ("ok" if not missing else f"missing={missing}")


def _http_chat_complete(
    server_url: str,
    prompt: str,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
) -> tuple[str, dict[str, Any]]:
    url = server_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": "Inkling-2-Mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    # Some servers return reasoning separately; if content is empty, fall back
    if not content and msg.get("reasoning_content"):
        content = msg["reasoning_content"]
    meta = {
        "wall_s": round(dt, 3),
        "usage": data.get("usage", {}),
        "spec": data.get("x_mlx_dspark") or data.get("spec") or data.get("mlx_dspark") or {},
    }
    return content, meta


def run_tier4_capability_eval(
    *,
    server_url: str | None = None,
    target=None,
    tokenizer=None,
    drafter=None,
    mode: str = "dflash",
    max_draft: int | None = None,
    tree: int | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    categories: tuple[str, ...] = ("coding", "math", "structured", "long_context"),
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Run the deterministic auto-graded capability suite via live HTTP server or in-process."""
    from mlx_dspark.generate import dflash_generate, greedy_generate, speculative_generate

    def generate(prompt: str) -> tuple[str, dict[str, Any]]:
        if server_url:
            return _http_chat_complete(
                server_url, prompt, max_tokens=max_tokens,
                temperature=temperature, reasoning_effort=reasoning_effort,
            )
        if mode == "baseline":
            res = greedy_generate(
                target, tokenizer, prompt, max_new_tokens=max_tokens, temperature=temperature
            )
        elif mode == "dflash":
            res = dflash_generate(
                target, tokenizer, drafter, prompt,
                max_new_tokens=max_tokens, max_draft_tokens=max_draft,
                tree=tree, temperature=temperature,
            )
        elif mode == "dspark":
            res = speculative_generate(
                target, tokenizer, drafter, prompt,
                max_new_tokens=max_tokens, max_draft_tokens=max_draft,
                tree=tree, lookup_drafts=False, temperature=temperature,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        return res.text, {
            "wall_s": round(res.seconds, 3),
            "decode_tps": round(res.decode_tokens_per_sec, 2),
            "accept_len": round(res.mean_accept_len, 2),
            "tokens": res.num_tokens,
        }

    results: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = {}

    def record(cat: str, task_id: str, ok: bool, detail: str, meta: dict[str, Any]) -> None:
        results.append({"category": cat, "id": task_id, "passed": ok, "detail": detail, "meta": meta})
        slot = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        slot["total"] += 1
        if ok:
            slot["passed"] += 1

    if "coding" in categories:
        for t in CODING_TASKS:
            txt, meta = generate(t.prompt)
            ok, detail = _grade_coding(txt, t.test_code)
            record("coding", t.id, ok, detail, meta)
    if "math" in categories:
        for t in MATH_TASKS:
            txt, meta = generate(t.prompt)
            ok, detail = _grade_math(txt, t.expected)
            record("math", t.id, ok, detail, meta)
    if "structured" in categories:
        for t in STRUCTURED_TASKS:
            txt, meta = generate(t.prompt)
            ok, detail = _grade_structured(txt, t.check_kind, t.spec)
            record("structured", t.id, ok, detail, meta)
    if "long_context" in categories:
        for t in LONG_CONTEXT_TASKS:
            txt, meta = generate(t.prompt)
            ok, detail = _grade_long_context(txt, t.expected_substrings)
            record("long_context", t.id, ok, detail, meta)

    total_ok = sum(1 for r in results if r["passed"])
    total_n = len(results)
    return {
        "score": f"{total_ok}/{total_n}",
        "pass_rate": round(total_ok / max(total_n, 1), 4),
        "by_category": {
            cat: {**s, "pass_rate": round(s["passed"] / max(s["total"], 1), 4)}
            for cat, s in by_cat.items()
        },
        "tasks": results,
    }


def diff_capability_against_baseline(cand: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate Tier 4 results against a saved baseline JSON."""
    base_tasks = baseline.get("tasks", [])
    cand_tasks = cand.get("tasks", [])
    base_ids = Counter(t["id"] for t in base_tasks)
    cand_ids = Counter(t["id"] for t in cand_tasks)
    missing = sorted(base_ids.keys() - cand_ids.keys())
    extra = sorted(cand_ids.keys() - base_ids.keys())
    duplicate = sorted(k for k in base_ids.keys() | cand_ids.keys() if max(base_ids[k], cand_ids[k]) > 1)
    complete = bool(base_ids) and not (missing or extra or duplicate)
    base_map = {t["id"]: t["passed"] for t in base_tasks}
    regressions = []
    improvements = []
    for t in cand_tasks:
        tid = t["id"]
        if tid in base_map:
            if base_map[tid] and not t["passed"]:
                regressions.append({"id": tid, "detail": t["detail"]})
            elif not base_map[tid] and t["passed"]:
                improvements.append(tid)
    return {
        "no_regressions": complete and not regressions,
        "complete": complete,
        "missing": missing,
        "extra": extra,
        "duplicate": duplicate,
        "regressions": regressions,
        "improvements": improvements,
        "cand_pass_rate": cand["pass_rate"],
        "base_pass_rate": baseline.get("pass_rate"),
    }
