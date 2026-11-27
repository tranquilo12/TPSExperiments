"""Throughput benchmarking, drafter comparison, server verification, and component-level
kernel micro-profiler + M3 Max roofline decomposition for Inkling-2-Mini.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from typing import Any

import mlx.core as mx

from .tasks import PREFIX_CACHE_PAIR, THROUGHPUT_PROMPTS


# --------------------------------------------------------------------------- live server check

def _post_chat(
    server_url: str,
    prompt: str,
    *,
    max_tokens: int = 192,
    temperature: float = 0.0,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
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
        body = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    usage = body.get("usage") or {}
    # mlx-dspark exposes speculative & timing metadata on `timings` / `spec` / `usage`
    timings = body.get("x_mlx_dspark") or body.get("timings") or body.get("mlx_dspark") or body.get("spec") or {}
    msg = body["choices"][0]["message"]
    return {
        "wall_s": round(wall, 3),
        "usage": usage,
        "timings": timings,
        "finish_reason": body["choices"][0].get("finish_reason"),
        "content_preview": ((msg.get("content") or msg.get("reasoning_content") or "")[:160]),
    }


def check_live_server(server_url: str = "http://127.0.0.1:18129", max_tokens: int = 192) -> dict[str, Any]:
    """Verify /health, DFlash 2 decode throughput, and 2,048-token prefix-cache reuse."""
    base = server_url.rstrip("/")
    with urllib.request.urlopen(base + "/health", timeout=10) as r:
        health = json.loads(r.read().decode("utf-8"))
    machine = {}
    try:
        with urllib.request.urlopen(base + "/machine", timeout=10) as r:
            machine = json.loads(r.read().decode("utf-8"))
    except Exception:
        pass

    # Warmup / short coding prompt at temp=0 (exercises DFlash 2 + tree) and temp=1.0 (default)
    short_greedy = _post_chat(base, THROUGHPUT_PROMPTS["short_code"], max_tokens=max_tokens, temperature=0.0)
    short_sampled = _post_chat(base, THROUGHPUT_PROMPTS["short_code"], max_tokens=max_tokens, temperature=1.0)
    math_greedy = _post_chat(base, THROUGHPUT_PROMPTS["math_reasoning"], max_tokens=max_tokens, temperature=0.0)

    # Prefix-cache 2-turn probe (>4,096 shared prefix tokens -> expects 4,096 cached on turn 2 with rungs=2048)
    p1, p2 = PREFIX_CACHE_PAIR
    turn1 = _post_chat(base, p1, max_tokens=max_tokens, temperature=0.0)
    turn2 = _post_chat(base, p2, max_tokens=max_tokens, temperature=0.0)

    # Also inspect /stats or /v1/models if available
    stats = {}
    for ep in ("/stats", "/metrics", "/prefix-cache"):
        try:
            with urllib.request.urlopen(base + ep, timeout=5) as r:
                stats[ep] = json.loads(r.read().decode("utf-8"))
        except Exception:
            pass

    return {
        "health": health,
        "machine": machine,
        "short_code_greedy": short_greedy,
        "short_code_sampled_t1": short_sampled,
        "math_greedy": math_greedy,
        "prefix_turn1_cold": turn1,
        "prefix_turn2_cached": turn2,
        "extra_endpoints": stats,
    }


# --------------------------------------------------------------------------- throughput benchmark

def run_throughput_bench(
    target,
    tokenizer,
    *,
    mode: str = "dflash",
    drafter=None,
    max_draft: int | None = None,
    tree: int | None = None,
    temperature: float = 0.0,
    max_new_tokens: int = 192,
    trials: int = 3,
    prompts: tuple[str, ...] = ("short_code", "long_code", "math_reasoning", "chat_prose"),
    target_tps: float = 100.0,
) -> dict[str, Any]:
    """Measure warm decode/e2e TPS, acceptance length, and OS memory pressure."""
    from mlx_dspark import roofline as R
    from mlx_dspark.generate import dflash_generate, encode_prompt, greedy_generate, speculative_generate

    def run_once(prompt_ids: list[int]):
        if mode == "baseline":
            return greedy_generate(
                target, tokenizer, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, temperature=temperature,
            )
        if mode == "dflash":
            return dflash_generate(
                target, tokenizer, drafter, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, max_draft_tokens=max_draft,
                tree=tree, temperature=temperature,
            )
        if mode == "dspark":
            return speculative_generate(
                target, tokenizer, drafter, prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens, max_draft_tokens=max_draft,
                tree=tree, lookup_drafts=False, temperature=temperature,
            )
        raise ValueError(f"Unsupported mode: {mode}")

    # One warmup pass so Metal pipelines are hot
    warm_ids = encode_prompt(tokenizer, "Write hello world in Python.", use_chat=True)
    _ = run_once(warm_ids)
    mx.clear_cache()

    mem_before = R.system_memory()
    per_prompt: dict[str, Any] = {}
    all_decode_medians: list[float] = []

    for name in prompts:
        p_ids = encode_prompt(tokenizer, THROUGHPUT_PROMPTS[name], use_chat=True)
        runs = []
        for _ in range(trials):
            m0 = R.system_memory()
            res = run_once(p_ids)
            m1 = R.system_memory()
            runs.append({
                "decode_tps": round(res.decode_tokens_per_sec, 2),
                "e2e_tps": round(res.tokens_per_sec, 2),
                "prefill_s": round(res.prefill_seconds, 3),
                "decode_s": round(max(res.seconds - res.prefill_seconds, 0.0), 3),
                "tokens": res.num_tokens,
                "rounds": res.num_rounds,
                "target_forwards": res.target_forwards,
                "accept_len": round(res.mean_accept_len, 3),
                "tree_rounds": res.tree_rounds,
                "pressure": m1.get("pressure"),
                "swap_delta_mb": round(((m1.get("swap_used_bytes") or 0) - (m0.get("swap_used_bytes") or 0)) / (1024 * 1024), 1),
            })
            mx.clear_cache()
        med_decode = round(statistics.median(r["decode_tps"] for r in runs), 2)
        med_accept = round(statistics.median(r["accept_len"] for r in runs), 3)
        all_decode_medians.append(med_decode)
        per_prompt[name] = {
            "prompt_tokens": len(p_ids),
            "median_decode_tps": med_decode,
            "max_decode_tps": max(r["decode_tps"] for r in runs),
            "median_e2e_tps": round(statistics.median(r["e2e_tps"] for r in runs), 2),
            "median_accept_len": med_accept,
            "meets_target_tps": med_decode >= target_tps,
            "trials": runs,
        }

    mem_after = R.system_memory()
    mean_med_tps = round(sum(all_decode_medians) / max(len(all_decode_medians), 1), 2)
    return {
        "mode": mode,
        "max_draft": max_draft,
        "tree": tree,
        "temperature": temperature,
        "target_tps_goal": target_tps,
        "mean_median_decode_tps": mean_med_tps,
        "meets_goal_mean": mean_med_tps >= target_tps,
        "system_memory_before": mem_before,
        "system_memory_after": mem_after,
        "prompts": per_prompt,
    }


# --------------------------------------------------------------------------- component kernel profiler

def profile_inkling_components(
    target,
    drafter=None,
    *,
    mode: str = "dflash",
    widths: tuple[int, ...] = (1, 4, 7, 8),
    ctx_len: int = 512,
    repeats: int = 8,
) -> dict[str, Any]:
    """Micro-profile Inkling-2-Mini's architectural components and verify curves on this Mac.

    Measures:
      1. Whole-model verify forward latency vs width M in `widths` at `ctx_len`.
      2. Component breakdown across 48 visits (one full token/verify step):
         - Attention dense projections (q/k/v/gate/o_proj)
         - Small projections (r_proj, sink_proj) + head_prep + attention/SDPA + sconv
         - MoE router + routed experts (up/gate/down) + combine + distinct experts/visit
         - Attention residuals + Loop MessageControllers + norms
         - Output lm_head (head_f32 / quantized_head_rows)
      3. Drafter step cost (if provided).
      4. M3 Max Roofline accounting (exact active bytes vs measured/theoretical bandwidth).
    """
    from mlx_dspark import inkling_fused as F
    from mlx_dspark import inkling_kernels as K
    from mlx_dspark import roofline as R
    from mlx_dspark.calibrate import bandwidth

    lm = target.model.language_model
    model = lm.model
    layers = model.layers
    visits = list(model.layer_indices)
    n_visits = len(visits)
    hidden = int(model.embed_norm.weight.shape[0])

    # Machine & bandwidth facts
    dev_name = mx.device_info().get("device_name", "Apple Silicon")
    chip = R.chip_info(dev_name)
    bw_meas = bandwidth(verbose=False)
    bw_gb_s = float(bw_meas["gb_s"])
    theo_gb_s = float(chip["bandwidth_gb_s"] or bw_gb_s)

    # Exact active byte accounting across 48 visits
    def _lin_bytes(mod) -> int:
        if mod is None:
            return 0
        total = 0
        for name in ("weight", "scales", "biases", "bias"):
            arr = getattr(mod, name, None)
            if isinstance(arr, mx.array):
                total += int(arr.nbytes)
        return total

    attn_dense_bytes = 0
    attn_small_bytes = 0
    expert_bytes_per_token = 0
    router_bytes = 0
    ctrl_bytes = 0
    for idx in visits:
        layer = layers[idx]
        attn = layer.self_attn
        for nm in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            attn_dense_bytes += _lin_bytes(getattr(attn, nm, None))
        for nm in ("r_proj", "sink_proj"):
            attn_small_bytes += _lin_bytes(getattr(attn, nm, None))
        sw = layer.mlp.switch_mlp
        n_exp = int(sw.up_proj.weight.shape[0])
        top_k = int(layer.mlp.top_k)
        for nm in ("up_proj", "gate_proj", "down_proj"):
            expert_bytes_per_token += int(_lin_bytes(getattr(sw, nm, None)) * (top_k / n_exp))
        router_bytes += int(layer.mlp.gate_weight.nbytes)
        for ctrl in (getattr(layer, "controllers", None) or {}).values():
            for nm in ("down_weight", "forget_weight", "gain_weight"):
                arr = getattr(ctrl, nm, None)
                if isinstance(arr, mx.array):
                    ctrl_bytes += int(arr.nbytes)

    qh = K.dense_head(lm)
    head_bytes = _lin_bytes(qh if qh is not None else lm.lm_head)
    total_active_m1_bytes = attn_dense_bytes + attn_small_bytes + expert_bytes_per_token + router_bytes + ctrl_bytes + head_bytes

    # Pre-populate a realistic KV cache of length `ctx_len`
    mx.random.seed(42)
    prompt_toks = mx.random.randint(100, 50000, shape=(1, ctx_len))
    base_cache = target.make_cache()
    target.prefill(prompt_toks, base_cache, None, want_logits=False)
    mx.eval([a for entry in base_cache for part in entry.caches for a in (
        part.state if isinstance(part.state, (list, tuple)) else [part.state]
    ) if isinstance(a, mx.array)])
    mx.clear_cache()

    def _clone_cache(src_cache):
        """Snapshot/restore offsets on a fresh prefill for each width cleanly."""
        c = target.make_cache()
        target.prefill(prompt_toks, c, None, want_logits=False)
        mx.eval([a for entry in c for part in entry.caches for a in (
            part.state if isinstance(part.state, (list, tuple)) else [part.state]
        ) if isinstance(a, mx.array)])
        return c

    # 1. Measure full verify forward time per width M (at ctx_len)
    full_forward_ms: dict[str, Any] = {}
    for w in widths:
        x_ids = mx.random.randint(100, 50000, shape=(1, w))
        times = []
        c = _clone_cache(base_cache)
        for it in range(repeats + 2):
            from mlx_vlm.speculative.cache_state import start_speculative_cache

            txn = start_speculative_cache(c, w)
            t0 = time.perf_counter()
            out = lm(x_ids, cache=c)
            logits = out.logits if hasattr(out, "logits") else out
            mx.eval(logits)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            txn.abort()
            if it >= 2:
                times.append(dt_ms)
        del c
        mx.clear_cache()
        full_forward_ms[f"M={w}"] = {
            "median_ms": round(statistics.median(times), 2),
            "min_ms": round(min(times), 2),
            "max_ms": round(max(times), 2),
        }

    # 2. Isolated component micro-timings scaled to all 48 visits (rotating across real layers!)
    #    Rotating across all 24 layers prevents L2/SLC weight caching from hiding true DRAM cost.
    sliding_layers = [layers[i] for i in visits if layers[i].is_sliding]
    global_layers = [layers[i] for i in visits if not layers[i].is_sliding]
    core_layers = [layers[i] for i in visits if getattr(layers[i], "controllers", None)]

    def _bench_loop(fn, warmup: int = 2, iters: int = repeats) -> float:
        for _ in range(warmup):
            out = fn()
            mx.eval(out)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            mx.eval(out)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(ts), 3)

    component_ms: dict[str, dict[str, Any]] = {}
    for w in widths:
        # Use realistic hidden states (with moderate correlation across consecutive tokens for MoE!)
        base_vec = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16) * 0.4
        noise = mx.random.normal((1, w, hidden)).astype(mx.bfloat16) * 0.35
        x_bf16 = base_vec + noise
        x_fp32 = x_bf16.astype(mx.float32)
        q_in = mx.random.normal((1, w, layers[0].self_attn.n_heads * layers[0].self_attn.head_dim)).astype(mx.bfloat16)
        mx.eval(x_bf16, x_fp32, q_in)

        # (a) 5 large attention projections across all 48 visits (dependent chain so MLX executes all 5 x 48)
        def _run_attn_dense():
            acc = x_bf16
            qo_acc = q_in
            sink = mx.array(0.0, dtype=mx.float32)
            for idx in visits:
                a = layers[idx].self_attn
                q = a.q_proj(acc)
                k = a.k_proj(acc)
                v = a.v_proj(acc)
                g = a.gate_proj(acc)
                o = a.o_proj(qo_acc)
                # Tiny scalar feedback keeps every projection live in the graph without altering shapes
                s = (q[0, 0, 0].astype(mx.float32) + k[0, 0, 0].astype(mx.float32)
                     + v[0, 0, 0].astype(mx.float32) + g[0, 0, 0].astype(mx.float32)) * 1e-20
                sink = sink + s
                acc = o + s.astype(mx.bfloat16)
                qo_acc = q * mx.array(1e-20, dtype=mx.bfloat16) + q_in
            return acc, sink

        t_attn_dense = _bench_loop(_run_attn_dense)

        # (b) MoE across all 48 visits (also count average distinct experts!)
        distinct_counts = []
        for idx in visits:
            moe = layers[idx].mlp
            gate = K._gate_f32(moe)
            logits_r = (gate @ x_fp32.reshape(w, hidden, 1)).reshape(w, int(gate.shape[0]))
            scores = mx.sigmoid(logits_r)
            idxs = mx.argpartition(-(scores + moe.e_score_correction_bias), moe.top_k - 1, axis=-1)[..., : moe.top_k]
            mx.eval(idxs)
            distinct_counts.append(len(set(int(v) for row in idxs.tolist() for v in row)))
        avg_distinct = sum(distinct_counts) / max(len(distinct_counts), 1)
        unique_ratio = avg_distinct / (w * layers[0].mlp.top_k)

        def _run_moe_all():
            acc = x_bf16
            for idx in visits:
                acc = layers[idx].mlp(acc)
            return acc

        t_moe = _bench_loop(_run_moe_all)

        # (c) Output head (lm_head / head_f32 / quantized_head_rows)
        def _run_head():
            return lm._logits_from_norm(x_bf16)

        t_head = _bench_loop(_run_head)

        # (d) Loop controllers (24 core visits with messages x 4 controllers = 96 calls)
        msg = mx.random.normal((1, w, hidden)).astype(mx.float32)
        mx.eval(msg)
        # Middle 12 layers run in pass 2 and pass 3 with messages -> 24 visits
        ctrl_visits = [layers[i] for i in visits[18:42] if getattr(layers[i], "controllers", None)]

        def _run_ctrls():
            acc = x_fp32
            for lyr in ctrl_visits:
                for c_mod in lyr.controllers.values():
                    acc = c_mod(acc, msg)
            return acc

        t_ctrl = _bench_loop(_run_ctrls) if ctrl_visits else 0.0

        # (e) Attention residuals (attention_input + mlp_input across 48 visits + final_input)
        blks = [x_bf16, x_bf16, x_bf16]

        def _run_res():
            acc = x_fp32
            for idx in visits:
                lyr = layers[idx]
                if lyr.attention_input is not None:
                    acc = lyr.attention_input(blks, x_fp32)[..., 0, :]
                acc = lyr.mlp_input(blks, acc)[..., 0, :]
            return model.final_input(blks, acc)

        t_res = _bench_loop(_run_res)

        tot = full_forward_ms[f"M={w}"]["median_ms"]
        accounted = t_attn_dense + t_moe + t_head + t_ctrl + t_res
        other = round(max(tot - accounted, 0.0), 3)

        component_ms[f"M={w}"] = {
            "full_forward_ms": tot,
            "attn_dense_proj_ms": t_attn_dense,
            "moe_all_48_ms": t_moe,
            "lm_head_ms": t_head,
            "loop_controllers_ms": t_ctrl,
            "attn_residuals_ms": t_res,
            "attn_core_sconv_kv_other_ms": other,
            "avg_distinct_experts_per_visit": round(avg_distinct, 1),
            "expert_dedup_ratio": round(unique_ratio, 3),
            "est_expert_bytes_gb": round(expert_bytes_per_token * (avg_distinct / layers[0].mlp.top_k) / 1e9, 3),
        }

    # 3. Drafter forward time (if loaded) — split backbone vs lm_head + selector
    drafter_profile: dict[str, Any] = {}
    if drafter is not None and mode == "dflash":
        try:
            n_taps = len(drafter.config.target_layer_ids)
            bs = int(drafter.config.block_size)
            c_d = drafter.make_cache()
            # Pre-populate ctx_len rows into drafter cache
            h_ctx_init = drafter.project_ctx(
                mx.random.normal((1, ctx_len, n_taps * hidden)).astype(mx.bfloat16)
            )
            drafter.append_ctx(h_ctx_init, c_d)
            mx.eval([c.keys for c in c_d if c.keys is not None])
            block = mx.array([[100] + [drafter.config.mask_token_id] * (bs - 1)], dtype=mx.int32)
            step_th = mx.random.normal((1, 4, n_taps * hidden)).astype(mx.bfloat16)
            mx.eval(block, step_th)

            # Time full select_block (cap=7) and backbone-only (forward_hidden)
            def _fresh_d_cache():
                cc = drafter.make_cache()
                drafter.append_ctx(h_ctx_init, cc)
                mx.eval([c.keys for c in cc if c.keys is not None])
                return cc

            ts_full = []
            ts_bb = []
            for it in range(repeats + 2):
                cc = _fresh_d_cache()
                t0 = time.perf_counter()
                out_ids, _, _ = drafter.select_block(block, step_th, cc, cap=bs - 1, anchor_id=100)
                mx.eval(out_ids)
                dt = (time.perf_counter() - t0) * 1000.0
                if it >= 2:
                    ts_full.append(dt)
                cc2 = _fresh_d_cache()
                t1 = time.perf_counter()
                hid = drafter.forward_hidden(block, step_th, cc2, logits_start=1)
                mx.eval(hid)
                dt2 = (time.perf_counter() - t1) * 1000.0
                if it >= 2:
                    ts_bb.append(dt2)

            drafter_profile = {
                "block_size": bs,
                "full_select_block_ms": round(statistics.median(ts_full), 2),
                "backbone_only_ms": round(statistics.median(ts_bb), 2),
                "head_plus_selector_ms": round(max(statistics.median(ts_full) - statistics.median(ts_bb), 0.0), 2),
            }
        except Exception as e:
            drafter_profile["note"] = f"direct draft timing skipped: {e}"

    return {
        "chip": chip,
        "measured_bandwidth_gb_s": bw_gb_s,
        "theoretical_bandwidth_gb_s": theo_gb_s,
        "target_bits": K.dense_bits(lm),
        "fused_kinds": list(F.enabled_kinds(lm)),
        "active_bytes_m1_gb": {
            "attn_dense_proj": round(attn_dense_bytes / 1e9, 3),
            "attn_small_proj": round(attn_small_bytes / 1e9, 3),
            "routed_experts_top8": round(expert_bytes_per_token / 1e9, 3),
            "router_gates": round(router_bytes / 1e9, 3),
            "loop_controllers": round(ctrl_bytes / 1e9, 3),
            "lm_head": round(head_bytes / 1e9, 3),
            "total_m1": round(total_active_m1_bytes / 1e9, 3),
        },
        "roofline_m1_tps": {
            "at_theoretical_bw": round(theo_gb_s * 1e9 / total_active_m1_bytes, 1),
            "at_measured_bw": round(bw_gb_s * 1e9 / total_active_m1_bytes, 1),
            "achieved_m1": round(1000.0 / full_forward_ms["M=1"]["median_ms"], 1) if "M=1" in full_forward_ms else None,
        },
        "full_forward_ms": full_forward_ms,
        "components_by_width": component_ms,
        "drafter_profile": drafter_profile,
    }
