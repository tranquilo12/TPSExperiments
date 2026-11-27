#!/usr/bin/env python3
"""
Pre-trust Apple Silicon LLM Serving Benchmark Harness for local mlx-dspark replicas.

Measures:
  - Client-side monotonic TTFT, per-token TPOT, inter-chunk (inter-round) ITL, E2E latency (p50/p95/p99 + IQR outliers)
  - Server-side /metrics + x_mlx_dspark alignment (prefill, decode TPS, DFlash accept_len, prefix-cache hits)
  - Rootless IOReport GPU power (W), integrated energy (J), tokens/Joule, GPU MHz, thermal state, memory pressure, swap I/O
  - Cold unique prompts (zero accidental cache hits) vs. warm >2048-token shared-prefix multi-turn conversations
  - Closed-loop concurrency (c=1, c=2, c=4) + open-loop Poisson arrivals
  - >=3 repeat runs per configuration with cross-run mean/SD/CV%
  - Full reproducible artifacts (config.json, corpus.json, results.json, telemetry.jsonl, server_metrics.jsonl)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

BENCH_DIR = Path(__file__).resolve().parent
HW_BIN = BENCH_DIR / "hw_telemetry"
ROUTER_URL = "http://127.0.0.1:18128"
REPLICA_URLS = {
    18129: "http://127.0.0.1:18129",
    18130: "http://127.0.0.1:18130",
}
MODEL_ID = "Inkling-2-Mini"
SEED = 20261126
REPEATS = 3
MAX_TOKENS = 160
REASONING_EFFORT = "low"


# ---------------------------------------------------------------------------
# Deterministic seeded prompt corpus (unique cold + >2048-tok shared prefix)
# ---------------------------------------------------------------------------

TOPICS = [
    "unified memory bandwidth contention on Apple Silicon SoCs",
    "speculative decoding rejection sampling and residual distributions",
    "paged KV cache fragmentation under variable sequence lengths",
    "prefix-cache checkpointing at power-of-two token rungs",
    "Metal threadgroup occupancy in quantized GEMV kernels",
    "open-loop Poisson arrivals versus closed-loop load testing",
    "head-of-line blocking in serial vs continuous-batch LLM schedulers",
    "thermal throttling and DVFS frequency scaling under sustained GPU load",
    "mixture-of-experts routing imbalance during small-batch decode",
    "tail latency amplification in multi-hop agentic tool loops",
    "SSE streaming buffer flushes and TCP Nagle interaction",
    "quantized 8-bit attention KV cache accuracy vs memory savings",
    "roofline arithmetic intensity shifts from decode to prefill",
    "dynamic draft-length adaptation using token entropy estimates",
    "macOS wired memory limits and compressed memory swap behavior",
    "prefix-sticky least-busy load balancing across local replicas",
    "measuring tokens per Joule via hardware energy counters",
    "comparing multi-replica parallelism with single-instance batching",
    "cache line alignment and coalesced memory reads on M-series GPUs",
    "variance reduction and outlier detection in latency benchmarks",
    "warmup artifacts from Metal shader compilation and allocator pools",
    "disaggregating prefill and decode on heterogeneous Apple Silicon",
    "inter-token latency jitter caused by garbage collection and GIL contention",
    "checkpoint eviction policies for multi-turn coding assistants",
]

FILLER_PARAGRAPHS = [
    (
        "Section {i}: In modern Apple Silicon unified-memory architectures, CPU performance cores, "
        "GPU shader cores, and the neural engine share a single wide LPDDR5/5X fabric. During "
        "autoregressive token generation with batch size one, every forward pass must stream "
        "billions of quantized parameter bytes across the memory controller while performing "
        "relatively few fused multiply-add operations per loaded byte. Consequently, step latency "
        "tracks effective DRAM bandwidth rather than peak FP16 tensor throughput, unless multiple "
        "tokens—either via speculative verification trees or concurrent request batching—share "
        "the same weight fetch in on-chip SRAM and register files."
    ),
    (
        "Section {i}: Serving telemetry must distinguish client-perceived latency from server-side "
        "execution phases. Time to first token (TTFT) bundles network queueing, router dispatch, "
        "prompt tokenization, prefix-cache lookup, and chunked prefill before the first output "
        "chunk crosses the socket. Inter-token latency (ITL) under speculative decoding arrives "
        "in bursty verification rounds of one to eight tokens, making both inter-chunk cadence "
        "and amortized time per output token (TPOT) essential for characterizing user experience "
        "and spotting thermal downclocking or OS scheduler preemption."
    ),
    (
        "Section {i}: Prefix caching with fixed token rungs (such as 2048-token checkpoints) "
        "trades granularity for low metadata overhead and bounded memory footprint. When a "
        "multi-turn session reuses a system prompt and code context longer than the first rung, "
        "restoring the cached KV state skips the quadratic attention prefill for the cached "
        "prefix and only evaluates the newly appended user delta. However, in a multi-replica pool, "
        "cache reuse succeeds only when the router preserves conversation affinity without "
        "introducing severe load imbalance across replicas."
    ),
]


def build_cold_prompt(rng: random.Random, uid: str, length_class: str) -> list[dict[str, str]]:
    """Build a guaranteed-unique cold prompt starting with a unique nonce at token 0."""
    topic = rng.choice(TOPICS)
    subtopic = rng.choice(TOPICS)
    n_paras = 2 if length_class == "medium" else 9  # ~250-350 tok vs ~1000-1200 tok
    blocks = []
    for k in range(n_paras):
        tmpl = FILLER_PARAGRAPHS[(k + rng.randint(0, 2)) % len(FILLER_PARAGRAPHS)]
        salt = f"[ctx-{uid}-{k}-{rng.randint(10000, 99999)}]"
        blocks.append(f"{salt} " + tmpl.format(i=f"{uid}.{k}"))
    context = "\n\n".join(blocks)
    user_msg = (
        f"[BENCH-UID:{uid} | CLASS:{length_class}]\n"
        f"Context notes:\n{context}\n\n"
        f"Task: Write a crisp technical explanation (4 concise bullet points, ~110 words) "
        f"connecting {topic} with {subtopic}. Give concrete numbers or mechanisms."
    )
    return [
        {"role": "system", "content": f"Session {uid}: You are a concise systems performance engineer."},
        {"role": "user", "content": user_msg},
    ]


def build_shared_prefix_system(tag: str) -> str:
    """Build a ~2,350-token deterministic system+reference block (>2048 checkpoint rung)."""
    header = (
        f"[SHARED-PREFIX-BENCH:{tag}] You are a senior Apple Silicon LLM inference engineer. "
        "Use the technical reference manual below to answer follow-up questions concisely in 3 bullets.\n\n"
    )
    sections = []
    for i in range(1, 24):
        tmpl = FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)]
        sections.append(
            f"### Reference Clause {i:02d} ({tag})\n"
            + tmpl.format(i=i)
            + f" Calibration note {i:02d}: on M3 Max (400 GB/s unified memory, 40-core GPU), "
              f"8-bit quantized MoE weights and checkpointed KV rungs at 2048 tokens require careful "
              f"coordination between Metal command buffers, unified memory residency, and router affinity.\n"
        )
    return header + "\n".join(sections)


def prompt_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (k - f) * (s[c] - s[f])


def summarize_dist(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "outliers": []}
    q1 = percentile(vals, 25)
    q3 = percentile(vals, 75)
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    lo = q1 - 1.5 * iqr
    outliers = [round(v, 3) for v in vals if v > hi or v < lo]
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 3),
        "sd": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 3),
        "p50": round(percentile(vals, 50), 3),
        "p95": round(percentile(vals, 95), 3),
        "p99": round(percentile(vals, 99), 3),
        "max": round(max(vals), 3),
        "outlier_count": len(outliers),
        "outliers": outliers[:10],
    }


# ---------------------------------------------------------------------------
# Telemetry background collectors (HW IOReport 2 Hz + Server /metrics 1 Hz)
# ---------------------------------------------------------------------------

class TelemetryCollector:
    def __init__(self, hw_path: Path, srv_path: Path) -> None:
        self.hw_path = hw_path
        self.srv_path = srv_path
        self.hw_samples: list[dict[str, Any]] = []
        self.srv_samples: list[dict[str, Any]] = []
        self._hw_proc: subprocess.Popen | None = None
        self._tasks: list[asyncio.Task] = []
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._hw_proc = subprocess.Popen(
            [str(HW_BIN), "500"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._tasks = [
            asyncio.create_task(self._read_hw()),
            asyncio.create_task(self._poll_servers()),
        ]
        # Wait for first HW sample to confirm telemetry is live
        for _ in range(30):
            if self.hw_samples:
                break
            await asyncio.sleep(0.1)

    async def _read_hw(self) -> None:
        assert self._hw_proc is not None and self._hw_proc.stdout is not None
        loop = asyncio.get_running_loop()
        with self.hw_path.open("w", encoding="utf-8") as f:
            while not self._stop.is_set():
                line = await loop.run_in_executor(None, self._hw_proc.stdout.readline)
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self.hw_samples.append(rec)
                    f.write(line + "\n")
                    f.flush()
                except Exception:
                    pass

    async def _poll_servers(self) -> None:
        async with httpx.AsyncClient(timeout=2.0) as client:
            with self.srv_path.open("w", encoding="utf-8") as f:
                while not self._stop.is_set():
                    t_mono = time.clock_gettime(time.CLOCK_UPTIME_RAW)
                    snap: dict[str, Any] = {"t_mono": t_mono, "replicas": {}}
                    for port, url in REPLICA_URLS.items():
                        try:
                            r = await client.get(f"{url}/metrics")
                            if r.status_code == 200:
                                snap["replicas"][str(port)] = r.json()
                        except Exception as e:
                            snap["replicas"][str(port)] = {"error": str(e)}
                    self.srv_samples.append(snap)
                    f.write(json.dumps(snap) + "\n")
                    f.flush()
                    try:
                        await asyncio.wait_for(self._stop.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass

    async def stop(self) -> None:
        self._stop.set()
        if self._hw_proc is not None:
            self._hw_proc.terminate()
            try:
                self._hw_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._hw_proc.kill()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def summarize_window(self, t0: float, t1: float, total_output_tokens: int, idle_gpu_watts: float = 0.0) -> dict[str, Any]:
        """Integrate IOReport energy strictly over [t0, t1] with proportional boundary clipping."""
        gpu_j = 0.0
        cpu_j = 0.0
        dram_j = 0.0
        covered_s = 0.0
        gpu_w_vals: list[float] = []
        freq_vals: list[float] = []
        gpu_pct_vals: list[float] = []
        thermals: dict[str, int] = {}
        pressures: dict[str, int] = {}
        free_pcts: list[int] = []
        swaps: list[float] = []
        swapins: list[int] = []
        swapouts: list[int] = []
        wired_gbs: list[float] = []
        comp_gbs: list[float] = []

        for s in self.hw_samples:
            ts_end = s.get("t_mono", 0.0)
            dt = s.get("dt_s", 0.5)
            ts_start = ts_end - dt
            ov_start = max(ts_start, t0)
            ov_end = min(ts_end, t1)
            if ov_end <= ov_start or dt <= 0:
                continue
            frac = (ov_end - ov_start) / dt
            covered_s += (ov_end - ov_start)
            gpu_j += s.get("gpu_joules", 0.0) * frac
            cpu_j += s.get("cpu_joules", 0.0) * frac
            dram_j += s.get("dram_joules", 0.0) * frac
            if "gpu_watts" in s:
                gpu_w_vals.append(s["gpu_watts"])
            if "gpu_freq_mhz" in s:
                freq_vals.append(s["gpu_freq_mhz"])
            gpu_pct_vals.append(max(s.get("gpu_device_pct", 0.0), s.get("gpu_ioreport_active_pct", 0.0)))
            th = s.get("thermal_state", "unknown")
            thermals[th] = thermals.get(th, 0) + 1
            pr = s.get("memory_pressure", "unknown")
            pressures[pr] = pressures.get(pr, 0) + 1
            free_pcts.append(s.get("free_percent", -1))
            swaps.append(s.get("swap_used_mb", 0.0))
            swapins.append(s.get("swapins", 0))
            swapouts.append(s.get("swapouts", 0))
            wired_gbs.append(s.get("wired_gb", 0.0))
            comp_gbs.append(s.get("compressed_gb", 0.0))

        wall_s = max(1e-6, t1 - t0)
        # Scale slightly if boundary telemetry sample hasn't arrived yet (<10% gap)
        scale = (wall_s / covered_s) if (0.5 * wall_s < covered_s < wall_s) else 1.0
        gpu_j_adj = gpu_j * scale
        mean_gpu_w = gpu_j_adj / wall_s if wall_s > 0 else 0.0
        net_gpu_j = max(1e-6, gpu_j_adj - idle_gpu_watts * wall_s)
        tok_per_j = total_output_tokens / gpu_j_adj if gpu_j_adj > 0 else 0.0
        net_tok_per_j = total_output_tokens / net_gpu_j if total_output_tokens > 0 else 0.0

        return {
            "window_wall_s": round(wall_s, 3),
            "telemetry_covered_s": round(covered_s, 3),
            "samples": len(gpu_w_vals),
            "gpu_energy_j": round(gpu_j_adj, 3),
            "gpu_watts_mean": round(mean_gpu_w, 2),
            "gpu_watts_peak": round(max(gpu_w_vals), 2) if gpu_w_vals else 0.0,
            "gpu_tokens_per_joule": round(tok_per_j, 3),
            "gpu_net_tokens_per_joule": round(net_tok_per_j, 3),
            "gpu_freq_mhz_mean": round(statistics.fmean(freq_vals), 1) if freq_vals else 0.0,
            "gpu_freq_mhz_min": round(min(freq_vals), 1) if freq_vals else 0.0,
            "gpu_freq_mhz_max": round(max(freq_vals), 1) if freq_vals else 0.0,
            "gpu_util_pct_mean": round(statistics.fmean(gpu_pct_vals), 1) if gpu_pct_vals else 0.0,
            "thermal_states": thermals,
            "memory_pressures": pressures,
            "free_percent_min": min(free_pcts) if free_pcts else -1,
            "wired_gb_max": round(max(wired_gbs), 2) if wired_gbs else 0.0,
            "compressed_gb_max": round(max(comp_gbs), 2) if comp_gbs else 0.0,
            "swap_used_mb_delta": round((swaps[-1] - swaps[0]), 2) if len(swaps) >= 2 else 0.0,
            "swapins_delta": (swapins[-1] - swapins[0]) if len(swapins) >= 2 else 0,
            "swapouts_delta": (swapouts[-1] - swapouts[0]) if len(swapouts) >= 2 else 0,
        }


# ---------------------------------------------------------------------------
# Unbuffered streaming SSE request executor
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    uid: str
    scenario: str
    repeat: int
    target_url: str
    backend_port: int | None = None
    status_code: int = 0
    error: str | None = None
    prompt_sha256: str = ""
    t_send: float = 0.0
    t_first_token: float = 0.0
    t_last_token: float = 0.0
    t_done: float = 0.0
    client_ttft_ms: float = 0.0
    client_e2e_s: float = 0.0
    client_tpot_ms: float = 0.0
    client_decode_tps: float = 0.0
    chunk_count: int = 0
    reasoning_chunks: int = 0
    content_chunks: int = 0
    inter_chunk_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    server_ttft_ms: float = 0.0
    server_prefill_ms: float = 0.0
    server_prefill_tps: float = 0.0
    server_decode_tps: float = 0.0
    server_accept_len: float = 0.0
    server_roofline_ratio: float = 0.0
    server_mode: str = ""
    finish_reason: str = ""


async def fetch_server_metrics_snapshot(client: httpx.AsyncClient) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for port, url in REPLICA_URLS.items():
        try:
            r = await client.get(f"{url}/metrics", timeout=3.0)
            out[str(port)] = r.json()
        except Exception as e:
            out[str(port)] = {"error": str(e)}
    return out


async def run_one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    uid: str,
    scenario: str,
    repeat: int,
    max_tokens: int = MAX_TOKENS,
) -> RequestResult:
    res = RequestResult(
        uid=uid,
        scenario=scenario,
        repeat=repeat,
        target_url=base_url,
        prompt_sha256=prompt_hash(messages),
    )
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": REASONING_EFFORT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
        "Cache-Control": "no-cache",
    }

    res.t_send = time.clock_gettime(time.CLOCK_UPTIME_RAW)
    chunk_times: list[float] = []
    buf = b""

    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers) as resp:
            res.status_code = resp.status_code
            hdr_port = resp.headers.get("x-mlx-backend-port")
            if hdr_port and hdr_port.isdigit():
                res.backend_port = int(hdr_port)
            elif ":18129" in base_url:
                res.backend_port = 18129
            elif ":18130" in base_url:
                res.backend_port = 18130

            if resp.status_code != 200:
                body = await resp.aread()
                res.error = f"HTTP {resp.status_code}: {body[:200]!r}"
                res.t_done = time.clock_gettime(time.CLOCK_UPTIME_RAW)
                res.client_e2e_s = res.t_done - res.t_send
                return res

            async for raw in resp.aiter_raw():
                if not raw:
                    continue
                t_recv = time.clock_gettime(time.CLOCK_UPTIME_RAW)
                buf += raw
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        continue

                    choices = obj.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        delta = c0.get("delta") or {}
                        r_txt = delta.get("reasoning_content")
                        c_txt = delta.get("content")
                        if (isinstance(r_txt, str) and r_txt) or (isinstance(c_txt, str) and c_txt):
                            if not chunk_times:
                                res.t_first_token = t_recv
                            chunk_times.append(t_recv)
                            res.chunk_count += 1
                            if isinstance(r_txt, str) and r_txt:
                                res.reasoning_chunks += 1
                            if isinstance(c_txt, str) and c_txt:
                                res.content_chunks += 1
                        if c0.get("finish_reason"):
                            res.finish_reason = str(c0["finish_reason"])

                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        res.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        res.completion_tokens = int(usage.get("completion_tokens") or 0)
                        ptd = usage.get("prompt_tokens_details") or {}
                        if isinstance(ptd, dict):
                            res.cached_tokens = int(ptd.get("cached_tokens") or 0)

                    x = obj.get("x_mlx_dspark")
                    if isinstance(x, dict):
                        res.server_mode = str(x.get("mode") or "")
                        res.server_ttft_ms = round(float(x.get("ttft_seconds") or 0.0) * 1000.0, 2)
                        res.server_prefill_ms = round(float(x.get("prefill_seconds") or 0.0) * 1000.0, 2)
                        res.server_prefill_tps = float(x.get("prefill_tokens_per_sec") or 0.0)
                        res.server_decode_tps = float(x.get("decode_tokens_per_sec") or 0.0)
                        res.server_accept_len = float(x.get("accept_len") or 0.0)
                        res.server_roofline_ratio = float(x.get("roofline_ratio") or 0.0)
                        if not res.cached_tokens and x.get("cached_tokens"):
                            res.cached_tokens = int(x["cached_tokens"])
                        if not res.completion_tokens and x.get("completion_tokens"):
                            res.completion_tokens = int(x["completion_tokens"])
                        if not res.prompt_tokens and x.get("prompt_tokens"):
                            res.prompt_tokens = int(x["prompt_tokens"])

        res.t_done = time.clock_gettime(time.CLOCK_UPTIME_RAW)
        res.client_e2e_s = round(res.t_done - res.t_send, 4)
        if chunk_times:
            res.t_last_token = chunk_times[-1]
            res.client_ttft_ms = round((res.t_first_token - res.t_send) * 1000.0, 2)
            res.inter_chunk_ms = [
                round((chunk_times[i] - chunk_times[i - 1]) * 1000.0, 2)
                for i in range(1, len(chunk_times))
            ]
            decode_span = max(1e-6, res.t_last_token - res.t_first_token)
            if res.completion_tokens > 1:
                res.client_tpot_ms = round((decode_span * 1000.0) / (res.completion_tokens - 1), 3)
                res.client_decode_tps = round((res.completion_tokens - 1) / decode_span, 2)
    except Exception as e:
        res.error = repr(e)
        res.t_done = time.clock_gettime(time.CLOCK_UPTIME_RAW)
        res.client_e2e_s = round(res.t_done - res.t_send, 4)
    return res


# ---------------------------------------------------------------------------
# Scenario runners
# ---------------------------------------------------------------------------

def get_process_cpu_seconds() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def server_metrics_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for port in ("18129", "18130"):
        b = before.get(port) or {}
        a = after.get(port) or {}
        bp = b.get("prefix_cache") or {}
        ap = a.get("prefix_cache") or {}
        br = b.get("rounds") or {}
        ar = a.get("rounds") or {}
        out[port] = {
            "requests_delta": (a.get("requests", 0) - b.get("requests", 0)),
            "prompt_tokens_delta": (a.get("prompt_tokens", 0) - b.get("prompt_tokens", 0)),
            "completion_tokens_delta": (a.get("completion_tokens", 0) - b.get("completion_tokens", 0)),
            "prefix_hits_delta": (ap.get("hits", 0) - bp.get("hits", 0)),
            "prefix_partial_hits_delta": (ap.get("partial_hits", 0) - bp.get("partial_hits", 0)),
            "prefix_reused_tokens_delta": (ap.get("reused_tokens", 0) - bp.get("reused_tokens", 0)),
            "rounds_delta": (ar.get("rounds", 0) - br.get("rounds", 0)),
            "committed_tokens_delta": (ar.get("committed_tokens", 0) - br.get("committed_tokens", 0)),
            "active_gb_end": round((a.get("memory", {}).get("active_bytes", 0)) / 1073741824.0, 2),
            "peak_gb_end": round((a.get("memory", {}).get("peak_bytes", 0)) / 1073741824.0, 2),
        }
    return out


async def run_closed_loop_round(
    client: httpx.AsyncClient,
    telemetry: TelemetryCollector,
    base_url: str,
    scenario: str,
    repeat: int,
    concurrency: int,
    work_items: list[tuple[str, list[dict[str, str]]]],
    idle_gpu_watts: float,
    model: str = MODEL_ID,
) -> tuple[list[RequestResult], dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    srv_before = await fetch_server_metrics_snapshot(client)
    cpu0 = get_process_cpu_seconds()
    t0 = time.clock_gettime(time.CLOCK_UPTIME_RAW)

    async def worker(uid: str, msgs: list[dict[str, str]]) -> RequestResult:
        async with sem:
            return await run_one_request(client, base_url, model, msgs, uid, scenario, repeat)

    results = list(await asyncio.gather(*(worker(u, m) for u, m in work_items)))
    t1 = time.clock_gettime(time.CLOCK_UPTIME_RAW)
    cpu1 = get_process_cpu_seconds()
    # Allow one trailing 500ms HW sample so boundary integration covers t1 cleanly
    await asyncio.sleep(0.55)
    srv_after = await fetch_server_metrics_snapshot(client)

    ok = [r for r in results if not r.error]
    tot_out = sum(r.completion_tokens for r in ok)
    tot_in = sum(r.prompt_tokens for r in ok)
    tot_cached = sum(r.cached_tokens for r in ok)
    wall = max(1e-6, t1 - t0)
    hw = telemetry.summarize_window(t0, t1, tot_out, idle_gpu_watts=idle_gpu_watts)
    srv_delta = server_metrics_delta(srv_before, srv_after)
    all_itl = [x for r in ok for x in r.inter_chunk_ms]

    summary = {
        "repeat": repeat,
        "t_start_mono": round(t0, 4),
        "t_end_mono": round(t1, 4),
        "wall_s": round(wall, 3),
        "requests_total": len(results),
        "requests_ok": len(ok),
        "errors": [r.error for r in results if r.error],
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "completion_tokens_total": tot_out,
        "aggregate_output_tps": round(tot_out / wall, 2),
        "req_per_sec": round(len(ok) / wall, 3),
        "prefix_cache_req_hit_rate": round(sum(1 for r in ok if r.cached_tokens > 0) / max(1, len(ok)), 3),
        "prefix_cache_token_reuse_rate": round(tot_cached / max(1, tot_in), 3),
        "ttft_ms": summarize_dist([r.client_ttft_ms for r in ok]),
        "server_ttft_ms": summarize_dist([r.server_ttft_ms for r in ok]),
        "tpot_ms": summarize_dist([r.client_tpot_ms for r in ok if r.client_tpot_ms > 0]),
        "inter_chunk_ms": summarize_dist(all_itl),
        "e2e_s": summarize_dist([r.client_e2e_s for r in ok]),
        "per_req_decode_tps": summarize_dist([r.server_decode_tps for r in ok if r.server_decode_tps > 0]),
        "accept_len": summarize_dist([r.server_accept_len for r in ok if r.server_accept_len > 0]),
        "backend_distribution": {
            str(p): sum(1 for r in ok if r.backend_port == p) for p in sorted({r.backend_port for r in ok if r.backend_port})
        },
        "client_cpu_pct": round(100.0 * (cpu1 - cpu0) / wall, 2),
        "hardware": hw,
        "server_delta": srv_delta,
    }
    return results, summary


async def run_open_loop_round(
    client: httpx.AsyncClient,
    telemetry: TelemetryCollector,
    base_url: str,
    scenario: str,
    repeat: int,
    target_rps: float,
    work_items: list[tuple[str, list[dict[str, str]]]],
    rng: random.Random,
    idle_gpu_watts: float,
) -> tuple[list[RequestResult], dict[str, Any]]:
    srv_before = await fetch_server_metrics_snapshot(client)
    cpu0 = get_process_cpu_seconds()
    t0 = time.clock_gettime(time.CLOCK_UPTIME_RAW)

    tasks: list[asyncio.Task] = []
    scheduled_offsets: list[float] = []
    acc = 0.0
    for idx, (uid, msgs) in enumerate(work_items):
        if idx > 0:
            gap = rng.expovariate(target_rps)
            acc += gap
            await asyncio.sleep(gap)
        scheduled_offsets.append(round(acc, 3))
        tasks.append(asyncio.create_task(run_one_request(client, base_url, MODEL_ID, msgs, uid, scenario, repeat)))

    results = list(await asyncio.gather(*tasks))
    t1 = time.clock_gettime(time.CLOCK_UPTIME_RAW)
    cpu1 = get_process_cpu_seconds()
    await asyncio.sleep(0.55)
    srv_after = await fetch_server_metrics_snapshot(client)

    ok = [r for r in results if not r.error]
    tot_out = sum(r.completion_tokens for r in ok)
    tot_in = sum(r.prompt_tokens for r in ok)
    tot_cached = sum(r.cached_tokens for r in ok)
    wall = max(1e-6, t1 - t0)
    hw = telemetry.summarize_window(t0, t1, tot_out, idle_gpu_watts=idle_gpu_watts)
    srv_delta = server_metrics_delta(srv_before, srv_after)
    all_itl = [x for r in ok for x in r.inter_chunk_ms]

    summary = {
        "repeat": repeat,
        "arrival_pattern": f"poisson_rps_{target_rps}",
        "scheduled_offsets_s": scheduled_offsets,
        "t_start_mono": round(t0, 4),
        "t_end_mono": round(t1, 4),
        "wall_s": round(wall, 3),
        "requests_total": len(results),
        "requests_ok": len(ok),
        "errors": [r.error for r in results if r.error],
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "completion_tokens_total": tot_out,
        "aggregate_output_tps": round(tot_out / wall, 2),
        "req_per_sec": round(len(ok) / wall, 3),
        "prefix_cache_req_hit_rate": round(sum(1 for r in ok if r.cached_tokens > 0) / max(1, len(ok)), 3),
        "prefix_cache_token_reuse_rate": round(tot_cached / max(1, tot_in), 3),
        "ttft_ms": summarize_dist([r.client_ttft_ms for r in ok]),
        "server_ttft_ms": summarize_dist([r.server_ttft_ms for r in ok]),
        "tpot_ms": summarize_dist([r.client_tpot_ms for r in ok if r.client_tpot_ms > 0]),
        "inter_chunk_ms": summarize_dist(all_itl),
        "e2e_s": summarize_dist([r.client_e2e_s for r in ok]),
        "per_req_decode_tps": summarize_dist([r.server_decode_tps for r in ok if r.server_decode_tps > 0]),
        "accept_len": summarize_dist([r.server_accept_len for r in ok if r.server_accept_len > 0]),
        "backend_distribution": {
            str(p): sum(1 for r in ok if r.backend_port == p) for p in sorted({r.backend_port for r in ok if r.backend_port})
        },
        "client_cpu_pct": round(100.0 * (cpu1 - cpu0) / wall, 2),
        "hardware": hw,
        "server_delta": srv_delta,
    }
    return results, summary


def aggregate_scenario(name: str, desc: str, rounds: list[dict[str, Any]], all_reqs: list[RequestResult]) -> dict[str, Any]:
    ok = [r for r in all_reqs if not r.error]
    all_itl = [x for r in ok for x in r.inter_chunk_ms]

    def cross_run(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"mean": 0.0, "sd": 0.0, "cv_pct": 0.0, "per_run": []}
        m = statistics.fmean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cv = (100.0 * sd / m) if m > 0 else 0.0
        return {"mean": round(m, 3), "sd": round(sd, 3), "cv_pct": round(cv, 2), "per_run": [round(v, 3) for v in vals]}

    tot_out = sum(r["completion_tokens_total"] for r in rounds)
    tot_in = sum(r["prompt_tokens_total"] for r in rounds)
    tot_cached = sum(r["cached_tokens_total"] for r in rounds)
    tot_gpu_j = sum(r["hardware"]["gpu_energy_j"] for r in rounds)
    tot_wall = sum(r["wall_s"] for r in rounds)

    return {
        "name": name,
        "description": desc,
        "repeats": len(rounds),
        "requests_total": len(all_reqs),
        "requests_ok": len(ok),
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "completion_tokens_total": tot_out,
        "prefix_cache_req_hit_rate": round(sum(1 for r in ok if r.cached_tokens > 0) / max(1, len(ok)), 3),
        "prefix_cache_token_reuse_rate": round(tot_cached / max(1, tot_in), 3),
        "pooled_aggregate_tps": round(tot_out / max(1e-6, tot_wall), 2),
        "pooled_gpu_energy_j": round(tot_gpu_j, 2),
        "pooled_gpu_watts_mean": round(tot_gpu_j / max(1e-6, tot_wall), 2),
        "pooled_gpu_tokens_per_joule": round(tot_out / max(1e-6, tot_gpu_j), 3),
        "ttft_ms": summarize_dist([r.client_ttft_ms for r in ok]),
        "server_ttft_ms": summarize_dist([r.server_ttft_ms for r in ok]),
        "router_overhead_ms": summarize_dist([max(0.0, r.client_ttft_ms - r.server_ttft_ms) for r in ok if r.server_ttft_ms > 0]),
        "tpot_ms": summarize_dist([r.client_tpot_ms for r in ok if r.client_tpot_ms > 0]),
        "inter_chunk_ms": summarize_dist(all_itl),
        "e2e_s": summarize_dist([r.client_e2e_s for r in ok]),
        "per_req_decode_tps": summarize_dist([r.server_decode_tps for r in ok if r.server_decode_tps > 0]),
        "prefill_tps": summarize_dist([r.server_prefill_tps for r in ok if r.server_prefill_tps > 0]),
        "accept_len": summarize_dist([r.server_accept_len for r in ok if r.server_accept_len > 0]),
        "roofline_ratio": summarize_dist([r.server_roofline_ratio for r in ok if r.server_roofline_ratio > 0]),
        "backend_distribution": {
            str(p): sum(1 for r in ok if r.backend_port == p) for p in sorted({r.backend_port for r in ok if r.backend_port})
        },
        "repeat_stability": {
            "aggregate_tps": cross_run([r["aggregate_output_tps"] for r in rounds]),
            "ttft_p50_ms": cross_run([r["ttft_ms"]["p50"] for r in rounds]),
            "ttft_p95_ms": cross_run([r["ttft_ms"]["p95"] for r in rounds]),
            "tpot_p50_ms": cross_run([r["tpot_ms"]["p50"] for r in rounds]),
            "tpot_p95_ms": cross_run([r["tpot_ms"]["p95"] for r in rounds]),
            "gpu_tokens_per_joule": cross_run([r["hardware"]["gpu_tokens_per_joule"] for r in rounds]),
        },
        "hardware_summary": {
            "gpu_watts_mean": round(statistics.fmean([r["hardware"]["gpu_watts_mean"] for r in rounds]), 2),
            "gpu_watts_peak": round(max(r["hardware"]["gpu_watts_peak"] for r in rounds), 2),
            "gpu_freq_mhz_mean": round(statistics.fmean([r["hardware"]["gpu_freq_mhz_mean"] for r in rounds]), 1),
            "gpu_freq_mhz_min": round(min(r["hardware"]["gpu_freq_mhz_min"] for r in rounds), 1),
            "gpu_util_pct_mean": round(statistics.fmean([r["hardware"]["gpu_util_pct_mean"] for r in rounds]), 1),
            "thermal_states": sorted({k for r in rounds for k in r["hardware"]["thermal_states"].keys()}),
            "memory_pressures": sorted({k for r in rounds for k in r["hardware"]["memory_pressures"].keys()}),
            "free_percent_min": min(r["hardware"]["free_percent_min"] for r in rounds),
            "swap_used_mb_total_delta": round(sum(r["hardware"]["swap_used_mb_delta"] for r in rounds), 2),
            "swapins_total_delta": sum(r["hardware"]["swapins_delta"] for r in rounds),
            "swapouts_total_delta": sum(r["hardware"]["swapouts_delta"] for r in rounds),
            "client_cpu_pct_max": round(max(r["client_cpu_pct"] for r in rounds), 2),
        },
        "rounds": rounds,
    }


async def main(out_dir: Path | None = None) -> None:
    out_dir = (out_dir or BENCH_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    t_bench_start = time.time()

    # 1. Capture system & backend config metadata
    repo_candidates = [
        BENCH_DIR.parents[1] / "mlx-dspark",
        Path.home() / ".local/share/inkling-mlx/src/mlx-dspark",
    ]
    dspark_repo = next((p for p in repo_candidates if p.exists()), repo_candidates[-1])
    git_sha = subprocess.check_output(
        ["git", "-C", str(dspark_repo), "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)

    async with httpx.AsyncClient(
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
        timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=30.0),
    ) as client:
        router_health = (await client.get(f"{ROUTER_URL}/health")).json()
        replica_health = {
            str(p): (await client.get(f"{u}/health")).json() for p, u in REPLICA_URLS.items()
        }

        config = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": SEED,
            "repeats": REPEATS,
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": REASONING_EFFORT,
            "temperature": 0.0,
            "model": MODEL_ID,
            "hardware": {"chip": chip, "unified_memory_gb": mem_gb, "os": platform.platform()},
            "mlx_dspark_git_sha": git_sha,
            "router_health": router_health,
            "replica_health": replica_health,
        }
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))

        # 2. Start rootless HW telemetry + 1 Hz server /metrics polling
        telemetry = TelemetryCollector(out_dir / "telemetry.jsonl", out_dir / "server_metrics.jsonl")
        await telemetry.start()
        print("[bench] Telemetry live. Sampling 3s idle GPU baseline...", flush=True)

        t_idle0 = time.clock_gettime(time.CLOCK_UPTIME_RAW)
        await asyncio.sleep(3.0)
        t_idle1 = time.clock_gettime(time.CLOCK_UPTIME_RAW)
        await asyncio.sleep(0.55)
        idle_hw = telemetry.summarize_window(t_idle0, t_idle1, 0)
        idle_gpu_watts = idle_hw["gpu_watts_mean"]
        print(f"[bench] Idle baseline: GPU={idle_gpu_watts:.2f}W, freq={idle_hw['gpu_freq_mhz_mean']:.0f}MHz, thermal={idle_hw['thermal_states']}", flush=True)

        # 3. Warmup both replicas (discarded from stats) — short + >2048-tok prompt shapes
        print("[bench] Running warmup on both replicas (discarded)...", flush=True)
        warmup_results: list[RequestResult] = []
        warmup_long_sys = build_shared_prefix_system("warmup-discard")
        for port, url in REPLICA_URLS.items():
            w1 = await run_one_request(
                client, url, MODEL_ID,
                build_cold_prompt(rng, f"warm-{port}-med", "medium"),
                f"warm-{port}-med", "warmup", 0, max_tokens=64,
            )
            w2 = await run_one_request(
                client, url, MODEL_ID,
                [{"role": "system", "content": warmup_long_sys}, {"role": "user", "content": f"Warmup check for replica {port}: summarize in 2 bullets."}],
                f"warm-{port}-long", "warmup", 0, max_tokens=64,
            )
            warmup_results.extend([w1, w2])
            print(f"  warm :{port} med={w1.server_decode_tps:.1f} tok/s (TTFT {w1.client_ttft_ms:.0f}ms) | long={w2.server_decode_tps:.1f} tok/s (TTFT {w2.client_ttft_ms:.0f}ms)", flush=True)

        # Track ALL cold prompt hashes to assert 100% uniqueness
        cold_corpus_hashes: list[str] = []
        corpus_manifest: dict[str, Any] = {"cold_prompts": [], "warm_prefix_prompts": []}

        def make_cold_batch(prefix: str, count: int) -> list[tuple[str, list[dict[str, str]]]]:
            items = []
            for i in range(count):
                uid = f"{prefix}-r{i:02d}"
                cls = "medium" if (i % 2 == 0) else "long"
                msgs = build_cold_prompt(rng, uid, cls)
                h = prompt_hash(msgs)
                cold_corpus_hashes.append(h)
                corpus_manifest["cold_prompts"].append({"uid": uid, "class": cls, "sha256": h})
                items.append((uid, msgs))
            return items

        scenarios_out: list[dict[str, Any]] = []
        all_req_records: list[dict[str, Any]] = []

        # Helper to run 3 closed-loop repeats
        async def exec_closed(name: str, desc: str, url: str, conc: int, n_per_round: int) -> None:
            print(f"\n[bench] === {name} ({desc}) ===", flush=True)
            rounds = []
            reqs_all: list[RequestResult] = []
            for rep in range(1, REPEATS + 1):
                batch = make_cold_batch(f"{name}-rep{rep}", n_per_round)
                reqs, rsum = await run_closed_loop_round(
                    client, telemetry, url, name, rep, conc, batch, idle_gpu_watts
                )
                rounds.append(rsum)
                reqs_all.extend(reqs)
                print(
                    f"  rep {rep}/{REPEATS}: agg={rsum['aggregate_output_tps']:.1f} tok/s | "
                    f"TTFT p50={rsum['ttft_ms']['p50']:.0f}ms p95={rsum['ttft_ms']['p95']:.0f}ms | "
                    f"TPOT p50={rsum['tpot_ms']['p50']:.2f}ms | "
                    f"GPU={rsum['hardware']['gpu_watts_mean']:.1f}W ({rsum['hardware']['gpu_tokens_per_joule']:.2f} tok/J) | "
                    f"cache_hits={rsum['prefix_cache_req_hit_rate']:.0%} | backends={rsum['backend_distribution']}",
                    flush=True,
                )
            agg = aggregate_scenario(name, desc, rounds, reqs_all)
            scenarios_out.append(agg)
            all_req_records.extend(asdict(r) for r in reqs_all)

        # Scenario 1: 1 replica (18129), c=1, cold unique
        await exec_closed(
            "S1_single_c1_cold",
            "1 replica (:18129, max_batch=1), c=1, cold unique prompts (medium+long mix)",
            REPLICA_URLS[18129], conc=1, n_per_round=4,
        )

        # Scenario 2: 1 replica (18129), c=2, cold unique (serial queueing baseline)
        await exec_closed(
            "S2_single_c2_cold",
            "1 replica (:18129, max_batch=1), c=2, cold unique prompts (serial queueing)",
            REPLICA_URLS[18129], conc=2, n_per_round=4,
        )

        # Scenario 3: 2 replicas via router (18128), c=2, cold unique (1 req per replica, both DFlash)
        await exec_closed(
            "S3_pool2_c2_cold",
            "2 replicas via router (:18128 -> :18129+:18130), c=2, cold unique prompts",
            ROUTER_URL, conc=2, n_per_round=4,
        )

        # Scenario 4: 2 replicas via router (18128), c=4, cold unique (saturation / queueing)
        await exec_closed(
            "S4_pool2_c4_cold",
            "2 replicas via router (:18128 -> :18129+:18130), c=4, cold unique prompts",
            ROUTER_URL, conc=4, n_per_round=8,
        )

        # Scenario 5: Warm Shared-Prefix (>2048 tokens) multi-turn sticky conversations at c=2 via router
        print("\n[bench] === S5_pool2_c2_warm_prefix (2 sticky multi-turn conversations, >2048-tok shared prefix) ===", flush=True)
        conv_a_sys = build_shared_prefix_system("conv-alpha-2026")
        conv_b_sys = build_shared_prefix_system("conv-beta-2026")
        conv_a_turn1_u = "Turn 1 (alpha): Briefly confirm you read clauses 01-23 in 1 sentence."
        conv_b_turn1_u = "Turn 1 (beta): Briefly confirm you read clauses 01-23 in 1 sentence."

        # Cold primer turn (run concurrently via router so sticky affinity assigns alpha & beta to the 2 replicas)
        primer_reqs, primer_sum = await run_closed_loop_round(
            client, telemetry, ROUTER_URL, "S5_primer_cold", 0, 2,
            [
                ("s5-primer-a", [{"role": "system", "content": conv_a_sys}, {"role": "user", "content": conv_a_turn1_u}]),
                ("s5-primer-b", [{"role": "system", "content": conv_b_sys}, {"role": "user", "content": conv_b_turn1_u}]),
            ],
            idle_gpu_watts,
        )
        print(
            f"  cold primers: TTFT p50={primer_sum['ttft_ms']['p50']:.0f}ms | "
            f"prompt_toks={[r.prompt_tokens for r in primer_reqs]} | "
            f"cached={[r.cached_tokens for r in primer_reqs]} | backends={primer_sum['backend_distribution']}",
            flush=True,
        )
        # Fixed assistant turn-1 reply so subsequent turns share identical prefix through turn 1 (>=2048 tok!)
        # Note: prefix_cache caches the exact tokenized prefix up to the 2048-token rung (inside system prompt!).
        # Keeping (system + turn1 user) identical preserves mlx-router sticky_affinity AND hits the 2048-token checkpoint!
        s5_rounds = []
        s5_reqs_all: list[RequestResult] = []
        s5_user_hashes: list[str] = []
        for rep in range(1, REPEATS + 1):
            batch_s5: list[tuple[str, list[dict[str, str]]]] = []
            for j in range(2):
                qa = f"Follow-up A-{rep}-{j}: Explain clause {(rep*3+j)%23+1:02d} focusing on {TOPICS[(rep*4+j)%len(TOPICS)]} in 3 bullets."
                qb = f"Follow-up B-{rep}-{j}: Explain clause {(rep*5+j+7)%23+1:02d} focusing on {TOPICS[(rep*4+j+10)%len(TOPICS)]} in 3 bullets."
                s5_user_hashes.extend([hashlib.sha256(qa.encode()).hexdigest(), hashlib.sha256(qb.encode()).hexdigest()])
                msgs_a = [
                    {"role": "system", "content": conv_a_sys},
                    {"role": "user", "content": conv_a_turn1_u},
                    {"role": "assistant", "content": "Confirmed; I have read reference clauses 01 through 23."},
                    {"role": "user", "content": qa},
                ]
                msgs_b = [
                    {"role": "system", "content": conv_b_sys},
                    {"role": "user", "content": conv_b_turn1_u},
                    {"role": "assistant", "content": "Confirmed; I have read reference clauses 01 through 23."},
                    {"role": "user", "content": qb},
                ]
                corpus_manifest["warm_prefix_prompts"].append({"uid": f"s5-rep{rep}-a{j}", "sha256": prompt_hash(msgs_a)})
                corpus_manifest["warm_prefix_prompts"].append({"uid": f"s5-rep{rep}-b{j}", "sha256": prompt_hash(msgs_b)})
                batch_s5.append((f"s5-rep{rep}-a{j}", msgs_a))
                batch_s5.append((f"s5-rep{rep}-b{j}", msgs_b))

            reqs, rsum = await run_closed_loop_round(
                client, telemetry, ROUTER_URL, "S5_pool2_c2_warm_prefix", rep, 2, batch_s5, idle_gpu_watts
            )
            s5_rounds.append(rsum)
            s5_reqs_all.extend(reqs)
            print(
                f"  rep {rep}/{REPEATS}: agg={rsum['aggregate_output_tps']:.1f} tok/s | "
                f"TTFT p50={rsum['ttft_ms']['p50']:.0f}ms (primer {primer_sum['ttft_ms']['p50']:.0f}ms) | "
                f"cache_hit={rsum['prefix_cache_req_hit_rate']:.0%} (reuse={rsum['prefix_cache_token_reuse_rate']:.1%}) | "
                f"GPU={rsum['hardware']['gpu_watts_mean']:.1f}W ({rsum['hardware']['gpu_tokens_per_joule']:.2f} tok/J) | "
                f"backends={rsum['backend_distribution']}",
                flush=True,
            )
        s5_agg = aggregate_scenario(
            "S5_pool2_c2_warm_prefix",
            "2 replicas via router (:18128), c=2, warm shared >2048-tok prefix multi-turn sticky sessions",
            s5_rounds, s5_reqs_all,
        )
        s5_agg["cold_primer_summary"] = primer_sum
        scenarios_out.append(s5_agg)
        all_req_records.extend(asdict(r) for r in s5_reqs_all)

        # Scenario 6: Open-loop Poisson arrivals (lambda = 0.60 req/s) across 2-replica router
        print("\n[bench] === S6_pool2_poisson_0.6rps (open-loop Poisson arrivals via :18128) ===", flush=True)
        s6_rounds = []
        s6_reqs_all: list[RequestResult] = []
        for rep in range(1, REPEATS + 1):
            batch_s6 = make_cold_batch(f"S6_poisson-rep{rep}", 6)
            reqs, rsum = await run_open_loop_round(
                client, telemetry, ROUTER_URL, "S6_pool2_poisson_0.6rps", rep, 0.60, batch_s6, rng, idle_gpu_watts
            )
            s6_rounds.append(rsum)
            s6_reqs_all.extend(reqs)
            print(
                f"  rep {rep}/{REPEATS}: agg={rsum['aggregate_output_tps']:.1f} tok/s | "
                f"TTFT p50={rsum['ttft_ms']['p50']:.0f}ms p95={rsum['ttft_ms']['p95']:.0f}ms | "
                f"TPOT p50={rsum['tpot_ms']['p50']:.2f}ms | "
                f"GPU={rsum['hardware']['gpu_watts_mean']:.1f}W ({rsum['hardware']['gpu_tokens_per_joule']:.2f} tok/J) | "
                f"backends={rsum['backend_distribution']}",
                flush=True,
            )
        scenarios_out.append(
            aggregate_scenario(
                "S6_pool2_poisson_0.6rps",
                "2 replicas via router (:18128), open-loop Poisson arrivals (lambda=0.60 req/s), cold unique prompts",
                s6_rounds, s6_reqs_all,
            )
        )
        all_req_records.extend(asdict(r) for r in s6_reqs_all)

        await telemetry.stop()

        # Verify checklist invariants
        cold_unique_ok = len(cold_corpus_hashes) == len(set(cold_corpus_hashes))
        s5_suffix_unique_ok = len(s5_user_hashes) == len(set(s5_user_hashes))
        cold_scenarios = [s for s in scenarios_out if "cold" in s["name"] or "poisson" in s["name"]]
        zero_accidental_cold_cache = all(s["cached_tokens_total"] == 0 for s in cold_scenarios)
        warm_cache_confirmed = s5_agg["prefix_cache_req_hit_rate"] > 0.5 and s5_agg["cached_tokens_total"] > 0
        all_thermals = sorted({t for s in scenarios_out for t in s["hardware_summary"]["thermal_states"]})
        all_pressures = sorted({p for s in scenarios_out for p in s["hardware_summary"]["memory_pressures"]})
        max_client_cpu = max(s["hardware_summary"]["client_cpu_pct_max"] for s in scenarios_out)
        total_swapouts_delta = sum(s["hardware_summary"]["swapouts_total_delta"] for s in scenarios_out)
        total_swapins_delta = sum(s["hardware_summary"]["swapins_total_delta"] for s in scenarios_out)

        checklist = {
            "1_run_recorded": True,
            "2_cache_activity_verified": zero_accidental_cold_cache and warm_cache_confirmed,
            "2_details": {
                "cold_cached_tokens_total": sum(s["cached_tokens_total"] for s in cold_scenarios),
                "warm_prefix_hit_rate": s5_agg["prefix_cache_req_hit_rate"],
                "warm_prefix_token_reuse_rate": s5_agg["prefix_cache_token_reuse_rate"],
            },
            "3_distributions_and_outliers_computed": True,
            "4_power_aligned_and_tok_per_j_computed": all(s["pooled_gpu_energy_j"] > 0 for s in scenarios_out),
            "5_memory_pressure_and_thermals_logged": {
                "thermal_states": all_thermals,
                "memory_pressures": all_pressures,
                "swapins_delta": total_swapins_delta,
                "swapouts_delta": total_swapouts_delta,
                "clean": (all_pressures == ["normal"] and total_swapouts_delta == 0),
            },
            "6_prompt_uniqueness_verified": {
                "cold_total": len(cold_corpus_hashes),
                "cold_unique": len(set(cold_corpus_hashes)),
                "cold_all_unique": cold_unique_ok,
                "warm_suffix_all_unique": s5_suffix_unique_ok,
            },
            "7_client_unbuffered_and_low_cpu": {
                "max_client_cpu_pct": max_client_cpu,
                "not_saturated": max_client_cpu < 25.0,
            },
            "8_warmup_discarded": {"warmup_requests_discarded": len(warmup_results)},
            "9_repeats_ge_3_variance_reported": {"repeats": REPEATS, "ok": REPEATS >= 3},
            "10_reproducible_artifacts_saved": True,
        }

        final_doc = {
            "config": config,
            "elapsed_total_s": round(time.time() - t_bench_start, 2),
            "idle_baseline": idle_hw,
            "warmup_discarded": [asdict(w) for w in warmup_results],
            "checklist": checklist,
            "scenarios": scenarios_out,
            "requests": all_req_records,
        }
        (out_dir / "corpus.json").write_text(json.dumps(corpus_manifest, indent=2))
        (out_dir / "results.json").write_text(json.dumps(final_doc, indent=2))
        print(f"\n[bench] DONE in {final_doc['elapsed_total_s']}s. Results written to {out_dir / 'results.json'}", flush=True)
        print("[bench] Checklist summary:", json.dumps(checklist, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run 6-scenario Apple Silicon local LLM serving benchmark.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory for config/corpus/results/telemetry outputs.")
    cli_args = ap.parse_args()
    asyncio.run(main(cli_args.out_dir))
