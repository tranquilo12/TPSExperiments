"""Standardized prompt suites, PPL corpora, and auto-graded capability tasks for Inkling-2-Mini.

Categories mirror Thinking Machines Lab's Inkling-2-Mini model card:
  1. Coding & Bug Fixing (executable Python unit tests)
  2. Multi-step Math & Algorithmic Reasoning (exact canonical answer checks)
  3. Agentic Tool-Use & Strict Structured Output (JSON schema + constraint checks)
  4. Long-Context Multi-Needle & Cross-File Retrieval (>1,024 and >4,096 tokens,
     stressing Inkling's sliding_window=1024 vs global attention & KV caches)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# --------------------------------------------------------------------------- throughput prompts

def _make_long_code_context(num_services: int = 36) -> str:
    """Build a deterministic ~4,200-token multi-module Python codebase prompt."""
    header = (
        "You are reviewing a multi-service Python telemetry pipeline. Read all modules below.\n\n"
    )
    modules: list[str] = []
    for i in range(num_services):
        mod = f"""# --- module: services/worker_{i:02d}.py ---
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class BatchMetric_{i:02d}:
    worker_id: str
    window_sec: int
    accepted_tokens: int
    verify_passes: int
    latency_ms: float
    error_code: Optional[str] = None

    def tokens_per_second(self) -> float:
        if self.latency_ms <= 0.0:
            return 0.0
        return (self.accepted_tokens * 1000.0) / self.latency_ms

    def accept_ratio(self) -> float:
        return self.accepted_tokens / max(1, self.verify_passes)

def aggregate_worker_{i:02d}(records: List[BatchMetric_{i:02d}], max_error_rate: float = 0.05) -> Dict[str, float]:
    total_tok = sum(r.accepted_tokens for r in records if r.error_code is None)
    total_ms = sum(r.latency_ms for r in records if r.error_code is None)
    err_count = sum(1 for r in records if r.error_code is not None)
    err_rate = err_count / max(1, len(records))
    return {{
        "worker": {i},
        "tps": (total_tok * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "error_rate": err_rate,
        "healthy": 1.0 if err_rate <= max_error_rate else 0.0,
    }}
"""
        modules.append(mod)
    return header + "\n".join(modules)


LONG_CODE_SHARED_PREFIX = _make_long_code_context(11)

THROUGHPUT_PROMPTS: dict[str, str] = {
    "short_code": (
        "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration "
        "(`LRUTTLCache`) supporting `get(key)`, `put(key, value, ttl_sec)`, `delete(key)`, "
        "and `purge_expired()`, using an O(1) doubly linked list + dict without `OrderedDict`. "
        "Include a short self-test block at the end."
    ),
    "long_code": (
        LONG_CODE_SHARED_PREFIX
        + "\nTask: Write a single consolidated Python module `services/router.py` that ingests "
        "metrics from any `worker_00`..`worker_10`, computes a weighted fleet throughput summary, "
        "detects workers whose `error_rate > 0.02` or `tps < 80.0`, and emits a sorted JSON report."
    ),
    "math_reasoning": (
        "Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
        "Show every algebraic step clearly, verify every solution, and state the complete set of "
        "solutions at the end."
    ),
    "chat_prose": (
        "Explain the roofline model for autoregressive LLM decoding on unified-memory Apple Silicon "
        "GPUs. Contrast memory-bandwidth-bound single-token decode with compute-bound prefill, "
        "and explain why speculative decoding can exceed the single-stream memory roofline."
    ),
}

PREFIX_CACHE_PAIR: tuple[str, str] = (
    LONG_CODE_SHARED_PREFIX
    + "\nQuestion 1: In `services/worker_07.py`, what happens to `tps` if `records` is empty or "
    "all records have an `error_code`? Write a concise 4-line answer and a 3-line pytest.",
    LONG_CODE_SHARED_PREFIX
    + "\nQuestion 2: Write a concise Python function `fleet_health_summary(results)` that takes "
    "the outputs of `aggregate_worker_00` through `aggregate_worker_10` and returns the median "
    "`tps`, count of unhealthy workers, and the worst worker id.",
)


# --------------------------------------------------------------------------- PPL / logit-fidelity corpus

PPL_TEXTS: dict[str, str] = {
    "python_code": """
def dijkstra_shortest_paths(graph: dict[str, list[tuple[str, float]]], start: str) -> dict[str, float]:
    import heapq
    dist: dict[str, float] = {start: 0.0}
    pq: list[tuple[float, str]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

class RingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf: list[object | None] = [None] * capacity
        self._head = 0
        self._size = 0

    def push(self, item: object) -> None:
        idx = (self._head + self._size) % len(self._buf)
        self._buf[idx] = item
        if self._size < len(self._buf):
            self._size += 1
        else:
            self._head = (self._head + 1) % len(self._buf)

    def to_list(self) -> list[object]:
        cap = len(self._buf)
        return [self._buf[(self._head + i) % cap] for i in range(self._size)]
""".strip(),
    "math_derivation": """
Theorem (Jensen's Inequality for KL Divergence). Let P and Q be discrete probability distributions
over a finite alphabet V with Q(x) > 0 whenever P(x) > 0. The Kullback-Leibler divergence
D_KL(P || Q) = sum_{x in V} P(x) log(P(x) / Q(x)) satisfies D_KL(P || Q) >= 0, with equality if
and only if P(x) = Q(x) for every x in V.
Proof: Since log(t) <= t - 1 for all t > 0 (with equality iff t = 1), substitute t = Q(x) / P(x)
for each x with P(x) > 0:
  -D_KL(P || Q) = sum_{P(x)>0} P(x) log(Q(x) / P(x)) <= sum_{P(x)>0} P(x) (Q(x)/P(x) - 1)
                = sum_{P(x)>0} Q(x) - 1 <= 1 - 1 = 0.
Hence D_KL(P || Q) >= 0. In speculative decoding, rejection sampling preserves the exact target
distribution P even when the drafter distribution Q has positive KL divergence; however, kernel
quantization or numerical bugs perturb the verifier's P itself, directly increasing D_KL(P_ref || P_cand).
""".strip(),
    "systems_prose": """
Looped transformers decouple parameter storage from effective network depth by applying a core
block of layers multiple times per token. In Inkling 2 Mini, layers 6 through 17 execute three
times per forward pass with shared weights, yielding 48 effective layer applications from 24
physical layers. Each visit maintains its own key-value and short-convolution state. While the
total checkpoint fits in roughly 20 GB using mixed NVFP4 and MXFP8 routed experts alongside
bfloat16 attention projections, decode speed on unified memory hardware is dictated by the total
active bytes transferred per token and by how efficiently multi-token verification amortizes
expert weight reads across consecutive draft tokens.
""".strip(),
    "tool_transcript": """
{"tool_calls": [
  {"id": "call_01", "name": "read_file", "arguments": {"path": "/workspace/src/kernels.py", "start_line": 1, "end_line": 120}},
  {"id": "call_02", "name": "run_tests", "arguments": {"target": "tests/test_numerics.py", "markers": "not slow", "timeout_sec": 60}}
], "notes": "Verify bit-exact parity for short convolution and mask fusion before benchmarking multi-row verify widths."}
""".strip(),
}


# --------------------------------------------------------------------------- capability eval tasks

@dataclass(frozen=True)
class CodingTask:
    id: str
    prompt: str
    entry_point: str
    test_code: str


@dataclass(frozen=True)
class MathTask:
    id: str
    prompt: str
    expected: str  # canonical string or numeric value


@dataclass(frozen=True)
class StructuredTask:
    id: str
    prompt: str
    check_kind: str  # "json_tool_plan" | "json_schema_constraints" | "exact_csv" | "exact_keys"
    spec: dict[str, Any]


@dataclass(frozen=True)
class LongContextTask:
    id: str
    prompt: str
    expected_substrings: tuple[str, ...]


CODING_TASKS: list[CodingTask] = [
    CodingTask(
        id="code_01_merge_intervals",
        entry_point="merge_weighted_intervals",
        prompt=(
            "Write a Python function `merge_weighted_intervals(intervals)` that takes a list of "
            "tuples `(start, end, weight)` with `start <= end` (ints) and merges any intervals that "
            "overlap or touch (`next_start <= cur_end`), summing their weights. Return a list of "
            "`(start, end, total_weight)` tuples sorted by `start`. Output ONLY valid Python code "
            "in a single ```python``` block."
        ),
        test_code="""
assert merge_weighted_intervals([]) == []
assert merge_weighted_intervals([(5, 10, 2), (1, 3, 4), (3, 5, 1)]) == [(1, 10, 7)]
assert merge_weighted_intervals([(1, 2, 3), (4, 6, 5), (5, 8, 2), (10, 10, 9)]) == [(1, 2, 3), (4, 8, 7), (10, 10, 9)]
assert merge_weighted_intervals([(2, 6, 1), (3, 4, 2)]) == [(2, 6, 3)]
""",
    ),
    CodingTask(
        id="code_02_toposort_lex",
        entry_point="lex_toposort",
        prompt=(
            "Write a Python function `lex_toposort(nodes, edges)` where `nodes` is a list of strings "
            "and `edges` is a list of `(u, v)` meaning `u` must come before `v`. Return the "
            "lexicographically smallest valid topological ordering as a list of strings, or raise "
            "`ValueError` if the graph contains a cycle. Output ONLY valid Python code in a single "
            "```python``` block."
        ),
        test_code="""
assert lex_toposort(["c", "a", "b"], [("b", "c")]) == ["a", "b", "c"]
assert lex_toposort(["d", "c", "b", "a"], [("d", "b"), ("c", "b"), ("b", "a")]) == ["c", "d", "b", "a"]
assert lex_toposort(["x", "y"], [("x", "y"), ("x", "y")]) == ["x", "y"]
try:
    lex_toposort(["a", "b"], [("a", "b"), ("b", "a")])
    raise AssertionError("expected ValueError on cycle")
except ValueError:
    pass
""",
    ),
    CodingTask(
        id="code_03_rle_nested_decode",
        entry_point="decode_expr",
        prompt=(
            "Write a Python function `decode_expr(s: str) -> str` that decodes nested run-length "
            "expressions like `'3[a2[c]]'` -> `'accaccacc'` and `'2[ab]3[cd]ef'` -> `'ababcdcdcdef'`. "
            "Counts can be multi-digit positive integers. Output ONLY valid Python code in a single "
            "```python``` block."
        ),
        test_code="""
assert decode_expr("3[a]2[bc]") == "aaabcbc"
assert decode_expr("3[a2[c]]") == "accaccacc"
assert decode_expr("2[ab]3[cd]ef") == "ababcdcdcdef"
assert decode_expr("10[x]") == "xxxxxxxxxx"
assert decode_expr("plain") == "plain"
""",
    ),
    CodingTask(
        id="code_04_sliding_window_max",
        entry_point="sliding_max",
        prompt=(
            "Write an O(n) Python function `sliding_max(nums: list[int], k: int) -> list[int]` "
            "returning the maximum of every contiguous subarray of length `k` (return `[]` if "
            "`not nums` or `k <= 0` or `k > len(nums)`). Output ONLY valid Python code in a single "
            "```python``` block."
        ),
        test_code="""
assert sliding_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert sliding_max([4, 2], 2) == [4]
assert sliding_max([4, 2], 3) == []
assert sliding_max([], 1) == []
assert sliding_max(list(range(2000)), 50) == list(range(49, 2000))
""",
    ),
    CodingTask(
        id="code_05_eval_rpn_strict",
        entry_point="eval_rpn",
        prompt=(
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish "
            "Notation with operators `+`, `-`, `*`, `/` where `/` truncates toward zero (like C/Python "
            "`int(a / b)`). Raise `ValueError` on malformed expressions or division by zero. "
            "Output ONLY valid Python code in a single ```python``` block."
        ),
        test_code="""
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
assert eval_rpn(["-7", "2", "/"]) == -3
for bad in ([], ["1", "+"], ["1", "2"], ["4", "0", "/"]):
    try:
        eval_rpn(bad)
        raise AssertionError(f"should fail on {bad}")
    except ValueError:
        pass
""",
    ),
    CodingTask(
        id="code_06_lru_cache",
        entry_point="LRUCache",
        prompt=(
            "Write a Python class `LRUCache(capacity: int)` with O(1) `get(key: int) -> int` "
            "(returns -1 if absent) and `put(key: int, value: int) -> None`. Evict the least "
            "recently used key when exceeding `capacity`. Handle `capacity == 0` gracefully. "
            "Output ONLY valid Python code in a single ```python``` block."
        ),
        test_code="""
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1
assert c.get(3) == 30
assert c.get(4) == 40
c.put(3, 33)
c.put(5, 50)
assert c.get(4) == -1
assert c.get(3) == 33
z = LRUCache(0)
z.put(1, 1)
assert z.get(1) == -1
""",
    ),
    CodingTask(
        id="code_07_fix_bug_semver",
        entry_point="sort_semver",
        prompt=(
            "Fix the logic bug below and implement `sort_semver(versions: list[str]) -> list[str]` "
            "that sorts semantic versions of the form `MAJOR.MINOR.PATCH` or "
            "`MAJOR.MINOR.PATCH-PRERELEASE` according to SemVer 2.0.0: numeric compare on "
            "MAJOR/MINOR/PATCH; a version without prerelease has HIGHER precedence than one with "
            "prerelease (e.g. `1.0.0-alpha < 1.0.0`); dot-separated prerelease identifiers compare "
            "numerically if both are digits, else lexicographically, and numeric < non-numeric, "
            "shorter prefix < longer. Output ONLY valid Python code in a single ```python``` block."
        ),
        test_code="""
inp = ["1.0.0", "1.0.0-beta.11", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-alpha.beta", "0.10.0", "0.2.0"]
exp = ["0.2.0", "0.10.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0"]
assert sort_semver(inp) == exp
""",
    ),
    CodingTask(
        id="code_08_speculative_accept",
        entry_point="simulate_greedy_verify",
        prompt=(
            "Write a Python function `simulate_greedy_verify(draft_tokens: list[int], "
            "target_argmax: list[int]) -> list[int]` modeling lossless greedy speculative decoding. "
            "`draft_tokens` has length K (proposed tokens d_0..d_{K-1}), and `target_argmax` has "
            "length K+1 where `target_argmax[i]` is the target model's greedy next token at step i "
            "(for i=0..K-1 verifying d_i, and i=K the bonus token if all K drafts match). Return the "
            "exact list of committed tokens for this round (between 1 and K+1 tokens). Output ONLY "
            "valid Python code in a single ```python``` block."
        ),
        test_code="""
assert simulate_greedy_verify([10, 20, 30], [10, 20, 30, 40]) == [10, 20, 30, 40]
assert simulate_greedy_verify([10, 20, 30], [10, 99, 30, 40]) == [10, 99]
assert simulate_greedy_verify([10, 20, 30], [77, 20, 30, 40]) == [77]
assert simulate_greedy_verify([], [5]) == [5]
""",
    ),
]


MATH_TASKS: list[MathTask] = [
    MathTask(
        id="math_01_diophantine",
        prompt=(
            "How many ordered pairs of positive integers (a, b) satisfy 1/a + 1/b = 1/12? "
            "End your response with `FINAL_ANSWER: <integer>`."
        ),
        expected="15",
    ),
    MathTask(
        id="math_02_modular",
        prompt=(
            "Compute the remainder when 7^2026 is divided by 100. "
            "End your response with `FINAL_ANSWER: <integer>`."
        ),
        expected="49",
    ),
    MathTask(
        id="math_03_combinatorics",
        prompt=(
            "How many ways are there to arrange the letters of the word 'BANANA' such that "
            "no two 'A's are adjacent? End your response with `FINAL_ANSWER: <integer>`."
        ),
        expected="12",
    ),
    MathTask(
        id="math_04_roofline_calc",
        prompt=(
            "A model transfers 5.26 GB of active weights per single-token decode step on a GPU "
            "with 410 GB/s bandwidth. Suppose speculative decoding has an average acceptance length "
            "of 4.8 tokens per round, and each verify+draft round takes 40 milliseconds. What is "
            "the achieved decode throughput in tokens per second? Give the exact integer answer. "
            "End your response with `FINAL_ANSWER: <integer>`."
        ),
        expected="120",
    ),
    MathTask(
        id="math_05_probability",
        prompt=(
            "A fair six-sided die is rolled repeatedly until a 6 appears. What is the expected "
            "number of rolls, given that all rolls before the first 6 are even? Express as a "
            "simplified fraction a/b (e.g. 3/2). End your response with `FINAL_ANSWER: <a/b>`."
        ),
        expected="3/2",
    ),
    MathTask(
        id="math_06_recurrence",
        prompt=(
            "A sequence satisfies a_0 = 1, a_1 = 2, and a_n = 3*a_{n-1} - 2*a_{n-2} for n >= 2. "
            "Compute a_10. End your response with `FINAL_ANSWER: <integer>`."
        ),
        expected="1024",
    ),
]


STRUCTURED_TASKS: list[StructuredTask] = [
    StructuredTask(
        id="struct_01_tool_call_json",
        prompt=(
            "You have two tools: `read_file(path: str, start_line: int, end_line: int)` and "
            "`run_pytest(target: str, keyword: str)`. Output ONLY a raw JSON object (no markdown "
            "fences, no extra text) with top-level key `calls` containing a list of exactly 2 tool "
            "calls: first read `/app/kernel.py` lines 10 to 80, then run pytest on `tests/test_k.py` "
            "with keyword `parity`. Each item must have keys `name` and `arguments`."
        ),
        check_kind="json_tool_plan",
        spec={
            "expected_calls": [
                {"name": "read_file", "arguments": {"path": "/app/kernel.py", "start_line": 10, "end_line": 80}},
                {"name": "run_pytest", "arguments": {"target": "tests/test_k.py", "keyword": "parity"}},
            ]
        },
    ),
    StructuredTask(
        id="struct_02_schema_constraints",
        prompt=(
            "Output ONLY a valid JSON object (no markdown fences) with exactly these 4 keys: "
            "`model` (string equal to 'Inkling-2-Mini'), `target_tps` (integer >= 100), "
            "`gates` (array of exactly 3 distinct lowercase strings), and `lossless` (boolean true)."
        ),
        check_kind="json_schema_constraints",
        spec={"keys": ["model", "target_tps", "gates", "lossless"]},
    ),
    StructuredTask(
        id="struct_03_patch_plan_json",
        prompt=(
            "Given three kernel measurements: `head_f32` = 3.9 ms, `moe_qmv` = 16.4 ms, "
            "`attn_proj` = 12.1 ms. Output ONLY a JSON object with keys `ranked` (list of the 3 "
            "names sorted slowest-to-fastest) and `total_ms` (float rounded to 1 decimal place)."
        ),
        check_kind="exact_keys",
        spec={"expected": {"ranked": ["moe_qmv", "attn_proj", "head_f32"], "total_ms": 32.4}},
    ),
    StructuredTask(
        id="struct_04_constraint_list",
        prompt=(
            "Output ONLY a JSON array of 5 objects representing HTTP status codes 200, 201, 400, "
            "404, 503 in strictly ascending order of `code`. Each object must have exactly keys "
            "`code` (int) and `is_error` (bool: true iff code >= 400)."
        ),
        check_kind="exact_keys",
        spec={
            "expected": [
                {"code": 200, "is_error": False},
                {"code": 201, "is_error": False},
                {"code": 400, "is_error": True},
                {"code": 404, "is_error": True},
                {"code": 503, "is_error": True},
            ]
        },
    ),
]


def _make_long_needle_prompt(num_blocks: int, needles: dict[int, str], question: str) -> str:
    """Build a >2,500–4,500 token log document crossing Inkling's sliding_window=1024 boundary."""
    lines = ["Below is a chronological archive of cluster build logs. Read carefully.\n"]
    for idx in range(num_blocks):
        if idx in needles:
            lines.append(f"[BLOCK {idx:03d}] {needles[idx]}")
        else:
            lines.append(
                f"[BLOCK {idx:03d}] shard=node-{idx % 16:02d} region=eu-west-{(idx % 3) + 1} "
                f"status=OK queue_depth={(idx * 7) % 19} batch_ms={18.2 + (idx % 11) * 0.3:.1f} "
                f"checksum=a{(idx * 9973) % 100000:05d} note=routine_heartbeat_verified_clean"
            )
    lines.append("\n" + question)
    return "\n".join(lines)


LONG_CONTEXT_TASKS: list[LongContextTask] = [
    LongContextTask(
        id="long_01_early_needle_past_swa",
        prompt=_make_long_needle_prompt(
            num_blocks=95,
            needles={
                4: "CRITICAL_OVERRIDE: The production canary token for cluster-omega is `QUARTZ-7419-DELTA`.",
                88: "INFO: Routine rotation scheduled for cluster-beta token `AMBER-0001-NULL`.",
            },
            question=(
                "What is the exact production canary token for `cluster-omega`? "
                "Output ONLY the token string."
            ),
        ),
        expected_substrings=("QUARTZ-7419-DELTA",),
    ),
    LongContextTask(
        id="long_02_multi_needle_synthesis",
        prompt=_make_long_needle_prompt(
            num_blocks=110,
            needles={
                8: "CONFIG_ALPHA: `max_draft_override = 6` on rack `R-14`.",
                54: "CONFIG_BETA: `target_quant_bits = 8` on rack `R-14`.",
                99: "CONFIG_GAMMA: `prefix_rung_step = 2048` on rack `R-14`.",
            },
            question=(
                "List the three configuration values for rack `R-14` in the exact format "
                "`max_draft_override=<v1>, target_quant_bits=<v2>, prefix_rung_step=<v3>`."
            ),
        ),
        expected_substrings=("max_draft_override=6", "target_quant_bits=8", "prefix_rung_step=2048"),
    ),
    LongContextTask(
        id="long_03_cross_code_lookup",
        prompt=(
            LONG_CODE_SHARED_PREFIX
            + "\nLook up the exact default `max_error_rate` in `aggregate_worker_03` and the "
            "formula used in `BatchMetric_09.accept_ratio()`. State both concisely."
        ),
        expected_substrings=("0.05", "accepted_tokens", "verify_passes"),
    ),
    LongContextTask(
        id="long_04_early_late_arithmetic",
        prompt=_make_long_needle_prompt(
            num_blocks=105,
            needles={
                3: "LEDGER_OPEN: vault_balance_eur = 14820",
                52: "LEDGER_DELTA: transfer_in_eur = 3195",
                101: "LEDGER_FEE: maintenance_fee_eur = 415",
            },
            question=(
                "Compute `vault_balance_eur + transfer_in_eur - maintenance_fee_eur` from the "
                "ledger entries above. End with `FINAL_ANSWER: <integer>`."
            ),
        ),
        expected_substrings=("17600",),
    ),
]
