// Ground truth for the visualization. Every number carries its provenance:
//   measured  — a recorded benchmark or quality result (source cited)
//   derived   — computed from tensor shapes or kernel source by a stated formula
//   modelled  — an estimate from a simple model, never a measurement
//   request   — a figure from the brief that the repository does not record
//   unknown   — not recorded anywhere in the repository

export type Provenance = "measured" | "derived" | "modelled" | "request" | "unknown";

export interface Fact {
  v: number;
  kind: Provenance;
  src: string;
}

const m = (v: number, src: string): Fact => ({ v, kind: "measured", src });

// ───────────────────────────── Model shape (config.json + safetensors headers)
export const MODEL = {
  name: "Inkling-2-Mini",
  hidden: 2304,
  physicalLayers: 24,
  visits: 48,
  core: { start: 6, end: 17, passes: 3 }, // loop_config core_start 6, core_end 18 (exclusive), num_passes 3
  globalLayers: [5, 11, 17, 23], // not in local_layer_ids → full attention + DynamicShortConvolution
  slidingWindow: 1024,
  qHeads: 24,
  kvHeads: 8,
  headDim: 128,
  dRel: 16,
  sconvK: 4,
  experts: 128,
  topK: 8,
  inter: 1152,
  routeScale: 8.0,
  gateCap: 4.0, // mlp_gate_softcap
  upCap: 25.0, // mlp_up_softcap
  vocab: 201_024,
  vocabUnpadded: 200_058,
  logitCap: 30.0,
  // attention projection rows (safetensors: wq_du, gate_attn, wv_dv, wk_dv, wr_du, attn_sink_proj, wo_ud)
  attn: { q: 3072, gate: 3072, v: 1024, k: 1024, r: 384, sink: 24, oIn: 3072 },
  // 4 loop controllers × 589,824 bf16 weights on core passes 2 & 3 (24 visits)
  loopCtrlWeightsPerVisit: 4 * 589_824,
  loopCtrlVisits: 24,
} as const;

export const DRAFTER = {
  name: "DFlash 2",
  layers: 5,
  hidden: 2304,
  heads: 32,
  kvHeads: 8,
  headDim: 128,
  inter: 6912,
  window: 2048,
  fcWeights: 2304 * 9216, // fc.weight [2304, 9216]
  convProjWeights: 10 * 576 * 2304, // 10 × DFlashGroupedConv.kernel_projection [576, 2304]
  selectorWeights: 256 * 2304, // candidate_selector.hidden_projection [256, 2304]
} as const;

const DRAFTER_LAYER_DENSE =
  DRAFTER.hidden * (DRAFTER.heads * DRAFTER.headDim) * 2 +
  DRAFTER.hidden * DRAFTER.kvHeads * DRAFTER.headDim * 2 +
  3 * DRAFTER.hidden * DRAFTER.inter;
export const DRAFTER_DENSE_WEIGHTS = DRAFTER.layers * DRAFTER_LAYER_DENSE + DRAFTER.fcWeights;
export const DRAFTER_CONV_SELECTOR_WEIGHTS = DRAFTER.convProjWeights + DRAFTER.selectorWeights;
export const DRAFTER_BYTES_BF16 = (DRAFTER_DENSE_WEIGHTS + DRAFTER_CONV_SELECTOR_WEIGHTS) * 2; // 783,876,096 B
// install_turbo_drafter (MLX_DSPARK_DRAFTER_Q8=1): quantizes fc + layer q/k/v/o/gate/up/down to 8-bit gs64 (bf16 scales/biases = 1.0625 B/w)
export const DRAFTER_BYTES_Q8 = DRAFTER_DENSE_WEIGHTS * (1 + 4 / 64) + DRAFTER_CONV_SELECTOR_WEIGHTS * 2; // 429,428,736 B
export const DRAFTER_BYTES = DRAFTER_BYTES_BF16;
export const drafterBytes = (q8: boolean) => (q8 ? DRAFTER_BYTES_Q8 : DRAFTER_BYTES_BF16);

export const LOOP_CTRL_BYTES_PER_ROUND = MODEL.loopCtrlVisits * MODEL.loopCtrlWeightsPerVisit * 2; // 113,246,208 B

// Released expert formats (safetensors dtypes): layers 0–19 NVFP4, 20–23 MXFP8.
export interface ExpertFormat {
  id: "nvfp4" | "mxfp8";
  label: string;
  bits: 4 | 8;
  gs: 16 | 32;
  elem: string;
  scale: string;
  globalScale: boolean;
}
export const NVFP4: ExpertFormat = {
  id: "nvfp4",
  label: "NVFP4",
  bits: 4,
  gs: 16,
  elem: "FP4 E2M1",
  scale: "FP8 E4M3",
  globalScale: true,
};
export const MXFP8: ExpertFormat = {
  id: "mxfp8",
  label: "MXFP8",
  bits: 8,
  gs: 32,
  elem: "FP8 E4M3",
  scale: "FP8 E8M0",
  globalScale: false,
};

// Bytes for one projection of one expert: K×N weights + one 1-byte scale per group.
// Note: NVFP4 also stores one 4-byte fp32 global_scale per projection (12 B/expert, 6,144 B across 512 experts; ~0.0003%).
export function projBytes(fmt: ExpertFormat, k: number = MODEL.hidden, n: number = MODEL.inter): number {
  const w = k * n;
  return (w * fmt.bits) / 8 + w / fmt.gs;
}
// up + gate + down for one expert
export const expertBytes = (fmt: ExpertFormat) => 3 * projBytes(fmt);
// Exact packed+group-scale depth ratio: (0.5 + 1/16) / (1 + 1/32) = 0.5625 / 1.03125 = 6/11 (~0.5455)
export const NVFP4_MXFP8_RATIO = projBytes(NVFP4) / projBytes(MXFP8);

// inkling_kernels.fast_variant: k % ((32 / bits) * 2 * 32) == 0
export function tileGeometry(bits: 4 | 8, k: number, gs: number) {
  const fast = k % ((32 / bits) * 2 * 32) === 0;
  const packs = fast ? 2 : 1;
  const vpt = (32 / bits) * packs;
  const block = vpt * 32;
  return { fast, vpt, block, sstep: gs / vpt, slices: Math.ceil(k / block), tail: k % block };
}

// Exact run_tile<V> decomposition (inkling_kernels.py:198-239): never pads to an oversized V.
export function decomposePasses(count: number): number[] {
  const out: number[] = [];
  let rem = count;
  while (rem > 0) {
    const v = Math.min(4, rem);
    out.push(v);
    rem -= v;
  }
  return out;
}

// ───────────────────────────── L2 scratch layout (bridge.cpp ScratchOff)
export const SCRATCH = {
  EIDS: 0,
  SRC: 512,
  ORDER: 1024,
  WTS: 1536,
  RUNS: 2048,
  COUNT: 3584,
  DATA: 4096,
  TOTAL: 1_478_656,
  commentLabel: "~722 KB", // bridge.cpp comment for rows ≤ 8 (actual extent at R=8 is 741,376 B = 724 KiB)
} as const;

export function scratchLayout(rows: number) {
  const routes = rows * 8;
  const blk = Math.ceil((routes * 1152 * 2) / 256) * 256;
  const up = SCRATCH.DATA;
  const gate = up + blk;
  const hid = gate + blk;
  const down = hid + blk;
  const downBytes = routes * 2304 * 2;
  return { routes, blk, up, gate, hid, down, downBytes, end: down + downBytes };
}

export type DispatchId = "route" | "up" | "gate" | "swiglu" | "down" | "combine";
export type ScratchSubId = "EIDS" | "SRC" | "ORDER" | "WTS" | "RUNS" | "COUNT" | "UP" | "GATE" | "HID" | "DOWN";

export interface MegaDispatchMeta {
  readonly id: DispatchId;
  readonly kernel: string;
  readonly grid: string;
  readonly step: number;
  readonly col: number;
  readonly reads: readonly ScratchSubId[];
  readonly writes: readonly ScratchSubId[];
  readonly ins: readonly string[];
  readonly outs: readonly string[];
  readonly note?: string;
}

// MegaMoESConvOp::eval_gpu (bridge.cpp & shaders_turbo.py) — 6 dispatches in 5 barrier-separated steps.
// Single source of truth consumed by scratch.ts & telemetry.
export const MEGA_DISPATCHES: readonly MegaDispatchMeta[] = [
  {
    id: "route",
    kernel: "turbo_route_{R}",
    grid: "1 TG × R·128 thr (R ≤ 8) / R·64 thr (R > 8)",
    step: 0,
    col: 0,
    reads: [],
    writes: ["EIDS", "SRC", "ORDER", "WTS", "RUNS", "COUNT"],
    ins: ["logits", "bias", "mask"],
    outs: [],
  },
  {
    id: "up",
    kernel: "turbo_proj_{bits}_1152 → UP",
    grid: "(1, 144, slots) × (32, 2, 1)",
    step: 1,
    col: 1,
    reads: ["SRC", "RUNS", "COUNT"],
    writes: ["UP"],
    ins: ["x", "w", "identity"],
    outs: [],
    note: "EIDS bound at buffer 4 but unused (reads runs[3·u]); no barrier before gate",
  },
  {
    id: "gate",
    kernel: "turbo_proj_{bits}_1152 → GATE",
    grid: "(1, 144, slots) × (32, 2, 1)",
    step: 1,
    col: 1,
    reads: ["SRC", "RUNS", "COUNT"],
    writes: ["GATE"],
    ins: ["x", "w", "identity"],
    outs: [],
    note: "Disjoint write slab GATE allows barrier-free submission after UP",
  },
  {
    id: "swiglu",
    kernel: "turbo_softcapped_swiglu",
    grid: "routes·1,152 thr / TG 256",
    step: 2,
    col: 2,
    reads: ["UP", "GATE", "COUNT"],
    writes: ["HID"],
    ins: [],
    outs: [],
  },
  {
    id: "down",
    kernel: "turbo_proj_{bits}_2304 → DOWN",
    grid: "(1, 288, slots) × (32, 2, 1)",
    step: 3,
    col: 3,
    reads: ["HID", "ORDER", "RUNS", "COUNT"],
    writes: ["DOWN"],
    ins: ["w", "identity"],
    outs: [],
    note: "Reads HID [routes × 1,152 bf16]; EIDS bound but unused",
  },
  {
    id: "combine",
    kernel: "turbo_combine_sconv_{chain|tree}",
    grid: "(72, 1, 1) × (32, R, 1)",
    step: 4,
    col: 4,
    reads: ["DOWN", "WTS"],
    writes: [],
    ins: ["mask", "res", "conv_state", "conv_weight", "conv_idx"],
    outs: ["hidden", "conv_win"],
    note: "Writes both out[0] hidden [1,R,2304] and out[1] conv_win [1,3+R,2304] fp32; followed by trailing enc.barrier()",
  },
] as const;

// Measured per-visit MoE dispatch counts (inkling_kernels.py:15-16 & bridge.cpp)
export const DISPATCH_COUNTS = {
  stockSingle: 16,
  stockVerify: 22,
  fused: 8,
  turbo: 6,
  turboSteps: 5,
  src: "inkling_kernels.py:15-16 & bridge.cpp",
} as const;

// ───────────────────────────── Measured routing coherence (Exp 13, R = 8)
export const WORKLOADS = {
  chat1: { label: "Single chat", u8: m(25.3125, "Exp 13 · publication.lock.json") },
  chat2: { label: "Two chats", u8: m(28.104166666666668, "Exp 13 · publication.lock.json") },
  chatcode: { label: "Chat + code", u8: m(31.854166666666668, "Exp 13 · publication.lock.json") },
} as const;
export type WorkloadId = keyof typeof WORKLOADS;

// Effective expert pool P such that E[u](8) = P·(1 - (1 - 8/P)^8) matches Exp 13 measured u8.
const _poolCache = new Map<number, number>();
export function solvePool(u8: number): number {
  const hit = _poolCache.get(u8);
  if (hit !== undefined) return hit;
  let lo = 8.0001;
  let hi = 128;
  for (let i = 0; i < 80; i++) {
    const p = (lo + hi) / 2;
    const u = p * (1 - Math.pow(1 - 8 / p, 8));
    if (u < u8) lo = p;
    else hi = p;
  }
  const p = (lo + hi) / 2;
  _poolCache.set(u8, p);
  return p;
}

// Empirical D-Cut survival at T = 0, R = 8 (dcut_telemetry_0325.json, Experiment 11)
export const DCUT_EMPIRICAL = {
  off: { activeRows: 8.0, src: "no D-Cut pruning" },
  "0.20": { activeRows: 6.52, src: "dcut_telemetry_0325.json (Exp 11, τ = 0.20)" },
  "0.25": { activeRows: 5.97, src: "dcut_telemetry_0325.json (Exp 11, τ = 0.25)" },
} as const;

// ───────────────────────────── Measured throughput anchors
export interface Anchor {
  tps: Fact;
  roundMs: Fact;
  tokensPerRound: Fact;
  note?: string;
}

export const HW = {
  name: "Apple M3 Max",
  rooflineGBs: m(329.1, "Part I Fig. 4 (measured roofline)"),
};

// Part I Fig. 4: width-8 verify breakdown (pre-Turbo), plus the separate drafter.
export const BREAKDOWN_PRE_TURBO = {
  moe: 21.47,
  attn: 7.54,
  glue: 9.49,
  head: 2.75,
  draft: 4.41,
  moeBytesGB: 7.05,
  src: "Part I Fig. 4 (width 8, pre-Turbo)",
};

// ───────────────────────────── Scene 3 (Exp 10 unified_m3max.json & Exp log II p.6)
export const ATTN_SPOTLIGHT = {
  prompt: "Looped transformers de",
  trueNext: "couple", // ground-truth continuation; test measures fidelity to the BF16 model, not ground truth
  topCandidates: ["compose", "coding"] as const,
  k8Pos4KlRatio: 14.93, // 0.067471 / 0.004520 at spotlight pos 4
  k8MeanKlRatio: 1.86, // 0.0058916 / 0.0031690 across all 127 passage positions
  qvgo8KlBound: 0.00242, // measured kl_mean = 0.0024175 (M=4)
  qvgo8RelPplBound: 0.262, // measured rel_ppl_delta = +0.2616% (M=1)
} as const;

export const ATTN_PRECISION_RESULTS = {
  bf16: { compose: m(22.1277, "Exp log II p.6 · unified_m3max.json"), coding: m(11.7938, "Exp log II p.6 · unified_m3max.json"), gate: "pass" },
  head8: { compose: m(21.6258, "unified_m3max.json (Exp 10 · cand_b_head8)"), coding: m(12.5681, "unified_m3max.json (Exp 10 · cand_b_head8)"), gate: "pass" },
  qvgo8: { compose: m(21.3245, "Exp log II p.6 · unified_m3max.json"), coding: m(13.2128, "Exp log II p.6 · unified_m3max.json"), gate: "pass" },
  k8: { compose: m(16.9401, "unified_m3max.json (Exp 10 · cand_c_plus_kproj8)"), coding: m(15.5366, "unified_m3max.json (Exp 10 · cand_c_plus_kproj8)"), gate: "fail" },
  broad8: { compose: m(12.6701, "Exp log II p.6 · unified_m3max.json"), coding: m(15.0745, "Exp log II p.6 · unified_m3max.json"), gate: "fail" },
} as const;

// ───────────────────────────── Scene 2 (Exp 05)
export const EXP05 = {
  chatControl: m(43.79, "Exp 05 AC run · publication.lock.json"),
  chatShared: m(47.33, "Exp 05 AC run · publication.lock.json"),
  sharedRange: [8.1, 14.8] as readonly [number, number],
  splitSimdRange: [3.9, 8.8] as readonly [number, number],
  joinedFullRange: [-0.3, 2.0] as readonly [number, number], // AC full verifier: chat 43.65 vs 43.79, short code 43.41 vs 42.57, cold glass 41.24 vs 40.73
  sharedSlower: "+8.1% to +14.8%",
  splitSimdSlower: "+3.9% to +8.8%",
  joinedFullDelta: "−0.3% to +2.0%",
  joinedIsolatedBefore: m(14.26, "docs/reports/why-inkling-mlx-throughput-improved-thread.md"),
  joinedIsolatedAfter: m(13.97, "docs/reports/why-inkling-mlx-throughput-improved-thread.md"),
  joinedIsolatedPct: -2.03,
  joinedChat: m(43.65, "same report"),
};

// ───────────────────────────── Exp 03 slots
export const EXP03 = {
  before: m(42.48, "Exp log I p.4 (installed MLX → 32-slot)"),
  grid64: m(41.99, "fixed_grid_m3max_confirm.json (64-slot → 32-slot)"),
  after: m(41.55, "Exp log I p.4 (32-slot compact_fixed)"),
};

// ───────────────────────────── Exp 12
export const EXP12 = {
  mxfp8: {
    ms: m(35.7418, "exp12a-nvfp4/summary.json"),
    tokens: m(3.8935, "exp12a-nvfp4/summary.json"),
    tps: m(108.935, "exp12a-nvfp4/summary.json"),
    ppl: m(0.262, "Exp 12 (M=1; M=4/8 stayed ≤ 0.27%)"),
  },
  nvfp4: {
    ms: m(34.5302, "exp12a-nvfp4/summary.json"),
    tokens: m(3.531, "exp12a-nvfp4/summary.json"),
    tps: m(102.259, "exp12a-nvfp4/summary.json"),
    ppl: m(0.532, "Exp 12 (M=1; M=4/8 passed at +0.272% / +0.199%)"),
  },
  pplPpDelta: 0.27, // +0.270 percentage points (+0.262% → +0.532% at M=1)
  tasksBefore: 22,
  tasksAfter: 21,
  taskTotal: 22,
  failedTask: "code_07_fix_bug_semver (SyntaxError)",
  ramSavedGB: m(1.911, "Exp 12"),
  pplGate: 0.5,
};

// ───────────────────────────── Exp 15 shortlist
export const SHORTLIST = {
  codeTop16: {
    old65536: m(83.46, "Exp 15"),
    old49152: m(70.2, "Exp 15"),
    freq49152: m(88.72, "Exp 15"),
  },
  speedGain: m(1.74, "Exp 15 (+1.37% to +2.11%)"),
  greedyDiffered: "9 of 24",
  greedyNote:
    "9 of 24 greedy outputs differed (7 within 1 bf16 ULP = 0.125, 2 Uncensored cases [Memo, TCP] beyond; formal F3 gate NOT MET; matched full 200k head on 7/9 splits)",
  promptRows: 2048,
};

export const fmtInt = (n: number) => Math.round(n).toLocaleString("en-US");
export function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}
