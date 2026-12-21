import type { Anchor, Fact } from "./facts";
import type { AttnPrec, Config, L2023, Shortlist, Tier } from "./profiles";

export type { AttnPrec, Config, Dcut, L2023, Shortlist, Tier } from "./profiles";
export { SCENE_ORDER, type SceneId } from "../scenes/manifest";

export type PresetId = "stock" | "fused" | "dflash2" | "turbo-v1" | "turbo-v2" | "turbo-v3" | "exp12-mxfp8" | "exp12";

export interface QualityBreakdown {
  numerical: string;
  perplexity: string;
  tasks: string;
  greedy: string;
  verdict: "Pass" | "Fail" | "Caveat";
}

export interface Preset {
  id: PresetId;
  label: string;
  short: string;
  tier: Tier;
  drafter: boolean;
  session: string;
  promptScope: string;
  config: Config;
  anchor: Anchor;
  /** milestone figure for the list when it comes from another session than the anchor */
  headline?: number;
  rejected?: boolean;
  quality: QualityBreakdown;
  notes: string[];
}

const m = (v: number, src: string): Fact => ({ v, kind: "measured", src });
const d = (v: number, src: string): Fact => ({ v, kind: "derived", src });

// Default single-stream benchmark workload is "chat1" (1 user × 8 rows, Exp 13 u8 = 25.31)
const base: Config = { R: 8, workload: "chat1", dcut: "off", attn: "bf16", shortlist: "200058", l2023: "mxfp8" };

export const PRESETS: Record<PresetId, Preset> = {
  stock: {
    id: "stock",
    label: "Stock MLX",
    short: "Stock",
    tier: "stock",
    drafter: false,
    session: "27 Nov · Part I",
    promptScope: "long_code 4,528 tok",
    config: { ...base, R: 1 },
    anchor: {
      tps: m(30.2, "Part I Table 1"),
      roundMs: m(33.13, "Part I Fig. 2 (ms per token)"),
      tokensPerRound: d(1, "no drafter: one token per step"),
    },
    quality: {
      numerical: "Reference (fp32 head, bf16 attn)",
      perplexity: "Reference",
      tasks: "Reference",
      greedy: "Reference",
      verdict: "Pass",
    },
    notes: [
      "Stock mlx-vlm keeps a 1.85 GB fp32 head and issues ~7,000 launches per step (Part II Fig. 1); 16 MoE launches at R = 1, ~22 at verify width.",
    ],
  },
  fused: {
    id: "fused",
    label: "Fused Metal",
    short: "Fused",
    tier: "fused",
    drafter: false,
    session: "27 Nov · Part I",
    promptScope: "long_code 4,528 tok",
    config: { ...base, R: 1 },
    anchor: {
      tps: m(46.94, "Part I Table 1"),
      roundMs: m(21.32, "Part I Fig. 2 (ms per token)"),
      tokensPerRound: d(1, "no drafter: one token per step"),
    },
    quality: {
      numerical: "Bit-exact weights (926 MB bf16 head)",
      perplexity: "Reference",
      tasks: "Reference",
      greedy: "Reference",
      verdict: "Pass",
    },
    notes: ["Combined Metal programs (8 MoE launches per layer visit, inkling_kernels.py:15), same weights, no drafter."],
  },
  dflash2: {
    id: "dflash2",
    label: "DFlash 2",
    short: "DFlash 2",
    tier: "fused",
    drafter: true,
    session: "25 Nov · Exp log I",
    promptScope: "long_code 4,528 tok",
    config: { ...base },
    anchor: {
      tps: m(96.58, "25 Nov · turbo_final_bench.json"),
      roundMs: m(46.13, "25 Nov · turbo_final_bench.json"),
      tokensPerRound: m(
        4.433,
        "25 Nov · turbo_final_bench.json (mean of 4 t0.base.*.accept fields: short_code 3.938, long_code 5.224, math_reasoning 5.447, chat_prose 3.122)",
      ),
    },
    quality: {
      numerical: "Separate 8-bit drafter head (521 MB)",
      perplexity: "Target unchanged (BF16)",
      tasks: "20 / 22 (before Cand C)",
      greedy: "Target-verified exact",
      verdict: "Pass",
    },
    notes: [
      "25 Nov run (turbo_final_bench.json): 96.58 tok/s, 46.13 ms/round, 4.433 mean accepted tokens; 27 Nov paired session (unified_m3max.json) measured 96.52 tok/s / 45.92 ms.",
    ],
  },
  "turbo-v1": {
    id: "turbo-v1",
    label: "Turbo v1 · qvgo8",
    short: "Turbo v1",
    tier: "turbo",
    drafter: true,
    session: "27 Nov · Part I (paired)",
    promptScope: "long_code 4,528 tok",
    config: { ...base, attn: "qvgo8" },
    anchor: {
      tps: m(105.98, "Part I · Candidate C (unified_m3max.json)"),
      roundMs: m(40.39, "publication.lock.json Cms0 · unified_m3max.json"),
      tokensPerRound: m(4.266, "unified_m3max.json arms.turbo_cand_c_qvgo8.t0.mean_accept (4.27)"),
    },
    quality: {
      numerical: "KL ≤ 0.00242 (M=4)",
      perplexity: "|rel ppl| ≤ 0.262% (M=1)",
      tasks: "22 / 22",
      greedy: "Cand C passed all gates",
      verdict: "Pass",
    },
    notes: ["Candidate C: shared 8-bit head (−521 MB) + Q/Gate/V/O 8-bit gs32, Keys BF16; 22/22 tasks."],
  },
  "turbo-v2": {
    id: "turbo-v2",
    label: "Turbo v2 · D-Cut",
    short: "Turbo v2",
    tier: "turbo",
    drafter: true,
    session: "29 Nov · Part II (paired w/ v3)",
    promptScope: "long_code 6,214 tok (vs 28 Nov 112.17 · 35.84 ms)",
    config: { ...base, attn: "qvgo8", dcut: "0.25" },
    anchor: {
      tps: m(107.84, "Part II · 29 Nov paired run (m3max_turbo3_final.json)"),
      roundMs: m(35.8, "Part II · 29 Nov paired run (m3max_turbo3_final.json)"),
      tokensPerRound: m(
        3.873,
        "29 Nov · mean of t0_summary.per_workload.*.turbo2_accept (3.657, 3.938, 5.020, 2.876; incl. first token)",
      ),
    },
    headline: 112.17,
    quality: {
      numerical: "Same qvgo8 + Q8 drafter",
      perplexity: "|rel ppl| ≤ 0.262%",
      tasks: "Passed Tier 4",
      greedy: "Exact lossless D-Cut at T = 0",
      verdict: "Pass",
    },
    notes: [
      "Milestone list shows the paired 29 Nov run (107.84 tok/s, 35.80 ms/rd, 3.873 tok/rd) matched directly against Turbo v3 (113.05 tok/s, +4.83%). Earlier 28 Nov single-session run (m3max_turbo2_final.json) recorded 112.17 tok/s in 35.84 ms/rd (4.024 tok/rd) before expanding long_code 4,528 → 6,214 tok.",
    ],
  },
  "turbo-v3": {
    id: "turbo-v3",
    label: "Turbo v3 · Shortlist",
    short: "Turbo v3",
    tier: "turbo",
    drafter: true,
    session: "29 Nov · Part II (paired w/ v2)",
    promptScope: "long_code 6,214 tok (expanded from 4,528)",
    config: { ...base, attn: "qvgo8", dcut: "0.20", shortlist: "65536" },
    anchor: {
      tps: m(113.05, "Part II · all-prompt mean (m3max_turbo3_final.json)"),
      roundMs: m(35.48, "publication.lock.json turbo3_ms_rd0"),
      tokensPerRound: m(
        4.015,
        "29 Nov · mean of t0_summary.per_workload.*.turbo3_accept (3.879, 3.938, 5.120, 3.122; incl. first token)",
      ),
    },
    quality: {
      numerical: "KL ≤ 0.00242, Q8 drafter",
      perplexity: "|rel ppl| ≤ 0.262%",
      tasks: "22 / 22 visible tasks",
      greedy: "Exact prefix on math/chat (256/256); greedy code diverged at pos 183 (short_code) & pos 127 (long_code) vs v2",
      verdict: "Pass",
    },
    notes: [
      "Paired 29 Nov run (long_code 6,214 tok, 4-prompt arithmetic mean = 113.05 tok/s; chat alone = 93.82 tok/s; short_code = 109.31 tok/s). Note Part II §greedy: 2/4 greedy code runs diverged vs v2 while visible answer quality scored 22/22.",
    ],
  },
  "exp12-mxfp8": {
    id: "exp12-mxfp8",
    label: "Exp 12 · MXFP8 ref",
    short: "Exp 12 (8b)",
    tier: "turbo",
    drafter: true,
    session: "1 Dec · Exp 12 paired control",
    promptScope: "Exp 12 eval suite (total tok / total s)",
    config: { ...base, attn: "qvgo8", dcut: "0.20", shortlist: "65536", l2023: "mxfp8" },
    anchor: {
      tps: m(108.935, "exp12a-nvfp4/summary.json"),
      roundMs: m(35.7418, "exp12a-nvfp4/summary.json"),
      tokensPerRound: m(3.8935, "exp12a-nvfp4/summary.json"),
    },
    quality: {
      numerical: "L20–23 experts kept at MXFP8 (8-bit gs32)",
      perplexity: "+0.262% at M=1 (passes 0.50% gate)",
      tasks: "22 / 22",
      greedy: "3.8935 accepted tokens / round",
      verdict: "Pass",
    },
    notes: [
      "Paired MXFP8 control arm for Exp 12 (computed as total tokens ÷ total decode seconds, distinct from 29 Nov Part II 4-prompt arithmetic mean).",
    ],
  },
  exp12: {
    id: "exp12",
    label: "Exp 12 · NVFP4 L20–23",
    short: "Exp 12",
    tier: "turbo",
    drafter: true,
    rejected: true,
    session: "1 Dec · Exp 12 paired vs MXFP8",
    promptScope: "Exp 12 eval suite (total tok / total s)",
    config: { ...base, attn: "qvgo8", dcut: "0.20", shortlist: "65536", l2023: "nvfp4" },
    anchor: {
      tps: m(102.259, "exp12a-nvfp4/summary.json"),
      roundMs: m(34.5302, "exp12a-nvfp4/summary.json"),
      tokensPerRound: m(3.531, "exp12a-nvfp4/summary.json"),
    },
    quality: {
      numerical: "L20–23 experts quantized to 4-bit",
      perplexity: "+0.532% at M=1 (breached 0.50% gate)",
      tasks: "21 / 22 (code_07 SyntaxError)",
      greedy: "Acceptance fell 3.89 → 3.53 (−9.3%)",
      verdict: "Fail",
    },
    notes: [
      "Rejected: faster rounds (35.74 → 34.53 ms, −3.4%) could not overcome −9.3% fewer accepted tokens (108.94 → 102.26 tok/s), plus perplexity +0.532% at M=1 and 21/22 tasks.",
    ],
  },
};

export const PRESET_ORDER: PresetId[] = [
  "stock",
  "fused",
  "dflash2",
  "turbo-v1",
  "turbo-v2",
  "turbo-v3",
  "exp12-mxfp8",
  "exp12",
];

export function configEquals(a: Config, b: Config): boolean {
  return (
    a.R === b.R &&
    a.workload === b.workload &&
    a.dcut === b.dcut &&
    a.attn === b.attn &&
    a.shortlist === b.shortlist &&
    a.l2023 === b.l2023
  );
}

/** Whether only l2023 changed relative to a paired Turbo v3 or Exp 12 preset */
export function isEmpiricallyPairedL2023Diff(a: Config, b: Config, presetId: PresetId): boolean {
  if (presetId !== "turbo-v3" && presetId !== "exp12" && presetId !== "exp12-mxfp8") return false;
  return (
    a.R === b.R &&
    a.workload === b.workload &&
    a.dcut === b.dcut &&
    a.attn === b.attn &&
    a.shortlist === b.shortlist &&
    a.l2023 !== b.l2023
  );
}

export function diffConfigKeys(a: Config, b: Config): (keyof Config)[] {
  const keys: (keyof Config)[] = ["R", "workload", "dcut", "attn", "shortlist", "l2023"];
  return keys.filter((k) => a[k] !== b[k]);
}

// The paired Part I comparison uses a different session from the sandbox preset.
export const PAIRED_27NOV_DFLASH2 = {
  session: "27 Nov · Part I (paired)",
  promptScope: "long_code 4,528 tok",
  tps: /* @__PURE__ */ m(96.52, "unified_m3max.json arms.fused_metal_dflash2.t0.mean_tps"),
  roundMs: /* @__PURE__ */ m(45.92, "unified_m3max.json arms.fused_metal_dflash2.t0.mean_ms_per_round"),
  tokensPerRound: /* @__PURE__ */ m(4.433, "unified_m3max.json arms.fused_metal_dflash2.t0.mean_accept"),
} as const;

export const EXP10_CAND_ARMS = {
  bf16: {
    label: "Cand A · BF16 + MegaMoE v3",
    short: "Cand A",
    session: "27 Nov · Part I (paired)",
    promptScope: "long_code 4,528 tok",
    tps: m(99.08, "27 Nov · unified_m3max.json (arms.turbo_cand_a_bf16.t0.mean_tps)"),
    roundMs: m(44.08, "27 Nov · unified_m3max.json (arms.turbo_cand_a_bf16.t0.mean_ms_per_round)"),
    tokensPerRound: m(4.354, "27 Nov · unified_m3max.json (arms.turbo_cand_a_bf16.t0.mean_accept)"),
    notes: [
      "Candidate A (unified_m3max.json): MegaMoESConvOp v3 (1 primitive, 32 slots) with BF16 attention and BF16 target lm_head + separate 521 MB Q8 draft head (99.08 tok/s, 44.08 ms/rd, 4.354 tok/rd).",
    ],
  },
  head8: {
    label: "Cand B · head8 + MegaMoE v3",
    short: "Cand B",
    session: "27 Nov · Part I (paired)",
    promptScope: "long_code 4,528 tok",
    tps: m(100.11, "27 Nov · unified_m3max.json (arms.turbo_cand_b_head8.t0.mean_tps)"),
    roundMs: m(43.11, "27 Nov · unified_m3max.json (arms.turbo_cand_b_head8.t0.mean_ms_per_round)"),
    tokensPerRound: m(4.306, "27 Nov · unified_m3max.json (arms.turbo_cand_b_head8.t0.mean_accept)"),
    notes: [
      "Candidate B (unified_m3max.json): MegaMoESConvOp v3 + shared 8-bit lm_head (−521 MB) with BF16 attention (100.11 tok/s, 43.11 ms/rd, 4.306 tok/rd).",
    ],
  },
} as const;

export function isKnownFailingConfig(attn: AttnPrec, l2023: L2023, shortlist: Shortlist): boolean {
  return attn === "k8" || attn === "broad8" || l2023 === "nvfp4" || shortlist === "49152";
}
