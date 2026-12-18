import {
  DCUT_EMPIRICAL,
  DISPATCH_COUNTS,
  EXP12,
  HW,
  LOOP_CTRL_BYTES_PER_ROUND,
  MODEL,
  MXFP8,
  NVFP4,
  WORKLOADS,
  decomposePasses,
  drafterBytes,
  expertBytes,
  scratchLayout,
  solvePool,
  type ExpertFormat,
  type Provenance,
  type WorkloadId,
} from "./facts";
import { EXP10_CAND_ARMS, PRESETS, configEquals, type AttnPrec, type Config, type L2023, type Preset, type PresetId, type Shortlist, type Tier } from "./presets";

/** Match exact Exp 10 recorded Candidate A (bf16) or Candidate B (head8) under turbo-v1. */
export function matchExp10CandArm(presetId: PresetId, cfg: Config, after: boolean): "bf16" | "head8" | null {
  if (
    presetId !== "turbo-v1" ||
    !after ||
    cfg.R !== 8 ||
    cfg.workload !== "chat1" ||
    cfg.dcut !== "off" ||
    cfg.shortlist !== "200058" ||
    cfg.l2023 !== "mxfp8"
  ) {
    return null;
  }
  return cfg.attn === "bf16" || cfg.attn === "head8" ? cfg.attn : null;
}
import { sampleRouting, type Routing } from "../scenes/routing";

function deepFreeze<T>(obj: T): T {
  if (obj && typeof obj === "object") {
    Object.freeze(obj);
    for (const v of Object.values(obj as Record<string, unknown>)) deepFreeze(v);
  }
  return obj;
}

/** Installed incoai/Inkling-2-Mini-DFlash2 checkpoint configuration (config.json & dflash_model.py:696-913). */
export const DFLASH2_SPEC = {
  blockSize: 8,
  maxCap: 7,
  isCausal: false,
  selectorTopK: 16,
  selectorRank: 256,
  softcap: 30.0,
  softcapMode: "after_correction",
} as const;

export const ROUTE_MAX_THREADS = 1024;
export const ROUTE_TOP_K = 8;
export const ROUTE_SCALE = 8;
export type RouterOp = "turbo_route" | "fused_route" | "_route_ops" | "_route";

/** Shared 3-tier MoE execution classification consumed across Pipeline, Expert Cube, and HUD. */
export interface MoeExecTierMeta {
  readonly label: string;
  readonly reusesDequant: boolean;
  readonly opName: string;
  readonly cubeActionLabel: string;
}

export const MOE_EXEC_TIER_META: Record<Tier, MoeExecTierMeta> = {
  turbo: {
    label: "Turbo MegaMoESConvOp v3",
    reusesDequant: true,
    opName: "MegaMoESConvOp v3 (run_tile<V≤4>)",
    cubeActionLabel: "Inspect SIMD Reuse in Expert Cube →",
  },
  fused: {
    label: "Fused Metal",
    reusesDequant: true,
    opName: "Fused Metal _run_kernel (run_tile<V≤4>)",
    cubeActionLabel: "Inspect Fused Run Reuse in Expert Cube →",
  },
  stock: {
    label: "Stock MLX",
    reusesDequant: false,
    opName: "Stock MLX SwitchMLP (mx.gather_qmm)",
    cubeActionLabel: "Inspect Stock Per-Route MoE in Expert Cube →",
  },
};

/** Target lm_head checkpoint specification (config.json & language.py:940-943). */
export const TARGET_HEAD_SPEC = {
  projectedRows: 201_024,
  vocabRows: 200_058,
  paddingRows: 966,
  softcap: 30.0,
} as const;

export function targetHeadEqHtml(mode: HeadMode): string {
  const tag = mode === "fp32" ? "fp32" : mode === "q8" ? "8b" : "bf16";
  return `30·tanh(hW<sub>${tag}</sub><sup>T</sup>/30)[:200,058]`;
}

export const Q8_BYTES_PER_ROW = MODEL.hidden * (1 + 8 / 64);
export const HEAD_Q8_BYTES = MODEL.vocab * Q8_BYTES_PER_ROW;
export const SHORTLIST_MAX_EXTRA_ROWS = 2048;
export const SHORTLIST_MAX_EXTRA_BYTES = SHORTLIST_MAX_EXTRA_ROWS * Q8_BYTES_PER_ROW;

export interface DraftHeadPlan {
  readonly mode: "none" | "bypassed" | "shortlist" | "full-q8";
  readonly shortlistActive: boolean;
  readonly shortlistRequestedButInactive: boolean;
  readonly projectedRows: number;
  readonly vocabRows: number;
  readonly readBytes: number;
  readonly residentCopyBytes: number;
  readonly shortlistMaterializedBytes: number;
  readonly maxExtraRows: number;
  readonly maxExtraBytes: number;
}

/** Single source of truth for per-round DFlash 2 draft_head projection rows & memory reads. */
export function resolveDraftHeadPlan(
  presetDrafter: boolean,
  drafterInvoked: boolean,
  effectiveTier: Tier,
  sharedHead: boolean,
  shortlist: Shortlist,
): DraftHeadPlan {
  if (!presetDrafter) {
    return {
      mode: "none",
      shortlistActive: false,
      shortlistRequestedButInactive: false,
      projectedRows: 0,
      vocabRows: 0,
      readBytes: 0,
      residentCopyBytes: 0,
      shortlistMaterializedBytes: 0,
      maxExtraRows: 0,
      maxExtraBytes: 0,
    };
  }
  const residentCopyBytes = sharedHead ? 0 : HEAD_Q8_BYTES;
  if (!drafterInvoked) {
    return {
      mode: "bypassed",
      shortlistActive: false,
      shortlistRequestedButInactive: false,
      projectedRows: 0,
      vocabRows: 0,
      readBytes: 0,
      residentCopyBytes,
      shortlistMaterializedBytes: 0,
      maxExtraRows: 0,
      maxExtraBytes: 0,
    };
  }
  if (effectiveTier === "turbo" && shortlist !== "200058") {
    const projectedRows = shortlist === "65536" ? 65_536 : 49_152;
    const readBytes = projectedRows * Q8_BYTES_PER_ROW;
    return {
      mode: "shortlist",
      shortlistActive: true,
      shortlistRequestedButInactive: false,
      projectedRows,
      vocabRows: projectedRows,
      readBytes,
      residentCopyBytes,
      shortlistMaterializedBytes: readBytes,
      maxExtraRows: SHORTLIST_MAX_EXTRA_ROWS,
      maxExtraBytes: SHORTLIST_MAX_EXTRA_BYTES,
    };
  }
  return {
    mode: "full-q8",
    shortlistActive: false,
    shortlistRequestedButInactive: effectiveTier !== "turbo" && shortlist !== "200058",
    projectedRows: MODEL.vocab,
    vocabRows: MODEL.vocabUnpadded,
    readBytes: HEAD_Q8_BYTES,
    residentCopyBytes,
    shortlistMaterializedBytes: 0,
    maxExtraRows: 0,
    maxExtraBytes: 0,
  };
}

/** Native router kernel dispatch threshold matching inkling_kernels.py:365-456 & 558 (`ROUTE_MAX_THREADS = 1024`). */
export function resolveRouterOp(tier: Tier, rows: number, experts = MODEL.experts): RouterOp {
  if (tier === "turbo") return "turbo_route";
  if (tier === "fused") return rows * experts <= ROUTE_MAX_THREADS ? "fused_route" : "_route_ops";
  return "_route";
}

export interface RoutePick {
  readonly expert: number;
  readonly score: number;
  readonly selectScore: number;
  readonly weight: number;
}

/**
 * Ground-truth Inkling-2 MoE routing math (language.py:62-92 & inkling_kernels.py:365-456):
 * 1) s = sigmoid(logits)
 * 2) select top-k by (s + e_score_correction_bias)
 * 3) normalize w_e = route_scale * s_e / (sum_{j in topk} s_j + eps) using unbiased scores s_e.
 */
export function routeTopK(
  logits: readonly number[],
  bias: readonly number[],
  k = ROUTE_TOP_K,
  routeScale = ROUTE_SCALE,
): RoutePick[] {
  const n = logits.length;
  const sigmoid = logits.map((z) => 1 / (1 + Math.exp(-z)));
  const ranked = Array.from({ length: n }, (_, e) => ({
    expert: e,
    score: sigmoid[e]!,
    selectScore: sigmoid[e]! + (bias[e] ?? 0),
  })).sort((a, b) => b.selectScore - a.selectScore || a.expert - b.expert);
  const top = ranked.slice(0, k);
  const sum = top.reduce((acc, item) => acc + item.score, 0) + 1e-20;
  return top.map((item) => ({
    ...item,
    weight: (item.score / sum) * routeScale,
  }));
}

export interface DraftGeometry {
  readonly verifyWidth: number;
  readonly drafterInvoked: boolean;
  readonly backboneBlock: number;
  readonly backboneMasks: number;
  readonly selectorDepth: number;
  readonly treeNodes: number;
  readonly wideTree: boolean;
}

export function draftGeometry(verifyWidth: number): DraftGeometry {
  const w = Math.max(1, Math.round(verifyWidth));
  const treeNodes = Math.max(0, w - 1);
  return {
    verifyWidth: w,
    drafterInvoked: w > 1,
    backboneBlock: DFLASH2_SPEC.blockSize,
    backboneMasks: DFLASH2_SPEC.maxCap,
    selectorDepth: Math.min(DFLASH2_SPEC.maxCap, treeNodes),
    treeNodes,
    wideTree: w > DFLASH2_SPEC.blockSize,
  };
}

// ───────────────────────────── Canonical Speculative Tree & D-Cut Rule (tree_sampling.py:230)
export interface TreeNode {
  readonly id: number;
  readonly parent: number;
  readonly depth: number;
  readonly condP: number;
  readonly token: string;
  /** Illustrative target model argmax next-token prediction when verifying this node (generate.py:1147). */
  readonly targetNext: string;
  readonly children: readonly number[];
}

export interface EvaluatedTreeNode extends TreeNode {
  readonly cumP: number;
  readonly activeInWidth: boolean;
  readonly rawOk: boolean;
  readonly keep: boolean;
  readonly reason: string;
}

export interface EmittedToken {
  readonly text: string;
  /** "draft-match" = proposed by drafter & matched target_next[parent]; "bonus" = +1 target token after last match; "target-next" = single R=1 decode token. */
  readonly kind: "draft-match" | "bonus" | "target-next";
  readonly nodeId: number | null;
  readonly fromNodeId: number;
}

export interface SpeculativeVerification {
  /** Tree rows walked by walk_masked starting at anchor 0: [0, ...acceptedDraftIds]. */
  readonly treePath: readonly number[];
  /** Draft row indices (> 0) that survived row_mask and matched target_next[parent]. */
  readonly acceptedDraftIds: readonly number[];
  /** Last surviving tree node visited; its target_next prediction becomes the +1 bonus token. */
  readonly bonusFromNodeId: number;
  /** Extra target-predicted token appended after acceptedDraftIds (never row 0 anchor). */
  readonly bonusToken: string;
  /** Target's illustrative argmax prediction target_next[r] for each executed row r (null when masked). */
  readonly targetPreds: readonly (string | null)[];
  /** New tokens committed this round: [matched drafts..., bonus]. Never includes row 0 prev anchor. */
  readonly emitted: readonly EmittedToken[];
}

// Valid illustrative T=0 draft tree: every parent's child probabilities sum strictly to <= 1.0!
// Row 0 ("def") is the previous-round anchor token (already emitted); targetNext models target argmax(v_logits[0]).
const RAW_TREE: Omit<TreeNode, "children">[] = [
  { id: 0, parent: -1, depth: 0, condP: 1.0, token: "def", targetNext: "forward" },
  { id: 1, parent: 0, depth: 1, condP: 0.62, token: "forward", targetNext: "(" },
  { id: 2, parent: 0, depth: 1, condP: 0.24, token: "step", targetNext: "(" },
  { id: 3, parent: 0, depth: 1, condP: 0.12, token: "run", targetNext: "(" },
  { id: 4, parent: 1, depth: 2, condP: 0.72, token: "(", targetNext: "self" },
  { id: 5, parent: 1, depth: 2, condP: 0.23, token: "_", targetNext: "fwd" }, // cumP = 0.62 * 0.23 = 0.1426 (< 0.20!)
  { id: 6, parent: 4, depth: 3, condP: 0.60, token: "self", targetNext: "," }, // cumP = 0.62 * 0.72 * 0.60 = 0.2678 (kept at 0.25!)
  { id: 7, parent: 4, depth: 3, condP: 0.34, token: "x", targetNext: "," }, // cumP = 0.62 * 0.72 * 0.34 = 0.1518 (< 0.20 & < 0.25!)
  { id: 8, parent: 2, depth: 2, condP: 0.85, token: "(", targetNext: "self" }, // cumP = 0.24 * 0.85 = 0.2040 (kept at 0.20, cut at 0.25!)
  { id: 9, parent: 6, depth: 4, condP: 0.78, token: ",", targetNext: "x" }, // cumP = 0.26784 * 0.78 = 0.2089 (kept at 0.20, cut at 0.25!)
  { id: 10, parent: 6, depth: 4, condP: 0.18, token: ")", targetNext: ":" },
  { id: 11, parent: 7, depth: 4, condP: 0.65, token: ",", targetNext: "y" },
  { id: 12, parent: 8, depth: 3, condP: 0.70, token: "self", targetNext: "," }, // cumP = 0.1428 (cut at 0.20!)
  { id: 13, parent: 2, depth: 2, condP: 0.10, token: "_", targetNext: "fn" },
  { id: 14, parent: 3, depth: 2, condP: 0.70, token: "(", targetNext: "self" },
  { id: 15, parent: 5, depth: 3, condP: 0.65, token: "fwd", targetNext: "(" },
];

export const CANONICAL_TREE: readonly TreeNode[] = deepFreeze(
  RAW_TREE.map((n) => ({
    ...n,
    children: RAW_TREE.filter((c) => c.parent === n.id).map((c) => c.id),
  })),
);

/** Mirrors mlx-dspark/src/mlx_dspark/tree_sampling.py:638 (walk_masked) & generate.py:1155-1158:
 *  Start at anchor row 0 (already emitted last round). At each node cur, read target_next[cur].
 *  Follow an unpruned child whose draft token equals target_next[cur]; when none matches, stop and
 *  emit [matched drafts..., bonus] where bonus = target_next[cur]. */
export function walkMaskedTree(
  tree: readonly TreeNode[],
  activeWidth: number,
  execRowMask: readonly boolean[],
  speculative: boolean,
): SpeculativeVerification {
  const targetPreds: (string | null)[] = [];
  for (let r = 0; r < activeWidth; r++) {
    targetPreds.push(execRowMask[r] ? (tree[r]?.targetNext ?? null) : null);
  }
  let cur = 0;
  const treePath: number[] = [0];
  while (speculative) {
    const want = tree[cur]!.targetNext;
    const nxt = tree[cur]!.children.find((c) => c < activeWidth && Boolean(execRowMask[c]) && tree[c]!.token === want);
    if (nxt === undefined) break;
    treePath.push(nxt);
    cur = nxt;
  }
  const acceptedDraftIds = treePath.slice(1);
  const bonusToken = tree[cur]!.targetNext;
  const emitted: EmittedToken[] = [
    ...acceptedDraftIds.map((nodeId, idx) => ({
      text: tree[nodeId]!.token,
      kind: "draft-match" as const,
      nodeId,
      fromNodeId: treePath[idx]!,
    })),
    {
      text: bonusToken,
      kind: speculative ? ("bonus" as const) : ("target-next" as const),
      nodeId: null,
      fromNodeId: cur,
    },
  ];
  return {
    treePath,
    acceptedDraftIds,
    bonusFromNodeId: cur,
    bonusToken,
    targetPreds,
    emitted,
  };
}

export function validateTreeProbabilities(tree: readonly TreeNode[] = CANONICAL_TREE): boolean {
  for (const parent of tree) {
    const childSum = parent.children.reduce((acc, cid) => acc + (tree[cid]?.condP ?? 0), 0);
    if (childSum > 1 + 1e-9) return false;
  }
  return tree.every((n) => n.condP >= 0 && n.condP <= 1);
}

export function parseDcutTau(dcut: string): number {
  if (dcut === "off") return 0;
  const v = Number(dcut);
  return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0;
}

/** Exact T=0 greedy D-Cut rule (tree_sampling.py:230): cumulative product cumP[r] >= tau, with i <= 1 unconditional, closed over ancestors. */
export function evalDcutTree(R: number, dcut: string): EvaluatedTreeNode[] {
  const tau = parseDcutTau(dcut);
  const cumP: number[] = [];
  const rawOk: boolean[] = [];
  const keep: boolean[] = [];
  const reasons: string[] = [];

  for (let i = 0; i < CANONICAL_TREE.length; i++) {
    const n = CANONICAL_TREE[i]!;
    const active = i < R;
    const cp = n.parent < 0 ? 1 : cumP[n.parent]! * n.condP;
    cumP.push(cp);
    const rOk = i <= 1 || cp >= tau;
    rawOk.push(rOk);
    const pKeep = n.parent < 0 ? true : keep[n.parent]!;
    const k = active && rOk && pKeep;
    keep.push(k);

    if (!active) reasons.push(`row ${i} ≥ R=${R}`);
    else if (i <= 1) reasons.push(`kept: row ${i} ≤ 1 unconditional`);
    else if (tau <= 0) reasons.push("kept: D-Cut off");
    else if (!rOk) reasons.push(`cut: ∏p=${cp.toFixed(3)} < τ=${tau.toFixed(2)}`);
    else if (!pKeep) reasons.push(`cut: ancestor #${n.parent} pruned`);
    else reasons.push(`kept: ∏p=${cp.toFixed(3)} ≥ τ=${tau.toFixed(2)}`);
  }

  return CANONICAL_TREE.map((n, i) => ({
    ...n,
    cumP: cumP[i]!,
    activeInWidth: i < R,
    rawOk: rawOk[i]!,
    keep: keep[i]!,
    reason: reasons[i]!,
  }));
}

// ───────────────────────────── Attention Projections & _build_qrsg_pack Resolver
export type AttnProjId = "q" | "gate" | "v" | "k" | "r" | "sink" | "o";
export const ATTN_PROJ_ORDER: readonly AttnProjId[] = ["q", "gate", "v", "k", "r", "sink", "o"];

export interface AttnProjSpec {
  readonly id: AttnProjId;
  readonly label: string;
  readonly rows: number;
  readonly cols: number;
  readonly bits: 8 | 16;
  readonly gs: 0 | 32 | 64;
  readonly kGroups: number;
  readonly bytesPerWeight: number;
  readonly bytes: number;
}

export interface AttnPackGroup {
  readonly name: string;
  readonly members: readonly AttnProjId[];
  readonly note: string;
}

export interface AttnPackingPlan {
  readonly prec: AttnPrec;
  readonly isGlobal: boolean;
  readonly isPass1: boolean;
  readonly singleIn: boolean;
  readonly tier: Tier;
  readonly projections: Record<AttnProjId, AttnProjSpec>;
  readonly packs: readonly AttnPackGroup[];
  readonly bytesPerVisit: number;
}

const ATTN_LABELS: Record<AttnProjId, string> = {
  q: "Q · wq_du",
  gate: "Gate · gate_attn",
  v: "V · wv_dv",
  k: "K · wk_dv",
  r: "R · wr_du",
  sink: "Sink · attn_sink_proj",
  o: "O · wo_ud",
};

const ATTN_ROWS: Record<AttnProjId, number> = {
  q: MODEL.attn.q,
  gate: MODEL.attn.gate,
  v: MODEL.attn.v,
  k: MODEL.attn.k,
  r: MODEL.attn.r,
  sink: MODEL.attn.sink,
  o: MODEL.hidden,
};

const ATTN_COLS: Record<AttnProjId, number> = {
  q: MODEL.hidden,
  gate: MODEL.hidden,
  v: MODEL.hidden,
  k: MODEL.hidden,
  r: MODEL.hidden,
  sink: MODEL.hidden,
  o: MODEL.attn.oIn,
};

export function isEightBitProj(prec: AttnPrec, p: AttnProjId): boolean {
  if (prec === "bf16" || prec === "head8") return false;
  if (p === "q" || p === "gate" || p === "v" || p === "o") return true;
  if (p === "k") return prec === "k8" || prec === "broad8";
  return false;
}

export function projGroupSize(prec: AttnPrec, p: AttnProjId): 0 | 32 | 64 {
  if (!isEightBitProj(prec, p)) return 0;
  return prec === "broad8" ? 64 : 32;
}

export function resolveAttnPacking(
  prec: AttnPrec,
  isGlobal: boolean,
  isPass1 = true,
  tier: Tier = "turbo",
): AttnPackingPlan {
  const singleIn = !isGlobal && isPass1;
  const projections = {} as Record<AttnProjId, AttnProjSpec>;
  let bytesPerVisit = 0;

  for (const p of ATTN_PROJ_ORDER) {
    const rows = ATTN_ROWS[p];
    const cols = ATTN_COLS[p];
    const eight = isEightBitProj(prec, p);
    const gs = projGroupSize(prec, p);
    const bits: 8 | 16 = eight ? 8 : 16;
    const bytesPerWeight = eight ? 1 + 4 / gs : 2;
    const bytes = rows * cols * bytesPerWeight;
    bytesPerVisit += bytes;
    projections[p] = {
      id: p,
      label: ATTN_LABELS[p],
      rows,
      cols,
      bits,
      gs,
      kGroups: eight ? cols / gs : cols / 32,
      bytesPerWeight,
      bytes,
    };
  }

  let packs: AttnPackGroup[];
  if (tier !== "turbo") {
    const tierTag = tier === "fused" ? "Fused Metal inkling_fused.py" : "Stock MLX language.py";
    packs = ATTN_PROJ_ORDER.map((id) => {
      const spec = projections[id];
      const shortId = ATTN_LABELS[id].split(" · ")[0]!;
      const fmt = spec.bits === 8 ? `8-bit gs${spec.gs}` : "bf16";
      return {
        name: `${shortId} ${fmt}`,
        members: [id],
        note: `separate projection (${tierTag} calls q/k/v/r/sink/gate/o separately; no Turbo _turbo_qrsg pack)`,
      };
    });
  } else if (prec === "bf16" || prec === "head8") {
    packs = [
      { name: "bf16_all4 [Q; R; Sink; Gate]", members: ["q", "r", "sink", "gate"], note: "all four are bf16 nn.Linear" },
      { name: "K bf16", members: ["k"], note: "separate" },
      { name: "V bf16", members: ["v"], note: "separate" },
      { name: "O bf16", members: ["o"], note: "separate" },
    ];
  } else if (prec === "qvgo8" && singleIn) {
    packs = [
      {
        name: "[Q; Gate; V] 8-bit gs32",
        members: ["q", "gate", "v"],
        note: "qgv_pack: sliding layer on pass 1 (single_in = True, k_proj bf16)",
      },
      { name: "[K; R; Sink] bf16", members: ["k", "r", "sink"], note: "krs_pack (all 3 remain bf16 nn.Linear)" },
      { name: "O 8-bit gs32", members: ["o"], note: "separate" },
    ];
  } else if (prec === "qvgo8") {
    const why = isGlobal
      ? "global layer: no K/V conv reuse across single_in"
      : "core passes 2–3: loop controllers supply distinct (p0, p1, p2) inputs so single_in = False";
    packs = [
      { name: "[Q; Gate] 8-bit gs32", members: ["q", "gate"], note: `q_split pack (${why})` },
      { name: "[R; Sink] bf16", members: ["r", "sink"], note: "rs pack" },
      { name: "V 8-bit gs32", members: ["v"], note: "separate (messages !== None on passes 2–3 or global)" },
      { name: "K bf16", members: ["k"], note: `separate (${why})` },
      { name: "O 8-bit gs32", members: ["o"], note: "separate" },
    ];
  } else if (prec === "k8") {
    packs = [
      { name: "[Q; Gate] 8-bit gs32", members: ["q", "gate"], note: "q_split pack" },
      { name: "[R; Sink] bf16", members: ["r", "sink"], note: "rs pack (R & Sink remain bf16)" },
      { name: "V 8-bit gs32", members: ["v"], note: "separate" },
      { name: "K 8-bit gs32", members: ["k"], note: "quantized k_proj breaks [K; R; Sink] and spikes pos-4 KL 14.9×" },
      { name: "O 8-bit gs32", members: ["o"], note: "separate" },
    ];
  } else {
    packs = [
      {
        name: "Q 8-bit gs64 · Gate 8-bit gs64",
        members: ["q", "gate"],
        note: "naive_tb8 ran non-Turbo fused path; under Turbo, Q & Gate form q_split (gs64)",
      },
      { name: "R bf16 · Sink bf16", members: ["r", "sink"], note: "untouched bf16 (DENSE_PROJECTIONS omits r_proj & sink_proj)" },
      { name: "V 8-bit gs64", members: ["v"], note: "8-bit affine gs64 (1.0625 B/w)" },
      { name: "K 8-bit gs64", members: ["k"], note: "8-bit gs64 breaks [K; R; Sink] and reverses spotlight winner" },
      { name: "O 8-bit gs64", members: ["o"], note: "8-bit affine gs64 (48 K-groups)" },
    ];
  }

  return { prec, isGlobal, isPass1, singleIn, tier, projections, packs, bytesPerVisit };
}

// ───────────────────────────── Physical Layer Schedule (48 visits)
export const VISITS: readonly number[] = deepFreeze(
  (() => {
    const v: number[] = [];
    for (let l = 0; l < MODEL.core.start; l++) v.push(l);
    for (let p = 0; p < MODEL.core.passes; p++) for (let l = MODEL.core.start; l <= MODEL.core.end; l++) v.push(l);
    for (let l = MODEL.core.end + 1; l < MODEL.physicalLayers; l++) v.push(l);
    return v;
  })(),
);

export const VISIT_PASS: readonly number[] = deepFreeze(
  (() => {
    const passes: number[] = [];
    for (let l = 0; l < MODEL.core.start; l++) passes.push(1);
    for (let p = 0; p < MODEL.core.passes; p++) for (let l = MODEL.core.start; l <= MODEL.core.end; l++) passes.push(p + 1);
    for (let l = MODEL.core.end + 1; l < MODEL.physicalLayers; l++) passes.push(1);
    return passes;
  })(),
);

export const layerFormat = (layer: number, cfg: Pick<Config, "l2023">): ExpertFormat =>
  layer < 20 ? NVFP4 : cfg.l2023 === "nvfp4" ? NVFP4 : MXFP8;

export interface RoutingPlan {
  readonly sample: Routing;
  readonly totalPasses: number;
  readonly passesPerRun: readonly (readonly number[])[];
}

export function buildRoutingPlan(R: number, workload: WorkloadId, mask?: readonly boolean[]): RoutingPlan {
  const sample = sampleRouting(R, workload, mask as boolean[] | undefined);
  const passesPerRun = sample.runs.map((run) => decomposePasses(run.count));
  const totalPasses = passesPerRun.reduce((acc, p) => acc + p.length, 0);
  return { sample, totalPasses, passesPerRun };
}

export function effectiveActiveRows(activeWidth: number, dcut: string): number {
  if (dcut === "off" || activeWidth <= 2) return activeWidth;
  const emp = dcut === "0.20" ? DCUT_EMPIRICAL["0.20"].activeRows : dcut === "0.25" ? DCUT_EMPIRICAL["0.25"].activeRows : 8;
  return Math.max(2, activeWidth * (emp / 8));
}

export function estimateUniqueExperts(activeWidth: number, effectiveRows: number, dcut: string, w: WorkloadId): { v: number; kind: Provenance } {
  if (activeWidth <= 1) return { v: 8, kind: "derived" };
  const u8 = WORKLOADS[w].u8.v;
  if (Math.abs(activeWidth - 8) < 1e-6 && dcut === "off") return { v: u8, kind: "measured" };
  const p = solvePool(u8);
  return { v: Math.min(128, p * (1 - Math.pow(1 - 8 / p, effectiveRows))), kind: "modelled" };
}

// ───────────────────────────── Unified Dispatch Rules (MoE grid slots + Packed Attn)
export const VECTOR_ROWS = 8;
export const PACKED_MIN_ROWS = 3;
export const PACKED_MAX_ROWS = 12;
export const MIN_KEYS_STOCK = 1024;
export const MIN_KEYS_TURBO = 64;
export const Q_PER_KV_GROUP = MODEL.qHeads / MODEL.kvHeads; // 3

export const gridSlotsForWidth = (activeWidth: number, after: boolean): number =>
  after ? Math.min(32, Math.max(1, activeWidth) * 8) : Math.max(1, activeWidth) * 8;

export interface PackedAttnDispatch {
  readonly mode: "packed" | "gemm" | "vector";
  readonly attendedKeys: number;
  readonly minKeys: number;
  readonly passes: number | null;
  readonly qRowsPerKv: number;
  readonly sgs: number;
  readonly reason: string;
}

export function resolvePackedAttn(R: number, keys: number, after: boolean, isSliding: boolean): PackedAttnDispatch {
  const attendedKeys = isSliding ? Math.min(keys, MODEL.slidingWindow) : keys;
  const minKeys = after ? MIN_KEYS_TURBO : MIN_KEYS_STOCK;
  const qRowsPerKv = Q_PER_KV_GROUP * R;
  const sgs = Math.ceil(qRowsPerKv / 8);
  if (R >= PACKED_MIN_ROWS && R <= PACKED_MAX_ROWS && attendedKeys + 1 >= minKeys) {
    return {
      mode: "packed",
      attendedKeys,
      minKeys,
      passes: 1,
      qRowsPerKv,
      sgs,
      reason: `${after ? "Turbo" : "Baseline"} packed: ${qRowsPerKv} Q rows share 1 pass (${after ? "fused" : "unfused"} prep)`,
    };
  }
  if (R > VECTOR_ROWS) {
    return {
      mode: "gemm",
      attendedKeys,
      minKeys,
      passes: null,
      qRowsPerKv,
      sgs,
      reason:
        R > PACKED_MAX_ROWS
          ? `${R} rows &gt; ${PACKED_MAX_ROWS} (packed cap): MLX matmul/GEMM SDPA`
          : `${attendedKeys} keys &lt; ${minKeys} &amp; R=${R} &gt; ${VECTOR_ROWS}: MLX matmul/GEMM SDPA`,
    };
  }
  const why =
    R < PACKED_MIN_ROWS
      ? `${R} row${R > 1 ? "s" : ""} &lt; ${PACKED_MIN_ROWS}`
      : `${attendedKeys} keys &lt; ${minKeys}`;
  return {
    mode: "vector",
    attendedKeys,
    minKeys,
    passes: qRowsPerKv,
    qRowsPerKv,
    sgs,
    reason: `${why}: stock vector SDPA (${qRowsPerKv} passes)`,
  };
}

export interface AttnPrepInfo {
  readonly shortLabel: string;
  readonly fused: boolean;
  readonly winTitle: string;
  readonly writtenBy: string;
  readonly kernel: string;
  readonly winLabel: (R: number) => string;
  readonly event1: string;
  readonly afterConv: string;
  readonly eqHtml: string;
}

/** Shared single source of truth for sliding vs global attention preparation (used by HUD & packedAttn). */
export function resolveAttnPrep(isSliding: boolean, effectiveAfter: boolean, slots = 16): AttnPrepInfo {
  if (isSliding) {
    return effectiveAfter
      ? {
          shortLabel: "fused_kv_sconv",
          fused: true,
          winTitle: "4-tap sconv_window (fused prep)",
          writtenBy: "fused_kv_sconv_head_prep (1 dispatch)",
          kernel: `fused_kv_sconv_head_prep · grid (32, R × ${slots})`,
          winLabel: (R: number) => `fused 4-tap sconv <span class="n">[3 + ${R}]</span> · K clip / V norm`,
          event1: "1 · fused_kv_sconv_head_prep",
          afterConv: "K L2-clip 22.63, V RMSNorm",
          eqHtml: `fused: k<sub>t</sub>=(Σ<sub>j&lt;4</sub> w<sub>j</sub>k<sub>t−3+j</sub>+k<sub>t</sub>)/√5 → K clip, V norm`,
        }
      : {
          shortLabel: "",
          fused: false,
          winTitle: "4-tap sconv_window (unfused prep)",
          writtenBy: "separate sconv + K L2-clip + V RMSNorm + split",
          kernel: "unfused sconv step + norm + head_prep",
          winLabel: (R: number) => `unfused 4-tap sconv <span class="n">[3 + ${R}]</span> · separate clip/norm`,
          event1: "1 · separate sconv + norm + split",
          afterConv: "K L2-clip 22.63, V RMSNorm (separate op)",
          eqHtml: `unfused: k<sub>t</sub>=(Σ<sub>j&lt;4</sub> w<sub>j</sub>k<sub>t−3+j</sub>+k<sub>t</sub>)/√5 → separate norm`,
        };
  }
  return effectiveAfter
    ? {
        shortLabel: "dyn_sconv + strided prep",
        fused: true,
        winTitle: "DynamicShortConv (/3) + strided prep",
        writtenBy: "DynamicShortConvolution + fused_head_prep_strided",
        kernel: "DynamicShortConvolution (_dyn_sconv_step / 3) + head_prep_strided",
        winLabel: () => "DynamicShortConvolution (/3) + strided prep",
        event1: "1 · DynamicShortConv + strided prep",
        afterConv: "per-channel /3",
        eqHtml: `k<sub>t</sub>=dyn_sconv(k)/3 → fused_head_prep_strided`,
      }
    : {
        shortLabel: "",
        fused: false,
        winTitle: "DynamicShortConv (/3) + unfused prep",
        writtenBy: "DynamicShortConvolution + separate head split",
        kernel: "DynamicShortConvolution (_dyn_sconv_step / 3) + separate prep",
        winLabel: () => "DynamicShortConvolution (/3) + unfused prep",
        event1: "1 · DynamicShortConv + unfused prep",
        afterConv: "per-channel /3 (separate op)",
        eqHtml: `k<sub>t</sub>=dyn_sconv(k)/3 → separate head split`,
      };
}

export interface BenchmarkMeta {
  readonly label: string;
  readonly short: string;
  readonly session: string;
  readonly promptScope: string;
  readonly notes: readonly string[];
}

/** Resolve candidate-specific benchmark metadata (distinguishing Exp 10 Cand A/B from Cand C preset). */
export function effectiveBenchmarkMeta(rm: RoundModel): BenchmarkMeta {
  const candArm = matchExp10CandArm(rm.presetId, rm.cfg, rm.after);
  if (candArm !== null) {
    const arm = EXP10_CAND_ARMS[candArm];
    return {
      label: arm.label,
      short: arm.short,
      session: arm.session,
      promptScope: arm.promptScope,
      notes: arm.notes,
    };
  }
  const p = PRESETS[rm.effectivePresetId];
  return {
    label: p.label,
    short: p.short,
    session: p.session,
    promptScope: p.promptScope,
    notes: p.notes,
  };
}

// ───────────────────────────── Single Immutable RoundModel Snapshot
export type HeadMode = "fp32" | "bf16" | "q8";
export type AcceptedPathKind = "non-speculative" | "recorded-mean-illustrative" | "unmeasured";

export interface RoundModel {
  readonly presetId: PresetId;
  readonly effectivePresetId: PresetId;
  readonly preset: Preset;
  readonly cfg: Config;
  readonly after: boolean;
  readonly effectiveTier: Tier;
  readonly effectiveAfter: boolean;
  readonly l2023Effective: L2023;
  readonly attnPrecEffective: AttnPrec;
  readonly headMode: HeadMode;
  readonly sharedHead: boolean;
  readonly dispatchCount: number;
  readonly dispatchCountExact: number | null;
  readonly dispatchCountKind: Provenance;
  readonly dispatchLabel: string;
  readonly gridSlots: number;
  readonly activeWidth: number;
  readonly tree: readonly EvaluatedTreeNode[];
  readonly rowMask: readonly boolean[];
  readonly activeTreeRows: number;
  readonly gpuRowSkip: boolean;
  readonly execRowMask: readonly boolean[];
  readonly execRows: number;
  readonly execRoutes: number;
  readonly draft: DraftGeometry;
  readonly effectiveRows: number;
  readonly effectiveRowsKind: Provenance;
  readonly uniqueExperts: { readonly v: number; readonly kind: Provenance };
  readonly routing: RoutingPlan;
  readonly acceptedTokensTarget: number | null;
  readonly acceptedPath: readonly number[] | null;
  /** Target-prediction walk_masked verification trace (null when acceptance is unmeasured). */
  readonly verification: SpeculativeVerification | null;
  readonly acceptedKind: AcceptedPathKind;
  readonly acceptedProvenance: Provenance;
  readonly drafterQ8: boolean;
  readonly residentDrafterBytes: number;
  readonly drafterBytes: number;
  readonly draftHead: DraftHeadPlan;
  readonly routerOp: RouterOp;
  readonly loopCtrlBytes: number;
  readonly scratchBytesAtWidth: number;
  readonly attnSampleSliding: AttnPackingPlan;
  readonly attnSampleGlobal: AttnPackingPlan;
}

export function buildRoundModel(cfg: Config, presetId: PresetId, after: boolean): RoundModel {
  const preset = PRESETS[presetId];
  const activeWidth = preset.drafter ? cfg.R : 1;
  // Exp 12 Before = MXFP8 control arm (keeps full Turbo qvgo8 + 8b head stack, changing ONLY L20-23 format!)
  const exp12Before = presetId === "exp12" && !after;
  const effectiveTier: Tier =
    preset.tier === "stock" ? (after ? "turbo" : "stock") : after || exp12Before ? "turbo" : "fused";
  const effectiveAfter = effectiveTier === "turbo";

  const l2023Effective: L2023 = exp12Before ? "mxfp8" : cfg.l2023;
  const effectiveCfg: Config = { ...cfg, l2023: l2023Effective };

  const attnPrecEffective: AttnPrec =
    effectiveTier === "stock" || (preset.tier === "turbo" && !after && !exp12Before) ? "bf16" : effectiveCfg.attn;
  // Distinguish Candidate A (bf16 head + bf16 attn) from Candidate B (head8: shared 8-bit lm_head + bf16 attn)
  const headMode: HeadMode =
    effectiveTier === "stock"
      ? "fp32"
      : preset.tier === "stock" && after
        ? "q8"
        : attnPrecEffective === "bf16"
          ? "bf16"
          : "q8";
  const sharedHead = headMode === "q8";
  const draft = draftGeometry(activeWidth);
  const routerOp = resolveRouterOp(effectiveTier, activeWidth);
  const dispatchCount =
    effectiveTier === "turbo"
      ? DISPATCH_COUNTS.turbo
      : effectiveTier === "stock"
        ? activeWidth === 1
          ? DISPATCH_COUNTS.stockSingle
          : DISPATCH_COUNTS.stockVerify
        : DISPATCH_COUNTS.fused;
  const dispatchCountExact =
    effectiveTier === "fused" && routerOp === "_route_ops" ? null : dispatchCount;
  const dispatchCountKind: Provenance = dispatchCountExact === null ? "unknown" : "derived";
  const dispatchLabel =
    effectiveTier === "turbo"
      ? `${dispatchCount} · 1 primitive`
      : effectiveTier === "stock"
        ? activeWidth === 1
          ? `${DISPATCH_COUNTS.stockSingle}`
          : `~${DISPATCH_COUNTS.stockVerify}`
        : dispatchCountExact !== null
          ? `${dispatchCountExact}`
          : "unmeasured (7 + _route_ops)";
  const gridSlots = gridSlotsForWidth(activeWidth, effectiveAfter);

  const tree = evalDcutTree(activeWidth, effectiveCfg.dcut);
  const rowMask = tree.slice(0, activeWidth).map((n) => n.keep);
  const activeTreeRows = rowMask.filter(Boolean).length;
  // Illustrative tree retention (rowMask / activeTreeRows) is independent of whether the kernel tier skips masked rows on GPU.
  // Only Turbo MegaMoESConvOp consumes row_mask on GPU when the drafter is actually invoked (R > 1); Fused Metal and Stock MLX execute all activeWidth rows.
  const gpuRowSkip = effectiveTier === "turbo" && draft.drafterInvoked && effectiveCfg.dcut !== "off";
  const execRowMask = gpuRowSkip ? rowMask : Array<boolean>(activeWidth).fill(true);
  const execRows = gpuRowSkip ? activeTreeRows : activeWidth;
  const execRoutes = 8 * execRows;
  const effectiveRows = draft.drafterInvoked ? (gpuRowSkip ? effectiveActiveRows(activeWidth, effectiveCfg.dcut) : activeWidth) : 1;
  const effectiveRowsKind: Provenance =
    !gpuRowSkip || activeWidth <= 1
      ? "derived"
      : Math.abs(activeWidth - 8) < 1e-6 && (effectiveCfg.dcut === "0.20" || effectiveCfg.dcut === "0.25")
        ? "measured"
        : "modelled";
  const uniqueExperts = estimateUniqueExperts(
    activeWidth,
    effectiveRows,
    gpuRowSkip ? effectiveCfg.dcut : "off",
    effectiveCfg.workload,
  );

  const routing = buildRoutingPlan(activeWidth, effectiveCfg.workload, execRowMask);
  const drafterQ8 = effectiveTier === "turbo" && presetId !== "turbo-v1";
  const residentDrafterBytes = preset.drafter ? drafterBytes(drafterQ8) : 0;
  const dBytes = draft.drafterInvoked ? residentDrafterBytes : 0;
  const draftHead = resolveDraftHeadPlan(preset.drafter, draft.drafterInvoked, effectiveTier, sharedHead, effectiveCfg.shortlist);
  const loopCtrlBytes = LOOP_CTRL_BYTES_PER_ROUND;
  const scratchBytesAtWidth = scratchLayout(activeWidth).end;

  // Authoritative acceptance determination evaluated on EFFECTIVE config (never mis-mark Exp 12 Before as unmeasured!)
  const matchesRawCfg = configEquals(cfg, preset.config);
  const matches = matchesRawCfg && after === (preset.tier === "turbo");
  const matchesExp12Control =
    presetId === "exp12" &&
    (after || exp12Before) &&
    configEquals(effectiveCfg, PRESETS["exp12-mxfp8"].config);
  const matchesExp12Nvfp4 =
    presetId === "exp12-mxfp8" &&
    after &&
    configEquals(effectiveCfg, PRESETS.exp12.config);
  const candArm = matchExp10CandArm(presetId, effectiveCfg, after);
  const effectivePresetId: PresetId = matchesExp12Control
    ? "exp12-mxfp8"
    : matchesExp12Nvfp4
      ? "exp12"
      : presetId;
  const isExp12Arm =
    (presetId === "exp12" || presetId === "exp12-mxfp8" || presetId === "turbo-v3") &&
    effectiveCfg.R === preset.config.R &&
    effectiveCfg.workload === preset.config.workload &&
    effectiveCfg.dcut === preset.config.dcut &&
    effectiveCfg.attn === preset.config.attn &&
    effectiveCfg.shortlist === preset.config.shortlist &&
    effectiveCfg.l2023 !== preset.config.l2023;

  let acceptedTokensTarget: number | null = null;
  let acceptedPath: readonly number[] | null = null;
  let verification: SpeculativeVerification | null = null;
  let acceptedKind: AcceptedPathKind = "unmeasured";
  let acceptedProvenance: Provenance = "unknown";

  if (!preset.drafter && after === (preset.tier === "turbo")) {
    acceptedTokensTarget = 1;
    acceptedKind = "non-speculative";
    acceptedProvenance = "derived";
  } else if (matches) {
    acceptedTokensTarget = preset.anchor.tokensPerRound.v;
    acceptedKind = "recorded-mean-illustrative";
    acceptedProvenance = preset.anchor.tokensPerRound.kind;
  } else if (matchesExp12Control) {
    acceptedTokensTarget = EXP12.mxfp8.tokens.v;
    acceptedKind = "recorded-mean-illustrative";
    acceptedProvenance = EXP12.mxfp8.tokens.kind;
  } else if (candArm !== null) {
    const arm = EXP10_CAND_ARMS[candArm];
    acceptedTokensTarget = arm.tokensPerRound.v;
    acceptedKind = "recorded-mean-illustrative";
    acceptedProvenance = arm.tokensPerRound.kind;
  } else if (matchesExp12Nvfp4 || (isExp12Arm && after)) {
    if (presetId === "exp12" && l2023Effective === "mxfp8") {
      acceptedTokensTarget = EXP12.mxfp8.tokens.v;
      acceptedProvenance = EXP12.mxfp8.tokens.kind;
    } else if (presetId === "exp12-mxfp8" && l2023Effective === "nvfp4") {
      acceptedTokensTarget = EXP12.nvfp4.tokens.v;
      acceptedProvenance = EXP12.nvfp4.tokens.kind;
    } else {
      const ratio = EXP12.nvfp4.tokens.v / EXP12.mxfp8.tokens.v;
      acceptedTokensTarget = Math.min(activeWidth, Math.max(1, preset.anchor.tokensPerRound.v * (l2023Effective === "nvfp4" ? ratio : 1 / ratio)));
      acceptedProvenance = "modelled";
    }
    acceptedKind = "recorded-mean-illustrative";
  }

  if (acceptedTokensTarget !== null) {
    verification = walkMaskedTree(CANONICAL_TREE, activeWidth, execRowMask, draft.drafterInvoked);
    acceptedPath = verification.treePath;
  }

  const snap: RoundModel = {
    presetId,
    effectivePresetId,
    preset,
    cfg: effectiveCfg,
    after,
    effectiveTier,
    effectiveAfter,
    l2023Effective,
    attnPrecEffective,
    headMode,
    sharedHead,
    dispatchCount,
    dispatchCountExact,
    dispatchCountKind,
    dispatchLabel,
    gridSlots,
    activeWidth,
    tree,
    rowMask,
    activeTreeRows,
    gpuRowSkip,
    execRowMask,
    execRows,
    execRoutes,
    draft,
    effectiveRows,
    effectiveRowsKind,
    uniqueExperts,
    routing,
    acceptedTokensTarget,
    acceptedPath,
    verification,
    acceptedKind,
    acceptedProvenance,
    drafterQ8,
    residentDrafterBytes,
    drafterBytes: dBytes,
    draftHead,
    routerOp,
    loopCtrlBytes,
    scratchBytesAtWidth,
    attnSampleSliding: resolveAttnPacking(attnPrecEffective, false, true, effectiveTier),
    attnSampleGlobal: resolveAttnPacking(attnPrecEffective, true, true, effectiveTier),
  };

  void HW;
  void expertBytes;
  return deepFreeze(snap);
}

/** Canonical combine + short-conv + residual equations matching shaders_turbo.py (combine_sconv). */
export const COMBINE_SCONV_EQ = {
  combine: "u_t = BF16(Σ_{e=1..8} w_{t,e} · d_{t,e})",
  sconv: "c_t = BF16((u_t + Σ_{j=0..3} c_j · u_{p(t,j)}) / √5)",
  residual: "Active row: h'_t = BF16(r_t + c_t); masked row (!act): bypass h'_t = BF16(r_t)",
  inlinePlain:
    "u_t = BF16(Σ w_{t,e}·d_{t,e}); h'_t = BF16(r_t + BF16((u_t + Σ c_j·u_{p(t,j)})/√5)) [masked: BF16(r_t)]",
  inlineHtml:
    "u<sub>t</sub>=BF16(Σw<sub>t,e</sub>d<sub>t,e</sub>); h'<sub>t</sub>=BF16(r<sub>t</sub> + BF16((u<sub>t</sub>+Σc<sub>j</sub>u<sub>p(t,j)</sub>)/√5)) [masked: BF16(r<sub>t</sub>)]",
} as const;

/** Canonical non-Turbo combine + short-conv + residual equations matching Stock MLX (language.py:222, 695) and Fused Metal (inkling_fused.py:1544-1546). */
export const NON_TURBO_COMBINE_EQ = {
  combine: "u_t = Σ_{e=1..8} w_{t,e} · d_{t,e}",
  fusedCall: "_sconv_step(mlp_sconv, u, r_t)",
  stockCall: "mlp_sconv(u, residual=r_t)",
  residual: "h'_t = r_t + (u_t + Σ_{j=0..3} c_j · u_{p(t,j)}) / √5 (single 1/√5 inside short-conv)",
  inlineFusedPlain:
    "u_t = Σ w_{t,e}·d_{t,e} → _sconv_step(mlp_sconv, u, r_t); h'_t = r_t + (u_t + Σ c_j·u_{p(t,j)})/√5 (single 1/√5 + residual inside _sconv_step)",
  inlineStockPlain:
    "u_t = Σ w_{t,e}·d_{t,e} → mlp_sconv(u, residual=r_t); h'_t = r_t + (u_t + Σ c_j·u_{p(t,j)})/√5 (single 1/√5 + residual inside mlp_sconv)",
  inlineFusedHtml:
    `u<sub>t</sub>=Σw<sub>t,e</sub>d<sub>t,e</sub> → <b class="hot">_sconv_step(mlp_sconv, u, r<sub>t</sub>)</b>; h'<sub>t</sub>=r<sub>t</sub>+(u<sub>t</sub>+Σc<sub>j</sub>u<sub>p(t,j)</sub>)/√5`,
  inlineStockHtml:
    `u<sub>t</sub>=Σw<sub>t,e</sub>d<sub>t,e</sub> → <b class="hot">mlp_sconv(u, residual=r<sub>t</sub>)</b>; h'<sub>t</sub>=r<sub>t</sub>+(u<sub>t</sub>+Σc<sub>j</sub>u<sub>p(t,j)</sub>)/√5`,
} as const;

/** Short precision label for an attention projection under the active AttnPrec configuration. */
export function projPrecTag(prec: AttnPrec, proj: AttnProjId): string {
  const spec = resolveAttnPacking(prec, false, true).projections[proj];
  return spec.bits === 8 ? `8b gs${spec.gs}` : "BF16";
}

/** Shared active-kernel summary strings rendered in the HUD rail and tested directly against RoundModel. */
export function formatActiveKernels(rm: RoundModel, attKeys: number, attSliding: boolean): string[] {
  const kernList: string[] = [];
  if (rm.effectiveTier === "stock") {
    kernList.push(`Stock ${rm.dispatchLabel} MoE ops/visit`);
  } else if (rm.effectiveTier === "fused") {
    kernList.push(
      rm.dispatchCountExact !== null
        ? `Fused SwitchMLP (${rm.dispatchCountExact} ops, run_tile<V>)`
        : "Fused SwitchMLP (unmeasured ops; _route_ops, run_tile<V>)",
    );
  } else {
    kernList.push(`MegaMoESConvOp v3 (6/1 prim, ${rm.gridSlots} slots)`);
  }
  const pa = resolvePackedAttn(rm.activeWidth, attKeys, rm.effectiveAfter, attSliding);
  const prepInfo = resolveAttnPrep(attSliding, rm.effectiveAfter);
  if (rm.effectiveTier === "turbo" || pa.mode !== "vector") {
    const prep = prepInfo.shortLabel ? `${prepInfo.shortLabel} + ` : "";
    const sdpa =
      pa.mode === "packed"
        ? `packed SDPA (≥${pa.minKeys} keys)`
        : pa.mode === "gemm"
          ? rm.activeWidth > PACKED_MAX_ROWS
            ? "MLX batched GEMM (R>12)"
            : `MLX batched GEMM (R=${rm.activeWidth}, <${pa.minKeys} keys)`
          : `vector SDPA (R=${rm.activeWidth})`;
    kernList.push(`${prep}${sdpa}`);
  }
  if (rm.attnPrecEffective !== "bf16" && rm.attnPrecEffective !== "head8") {
    kernList.push(`${rm.attnPrecEffective} packs`);
  }
  if (rm.preset.drafter) {
    if (!rm.draft.drafterInvoked) {
      kernList.push("DFlash 2 bypassed (R=1; 0 B/rd)");
      kernList.push(rm.sharedHead ? "shared Q8 head (resident)" : "separate Q8 draft copy (resident)");
    } else {
      const shortlistTag = rm.draftHead.shortlistActive
        ? rm.cfg.shortlist === "65536"
          ? "65k stock"
          : "49k freq"
        : "full 201k";
      kernList.push(
        rm.sharedHead
          ? `shared Q8 head (${shortlistTag})`
          : rm.draftHead.shortlistActive
            ? `separate Q8 copy (${shortlistTag} shortlist)`
            : "separate Q8 draft copy (full 201k)",
      );
      if (rm.gpuRowSkip) kernList.push(`GPU D-Cut ${rm.cfg.dcut}`);
    }
  }
  if (rm.l2023Effective === "nvfp4") kernList.push("NVFP4 L20–23");
  return kernList;
}
