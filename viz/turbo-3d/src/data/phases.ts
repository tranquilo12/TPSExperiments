import {
  ATTN_PRECISION_RESULTS, ATTN_SPOTLIGHT, DISPATCH_COUNTS, EXP05, EXP12, MODEL,
  SHORTLIST, WORKLOADS, fmtBytes, fmtInt, scratchLayout, type Fact, type Provenance,
} from "./facts";
import {
  EXP10_CAND_ARMS, PAIRED_27NOV_DFLASH2, PRESETS, type Config, type PresetId, type SceneId,
} from "./presets";
import { HEAD_BF16, HEAD_FP32, HEAD_Q8, attnBytesPerVisit } from "./telemetry";

export type PipelineFocus = "all" | "overhead" | "drafter" | "moe" | "attn" | "head" | "ceiling";
export type CakeSliceId = "drafter" | "attn" | "moe" | "l2023" | "head";
export type PhaseId = 1 | 2 | 3 | 4 | 5 | 6;
export type PhaseControlId = "explode" | "moe-scale" | "attn-layer" | "packed-keys" | "dcut";
type Tone = "teal" | "crimson" | "ochre" | "neutral";

export interface PhaseMetric {
  label: string;
  value: string;
  delta?: string;
  kind: Provenance;
  tone?: Tone;
}

export interface PhaseStateOption {
  id: string;
  label: string;
  shortLabel: string;
  tone?: Tone;
  rejected?: boolean;
  preset: PresetId;
  after: boolean;
  configPatch?: Partial<Config>;
  optsPatch?: Readonly<Record<string, string>>;
  metrics: readonly PhaseMetric[];
  summary: string;
  evidenceNote: string;
}

export interface PhaseLensSpec {
  id: string;
  label: string;
  scene: SceneId;
  viewIdx?: number;
  explode?: number;
  pipelineFocus?: PipelineFocus;
  opts?: Readonly<Record<string, string>>;
  controls?: readonly PhaseControlId[];
  showTokenFlow?: boolean;
}

export interface PhaseSpec {
  id: PhaseId;
  shortTitle: string;
  title: string;
  question: string;
  sessionBadge: string;
  activeSlices: readonly CakeSliceId[];
  defaultSide: string;
  defaultLens: string;
  lenses: readonly PhaseLensSpec[];
  states: readonly PhaseStateOption[];
}

export const CAKE_SLICES: readonly {
  id: CakeSliceId;
  label: string;
  shortLabel: string;
  phases: readonly PhaseId[];
  description: string;
}[] = [
  { id: "drafter", label: "Drafter", shortLabel: "Draft", phases: [2, 5, 6],
    description: "DFlash 2 proposes tokens for the target to check." },
  { id: "attn", label: "Attn / KV", shortLabel: "Attn", phases: [3, 4],
    description: "Attention reads keys and values for each query." },
  { id: "moe", label: "MoE 128E", shortLabel: "MoE", phases: [1, 2, 3],
    description: "Each row selects eight of 128 experts per layer visit." },
  { id: "l2023", label: "L20–23", shortLabel: "20–23", phases: [6],
    description: "Exp 12 changes the expert precision in the last four layers." },
  { id: "head", label: "lm_head", shortLabel: "Head", phases: [1, 4, 5],
    description: "The output head scores vocabulary entries for the next token." },
];

const partI = "27 Nov · Part I paired";
const paired = PAIRED_27NOV_DFLASH2;
const candA = EXP10_CAND_ARMS.bf16;
const candB = EXP10_CAND_ARMS.head8;
const broad = ATTN_PRECISION_RESULTS.broad8;
const packedNote = "Turbo v2 later added packed SDPA for 64 or more keys.";
const decode = (fact: Fact, delta?: string): PhaseMetric =>
  ({ label: "Decode", value: `${fact.v.toFixed(2)} tok/s`, kind: fact.kind, delta });
const round = (fact: Fact, delta?: string): PhaseMetric =>
  ({ label: "Round", value: `${fact.v.toFixed(2)} ms`, kind: fact.kind, delta });
const emitted = (fact: Fact, delta?: string): PhaseMetric =>
  ({ label: "Output", value: `${fact.v.toFixed(2)} tok/rd`, kind: fact.kind, delta });
const dispatches = (n: number): PhaseMetric =>
  ({ label: "MoE", value: `${n} ops/visit`, kind: "derived" });
const attention = (prec: "bf16" | "qvgo8"): PhaseMetric =>
  ({ label: "Attention", value: `${fmtBytes(attnBytesPerVisit(prec))}/visit`, kind: "derived" });

export const PHASES: readonly PhaseSpec[] = [
  {
    id: 1, shortTitle: "Overhead", title: "Cut per-token overhead",
    question: "How much work can the GPU remove from a single token step?",
    sessionBadge: partI, activeSlices: ["moe", "head"], defaultSide: "before", defaultLens: "overview",
    lenses: [
      { id: "overview", label: "Overview", scene: "pipeline", pipelineFocus: "overhead", viewIdx: 0, explode: 0.25 },
      { id: "dispatches", label: "Dispatches", scene: "scratch", viewIdx: 0, explode: 0.25, controls: ["explode"] },
    ],
    states: [
      {
        id: "before", label: "Stock MLX · R=1", shortLabel: "Stock", preset: "stock", after: false,
        metrics: [
          decode(PRESETS.stock.anchor.tps), round(PRESETS.stock.anchor.roundMs), dispatches(DISPATCH_COUNTS.stockSingle),
          { label: "FP32 head", value: fmtBytes(HEAD_FP32), kind: "derived" },
        ],
        summary: "Stock MLX reads the full FP32 head and runs 16 MoE operations per visit.",
        evidenceNote: "The 27 Nov test used one row per step. Each step produced one token.",
      },
      {
        id: "after", label: "Fused Metal · R=1", shortLabel: "Fused", preset: "fused", after: false, tone: "teal",
        metrics: [
          decode(PRESETS.fused.anchor.tps, "+55.4%"), round(PRESETS.fused.anchor.roundMs, "−35.6%"),
          dispatches(DISPATCH_COUNTS.fused),
          { label: "BF16 head", value: `${Math.round(HEAD_BF16 / 1e6)} MB`, kind: "derived" },
        ],
        summary: "Metal combines operations and reads a smaller BF16 head.",
        evidenceNote: "Both runs used R=1 without a drafter. The test measures the two changes together.",
      },
    ],
  },
  {
    id: 2, shortTitle: "Weight reuse", title: "Draft & share weights",
    question: "How can one target pass produce several tokens?",
    sessionBadge: partI, activeSlices: ["drafter", "moe"], defaultSide: "after", defaultLens: "tree",
    lenses: [
      { id: "tree", label: "Draft tree", scene: "pipeline", pipelineFocus: "drafter", viewIdx: 0, explode: 0.25, showTokenFlow: true },
      { id: "reuse", label: "Weight reuse", scene: "moe-cube", explode: 0.35,
        opts: { "moe-cube.scale": "toy", "moe-cube.layer": "3" }, controls: ["moe-scale", "explode"] },
    ],
    states: [
      {
        id: "before", label: "Fused Metal · R=1", shortLabel: "Fused", preset: "fused", after: false,
        metrics: [
          decode(PRESETS.fused.anchor.tps), emitted(PRESETS.fused.anchor.tokensPerRound),
          { label: "Experts / routes", value: "8 / 8", kind: "derived" },
        ],
        summary: "One row uses eight distinct experts. The target emits one token.",
        evidenceNote: "The 27 Nov control uses the same Metal kernels without speculative decoding.",
      },
      {
        id: "after", label: "DFlash 2 · R=8", shortLabel: "DFlash 2", preset: "dflash2", after: false, tone: "teal",
        metrics: [
          decode(paired.tps, "+105.6%"), emitted(paired.tokensPerRound),
          { label: "Experts / routes", value: `${WORKLOADS.chat1.u8.v.toFixed(2)} / 64`, kind: "measured" },
        ],
        summary: "Seven proposals share weights with the anchor row. The target emits matched drafts and one bonus token.",
        evidenceNote: "The 27 Nov pair uses 96.52 tok/s. A separate 25 Nov run gave 96.58 tok/s. Exp 13 supplies the single-chat expert mean.",
      },
    ],
  },
  {
    id: 3, shortTitle: "Target fusion", title: "Fuse target execution",
    question: "Which operations can share one scratch buffer?",
    sessionBadge: partI, activeSlices: ["moe", "attn"], defaultSide: "after", defaultLens: "scratch",
    lenses: [
      { id: "scratch", label: "Scratch buffer", scene: "scratch", explode: 0.3, controls: ["explode"] },
      { id: "packed", label: "Packed attention", scene: "packed-attn", opts: { "packed-attn.keys": "512" },
        explode: 0.2, controls: ["packed-keys"] },
    ],
    states: [
      {
        id: "before", label: "Fused Metal · R=8", shortLabel: "Fused", preset: "dflash2", after: false,
        metrics: [
          decode(paired.tps), round(paired.roundMs), dispatches(DISPATCH_COUNTS.fused),
          { label: "Storage", value: "Separate buffers", kind: "derived" },
        ],
        summary: "The fused kernels write intermediate results to separate buffers.",
        evidenceNote: `The 27 Nov DFlash 2 run supplies the reference. ${packedNote}`,
      },
      {
        id: "after", label: "Cand A · MegaMoE v3", shortLabel: "Cand A", preset: "turbo-v1", after: true, tone: "teal",
        configPatch: { attn: "bf16" }, optsPatch: { "scratch.variant": "v3" },
        metrics: [
          decode(candA.tps), round(candA.roundMs),
          { label: "MoE", value: `${DISPATCH_COUNTS.turbo} ops / 1 prim`, kind: "derived" },
          { label: "L2 scratch", value: `${Math.round(scratchLayout(8).end / 1000)} KB`, kind: "derived" },
        ],
        summary: "One primitive runs six dispatches. They share a scratch buffer across the MoE operations.",
        evidenceNote: `The R=8 layout requires 741,376 bytes. Cache residency is illustrative. ${packedNote}`,
      },
      {
        id: "exp05", label: "Exp 05 · Shared x", shortLabel: "Shared x", preset: "turbo-v1", after: true,
        configPatch: { attn: "bf16" }, optsPatch: { "scratch.variant": "exp05" }, tone: "crimson", rejected: true,
        metrics: [{ label: "Time increase", value: EXP05.sharedSlower, kind: "measured" }],
        summary: "The up and gate projections shared the input x. Each test took longer.",
        evidenceNote: `Exp 05 measured this range separately. The cause remains unknown. ${packedNote}`,
      },
    ],
  },
  {
    id: 4, shortTitle: "Precision", title: "Selective 8-bit precision",
    question: "Which weights can use eight bits and preserve the output?",
    sessionBadge: partI, activeSlices: ["attn", "head"], defaultSide: "after", defaultLens: "attn",
    lenses: [
      { id: "attn", label: "Attention", scene: "attn-pack", opts: { "attn-pack.layer": "3" },
        explode: 0.35, controls: ["attn-layer", "explode"] },
      { id: "head", label: "Shared head", scene: "vocab", viewIdx: 4, explode: 0.25, controls: ["explode"] },
    ],
    states: [
      {
        id: "before", label: "Cand A · BF16", shortLabel: "Cand A", preset: "turbo-v1", after: true,
        configPatch: { attn: "bf16" },
        metrics: [decode(candA.tps), round(candA.roundMs), attention("bf16")],
        summary: "Candidate A keeps BF16 attention and a BF16 target head.",
        evidenceNote: "The projection shapes and weight precision determine bytes per visit.",
      },
      {
        id: "head8", label: "Cand B · Shared Q8 head", shortLabel: "Cand B", preset: "turbo-v1", after: true,
        configPatch: { attn: "head8" },
        metrics: [
          decode(candB.tps), round(candB.roundMs),
          { label: "Draft head RAM", value: `−${Math.round(HEAD_Q8 / 1e6)} MB`, kind: "derived" },
          { label: "Exp 06 tasks", value: "21/22", kind: "measured" },
        ],
        summary: "The target and drafter share one Q8 head. Attention retains BF16 precision.",
        evidenceNote: "Exp 06 recorded 21/22 for Candidate B. It failed code_03_rle_nested_decode. Exp 10 supplies the speed.",
      },
      {
        id: "after", label: "Cand C · qvgo8", shortLabel: "Cand C", preset: "turbo-v1", after: true, tone: "teal",
        configPatch: { attn: "qvgo8" },
        metrics: [
          decode(PRESETS["turbo-v1"].anchor.tps), round(PRESETS["turbo-v1"].anchor.roundMs), attention("qvgo8"),
          { label: "Exp 06 tasks", value: "22/22 Pass", kind: "measured" },
        ],
        summary: "Q, Gate, V and O use eight bits. K stays BF16.",
        evidenceNote: "Candidate C passed all 22 tasks in Exp 06. The 27 Nov run measured decode speed.",
      },
      {
        id: "k8", label: "Break K · 8-bit k_proj", shortLabel: "K 8b", preset: "turbo-v1", after: true,
        configPatch: { attn: "k8" }, tone: "crimson", rejected: true,
        metrics: [
          { label: "KL at position 4", value: `${ATTN_SPOTLIGHT.k8Pos4KlRatio.toFixed(1)}×`, kind: "derived" },
          { label: "Quality", value: "Risk", kind: "derived" },
        ],
        summary: "Eight-bit keys increased the divergence from the reference distribution at position 4.",
        evidenceNote: "The top token stayed the same. The probe did not test the full task suite.",
      },
      {
        id: "broad8", label: "All 8b · naive_tb8", shortLabel: "All 8b", preset: "turbo-v1", after: true,
        configPatch: { attn: "broad8" }, tone: "crimson", rejected: true,
        metrics: [
          { label: "Decode", value: "95.59 tok/s", kind: "measured" },
          { label: "Round", value: "32.62 ms", kind: "measured" },
          { label: "compose vs coding", value: `${broad.compose.v.toFixed(2)}% vs ${broad.coding.v.toFixed(2)}%`, kind: "measured" },
          { label: "Quality", value: "Fail", kind: "measured" },
        ],
        summary: "The top prediction changed from “compose” to “coding”.",
        evidenceNote: "Exp 10 measured the naive_tb8_dflash2 arm at T=0. The probabilities refer to the position 4 probe.",
      },
    ],
  },
  {
    id: 5, shortTitle: "Draft cost", title: "Trim drafter work",
    question: "How many vocabulary entries must the drafter score?",
    sessionBadge: "29 Nov · Part II paired", activeSlices: ["drafter", "head"], defaultSide: "after", defaultLens: "vocab",
    lenses: [
      { id: "vocab", label: "Vocabulary", scene: "vocab", viewIdx: 0, explode: 0.3, controls: ["dcut", "explode"] },
      { id: "round", label: "Draft round", scene: "pipeline", pipelineFocus: "drafter", viewIdx: 1, explode: 0.25, showTokenFlow: true },
    ],
    states: [
      {
        id: "before", label: "Turbo v2", shortLabel: "v2", preset: "turbo-v2", after: true,
        metrics: [
          decode(PRESETS["turbo-v2"].anchor.tps), round(PRESETS["turbo-v2"].anchor.roundMs),
          { label: "Full vocabulary", value: fmtInt(MODEL.vocabUnpadded), kind: "derived" },
          { label: "D-Cut", value: "0.25", kind: "derived" },
        ],
        summary: "The drafter scores the full vocabulary. D-Cut removes low-probability branches.",
        evidenceNote: "The 29 Nov comparison uses the same four prompts for both versions. The full head includes padding.",
      },
      {
        id: "after", label: "Turbo v3", shortLabel: "v3", preset: "turbo-v3", after: true, tone: "teal",
        metrics: [
          decode(PRESETS["turbo-v3"].anchor.tps, "+4.83%"), round(PRESETS["turbo-v3"].anchor.roundMs),
          { label: "Draft logits", value: "65,536", delta: "−67.2%", kind: "derived" },
          { label: "D-Cut", value: "0.20", kind: "derived" },
        ],
        summary: "Turbo v3 scores a shortlist, builds the tree in Metal and lowers the D-Cut threshold.",
        evidenceNote: "The 4.83% gain covers all three changes. The target still checks the full vocabulary.",
      },
      {
        id: "exp15", label: "Exp 15 · Frequency shortlist", shortLabel: "Exp 15", preset: "turbo-v3", after: true,
        configPatch: { shortlist: "49152" }, tone: "ochre",
        metrics: [
          { label: "Shortlist", value: "49,152", kind: "derived" },
          { label: "Code top-16", value: `${SHORTLIST.codeTop16.freq49152.v}%`, kind: "measured" },
          { label: "Greedy differences", value: "9/24", kind: "measured" },
          { label: "Gate", value: "F3 NOT MET", kind: "measured" },
        ],
        summary: "Exp 15 ranked vocabulary entries by frequency. Nine greedy outputs changed.",
        evidenceNote: "Seven differences fell within one BF16 unit in the last place. Two exceeded it. Exp 15 ran separately.",
      },
    ],
  },
  {
    id: 6, shortTitle: "Speed ceiling", title: "Quantization speed ceiling",
    question: "Why did faster rounds produce fewer tokens per second?",
    sessionBadge: "1 Dec · Exp 12 paired", activeSlices: ["l2023", "drafter"], defaultSide: "after", defaultLens: "equation",
    lenses: [
      { id: "equation", label: "Speed equation", scene: "quant-ceiling", viewIdx: 0, explode: 0.25, controls: ["explode"] },
      { id: "coupling", label: "Layers and output", scene: "pipeline", pipelineFocus: "ceiling", viewIdx: 0, explode: 0.3 },
    ],
    states: [
      {
        id: "before", label: "MXFP8 · L20–23 reference", shortLabel: "MXFP8", preset: "exp12-mxfp8", after: true,
        metrics: [
          decode(EXP12.mxfp8.tps), round(EXP12.mxfp8.ms), emitted(EXP12.mxfp8.tokens),
          { label: "M=1 PPL", value: `+${EXP12.mxfp8.ppl.v}%`, kind: "measured" },
          { label: "Tasks", value: "22/22 Pass", kind: "measured" },
        ],
        summary: "The reference keeps eight-bit experts in layers 20–23.",
        evidenceNote: "Exp 12 divides total tokens by total decode time. The 22/22 score comes from the Turbo v3 reference.",
      },
      {
        id: "after", label: "NVFP4 · L20–23", shortLabel: "NVFP4", preset: "exp12", after: true, tone: "crimson", rejected: true,
        metrics: [
          decode(EXP12.nvfp4.tps, "−6.1%"), round(EXP12.nvfp4.ms, "−3.4%"), emitted(EXP12.nvfp4.tokens, "−9.3%"),
          { label: "M=1 PPL", value: `+${EXP12.nvfp4.ppl.v}% FAIL`, kind: "measured", tone: "crimson" },
          { label: "Tasks", value: "21/22", kind: "measured" },
        ],
        summary: "Rounds took 3.4% less time and emitted 9.3% fewer tokens. Decode speed fell 6.1%.",
        evidenceNote: "Exp 12 exceeded the +0.50% perplexity limit at M=1. A syntax error caused code_07_fix_bug_semver to fail.",
      },
    ],
  },
];

export function getPhase(id: number): PhaseSpec {
  return PHASES.find((phase) => phase.id === id) ?? PHASES[0]!;
}

export function getPhaseState(phase: PhaseSpec, sideId?: string): PhaseStateOption {
  return phase.states.find((state) => state.id === sideId)
    ?? phase.states.find((state) => state.id === phase.defaultSide)!;
}

export function getPhaseLens(phase: PhaseSpec, lensId?: string): PhaseLensSpec {
  return phase.lenses.find((lens) => lens.id === lensId)
    ?? phase.lenses.find((lens) => lens.id === phase.defaultLens)!;
}

export function nextPhaseForSlice(sliceId: CakeSliceId, currentPhaseId: PhaseId): PhaseId {
  const { phases } = CAKE_SLICES.find((slice) => slice.id === sliceId)!;
  return phases[(phases.indexOf(currentPhaseId) + 1) % phases.length]!;
}
