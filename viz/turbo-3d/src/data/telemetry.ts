import {
  DCUT_EMPIRICAL,
  DISPATCH_COUNTS,
  DRAFTER_BYTES_BF16,
  EXP12,
  HW,
  MODEL,
  SHORTLIST,
  WORKLOADS,
  expertBytes,
  fmtBytes,
  fmtInt,
  scratchLayout,
  tileGeometry,
  type ExpertFormat,
  type Provenance,
  type WorkloadId,
} from "./facts";
import {
  EXP10_CAND_ARMS,
  PRESETS,
  configEquals,
  type AttnPrec,
  type Config,
  type Preset,
  type PresetId,
} from "./presets";
import {
  VISITS,
  HEAD_Q8_BYTES,
  buildRoundModel,
  estimateUniqueExperts,
  layerFormat,
  matchExp10CandArm,
  parseDcutTau,
  resolveAttnPacking,
  type RoundModel,
} from "./roundModel";

export { VISITS, layerFormat } from "./roundModel";
export { solvePool } from "./facts";

export function uniqueExperts(R: number, w: WorkloadId, dcut = "off"): { v: number; kind: Provenance } {
  return estimateUniqueExperts(R, R, dcut, w);
}

export function attnBytesPerVisit(prec: AttnPrec): number {
  return resolveAttnPacking(prec, false, true).bytesPerVisit;
}

export const HEAD_BF16 = MODEL.vocab * MODEL.hidden * 2;
export const HEAD_FP32 = MODEL.vocab * MODEL.hidden * 4;
export const HEAD_Q8 = HEAD_Q8_BYTES; // 8-bit + fp32 scale & bias per 64
export const DRAFTER_BYTES = DRAFTER_BYTES_BF16;

export function shortlistRows(cfg: Pick<Config, "shortlist">): number {
  if (cfg.shortlist === "200058") return MODEL.vocabUnpadded;
  if (cfg.shortlist === "65536") return 65_536;
  return 49_152; // Exp 15 static frequency-ranked shortlist (+ 0..2,048 OOV prompt rows at runtime)
}

export interface ByteBreakdown {
  moe: number;
  attn: number;
  router: number;
  ctrl: number;
  head: number;
  drafter: number;
  draftHead: number;
  total: number;
}

export function bytesPerRound(cfg: Config, p: Preset, after: boolean, model?: RoundModel): ByteBreakdown {
  const rm = model ?? buildRoundModel(cfg, p.id, after);
  const u = rm.uniqueExperts.v;
  let moe = 0;
  for (const l of VISITS) moe += u * expertBytes(layerFormat(l, rm.cfg));

  const attn = VISITS.length * attnBytesPerVisit(rm.attnPrecEffective);
  const router = VISITS.length * MODEL.experts * MODEL.hidden * (rm.effectiveTier === "stock" ? 2 : 4);
  const ctrl = rm.loopCtrlBytes;

  const head = rm.headMode === "fp32" ? HEAD_FP32 : rm.headMode === "q8" ? HEAD_Q8 : HEAD_BF16;
  const drafter = rm.drafterBytes;

  const draftHead = rm.draftHead.readBytes;

  const total = moe + attn + router + ctrl + head + drafter + draftHead;
  return { moe, attn, router, ctrl, head, drafter, draftHead, total };
}

export type OperatingRegime = "recorded" | "visual-diff" | "what-if";

export interface Cell {
  key: string;
  label: string;
  value: string;
  kind: Provenance;
  note: string;
  status?: "pass" | "fail" | "warn" | "neutral";
}

export interface Telemetry {
  regime: OperatingRegime;
  cells: Cell[];
  roundMs: number;
  tokensPerRound: number | null; // null when unmeasured / cannot be extrapolated
  tps: number | null;
  matchesPreset: boolean;
  bytes: ByteBreakdown;
  floorMs: number;
  qualityVerdict: "Pass" | "Fail" | "Caveat" | "Risk (KL)" | "Not tested" | "Risk (untested)" | "Caution (untested)";
}

export function computeTelemetry(cfg: Config, presetId: PresetId, after = PRESETS[presetId].tier === "turbo", model?: RoundModel): Telemetry {
  const rm = model ?? buildRoundModel(cfg, presetId, after);
  const p = rm.preset;
  const presetDefaultAfter = p.tier === "turbo";
  const matchesCfg = configEquals(cfg, p.config);
  const matchesAfter = after === presetDefaultAfter;
  const matches = matchesCfg && matchesAfter;

  const anchorModel = buildRoundModel(p.config, presetId, presetDefaultAfter);
  const bytes = bytesPerRound(cfg, p, after, rm);
  const anchorBytes = bytesPerRound(p.config, p, presetDefaultAfter, anchorModel);
  const bw = HW.rooflineGBs.v * 1e9;
  const floorMs = (bytes.total / bw) * 1000;

  const matchesExp12Control =
    presetId === "exp12" &&
    (!after || rm.effectivePresetId === "exp12-mxfp8") &&
    configEquals(rm.cfg, PRESETS["exp12-mxfp8"].config);
  const matchesExp12Nvfp4 =
    presetId === "exp12-mxfp8" && after && configEquals(rm.cfg, PRESETS.exp12.config);
  const candArm = matchExp10CandArm(presetId, rm.cfg, after);
  const regime: OperatingRegime =
    matches || matchesExp12Control || matchesExp12Nvfp4 || candArm !== null
      ? "recorded"
      : !matchesAfter && matchesCfg
        ? "visual-diff"
        : "what-if";

  let roundMs = p.anchor.roundMs.v;
  let tokens: number | null = rm.acceptedTokensTarget;
  let tps: number | null = p.anchor.tps.v;
  let roundKind: Provenance = p.anchor.roundMs.kind;
  let tokKind: Provenance = p.anchor.tokensPerRound.kind;
  let tpsKind: Provenance = p.anchor.tps.kind;
  let tokNote =
    rm.effectivePresetId === "turbo-v2" || rm.effectivePresetId === "turbo-v3"
      ? `${p.anchor.tokensPerRound.src} (Part II per-round token counts include the first token from prompt processing)`
      : p.anchor.tokensPerRound.src;
  let roundNote = `${p.anchor.roundMs.src} (${p.session}; ${p.promptScope})`;
  let tpsNote = `${p.anchor.tps.src} (${p.session})`;

  if (!matches) {
    if (matchesExp12Control) {
      roundMs = EXP12.mxfp8.ms.v;
      tokens = EXP12.mxfp8.tokens.v;
      tps = EXP12.mxfp8.tps.v;
      roundKind = "measured";
      tokKind = "measured";
      tpsKind = "measured";
      roundNote = `${EXP12.mxfp8.ms.src} (Exp 12 MXFP8 control arm)`;
      tokNote = `${EXP12.mxfp8.tokens.src} (Exp 12 MXFP8 control arm)`;
      tpsNote = `${EXP12.mxfp8.tps.src} (Exp 12 MXFP8 control arm)`;
    } else if (candArm !== null) {
      const arm = EXP10_CAND_ARMS[candArm];
      roundMs = arm.roundMs.v;
      tokens = arm.tokensPerRound.v;
      tps = arm.tps.v;
      roundKind = "measured";
      tokKind = "measured";
      tpsKind = "measured";
      roundNote = `${arm.roundMs.src} (${arm.label})`;
      tokNote = `${arm.tokensPerRound.src} (${arm.label})`;
      tpsNote = `${arm.tps.src} (${arm.label})`;
    } else if (
      (matchesExp12Nvfp4 || presetId === "exp12" || presetId === "exp12-mxfp8") &&
      rm.acceptedKind === "recorded-mean-illustrative" &&
      rm.acceptedTokensTarget !== null
    ) {
      const targetArm = rm.l2023Effective === "nvfp4" ? EXP12.nvfp4 : EXP12.mxfp8;
      roundMs = targetArm.ms.v;
      tokens = targetArm.tokens.v;
      tps = targetArm.tps.v;
      roundKind = "measured";
      tokKind = "measured";
      tpsKind = "measured";
      roundNote = `${targetArm.ms.src} (${rm.l2023Effective.toUpperCase()} arm)`;
      tokNote = `${targetArm.tokens.src} (${rm.l2023Effective.toUpperCase()} arm)`;
      tpsNote = `${targetArm.tps.src} (${rm.l2023Effective.toUpperCase()} arm)`;
    } else {
      roundMs = Math.max(floorMs, p.anchor.roundMs.v + ((bytes.total - anchorBytes.total) / bw) * 1000);
      roundKind = "modelled";
      roundNote = `Anchor ${p.anchor.roundMs.v.toFixed(2)} ms (${p.short}) + Δweight_bytes ÷ 329.1 GB/s (min floor ${floorMs.toFixed(1)} ms)`;

      if (rm.acceptedKind === "recorded-mean-illustrative" && rm.acceptedTokensTarget !== null) {
        tokens = rm.acceptedTokensTarget;
        tokKind = "modelled";
        tokNote = `Anchor × Exp 12 acceptance ratio (${EXP12.nvfp4.tokens.v.toFixed(3)} / ${EXP12.mxfp8.tokens.v.toFixed(3)})`;
        tps = (tokens / roundMs) * 1000;
        tpsKind = "modelled";
        tpsNote = `Modelled tokens (${tokens.toFixed(2)}) ÷ modelled round time (${roundMs.toFixed(2)} ms)`;
      } else if (!p.drafter && matchesAfter) {
        tokens = 1;
        tokKind = "derived";
        tokNote = "No drafter: 1 token per step";
        tps = 1000 / roundMs;
        tpsKind = "modelled";
        tpsNote = `1 token ÷ modelled round time (${roundMs.toFixed(2)} ms)`;
      } else {
        tokens = null;
        tps = null;
        tokKind = "unknown";
        tpsKind = "unknown";
        const reason =
          regime === "visual-diff"
            ? `Visual comparison (${after ? "After" : "Before"}) — select a milestone preset to inspect its measured tok/s`
            : `Unmeasured for this knob mix (physical cap ≤ ${rm.activeWidth} tok/rd); acceptance requires a hardware run`;
        tokNote = reason;
        tpsNote = `Throughput suppressed without measured acceptance (ref ${p.short}: ${p.anchor.tps.v.toFixed(2)} tok/s in ${p.anchor.roundMs.v.toFixed(2)} ms)`;
      }
    }
  }

  // Quality gate — strictly honor effectiveTier/effectiveAttn, never claim untested combinations are "measured"!
  const fails: string[] = [];
  if (rm.attnPrecEffective === "k8") {
    fails.push("8-bit k_proj: 14.9× KL at pos 4 (1.86× mean), lead +1.40 pts");
  }
  if (rm.attnPrecEffective === "broad8") {
    fails.push("naive_tb8 broad 8-bit reverses spotlight winner (−2.40 pts)");
  }
  if (rm.l2023Effective === "nvfp4") {
    fails.push("NVFP4 L20–23: ppl +0.532% > 0.50% gate at M=1; 21/22 tasks");
  }
  const hasShortlistCaveat = rm.draftHead.shortlistActive && cfg.shortlist === "49152";
  const matchesPairedArm =
    matchesExp12Control ||
    matchesExp12Nvfp4 ||
    ((presetId === "exp12" || presetId === "exp12-mxfp8") &&
      after &&
      rm.cfg.R === 8 &&
      rm.cfg.workload === "chat1" &&
      rm.cfg.dcut === "0.20" &&
      rm.cfg.attn === "qvgo8" &&
      rm.cfg.shortlist === "65536");

  let qualityVerdict: Telemetry["qualityVerdict"];
  let qualityKind: Provenance;
  let qualityStatus: Cell["status"];
  let qualityNote: string;

  const isExp10Base =
    p.drafter &&
    rm.cfg.R === 8 &&
    rm.cfg.workload === "chat1" &&
    rm.cfg.dcut === "off" &&
    rm.cfg.shortlist === "200058" &&
    rm.l2023Effective === "mxfp8";

  if (matches || matchesPairedArm || candArm !== null) {
    if (candArm !== null) {
      qualityVerdict = "Pass";
      qualityKind = "measured";
      qualityStatus = "pass";
      qualityNote =
        candArm === "bf16"
          ? "Candidate A (100% released BF16 attention + BF16 head + MegaMoE v3; unified_m3max.json)"
          : "Candidate B (shared 8-bit gs64 head + BF16 attention + MegaMoE v3; unified_m3max.json Exp 10 gate pass)";
    } else if (rm.l2023Effective === "mxfp8" && (presetId === "exp12" || presetId === "exp12-mxfp8")) {
      const mxfp = PRESETS["exp12-mxfp8"].quality;
      qualityVerdict = mxfp.verdict;
      qualityKind = "measured";
      qualityStatus = "pass";
      qualityNote = `${mxfp.numerical}; ${mxfp.perplexity}; tasks ${mxfp.tasks}; ${mxfp.greedy}`;
    } else if (rm.l2023Effective === "nvfp4" && (presetId === "exp12" || presetId === "exp12-mxfp8")) {
      const nvp = PRESETS.exp12.quality;
      qualityVerdict = nvp.verdict;
      qualityKind = "measured";
      qualityStatus = "fail";
      qualityNote = `${nvp.numerical}; ${nvp.perplexity}; tasks ${nvp.tasks}; ${nvp.greedy}`;
    } else {
      qualityVerdict = p.quality.verdict;
      qualityKind = "measured";
      qualityStatus = p.quality.verdict === "Pass" ? "pass" : p.quality.verdict === "Fail" ? "fail" : "warn";
      qualityNote = `${p.quality.numerical}; ${p.quality.perplexity}; tasks ${p.quality.tasks}; ${p.quality.greedy}`;
    }
  } else if (isExp10Base && rm.attnPrecEffective === "broad8") {
    qualityVerdict = "Fail";
    qualityKind = "measured";
    qualityStatus = "fail";
    qualityNote =
      "Exp 10 measured KL failure (naive_tb8: pos-4 KL 0.1929, reverses spotlight winner 12.67% vs 15.07%, −2.40 pts)";
  } else if (isExp10Base && rm.effectiveTier === "turbo" && rm.attnPrecEffective === "k8") {
    qualityVerdict = "Risk (KL)";
    qualityKind = "measured";
    qualityStatus = "warn";
    qualityNote =
      "Exp 10 spotlight probe (Cand C + k_proj 8b): preserves winner (+1.40 pts) but spikes pos-4 KL 14.9× (0.0675 vs 0.0045); full 22-task suite not run";
  } else if (
    p.drafter &&
    rm.effectiveTier === "turbo" &&
    rm.cfg.R === 8 &&
    rm.cfg.workload === "chat1" &&
    rm.cfg.dcut === "0.20" &&
    rm.attnPrecEffective === "qvgo8" &&
    rm.cfg.shortlist === "49152" &&
    rm.l2023Effective === "mxfp8" &&
    !fails.length
  ) {
    qualityVerdict = "Caveat";
    qualityKind = "measured";
    qualityStatus = "warn";
    qualityNote = SHORTLIST.greedyNote;
  } else if (fails.length) {
    qualityVerdict = "Risk (untested)";
    qualityKind = "unknown";
    qualityStatus = rm.attnPrecEffective === "k8" && rm.l2023Effective === "mxfp8" ? "warn" : "fail";
    qualityNote = `Full combination untested on ${p.short} (${rm.activeWidth} rows · D-Cut ${cfg.dcut} · shortlist ${cfg.shortlist}); measured component finding(s): ${fails.join("; ")}`;
  } else if (hasShortlistCaveat) {
    qualityVerdict = "Caution (untested)";
    qualityKind = "unknown";
    qualityStatus = "warn";
    qualityNote = `Exact combination untested; 49,152 shortlist carries ${SHORTLIST.greedyNote}`;
  } else {
    qualityVerdict = "Not tested";
    qualityKind = "unknown";
    qualityStatus = "neutral";
    qualityNote = `This combination (${rm.activeWidth} rows · ${rm.attnPrecEffective} · D-Cut ${cfg.dcut} · ${cfg.shortlist}) has no paired quality-gate run`;
  }

  const rowsUsed = rm.activeWidth;
  const activeRowsEff = rm.effectiveRows;
  const u = rm.uniqueExperts;
  const sl = scratchLayout(rowsUsed);
  const dcutTau = parseDcutTau(cfg.dcut);
  const dcutStr =
    rm.draft.drafterInvoked && dcutTau > 0
      ? rm.gpuRowSkip
        ? ` · D-Cut τ=${dcutTau.toFixed(2)} (${activeRowsEff.toFixed(2)}/${rowsUsed} eff rows, ${
            cfg.dcut === "0.20" ? DCUT_EMPIRICAL["0.20"].src : cfg.dcut === "0.25" ? DCUT_EMPIRICAL["0.25"].src : "canonical tree"
          })`
        : ` · D-Cut τ=${dcutTau.toFixed(2)} on tree (${rm.activeTreeRows}/${rowsUsed} kept; ${rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal"} executes all ${rowsUsed}/${rowsUsed} rows)`
      : "";

  const isTurboRender = rm.effectiveTier === "turbo";
  const dispatchValue = rm.dispatchLabel;
  const dispatchNote = isTurboRender
    ? `MegaMoESConvOp v3: ${DISPATCH_COUNTS.turbo} dispatches in ${DISPATCH_COUNTS.turboSteps} barrier-separated steps (bridge.cpp)`
    : rm.effectiveTier === "stock"
      ? `Stock MLX: ${DISPATCH_COUNTS.stockSingle} (R=1) or ~${DISPATCH_COUNTS.stockVerify} (verify) per visit (${DISPATCH_COUNTS.src}); ~7,000 launches/step overall`
      : rm.dispatchCountExact !== null
        ? `Fused Metal: ${DISPATCH_COUNTS.fused} launches per layer visit on R ≤ 8 fused_route path (${DISPATCH_COUNTS.src})`
        : `Fused Metal wide fallback (R·128=${rm.activeWidth * MODEL.experts} > 1,024): 7 fixed MoE ops + _route_ops (multiple MLX ops); exact Metal dispatch count unmeasured (8 launches applies to R ≤ 8 fused_route path)`;

  const scratchActive = isTurboRender;
  const bytesKind: Provenance = rm.activeWidth === 1 ? "derived" : "modelled";

  const cells: Cell[] = [
    {
      key: "bytes",
      label: "Est. weight vol / rd",
      value: fmtBytes(bytes.total),
      kind: bytesKind,
      note:
        `Distinct-expert weight volume estimate (excl. KV cache & repeated logical run_tile passes): MoE ${fmtBytes(
          bytes.moe,
        )} (${u.kind}) + attn ${fmtBytes(bytes.attn)} + router ${fmtBytes(bytes.router)} + loop_ctrl ${fmtBytes(
          bytes.ctrl,
        )} + head ${fmtBytes(bytes.head)}${
          rm.draft.drafterInvoked
            ? ` + drafter ${fmtBytes(bytes.drafter)} + draft_head ${fmtBytes(bytes.draftHead)}${
                rm.draftHead.shortlistActive
                  ? ` (base shortlist; +0..2,048 OOV prompt rows add ≤ +${fmtBytes(rm.draftHead.maxExtraBytes)})`
                  : rm.draftHead.shortlistRequestedButInactive
                    ? " (full 201,024-row Q8 draft copy; shortlist requires Turbo)"
                    : ""
              }`
            : p.drafter
              ? ` (drafter bypassed at R=1: 0 B read; ${fmtBytes(rm.residentDrafterBytes)} resident)`
              : ""
        } = ${fmtBytes(bytes.total)} · roofline floor ${floorMs.toFixed(1)} ms at 329.1 GB/s`,
    },
    {
      key: "launch",
      label: "MoE dispatches / visit",
      value: dispatchValue,
      kind: rm.dispatchCountKind,
      note: dispatchNote,
    },
    {
      key: "experts",
      label: "Unique experts lit",
      value: `${u.v.toFixed(2)} / ${Math.round(8 * activeRowsEff)}`,
      kind: u.kind,
      note:
        (u.kind === "measured"
          ? `Exp 13, R = 8, dcut off (${WORKLOADS[cfg.workload].label})`
          : u.kind === "derived"
            ? "One row: 8 distinct routes"
            : `Pool model anchored at Exp 13 R = 8 (${WORKLOADS[cfg.workload].label})`) + dcutStr,
    },
    {
      key: "scratch",
      label: "Scratch extent",
      value: scratchActive ? `${fmtInt(sl.end)} B` : "none",
      kind: "derived",
      note: scratchActive
        ? `${(sl.end / 1024).toFixed(0)} KiB of ${fmtInt(1_478_656)} B shared allocation (bridge.cpp says ~722 KB at R ≤ 8; cache residency unmeasured)`
        : "MLX temporaries, no shared scratch buffer",
    },
    {
      key: "round",
      label: "Round time",
      value: `${roundMs.toFixed(2)} ms`,
      kind: roundKind,
      note: roundNote,
    },
    {
      key: "tokens",
      label: "Tokens / round",
      value: tokens !== null ? tokens.toFixed(2) : "—",
      kind: tokKind,
      note: tokNote,
    },
    {
      key: "tps",
      label: "Net throughput",
      value: tps !== null ? `${tps.toFixed(2)} tok/s` : "— (unmeasured)",
      kind: tpsKind,
      note: tpsNote,
    },
    {
      key: "gate",
      label: "Quality gate",
      value: qualityVerdict,
      kind: qualityKind,
      note: qualityNote,
      status: qualityStatus,
    },
  ];

  return {
    regime,
    cells,
    roundMs,
    tokensPerRound: tokens,
    tps,
    matchesPreset: matches,
    bytes,
    floorMs,
    qualityVerdict,
  };
}

// ───────────── round timeline: schematic sequence pacing (per-stage wall-clock ms unmeasured across presets)
export interface Stage {
  id: "draft" | "layers" | "head";
  t0: number;
  t1: number;
}
export interface VisitSlice {
  visit: number;
  layer: number;
  t0: number;
  tAttn: number; // end of attention part
  tRoute: number;
  tUpGate: number;
  tSwiglu: number;
  tDown: number;
  t1: number; // end of combine
}
export interface RoundPlan {
  total: number;
  stages: Stage[];
  visits: VisitSlice[];
}

export function roundPlan(roundMs: number, drafter: boolean, _cfg?: Pick<Config, "l2023">): RoundPlan {
  const draftShare = drafter ? 0.12 : 0;
  const headShare = 0.12;
  const layersShare = 1 - draftShare - headShare;
  const tDraft = roundMs * draftShare;
  const tLayers = roundMs * layersShare;
  const stages: Stage[] = [];
  if (drafter) stages.push({ id: "draft", t0: 0, t1: tDraft });
  stages.push({ id: "layers", t0: tDraft, t1: tDraft + tLayers });
  stages.push({ id: "head", t0: tDraft + tLayers, t1: roundMs });

  const visits: VisitSlice[] = [];
  VISITS.forEach((layer, i) => {
    const t0 = tDraft + (i * tLayers) / VISITS.length;
    const t1 = i === VISITS.length - 1 ? tDraft + tLayers : tDraft + ((i + 1) * tLayers) / VISITS.length;
    const span = t1 - t0;
    const tAttn = t0 + span * 0.25;
    const tRoute = tAttn + span * 0.07;
    const tUpGate = tRoute + span * 0.34;
    const tSwiglu = tUpGate + span * 0.08;
    const tDown = tSwiglu + span * 0.18;
    visits.push({ visit: i, layer, t0, tAttn, tRoute, tUpGate, tSwiglu, tDown, t1 });
  });
  return { total: roundMs, stages, visits };
}

export const STEP_NAMES = ["Draft", "Attention", "Route", "Up/Gate", "SwiGLU", "Down", "Combine+SConv", "Head verify"] as const;
export type StepName = (typeof STEP_NAMES)[number];

export function stepAt(plan: RoundPlan, t: number): { step: number; visit: VisitSlice | null } {
  const draft = plan.stages.find((s) => s.id === "draft");
  if (draft && t < draft.t1) return { step: 0, visit: null };
  const head = plan.stages.find((s) => s.id === "head")!;
  if (t >= head.t0) return { step: 7, visit: null };
  const v = plan.visits.find((x) => t >= x.t0 && t < x.t1) ?? plan.visits[plan.visits.length - 1]!;
  const step = t < v.tAttn ? 1 : t < v.tRoute ? 2 : t < v.tUpGate ? 3 : t < v.tSwiglu ? 4 : t < v.tDown ? 5 : 6;
  return { step, visit: v };
}

export function stepStart(plan: RoundPlan, step: number, current: VisitSlice | null): number {
  const v = current ?? plan.visits[0]!;
  switch (step) {
    case 0:
      return plan.stages[0]!.t0;
    case 1:
      return v.t0;
    case 2:
      return v.tAttn;
    case 3:
      return v.tRoute;
    case 4:
      return v.tUpGate;
    case 5:
      return v.tSwiglu;
    case 6:
      return v.tDown;
    default:
      return plan.stages[plan.stages.length - 1]!.t0;
  }
}

export interface TimelineEvent {
  /** Phase interval start used by step navigation so Next/Prev match the displayed phase at any slider position. */
  readonly start?: number;
  readonly t: number;
  readonly label: string;
}

/** Ordered timeline events across the full active window (places events cleanly inside boundaries for lossless URL restore). */
export function buildTimelineEvents(plan: RoundPlan, w0: number, w1: number, drafter: boolean): TimelineEvent[] {
  const events: TimelineEvent[] = [];
  const span = w1 - w0;
  const inside = (a: number, b: number) => a + Math.min(0.002, Math.max(1e-4, (b - a) * 0.1));
  const atWindowStart = (a: number) => !events.length && Math.abs(a - w0) <= 1e-4;
  if (drafter && plan.stages[0]?.id === "draft") {
    const s = plan.stages[0];
    if (s.t0 >= w0 - 1e-4 && s.t0 <= w1 - 1e-4) {
      const a = Math.max(w0, s.t0);
      events.push({ start: a, t: atWindowStart(a) ? w0 : inside(a, s.t1), label: "Draft & D-Cut" });
    }
  }
  const singleVisitFocus = span < plan.total * 0.2;
  for (const v of plan.visits) {
    if (v.t1 < w0 + 1e-4 || v.t0 > w1 - 1e-4) continue;
    if (singleVisitFocus) {
      const sub: [number, number, string][] = [
        [v.t0, v.tAttn, `L${v.layer} Attention`],
        [v.tAttn, v.tRoute, `L${v.layer} Route`],
        [v.tRoute, v.tUpGate, `L${v.layer} Up/Gate`],
        [v.tUpGate, v.tSwiglu, `L${v.layer} SwiGLU`],
        [v.tSwiglu, v.tDown, `L${v.layer} Down`],
        [v.tDown, v.t1, `L${v.layer} Combine+SConv`],
      ];
      for (const [a, b, label] of sub) {
        if (a >= w0 - 1e-4 && a <= w1 - 1e-4) {
          const start = Math.max(w0, a);
          events.push({ start, t: atWindowStart(start) ? w0 : inside(start, b), label });
        }
      }
    } else {
      // Full-round pipeline stepping: key milestones (entry, core pass 1..3, exit) plus every visit start
      const tag = v.visit === 0 ? "Entry L0" : v.visit === 6 ? "Core p1 L6" : v.visit === 18 ? "Core p2 L6" : v.visit === 30 ? "Core p3 L6" : v.visit === 42 ? "Exit L18" : `Visit ${v.visit + 1} (L${v.layer})`;
      const start = Math.max(w0, v.t0);
      events.push({ start, t: atWindowStart(v.t0) ? w0 : inside(v.t0, v.t1), label: tag });
    }
  }
  const head = plan.stages[plan.stages.length - 1]!;
  if (head.t0 >= w0 - 1e-4 && head.t0 < w1 - 1e-4) {
    const start = Math.max(w0, head.t0);
    events.push({ start, t: atWindowStart(head.t0) ? w0 : inside(head.t0, head.t1), label: "Head verify" });
  }
  if (!events.length) {
    for (let k = 0; k < 5; k++) events.push({ start: w0 + (span * k) / 5, t: w0 + (span * k) / 5, label: `Step ${k + 1}/5` });
  }
  return events;
}

/** Shared helper deriving up_proj vs down_proj phase from timeline step across 3D and WebGL-fallback hosts. */
export function moeProjectionAt(plan: RoundPlan | undefined, t: number): "up" | "down" {
  if (!plan) return "up";
  return stepAt(plan, t).step >= 5 ? "down" : "up";
}

export interface MoeTileState {
  readonly phase: "up" | "down";
  readonly step: number;
  readonly progress: number;
  readonly litTile: number;
  readonly tileY: number;
  readonly litSlice: number;
}

/** Shared timeline->active-tile & K-slice cadence used across 3D rendering, fallback inspectors, and live HUD pin refresh. */
export function moeTileStateAt(plan: RoundPlan | undefined, t: number, fmt: ExpertFormat): MoeTileState {
  if (!plan) return { phase: "up", step: 0, progress: 0, litTile: -1, tileY: 12, litSlice: -1 };
  const { step, visit } = stepAt(plan, t);
  const phase: "up" | "down" = step >= 5 ? "down" : "up";
  let p = 0;
  if (visit) {
    if (step === 2) p = (t - visit.tAttn) / Math.max(1e-6, visit.tRoute - visit.tAttn);
    else if (step === 3) p = (t - visit.tRoute) / Math.max(1e-6, visit.tUpGate - visit.tRoute);
    else if (step === 5) p = (t - visit.tSwiglu) / Math.max(1e-6, visit.tDown - visit.tSwiglu);
    else if (step === 6) p = (t - visit.tDown) / Math.max(1e-6, visit.t1 - visit.tDown);
  }
  const progress = Math.min(0.9999, Math.max(0, p));
  const working = Boolean(visit) && (step === 3 || step === 5);
  const nVal = phase === "up" ? 1152 : 2304;
  const kVal = phase === "up" ? 2304 : 1152;
  const nT = nVal / 8;
  const litTile = working ? Math.min(nT - 1, Math.floor(progress * nT)) : -1;
  const slices = tileGeometry(fmt.bits, kVal, fmt.gs).slices;
  const litSlice = working ? Math.min(slices - 1, Math.floor((progress * slices * 1.5) % slices)) : -1;
  return { phase, step, progress, litTile, tileY: litTile >= 0 ? litTile : 12, litSlice };
}

/** Return an inclusive upper bound strictly inside `[a, b)` so timeline endpoints stay inside the selected visit/step. */
export function inclusiveWindowEnd(a: number, b: number): number {
  const span = Math.max(0, b - a);
  if (span <= 0) return a;
  const eps = Math.min(span * 1e-4, Math.max(1e-6, Math.abs(b) * 1e-9));
  return Math.max(a, b - eps);
}
