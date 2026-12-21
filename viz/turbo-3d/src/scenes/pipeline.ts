import * as THREE from "three";
import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import type { Role } from "../core/theme";
import type { PipelineFocus } from "../data/phases";
import type { Key, State } from "../core/state";
import {
  DISPATCH_COUNTS,
  MODEL,
  SCRATCH,
  drafterBytes,
  expertBytes,
  fmtBytes,
  fmtInt,
  scratchLayout,
} from "../data/facts";
import { PRESETS } from "../data/presets";
import {
  COMBINE_SCONV_EQ,
  DFLASH2_SPEC,
  MOE_EXEC_TIER_META,
  NON_TURBO_COMBINE_EQ,
  ROUTE_MAX_THREADS,
  TARGET_HEAD_SPEC,
  VISIT_PASS,
  effectiveBenchmarkMeta,
  projPrecTag,
  resolveAttnPacking,
  targetHeadEqHtml,
  type RoundModel,
} from "../data/roundModel";
import {
  HEAD_BF16,
  HEAD_FP32,
  HEAD_Q8,
  VISITS,
  attnBytesPerVisit,
  buildTimelineEvents,
  layerFormat,
  stepAt,
  type RoundPlan,
} from "../data/telemetry";
import { clamp01, lerp, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

// Mode 1 — End-to-end speculative verification round through the M3 Max GPU:
// static weights stream from Unified Memory into GPU Stage A (Dequant d[VPT]), meet incoming x in
// Stage B (SIMD MAC), write intermediates through Stage C (L2/SLC scratch HDR|UP||GATE|HID|DOWN or DRAM spill),
// and return via Stage D (Writeback h') back onto the looped spine (0–5 → 6–17 ×3 → 18–23) and lm_head.

const DRAFT_X = -15.6;
const HEAD_X = 11.6;
const ACC_X = 13.6;
const GPU_Z = 0;
const ease = (x: number) => (x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2);

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vD = new THREE.Vector3();

const PROJ_NAMES = ["Q", "Gate", "V", "K", "R", "Sink", "O"] as const;
const SCRATCH_SLAB_INFO = [
  { id: "HDR", role: "4,096 B route header (EIDS | SRC | ORDER | WTS | RUNS | COUNT)", eq: "top8(σ+b) → RUNS[e, first, count]" },
  { id: "UP", role: "up_proj output, 8R × 1,152 bf16 (parallel with GATE, no barrier)", eq: "UP = W_up · x" },
  { id: "GATE", role: "gate_proj output, 8R × 1,152 bf16 (parallel with UP, no barrier)", eq: "GATE = W_gate · x" },
  { id: "HID", role: "Softcapped SwiGLU output, 8R × 1,152 bf16", eq: "HID = 4·tanh(G/4)·σ(G) · 25·tanh(U/25)" },
  { id: "DOWN", role: "down_proj output, 8R × 2,304 bf16 before combine+sconv", eq: "DOWN = W_down · HID" },
] as const;

export function pipelineScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let bank: BoxField; // 0–23 expert layers, 24–28 drafter layers, 29 lm_head, 30 bank floor
  let layers: BoxField; // 0–23 physical layer blocks
  let attn: BoxField; // 0–23 attention caps
  let gpu: BoxField; // 0 die outline, 1 Dequant d[VPT], 2 Scale caps, 3..34 SIMD slots, 35..39 L2 scratch (or 35 DRAM spill), 40 Writeback h', 41 L2 tray
  let draft: BoxField; // 0–4 drafter layers, 5 shortlist hull, 6 shortlist active slice, 7–22 tree nodes
  let mask: BoxField; // 16 row_mask cells
  let head: BoxField; // 0 verify slab, 1–8 accepted tokens
  let pk: BoxField; // 0..15 weight bus ↑, 16..23 activation feed ↑, 24..31 writeback return ↓
  let tok: BoxField; // R token rows travelling the spine
  let detail: BoxField; // 0–6 attention projections, 7–134 expert plates of selected layer
  let lines: LineBatch;
  const L = {} as {
    bank: Label;
    gpu: Label;
    gpuDeq: Label;
    gpuSimd: Label;
    gpuScratch: Label;
    gpuOut: Label;
    draft: Label;
    draftTree: Label;
    mask: Label;
    pro: Label;
    core: Label;
    tail: Label;
    head: Label;
    acc: Label;
    stage: Label;
    detail: Label;
  };
  const LD: Label[] = []; // labels for clicked layer detail (Q..O)
  const LDraft: Label[] = []; // close-up draft token labels (zoom revealed)
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let selected = -1;
  let litLayer = -1;
  let litAttn = -1;
  let activeVisit = -1;
  let lastT = 0;
  let layoutVer = 0;
  let lastStageSig = "";

  const roundFor = (_sNow: State = st, metaNow?: SceneMetaCtx): RoundModel =>
    metaNow?.round() ?? ctx?.round();
  const drafter = (rm: RoundModel = roundFor()) => rm.preset.drafter;
  const effectiveTurbo = (rm: RoundModel = roundFor()) => rm.effectiveTier === "turbo";
  const rows = (rm: RoundModel = roundFor()) => rm.activeWidth;
  const dx = () => lerp(0.62, 0.86, ex);
  const gap = () => lerp(0.85, 1.55, ex);
  const lx = (l: number) => {
    const span = 23 * dx() + 2 * gap();
    return -span / 2 - 1.2 + l * dx() + (l >= 6 ? gap() : 0) + (l >= 18 ? gap() : 0);
  };
  const bankY = () => lerp(-4.7, -6.7, ey);
  const gpuY = () => lerp(4.9, 6.9, ey);
  const lane = (visit: number) => {
    if (visit < 6 || visit >= 42) return 0;
    const p = Math.floor((visit - 6) / 12);
    return (p - 1) * lerp(0.95, 1.8, ez);
  };
  const isGlobal = (l: number) => (MODEL.globalLayers as readonly number[]).includes(l);

  const activeAttnPrec = (rm: RoundModel = roundFor()) => rm.attnPrecEffective;
  const rmHeadBytes = (rm: RoundModel) => (rm.headMode === "fp32" ? HEAD_FP32 : rm.headMode === "q8" ? HEAD_Q8 : HEAD_BF16);
  const headBytes = (rm: RoundModel = roundFor()) => rmHeadBytes(rm);

  const currentStep = (meta?: SceneMetaCtx) => {
    const planNow = meta?.plan() ?? ctx?.plan();
    const tNow = meta ? meta.t() : ctx ? ctx.t() : lastT;
    return planNow ? stepAt(planNow, tNow) : { step: 0, visit: null };
  };

  type ScratchJumpStep = "route" | "upgate" | "swiglu" | "down" | "combine";

  function jumpToScene(
    targetScene: "moe-cube" | "attn-pack" | "scratch" | "vocab",
    layerNum: number,
    meta?: SceneMetaCtx,
    scratchStep?: ScratchJumpStep,
    vocabPhase?: "draft" | "verify",
  ) {
    const curOpts = meta?.state().opts ?? ctx?.store.s.opts ?? {};
    const nav = (patch: Partial<State>) => {
      // Object links open arbitrary scenes outside the guided lens selection.
      if ((meta?.state() ?? ctx?.store.s)?.mode === "phase") {
        patch.mode = "sandbox";
        patch.opts = { ...curOpts, ...patch.opts };
        delete patch.opts["pipeline.focus"];
      }
      if (meta) meta.navigate(patch);
      else ctx?.store.set(patch);
    };
    if (targetScene === "scratch") {
      const planNow = meta?.plan() ?? ctx?.plan();
      const l3 = planNow?.visits.find((x) => x.layer === 3) ?? planNow?.visits[0];
      const inside = (a: number, b: number) => a + Math.min((b - a) * 0.5, Math.max(2e-4, Math.min(1e-3, (b - a) * 0.25)));
      const targetT = l3
        ? scratchStep === "upgate"
          ? inside(l3.tRoute, l3.tUpGate)
          : scratchStep === "swiglu"
            ? inside(l3.tUpGate, l3.tSwiglu)
            : scratchStep === "down"
              ? inside(l3.tSwiglu, l3.tDown)
              : scratchStep === "combine"
                ? inside(l3.tDown, l3.t1)
                : l3.tAttn
        : undefined;
      nav({
        scene: "scratch",
        viewIdx: undefined,
        pinKey: undefined,
        opts: { ...curOpts, "scratch.variant": "v3" },
        ...(targetT !== undefined ? { tMs: targetT, playing: false } : { tMs: undefined }),
      });
      return;
    }
    if (targetScene === "vocab") {
      const curState = meta ? meta.state() : ctx?.store.s;
      const curPlaying = curState?.playing ?? false;
      const planNow = meta?.plan() ?? ctx?.plan();
      const rmNow = meta?.round() ?? ctx?.round();
      const curT = meta ? meta.t() : ctx ? ctx.t() : 0;
      const svNow = currentStep(meta);
      const effPhase = vocabPhase ?? (svNow.step === 7 ? "verify" : svNow.step === 0 ? "draft" : undefined);
      const headStage = planNow?.stages[planNow.stages.length - 1];
      const draftStage = planNow?.stages[0];
      const hasD = rmNow ? rmNow.draft.drafterInvoked : Boolean(curState && PRESETS[curState.preset].drafter && curState.R > 1);
      if (effPhase === "verify" && headStage) {
        const targetT =
          curT >= headStage.t0 && curT <= headStage.t1
            ? curT
            : headStage.t0 + Math.min(0.002, (headStage.t1 - headStage.t0) * 0.1);
        nav({ scene: "vocab", viewIdx: undefined, pinKey: undefined, tMs: targetT, playing: false });
        return;
      }
      if (!curPlaying && planNow) {
        const minT = hasD ? 0 : (headStage?.t0 ?? 0);
        const targetT =
          effPhase === "draft" && hasD && draftStage
            ? curT >= draftStage.t0 && curT < draftStage.t1
              ? curT
              : draftStage.t0
            : Math.min(planNow.total, Math.max(minT, curT));
        nav({ scene: "vocab", viewIdx: undefined, pinKey: undefined, tMs: targetT, playing: false });
        return;
      }
      nav({ scene: "vocab", viewIdx: undefined, pinKey: undefined, tMs: undefined });
      return;
    }
    const sv = currentStep(meta);
    const visitIdx = sv.visit ? sv.visit.visit : activeVisit;
    const optKey = targetScene === "moe-cube" ? "moe-cube.layer" : "attn-pack.layer";
    const passKey = targetScene === "moe-cube" ? "moe-cube.pass" : "attn-pack.pass";
    const passNum =
      visitIdx >= 0 && VISITS[visitIdx] === layerNum
        ? VISIT_PASS[visitIdx] ?? 1
        : layerNum < 6 || layerNum >= 18
          ? 1
          : 2;
    let cubeTimePatch: { tMs: number | undefined; playing?: boolean } = { tMs: undefined };
    const curPlaying = meta ? meta.state().playing : ctx ? ctx.store.s.playing : false;
    const planNow = meta?.plan() ?? ctx?.plan();
    const vTarget = planNow
      ? planNow.visits.find(
          (x) => x.layer === layerNum && (layerNum < 6 || layerNum > 17 || VISIT_PASS[x.visit] === passNum),
        ) ?? planNow.visits.find((x) => x.layer === layerNum)
      : undefined;
    if (targetScene === "moe-cube") {
      if (vTarget && sv.step >= 5) {
        cubeTimePatch = { tMs: (vTarget.tSwiglu + vTarget.tDown) * 0.5, playing: false };
      } else if (vTarget && (sv.step === 3 || sv.step === 4)) {
        cubeTimePatch = { tMs: (vTarget.tRoute + vTarget.tUpGate) * 0.5, playing: false };
      } else if (vTarget && !curPlaying) {
        cubeTimePatch = { tMs: vTarget.tAttn, playing: false };
      }
    } else if (targetScene === "attn-pack" && vTarget && !curPlaying) {
      cubeTimePatch = { tMs: vTarget.t0, playing: false };
    }
    nav({
      scene: targetScene,
      viewIdx: undefined,
      pinKey: undefined,
      ...cubeTimePatch,
      opts: {
        ...curOpts,
        [optKey]: String(layerNum),
        [passKey]: String(passNum),
        ...(targetScene === "moe-cube" ? { "moe-cube.scale": "full" } : {}),
      },
    });
  }

  // ───────────── layout
  let focus: PipelineFocus = "all";
  const showGpu = () => focus === "all" || focus === "moe" || focus === "overhead";
  const showSpine = () => showGpu() || focus === "attn";
  const showDraft = () => focus === "all" || focus === "drafter" || focus === "ceiling";
  const showHead = () => focus === "all" || focus === "head" || focus === "overhead";
  const showOutput = () => showHead() || showDraft();

  // Both layout and animation must use the same limits. A zero input stays hidden.
  function limit(field: BoxField, i: number): number {
    if (focus === "all") return 1;
    if (field === gpu || field === pk) return showGpu() ? 1 : 0.10;
    if (field === tok) return focus === "drafter" ? 1 : 0.10;
    if (field === draft || field === mask || (field === bank && i >= 24 && i < 29)) {
      if (focus === "overhead") return 0;
      if (focus === "ceiling") return field === draft && i >= 7 ? 1 : 0.10;
      return focus === "drafter" ? 1 : 0.10;
    }
    if (field === head) return (i === 0 ? showHead() : showOutput()) ? 1 : 0.10;
    if (field === bank && i === 29) return showHead() ? 1 : 0.10;
    if (field === bank && i === 30) return 0.07;
    if (focus === "ceiling" && i >= 20 && field !== attn) return 1;
    if (field === attn) return focus === "attn" ? 1 : 0.10;
    if (focus === "overhead") return i === litLayer ? 1 : 0.14;
    return focus === "moe" ? 1 : 0.11;
  }

  function alpha(field: BoxField, i: number, value: number, immediate = false) {
    field.alpha(i, Math.min(value, limit(field, i)), immediate);
  }

  function paint(field: BoxField, i: number, fill: Role, edge: Role, strength: number) {
    if (limit(field, i) === 1) field.paint(i, fill, edge, strength);
    else field.paint(i, "slab", "muted", 0.42);
  }

  function setFocus(value: string | undefined) {
    const next = value === "overhead" || value === "drafter" || value === "ceiling" ||
      value === "moe" || value === "attn" || value === "head" ? value : "all";
    if (next === focus) return;
    focus = next;
    selected = -1;
    // Three forces opaque fragments to alpha 1. Enable blending only for dimmed fields.
    for (const field of [mask, pk, tok]) {
      const material = field.mesh.material as THREE.MeshStandardMaterial;
      const blend = limit(field, 0) < 1;
      if (material.transparent !== blend) {
        material.transparent = blend;
        material.depthWrite = !blend;
        material.needsUpdate = true;
      }
    }
  }

  function layout() {
    layoutVer++;
    lastStageSig = "";
    const rm = ctx.round();
    const cfg = rm.cfg;
    const by = bankY();
    const dBytes = drafterBytes(rm.drafterQ8);
    const ab = attnBytesPerVisit(activeAttnPrec(rm));
    const exactBf16 = attnBytesPerVisit("bf16");
    const on = drafter(rm);
    const hb = headBytes(rm);

    litLayer = -1;
    litAttn = -1;
    let maxBankH = (hb / 1e9) * 2.05;
    for (let l = 0; l < 24; l++) {
      const b = 128 * expertBytes(layerFormat(l, cfg));
      const h = (b / 1e9) * 2.05;
      if (h > maxBankH) maxBankH = h;
      bank.set(l, lx(l), by + h / 2, 0, dx() * 0.72, h, 1.4);
      const ceilHot = focus === "ceiling" && l >= 20;
      const ceilRole = rm.l2023Effective === "nvfp4" ? "crimson" : "teal";
      alpha(bank, l, ceilHot ? 0.86 : 0.28);
      paint(
        bank,
        l,
        ceilHot ? ceilRole : layerFormat(l, cfg).bits === 8 ? "inkSoft" : "slab",
        ceilHot ? ceilRole : "inkSoft",
        ceilHot ? 0.95 : 0.9,
      );
    }
    for (let d = 0; d < 5; d++) {
      const h = (dBytes / 5 / 1e9) * 2.05;
      bank.set(24 + d, DRAFT_X + d * 0.55, by + h / 2, 0, 0.4, h, 1.1);
      alpha(bank, 24 + d, on ? 0.22 : 0);
      paint(bank, 24 + d, rm.drafterQ8 ? "teal" : "slab", "hair", 0.9);
    }
    const hh = (hb / 1e9) * 2.05;
    bank.set(29, HEAD_X, by + hh / 2, 0, 0.7, hh, 1.4);
    alpha(bank, 29, 0.24);
    paint(bank, 29, hb === HEAD_Q8 ? "teal" : "slab", "hair", 0.9);
    bank.set(30, -1.2, by - 0.08, 0, 32, 0.05, 3.8);
    alpha(bank, 30, 0.08);
    paint(bank, 30, "slab", "hair", 0.6);

    // spine
    for (let l = 0; l < 24; l++) {
      const fm = layerFormat(l, cfg);
      const depth = fm.bits === 8 ? 2.9 : 1.7;
      layers.set(l, lx(l), 0, 0, dx() * 0.55, 2.4, depth);
      const ceilHot = focus === "ceiling" && l >= 20;
      const ceilRole = rm.l2023Effective === "nvfp4" ? "crimson" : "teal";
      alpha(layers, l, ceilHot ? 0.92 : 0.30);
      paint(
        layers,
        l,
        ceilHot ? ceilRole : "slab",
        ceilHot ? "ink" : isGlobal(l) ? "ink" : "inkSoft",
        ceilHot ? 0.95 : 0.72,
      );
      const ah = (ab / exactBf16) * 0.64;
      attn.set(l, lx(l), 1.2 + 0.08 + ah / 2, 0, dx() * 0.55, ah, depth);
      alpha(attn, l, 0.34);
      paint(attn, l, activeAttnPrec(rm) === "bf16" ? "slab" : "ochre", "hair", 0.8);
    }

    // GPU 4-Stage Pipeline: Dequant -> SIMD MAC -> L2/SLC Scratch (or DRAM Spill) -> Writeback
    const gy = gpuY();
    const turbo = effectiveTurbo(rm);
    const R = rows(rm);
    gpu.set(0, -1.2, gy, GPU_Z, 14.8, 2.05, 3.2);
    alpha(gpu, 0, 0.045);
    paint(gpu, 0, "slab", "muted", 0.8);

    // Stage A · Dequant + Scale Caps
    gpu.set(1, -7.35, gy - 0.14, GPU_Z, 1.35, 1.05, 1.75);
    alpha(gpu, 1, 0.65);
    paint(gpu, 1, "inkSoft", "ink", 0.75);
    gpu.set(2, -7.35, gy + 0.56, GPU_Z, 1.35, 0.24, 1.75);
    alpha(gpu, 2, 0.88);
    paint(gpu, 2, "ochre", "ink", 0.65);

    // Stage B · SIMD Compute Array (2×16 persistent slots in Turbo, 1×8 in non-Turbo)
    const slotsShown = turbo ? Math.min(32, rm.gridSlots) : 8;
    for (let i = 0; i < 32; i++) {
      if (i < slotsShown) {
        if (turbo) {
          const r = Math.floor(i / 16);
          const col = i % 16;
          gpu.set(3 + i, -5.75 + col * 0.35, gy + (r === 0 ? 0.34 : -0.34), GPU_Z, 0.25, 0.25, 0.42);
        } else {
          gpu.set(3 + i, -5.1 + i * 0.58, gy - 0.15, GPU_Z, 0.36, 0.36, 0.48);
        }
        alpha(gpu, 3 + i, 0.55);
        paint(gpu, 3 + i, "slab", "hair", 0.7);
      } else {
        gpu.hide(3 + i);
      }
    }

    // Stage C · L2/SLC Scratch Sub-Slabs (Turbo) OR DRAM Temp Spill (Stock / Fused)
    const sl = scratchLayout(R);
    if (turbo) {
      const scaleSpan = 0.62 + 0.38 * clamp01(sl.end / SCRATCH.TOTAL);
      const avail = 3.3 * scaleSpan;
      const xStart = 0.35;
      const wHdr = 0.36;
      const wUpGate = avail * 0.28;
      const wHid = avail * 0.22;
      const wDown = avail * 0.34;
      const xUpGate = xStart + 0.44 + wUpGate / 2;
      const xHid = xUpGate + wUpGate / 2 + 0.08 + wHid / 2;
      const xDown = xHid + wHid / 2 + 0.08 + wDown / 2;
      gpu.set(35, xStart + wHdr / 2, gy - 0.04, GPU_Z, wHdr, 0.9, 1.55);
      gpu.set(36, xUpGate, gy + 0.22, GPU_Z, wUpGate, 0.4, 1.55);
      gpu.set(37, xUpGate, gy - 0.26, GPU_Z, wUpGate, 0.4, 1.55);
      gpu.set(38, xHid, gy - 0.04, GPU_Z, wHid, 0.9, 1.55);
      gpu.set(39, xDown, gy - 0.04, GPU_Z, wDown, 0.9, 1.55);
      for (let k = 0; k < 5; k++) {
        alpha(gpu, 35 + k, 0.72);
        paint(gpu, 35 + k, k === 0 ? "ochre" : "slab", "ink", 0.65);
      }
      gpu.set(41, 2.15, gy - 0.72, GPU_Z, 3.85, 0.08, 1.8);
      alpha(gpu, 41, 0.22);
      paint(gpu, 41, "ochre", "hair", 0.5);
    } else {
      gpu.set(35, 2.15, gy - 0.08, GPU_Z, 3.1, 0.56, 1.25);
      alpha(gpu, 35, 0.42);
      paint(gpu, 35, "crimson", "crimson", 0.85);
      for (let k = 1; k < 5; k++) gpu.hide(35 + k);
      gpu.hide(41);
    }

    // Stage D · Output Writeback
    gpu.set(40, 5.05, gy - 0.08, GPU_Z, 1.25, 1.05, 1.75);
    alpha(gpu, 40, 0.58);
    paint(gpu, 40, "inkSoft", "ink", 0.75);

    // drafter (resident checkpoint when on), shortlist, canonical tree (active only when R > 1)
    const activeD = rm.draft.drafterInvoked;
    for (let d = 0; d < 5; d++) {
      draft.set(d, DRAFT_X + d * 0.55, 0, 0, 0.38, 1.9, 1.1);
      alpha(draft, d, on ? (activeD ? 0.35 : 0.14) : 0);
      paint(draft, d, "slab", "hair", 0.9);
    }
    const fullH = 4.6;
    const sh = rm.draftHead.shortlistActive ? (rm.draftHead.projectedRows / MODEL.vocab) * fullH : fullH;
    draft.set(5, DRAFT_X + 3.3, 0, 0, 0.3, fullH, 1.1);
    alpha(draft, 5, on ? (activeD ? 0.06 : 0.02) : 0);
    paint(draft, 5, "slab", "hair", 0.6);
    draft.set(6, DRAFT_X + 3.3, -fullH / 2 + sh / 2, 0, 0.31, sh, 1.12);
    alpha(draft, 6, on ? (activeD ? 0.8 : 0.16) : 0);
    paint(draft, 6, rm.draftHead.shortlistActive ? "teal" : "slab", "ink", 0.6);

    rm.tree.forEach((n, i) => {
      const sibs = rm.tree.filter((m) => m.depth === n.depth);
      const k = sibs.indexOf(n);
      const x = DRAFT_X + 4.2 + n.depth * 0.64;
      const y = -(k - (sibs.length - 1) / 2) * 0.42 + 0.2;
      const visible = activeD && i < R;
      draft.set(7 + i, x, y, 0, 0.22, 0.22, 0.22);
      alpha(draft, 7 + i, visible ? (n.keep ? 1 : 0.38) : 0);
      paint(draft, 7 + i, i === 0 ? "ink" : n.keep ? "inkSoft" : "crimson", n.keep ? "hair" : "crimson", 0.6);
      const dl = LDraft[i];
      if (dl) {
        dl.setHtml(i === 0 ? `<b>${n.token}</b> <span class="m">prev</span>` : `<b>${n.token}</b>`);
        dl.setAt([x, y + (k % 2 === 0 ? 0.28 : -0.28), 0.15], null);
        dl.el.classList.toggle("acc-crimson", !n.keep);
        dl.show(showDraft() && activeD && i < R && i < 8);
      }
    });
    for (let i = 0; i < 16; i++) {
      const kept = rm.tree[i]?.keep ?? false;
      mask.set(i, DRAFT_X + 4.0 + i * 0.22, -2.0, 0, 0.17, 0.17, 0.08);
      alpha(mask, i, activeD && i < R ? 1 : 0);
      paint(mask, i, kept ? "teal" : "crimson", "hair", 0.6);
    }

    // head verify + accepted tokens
    const thick = hb === HEAD_FP32 ? 2.4 : hb === HEAD_BF16 ? 1.2 : 0.68;
    head.set(0, HEAD_X, 0, 0, thick * 0.5, 4.6, 1.3);
    alpha(head, 0, 0.32);
    paint(head, 0, hb === HEAD_Q8 ? "teal" : "slab", "ink", 0.7);
    const ver = rm.verification;
    for (let i = 0; i < 8; i++) {
      const isBonus = ver !== null && i === ver.emitted.length - 1 && ver.emitted[i]?.kind === "bonus";
      const extraGap = isBonus ? 0.14 : 0;
      head.set(1 + i, ACC_X, 1.4 - i * 0.38 - extraGap, 0, 0.28, 0.28, 0.28);
      alpha(head, 1 + i, 0);
    }

    // Reserve 3D bounding regions so Overview & Mobile labels cleanly avoid covering geometry
    const zones: GeoZone[] = [
      { min: [-8.7, gy - 1.1, -1.7], max: [6.3, gy + 1.1, 1.7], padPx: 3 },
      { min: [lx(0) - 0.45, -1.3, -1.6], max: [lx(23) + 0.45, 2.0, 1.6], padPx: 3 },
      { min: [HEAD_X - 0.85, -2.35, -0.8], max: [ACC_X + 0.35, 2.35, 0.8], padPx: 3 },
      { min: [DRAFT_X - 0.5, by - 0.15, -1.6], max: [HEAD_X + 0.6, by + maxBankH + 0.15, 1.6], padPx: 3 },
    ];
    if (on && focus !== "overhead") {
      zones.push({ min: [DRAFT_X - 0.25, -1.0, -0.6], max: [DRAFT_X + 2.45, 1.0, 0.6], padPx: 2 });
      zones.push({ min: [DRAFT_X + 3.1, -2.35, -0.6], max: [DRAFT_X + 3.5, 2.35, 0.6], padPx: 2 });
    }
    ctx.labels.setGeoZones(zones);

    layoutDetail();
    relabel();
  }

  function layoutDetail() {
    const on = selected >= 0;
    const x = on ? lx(selected) : 0;
    const z = 4.3;
    const y0 = -2.4;
    const prec = activeAttnPrec();
    const packPlan = resolveAttnPacking(prec, isGlobal(selected >= 0 ? selected : 0), selected < 6 || selected >= 18, ctx.round().effectiveTier);
    const parts: [string, number, number][] = [
      ["Q", MODEL.attn.q, packPlan.projections.q.bits],
      ["Gate", MODEL.attn.gate, packPlan.projections.gate.bits],
      ["V", MODEL.attn.v, packPlan.projections.v.bits],
      ["K", MODEL.attn.k, packPlan.projections.k.bits],
      ["R", MODEL.attn.r, packPlan.projections.r.bits],
      ["Sink", MODEL.attn.sink, packPlan.projections.sink.bits],
      ["O", 2304, packPlan.projections.o.bits],
    ];

    let px = x - 2.6;
    parts.forEach(([name, rows_, bits], i) => {
      const w = Math.max(0.14, (rows_ / 3072) * 0.74);
      const eight = bits === 8;
      const t = eight ? 0.18 : 0.34;
      const cx = px + w / 2;
      detail.set(i, cx, y0 + 1.0, z, w, 0.85, t);
      detail.alpha(i, on ? 0.92 : 0);
      detail.paint(i, eight ? "ochre" : "slab", "ink", 0.7);
      const lb = LD[i]!;
      lb.setHtml(`${name} <span class="m">${eight ? "8b" : "bf16"}</span>`);
      lb.setAt([cx, y0 + 1.52 + (i % 2) * 0.25, z], [0, 0.22 + (i % 2) * 0.16, 0]);
      lb.show(on);
      px += w + 0.16;
    });

    const routing = ctx.round().routing.sample;
    for (let e = 0; e < 128; e++) {
      const zz = z + (e - 63.5) * 0.022;
      detail.set(7 + e, x + 2.0, y0 + 0.35, zz - 0.3, 2.3, 1.15, 0.014);
      const act = routing.byExpert.has(e);
      detail.alpha(7 + e, on ? (act ? 0.88 : 0.05) : 0);
      detail.paint(7 + e, act ? "teal" : "slab", act ? "teal" : "hair", act ? 0.9 : 0.3);
    }

    L.detail?.show(on);
    if (on) {
      L.detail!.setHtml(
        `Layer <span class="n">${selected}</span> · ${isGlobal(selected) ? "global" : "sliding"} · ${
          layerFormat(selected, ctx.round().cfg).label
        } · ${packPlan.packs[0]!.name}`,
      );
      L.detail!.setAt([x + 0.2, y0 - 0.35, z], [0, -0.75, 0]);
    }
  }

  function relabel() {
    const rm = ctx.round();
    const cfg = rm.cfg;
    const on = drafter(rm);
    const turbo = effectiveTurbo(rm);
    const R = rows(rm);
    const gy = gpuY();
    const by = bankY();
    const u = rm.uniqueExperts;

    L.bank.show(showGpu());
    for (const label of [L.gpu, L.gpuDeq, L.gpuSimd, L.gpuScratch, L.gpuOut]) label.show(showGpu());
    L.pro.show(showSpine());
    L.core.show(showSpine());
    L.tail.show(showSpine() || focus === "ceiling");
    L.draft.show(showDraft() && focus !== "ceiling");
    L.head.show(showHead());
    L.acc.show(showOutput());
    if (!showSpine()) L.stage.show(false);
    L.bank.setAt([lx(1), by - 0.15, 1.4], [-0.4, -1.1, 0]);
    L.gpu.setHtml(
      turbo
        ? `<b>4</b> GPU · Dequant → ${rm.gridSlots} logical slots → L2 scratch (conceptual, <span class="n">${fmtInt(scratchLayout(R).end)}</span> B) → Writeback`
        : rm.effectiveTier === "fused"
          ? `<b>4</b> GPU · Dequant → SIMD MAC → DRAM spill (conceptual, ${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact} ops/visit` : rm.dispatchLabel}) → Writeback`
          : `<b>4</b> GPU · Stock MLX mx.gather_qmm → SwiGLU → Writeback (conceptual, ${rm.dispatchLabel})`,
    );
    L.gpu.setAt([-1.2, gy + 1.25, 0], [0, 1.35, 0]);

    L.gpuDeq.setHtml(
      rm.effectiveTier === "stock" ? `<b>A</b> Stock <span class="n">weights</span>` : `<b>A</b> Dequant <span class="n">d[VPT]</span>`,
    );
    L.gpuDeq.setAt([-7.35, gy + 1.14, 0], [0, 0.35, 0]);
    L.gpuSimd.setHtml(
      rm.effectiveTier === "stock"
        ? `<b>B</b> Gather QMM (<span class="n">× x</span>)`
        : `<b>B</b> SIMD MAC (<span class="n">× x</span>)`,
    );
    L.gpuSimd.setAt([-3.1, gy + 1.14, 0], [0, 0.35, 0]);
    L.gpuScratch.setHtml(
      turbo
        ? `<b>C</b> L2/SLC (conceptual): HDR|UP∥GATE|HID|DOWN`
        : `<b>C</b> DRAM spill (conceptual, ${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact} ops` : rm.dispatchLabel})`,
    );
    L.gpuScratch.el.classList.toggle("acc-crimson", !turbo);
    L.gpuScratch.setAt([2.15, gy - 1.14, 0], [0, -0.35, 0]);
    L.gpuOut.setHtml(`<b>D</b> Writeback <span class="n">→ h'</span>`);
    L.gpuOut.setAt([5.05, gy + 1.14, 0], [0, 0.35, 0]);

    L.draft.setHtml(
      !on
        ? "No drafter: 1 token/step"
        : rm.draft.drafterInvoked
          ? `<b>1</b> DFlash 2 · 5L · <span class="n">${fmtInt(rm.draftHead.projectedRows)}</span>${rm.draftHead.shortlistActive ? "" : " full Q8"}`
          : `<b>1</b> DFlash 2 bypassed (R=1 · 0 B/rd)`,
    );
    L.draft.setAt([DRAFT_X, 2.35, 0], [0, 0.9, 0]);
    L.draftTree.setHtml(`<b>Tree</b>: prev <b>def</b> + ${Math.max(0, R - 1)} drafts`);
    L.draftTree.setAt([DRAFT_X + 4.0, 2.05, 0], [0, 0.72, 0]);
    L.draftTree.show(showDraft() && on && rm.draft.drafterInvoked);

    const dcutOn = cfg.dcut !== "off";
    const cutCount = rm.rowMask.filter((k) => !k).length;
    L.mask.setHtml(
      on
        ? !rm.draft.drafterInvoked
          ? `R=1 control (drafter bypassed; D-Cut inactive)`
          : dcutOn
            ? turbo
              ? `row_mask[${R}] · D-Cut ${cfg.dcut} · ${cutCount} cut (∏p)`
              : `D-Cut ${cfg.dcut} tree (${cutCount} cut · Fused runs all R=${R})`
            : `R=${R} active rows · D-Cut off (no mask)`
        : "",
    );
    L.mask.show(on && (focus === "all" || focus === "drafter"));
    L.mask.setAt([DRAFT_X + 0.8, -1.35, 0], [0, -0.5, 0]);
    L.pro.setAt([lx(2.5), by - 0.15, 0], [0, -1.05, 0]);
    L.core.setHtml(`<b>2</b> looped core 6–17 × 3 passes · lanes in Z`);
    L.core.setAt([lx(11.5), 2.35, 0], [0, 0.85, 0]);
    L.tail.setHtml(`18–23 · ${cfg.l2023 === "nvfp4" ? "20–23 NVFP4 (Exp 12)" : "20–23 MXFP8"}`);
    L.tail.setAt([lx(20.5), by - 0.15, 0], [0, -1.05, 0]);
    L.head.setHtml(`<b>5</b> lm_head verify · <span class="n">${R}</span> × 200,058 · ${fmtBytes(headBytes(rm))}`);
    L.head.setAt([HEAD_X + 0.7, 2.38, 0], [0, 0.95, 0]);
    const tk = ctx.tele().tokensPerRound;
    const ver = rm.verification;
    if (ver && tk !== null) {
      if (rm.draft.drafterInvoked) {
        const draftToks = ver.acceptedDraftIds.map((id) => rm.tree[id]!.token).join(" ");
        L.acc.setHtml(
          `<b>Emit +${ver.emitted.length} new</b> (mean <span class="n">${tk.toFixed(2)}</span>)<br><span class="m">${ver.acceptedDraftIds.length} draft (${draftToks}) + 1 bonus (${ver.bonusToken})</span>`,
        );
      } else {
        L.acc.setHtml(`<b>Emit +1 new</b> (${ver.bonusToken})<br><span class="m">after prev def · 1.00/rd</span>`);
      }
    } else {
      L.acc.setHtml(`emit: unmeasured`);
    }
    L.acc.setAt([ACC_X, -2.4, 0], [0, -0.75, 0]);
    L.stage.setHtml(
      `<b>3·4</b> attention → MoE · <span class="n">${u.v.toFixed(1)}</span> experts · ${fmtBytes(
        u.v * expertBytes(layerFormat(3, cfg)),
      )}`,
    );
  }

  // ───────────── frame (zero per-frame heap allocations)
  function spinePoint(visit: number, out: THREE.Vector3) {
    return out.set(lx(VISITS[visit]!), 0, lane(visit));
  }

  function tokenPos(t: number, plan: RoundPlan, out: THREE.Vector3) {
    const d = plan.stages.find((s) => s.id === "draft");
    const h = plan.stages[plan.stages.length - 1]!;
    if (d && t < d.t1) {
      const p = (t - d.t0) / Math.max(1e-6, d.t1 - d.t0);
      return out.set(lerp(DRAFT_X - 0.5, DRAFT_X + 6.9, p), 0, 0);
    }
    if (t >= h.t0) {
      const p = (t - h.t0) / Math.max(1e-6, h.t1 - h.t0);
      return out.set(lerp(lx(23) + 0.8, HEAD_X, ease(clamp01(p * 1.4))), 0, 0);
    }
    const sv = stepAt(plan, t);
    const v = sv.visit!;
    const p = (t - v.t0) / Math.max(1e-6, v.t1 - v.t0);
    spinePoint(v.visit, _vC);
    if (v.visit + 1 < 48) spinePoint(v.visit + 1, _vD);
    else _vD.set(lx(23) + 0.8, 0, 0);
    out.lerpVectors(_vC, _vD, p);
    if (VISITS[v.visit + 1] !== undefined && VISITS[v.visit + 1]! < VISITS[v.visit]!) {
      out.y = 2.25 * Math.sin(Math.PI * p);
    }
    return out;
  }

  function drawArcOrSeg(ax: number, ay: number, az: number, bx: number, by: number, bz: number, done: boolean, arc: boolean) {
    const role = done ? "teal" : "muted";
    const alpha = done ? 0.92 : 0.34;
    if (!arc) {
      lines.seg(ax, ay, az, bx, by, bz, role, alpha);
      return;
    }
    const n = 16;
    let px = ax;
    let py = ay;
    let pz = az;
    for (let i = 1; i <= n; i++) {
      const k = i / n;
      const x = lerp(ax, bx, k);
      const y = 2.25 * Math.sin(Math.PI * k);
      const z = lerp(az, bz, k);
      lines.seg(px, py, pz, x, y, z, role, alpha);
      if (i === 8) lines.arrow(x, y, z, x - px, y - py, z - pz, 0.35, role, alpha);
      px = x;
      py = y;
      pz = z;
    }
  }

  function drawLines(t: number, plan: RoundPlan, visitNow: number) {
    lines.begin();
    const rm = ctx.round();
    const draftOn = drafter(rm);
    const draftActive = rm.draft.drafterInvoked;
    const turbo = effectiveTurbo(rm);
    const gy = gpuY();
    const by = bankY();
    if (draftActive && showDraft() && focus !== "ceiling") {
      spinePoint(0, _vB);
      drawArcOrSeg(DRAFT_X + 6.9, 0, 0, _vB.x, _vB.y, _vB.z, visitNow >= 0, false);
    }
    if (showSpine()) {
      for (let i = 0; i < 47; i++) {
        spinePoint(i, _vA);
        spinePoint(i + 1, _vB);
        drawArcOrSeg(_vA.x, _vA.y, _vA.z, _vB.x, _vB.y, _vB.z, i < visitNow, VISITS[i + 1]! < VISITS[i]!);
      }
      spinePoint(47, _vA);
      drawArcOrSeg(_vA.x, _vA.y, _vA.z, HEAD_X, 0, 0, visitNow >= 48, false);
    }
    if (focus === "ceiling") {
      // Link the last four expert layers to output, independently of the playback clock.
      const role = rm.l2023Effective === "nvfp4" ? "crimson" : "teal";
      const start = lx(21.5);
      let x = start;
      let y = 1.2;
      for (let i = 1; i <= 32; i++) {
        const f = i / 32;
        const nx = lerp(start, ACC_X, f);
        const ny = lerp(1.2, 1.4, f) + 2.6 * Math.sin(Math.PI * f);
        lines.seg(x, y, 0, nx, ny, 0, role, 0.9);
        lines.seg(x, y + 0.05, 0, nx, ny + 0.05, 0, role, 0.55);
        x = nx;
        y = ny;
      }
    } else if (showOutput()) {
      drawArcOrSeg(HEAD_X, 0, 0, ACC_X, 0, 0, visitNow >= 48, false);
    }

    // Canonical D-Cut tree edges (active only when drafter runs; resident link stays dimmed at R=1)
    if (draftActive && showDraft()) {
      const R = rows(rm);
      for (const n of rm.tree) {
        if (n.parent < 0 || n.id >= R || n.parent >= R) continue;
        draft.center(7 + n.parent, _vA);
        draft.center(7 + n.id, _vB);
        lines.segV(_vA, _vB, n.keep ? "inkSoft" : "crimson", n.keep ? 0.85 : 0.45);
      }
    }
    if (draftOn && showDraft() && focus !== "ceiling") {
      draft.center(6, _vA);
      draft.size(6, _vB);
      lines.seg(_vA.x, _vA.y - _vB.y / 2, _vA.z, HEAD_X, by + 0.4, 0, "muted", draftActive ? 0.22 : 0.12);
    }

    if (showGpu()) drawGpuLines(t, plan, turbo, gy, by);
    if (selected >= 0) {
      layers.center(selected, _vA);
      lines.seg(_vA.x, _vA.y - 1.2, _vA.z + 0.9, _vA.x, -1.5, 4.3, "teal", 0.72);
    }
    lines.end();
  }

  function drawGpuLines(t: number, plan: RoundPlan, turbo: boolean, gy: number, by: number) {
    // Internal GPU pipeline arrows (Dequant A -> SIMD B -> Staging C -> Writeback D)
    const pipeY = gy - 0.08;
    lines.seg(-6.62, pipeY, 0, -5.85, pipeY, 0, "teal", 0.65);
    lines.arrow(-5.85, pipeY, 0, 1, 0, 0, 0.22, "teal", 0.72);
    lines.seg(-0.32, pipeY, 0, 0.30, pipeY, 0, turbo ? "teal" : "crimson", 0.65);
    lines.arrow(0.30, pipeY, 0, 1, 0, 0, 0.22, turbo ? "teal" : "crimson", 0.72);
    lines.seg(3.98, pipeY, 0, 4.38, pipeY, 0, "teal", 0.65);
    lines.arrow(4.38, pipeY, 0, 1, 0, 0, 0.22, "teal", 0.72);

    // Closed loop: Rear weight bus (bank -> Dequant A), front activation feed (spine -> SIMD B), writeback return (D -> spine)
    const sv = stepAt(plan, t);
    if (sv.visit) {
      const l = sv.visit.layer;
      const vz = lane(sv.visit.visit);
      bank.size(l, _vB);
      const x0 = lx(l);
      const y0 = by + _vB.y;
      const x1 = -7.35;
      const y1 = gy - 0.68;
      let px = x0;
      let py = y0;
      let pz = 0;
      for (let k = 1; k <= 10; k++) {
        const f = k / 10;
        const nx = lerp(x0, x1, f);
        const ny = lerp(y0, y1, f);
        const nz = -2.4 * Math.sin(Math.PI * f);
        lines.seg(px, py, pz, nx, ny, nz, "teal", 0.58);
        px = nx;
        py = ny;
        pz = nz;
      }

      // Front activation feed (layer -> Stage B SIMD)
      let ax = x0;
      let ay = 1.25;
      let az = vz;
      for (let k = 1; k <= 8; k++) {
        const f = k / 8;
        const nx = lerp(x0, -3.1, f);
        const ny = lerp(1.25, gy - 0.72, f);
        const nz = lerp(vz, 0, f) + 0.9 * Math.sin(Math.PI * f);
        lines.seg(ax, ay, az, nx, ny, nz, "inkSoft", 0.42);
        ax = nx;
        ay = ny;
        az = nz;
      }

      // Writeback return (Stage D -> active layer)
      let wx = 5.05;
      let wy = gy - 0.68;
      let wz = 0;
      for (let k = 1; k <= 8; k++) {
        const f = k / 8;
        const nx = lerp(5.05, x0, f);
        const ny = lerp(gy - 0.68, 1.25, f);
        const nz = lerp(0, vz, f) + 1.35 * Math.sin(Math.PI * f);
        lines.seg(wx, wy, wz, nx, ny, nz, "teal", 0.48);
        wx = nx;
        wy = ny;
        wz = nz;
      }
    }

    // In Stock / Fused (non-Turbo), show DRAM intermediate spill round-trip loops between Stage C and Unified Memory
    if (!turbo) {
      for (let s = 0; s < 3; s++) {
        const xOff = (s - 1) * 0.75;
        let sx = 2.15 + xOff;
        let sy = gy - 0.52;
        let sz = 0.2;
        for (let k = 1; k <= 8; k++) {
          const f = k / 8;
          const nx = lerp(2.15 + xOff, 1.4 + xOff, f);
          const ny = lerp(gy - 0.52, by + 1.3, f);
          const nz = 1.65 * Math.sin(Math.PI * f) + 0.2;
          lines.seg(sx, sy, sz, nx, ny, nz, "crimson", 0.46);
          sx = nx;
          sy = ny;
          sz = nz;
        }
      }
    }
  }

  function frameStep(t: number) {
    const plan = ctx.plan();
    const s = stepAt(plan, t);
    const v = s.visit;
    const rm = ctx.round();
    const on = drafter(rm);
    const turbo = effectiveTurbo(rm);
    const R = rows(rm);
    const by = bankY();
    const gy = gpuY();

    activeVisit = v ? v.visit : -1;
    const attnNow = v && s.step === 1 ? v.layer : -1;
    const moeNow = v && s.step >= 2 ? v.layer : -1;
    if (moeNow !== litLayer) {
      const previous = litLayer;
      litLayer = moeNow;
      if (previous >= 0) {
        const ceilHot = focus === "ceiling" && previous >= 20;
        const ceilRole = rm.l2023Effective === "nvfp4" ? "crimson" : "teal";
        alpha(layers, previous, ceilHot ? 0.92 : 0.30);
        paint(layers, previous, ceilHot ? ceilRole : "slab", ceilHot ? "ink" : isGlobal(previous) ? "ink" : "inkSoft", ceilHot ? 0.95 : 0.72);
        paint(
          bank,
          previous,
          ceilHot ? ceilRole : layerFormat(previous, rm.cfg).bits === 8 ? "inkSoft" : "slab",
          ceilHot ? ceilRole : "inkSoft",
          ceilHot ? 0.95 : 0.9,
        );
        alpha(bank, previous, ceilHot ? 0.86 : 0.28);
      }
      if (moeNow >= 0) {
        alpha(layers, moeNow, 0.88);
        paint(layers, moeNow, "teal", "ink", 1);
        alpha(bank, moeNow, 0.5);
        paint(bank, moeNow, "teal", "teal", 1);
      }
    }
    if (attnNow !== litAttn) {
      if (litAttn >= 0) {
        alpha(attn, litAttn, 0.34);
        paint(attn, litAttn, activeAttnPrec(rm) === "bf16" ? "slab" : "ochre", "hair", 0.8);
      }
      if (attnNow >= 0) {
        alpha(attn, attnNow, 1);
        paint(attn, attnNow, "teal", "ink", 1);
      }
      litAttn = attnNow;
    }

    // Light Stage A (Dequant), Stage B (SIMD slots), Stage C (L2 sub-slabs or DRAM spill), Stage D (Writeback)
    const slotsShown = turbo ? Math.min(32, rm.gridSlots) : 8;
    const sampleRuns = rm.routing.sample.runs.length;
    // Projection slots illuminate ONLY during active projection dispatches using the illustrated routing sample's
    // exact distinct expert run count COUNT[0] (`sample.runs.length`), never statistical uniqueExperts or idle non-proj steps.
    // Note: when R=1, DFlash 2 drafter is bypassed (dramatically 0 slots active during Draft).
    const busy =
      s.step === 0
        ? rm.draft.drafterInvoked
          ? slotsShown
          : 0
        : s.step === 7
          ? slotsShown
          : v && s.step === 1
            ? Math.min(slotsShown, Math.max(4, R * 2))
            : v && (s.step === 3 || s.step === 5)
              ? Math.min(slotsShown, sampleRuns)
              : 0;
    const deqHot = (s.step === 0 && rm.draft.drafterInvoked) || s.step === 1 || s.step === 3 || s.step === 5 || s.step === 7;
    paint(gpu, 1, deqHot ? "teal" : "inkSoft", "ink", 0.75);
    alpha(gpu, 1, deqHot ? 0.88 : 0.55);

    for (let i = 0; i < 32; i++) {
      if (i < slotsShown) {
        const active = i < busy;
        alpha(gpu, 3 + i, active ? 0.95 : busy === 0 ? 0.25 : 0.4);
        paint(gpu, 3 + i, active ? "teal" : "slab", "hair", active ? 0.7 : busy === 0 ? 0.55 : 0.7);
      } else {
        gpu.hide(3 + i);
      }
    }

    if (turbo) {
      // Steps: 2=Route(HDR), 3=Up|Gate(parallel!), 4=SwiGLU(UP/GATE->HID), 5=Down(HID->DOWN), 6=Combine(DOWN->Writeback)
      for (let k = 0; k < 5; k++) {
        let fill: "teal" | "ochre" | "slab" = k === 0 ? "ochre" : "slab";
        let edge: "teal" | "ochre" | "ink" = "ink";
        let slabAlpha = k === 0 ? 0.48 : 0.42;
        if (s.step === 2) {
          if (k === 0) {
            fill = "teal";
            edge = "teal";
            slabAlpha = 0.98;
          } else {
            fill = "slab";
            slabAlpha = 0.36;
          }
        } else if (s.step === 3) {
          if (k === 1 || k === 2) {
            fill = "teal";
            edge = "teal";
            slabAlpha = 0.96;
          } else if (k === 0) {
            fill = "ochre";
            slabAlpha = 0.58;
          } else {
            fill = "slab";
            slabAlpha = 0.38;
          }
        } else if (s.step === 4) {
          if (k === 3) {
            fill = "teal";
            edge = "teal";
            slabAlpha = 0.98;
          } else if (k === 1 || k === 2) {
            fill = "ochre";
            edge = "ochre";
            slabAlpha = 0.65;
          } else if (k === 0) {
            fill = "ochre";
            slabAlpha = 0.45;
          } else {
            fill = "slab";
            slabAlpha = 0.36;
          }
        } else if (s.step === 5) {
          if (k === 4) {
            fill = "teal";
            edge = "teal";
            slabAlpha = 0.96;
          } else if (k === 3) {
            fill = "ochre";
            edge = "ochre";
            slabAlpha = 0.62;
          } else if (k === 0) {
            fill = "ochre";
            slabAlpha = 0.45;
          } else {
            fill = "slab";
            slabAlpha = 0.38;
          }
        } else if (s.step === 6) {
          if (k === 4) {
            fill = "ochre";
            edge = "ochre";
            slabAlpha = 0.72;
          } else if (k === 0) {
            fill = "ochre";
            slabAlpha = 0.45;
          } else {
            fill = "slab";
            slabAlpha = 0.38;
          }
        }
        paint(gpu, 35 + k, fill, edge, 0.72);
        alpha(gpu, 35 + k, slabAlpha);
      }
    } else {
      const spillAlpha =
        s.step === 2 || s.step === 4 ? 0.92 : s.step === 3 || s.step === 5 ? 0.80 : s.step === 6 ? 0.72 : 0.34;
      paint(gpu, 35, "crimson", "crimson", 0.9);
      alpha(gpu, 35, spillAlpha);
    }

    const outHot = s.step === 6 || s.step === 7 || (v !== null && s.step === 1);
    paint(gpu, 40, outHot ? "teal" : "inkSoft", outHot ? "teal" : "ink", 0.75);
    alpha(gpu, 40, s.step === 6 ? 0.98 : outHot ? 0.92 : 0.5);

    // 3 closed packet streams (count = 48):
    //   0..15: weight slices flying along rear arc (bank -> Stage A Dequant)
    //  16..31: up to 16 activation vectors flying up into Stage B SIMD
    //  32..47: up to 16 writeback results returning from Stage D -> spine (synchronized with op completion)
    const draftStage = plan.stages.find((x) => x.id === "draft");
    const headStage = plan.stages[plan.stages.length - 1]!;
    let srcX = 0;
    let srcZ = 0;
    let p = 0;
    let wbProg = 0;
    if (draftStage && t < draftStage.t1) {
      srcX = DRAFT_X + 1.1;
      p = (t - draftStage.t0) / Math.max(1e-6, draftStage.t1 - draftStage.t0);
      wbProg = clamp01((p - 0.6) / 0.4);
    } else if (t >= headStage.t0) {
      srcX = HEAD_X;
      p = (t - headStage.t0) / Math.max(1e-6, headStage.t1 - headStage.t0);
      wbProg = clamp01((p - 0.55) / 0.45);
    } else if (v) {
      srcX = lx(v.layer);
      srcZ = lane(v.visit);
      p = (t - v.t0) / Math.max(1e-6, v.t1 - v.t0);
      if (t < v.tAttn) {
        const attnP = (t - v.t0) / Math.max(1e-6, v.tAttn - v.t0);
        wbProg = attnP >= 0.65 ? clamp01((attnP - 0.65) / 0.35) : 0;
      } else if (t >= v.tDown) {
        wbProg = clamp01((t - v.tDown) / Math.max(1e-6, v.t1 - v.tDown));
      }
    }
    for (let j = 0; j < 16; j++) {
      const wDelay = j * 0.028;
      const q = clamp01((p - wDelay) / Math.max(0.25, 0.98 - wDelay));
      const a = ease(q);
      const jx = ((j * 37) % 11) / 11 - 0.5;
      const rearZ = -2.4 * Math.sin(Math.PI * a) + (((j * 53) % 7) / 7 - 0.5) * (1 - a) * 0.5;
      pk.set(j, lerp(srcX + jx * 0.4, -7.35 + jx * 0.25, a), lerp(by + 0.6, gy - 0.3, a), rearZ, 0.16, 0.16, 0.16, true);
      paint(pk, j, j % 4 === 0 ? "ochre" : "teal", "ink", 0.3);
      alpha(pk, j, q > 0 && q < 1 ? 0.95 : 0, true);
    }
    const axSpan = Math.min(4.2, Math.max(1.2, R * 0.26));
    for (let j = 0; j < 16; j++) {
      const idx = 16 + j;
      const aDelay = R > 1 ? (j / (R - 1)) * 0.35 : 0;
      const q = clamp01((p - aDelay) / Math.max(0.25, 0.98 - aDelay));
      const a = ease(q);
      const axStart = v ? srcX : on && t < (draftStage?.t1 ?? 0) ? DRAFT_X + 4.5 : HEAD_X;
      const frontZ = lerp(srcZ, 0, a) + 0.9 * Math.sin(Math.PI * a);
      const laneOff = R > 1 ? (j / (R - 1) - 0.5) * axSpan : 0;
      pk.set(idx, lerp(axStart, -3.1 + laneOff, a), lerp(1.25, gy - 0.5, a), frontZ, 0.12, 0.08, 0.12, true);
      paint(pk, idx, "inkSoft", "hair", 0.4);
      alpha(pk, idx, j < R && q > 0 && q < 1 ? 0.85 : 0, true);

      const retIdx = 32 + j;
      const retDelay = R > 1 ? (j / (R - 1)) * 0.35 : 0;
      const rq = clamp01((wbProg - retDelay) / Math.max(0.25, 0.98 - retDelay));
      const ra = ease(rq);
      const retZ = lerp(0, srcZ, ra) + 1.35 * Math.sin(Math.PI * ra);
      pk.set(retIdx, lerp(5.05 + laneOff * 0.15, srcX, ra), lerp(gy - 0.45, 1.25, ra), retZ, 0.12, 0.12, 0.12, true);
      paint(pk, retIdx, turbo ? "teal" : "ochre", "ink", 0.35);
      alpha(pk, retIdx, j < R && wbProg > 0 && rq > 0 && rq < 1 ? 0.88 : 0, true);
    }

    tokenPos(t, plan, _vA);
    for (let i = 0; i < 16; i++) {
      tok.set(i, _vA.x, _vA.y + 0.48 + i * 0.11, _vA.z, 0.2, 0.08, 0.2, true);
      alpha(tok, i, i < R ? 1 : 0, true);
    }

    const ver = rm.verification;
    const matchDraftSet = new Set(ver?.acceptedDraftIds ?? []);
    const verifyNow = t >= headStage.t0;
    if (rm.draft.drafterInvoked) {
      const dp = draftStage ? clamp01((t - draftStage.t0) / Math.max(1e-6, draftStage.t1 - draftStage.t0)) : 1;
      const cutNow = t >= (draftStage ? draftStage.t0 + 0.68 * (draftStage.t1 - draftStage.t0) : 0) || t >= (draftStage?.t1 ?? 0);
      const inDraft = !!(draftStage && t < draftStage.t1);
      for (let i = 0; i < R; i++) {
        const n = rm.tree[i]!;
        const shown = !inDraft || dp > n.depth * 0.17;
        const cut = !n.keep && (cutNow || !inDraft);
        const matched = verifyNow && matchDraftSet.has(i);
        alpha(draft, 7 + i, shown ? (cut ? 0.38 : 1) : 0);
        paint(draft,
          7 + i,
          i === 0 ? "ink" : cut ? "crimson" : matched ? "teal" : "inkSoft",
          cut ? "crimson" : matched ? "ink" : "hair",
          0.5,
        );
        paint(mask, i, !shown ? "slab" : cut ? "crimson" : "teal", "hair", 0.6);
      }
      for (let d = 0; d < 5; d++) paint(draft, d, inDraft && Math.floor(dp * 5) === d ? "teal" : "slab", "hair", 0.9);
    } else if (on) {
      for (let i = 0; i < 16; i++) {
        alpha(draft, 7 + i, 0);
        alpha(mask, i, 0);
      }
      for (let d = 0; d < 5; d++) paint(draft, d, "slab", "hair", 0.9);
    }

    const emitted = ver?.emitted ?? [];
    const hp = verifyNow ? (t - headStage.t0) / Math.max(1e-6, headStage.t1 - headStage.t0) : 0;
    paint(head, 0, verifyNow ? "teal" : headBytes(rm) === HEAD_Q8 ? "teal" : "slab", "ink", 0.7);
    alpha(head, 0, verifyNow ? 0.72 : 0.32);
    for (let i = 0; i < 8; i++) {
      const em = emitted[i];
      const show = em !== undefined && (focus === "ceiling" || hp > 0.35 + i * 0.08);
      alpha(head, 1 + i, show ? 1 : 0);
      paint(head, 1 + i, em?.kind === "bonus" ? "ochre" : "teal", "ink", 0.6);
    }

    if (v) {
      const sig = `${layoutVer}:${v.visit}`;
      if (sig !== lastStageSig) {
        lastStageSig = sig;
        const u = rm.uniqueExperts;
        L.stage.setHtml(
          `<b>3·4</b> L${v.layer} attn → MoE · <span class="n">${u.v.toFixed(1)}</span> experts · ${fmtBytes(
            u.v * expertBytes(layerFormat(v.layer, rm.cfg)),
          )}`,
        );
      }
      L.stage.setAt([lx(v.layer), -1.45, lane(v.visit) + 0.6], [0, -1.35, 0.3]);
    }
    L.stage.show(showSpine() && !!v);
    drawLines(t, plan, v ? v.visit : t >= headStage.t0 ? 48 : -1);
  }

  // ───────────── unified validated inspector (shared across WebGL & DOM fallback)
  function describeGpu(i: number, rm: RoundModel, _s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(i) || i < 0 || i > 41) return null;
    const turbo = effectiveTurbo(rm);
    const R = rows(rm);
    const sv = currentStep(meta);
    const layerNow = sv.visit ? sv.visit.layer : 3;
    const fm = layerFormat(layerNow, rm.cfg);
    if (i === 0) {
      return {
        title: `GPU execution (${rm.effectiveTier})`,
        rows: [
          ["Pipeline", "Dequant (A) → Logical Dispatch (B) → Staging (C) → Writeback (D)"],
          ["Dispatches / visit", `${rm.dispatchLabel}${rm.dispatchCountKind === "unknown" ? " (unmeasured wide _route_ops)" : ""}`],
          ["Scratch", turbo ? `${fmtInt(rm.scratchBytesAtWidth)} B` : "none (separate MLX temporaries)"],
        ],
      };
    }
    if (i === 1) {
      if (sv.visit === null && sv.step === 0) {
        const dg = rm.draft;
        const slOn = rm.draftHead.shortlistActive;
        const dhLabel = slOn ? "Q8 shortlist head" : "full 201,024-row Q8 head";
        const logitsPhrase = slOn ? "raw shortlist logits L" : "full Q8 logits L = (h_d W_head^T)[:200,058]";
        const slTitle = `GPU Stage A · Drafter decode (${
          dg.drafterInvoked ? `backbone ${rm.drafterQ8 ? "Q8 gs64" : "BF16"} + ${dhLabel}` : "R=1 illustrative control; drafter bypassed"
        })`;
        const shortlistRowText = slOn
          ? `${fmtInt(rm.draftHead.projectedRows)} of ${fmtInt(TARGET_HEAD_SPEC.vocabRows)} (+ ≤2,048 OOV)`
          : `${fmtInt(TARGET_HEAD_SPEC.projectedRows)} padded Q8 rows → [:200,058] (${fmtBytes(rm.draftHead.readBytes)}${rm.draftHead.shortlistRequestedButInactive ? "; shortlist requires Turbo" : ", full vocab"})`;
        const rowsA: [string, string][] = dg.drafterInvoked
          ? [
              [
                "Backbone block",
                `Fixed trained block ${dg.backboneBlock} (1 anchor + ${dg.backboneMasks} mask slots, is_causal=${DFLASH2_SPEC.isCausal}) + projected target context h_ctx → 5-layer drafter`,
              ],
              [
                "Selector depth",
                `Slice logits_start=1 [${dg.selectorDepth}, 2,304] (cap=${dg.selectorDepth} ≤ ${DFLASH2_SPEC.maxCap}) → ${logitsPhrase} → Top-${DFLASH2_SPEC.selectorTopK} selector lattice S → 30·tanh(S/30) (${DFLASH2_SPEC.softcapMode})`,
              ],
              [
                "Verify width",
                dg.wideTree
                  ? `Wide best-first tree from [${dg.selectorDepth}, ${DFLASH2_SPEC.selectorTopK}, ${DFLASH2_SPEC.selectorTopK}] lattice → 1 anchor + ${dg.treeNodes} draft proposals (verify width R=${R})`
                  : `1 anchor + ${dg.treeNodes} draft proposals (verify width R=${R})`,
              ],
            ]
          : [
              [
                "Control note",
                `R=1 single-row illustrative control (drafter bypassed; when invoked, bidirectional checkpoint runs fixed block ${dg.backboneBlock} = 1 anchor + ${dg.backboneMasks} mask slots, is_causal=${DFLASH2_SPEC.isCausal}, max cap=${DFLASH2_SPEC.maxCap})`,
              ],
              [
                "Selector depth",
                `cap=0 at R=1 (when invoked: ${logitsPhrase} → Top-${DFLASH2_SPEC.selectorTopK} selector lattice S → 30·tanh(S/30) ${DFLASH2_SPEC.softcapMode})`,
              ],
              ["Verify width", "1 anchor + 0 draft proposals (verify width R=1)"],
            ];
        return {
          title: slTitle,
          rows: [
            ...rowsA,
            ["Drafter backbone", rm.drafterQ8 ? `8-bit affine gs64 (5 layers${dg.drafterInvoked ? "" : ", idle at R=1"})` : `BF16 (5 layers${dg.drafterInvoked ? "" : ", idle at R=1"})`],
            [slOn ? "Shortlist head" : "Draft head", rm.sharedHead ? "8-bit affine gs64 (shared with target lm_head)" : "8-bit affine gs64 (separate 521 MB drafter copy)"],
            ["Draft head rows", shortlistRowText],
          ],
          eq: dg.drafterInvoked
            ? slOn
              ? `L = h<sub>d</sub>[1:${1 + dg.selectorDepth}]W<sub>sl</sub><sup>T</sup>; S = Lattice(Top16(L), h<sub>d</sub>, anchor); S<sub>final</sub> = <b class="hot">30·tanh(S/30)</b>`
              : `L = (h<sub>d</sub>[1:${1 + dg.selectorDepth}]W<sub>head</sub><sup>T</sup>)[:200,058]; S = Lattice(Top16(L), h<sub>d</sub>, anchor); S<sub>final</sub> = <b class="hot">30·tanh(S/30)</b>`
            : slOn
              ? `R=1 control (bypassed); when invoked: L = h<sub>d</sub>[1:1+cap]W<sub>sl</sub><sup>T</sup> → S = Lattice(Top16(L)) → <b class="hot">30·tanh(S/30)</b>`
              : `R=1 control (bypassed); when invoked: L = (h<sub>d</sub>[1:1+cap]W<sub>head</sub><sup>T</sup>)[:200,058] → S = Lattice(Top16(L)) → <b class="hot">30·tanh(S/30)</b>`,
          actions: [
            {
              label: slOn ? "Open Draft Shortlist in lm_head →" : "Open Draft Head in lm_head →",
              onClick: () => jumpToScene("vocab", 0, meta, undefined, "draft"),
            },
          ],
        };
      }
      if (sv.visit === null && sv.step === 7) {
        return {
          title: `GPU Stage A · lm_head decode (${rm.headMode.toUpperCase()}, verify)`,
          rows: [
            ["Matmul", `${R} rows × ${fmtInt(TARGET_HEAD_SPEC.projectedRows)}, 30·tanh(z/30), sliced [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}] (${TARGET_HEAD_SPEC.paddingRows} pad rows)`],
            ["Format", rm.headMode === "q8" ? (rm.sharedHead ? "8-bit affine gs64 (shared with drafter)" : "8-bit affine gs64") : rm.headMode === "fp32" ? "fp32 copy" : "bf16"],
            ["Softcap", `logits = ${TARGET_HEAD_SPEC.softcap} · tanh(z / ${TARGET_HEAD_SPEC.softcap})[:200,058]`],
          ],
          eq: `z<sub>verify</sub> = <b class="hot">${targetHeadEqHtml(rm.headMode)}</b>`,
          actions: [{ label: "Open lm_head in Vocabulary Monolith →", onClick: () => jumpToScene("vocab", 0, meta, undefined, "verify") }],
        };
      }
      if (sv.visit !== null && sv.step === 1) {
        const prec = activeAttnPrec(rm);
        const passNum = VISIT_PASS[sv.visit.visit] ?? 1;
        const isPass1 = layerNow < 6 || layerNow >= 18 || passNum === 1;
        const packPlan = resolveAttnPacking(prec, isGlobal(layerNow), isPass1, rm.effectiveTier);
        const attnFmt =
          prec === "bf16" || prec === "head8"
            ? "All projections BF16 (16-bit)"
            : prec === "qvgo8"
              ? "Q, Gate, V, O at 8-bit gs32; K, R, Sink stay BF16"
              : prec === "k8"
                ? "Q, Gate, V, O, K at 8-bit gs32; R, Sink stay BF16"
                : "Q, K, V, Gate, O at 8-bit gs64; R, Sink stay BF16";
        return {
          title: `GPU Stage A · Attention weights (${prec}, L${layerNow} ${isGlobal(layerNow) ? "global" : "sliding"})`,
          rows: [
            ["Reads", "Packed attention projections along rear memory bus"],
            ["Packs", packPlan.packs.map((p) => p.name).join(" · ")],
            ["Bytes / visit", fmtBytes(packPlan.bytesPerVisit)],
            ["Format", attnFmt],
          ],
          eq: `y = <b class="hot">W<sub>attn</sub>(${prec})</b> · x`,
          actions: [{ label: `Inspect L${layerNow} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", layerNow, meta) }],
        };
      }
      const tier = rm.effectiveTier;
      const execMeta = MOE_EXEC_TIER_META[tier];
      return {
        title: tier === "stock" ? `GPU Stage A · Stock weight fetch (${fm.elem}, L${layerNow})` : `GPU Stage A · Decode d[VPT] (${fm.elem}, L${layerNow})`,
        rows: [
          ["Reads", "Packed weights along rear memory bus (without scaling)"],
          [
            "Kernel rule",
            tier === "stock"
              ? fm.globalScale
                ? "Stock MLX QuantizedSwitchLinear calls mx.gather_qmm(rhs_indices=indices) per projection (SwitchGLU calls up/gate/down separately; applies s_b + FP32 weight_scale_2)"
                : "Stock MLX QuantizedSwitchLinear calls mx.gather_qmm(rhs_indices=indices) per projection (SwitchGLU calls up/gate/down separately; applies E8M0 s_b, no global g)"
              : fm.globalScale
                ? "Decode FP4 → d[VPT]; reuse across co-routed x; multiply s_b per group then g_e/2688"
                : "Decode FP8 E4M3 → d[VPT]; reuse across co-routed x; multiply E8M0 s_b per group (no global g)",
          ],
          [
            "Reuse",
            tier === "turbo"
              ? "Turbo run_tile&lt;V≤4&gt;: d[VPT] shared across up to V=4 routes (persistent grid)"
              : tier === "fused"
                ? "Fused run_tile&lt;V≤4&gt;: d[VPT] shared across up to V=4 sorted routes (route-indexed Z-grid)"
                : "None — SwitchGLU calls mx.gather_qmm(rhs_indices=indices) per projection (no cross-route d[VPT] reuse)",
          ],
        ],
        eq:
          tier === "stock"
            ? fm.globalScale
              ? `y = weight_scale_2·Σ(s<sub>b</sub>·Σ x·<b class="hot">dequant_fp4(w)</b>)`
              : `y = Σ(s<sub>b</sub>·Σ x·<b class="hot">dequant_fp8(w)</b>)`
            : fm.globalScale
              ? `d = <b class="hot">dequant_fp4(w)</b> → regs; y = (g<sub>e</sub>/2688)·Σ(s<sub>b</sub>·Σ x·d)`
              : `d = <b class="hot">dequant_fp8(w)</b> → regs; y = Σ(s<sub>b</sub>·Σ x·d)`,
        actions: [{ label: execMeta.cubeActionLabel, onClick: () => jumpToScene("moe-cube", layerNow, meta) }],
      };
    }
    if (i === 2) {
      if (sv.visit === null && sv.step === 0) {
        const slOn = rm.draftHead.shortlistActive;
        return {
          title: "GPU Stage A · Drafter scale factors",
          rows: [
            ["Drafter backbone", rm.drafterQ8 ? "8-bit affine group scales + biases (gs64)" : "None (BF16 drafter backbone)"],
            [slOn ? "Shortlist head" : "Draft head", "FP32 scale + FP32 bias per 64-weight group (36 groups / row)"],
            ["Application", slOn ? "Applied during drafter & shortlist dequantization" : "Applied during drafter & full 201,024-row Q8 draft-head dequantization"],
          ],
          actions: [{ label: "Inspect Head Scales in lm_head →", onClick: () => jumpToScene("vocab", 0, meta, undefined, "draft") }],
        };
      }
      if (sv.visit === null && sv.step === 7) {
        return {
          title: "GPU Stage A · lm_head scale factors",
          rows: [
            [
              "Target lm_head",
              rm.headMode === "q8" ? "FP32 scale + FP32 bias per 64-weight group (36 groups / row)" : `None (${rm.headMode.toUpperCase()} unquantized head)`,
            ],
            ["Application", rm.headMode === "q8" ? "w = s · q + b during target verify matmul" : "Direct floating-point matmul (no dequant scales)"],
          ],
          actions: [{ label: "Inspect Head Scales in lm_head →", onClick: () => jumpToScene("vocab", 0, meta, undefined, "verify") }],
        };
      }
      if (sv.visit !== null && sv.step === 1) {
        const prec = activeAttnPrec(rm);
        return {
          title: `GPU Stage A · Attention scale factors (${prec}, L${layerNow})`,
          rows: [
            [
              "Quantized packs",
              prec === "bf16" || prec === "head8"
                ? "None (all attention projections stay BF16)"
                : prec === "broad8"
                  ? "BF16 affine scale + bias (gs64) on Q, K, V, Gate, O"
                  : prec === "k8"
                    ? "BF16 affine scale + bias (gs32) on Q, Gate, V, O, K"
                    : "BF16 affine scale + bias (gs32) on Q, Gate, V, O",
            ],
            [
              "Unquantized packs",
              prec === "bf16" || prec === "head8" ? "All projections (Q, Gate, V, K, R, Sink, O)" : prec === "qvgo8" ? "K, R, Sink stay BF16 (no scales)" : "R, Sink stay BF16 (no scales)",
            ],
            ["Application", "Applied per K-group during attention projection matmul"],
          ],
          actions: [{ label: `Inspect L${layerNow} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", layerNow, meta) }],
        };
      }
      const l2023Fmt = layerFormat(20, rm.cfg);
      const gTag = rm.effectiveTier === "stock" ? "weight_scale_2" : "g_e / 2,688";
      const gCompact = rm.effectiveTier === "stock" ? "weight_scale_2" : "g_e/2,688";
      return {
        title: "GPU Stage A · Quantization scale factors",
        rows: [
          ["L0–19 NVFP4", `FP8 E4M3 group scales (gs16) + FP32 ${gTag}`],
          [
            l2023Fmt.globalScale ? "L20–23 NVFP4 (Exp 12)" : "L20–23 MXFP8",
            l2023Fmt.globalScale
              ? `FP8 E4M3 group scales (gs16) + FP32 ${gTag} (Exp 12 treatment)`
              : "FP8 E8M0 power-of-2 group scales (gs32), no global scale",
          ],
          ["Active layer", `L${layerNow} (${fm.globalScale ? `FP8 E4M3 gs16 + FP32 ${gCompact}` : "FP8 E8M0 gs32"})`],
          ["Application", rm.effectiveTier === "stock" ? "Scaled inside Stock MLX QuantizedSwitchLinear → mx.gather_qmm (no custom d[VPT] / SSTEP kernel)" : "Applied to partial dots / reduction in Stage B (not pre-scaled in d[VPT])"],
        ],
        actions: [{ label: "Inspect Scale Caps in Expert Cube →", onClick: () => jumpToScene("moe-cube", layerNow, meta) }],
      };
    }
    if (i >= 3 && i <= 34) {
      const slot = i - 3;
      const shown = turbo ? Math.min(32, rm.gridSlots) : 8;
      if (slot >= shown) return null;
      const inDraft = sv.visit === null && sv.step === 0;
      const inHead = sv.visit === null && sv.step === 7;
      const inAttn = sv.visit !== null && sv.step === 1;
      const inRoute = sv.visit !== null && sv.step === 2;
      const inSwiglu = sv.visit !== null && sv.step === 4;
      const inDown = sv.visit !== null && sv.step === 5;
      const inCombine = sv.visit !== null && sv.step === 6;
      const gpuRowSkip = rm.gpuRowSkip;
      const execRows = rm.execRows;
      const execRoutes = rm.execRoutes;
      const reservedRoutes = 8 * R;
      const tierLabel = rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal";
      const slotTitle = turbo
        ? `GPU Stage B · Logical dispatch slot ${slot} of ${rm.gridSlots}`
        : rm.effectiveTier === "fused"
          ? `GPU Stage B · Fused dispatch lane ${slot + 1}/8`
          : `GPU Stage B · Gather QMM lane ${slot + 1}/8`;
      if (inDraft) {
        const dg = rm.draft;
        const headMatName = rm.draftHead.shortlistActive
          ? `shortlist head [${fmtInt(rm.draftHead.projectedRows)} × 2,304]`
          : `full Q8 draft head [${fmtInt(rm.draftHead.projectedRows)} × 2,304]${rm.draftHead.shortlistRequestedButInactive ? " (shortlist requires Turbo)" : ""}`;
        return {
          title: slotTitle,
          rows: dg.drafterInvoked
            ? [
                ["Grid", `DFlash 2 5-layer drafter (trained block ${dg.backboneBlock}: 1 anchor + ${dg.backboneMasks} masks; selector cap=${dg.selectorDepth} → verify width R=${R})`],
                [
                  "Source buffer",
                  `Trained draft block [${dg.backboneBlock}: 1 anchor + ${dg.backboneMasks} mask slots, is_causal=${DFLASH2_SPEC.isCausal}] + projected target context h_ctx → proposal hidden rows [logits_start=1, ${dg.selectorDepth} × 2,304] → ${headMatName}`,
                ],
                [
                  "Inputs",
                  `${rm.drafterQ8 ? "Q8 gs64" : "BF16"} 5-layer drafter backbone × (block embeddings [${dg.backboneBlock}] + projected target context h_ctx) → ${rm.draftHead.shortlistActive ? "raw shortlist logits L" : "full Q8 logits L = (h_d W_head^T)[:200,058]"} → Top-${DFLASH2_SPEC.selectorTopK} selector lattice S → 30·tanh(S/30) (${DFLASH2_SPEC.softcapMode})`,
                ],
                [
                  "Output",
                  dg.wideTree
                    ? `${dg.selectorDepth} proposal hidden rows → [${dg.selectorDepth}, ${DFLASH2_SPEC.selectorTopK}, ${DFLASH2_SPEC.selectorTopK}] corrected lattice (softcapped after correction) → wide tree of 1 anchor + ${dg.treeNodes} draft proposals (verify width R=${R})`
                    : `${dg.selectorDepth} proposal hidden rows → [${dg.selectorDepth}, ${DFLASH2_SPEC.selectorTopK}, ${DFLASH2_SPEC.selectorTopK}] corrected lattice (softcapped after correction) → 1 anchor + ${dg.treeNodes} draft proposals (verify width R=${R})`,
                ],
              ]
            : [
                ["Grid", `R=1 illustrative control (drafter bypassed; trained block ${dg.backboneBlock}: 1 anchor + ${dg.backboneMasks} masks, max cap=${DFLASH2_SPEC.maxCap})`],
                [
                  "Source buffer",
                  `Bypassed at R=1 (when invoked: trained block [${dg.backboneBlock}: 1 anchor + ${dg.backboneMasks} mask slots, is_causal=${DFLASH2_SPEC.isCausal}] + projected target context h_ctx → ≤${DFLASH2_SPEC.maxCap} proposal hidden rows [logits_start=1] → ${headMatName})`,
                ],
                [
                  "Inputs",
                  `No drafter compute at R=1 (when invoked: ${rm.drafterQ8 ? "Q8 gs64" : "BF16"} 5-layer backbone × block [${dg.backboneBlock}] + h_ctx → raw L → Top-${DFLASH2_SPEC.selectorTopK} lattice S → 30·tanh(S/30) ${DFLASH2_SPEC.softcapMode})`,
                ],
                ["Output", "0 proposal hidden rows (drafter bypassed) → 1 anchor + 0 draft proposals (verify width R=1)"],
              ],
          actions: [
            {
              label: rm.draftHead.shortlistActive ? "Open Draft Shortlist in lm_head →" : "Open Draft Head in lm_head →",
              onClick: () => jumpToScene("vocab", 0, meta, undefined, "draft"),
            },
          ],
        };
      }
      if (inHead) {
        return {
          title: slotTitle,
          rows: [
            ["Grid", `Target lm_head projection (${R} × ${fmtInt(TARGET_HEAD_SPEC.projectedRows)}, 30·tanh → [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}])`],
            ["Source buffer", `Final spine hidden state h [${R}, 2,304] bf16`],
            ["Inputs", `${rm.headMode.toUpperCase()} lm_head × h [${R}, 2,304] bf16`],
            ["Output", `Softcapped logits [${R}, ${fmtInt(TARGET_HEAD_SPEC.vocabRows)}] (${targetHeadEqHtml(rm.headMode)})`],
          ],
          actions: [{ label: "Open lm_head in Vocabulary Monolith →", onClick: () => jumpToScene("vocab", 0, meta, undefined, "verify") }],
        };
      }
      if (inAttn) {
        const prec = activeAttnPrec(rm);
        const dcutNote = !rm.draft.drafterInvoked
          ? rm.preset.drafter
            ? "single-row R=1 control (DFlash 2 drafter & D-Cut bypassed)"
            : "single-row decode (no drafter)"
          : gpuRowSkip
            ? `all R=${R} verification rows projected; D-Cut retains ${rm.activeTreeRows}/${R} rows separately in Turbo MoE`
            : !turbo && rm.cfg.dcut !== "off"
              ? `all R=${R} verification rows projected (${tierLabel} executes all R=${R} MoE rows without a GPU row_mask; illustrated tree retention ${rm.activeTreeRows}/${R})`
              : `all R=${R} verification rows projected (D-Cut off)`;
        return {
          title: slotTitle,
          rows: [
            ["Grid", `Attention projections (${prec}, L${layerNow} ${isGlobal(layerNow) ? "global" : "sliding"})`],
            ["Source buffer", `Full verification tensor x [${R}, 2,304] bf16 (${dcutNote})`],
            ["Inputs", `${prec} attention projections × full x [${R}, 2,304] bf16`],
            ["Output", `Q/K/V/Gate/R/Sink → SDPA → O_proj [${R}, 2,304] bf16`],
          ],
          actions: [{ label: `Inspect L${layerNow} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", layerNow, meta) }],
        };
      }
      if (inRoute) {
        const routeThreads = R <= 8 ? R * 128 : R * 64;
        const nonTurboGrid =
          rm.routerOp === "fused_route"
            ? `MTL::Size(1, 1, 1) × (${R * 128}, 1, 1) TG [fused_route; R·128=${R * 128} ≤ ${ROUTE_MAX_THREADS}; projection slot ${slot} idle]`
            : rm.routerOp === "_route_ops"
              ? `MLX ${rm.routerOp} dispatch [R·128=${R * 128} > ROUTE_MAX_THREADS=${ROUTE_MAX_THREADS} fallback; projection slot ${slot} idle]`
              : `Stock MLX ${rm.routerOp} top-8 dispatch [projection slot ${slot} idle]`;
        return {
          title: slotTitle,
          rows: [
            [
              "Grid",
              turbo
                ? `MTL::Size(1, 1, 1) × (${routeThreads}, 1, 1) TG [turbo_route; projection slot ${slot} idle]`
                : nonTurboGrid,
            ],
            [
              "Source buffer",
              turbo
                ? `Router logits [${R}, 128] fp32 + bias [128] fp32${gpuRowSkip ? ` + row_mask[${R}] uint8` : ""}`
                : `Router logits [${R}, 128] + e_score_correction_bias [128] (no GPU row_mask in ${tierLabel})`,
            ],
            [
              "Inputs",
              turbo
                ? gpuRowSkip
                  ? `Mask-aware s=σ(logits), top8(s+bias), w_e=8·s_e/Σs_j & expert sort (${execRows}/${R} active rows → ${execRoutes} active / ${reservedRoutes} reserved routes)`
                  : `s=σ(logits), top8(s+bias), w_e=8·s_e/Σs_j & expert sort across all R=${R} rows → ${execRoutes} active routes (all-ones default mask)`
                : rm.draft.drafterInvoked && rm.cfg.dcut !== "off"
                  ? `${rm.routerOp}: s=σ(logits), top8(s+bias), unbiased norm(s)·8 across all R=${R} rows → ${execRoutes} executed routes (${tierLabel} has no GPU row_mask; illustrated tree retention ${rm.activeTreeRows}/${R})`
                  : `${rm.routerOp}: s=σ(logits), top8(s+bias), unbiased norm(s)·8 across all R=${R} rows → ${execRoutes} executed routes`,
            ],
            ["Output", turbo ? "Scratch header HDR (4,096 B: EIDS | SRC | ORDER | WTS | RUNS | COUNT)" : "Separate routing index / weight temp buffers"],
          ],
          actions: [{ label: turbo ? "Open Route Header in L2 Scratch →" : `Inspect ${tierLabel} Router Launches →`, onClick: () => jumpToScene("scratch", layerNow, meta, "route") }],
        };
      }
      if (inSwiglu) {
        return {
          title: slotTitle,
          rows: [
            [
              "Grid",
              turbo
                ? `MTL::Size(${fmtInt(reservedRoutes * 1152)}, 1, 1) threads × (256, 1, 1) TG [elementwise SwiGLU; projection slot ${slot} idle]`
                : `${tierLabel} separate SwiGLU elementwise Metal dispatch [projection slot ${slot} idle]`,
            ],
            [
              "Source buffer",
              turbo
                ? `UP & GATE scratch slabs (${execRoutes} active / ${reservedRoutes} reserved routes × 1,152 bf16)`
                : `Separate up & gate temp buffers (${execRoutes} executed routes × 1,152 bf16)`,
            ],
            [
              "Inputs",
              turbo
                ? "Softcapped SwiGLU: ((4·tanh(G/4)·σ(G)) · tanh(U/25)) · 25 (reads COUNT[1] active routes; COUNT[0] holds distinct expert runs for projections)"
                : `Softcapped SwiGLU: ((4·tanh(G/4)·σ(G)) · tanh(U/25)) · 25 over all ${execRoutes} executed routes (separate MLX activation, no Turbo scratch counters)`,
            ],
            [
              "Output",
              turbo
                ? `HID scratch slab (off_hid · ${reservedRoutes} reserved routes × 1,152 bf16)`
                : `SwiGLU intermediate activation tensor [${execRoutes} × 1,152 bf16]`,
            ],
          ],
          actions: [{ label: turbo ? "Inspect SwiGLU in L2 Scratch →" : `Inspect ${tierLabel} SwiGLU Launch →`, onClick: () => jumpToScene("scratch", layerNow, meta, "swiglu") }],
        };
      }
      if (inCombine) {
        const isFused = rm.effectiveTier === "fused";
        return {
          title: slotTitle,
          rows: [
            [
              "Grid",
              turbo
                ? `MTL::Size(72, 1, 1) × (32, ${R}, 1) TG [combine_sconv; projection slot ${slot} idle]`
                : isFused
                  ? `Fused Metal combine + _sconv_step(residual) dispatches [projection slot ${slot} idle]`
                  : `Stock MLX separate combine + mlp_sconv + residual dispatches [projection slot ${slot} idle]`,
            ],
            [
              "Source buffer",
              turbo
                ? `DOWN slab (off_down) + WTS + conv_state [1, 3, 2,304] + residual r_t${gpuRowSkip ? ` + row_mask[${R}]` : " (all-ones default mask)"}`
                : `Separate down_proj temp [${execRoutes} × 2,304 bf16] + routing weights + conv_state [1, 3, 2,304] + residual r_t`,
            ],
            [
              "Inputs",
              turbo
                ? COMBINE_SCONV_EQ.inlinePlain
                : isFused
                  ? `${NON_TURBO_COMBINE_EQ.inlineFusedPlain} across all R=${R} rows (standalone inkling_fused.py; Turbo fallback uses fused_combine_mlp_sconv)`
                  : `${NON_TURBO_COMBINE_EQ.inlineStockPlain} across all R=${R} rows`,
            ],
            [
              "Output",
              turbo
                ? `out[0] hidden [1, ${R}, 2,304] bf16 · out[1] conv_win [1, ${3 + R}, 2,304] fp32`
                : isFused
                  ? `hidden [1, ${R}, 2,304] bf16 + conv_cache update (standalone inkling_fused.py)`
                  : `hidden [1, ${R}, 2,304] bf16 + separate mlp_sconv cache update`,
            ],
          ],
          actions: [
            {
              label: turbo
                ? "Inspect Combine+SConv in L2 Scratch →"
                : isFused
                  ? "Inspect Fused Combine + _sconv_step →"
                  : "Inspect Stock Combine + Residual →",
              onClick: () => jumpToScene("scratch", layerNow, meta, "combine"),
            },
          ],
        };
      }
      const tier = rm.effectiveTier;
      const execMeta = MOE_EXEC_TIER_META[tier];
      const gridDesc = inDown
        ? `MTL::Size(1, 288, ${rm.gridSlots}) × (32, 2, 1) TG [down_proj; up/gate use (1, 144, ${rm.gridSlots}) · logical slots, not physical SIMDs]`
        : `MTL::Size(1, 144, ${rm.gridSlots}) × (32, 2, 1) TG [up/gate; down_proj uses (1, 288, ${rm.gridSlots}) · logical slots, not physical SIMDs]`;
      return {
        title: slotTitle,
        rows: [
          [
            "Grid",
            tier === "turbo"
              ? gridDesc
              : tier === "fused"
                ? `Fused Metal ${inDown ? "down_proj" : "up/gate"} _run_kernel (1, ${inDown ? 288 : 144}, ${execRoutes}) × (32, 2, 1) TG`
                : `Stock MLX SwitchMLP mx.gather_qmm (${inDown ? "down_proj" : "up/gate"}; ${execRoutes} routes)`,
          ],
          [
            "Source buffer",
            inDown
              ? turbo
                ? `HID scratch slab (off_hid · ${execRoutes} active / ${reservedRoutes} reserved routes × 1,152 bf16)`
                : `SwiGLU intermediate activation tensor (${execRoutes} executed routes × 1,152 bf16)`
              : turbo
                ? `Incoming x [${R}, 2,304] bf16 (${execRows} active / ${R} reserved rows; ${execRoutes} active / ${reservedRoutes} reserved routes)`
                : `Incoming x [${R}, 2,304] bf16 (all ${execRows}/${R} rows executed → ${execRoutes} routes)`,
          ],
          [
            "Inputs",
            inDown
              ? tier === "turbo"
                ? `Decoded d[VPT] × HID slab [K=1,152, bf16] (${execRoutes} active / ${reservedRoutes} reserved routes)`
                : tier === "fused"
                  ? `Decoded d[VPT] (run_tile&lt;V≤4&gt;) × SwiGLU intermediate tensor [K=1,152, bf16] (${execRoutes} executed routes)`
                  : `SwitchGLU → mx.gather_qmm(rhs_indices=indices) × SwiGLU intermediate tensor [K=1,152, bf16] (${execRoutes} routes; no shared d[VPT])`
              : tier === "turbo"
                ? `Decoded d[VPT] × incoming x [K=2,304, bf16] (${execRoutes} active / ${reservedRoutes} reserved routes)`
                : tier === "fused"
                  ? `Decoded d[VPT] (run_tile&lt;V≤4&gt;) × incoming x [K=2,304, bf16] (${execRoutes} executed routes)`
                  : `SwitchGLU → mx.gather_qmm(rhs_indices=indices) × incoming x [K=2,304, bf16] (${execRoutes} routes; no shared d[VPT])`,
          ],
          [
            "Output",
            inDown
              ? turbo
                ? `DOWN slab [${reservedRoutes} reserved routes × 2,304 bf16] (Stage C)`
                : `down_proj temp tensor [${execRoutes} × 2,304 bf16]`
              : turbo
                ? `UP / GATE slabs [${reservedRoutes} reserved routes × 1,152 bf16] (Stage C)`
                : `up / gate temp tensors [${execRoutes} × 1,152 bf16]`,
          ],
          [
            "Loop",
            tier === "turbo"
              ? `for (u = slot; u &lt; count[0]; u += ${rm.gridSlots}) (COUNT[0] = distinct expert runs)`
              : tier === "fused"
                ? "Fused route-indexed Z-grid: run leaders execute run_tile&lt;V≤4&gt;, followers exit early"
                : "Stock MLX QuantizedSwitchLinear → mx.gather_qmm(rhs_indices=indices) per projection (no run_tile loop)",
          ],
        ],
        actions: [{ label: execMeta.cubeActionLabel, onClick: () => jumpToScene("moe-cube", layerNow, meta) }],
      };
    }
    if (i >= 35 && i <= 39) {
      const curScratchStep: ScratchJumpStep =
        sv.step === 2 ? "route" : sv.step === 3 ? "upgate" : sv.step === 4 ? "swiglu" : sv.step === 5 ? "down" : sv.step === 6 ? "combine" : "route";
      if (!turbo) {
        if (i !== 35) return null;
        return {
          title: `GPU Stage C · DRAM temp spill (${rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal"})`,
          rows: [
            ["Buffer extent", "none (no shared MegaMoE scratch allocation)"],
            [
              "Dispatches / visit",
              rm.dispatchCountExact !== null
                ? `${rm.dispatchCountExact} separate Metal launches writing intermediate buffers (conceptual DRAM spill; physical bus traffic unmeasured)`
                : "7 fixed Metal launches + _route_ops (multiple MLX ops; exact dispatch count unmeasured) writing intermediate buffers",
            ],
          ],
          actions: [{ label: "Compare vs L2 Scratch →", onClick: () => jumpToScene("scratch", layerNow, meta, curScratchStep) }],
        };
      }
      const metaSlab = SCRATCH_SLAB_INFO[i - 35]!;
      const slabStep = (["route", "upgate", "upgate", "swiglu", "down"] as const)[i - 35] ?? "route";
      return {
        title: `GPU Stage C · L2/SLC Scratch (${metaSlab.id})`,
        rows: [
          ["Buffer extent", `${fmtInt(rm.scratchBytesAtWidth)} B active of ${fmtInt(SCRATCH.TOTAL)} B pre-allocated`],
          ["Sub-slab", metaSlab.role],
          ["Residency note", "Conceptual L2/SLC staging from shared buffer reuse (hardware cache hit rate unmeasured)"],
          ["Dispatches", `${DISPATCH_COUNTS.turbo} in ${DISPATCH_COUNTS.turboSteps} barrier steps (1 primitive)`],
        ],
        eq: metaSlab.eq,
        actions: [{ label: "Open Full Scratch Layout →", onClick: () => jumpToScene("scratch", layerNow, meta, slabStep) }],
      };
    }
    if (i === 40) {
      const inDraft = sv.visit === null && sv.step === 0;
      const inHead = sv.visit === null && sv.step === 7;
      const inAttn = sv.visit !== null && sv.step === 1;
      if (inDraft) {
        const draftProposals = Math.max(0, R - 1);
        return {
          title: "GPU Stage D · Output Writeback h'",
          rows: [
            ["Outputs", `1 anchor + ${draftProposals} draft proposals (verify width R=${R}) → 48-visit spine`],
            ["Shape", `[1, ${R}, 2,304] bf16`],
          ],
          eq: "draft tree → 48L verify spine",
        };
      }
      if (inHead) {
        return {
          title: "GPU Stage D · Output Writeback h'",
          rows: [
            ["Outputs", "verified logits[:200,058] → accepted token stream"],
            ["Shape", `[${R}, 200,058]`],
          ],
          eq: "accept longest match ≤ R",
        };
      }
      if (inAttn) {
        return {
          title: "GPU Stage D · Output Writeback h'",
          rows: [
            ["Outputs", "attn output + residual → MoE router"],
            ["Shape", `[1, ${R}, 2,304] bf16`],
          ],
          eq: "h' = h + o<sub>attn</sub>",
        };
      }
      if (turbo) {
        return {
          title: "GPU Stage D · Output Writeback h'",
          rows: [
            ["Combine", COMBINE_SCONV_EQ.combine],
            ["Short-conv", COMBINE_SCONV_EQ.sconv],
            ["Residual & mask", COMBINE_SCONV_EQ.residual],
            ["Outputs", `out[0] hidden [1, ${R}, 2,304] bf16 · out[1] conv_win [1, ${3 + R}, 2,304] fp32`],
          ],
          eq: COMBINE_SCONV_EQ.inlineHtml,
        };
      }
      const isFused = rm.effectiveTier === "fused";
      return {
        title: "GPU Stage D · Output Writeback h'",
        rows: [
          ["Combine", NON_TURBO_COMBINE_EQ.combine],
          [
            "Short-conv + res",
            isFused
              ? `${NON_TURBO_COMBINE_EQ.fusedCall} → single 1/√5 + r_t inside short-conv (standalone inkling_fused.py)`
              : `${NON_TURBO_COMBINE_EQ.stockCall} → single 1/√5 + r_t inside mlp_sconv (language.py) → next spine visit`,
          ],
          ["Shape", `[1, ${R}, 2,304] bf16`],
        ],
        eq: isFused ? NON_TURBO_COMBINE_EQ.inlineFusedHtml : NON_TURBO_COMBINE_EQ.inlineStockHtml,
      };
    }
    if (i === 41 && turbo) {
      const trayStep: ScratchJumpStep =
        sv.step === 2 ? "route" : sv.step === 3 ? "upgate" : sv.step === 4 ? "swiglu" : sv.step === 5 ? "down" : sv.step === 6 ? "combine" : "route";
      return {
        title: "L2/SLC Scratch Tray · MegaMoESConvOp v3",
        rows: [
          ["Total allocation", `${fmtInt(SCRATCH.TOTAL)} B static shared_scratch_buffer (residency conceptual)`],
          ["Active at R=" + R, `${fmtInt(rm.scratchBytesAtWidth)} B`],
        ],
        actions: [{ label: "Open Full Scratch Layout →", onClick: () => jumpToScene("scratch", layerNow, meta, trayStep) }],
      };
    }
    return null;
  }

  const PROJ: [string, number, number][] = [
    ["Q", MODEL.attn.q, 2304],
    ["Gate", MODEL.attn.gate, 2304],
    ["V", MODEL.attn.v, 2304],
    ["K", MODEL.attn.k, 2304],
    ["R", MODEL.attn.r, 2304],
    ["Sink", MODEL.attn.sink, 2304],
    ["O", 2304, MODEL.attn.oIn],
  ];

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(s, meta);
    const on = drafter(rm);
    const R = rows(rm);
    const hb = headBytes(rm);
    const prec = activeAttnPrec(rm);
    const tk = meta?.tele().tokensPerRound ?? ctx?.tele().tokensPerRound ?? null;

    if (field === "layers") {
      if (index >= 24) return null;
      const fm = layerFormat(index, rm.cfg);
      const visits = VISITS.map((x, k) => (x === index ? k + 1 : -1)).filter((x) => x > 0);
      const u = rm.uniqueExperts;
      return {
        title: `Layer ${index} · ${isGlobal(index) ? "global (full) attention" : "sliding attention, 1,024 keys"}`,
        rows: [
          ["Visits", visits.map((v) => `#${v}`).join(", ") + " of 48"],
          ["Experts", `128 × ${fm.label} (${fm.elem} + ${fm.scale} / ${fm.gs})`],
          ["Expert bytes", `${fmtBytes(128 * expertBytes(fm))} per layer`],
          ["Read / visit", `${u.v.toFixed(1)} experts → ${fmtBytes(u.v * expertBytes(fm))}`],
          ["Attention", `${fmtBytes(attnBytesPerVisit(prec))} per visit (${prec})`],
        ],
        eq: `h ← h + <b class="hot">Attn</b>(norm h) ; h ← h + MoE(norm h)`,
        note: ctx ? "Click to expand projections & experts below the spine." : undefined,
        actions: [
          { label: `Open L${index} in Expert Cube →`, onClick: () => jumpToScene("moe-cube", index, meta) },
          { label: `Open L${index} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", index, meta) },
        ],
      };
    }
    if (field === "attn") {
      if (index >= 24) return null;
      const g = isGlobal(index);
      const pack1 = resolveAttnPacking(prec, g, true, rm.effectiveTier);
      const inCore = index >= 6 && index <= 17;
      const splitChanges = inCore && !g;
      const pack2 = splitChanges ? resolveAttnPacking(prec, g, false, rm.effectiveTier) : null;
      const pack1Label =
        rm.effectiveTier !== "turbo"
          ? "Projections (separate)"
          : g
            ? inCore
              ? "Passes 1–3 (global split)"
              : "Packs (global split)"
            : inCore
              ? "Pass 1 (single_in)"
              : "Packs (single_in)";
      const eqAttn = pack1.singleIn
        ? rm.effectiveTier === "turbo"
          ? `y = <b class="hot">${pack1.packs[0]!.name}</b> · x → a = σ(gate) ⊙ Attn → O`
          : `Q, Gate, V, K, R, Sink(x) → <b class="hot">a = σ(gate) ⊙ Attn</b> → O(a)`
        : `Q/G/R/S(p<sub>0</sub>), K(p<sub>1</sub>), V(p<sub>2</sub>) → <b class="hot">a = σ(gate) ⊙ Attn</b> → O(a)`;
      return {
        title: `Layer ${index} attention weights (${g ? "global" : "sliding"})`,
        rows: [
          ["Projections", "Q 3,072 · Gate 3,072 · V 1,024 · K 1,024 · R 384 · Sink 24 · O 2,304×3,072"],
          ["Precision", prec],
          ["Bytes / visit", fmtBytes(pack1.bytesPerVisit)],
          ["Inputs", g ? "p0 → Q/Gate/R/Sink · p1 → K · p2 → V (all passes)" : inCore ? "Pass 1: x (single_in) · Passes 2–3: (p0, p1, p2) controller streams" : "x (single_in) · O consumes a = σ(gate) ⊙ attn_out"],
          [pack1Label, pack1.packs.map((x) => x.name).join(" · ")],
          ...(pack2 ? [["Passes 2–3 (ctrl-split)", pack2.packs.map((x) => x.name).join(" · ")] as [string, string]] : []),
        ],
        eq: eqAttn,
        note: inCore
          ? g
            ? `Global core layer L${index} uses split packs on all 3 passes (single_in applies only to sliding layers on pass 1).`
            : `Sliding core layer L${index} uses single_in packing on pass 1 (visits 6–17) and controller-split packs on passes 2–3 (visits 18–41).`
          : g
            ? `Global layer L${index} uses split packs (single_in applies only to sliding layers on pass 1).`
            : undefined,
        actions: [{ label: `Inspect L${index} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", index, meta) }],
      };
    }
    if (field === "bank") {
      if (index > 30) return null;
      if (index < 24) {
        const fm = layerFormat(index, rm.cfg);
        return {
          title: `Unified memory · layer ${index} experts`,
          rows: [
            ["Tensor", "up/gate [128, 1152, 2304] · down [128, 2304, 1152]"],
            ["Format", fm.label],
            ["Bytes", fmtBytes(128 * expertBytes(fm))],
          ],
          note: "Static weights in unified memory. Routed experts stream on demand along the rear bus into GPU Stage A Dequant.",
        };
      }
      if (index < 29) {
        if (!on) return null;
        return {
          title: `Unified memory · drafter layer ${index - 24}`,
          rows: [
            ["Shape", "32 Q heads, 8 KV, MLP 6,912"],
            ["Format", rm.drafterQ8 ? "8-bit affine gs64 (fc + dense)" : "bf16"],
            ["Bytes (resident)", `${fmtBytes(rm.residentDrafterBytes)} total`],
            ["Read / round", rm.draft.drafterInvoked ? fmtBytes(rm.drafterBytes) : "0 B (bypassed at R=1)"],
          ],
        };
      }
      if (index === 29) {
        return {
          title: "Unified memory · lm_head",
          rows: [
            ["Shape", "[201,024 × 2,304]"],
            [
              "Precision",
              hb === HEAD_Q8
                ? on
                  ? "8-bit gs64, fp32 scale+bias, shared with drafter (−521 MB)"
                  : "8-bit gs64, fp32 scale+bias"
                : hb === HEAD_FP32
                  ? "fp32 copy (stock)"
                  : on
                    ? "bf16 (target) + 521 MB 8-bit drafter copy"
                    : "bf16 (target only; no drafter)",
            ],
            ["Bytes", fmtBytes(hb)],
          ],
        };
      }
      return { title: "Unified memory (M3 Max)", rows: [["Roofline", "329.1 GB/s measured"]] };
    }
    if (field === "gpu") return describeGpu(index, rm, s, meta);
    if (field === "draft") {
      if (!on || index >= 7 + R) return null;
      if (index < 5) {
        return {
          title: `DFlash 2 drafter layer ${index}`,
          rows: [
            ["Shape", "H 2,304 · 32 Q heads · 8 KV · inter 6,912"],
            ["Format", rm.drafterQ8 ? "8-bit affine gs64 (install_turbo_drafter)" : "bf16"],
            ["Read / round", rm.draft.drafterInvoked ? `${fmtBytes(rm.drafterBytes)} (5L + fc/conv)` : "0 B (bypassed at R=1; checkpoint resident)"],
          ],
        };
      }
      if (index === 5 || index === 6) {
        return {
          title: rm.draftHead.shortlistActive ? "Drafter shortlist on lm_head" : "Drafter full Q8 head",
          rows: [
            ["Status", rm.draft.drafterInvoked ? (rm.draftHead.shortlistActive ? "active shortlist matmul" : "full 201,024-row Q8 matmul") : "bypassed at R=1 (0 B read/rd)"],
            [
              "Base rows",
              rm.draftHead.shortlistActive
                ? `${fmtInt(rm.draftHead.projectedRows)} of 200,058 (+ ≤2,048 OOV prompt rows)`
                : `${fmtInt(TARGET_HEAD_SPEC.projectedRows)} padded Q8 rows → 200,058 vocab`,
            ],
            [
              "Bytes / round",
              !rm.draft.drafterInvoked
                ? "0 B (bypassed at R=1)"
                : rm.draftHead.shortlistActive
                  ? `${fmtBytes(rm.draftHead.readBytes)} base (+0..2,048 OOV ≤ +${fmtBytes(rm.draftHead.maxExtraBytes)})`
                  : `${fmtBytes(rm.draftHead.readBytes)} (draft_head)`,
            ],
            [
              "Selection",
              rm.draftHead.shortlistRequestedButInactive
                ? `Full 201,024 Q8 copy active in ${rm.effectiveTier} (FR-Spec shortlist requires Turbo)`
                : rm.draftHead.shortlistActive && rm.cfg.shortlist === "65536"
                  ? "65,536 stock-ranked (multilingual fallback >5% non-ASCII)"
                  : rm.draftHead.shortlistActive && rm.cfg.shortlist === "49152"
                    ? "Exp 15 empirical frequency-ranked (local use)"
                    : "Full 201,024-row padded vocabulary (0 OOV)",
            ],
          ],
        };
      }
      if (!rm.draft.drafterInvoked) return null;
      const nodeIdx = index - 7;
      const n = rm.tree[nodeIdx];
      if (!n) return null;
      const ver = rm.verification;
      const pred = ver ? ver.targetPreds[nodeIdx] : rm.execRowMask[nodeIdx] ? n.targetNext : null;
      return {
        title: nodeIdx === 0 ? `Row 0 · prev-round anchor ("${n.token}")` : `Draft node ${nodeIdx} ("${n.token}") · depth ${n.depth}`,
        rows: [
          ["Role", nodeIdx === 0 ? "Already emitted last round (not counted in this round's emitted output)" : `Candidate draft #${nodeIdx} proposed after "${rm.tree[n.parent]?.token ?? ""}"`],
          ["Conditional p", nodeIdx === 0 ? "1.00 (anchor)" : n.condP.toFixed(2)],
          ["Cumulative ∏p", `${n.cumP.toFixed(3)} (illustrative)`],
          ["D-Cut rule", n.reason],
          ["Target predicts", pred !== null ? `target_next[${nodeIdx}] = "${pred}" (illustrative)` : "skipped by GPU row_mask (pruned)"],
        ],
        eq: `keep<sub>r</sub> = (r ≤ 1) ∨ (<b class="hot">∏p ≥ τ</b> ∧ keep<sub>parent</sub>)`,
      };
    }
    if (field === "mask") {
      if (!on || index >= R) return null;
      const n = rm.tree[index];
      if (!n) return null;
      if (!rm.draft.drafterInvoked) {
        return {
          title: `Draft row ${index} · anchor (drafter & D-Cut bypassed at R=1)`,
          rows: [
            ["Token", `${n.token} · depth 0`],
            [
              "Decision",
              effectiveTurbo(rm)
                ? "R=1 single-row control: DFlash 2 & D-Cut pruning bypassed (no draft tree; MegaMoESConvOp uses its preallocated all-ones default mask)"
                : "R=1 single-row control: DFlash 2 & D-Cut bypassed (no draft tree or GPU row_mask allocated)",
            ],
            ["Sync", "0 draft proposals; all 48 target visits execute on row 0"],
          ],
        };
      }
      const dcutOn = rm.cfg.dcut !== "off";
      const gpuMaskActive = dcutOn && effectiveTurbo(rm);
      if (!dcutOn) {
        return {
          title: `Draft row ${index} · active (D-Cut off)`,
          rows: [
            ["Token", `${n.token} · depth ${n.depth}`],
            ["Decision", "unpruned (D-Cut off; row_mask = None in native tree_sampling.py)"],
            [
              "Sync",
              effectiveTurbo(rm)
                ? `no D-Cut pruning mask passed; MegaMoESConvOp uses its preallocated all-ones default mask across all R=${R} rows`
                : `no GPU pruning mask allocated; all R=${R} rows execute`,
            ],
          ],
        };
      }
      return {
        title: gpuMaskActive ? `row_mask[${index}] = ${n.keep ? 1 : 0} (uint8 on GPU)` : `Draft tree row ${index} · ${n.keep ? "kept" : "cut"} (no Fused GPU row_mask)`,
        rows: [
          ["Token", `${n.token} · depth ${n.depth}`],
          ["Decision", n.reason],
          [
            "Sync",
            gpuMaskActive
              ? "zero CPU sync: MegaMoESConvOp skips masked rows directly"
              : `D-Cut active on illustrated draft tree; Fused Metal executes all R=${R} rows (Turbo MegaMoE required for in-kernel skip)`,
          ],
        ],
      };
    }
    if (field === "head") {
      if (index === 0) {
        return {
          title: "lm_head verify",
          rows: [
            ["Matmul", `${R} rows × ${fmtInt(TARGET_HEAD_SPEC.projectedRows)}, 30·tanh → [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}]`],
            ["Bytes", fmtBytes(hb)],
            ["Precision", rm.headMode],
            ["Softcap", `logits = ${TARGET_HEAD_SPEC.softcap} · tanh(z / ${TARGET_HEAD_SPEC.softcap})[:200,058]`],
          ],
          eq: `z<sub>r</sub> = <b class="hot">${targetHeadEqHtml(rm.headMode)}</b>`,
        };
      }
      const ver = rm.verification;
      const em = ver?.emitted[index - 1];
      if (!ver || !em || index < 1 || index > 8) return null;
      const fromTok = rm.tree[em.fromNodeId]?.token ?? `#${em.fromNodeId}`;
      const seqStr = ver.emitted.map((e) => e.text).join(" ");
      if (em.kind === "bonus") {
        return {
          title: `Emitted token ${index}: "${em.text}" (+1 bonus target token)`,
          rows: [
            ["Predicted by", `target_next[${em.fromNodeId}] after last matched row ${em.fromNodeId} ("${fromTok}")`],
            ["Why bonus", `No surviving child of row ${em.fromNodeId} proposed "${em.text}" — walk_masked stops and emits target's prediction for free`],
            ["Output sequence", `${seqStr} (${ver.acceptedDraftIds.length} matched drafts + 1 bonus = ${ver.emitted.length} new; row 0 "def" was prev round)`],
            ["Recorded mean", tk !== null ? `${tk.toFixed(2)} tok/rd` : "unmeasured (What-if)"],
          ],
          eq: `committed = [tree[r] for r in path[1:]] + [<b class="hot">bonus</b>]`,
        };
      }
      if (em.kind === "target-next") {
        return {
          title: `Emitted token 1: "${em.text}" (target next after prev "def")`,
          rows: [
            ["Input anchor", `row 0 ("${fromTok}", emitted in previous round)`],
            ["Predicted by", `target_next[0] = "${em.text}" (1-token decode, no drafter)`],
            ["Tokens / round", "1.00 (derived)"],
          ],
          eq: `next = argmax(<b class="hot">lm_head(h<sub>0</sub>)</b>)`,
        };
      }
      return {
        title: `Emitted token ${index}: "${em.text}" (matched draft row ${em.nodeId})`,
        rows: [
          ["Predicted by", `target_next[${em.fromNodeId}] after row ${em.fromNodeId} ("${fromTok}")`],
          ["Match rule", `equals unpruned draft row ${em.nodeId} ("${em.text}") → walk_masked advances`],
          ["Output sequence", `${seqStr} (${ver.acceptedDraftIds.length} matched drafts + 1 bonus = ${ver.emitted.length} new)`],
          ["Recorded mean", tk !== null ? `${tk.toFixed(2)} tok/rd` : "unmeasured (What-if)"],
        ],
        eq: `walk_masked: <b class="hot">tree[${em.nodeId}] == target_next[${em.fromNodeId}]</b>`,
      };
    }
    if (field === "packets") {
      if (index >= 48) return null;
      const sv = currentStep(meta);
      const v = sv.visit;
      const fm = v ? layerFormat(v.layer, rm.cfg) : null;
      if (index < 16) {
        if (v && sv.step === 1) {
          const dt =
            prec === "bf16" || prec === "head8"
              ? "bf16 projections"
              : prec === "qvgo8"
                ? "8-bit gs32 (Q/Gate/V/O) + bf16 (K/R/Sink)"
                : prec === "k8"
                  ? "8-bit gs32 (Q/Gate/V/O/K) + bf16 (R/Sink)"
                  : "8-bit gs64 (Q/K/V/Gate/O) + bf16 (R/Sink)";
          return {
            title: "Attention weight slice in flight (rear bus → GPU Stage A)",
            rows: [
              ["Path", "Unified Memory → GPU Stage A attention decode (bandwidth-bound)"],
              ["Source", `layer ${v.layer} attention (${prec}, ${isGlobal(v.layer) ? "global" : "sliding"})`],
              ["Data type", dt],
              ["Bytes / visit", fmtBytes(attnBytesPerVisit(prec))],
            ],
            eq: `t<sub>visit</sub> ≥ <b class="hot">bytes</b> ÷ 329.1 GB/s`,
          };
        }
        if (!v && sv.step === 0 && rm.draft.drafterInvoked) {
          return {
            title: "Draft weight slice in flight (rear bus → GPU Stage A)",
            rows: [
              ["Path", "Unified Memory → GPU Stage A drafter decode (bandwidth-bound)"],
              ["Source", rm.draftHead.shortlistActive ? "DFlash 2 5-layer drafter + shortlist lm_head" : "DFlash 2 5-layer drafter + full Q8 draft_head"],
              ["Backbone format", rm.drafterQ8 ? "8-bit affine gs64 (5 layers)" : "BF16 (5 layers)"],
              [
                rm.draftHead.shortlistActive ? "Shortlist head" : "Draft head",
                rm.sharedHead
                  ? "8-bit affine gs64 (shared target head)"
                  : rm.draftHead.shortlistActive
                    ? "8-bit affine gs64 shortlist from separate drafter copy"
                    : "8-bit affine gs64 (separate 521 MB drafter copy)",
              ],
              [
                "Bytes / round",
                rm.draftHead.shortlistActive
                  ? `${fmtBytes(rm.drafterBytes)} backbone · ${fmtBytes(rm.draftHead.readBytes)} draft_head (${fmtInt(rm.draftHead.projectedRows)} base rows; +0..2,048 OOV ≤ +${fmtBytes(rm.draftHead.maxExtraBytes)})`
                  : `${fmtBytes(rm.drafterBytes)} backbone · ${fmtBytes(rm.draftHead.readBytes)} draft_head (${fmtInt(rm.draftHead.projectedRows)} rows)`,
              ],
            ],
            eq: `t<sub>draft</sub> ≥ <b class="hot">bytes</b> ÷ 329.1 GB/s`,
          };
        }
        if (!v && sv.step === 7) {
          return {
            title: "Head verify weight slice in flight (rear bus → GPU Stage A)",
            rows: [
              ["Path", "Unified Memory → GPU Stage A target lm_head verify (bandwidth-bound)"],
              ["Source", `target lm_head (${rm.headMode.toUpperCase()})`],
              ["Data type", rm.headMode === "q8" ? "8-bit affine gs64 + fp32 scale, bias" : rm.headMode === "fp32" ? "fp32 copy" : "bf16"],
              ["Bytes / round", fmtBytes(hb)],
              ["Roofline floor", `${(hb / (329.1 * 1e6)).toFixed(2)} ms at 329.1 GB/s (derived)`],
            ],
            eq: `t<sub>head</sub> ≥ <b class="hot">bytes</b> ÷ 329.1 GB/s`,
          };
        }
        return {
          title:
            rm.effectiveTier === "stock"
              ? "Weight slice in flight (rear bus → GPU Stage A Gather QMM)"
              : "Weight slice in flight (rear bus → GPU Stage A Dequant)",
          rows: [
            [
              "Path",
              rm.effectiveTier === "stock"
                ? "Unified Memory → Stock MLX mx.gather_qmm weight fetch (bandwidth-bound)"
                : "Unified Memory → GPU Stage A d[VPT] (bandwidth-bound)",
            ],
            ["Source", `layer ${v!.layer} routed experts`],
            ["Data type", `${fm!.elem} + ${fm!.scale} / ${fm!.gs}`],
            ["Bytes / visit", fmtBytes(rm.uniqueExperts.v * expertBytes(fm!))],
          ],
          eq: `t<sub>visit</sub> ≥ <b class="hot">bytes</b> ÷ 329.1 GB/s`,
        };
      }
      if (index < 32) {
        const row = index - 16;
        if (row >= R) return null;
        return {
          title:
            rm.effectiveTier === "stock"
              ? `Activation vector row ${row} (spine → GPU Stage B Gather QMM)`
              : `Activation vector row ${row} (spine → GPU Stage B SIMD)`,
          rows: [
            ["Shape", `[1, 2,304] bf16 (of R = ${R})`],
            [
              "Target",
              rm.effectiveTier === "stock"
                ? "Consumed by Stock MLX mx.gather_qmm inside SwitchGLU projection"
                : "Meets decoded weight registers d[VPT] inside Stage B compute loop",
            ],
          ],
        };
      }
      const row = index - 32;
      if (row >= R) return null;
      return {
        title: `Writeback result h' row ${row} (GPU Stage D → spine)`,
        rows: [
          ["Path", effectiveTurbo(rm) ? "GPU Stage C Scratch → Stage D Writeback → spine" : "Stage D residual add → spine"],
          ["Shape", `[1, 2,304] bf16 (of R = ${R})`],
        ],
      };
    }
    if (field === "detail" && index >= 0 && index < 135) {
      const sv = currentStep(meta);
      const optLayerRaw = s.opts["pipeline.detailLayer"];
      const optLayer = optLayerRaw !== undefined ? Number(optLayerRaw) : NaN;
      const detailLayer =
        selected >= 0
          ? selected
          : Number.isInteger(optLayer) && optLayer >= 0 && optLayer < 24
            ? optLayer
            : sv.visit
              ? sv.visit.layer
              : 3;
      if (detailLayer < 0 || detailLayer >= 24) return null;
      if (index < 7) {
        const name = PROJ_NAMES[index]!;
        const [, n, k] = PROJ[index]!;
        const pId = name.toLowerCase() as "q" | "gate" | "v" | "k" | "r" | "sink" | "o";
        const curPass = sv.visit && sv.visit.layer === detailLayer ? (VISIT_PASS[sv.visit.visit] ?? 1) : detailLayer < 6 || detailLayer >= 18 ? 1 : 2;
        const packPlan = resolveAttnPacking(prec, isGlobal(detailLayer), curPass === 1, rm.effectiveTier);
        const spec = packPlan.projections[pId];
        const inSym = pId === "o" ? "a" : packPlan.singleIn ? "x" : pId === "k" ? "p<sub>1</sub>" : pId === "v" ? "p<sub>2</sub>" : "p<sub>0</sub>";
        const inDesc =
          pId === "o"
            ? "a = σ(gate) ⊙ attn_out [R, 3,072] bf16"
            : packPlan.singleIn
              ? "x [R, 2,304] bf16 (single_in)"
              : pId === "k"
                ? "p1 [R, 2,304] bf16 (K stream)"
                : pId === "v"
                  ? "p2 [R, 2,304] bf16 (V stream)"
                  : "p0 [R, 2,304] bf16 (Q/Gate/R/Sink stream)";
        return {
          title: `Layer ${detailLayer} · ${name} projection`,
          rows: [
            ["Shape", `[${fmtInt(n)} × ${fmtInt(k)}]`],
            ["Data type", spec.bits === 8 ? `8-bit affine gs${spec.gs} + bf16 scale, bias` : "bf16"],
            ["Bytes", `${fmtInt(spec.bytes)} B (${spec.bytesPerWeight} B / weight)`],
            ["Input", inDesc],
          ],
          eq: pId === "o" ? `y = <b class="hot">W<sub>O</sub></b> · a &nbsp;(a = σ(gate) ⊙ attn_out)` : `y = <b class="hot">W<sub>${name}</sub></b> · ${inSym}`,
          actions: [{ label: `Open L${detailLayer} in qvgo8 →`, onClick: () => jumpToScene("attn-pack", detailLayer, meta) }],
        };
      }
      const e = index - 7;
      const fm = layerFormat(detailLayer, rm.cfg);
      const isRoutedSample =
        ctx && selected >= 0 ? detail.visibleAlpha(index) > 0.5 : rm.routing.sample.byExpert.has(e);
      return {
        title: `Layer ${detailLayer} · expert #${e}`,
        rows: [
          ["Shape", "up/gate [1,152 × 2,304] · down [2,304 × 1,152]"],
          ["Data type", `${fm.elem} + ${fm.scale} / ${fm.gs}${fm.globalScale ? " + FP32 global" : ""}`],
          ["Bytes", `${fmtInt(expertBytes(fm))} B`],
          ["This visit", isRoutedSample ? "routed (sample)" : "not routed"],
        ],
        eq: `y = Σ<sub>e∈top8</sub> <b class="hot">w<sub>e</sub></b> · down<sub>e</sub>(SwiGLU(up<sub>e</sub> x, gate<sub>e</sub> x))`,
        actions: [{ label: `Open L${detailLayer} in Expert Cube →`, onClick: () => jumpToScene("moe-cube", detailLayer, meta) }],
      };
    }
    return null;
  }

  function wire() {
    layers.describe = (l) => describeField("layers", l, st);
    layers.onClick = (l) => {
      if (!showSpine()) return;
      selected = selected === l ? -1 : l;
      layoutDetail();
      if (selected >= 0) ctx.engine.flyTo([lx(selected) + 4, 2, 22], [lx(selected), -1.0, 1.8], 550);
    };
    attn.describe = (l) => describeField("attn", l, st);
    bank.describe = (i) => describeField("bank", i, st);
    gpu.describe = (i) => describeField("gpu", i, st);
    draft.describe = (i) => describeField("draft", i, st);
    mask.describe = (i) => describeField("mask", i, st);
    head.describe = (i) => describeField("head", i, st);
    pk.describe = (i) => describeField("packets", i, st);
    detail.describe = (i) => describeField("detail", i, st);
  }

  return {
    id: "pipeline",
    title: "End-to-end speculative round",
    tab: "Pipeline",
    views: [
      {
        name: "Overview",
        pos: [0.5, 13.0, 46],
        target: [-1.0, -0.3, 0],
        bounds: { min: [-16.6, -7.2, -3.2], max: [14.6, 8.0, 3.2] },
      },
      {
        name: "1 · Draft & D-Cut",
        pos: [-14.2, 3.6, 15.8],
        target: [-12.2, -0.1, 0],
        bounds: { min: [-16.2, -2.5, -1.2], max: [-9.2, 2.6, 1.2] },
      },
      { name: "2 · Looped core", pos: [2, 12.5, 22], target: [-0.8, 0, 0] },
      { name: "3 · Attention", pos: [3.2, 5.5, 21], target: [-1.0, 1.5, 0] },
      {
        name: "4 · MoE & GPU",
        pos: [-1.2, 8.8, 22.0],
        target: [-1.2, 5.2, 0],
        bounds: { min: [-9.0, 3.6, -1.8], max: [6.4, 7.6, 1.8] },
      },
      { name: "5 · Head verify", pos: [17, 4.2, 14], target: [11.8, 0, 0] },
      { name: "Memory bank", pos: [2, 2.5, 32], target: [-1.2, -5.0, 0] },
    ],
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-7.2);
      bank = c.field({ count: 31, name: "bank", edgeOpacity: 0.7 });
      layers = c.field({ count: 24, name: "layers" });
      attn = c.field({ count: 24, name: "attn" });
      gpu = c.field({ count: 42, name: "gpu", edgeOpacity: 0.8 });
      draft = c.field({ count: 23, name: "draft" });
      mask = c.field({ count: 16, name: "mask", opaque: true });
      head = c.field({ count: 9, name: "head" });
      pk = c.field({ count: 48, name: "packets", opaque: true, edges: false });
      tok = c.field({ count: 16, name: "tokens", opaque: true });
      detail = c.field({ count: 7 + 128, name: "detail" });
      lines = c.lines(1280);
      L.bank = c.labels.add({ html: "Unified memory · static weights (height ∝ bytes)", at: [0, 0, 0], cls: "m", priority: 3 });
      L.gpu = c.labels.add({ html: "", at: [0, 0, 0], priority: 9 });
      L.gpuDeq = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.8, maxDist: 36 });
      L.gpuSimd = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.7, maxDist: 36 });
      L.gpuScratch = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.6, maxDist: 36 });
      L.gpuOut = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.5, maxDist: 36 });
      L.draft = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, align: "l" });
      L.draftTree = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7.2, maxDist: 22, align: "l" });
      L.mask = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 5, align: "c" });
      L.pro = c.labels.add({ html: "0–5", at: [0, 0, 0], cls: "m", priority: 2 });
      L.core = c.labels.add({ html: "", at: [0, 0, 0], priority: 8 });
      L.tail = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 2 });
      L.head = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, align: "r" });
      L.acc = c.labels.add({ html: "", at: [0, 0, 0], priority: 6, accent: "teal", align: "r" });
      L.stage = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, accent: "teal" });
      L.detail = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, allowGeoOverlap: true });
      for (let i = 0; i < 7; i++) {
        LD.push(c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7.5 - i * 0.05, allowGeoOverlap: true }));
      }
      for (let i = 0; i < 8; i++) {
        LDraft.push(c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.4 - i * 0.05, maxDist: 24 }));
      }
      wire();
    },
    sync(s, ch) {
      st = s;
      const has = (k: Key) => ch === null || ch.has(k);
      if (has("opts")) setFocus(s.opts["pipeline.focus"]);
      if (has("explode")) {
        ex = smooth(0.0, 0.6, s.explode);
        ey = smooth(0.2, 0.8, s.explode);
        ez = smooth(0.4, 1.0, s.explode);
      }
      if (ch === null || ["explode", "preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after", "opts"].some((k) => ch.has(k as Key))) {
        layout();
      }
    },
    frame(_dt, t) {
      lastT = t;
      frameStep(t);
    },
    equation(t, _s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const rm = ctx?.round() ?? meta?.round();
      if (!plan || !rm) return { label: "Round pipeline", html: "48× [ Attn(h) + MoE(h) ] → lm_head" };
      const sv = stepAt(plan, t);
      const H = (active: boolean, txt: string) => (active ? `<b class="hot">${txt}</b>` : txt);
      const isDraft = rm.draft.drafterInvoked && sv.step === 0;
      const isAttn = sv.step === 1;
      const isMoe = sv.step >= 2 && sv.step <= 6;
      const isHead = sv.step === 7;
      const l = sv.visit
        ? `V${sv.visit.visit + 1}/48 · L${sv.visit.layer}`
        : isDraft
          ? "S1 · DFlash 2"
          : "S5 · Verify";
      const moeName =
        rm.effectiveTier === "turbo"
          ? rm.gpuRowSkip
            ? "MegaMoE<sub>v3</sub>(h, mask)"
            : "MegaMoE<sub>v3</sub>(h)"
          : rm.effectiveTier === "stock"
            ? "StockMoE(h)"
            : "FusedMoE(h)";
      const headExpr = targetHeadEqHtml(rm.headMode);
      const prefix = rm.preset.drafter
        ? rm.draft.drafterInvoked
          ? `${H(isDraft, `Draft(${rm.draft.selectorDepth}×${fmtInt(rm.draftHead.projectedRows)})`)}→`
          : `${H(false, "BypassDraft(R=1)")}→`
        : `${H(false, "Decode(1)")}→`;
      return {
        label: l,
        html: `${prefix}48×[${H(isAttn, `Attn<sub>${rm.attnPrecEffective}</sub>(h)`)}+${H(isMoe, moeName)}]<sub>R=${rm.activeWidth}</sub>→${H(isHead, headExpr)}`,
      };
    },
    describeObject(field, index, s, meta) {
      return describeField(field, index, s, meta);
    },
    objects(_s, meta?: SceneMetaCtx) {
      const rm = ctx?.round() ?? meta?.round();
      if (!rm) return [];
      const prec = rm.attnPrecEffective;
      const l21Fmt = rm.l2023Effective === "nvfp4" ? "NVFP4" : "MXFP8";
      const turbo = rm.effectiveTier === "turbo";
      const firstRouted = rm.routing.sample.runs[0]?.expert ?? 0;
      const list: SceneObjectRef[] = [
        {
          label: rm.effectiveTier === "stock" ? "Stage A · Stock weight fetch (MLX)" : "Stage A · Dequant d[VPT]",
          field: "gpu",
          index: 1,
        },
        {
          label:
            rm.effectiveTier === "stock"
              ? "Stage B · Gather QMM lane #0"
              : `Stage B · SIMD ${turbo ? "slot #0" : "compute #0"}`,
          field: "gpu",
          index: 3,
        },
        { label: turbo ? "Stage C · L2 Scratch (UP)" : `Stage C · DRAM spill (${rm.effectiveTier})`, field: "gpu", index: 36 - (turbo ? 0 : 1) },
        { label: "Stage D · Writeback h'", field: "gpu", index: 40 },
        { label: "Layer 3 (NVFP4 sliding)", field: "layers", index: 3 },
        { label: `Layer 21 (${l21Fmt})`, field: "layers", index: 21 },
        { label: `Active layer · Q projection (${projPrecTag(prec, "q")})`, field: "detail", index: 0 },
        { label: `Active layer · K projection (${projPrecTag(prec, "k")})`, field: "detail", index: 3 },
        { label: `Active layer · O projection (${projPrecTag(prec, "o")})`, field: "detail", index: 6 },
        { label: `Active layer · Expert #${firstRouted} (routed)`, field: "detail", index: 7 + firstRouted },
        { label: "Target lm_head verify", field: "head", index: 0 },
        ...(rm.verification
          ? [
              {
                label: rm.draft.drafterInvoked
                  ? `Emitted +1 bonus ("${rm.verification.bonusToken}")`
                  : `Emitted next token ("${rm.verification.bonusToken}")`,
                field: "head",
                index: rm.verification.emitted.length,
              },
            ]
          : []),
      ];
      if (rm.draft.drafterInvoked) {
        list.unshift({
          label: rm.draftHead.shortlistActive
            ? `DFlash 2 shortlist (${fmtInt(rm.draftHead.projectedRows)} base)`
            : "DFlash 2 full Q8 draft head (201,024)",
          field: "draft",
          index: 6,
        });
        list.push({
          label: rm.cfg.dcut === "off" ? "Draft row 0 (D-Cut off)" : turbo ? "row_mask[0]" : "Draft tree row 0 (no Fused GPU mask)",
          field: "mask",
          index: 0,
        });
      } else if (rm.preset.drafter) {
        list.unshift({ label: "DFlash 2 draft head (bypassed R=1)", field: "draft", index: 6 });
      }
      return list;
    },
    events(plan, s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const activeD = rm ? rm.draft.drafterInvoked : PRESETS[s.preset].drafter && s.R > 1;
      return buildTimelineEvents(plan, 0, plan.total, activeD);
    },
    caption(s, meta?: SceneMetaCtx) {
      const tk = ctx?.tele() ?? meta?.tele();
      const rm = ctx?.round() ?? meta?.round();
      const p = PRESETS[rm?.effectivePresetId ?? s.preset];
      const bm = rm ? effectiveBenchmarkMeta(rm) : p;
      const b = tk?.bytes;
      const rowsN = rm ? rm.activeWidth : p.drafter ? s.R : 1;
      const activeD = rm ? rm.draft.drafterInvoked : p.drafter && s.R > 1;
      const roundKind = tk?.cells.find((c) => c.key === "round")?.kind ?? "measured";
      const moeProv = rm?.uniqueExperts.kind ?? "derived";
      const isPart2 = rm?.effectivePresetId === "turbo-v2" || rm?.effectivePresetId === "turbo-v3";
      const accClause =
        rm?.acceptedTokensTarget != null
          ? `across ${rm.acceptedTokensTarget.toFixed(2)} emitted tokens/round (${rm.acceptedProvenance}${isPart2 ? ", incl. first token" : ""})`
          : `across an unmeasured acceptance count (switch to a recorded preset for measured tok/rd)`;
      let takeaway: string;
      const headDesc = rm?.headMode === "q8" ? "521.05 MB 8-bit head" : rm?.headMode === "bf16" ? "926.32 MB bf16 head" : "1.85 GB fp32 head";
      if (!p.drafter) {
        if (rm?.effectiveTier === "stock") {
          takeaway = `Stock MLX walks all 48 layer visits (${b ? fmtBytes(b.total) : "6.42 GB"} est. weight volume incl. ${headDesc}; ~4.6 GB body, ${rm.dispatchLabel} MoE launches/visit) for every single decoded token — 30.20 tok/s is strictly memory-bandwidth bound.`;
        } else {
          const tierName = rm?.effectiveTier === "turbo" ? "Turbo v3 single-primitive MoE" : "Fused Metal";
          const launchClause =
            rm?.effectiveTier === "turbo"
              ? "cuts MoE launches to 6/visit (1 primitive)"
              : rm?.dispatchCountExact !== null
                ? `cuts MoE launches to ${rm?.dispatchCountExact ?? 8}/visit (separate ops)`
                : "replaces Stock SwitchMLP projections via _route_ops (exact launch count unmeasured above R=8)";
          takeaway = `${tierName} ${launchClause} with a ${headDesc} (${b ? fmtBytes(b.total) : ""}, est. weight volume), yet 1-token decode still walks all 48 layer visits per emitted token.`;
        }
      } else if (!activeD) {
        takeaway = `Drafting is bypassed at R=1 (${accClause}): all 48 layer visits run on 1 anchor row while DFlash 2 remains resident (${fmtBytes(rm?.residentDrafterBytes ?? 0)}, 0 B/rd read).`;
      } else {
        const parts: string[] = [];
        if (rm?.effectiveTier === "turbo") parts.push("merging MoE routes");
        if (rm && rm.attnPrecEffective !== "bf16" && rm.attnPrecEffective !== "head8") {
          parts.push(`<span class="n">${rm.attnPrecEffective}</span> attention`);
        }
        if (rm?.sharedHead) parts.push(`shared 8-bit <span class="n">lm_head</span>`);
        const prefix = parts.length ? `${parts.join(", ")}, and ` : "";
        takeaway = `Memory reads dominate every round—${prefix}drafting ${rowsN} rows amortizes 48 layer visits ${accClause}.`;
      }

      const dcutOn = activeD && (rm?.cfg.dcut ?? s.dcut) !== "off";
      const gpuMaskActive = dcutOn && rm?.effectiveTier === "turbo";
      const tokenTape =
        p.drafter && rm && activeD
          ? (() => {
              const slice = rm.tree.slice(0, rowsN);
              const keptCount = slice.filter((n) => n.keep).length;
              const cutCount = slice.length - keptCount;
              const ver = rm.verification;
              const draftMatchSet = new Set(ver?.acceptedDraftIds ?? []);
              const chips = slice
                .map((n) => {
                  if (n.id === 0) {
                    return `<span class="tok-chip anchor" role="listitem" title="Row 0 anchor: already emitted in the previous round; target_next[0] predicts the 1st new token" aria-label="Row 0 previous anchor token ${n.token}, already emitted last round"><span class="m">prev</span> <b>${n.token}</b></span>`;
                  }
                  const isMatch = draftMatchSet.has(n.id);
                  const cls = isMatch ? "tok-chip acc" : n.keep ? "tok-chip kept" : "tok-chip cut";
                  const glyph = isMatch ? "✓" : n.keep ? "•" : "×";
                  const stateDesc = isMatch
                    ? "matched target prediction"
                    : !dcutOn
                      ? "active draft (unpruned, D-Cut off)"
                      : n.keep
                        ? gpuMaskActive
                          ? "kept by GPU row_mask"
                          : "kept (D-Cut)"
                        : "cut by D-Cut";
                  return `<span class="${cls}" role="listitem" title="${n.reason}" aria-label="Row ${n.id} draft token ${n.token}, cumulative p=${n.cumP.toFixed(2)}, ${stateDesc}"><span aria-hidden="true">${glyph}</span> <b>${n.token}</b><span class="n">${n.cumP.toFixed(2)}</span></span>`;
                })
                .join("");
              const maskSummary = dcutOn
                ? `${keptCount}/${rowsN} kept${gpuMaskActive ? ' by GPU <span class="n">row_mask</span>' : " (D-Cut)"} · ${cutCount} cut`
                : `all ${rowsN}/${rowsN} rows active (D-Cut off · no GPU row_mask pruning)`;
              const predPairs = slice
                .filter((n) => rm.execRowMask[n.id])
                .slice(0, 6)
                .map((n) => `${n.token}→${n.targetNext}`)
                .join(", ");
              const walkTrace = ver
                ? `${rm.tree[0]!.token} → ${ver.acceptedDraftIds.map((id) => `${rm.tree[id]!.token}✓`).join(" → ")} → ${ver.bonusToken} (+1)`
                : `follows matching target_next predictions until mismatch/leaf`;
              const outBlock = ver
                ? `<div class="tok-out"><div class="tok-tape-head"><b>5 · Output emitted</b> (+${ver.emitted.length} new · <span class="n">${rm.tree[0]!.token}</span> was prev round)</div><div class="tok-out-chips" aria-label="Emitted new tokens">${ver.emitted
                    .map((em) =>
                      em.kind === "bonus"
                        ? `<span class="tok-chip bonus" title="Bonus target token: target_next[${em.fromNodeId}] after last matched row ${em.fromNodeId}">+1 <b>${em.text}</b> <span class="m">bonus</span></span>`
                        : `<span class="tok-chip acc" title="Matched draft row ${em.nodeId} == target_next[${em.fromNodeId}]">✓ <b>${em.text}</b></span>`,
                    )
                    .join("")}</div></div>`
                : `<div class="tok-out"><div class="tok-tape-head"><b>5 · Output emitted</b> (unmeasured for this knob mix)</div><div class="m">Runtime emits matched draft prefix + 1 bonus target token (max ${rowsN} new).</div></div>`;
              const metaLine =
                ver && rm.acceptedTokensTarget !== null
                  ? `${ver.acceptedDraftIds.length} matched drafts + 1 bonus target token = ${ver.emitted.length} new (illustrative example for ${rm.acceptedTokensTarget.toFixed(2)} mean tok/rd; mean doesn't fix emitted IDs).`
                  : `Switch to a recorded milestone for measured mean tok/rd (illustrative tree only).`;
              return `<div class="tok-tape"><div class="tok-tape-head"><b>1 · Input tree</b> (R=${rowsN}: 1 prev anchor + ${Math.max(0, rowsN - 1)} draft proposals)</div><div class="tok-chips" role="list" aria-label="Round input token states">${chips}</div><div class="tok-steps"><div class="tok-step"><span class="tok-step-k">2 · Prune</span><span>${maskSummary}</span></div><div class="tok-step"><span class="tok-step-k">3 · Verify</span><span>target predicts next token at surviving nodes: <span class="n">${predPairs}</span>${rm.execRows > 6 ? "…" : ""}</span></div><div class="tok-step"><span class="tok-step-k">4 · Accept</span><span><span class="n">walk_masked</span>: ${walkTrace}</span></div></div>${outBlock}<div class="m tok-tape-meta">${metaLine}</div></div>`;
            })()
          : `<div class="tok-tape"><div class="tok-tape-head"><b>1 · Input row</b> (R=1 · prev anchor${p.drafter ? ", drafter bypassed" : ", no drafter"})</div><div class="tok-chips" role="list" aria-label="Round input token"><span class="tok-chip anchor" role="listitem" aria-label="Row 0 previous anchor token def, already emitted last round"><span class="m">prev</span> <b>def</b></span></div><div class="tok-out"><div class="tok-tape-head"><b>Output emitted</b> (+1 new · <span class="n">def</span> was prev round)</div><div class="tok-out-chips" aria-label="Emitted new token"><span class="tok-chip acc">+1 <b>forward</b> <span class="m">target next</span></span></div></div><div class="m tok-tape-meta">1 anchor walks all 48 visits → target predicts 1 new token</div></div>`;

      const iterMap = `<details class="more iter-map"><summary>Fused kernels &amp; all optimization iterations (jump to Tabs 1–6)</summary>
<table class="iter-tbl"><tbody>
<tr><td>Stock MLX <span class="n">30.20</span></td><td>16 unfused MoE ops/visit (22 verify), FP32 head</td><td><button type="button" class="iter-jump" data-jump-scene="scratch" data-jump-preset="stock">Tab 2</button></td></tr>
<tr><td>Fused Metal <span class="n">46.94</span></td><td>Fused Metal MoE (16→8 ops/visit) + 926 MB bf16 head (R=1)</td><td><button type="button" class="iter-jump" data-jump-scene="scratch" data-jump-preset="fused">Tab 2</button></td></tr>
<tr><td>DFlash 2 <span class="n">96.58</span></td><td>5-layer drafter (R=8, 4.43 tok/rd) + run_tile&lt;V&gt; weight reuse</td><td><button type="button" class="iter-jump" data-jump-scene="moe-cube" data-jump-preset="dflash2" data-jump-opt="moe-cube.scale:toy">Tab 1</button></td></tr>
<tr><td>Cand A · MegaMoE v3 <span class="n">99.08</span></td><td>1 primitive (6 dispatches, L2 scratch) + Exp 03 32 slots</td><td><button type="button" class="iter-jump" data-jump-scene="scratch" data-jump-preset="turbo-v1" data-jump-attn="bf16" data-jump-opt="scratch.variant:v3">Tab 2</button></td></tr>
<tr><td>Exp 05 (rejected)</td><td>Fused shared-x gate+up (+8.1..14.8% slower)</td><td><button type="button" class="iter-jump" data-jump-scene="scratch" data-jump-preset="turbo-v1" data-jump-attn="bf16" data-jump-opt="scratch.variant:exp05">Tab 2</button></td></tr>
<tr><td>Cand B→C qvgo8 <span class="n">105.98</span></td><td>Shared Q8 head (−521 MB) + Q/Gate/V/O 8b, K BF16</td><td><button type="button" class="iter-jump" data-jump-scene="attn-pack" data-jump-preset="turbo-v1" data-jump-attn="qvgo8">Tab 3</button></td></tr>
<tr><td>Turbo v2 <span class="n">107.84</span></td><td>fused_kv_sconv_head_prep + packed SDPA ≥64 + D-Cut 0.25</td><td><button type="button" class="iter-jump" data-jump-scene="packed-attn" data-jump-preset="turbo-v2">Tab 4</button></td></tr>
<tr><td>Turbo v3 <span class="n">113.05</span></td><td>65k stock shortlist + Metal tree + D-Cut 0.20 (+4.83%)</td><td><button type="button" class="iter-jump" data-jump-scene="vocab" data-jump-preset="turbo-v3">Tab 5</button></td></tr>
<tr><td>Exp 15 (local)</td><td>49k empirical freq shortlist (88.7% code; 9/24 greedy diffs: 7 ≤1 ULP, 2 &gt;1 ULP, F3 fail)</td><td><button type="button" class="iter-jump" data-jump-scene="vocab" data-jump-preset="turbo-v3" data-jump-shortlist="49152">Tab 5</button></td></tr>
<tr><td>Exp 12 (rejected) <span class="n">102.26</span></td><td>NVFP4 L20–23 (−3.4% ms, −9.3% accept, +0.532% PPL)</td><td><button type="button" class="iter-jump" data-jump-scene="quant-ceiling" data-jump-preset="exp12">Tab 6</button></td></tr>
</tbody></table></details>`;

      return `<h2>0 · One speculative round</h2>
<p><b>Question:</b> Where does a token spend its time? Decode is memory-bandwidth bound (${(329.1).toFixed(1)} GB/s M3 Max roofline): ${
        activeD
          ? `DFlash 2 builds an <b>${rowsN}</b>-row tree (1 prev anchor + ${Math.max(0, rowsN - 1)} drafts), `
          : p.drafter
            ? `R=1 control bypasses DFlash 2 (<b>1</b> prev anchor, 0 B drafter read/rd), `
            : "target decodes <b>1</b> prev anchor row, "
      }passes <b>48 layer visits</b> (0–5 → 6–17 ×3 → 18–23), and verifies once on <span class="n">lm_head</span>.</p>
${tokenTape}
<table><tbody>
<tr><td>Session</td><td class="r">${bm.short}</td><td class="s">${bm.session.split(" · ")[0]}</td></tr>
<tr><td>Routed experts</td><td class="r">${b ? fmtBytes(b.moe) : ""}</td><td class="s">${moeProv}</td></tr>
<tr><td>Attention + ctrl</td><td class="r">${b ? fmtBytes(b.attn + b.router + b.ctrl) : ""}</td><td class="s">derived</td></tr>
<tr><td>${activeD ? "Head + drafter" : p.drafter ? "Head (drafter bypassed)" : "Head"}</td><td class="r">${b ? fmtBytes(b.head + b.drafter + b.draftHead) : ""}</td><td class="s">derived</td></tr>
<tr><td>Round time</td><td class="r">${tk ? `${tk.roundMs.toFixed(2)} ms` : ""}</td><td class="s">${roundKind}</td></tr>
<tr><td>Bandwidth floor</td><td class="r">${tk ? tk.floorMs.toFixed(1) : ""} ms</td><td class="s">derived</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> ${takeaway}</p>
<button type="button" class="guide-cta" data-start-story="0">Start 11-step walkthrough: tokens, fused kernels &amp; all iterations →</button>
${iterMap}
<details class="more"><summary>Details, session scope & layer drill-down</summary>
<p class="m">${
        rm?.effectiveTier === "stock"
          ? "Zoom into “4 · MoE & GPU” to inspect Stock weight fetch → Gather QMM (×x) → DRAM spill → Writeback"
          : rm?.effectiveTier === "fused"
            ? "Zoom into “4 · MoE & GPU” to inspect Dequant d[VPT] → SIMD MAC (×x) → DRAM spill → Writeback"
            : "Zoom into “4 · MoE & GPU” to inspect Dequant d[VPT] → SIMD MAC (×x) → L2 Scratch (HDR|UP∥GATE|HID|DOWN) → Writeback"
      }, or click any spine block. Only full-round times are recorded across presets; per-stage durations are unmeasured, so the timeline shows operation sequence rather than stage ms (head read floor here: ${
        b ? (b.head / (329.1 * 1e6)).toFixed(1) : "—"
      } ms at 329.1 GB/s). Illustrative Python tokens show the mechanics; Exp 10–11 timed 4 code/math/chat prompts (“Looped transformers de” is Exp 10's prob probe). ${bm.promptScope}. ${bm.notes.join(" ")}</p>
</details>`;
    },
  };
}
