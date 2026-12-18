import * as THREE from "three";
import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { type Key, type State, config } from "../core/state";
import { ATTN_PRECISION_RESULTS, ATTN_SPOTLIGHT, MODEL, fmtInt } from "../data/facts";
import { PRESETS, type AttnPrec, type Tier } from "../data/presets";
import {
  ATTN_PROJ_ORDER,
  buildRoundModel,
  resolveAttnPacking,
  type AttnPackGroup,
  type AttnPackingPlan,
  type AttnProjId,
} from "../data/roundModel";
import { attnBytesPerVisit, inclusiveWindowEnd } from "../data/telemetry";
import { clamp01, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

// Scene 3 — Attention projections as slabs whose Z-depth equals bytes per weight,
// packed per _build_qrsg_pack (including single_in on pass 1 vs controller passes 2–3),
// with the spotlight KL distribution check ("Looped transformers de…" → ground truth "couple").

const ROWS: Record<AttnProjId, number> = {
  q: MODEL.attn.q,
  gate: MODEL.attn.gate,
  v: MODEL.attn.v,
  k: MODEL.attn.k,
  r: MODEL.attn.r,
  sink: MODEL.attn.sink,
  o: MODEL.hidden,
};
const KIN: Record<AttnProjId, number> = {
  q: 2304,
  gate: 2304,
  v: 2304,
  k: 2304,
  r: 2304,
  sink: 2304,
  o: MODEL.attn.oIn,
};
const NAME: Record<AttnProjId, string> = {
  q: "Q · wq_du",
  gate: "Gate · gate_attn",
  v: "V · wv_dv",
  k: "K · wk_dv",
  r: "R · wr_du",
  sink: "Sink · attn_sink_proj",
  o: "O · wo_ud",
};
// Exact real K-group count: 72 for H=2,304 at gs=32, 96 for O=3,072 at gs=32 (total 6*72 + 96 = 528)
const MAX_GROUPS: Record<AttnProjId, number> = { q: 72, gate: 72, v: 72, k: 72, r: 72, sink: 72, o: 96 };
const SLAB_OFF: Record<AttnProjId, number> = (() => {
  const out = {} as Record<AttnProjId, number>;
  let acc = 0;
  for (const p of ATTN_PROJ_ORDER) {
    out[p] = acc;
    acc += MAX_GROUPS[p];
  }
  return out;
})();
const TOTAL_BOXES = 6 * 72 + 96; // 528

const XS = 1 / 420;
const YS = 1 / 1000;
const ZS = 0.54;
const COL_X = -2.2;
const BAR_DX = 0.85;

const _vA = new THREE.Vector3();

type InputSym = "x" | "p0" | "p1" | "p2" | "a";

function symHtml(inSym: InputSym): string {
  if (inSym === "p0") return "p<sub>0,i</sub>";
  if (inSym === "p1") return "p<sub>1,i</sub>";
  if (inSym === "p2") return "p<sub>2,i</sub>";
  if (inSym === "a") return "a<sub>i</sub>";
  return "x<sub>i</sub>";
}

function projInputSym(p: AttnProjId, singleIn: boolean): InputSym {
  if (p === "o") return "a";
  if (singleIn) return "x";
  if (p === "k") return "p1";
  if (p === "v") return "p2";
  return "p0";
}

const EQ8 = (gs: number, hot: "q" | "s" | "x" | "y" | "none", inSym: InputSym = "x") => {
  const H = (k: string, s: string) => (hot === k ? `<b class="hot">${s}</b>` : s);
  const sIn = symHtml(inSym);
  return `${H("y", "y<sub>r</sub>")} = Σ<sub>g(${gs})</sub> ( ${H("s", "s<sub>r,g</sub>")} · Σ<sub>i∈g</sub> ${H("q", "q<sub>r,i</sub>")} ${H(
    "x",
    sIn,
  )} + ${H("s", "b<sub>r,g</sub>")} · Σ<sub>i∈g</sub> ${H("x", sIn)} )`;
};
const EQ16 = (hot: "w" | "x" | "y" | "none", inSym: InputSym = "x") => {
  const H = (k: string, s: string) => (hot === k ? `<b class="hot">${s}</b>` : s);
  return `${H("y", "y<sub>r</sub>")} = Σ<sub>i</sub> ${H("w", "w<sub>r,i</sub>")} · ${H("x", symHtml(inSym))} &nbsp;(bf16)`;
};

export interface AttnScheduleStep {
  readonly index: number;
  readonly start: number;
  readonly end: number;
  readonly eventFrac: number;
  readonly kind: "in-pack" | "core" | "out-pack";
  readonly packIndex: number;
  readonly label: string;
  readonly eqLabel: string;
}

export function attnPackSchedule(pPlan: AttnPackingPlan): AttnScheduleStep[] {
  const inCount = Math.max(1, pPlan.packs.length - 1);
  const outIdx = pPlan.packs.length - 1;
  const steps: AttnScheduleStep[] = [];
  const inSpan = 0.64 / inCount;
  for (let i = 0; i < inCount; i++) {
    const pk = pPlan.packs[i]!;
    const start = i * inSpan;
    const end = (i + 1) * inSpan;
    steps.push({
      index: steps.length,
      start,
      end,
      eventFrac: i === 0 ? 0 : start + inSpan * 0.25,
      kind: "in-pack",
      packIndex: i,
      label: `${steps.length + 1} · ${pk.name}`,
      eqLabel: pk.name,
    });
  }
  steps.push({
    index: steps.length,
    start: 0.64,
    end: 0.82,
    eventFrac: 0.68,
    kind: "core",
    packIndex: -1,
    label: `${steps.length + 1} · Attention & KL spotlight`,
    eqLabel: "Attention Core",
  });
  const outPk = pPlan.packs[outIdx]!;
  steps.push({
    index: steps.length,
    start: 0.82,
    end: 1.0,
    eventFrac: 0.86,
    kind: "out-pack",
    packIndex: outIdx,
    label: `${steps.length + 1} · ${outPk.name}`,
    eqLabel: outPk.name,
  });
  return steps;
}

export function attnScheduleAt(pPlan: AttnPackingPlan, progress: number): AttnScheduleStep {
  const steps = attnPackSchedule(pPlan);
  const p = clamp01(progress);
  for (let i = 0; i < steps.length - 1; i++) {
    if (p < steps[i]!.end) return steps[i]!;
  }
  return steps[steps.length - 1]!;
}

const MODE_LABEL: Record<AttnPrec, string> = {
  bf16: "Original bf16",
  head8: "head8 (8-bit lm_head only)",
  qvgo8: "Selective qvgo8",
  k8: "8-bit k_proj",
  broad8: "Broad 8-bit (naive_tb8, gs64)",
};

export function attnPackScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let body: BoxField; // 528 boxes (exact K-groups per slab)
  let caps: BoxField; // ochre affine scale+bias caps
  let xin: BoxField; // R activation rows
  let bars: BoxField; // 0,1 reference compose/coding · 2,3 current compose/coding · 4 baseline
  let lines: LineBatch;
  const L = {} as {
    title: Label;
    packs: Label[];
    cur: Label;
    bRef: Label;
    bCur: Label;
    axis: Label;
    x: Label;
    x1: Label;
    x2: Label;
  };
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let planNow!: AttnPackingPlan;
  let packs: readonly AttnPackGroup[] = [];
  let mode: AttnPrec = "qvgo8";
  let tierNow: Tier = "turbo";
  let layer = 3;
  let passNum = 1;
  let isPass1 = true;
  let activeStepKey = "";
  const slabBox = new Map<AttnProjId, { x: number; y: number; w: number; h: number; t: number; z: number }>();

  const parseLayer = (v: string | undefined) => {
    const n = Number(v ?? "3");
    return Number.isInteger(n) && n >= 0 && n < 24 ? n : 3;
  };
  const parsePass = (v: string | undefined, l: number) => {
    if (l < 6 || l > 17) return 1;
    return v === "1" || v === "2" || v === "3" ? Number(v) : 2;
  };
  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  const layerIsPass1 = (l: number, passOpt?: string) => parsePass(passOpt, l) === 1;
  const pickVisit = (plan: ReturnType<SceneMetaCtx["plan"]>, l: number, passOpt?: string) => {
    const pNum = parsePass(passOpt, l);
    return (
      plan.visits.find((x) => x.layer === l && (l < 6 || l > 17 || Math.floor((x.visit - 6) / 12) + 1 === pNum)) ??
      plan.visits.find((x) => x.layer === l) ??
      plan.visits[0]!
    );
  };
  const rows = (sNow: State = st) => (PRESETS[sNow.preset].drafter ? sNow.R : 1);
  const sliding = (l = layer) => !(MODEL.globalLayers as readonly number[]).includes(l);

  function layout() {
    planNow = resolveAttnPacking(mode, !sliding(), isPass1, tierNow);
    packs = planNow.packs;
    slabBox.clear();

    const col = packs.filter((p) => !p.members.includes("o"));
    let y = col.length > 4 ? 4.95 : 5.1;
    const memberGap = 0.04 + ey * 0.28;
    const packGap = col.length > 4 ? 0.22 + ex * 0.32 : 0.42 + ex * 0.45;
    for (const pk of col) {
      for (const m of pk.members) {
        const spec = planNow.projections[m];
        const h = Math.max(0.06, ROWS[m] * YS);
        const w = KIN[m] * XS;
        const t = (spec.bits === 8 ? 1 : 2) * ZS;
        slabBox.set(m, { x: COL_X, y: y - h / 2, w, h, t, z: -1 + t / 2 });
        y -= h + memberGap;
      }
      y -= packGap - memberGap;
    }
    {
      const spec = planNow.projections.o;
      const h = ROWS.o * YS;
      const w = KIN.o * XS;
      const t = (spec.bits === 8 ? 1 : 2) * ZS;
      slabBox.set("o", { x: 7.5 + ex * 0.6, y: 4.2, w, h, t, z: -1 + t / 2 });
    }

    for (const p of ATTN_PROJ_ORDER) {
      const b = slabBox.get(p)!;
      const spec = planNow.projections[p];
      const ng = spec.kGroups;
      const maxG = MAX_GROUPS[p];
      const off = SLAB_OFF[p];
      const g8 = spec.bits === 8;
      const groupGap = ex * 0.032;
      const gw = (b.w - groupGap * (ng - 1)) / ng;

      for (let g = 0; g < maxG; g++) {
        const i = off + g;
        if (g >= ng) {
          body.hide(i);
          caps.hide(i);
          continue;
        }
        const x = b.x - b.w / 2 + gw / 2 + g * (gw + groupGap);
        body.set(i, x, b.y, b.z, gw, b.h, b.t);
        body.alpha(i, 0.65);
        body.paint(i, "slab", "hair", g === 0 || g === ng - 1 ? 0.85 : 0.06 + 0.5 * ex);
        if (g8) {
          const capDepth = (spec.bytesPerWeight - 1) * ZS;
          caps.set(i, x, b.y, -1 - capDepth / 2 - 0.015 - ez * 0.45, gw, b.h, capDepth);
          caps.alpha(i, 1);
          caps.paint(i, "ochre", "hair", 0);
        } else {
          caps.hide(i);
        }
      }
    }

    const R = rows();
    if (planNow.singleIn) {
      for (let i = 0; i < 48; i++) {
        if (i < R) {
          xin.set(i, COL_X - 4.2, 2.8 + (i - (R - 1) / 2) * 0.3, 0, 1.5, 0.14, 0.14);
          xin.alpha(i, 1);
          xin.paint(i, "inkSoft", "hair", 0.6);
        } else xin.hide(i);
      }
    } else {
      const p0Y = (slabBox.get("q")!.y + slabBox.get("gate")!.y) * 0.5;
      const p1Y = slabBox.get("k")!.y;
      const p2Y = slabBox.get("v")!.y;
      const cy = [p0Y, p1Y, p2Y];
      const streamRoles = ["inkSoft", "teal", "ochre"] as const;
      const pitch = Math.min(0.11, 0.72 / Math.max(1, R));
      for (let s = 0; s < 3; s++) {
        for (let r = 0; r < 16; r++) {
          const i = s * 16 + r;
          if (r < R) {
            xin.set(i, COL_X - 4.4, cy[s]! + (r - (R - 1) / 2) * pitch, 0, 1.4, 0.085, 0.12);
            xin.alpha(i, 1);
            xin.paint(i, streamRoles[s]!, "hair", 0.6);
          } else xin.hide(i);
        }
      }
    }

    layoutBars();
    const minY = Math.min(...[...slabBox.values()].filter((_, idx) => idx < 6).map((b) => b.y - b.h / 2));
    const topY = col.length > 4 ? 4.95 : 5.1;
    const maxWCol = Math.max(...(["q", "gate", "v", "k", "r", "sink"] as const).map((m) => slabBox.get(m)!.w));
    const hasAny8 = ATTN_PROJ_ORDER.some((p) => p !== "o" && planNow.projections[p].bits === 8);
    const ob = slabBox.get("o")!;
    const barTop = -3.8 + Math.max(ATTN_PRECISION_RESULTS.bf16.compose.v, ATTN_PRECISION_RESULTS[mode].compose.v, ATTN_PRECISION_RESULTS[mode].coding.v) * 0.125;
    const inZones: GeoZone[] = [];
    if (planNow.singleIn) {
      inZones.push({ min: [COL_X - 5.0, 2.8 - R * 0.15 - 0.12, -0.1], max: [COL_X - 3.4, 2.8 + R * 0.15 + 0.12, 0.1], padPx: 2 });
    } else {
      const halfH = Math.min(0.36, Math.max(1, R) * Math.min(0.11, 0.72 / Math.max(1, R)) * 0.5) + 0.08;
      const ys = [(slabBox.get("q")!.y + slabBox.get("gate")!.y) * 0.5, slabBox.get("k")!.y, slabBox.get("v")!.y];
      for (const yy of ys) inZones.push({ min: [COL_X - 5.1, yy - halfH, -0.1], max: [COL_X - 3.7, yy + halfH, 0.1], padPx: 2 });
    }
    const zones: GeoZone[] = [
      { min: [COL_X - maxWCol / 2 - 0.08, minY - 0.08, hasAny8 ? -1.48 : -1.05], max: [COL_X + maxWCol / 2 + 0.08, topY + 0.08, 0.18], padPx: 2 },
      ...inZones,
      { min: [ob.x - ob.w / 2 - 0.1, ob.y - ob.h / 2 - 0.1, -1.6], max: [ob.x + ob.w / 2 + 0.1, ob.y + ob.h / 2 + 0.1, 0.25], padPx: 2 },
      { min: [6.25 + BAR_DX, -3.85, -0.35], max: [10.35 + BAR_DX, barTop - 0.04, 0.35], padPx: 2 },
    ];
    ctx.labels.setGeoZones(zones);
    relabel();
    activeStepKey = "";
  }

  function layoutBars() {
    const base = -3.8;
    const k = 0.125;
    const ref = ATTN_PRECISION_RESULTS.bf16;
    const cur = ATTN_PRECISION_RESULTS[mode];

    const bar = (i: number, x: number, pct: number, role: "teal" | "inkSoft" | "crimson", a = 1) => {
      const h = Math.max(0.06, pct * k);
      bars.set(i, x, base + h / 2, 0, 0.54, h, 0.48);
      bars.alpha(i, a);
      bars.paint(i, role, role === "inkSoft" ? "hair" : role, 0.65);
    };

    // Consistent color mapping: teal = "compose", inkSoft = "coding"; crimson marks coding ONLY when coding > compose (reversed winner)
    bar(0, 6.6 + BAR_DX, ref.compose.v, "teal", 0.52);
    bar(1, 7.3 + BAR_DX, ref.coding.v, "inkSoft", 0.52);

    const reversed = cur.coding.v > cur.compose.v;
    bar(2, 9.3 + BAR_DX, cur.compose.v, "teal", 1);
    bar(3, 10.0 + BAR_DX, cur.coding.v, reversed ? "crimson" : "inkSoft", 1);
    bars.set(4, 8.3 + BAR_DX, base - 0.02, 0, 4.8, 0.03, 0.9);
    bars.alpha(4, 1);
    bars.paint(4, "ink", "ink", 0.35);
  }

  function relabel() {
    const kind = !sliding() ? "global · p0,p1,p2" : isPass1 ? "sliding · p1 (single_in)" : `sliding · p${passNum} (p0,p1,p2)`;
    const packTag = planNow.tier === "turbo" ? mode : planNow.tier === "fused" ? `${mode} · Fused` : `${mode} · Stock`;
    L.title.setHtml(
      `<b>Attention weights</b> · L${layer} (${kind}) · ${packTag} · <span class="n">${fmtInt(planNow.bytesPerVisit)}</span> B/visit`,
    );
    L.title.setAt([2.0, 6.15, -1], [0, 0.55, 0]);

    for (let i = 0; i < 7; i++) {
      const lb = L.packs[i]!;
      const pk = packs[i];
      if (!pk) {
        lb.show(false);
        continue;
      }
      const ms = pk.members.map((m) => slabBox.get(m)!);
      const top = Math.max(...ms.map((b) => b.y + b.h / 2));
      const bot = Math.min(...ms.map((b) => b.y - b.h / 2));
      const b0 = ms[0]!;
      const isO = pk.members.includes("o");
      const any8 = pk.members.some((m) => planNow.projections[m].bits === 8);
      lb.setHtml(`${pk.name}`);
      if (isO) lb.setAt([b0.x, top, 0], [0, 0.75, 0]);
      else lb.setAt([b0.x + b0.w / 2, (top + bot) / 2, -0.5], [1.05, 0, 0]);
      lb.el.classList.toggle("acc-ochre", any8);
      lb.show(true);
    }

    const ref = ATTN_PRECISION_RESULTS.bf16;
    const cur = ATTN_PRECISION_RESULTS[mode];
    const lead = cur.compose.v - cur.coding.v;
    const topBarY = -3.8 + 22.5 * 0.125;

    L.cur.setHtml(
      `BF16 <span class="n">${ref.compose.v.toFixed(1)}/${ref.coding.v.toFixed(1)}%</span> → ${mode}: <span class="n">${cur.compose.v.toFixed(
        1,
      )}/${cur.coding.v.toFixed(1)}%</span> · lead <span class="n">${lead >= 0 ? "+" : "−"}${Math.abs(lead).toFixed(2)}</span>`,
    );
    L.cur.el.classList.toggle("acc-crimson", cur.gate === "fail");
    L.cur.el.classList.toggle("acc-teal", cur.gate !== "fail");
    L.cur.setAt([8.2 + BAR_DX, topBarY + 1.45, 0], [0, 0.65, 0]);

    // Direct labels above bars + ground-truth clarification ("couple")
    L.bRef.setHtml(`${ref.compose.v.toFixed(1)}% / ${ref.coding.v.toFixed(1)}%`);
    L.bRef.setAt([6.65 + BAR_DX, -3.8 + ref.compose.v * 0.125 + 0.95, 0.25], null);
    L.bCur.setHtml(
      cur.coding.v > cur.compose.v
        ? `${cur.compose.v.toFixed(1)}% / ${cur.coding.v.toFixed(1)}% (FLIPS!)`
        : `${cur.compose.v.toFixed(1)}% / ${cur.coding.v.toFixed(1)}%`,
    );
    L.bCur.el.classList.toggle("acc-crimson", cur.coding.v > cur.compose.v);
    L.bCur.setAt([10.05 + BAR_DX, -3.8 + Math.max(cur.compose.v, cur.coding.v) * 0.125 + 0.95, 0.25], null);

    L.axis.setHtml(`“${ATTN_SPOTLIGHT.prompt}…” · compose vs coding · next: “${ATTN_SPOTLIGHT.trueNext}”`);
    L.axis.setAt([8.2 + BAR_DX, -3.92, 0.45], [0, -0.78, 0]);

    if (planNow.singleIn) {
      L.x.setHtml(`x <span class="n">[${rows()}×2,304]</span>`);
      L.x.setAt([COL_X - 4.0, 2.8 + rows() * 0.15 + 0.15, 0], [-0.15, 0.65, 0]);
      L.x.show(true);
      L.x1.show(false);
      L.x2.show(false);
    } else {
      const p0Y = (slabBox.get("q")!.y + slabBox.get("gate")!.y) * 0.5;
      const p1Y = slabBox.get("k")!.y;
      const p2Y = slabBox.get("v")!.y;
      const halfH = Math.min(0.36, Math.max(1, rows()) * Math.min(0.11, 0.72 / Math.max(1, rows())) * 0.5);
      L.x.setHtml(`p<sub>0</sub> → Q,G,R,S`);
      L.x.setAt([COL_X - 4.0, p0Y + halfH + 0.12, 0], [-0.15, 0.65, 0]);
      L.x.show(true);
      L.x1.setHtml(`p<sub>1</sub> → K`);
      L.x1.setAt([COL_X - 5.15, p1Y, 0], [-0.45, 0, 0]);
      L.x1.show(true);
      L.x2.setHtml(`p<sub>2</sub> → V`);
      L.x2.setAt([COL_X - 5.15, p2Y, 0], [-0.45, 0, 0]);
      L.x2.show(true);
    }
  }

  function locateSlab(idx: number): { p: AttnProjId; g: number } | null {
    for (const p of ATTN_PROJ_ORDER) {
      const off = SLAB_OFF[p];
      const maxG = MAX_GROUPS[p];
      if (idx >= off && idx < off + maxG) return { p, g: idx - off };
    }
    return null;
  }

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(s, meta);
    const lNow = parseLayer(meta ? meta.opt("attn-pack", "layer", "3") : s.opts["attn-pack.layer"]);
    const pOpt = meta ? meta.opt("attn-pack", "pass", "") : s.opts["attn-pack.pass"];
    const mNow = rm.attnPrecEffective;
    const isSl = sliding(lNow);
    const pass1 = layerIsPass1(lNow, pOpt || undefined);
    const pPlan = resolveAttnPacking(mNow, !isSl, pass1, rm.effectiveTier);
    const R = rm.activeWidth;

    if (field === "slabs") {
      const loc = locateSlab(index);
      if (!loc) return null;
      const spec = pPlan.projections[loc.p];
      if (loc.g >= spec.kGroups) return null;
      const pk = pPlan.packs.find((x) => x.members.includes(loc.p));
      const g8 = spec.bits === 8;
      const k0 = loc.g * (spec.cols / spec.kGroups);
      const k1 = Math.round((loc.g + 1) * (spec.cols / spec.kGroups)) - 1;
      const inSym = projInputSym(loc.p, pPlan.singleIn);
      const inLabel =
        inSym === "a"
          ? `a = σ(gate) ⊙ attn_out [${R}, 3,072] bf16 (gated attention output, not normalized x)`
          : inSym === "p0"
            ? `p0 [${R}, 2,304] bf16 (${!isSl ? "q_input_layernorm (global)" : "controller stream 0: Q, Gate, R, Sink"})`
            : inSym === "p1"
              ? `p1 [${R}, 2,304] bf16 (${!isSl ? "k_input_layernorm (global)" : "controller stream 1: K only"})`
              : inSym === "p2"
                ? `p2 [${R}, 2,304] bf16 (${!isSl ? "v_input_layernorm (global)" : "controller stream 2: V only"})`
                : `x [${R}, 2,304] bf16 (single_in after input_layernorm)`;
      return {
        title: `${NAME[loc.p]} · K ${k0}…${k1} (group ${loc.g + 1}/${spec.kGroups})`,
        rows: [
          ["Shape", `[${fmtInt(spec.rows)} × ${fmtInt(spec.cols)}]`],
          ["Pack", pk ? `${pk.name} (${pk.note})` : "—"],
          ["Input", inLabel],
          ["Format", g8 ? `8-bit affine, gs ${spec.gs}, bf16 scale + bias` : "bf16"],
          ["Bytes / weight", String(spec.bytesPerWeight)],
          ["Bytes", `${fmtInt(spec.bytes)} B`],
          ...(loc.p === "sink" ? ([["Visual scale", "drawn at minimum readable height (24 real rows)"]] as [string, string][]) : []),
        ],
        eq: g8 ? EQ8(spec.gs, "q", inSym) : EQ16("w", inSym),
        note:
          loc.p === "k" && !g8
            ? `Keys stay BF16: quantizing k_proj caused a ${ATTN_SPOTLIGHT.k8Pos4KlRatio}× pos-4 KL spike (${ATTN_SPOTLIGHT.k8MeanKlRatio}× passage mean).`
            : undefined,
      };
    }

    if (field === "caps") {
      const loc = locateSlab(index);
      if (!loc) return null;
      const spec = pPlan.projections[loc.p];
      if (spec.bits !== 8 || loc.g >= spec.kGroups) return null;
      const inSym = projInputSym(loc.p, pPlan.singleIn);
      return {
        title: `${NAME[loc.p]} · scale + bias caps`,
        rows: [
          ["Per group", `bf16 scale + bf16 bias per ${spec.gs} weights = 4 B`],
          ["K-groups", `${spec.kGroups} groups of ${spec.gs}`],
          ["Total overhead", `${fmtInt(spec.rows * spec.cols * (spec.bytesPerWeight - 1))} B`],
        ],
        eq: EQ8(spec.gs, "s", inSym),
      };
    }

    if (field === "x") {
      const stream = Math.floor(index / 16);
      const row = index % 16;
      if (stream > 2 || row >= R || (pPlan.singleIn && stream > 0)) return null;
      const inPacks = pPlan.packs.filter((p) => !p.members.includes("o"));
      const projIdsForStream: readonly AttnProjId[] = pPlan.singleIn
        ? ["q", "gate", "v", "k", "r", "sink"]
        : stream === 0
          ? ["q", "gate", "r", "sink"]
          : stream === 1
            ? ["k"]
            : ["v"];
      const packsForStream = inPacks.filter((p) => p.members.some((m) => projIdsForStream.includes(m)));
      const any8Stream = projIdsForStream.some((m) => pPlan.projections[m].bits === 8);
      const gsIn = mNow === "broad8" ? 64 : 32;
      const inSym: InputSym = pPlan.singleIn ? "x" : stream === 0 ? "p0" : stream === 1 ? "p1" : "p2";
      const streamTitle = pPlan.singleIn ? `Activation row ${row}` : `Input stream ${inSym} · row ${row}`;
      const streamTensor = pPlan.singleIn
        ? `x [${R}, 2,304] bf16 after input_layernorm`
        : !isSl
          ? `${inSym} [${R}, 2,304] bf16 (${stream === 0 ? "q_input_layernorm" : stream === 1 ? "k_input_layernorm" : "v_input_layernorm"})`
          : `${inSym} [${R}, 2,304] bf16 (fused_attn_ctrl_norm_3[${stream}])`;
      const precTag = (p: AttnProjId) =>
        pPlan.projections[p].bits === 8 ? `8-bit gs${pPlan.projections[p].gs}` : "BF16";
      const xNote = pPlan.singleIn
        ? mNow === "bf16" || mNow === "head8"
          ? "All attention input projections (Q, Gate, V, K, R, Sink) share single_in x in 16-bit BF16."
          : mNow === "broad8"
            ? "Q, Gate, V, K use 8-bit affine gs64; R and Sink stay 16-bit BF16."
            : mNow === "k8"
              ? "Q, Gate, V, K use 8-bit affine gs32; R and Sink stay 16-bit BF16."
              : "Q, Gate, V use 8-bit affine gs32; K, R, Sink stay 16-bit BF16."
        : stream === 0
          ? `p0 feeds Q (${precTag("q")}), Gate (${precTag("gate")}), R (BF16), Sink (BF16) cleanly on one input stream.`
          : stream === 1
            ? `p1 feeds K (${precTag("k")}) independently from p0 and p2.`
            : `p2 feeds V (${precTag("v")}) independently from p0 and p1.`;
      const modeKind = pPlan.tier !== "turbo" ? `${pPlan.tier === "fused" ? "Fused Metal" : "Stock MLX"} separate` : !isSl ? "global (split)" : pass1 ? "single_in" : "controller-split";
      return {
        title: streamTitle,
        rows: [
          ["Tensor", streamTensor],
          ["Bytes", "4,608 B"],
          ["Streams", pPlan.singleIn ? "single_in: x → Q, Gate, V, K, R, Sink" : "p0 → Q,Gate,R,Sink · p1 → K · p2 → V"],
          ["Input packs", `${modeKind}: ${packsForStream.map((p) => p.name).join(" · ")}`],
          ["O projection", `wo_ud [2,304 × 3,072] consumes a = σ(gate) ⊙ attn_out [${R}, 3,072], not ${inSym}`],
        ],
        eq: any8Stream ? EQ8(gsIn, "x", inSym) : EQ16("x", inSym),
        note: xNote,
      };
    }

    if (field === "bars") {
      if (index > 4) return null;
      const ref = ATTN_PRECISION_RESULTS.bf16;
      const cur = ATTN_PRECISION_RESULTS[mNow];
      if (index === 4) return { title: "0% baseline", rows: [["Scale", "0.125 units per percentage point"]] };
      const isRef = index < 2;
      const word = index % 2 === 0 ? "compose" : "coding";
      const src = isRef ? ref : cur;
      return {
        title: `${isRef ? "BF16 reference" : MODE_LABEL[mNow]} · “${word}”`,
        rows: [
          ["Probability", `${(word === "compose" ? src.compose.v : src.coding.v).toFixed(2)}%`],
          ["Source", word === "compose" ? src.compose.src : src.coding.src],
          ["Gate", src.gate === "pass" ? "pass" : "fail"],
          ["Ground truth", `Actual token is “${ATTN_SPOTLIGHT.trueNext}” (fidelity test, not accuracy)`],
        ],
      };
    }

    return null;
  }

  function wire() {
    body.describe = (i) => describeField("slabs", i, st);
    caps.describe = (i) => describeField("caps", i, st);
    xin.describe = (r) => describeField("x", r, st);
    bars.describe = (i) => describeField("bars", i, st);
  }

  function frame(t: number) {
    const plan = ctx.plan();
    const visit = pickVisit(plan, layer, st.opts["attn-pack.pass"]);
    const span = Math.max(1e-9, inclusiveWindowEnd(visit.t0, visit.tAttn) - visit.t0);
    const p = clamp01((t - visit.t0) / span);
    const sched = attnScheduleAt(planNow, p);
    const k = sched.packIndex;
    const inCoreBridge = sched.kind === "core";
    const stepKey = `${sched.index}:${sched.kind}:${k}:${planNow.tier}`;

    if (stepKey !== activeStepKey) {
      activeStepKey = stepKey;
      const on = new Set<AttnProjId>(k >= 0 ? packs[k]!.members : []);
      for (const proj of ATTN_PROJ_ORDER) {
        const ng = planNow.projections[proj].kGroups;
        const off = SLAB_OFF[proj];
        for (let g = 0; g < ng; g++) {
          const i = off + g;
          body.alpha(i, on.has(proj) ? 0.92 : inCoreBridge ? 0.45 : 0.65);
          body.paint(
            i,
            on.has(proj) ? "teal" : "slab",
            on.has(proj) ? "teal" : "hair",
            g === 0 || g === ng - 1 ? 0.85 : 0.06 + 0.5 * ex,
          );
        }
      }
    }

    lines.begin();
    if (sched.kind === "in-pack" && k >= 0) {
      const pk = packs[k]!;
      const R = rows();
      for (const mem of pk.members) {
        const b = slabBox.get(mem)!;
        const stream = planNow.singleIn ? 0 : mem === "k" ? 1 : mem === "v" ? 2 : 0;
        const col = stream === 2 ? "ochre" : "teal";
        for (let r = 0; r < R; r++) {
          xin.center(stream * 16 + r, _vA);
          lines.seg(_vA.x + 0.7, _vA.y, _vA.z, b.x - b.w / 2, b.y, b.z, col, 0.45);
        }
      }
    } else if (inCoreBridge) {
      // Attention core + output gate: a = σ(gate) ⊙ Attn(Q, K, V, R, Sink) → O
      const qBox = slabBox.get("q")!;
      const gBox = slabBox.get("gate")!;
      const kBox = slabBox.get("k")!;
      const vBox = slabBox.get("v")!;
      const oBox = slabBox.get("o")!;
      lines.seg(qBox.x + qBox.w / 2, qBox.y, qBox.z, oBox.x - oBox.w / 2, oBox.y, oBox.z, "teal", 0.52);
      lines.seg(kBox.x + kBox.w / 2, kBox.y, kBox.z, oBox.x - oBox.w / 2, oBox.y, oBox.z, "teal", 0.68);
      lines.seg(vBox.x + vBox.w / 2, vBox.y, vBox.z, oBox.x - oBox.w / 2, oBox.y, oBox.z, "teal", 0.58);
      lines.seg(gBox.x + gBox.w / 2, gBox.y, gBox.z, oBox.x - oBox.w / 2, oBox.y, oBox.z, "ochre", 0.78);
      lines.arrow(oBox.x - oBox.w / 2, oBox.y, oBox.z, 1, 0, 0, 0.35, "teal", 0.85);
    } else if (sched.kind === "out-pack") {
      // O projection consumes gated a = σ(gate) ⊙ attn_out [R, 3,072], NOT normalized x [R, 2,304]
      const gBox = slabBox.get("gate")!;
      const oBox = slabBox.get("o")!;
      lines.seg(gBox.x + gBox.w / 2, gBox.y, gBox.z, oBox.x - oBox.w / 2 - 1.2, oBox.y, oBox.z, "ochre", 0.55);
      lines.seg(oBox.x - oBox.w / 2 - 1.5, oBox.y, oBox.z, oBox.x - oBox.w / 2 - 0.1, oBox.y, oBox.z, "teal", 0.8);
      lines.arrow(oBox.x - oBox.w / 2 - 0.1, oBox.y, oBox.z, 1, 0, 0, 0.32, "teal", 0.9);
    }

    for (const pk of packs) {
      if (pk.members.length < 2) continue;
      const ms = pk.members.map((m) => slabBox.get(m)!);
      const top = Math.max(...ms.map((b) => b.y + b.h / 2));
      const bot = Math.min(...ms.map((b) => b.y - b.h / 2));
      const x = ms[0]!.x - ms[0]!.w / 2 - 0.25;
      lines.seg(x, top, 0, x, bot, 0, "ink", 0.8);
      lines.seg(x, top, 0, x + 0.12, top, 0, "ink", 0.8);
      lines.seg(x, bot, 0, x + 0.12, bot, 0, "ink", 0.8);
    }

    // Y-axis ticks (0%, 10%, 20%) on the probability comparison chart
    const base = -3.8;
    const kScale = 0.125;
    lines.seg(5.8 + BAR_DX, base, 0, 5.8 + BAR_DX, base + 24 * kScale, 0, "ink", 0.6);
    for (const pct of [0, 10, 20]) {
      const gy = base + pct * kScale;
      lines.seg(5.8 + BAR_DX, gy, 0, 10.8 + BAR_DX, gy, 0, "hair", pct === 0 ? 0.8 : 0.38);
    }
    const curRes = ATTN_PRECISION_RESULTS[mode];
    if (curRes.coding.v > curRes.compose.v) {
      // Explicit reversal arrow when coding beats compose
      lines.seg(9.3 + BAR_DX, base + curRes.compose.v * kScale + 0.45, 0.2, 10.0 + BAR_DX, base + curRes.coding.v * kScale + 0.45, 0.2, "crimson", 0.9);
      lines.arrow(10.0 + BAR_DX, base + curRes.coding.v * kScale + 0.45, 0.2, 0.7, 0.3, 0, 0.22, "crimson", 0.9);
    }

    lines.end();
  }

  return {
    id: "attn-pack",
    title: "Selective 8-bit attention packing",
    tab: "qvgo8",
    options: [
      {
        key: "layer",
        label: "Layer",
        def: "3",
        values: [
          { v: "3", label: "3 · sliding (pass 1)", also: { pass: "1" } },
          { v: "6", label: "6 · sliding (pass 2–3)", also: { pass: "2" } },
          { v: "5", label: "5 · global", also: { pass: "1" } },
        ],
        match(s) {
          const l = parseLayer(s.opts["attn-pack.layer"]);
          const p = parsePass(s.opts["attn-pack.pass"], l);
          if (l === 3) return "3";
          if (l === 5) return "5";
          if (l === 6 && (p === 2 || p === 3)) return "6";
          return "";
        },
        activeNote(s, meta) {
          const l = parseLayer(s.opts["attn-pack.layer"]);
          const p = parsePass(s.opts["attn-pack.pass"], l);
          if (l === 3 || l === 5 || (l === 6 && p === 2)) return null;
          const v = pickVisit(meta.plan(), l, s.opts["attn-pack.pass"]);
          const kind = !sliding(l) ? "global" : p === 1 ? "sliding · single_in" : "sliding · controller-split";
          const passStr = l >= 6 && l <= 17 ? ` · pass ${p}` : " · pass 1";
          return `Active: L${l}${passStr} (visit ${v.visit + 1}/48 · ${kind})`;
        },
      },
    ],
    // Angled Overview camera shows the 2x Z byte-depth compression right on entry
    views: [
      { name: "Overview", pos: [18.5, 6.8, 35.5], target: [3.2, 0.6, 0] },
      { name: "Byte depth", pos: [15, 4, 2.5], target: [-2.0, 1.5, -0.6] },
      { name: "Packs", pos: [2, 2.5, 18.5], target: [-1.8, 1.4, 0] },
      { name: "Probabilities", pos: [9.5 + BAR_DX, -1.3, 13.5], target: [8.2 + BAR_DX, -2.5, 0] },
    ],
    window(plan, s) {
      const targetLayer = parseLayer(s.opts["attn-pack.layer"]);
      const v = pickVisit(plan, targetLayer, s.opts["attn-pack.pass"]);
      return [v.t0, inclusiveWindowEnd(v.t0, v.tAttn)];
    },
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-4.6);
      body = c.field({ count: TOTAL_BOXES, name: "slabs", edgeOpacity: 0.82 });
      caps = c.field({ count: TOTAL_BOXES, name: "caps", opaque: true, edges: false });
      xin = c.field({ count: 48, name: "x", opaque: true });
      bars = c.field({ count: 5, name: "bars", renderOrder: 3 });
      lines = c.lines(320);
      L.title = c.labels.add({ html: "", at: [0, 0, 0], cls: "t", priority: 10 });
      L.packs = [];
      for (let i = 0; i < 7; i++) L.packs.push(c.labels.add({ html: "", at: [0, 0, 0], priority: 8 - i * 0.1, align: "l" }));
      L.cur = c.labels.add({ html: "", at: [0, 0, 0], priority: 9 });
      L.bRef = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 8 });
      L.bCur = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 8.5 });
      L.axis = c.labels.add({ html: "", at: [0, 0, 0], priority: 6, cls: "m" });
      L.x = c.labels.add({ html: "", at: [0, 0, 0], priority: 5, align: "r" });
      L.x1 = c.labels.add({ html: "", at: [0, 0, 0], priority: 4.8, align: "r", accent: "teal" });
      L.x2 = c.labels.add({ html: "", at: [0, 0, 0], priority: 4.6, align: "r", accent: "ochre" });
      wire();
    },
    sync(s, ch) {
      st = s;
      const all = ch === null;
      const has = (k: Key) => all || ch!.has(k);
      if (all || has("opts") || has("attn") || has("explode") || has("R") || has("preset") || has("after")) {
        ez = smooth(0, 0.4, s.explode);
        ey = smooth(0.3, 0.7, s.explode);
        ex = smooth(0.6, 1, s.explode);
        layer = parseLayer(ctx.opt("layer"));
        passNum = parsePass(ctx.opt("pass"), layer);
        isPass1 = passNum === 1;
        const rm = roundFor(s);
        mode = rm.attnPrecEffective;
        tierNow = rm.effectiveTier;
        layout();
      }
    },
    frame(_dt, t) {
      frame(t);
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const lNow = parseLayer(meta ? meta.opt("attn-pack", "layer", "3") : s.opts["attn-pack.layer"]);
      const passOpt = meta ? meta.opt("attn-pack", "pass", "") : s.opts["attn-pack.pass"];
      const rm = roundFor(s, meta);
      const mNow: AttnPrec = rm.attnPrecEffective;
      const pPlan = resolveAttnPacking(mNow, !sliding(lNow), layerIsPass1(lNow, passOpt), rm.effectiveTier);
      const visit = plan ? pickVisit(plan, lNow, passOpt) : null;
      const span = visit ? Math.max(1e-9, inclusiveWindowEnd(visit.t0, visit.tAttn) - visit.t0) : 1;
      const p = visit ? clamp01((t - visit.t0) / span) : 0;
      const sched = attnScheduleAt(pPlan, p);
      if (sched.kind === "core") {
        return {
          label: sched.eqLabel,
          html: `<b class="hot">a = σ(gate) ⊙ Attn(Q, K, V, R, Sink)</b> → [R, 3,072] → O`,
        };
      }
      const pk = pPlan.packs[sched.packIndex]!;
      const has8 = pk.members.some((m) => pPlan.projections[m].bits === 8);
      const gs = mNow === "broad8" ? 64 : 32;
      const inSym = projInputSym(pk.members[0]!, pPlan.singleIn);
      return {
        label: sched.eqLabel,
        html: has8 ? EQ8(gs, "q", inSym) : EQ16("w", inSym),
      };
    },
    objects(s, meta?: SceneMetaCtx): SceneObjectRef[] {
      const lNow = parseLayer(meta ? meta.opt("attn-pack", "layer", "3") : s.opts["attn-pack.layer"]);
      const passOpt = meta ? meta.opt("attn-pack", "pass", "") : s.opts["attn-pack.pass"];
      const single = sliding(lNow) && layerIsPass1(lNow, passOpt || undefined);
      const xRefs: SceneObjectRef[] = single
        ? [{ label: "Activation row x[0]", field: "x", index: 0 }]
        : [
            { label: "Input stream p0[0] (Q/Gate/R/Sink)", field: "x", index: 0 },
            { label: "Input stream p1[0] (K)", field: "x", index: 16 },
            { label: "Input stream p2[0] (V)", field: "x", index: 32 },
          ];
      return [
        { label: "Q · wq_du (slab)", field: "slabs", index: SLAB_OFF.q },
        { label: "K · wk_dv (must stay BF16!)", field: "slabs", index: SLAB_OFF.k },
        { label: "O · wo_ud (96/48 groups)", field: "slabs", index: SLAB_OFF.o },
        { label: "Current compose bar", field: "bars", index: 2 },
        { label: "Current coding bar", field: "bars", index: 3 },
        ...xRefs,
      ];
    },
    describeObject(field, index, s, meta?: SceneMetaCtx) {
      return describeField(field, index, s, meta);
    },
    phaseLabel(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const l = parseLayer(meta ? meta.opt("attn-pack", "layer", "3") : s.opts["attn-pack.layer"]);
      const passOpt = meta ? meta.opt("attn-pack", "pass", "") : s.opts["attn-pack.pass"];
      const rm = roundFor(s, meta);
      const mNow: AttnPrec = rm.attnPrecEffective;
      const pPlan = resolveAttnPacking(mNow, !sliding(l), layerIsPass1(l, passOpt), rm.effectiveTier);
      const v = plan ? pickVisit(plan, l, passOpt) : null;
      const span = v ? Math.max(1e-9, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0) : 1;
      const p = v ? clamp01((t - v.t0) / span) : 0;
      return attnScheduleAt(pPlan, p).label;
    },
    events(plan, s, meta?: SceneMetaCtx) {
      const l = parseLayer(meta ? meta.opt("attn-pack", "layer", "3") : s.opts["attn-pack.layer"]);
      const passOpt = meta ? meta.opt("attn-pack", "pass", "") : s.opts["attn-pack.pass"];
      const v = pickVisit(plan, l, passOpt);
      const span = Math.max(1e-9, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0);
      const rm = roundFor(s, meta);
      const mNow: AttnPrec = rm.attnPrecEffective;
      const pPlan = resolveAttnPacking(mNow, !sliding(l), layerIsPass1(l, passOpt), rm.effectiveTier);
      return attnPackSchedule(pPlan).map((sched) => ({
        start: v.t0 + span * sched.start,
        t: v.t0 + span * sched.eventFrac,
        label: sched.label,
      }));
    },
    caption(s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const lNum = parseLayer(s.opts["attn-pack.layer"]);
      const pNum = parsePass(s.opts["attn-pack.pass"], lNum);
      const m: AttnPrec = rm.attnPrecEffective;
      const tierTag =
        rm.effectiveTier === "turbo"
          ? ""
          : ` · <b>${rm.effectiveTier === "fused" ? "Fused Metal" : "Stock MLX"}</b> calls all 7 projections separately (no Turbo <code>_turbo_qrsg</code> packs)`;
      const cur = ATTN_PRECISION_RESULTS[m];
      const per = attnBytesPerVisit(m);
      const ref = attnBytesPerVisit("bf16");
      const lead = cur.compose.v - cur.coding.v;
      const modeLead =
        m === "k8"
          ? `Active: <b>k8</b> (<span class="n">k_proj</span> dropped to 8b gs32, <b>${(per / 1e6).toFixed(2)} MB</b>/visit) — pos-4 KL spikes ${ATTN_SPOTLIGHT.k8Pos4KlRatio}×.`
          : m === "broad8"
            ? `Active: <b>broad8</b> (Q,K,V,Gate,O at 8b gs64, <b>${(per / 1e6).toFixed(2)} MB</b>/visit) — reverses winner to coding (${cur.coding.v.toFixed(2)}% > ${cur.compose.v.toFixed(2)}%).`
            : m === "head8"
              ? `Active: <b>head8</b> (only <span class="n">lm_head</span> 8-bit; attention slabs stay BF16, <b>${(per / 1e6).toFixed(2)} MB</b>/visit).`
              : m === "bf16"
                ? `Active: <b>BF16 baseline</b> (all projections 16-bit BF16, <b>${(per / 1e6).toFixed(2)} MB</b>/visit).`
                : `Active: <b>qvgo8</b> (Q, Gate, V, O at 8b gs32; K, R, Sink stay BF16, <b>${(per / 1e6).toFixed(2)} MB</b>/visit).`;
      const inClause = !sliding(lNum)
        ? `(global) · inputs (p0, p1, p2)`
        : pNum === 1
          ? `(${rm.effectiveTier === "turbo" ? "single_in packs" : "single_in (x)"})`
          : `(controller-split) · inputs (p0, p1, p2)`;
      return `<h2>3 · Selective 8-bit (qvgo8)</h2>
<p><b>Question:</b> Why protect <span class="n">k_proj</span> at BF16? ${modeLead}${tierTag} Layer <b>L${lNum}${lNum >= 6 && lNum <= 17 ? ` · pass ${pNum}` : ""}</b> ${inClause}. Output gate computes <span class="n">a = σ(gate) ⊙ Attn(…)</span> before <span class="n">O</span>. Note: true continuation is <b>“${ATTN_SPOTLIGHT.trueNext}”</b> — this test checks fidelity to BF16.</p>
<div class="inline-switch" role="group" aria-label="Break Precision">
  <button type="button" class="${m === "qvgo8" ? "on" : ""}" data-set-attn="qvgo8">Safe qvgo8</button>
  <button type="button" class="${m === "head8" ? "on" : ""}" data-set-attn="head8">head8</button>
  <button type="button" class="${m === "k8" ? "on bad" : ""}" data-set-attn="k8">Break K (15× KL)</button>
  <button type="button" class="${m === "broad8" ? "on bad" : ""}" data-set-attn="broad8">All 8b (Flips!)</button>
</div>
<table><tbody>
<tr><td>Weights / visit (${m})</td><td class="r">${(per / 1e6).toFixed(2)} / ${(ref / 1e6).toFixed(2)} MB</td><td class="s">derived</td></tr>
<tr${cur.gate === "fail" ? ' class="bad"' : ""}><td>compose / coding</td><td class="r">${cur.compose.v.toFixed(2)} / ${cur.coding.v.toFixed(2)}%</td><td class="s">measured</td></tr>
<tr${cur.gate === "fail" ? ' class="bad"' : ""}><td>Lead (compose − coding)</td><td class="r">${lead >= 0 ? "+" : "−"}${Math.abs(lead).toFixed(2)} pts</td><td class="s">derived</td></tr>
<tr><td>qvgo8 · tasks / tok/s</td><td class="r">22/22 · 105.98</td><td class="s">measured</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> Leaving <span class="n">k_proj</span>, <span class="n">r</span>, and <span class="n">sink</span> in BF16 while halving <span class="n">Q/Gate/V/O</span> preserves 22/22 task fidelity (KL ≤ ${ATTN_SPOTLIGHT.qvgo8KlBound}), whereas 8-bit Keys spike KL 15×.</p>
<details class="more"><summary>Packing rules & bandwidth bounds</summary>
<p class="m">[Q;Gate;V] + [K;R;Sink] packs apply on 20/48 visits (sliding layers on pass 1 where single_in = True; core passes 2–3 use controller inputs p0, p1, p2 and split like global layers). k8 gave ${ATTN_SPOTLIGHT.k8Pos4KlRatio}× KL at pos 4 (${ATTN_SPOTLIGHT.k8MeanKlRatio}× passage mean). broad8 (naive_tb8) quantized Q,K,V,Gate,O at gs64 leaving R,Sink bf16. qvgo8 KL ≤ ${ATTN_SPOTLIGHT.qvgo8KlBound}, |rel ppl| ≤ ${ATTN_SPOTLIGHT.qvgo8RelPplBound}%. Roofline 329.1 GB/s (qkvg fused 272, k alone 156, lm_head 316 GB/s).</p>
</details>`;
    },
  };
}
