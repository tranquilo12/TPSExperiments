import * as THREE from "three";
import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { config, type Key, type State } from "../core/state";
import {
  EXP03,
  NVFP4_MXFP8_RATIO,
  decomposePasses,
  fmtInt,
  projBytes,
  tileGeometry,
  WORKLOADS,
  type ExpertFormat,
} from "../data/facts";
import { PRESETS, type Tier } from "../data/presets";
import { buildRoundModel, MOE_EXEC_TIER_META, VISIT_PASS } from "../data/roundModel";
import { inclusiveWindowEnd, layerFormat, moeProjectionAt, moeTileStateAt, stepAt } from "../data/telemetry";
import type { Routing } from "./routing";
import { clamp01, lerp, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

export { moeProjectionAt, moeTileStateAt, type MoeTileState } from "../data/telemetry";

// Scene 1 — the routed-expert cube [128 × N × K], cut along Z (experts), Y (8-row output tiles),
// and X (BLOCK-wide K-slices → quantization groups + scale caps + run_tile<V> register reuse).

const KW = 9.6;
const NH = 4.8;
const PLATE_T = 0.048;
const TOK_X = -10.4;
const FOCUS_X = 11.0;
const MAG = { x: -1.4, y: -8.2, z: 3.4, w: 11.6 };
const ROWH = 0.2;
const SLOT_Y = -4.5;

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();

const EQ = (fmt: ExpertFormat, hot: "y" | "g" | "s" | "w" | "x" | "none", stock = false) => {
  const H = (k: string, s: string) => (hot === k ? `<b class="hot">${s}</b>` : s);
  const g = fmt.globalScale ? `${H("g", stock ? "weight_scale_2" : "(g<sub>e</sub>/2688)")} · ` : "";
  return `${H("y", "y<sub>v,r</sub>")} = ${g}Σ<sub>b</sub> ( ${H("s", "s<sub>r,b</sub>")} · Σ<sub>i∈b</sub> ${H(
    "x",
    "x<sub>v,i</sub>",
  )} · ${H("w", "dequant(w<sub>r,i</sub>)")} )`;
};

const TOY_W = [
  [1.5, -2.0, 0.5],
  [-1.0, 1.5, 1.0],
] as const;
const TOY_W_HEX = [
  ["0x3 (+1.5)", "0xc (−2.0)", "0x1 (+0.5)"],
  ["0xa (−1.0)", "0x3 (+1.5)", "0x2 (+1.0)"],
] as const;
const TOY_X = [
  [1.0, -0.5, 2.0],
  [0.5, 1.0, 1.5],
] as const;
const TOY_SCALES = [0.5, 0.25] as const;
const TOY_DOTS = [
  [3.5, 0.25],
  [-0.5, 2.5],
] as const;
const TOY_OUT = [
  [1.75, 0.0625],
  [-0.25, 0.625],
] as const;
function toyStepSpecs(after: boolean, fm: ExpertFormat, toyWho: string, isStock: boolean): {
  label: string;
  detail: string;
  hot: "none" | "s" | "w" | "x" | "y" | "g";
}[] {
  if (after) {
    return [
      {
        label: "1 · Sort routes (V=2)",
        detail: `Sort groups x₀ & x₁ onto ${toyWho} (After: 1 weight fetch → 2 rows)`,
        hot: "none",
      },
      {
        label: `2 · Load ${fm.elem} W[2×3] + ${fm.scale}`,
        detail: `Read packed ${fm.elem} W[2×3] + ${fm.scale} caps (s₀=0.50, s₁=0.25)`,
        hot: "s",
      },
      {
        label: "3 · Dequantize once → d",
        detail: "Decode 1× into registers d[r,k] without per-route reload",
        hot: "w",
      },
      {
        label: "4 · Broadcast d → x₀, x₁",
        detail: "Broadcast decoded weights d[r,k] across rows x₀ & x₁",
        hot: "x",
      },
      {
        label: "5 · MAC dot products",
        detail: "Dots: x₀→(+3.50, +0.25) · x₁→(−0.50, +2.50) (non-FMA sum)",
        hot: "x",
      },
      {
        label: fm.globalScale ? "6 · Apply s · (g_e/2688) → Y[2×2]" : "6 · Apply s → Y[2×2]",
        detail: fm.globalScale
          ? "Outputs: Y₀=[+1.750, +0.0625], Y₁=[−0.250, +0.625] (stored g_e=2,688 → g_e/2688=1.0)"
          : "Outputs: Y₀=[+1.750, +0.0625], Y₁=[−0.250, +0.625] (MXFP8: E8M0 scale only, no global g)",
        hot: "y",
      },
    ];
  }
  return [
    {
      label: "1 · Unsorted routes (2 separate)",
      detail: `Illustrative stock per-route baseline (independent teaching example; fused tier already reuses decodes): x₀ & x₁ dispatch separately`,
      hot: "none",
    },
    {
      label: `2 · Load ${fm.elem} W[2×3] (pass 1/2)`,
      detail: `Read packed ${fm.elem} W[2×3] + ${fm.scale} caps for row x₀`,
      hot: "s",
    },
    {
      label: "3 · Dequantize for x₀ → d₀",
      detail: "Decode weights into registers for row x₀ only",
      hot: "w",
    },
    {
      label: "4 · Re-load & decode for x₁ → d₁",
      detail: "Without route sorting, row x₁ re-reads and re-decodes W[2×3] (2× weight bandwidth)",
      hot: "w",
    },
    {
      label: "5 · Separate MAC dot products",
      detail: "Independent dots: x₀→(+3.50, +0.25) and x₁→(−0.50, +2.50) (non-FMA sum)",
      hot: "x",
    },
    {
      label: fm.globalScale
        ? isStock
          ? "6 · Apply s · weight_scale_2 → Y[2×2]"
          : "6 · Apply s · (g_e/2688) → Y[2×2]"
        : "6 · Apply s → Y[2×2]",
      detail: fm.globalScale
        ? isStock
          ? "Outputs: Y₀=[+1.750, +0.0625], Y₁=[−0.250, +0.625] (FP32 weight_scale_2=1.0; 2× loads)"
          : "Outputs: Y₀=[+1.750, +0.0625], Y₁=[−0.250, +0.625] (stored g_e=2,688 → g_e/2688=1.0; 2× loads)"
        : "Outputs: Y₀=[+1.750, +0.0625], Y₁=[−0.250, +0.625] (MXFP8: no global g, 2× loads)",
      hot: "y",
    },
  ];
}

function focalExpert(runs: readonly { expert: number; count: number }[]): number {
  let top = runs[0];
  for (const r of runs) if (!top || r.count > top.count) top = r;
  return top?.expert ?? 0;
}

function pickToyRun(runs: readonly { expert: number; count: number }[]): {
  expert: number;
  count: number;
  exactV2: boolean;
} | null {
  const exact = runs.find((r) => r.count === 2);
  if (exact) return { expert: exact.expert, count: 2, exactV2: true };
  const multi = runs.find((r) => r.count >= 2);
  if (multi) return { expert: multi.expert, count: multi.count, exactV2: false };
  return null;
}

export function moeCube(): SceneModule {
  let ctx: SceneCtx;
  let plates: BoxField;
  let lit: BoxField;
  let tokens: BoxField;
  let slots: BoxField;
  let marks: BoxField;
  let tiles: BoxField;
  let micro: BoxField;
  let caps: BoxField;
  let regs: BoxField;
  let toyX: BoxField;
  let toyW: BoxField;
  let toyD: BoxField;
  let toyS: BoxField;
  let toyY: BoxField;
  let lines: LineBatch;
  let routing: Routing;
  let totalPasses = 0;
  let fmt: ExpertFormat;
  let layer = 3;
  let passNum = 1;
  let scaleMode: "full" | "toy" = "full";
  let toyStepIdx = 0;
  let phase: "up" | "down" = "up";
  let focus = 0;
  let st: State;
  const L = {} as {
    title: Label;
    bank: Label;
    tokens: Label;
    slots: Label;
    focus: Label;
    mag: Label;
    regs: Label;
    xt: Label;
    gscale: Label;
    summary: Label;
    toyX: Label;
    toyW: Label;
    toyS: Label;
    toyD: Label;
    toyY: Label;
    toyStep: Label;
  };
  let lastStep = -1;
  let litSlice = -1;
  let litTile = -1;
  let ex = 0;
  let ey = 0;
  let ez = 0;

  const K = () => (phase === "up" ? 2304 : 1152);
  const N = () => (phase === "up" ? 1152 : 2304);
  // Keep focus plate proportions honest for up (9.6 × 4.8) vs down (4.8 × 7.2 compact proportional)
  const plateW = () => (phase === "up" ? KW : KW * 0.55);
  const plateH = () => (phase === "up" ? NH : NH * 1.45);
  const geo = () => tileGeometry(fmt.bits, K(), fmt.gs);
  const groupsPerRow = () => K() / fmt.gs;
  const groupsPerSlice = () => geo().block / fmt.gs;
  const rows = () => (PRESETS[st.preset].drafter ? st.R : 1);
  const parseLayer = (v: string | undefined) => {
    const n = Number(v ?? "3");
    return Number.isInteger(n) && n >= 0 && n < 24 ? n : 3;
  };
  const parsePass = (v: string | undefined, l: number) => {
    if (l < 6 || l > 17) return 1;
    return v === "1" || v === "2" || v === "3" ? Number(v) : 1;
  };
  const parseScale = (v: string | undefined): "full" | "toy" => (v === "toy" ? "toy" : "full");
  const visitFor = (plan: ReturnType<SceneMetaCtx["plan"]>, l: number, pOpt: string | undefined) => {
    const pN = parsePass(pOpt, l);
    return (
      plan.visits.find((x) => x.layer === l && (l < 6 || l > 17 || VISIT_PASS[x.visit] === pN)) ??
      plan.visits.find((x) => x.layer === l) ??
      plan.visits[0]!
    );
  };
  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  const execTier = (sNow: State = st, metaNow?: SceneMetaCtx): Tier => roundFor(sNow, metaNow).effectiveTier;
  const reusesWeights = (tier: Tier) => MOE_EXEC_TIER_META[tier].reusesDequant;
  const afterNow = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).effectiveAfter;
  const toyAfter = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    sNow.preset === "fused" || sNow.preset === "dflash2" ? true : afterNow(sNow, metaNow);
  const slotCount = () => roundFor().gridSlots;
  const toyLabelFor = (runs: readonly { expert: number; count: number }[]) => {
    const tr = pickToyRun(runs);
    if (!tr) return "Illustrative V=2 (all sample runs have V=1)";
    return tr.exactV2 ? `Expert #${tr.expert} (exact V=2 run)` : `Expert #${tr.expert} (first V≥2 slice)`;
  };
  // True byte-per-weight ratio including group scales: NVFP4/MXFP8 = 6/11 (0.5455x)
  const thick = () => (fmt.bits === 4 ? 0.16 * NVFP4_MXFP8_RATIO : 0.16);

  function bankZ(e: number) {
    return (e - 63.5) * lerp(0.062, 0.105, ez);
  }

  function rebuildRouting() {
    const rp = ctx.round().routing;
    routing = rp.sample;
    totalPasses = rp.totalPasses;
    focus = focalExpert(routing.runs);
  }

  function setToyVisibility(toyOn: boolean) {
    [plates, lit, tokens, slots, marks, tiles, micro, caps, regs].forEach((f) => f.setVisible(!toyOn));
    [toyX, toyW, toyD, toyS, toyY].forEach((f) => f.setVisible(toyOn));

    const fullLabels = [L.bank, L.tokens, L.slots, L.focus, L.mag, L.regs, L.xt, L.summary] as const;
    fullLabels.forEach((lb) => lb?.show(!toyOn));
    if (toyOn) L.gscale?.show(false);
    const toyLabels = [L.toyX, L.toyW, L.toyS, L.toyD, L.toyY, L.toyStep] as const;
    toyLabels.forEach((lb) => lb?.show(toyOn));
  }

  function layoutToy() {
    setToyVisibility(true);
    const after = toyAfter();
    const rowY = (v: number) => (v === 0 ? 0.45 : -2.35) - ey * (v === 0 ? -0.25 : 0.25);
    const xCols = [-10.8, -9.4, -8.0];
    const wCols = [-4.2, -2.8, -1.4];
    const dCols = [2.2, 3.6, 5.0];
    const yCols = [8.0, 9.6];
    const sep = after ? 0 : 0.65;

    for (let v = 0; v < 2; v++) {
      for (let k = 0; k < 3; k++) {
        toyX.set(v * 3 + k, xCols[k]!, rowY(v), 0, 1.18, 0.84, 0.32);
        toyX.alpha(v * 3 + k, 0.9);
        toyX.paint(v * 3 + k, "slab", "ink", 0.7);
      }
    }
    for (let r = 0; r < 2; r++) {
      for (let k = 0; k < 3; k++) {
        toyW.set(r * 3 + k, wCols[k]!, rowY(r), 0, 1.18, 0.84, fmt.bits === 4 ? 0.22 : 0.42);
        toyW.alpha(r * 3 + k, 0.95);
        toyW.paint(r * 3 + k, "slab", "inkSoft", 0.75);

        toyD.set(r * 3 + k, dCols[k]!, rowY(r) + (after ? 0 : 0.32), -sep * 0.25, 1.18, 0.84, 0.28);
        toyD.alpha(r * 3 + k, 0.9);
        toyD.paint(r * 3 + k, after ? "teal" : "crimson", "ink", 0.75);
      }
    }
    toyS.set(0, -2.8, rowY(0) + 0.68, 0, 4.0, 0.22, 0.32);
    toyS.alpha(0, 0.95);
    toyS.paint(0, "ochre", "ink", 0.7);
    toyS.set(1, -2.8, rowY(1) - 0.68, 0, 4.0, 0.22, 0.32);
    toyS.alpha(1, 0.95);
    toyS.paint(1, "ochre", "ink", 0.7);
    if (fmt.globalScale) {
      toyS.set(2, -0.1, -0.95, 0, 0.45, 0.45, 0.45);
      toyS.alpha(2, 1);
      toyS.paint(2, "ochre", "ink", 0.8);
    } else {
      toyS.hide(2);
    }

    for (let v = 0; v < 2; v++) {
      for (let r = 0; r < 2; r++) {
        toyY.set(v * 2 + r, yCols[r]!, rowY(v), 0, 1.35, 0.84, 0.32);
        toyY.alpha(v * 2 + r, 0.92);
        toyY.paint(v * 2 + r, "teal", "ink", 0.75);
      }
    }

    const tr = pickToyRun(ctx.round().routing.sample.runs);
    const titleExp = tr ? `Expert <span class="n">#${tr.expert}</span> (${tr.exactV2 ? "V=2 run" : `V=${tr.count} slice`})` : "Illustrative V=2 (R=1 sample has V=1 only)";
    L.title.setHtml(
      `<b>Toy 2×3 ${fmt.label} Stepper</b> · layer ${layer}${layer >= 6 && layer <= 17 ? ` · pass ${passNum}` : ""} · ${titleExp}`,
    );
    L.title.setAt([-0.5, 7.6, 0], null);
    L.toyX.setHtml(`<b>X [2×3]</b><br><span class="m">[1, −.5, 2] · [.5, 1, 1.5]</span>`);
    L.toyX.setAt([-9.8, rowY(0) + 0.45, 0], [-1.0, 1.85, 0]);
    L.toyW.setHtml(`<b>W [2×3]</b><br><span class="m">[1.5, −2, .5] · [−1, 1.5, 1]</span>`);
    L.toyW.setAt([-2.8, rowY(0) + 0.82, 0], [0, 3.65, 0]);
    const isStock = execTier() === "stock";
    L.toyS.setHtml(
      fmt.globalScale
        ? isStock
          ? `scales s₀=0.50, s₁=0.25 · weight_scale_2=1.0`
          : `scales s₀=0.50, s₁=0.25 · gₑ=2,688 (gₑ/2688=1.0)`
        : `scales s₀=0.50, s₁=0.25 (${fmt.scale})`,
    );
    L.toyS.setAt([-4.2, rowY(1) - 0.82, 0], [-2.2, -1.65, 0]);
    L.toyD.setHtml(after ? `<b>d[VPT]</b><br><span class="m">1 shared dequant (V=2)</span>` : `<b>2× separate</b><br><span class="m">per-route loads</span>`);
    L.toyD.setAt([3.6, rowY(0) + 0.45, 0], [1.4, 1.85, 0]);
    L.toyY.setHtml(`<b>Y [2×2]</b><br><span class="m">[1.75, .0625] / [−.25, .625]</span>`);
    L.toyY.setAt([8.8, rowY(1) - 0.45, 0], [0.9, -2.35, 0]);
    L.toyStep.setAt([-0.5, -7.4, 0], null);
    ctx.labels.setGeoZones([{ min: [-11.5, rowY(1) - 0.9, -0.6], max: [10.4, rowY(0) + 1.0, 0.6], padPx: 4 }]);
  }

  function frameToy(stepIdx: number, fracInStep: number) {
    toyStepIdx = stepIdx;
    const after = toyAfter();
    const tr = pickToyRun(ctx.round().routing.sample.runs);
    const toyWho = tr ? `Expert #${tr.expert}` : "illustrative pair";
    const specs = toyStepSpecs(after, fmt, toyWho, execTier() === "stock");
    const spec = specs[stepIdx] ?? specs[0]!;
    L.toyStep.setHtml(`<b>${spec.label}</b> · ${spec.detail}`);

    for (let v = 0; v < 2; v++) {
      for (let k = 0; k < 3; k++) {
        toyX.paint(v * 3 + k, stepIdx === 0 || stepIdx === 3 || stepIdx === 4 ? "teal" : "slab", "ink", 0.8);
      }
    }
    for (let r = 0; r < 2; r++) {
      for (let k = 0; k < 3; k++) {
        toyW.paint(r * 3 + k, stepIdx === 1 ? "teal" : "slab", "inkSoft", 0.8);
        toyD.paint(
          r * 3 + k,
          stepIdx >= 2 && stepIdx <= 4 ? (after ? "teal" : "crimson") : after ? "slab" : "crimson",
          "ink",
          0.8,
        );
        toyD.alpha(r * 3 + k, stepIdx >= 2 ? 1 : 0.25);
      }
    }
    for (let i = 0; i < 3; i++) {
      toyS.paint(i, stepIdx === 1 || stepIdx === 5 ? "ochre" : "slab", "ink", 0.8);
    }
    for (let v = 0; v < 2; v++) {
      for (let r = 0; r < 2; r++) {
        const yDone = stepIdx === 5;
        toyY.paint(v * 2 + r, stepIdx >= 4 ? (yDone ? "teal" : "ochre") : "slab", "ink", 0.8);
        toyY.alpha(v * 2 + r, stepIdx >= 4 ? 1 : 0.25);
      }
    }

    lines.begin();
    const tPulse = clamp01(fracInStep * 1.4);
    for (let r = 0; r < 2; r++) {
      toyW.center(r * 3 + 2, _vA);
      toyD.center(r * 3, _vB);
      lines.seg(_vA.x + 0.68, _vA.y, 0, _vB.x - 0.68, _vB.y, _vB.z, after ? "teal" : "crimson", stepIdx >= 1 ? 0.75 : 0.2);
      if (stepIdx >= 3) {
        for (let v = 0; v < 2; v++) {
          toyX.center(v * 3 + 2, _vA);
          toyY.center(v * 2 + r, _vB);
          lines.seg(_vA.x + 0.62, _vA.y, 0, -4.85, _vB.y, 0, "inkSoft", stepIdx === 3 || stepIdx === 4 ? 0.65 : 0.25);
          lines.seg(5.65, _vB.y, 0, _vB.x - 0.72, _vB.y, 0, stepIdx === 5 ? "teal" : "ochre", stepIdx >= 4 ? 0.85 : 0.25);
        }
      }
    }
    if (stepIdx >= 1 && stepIdx <= 4) {
      const idxA = stepIdx === 1 ? toyW : toyD;
      const idxB = stepIdx === 1 ? toyD : toyY;
      idxA.center(2, _vA);
      idxB.center(0, _vB);
      const px = lerp(_vA.x + 0.72, _vB.x - 0.78, tPulse);
      const py = lerp(_vA.y, _vB.y, tPulse);
      lines.seg(px - 0.35, py, 0.25, px + 0.35, py, 0.25, after ? "teal" : "crimson", 1);
    }
    lines.end();
  }

  function layoutCube() {
    setToyVisibility(false);
    const tier = execTier();
    const reuse = reusesWeights(tier);
    const w = KW;
    const h = NH;
    const lift = ez * (h + 1.5);
    const sortedRank = new Map<number, number>();
    routing.runs.forEach((r, i) => sortedRank.set(r.expert, i));
    const U = routing.runs.length;

    // Sparse 5-landmark divisions + 1 single bank envelope eliminate 128-pane overdraw haze
    const spanZ = Math.abs(bankZ(127) - bankZ(0)) + PLATE_T;
    plates.set(128, 0, 0, 0, w, h, spanZ);
    plates.alpha(128, 0.055);
    plates.paint(128, "slab", "hair", 0.45);

    for (let e = 0; e < 128; e++) {
      const active = routing.byExpert.has(e);
      const z = bankZ(e);
      const isLandmark = e === 0 || e === 31 || e === 63 || e === 95 || e === 127;
      if (isLandmark && !active) {
        plates.set(e, 0, 0, z, w, h, PLATE_T);
        plates.alpha(e, 0.18);
        plates.paint(e, "slab", "inkSoft", 0.8);
      } else {
        plates.hide(e);
      }

      if (active) {
        const zs = reuse ? (sortedRank.get(e)! - (U - 1) / 2) * lerp(0.07, 0.34, ez) : z * lerp(1, 1.55, ez);
        lit.set(e, 0, lift, lerp(z, zs, ez), w, h, e === focus ? PLATE_T * 2.2 : PLATE_T * 1.4);
        lit.alpha(e, e === focus ? 1 : 0.2);
        lit.paint(e, e === focus ? "teal" : "slab", e === focus ? "ink" : "teal", e === focus ? 1 : 0.72);
      } else {
        lit.hide(e);
      }
    }

    const R = rows();
    const rowMask = ctx.round().execRowMask;
    const order = reuse ? routing.sorted : routing.routes;
    if (phase === "down") {
      const nInter = order.length;
      const yStep = Math.min(0.24, 5.6 / Math.max(1, nInter));
      const barH = Math.min(0.14, yStep * 0.66);
      for (let i = 0; i < 128; i++) {
        if (i < nInter) {
          const rt = order[i]!;
          const isFoc = rt.expert === focus;
          tokens.set(i, TOK_X, lift * 0.8 + (i - (nInter - 1) / 2) * yStep, 0, 2.4, barH, 0.16);
          tokens.alpha(i, 1);
          tokens.paint(i, isFoc ? (reuse ? "teal" : "crimson") : "inkSoft", "hair", isFoc ? 0.85 : 0.45);
        } else tokens.hide(i);
      }
    } else {
      for (let r = 0; r < 128; r++) {
        if (r < R) {
          const kept = rowMask[r] ?? true;
          tokens.set(r, TOK_X, lift * 0.8 + (r - (R - 1) / 2) * 0.36, 0, 3.2, 0.16, 0.16);
          tokens.alpha(r, kept ? 1 : 0.25);
          tokens.paint(r, kept ? "inkSoft" : "crimson", "hair", 0.6);
        } else tokens.hide(r);
      }
    }
    const seen = new Map<number, number>();
    for (let j = 0; j < 128; j++) {
      const rt = order[j];
      if (!rt) {
        marks.hide(j);
        continue;
      }
      const k = seen.get(rt.expert) ?? 0;
      seen.set(rt.expert, k + 1);
      const zs = reuse
        ? (sortedRank.get(rt.expert)! - (U - 1) / 2) * lerp(0.07, 0.34, ez)
        : bankZ(rt.expert) * lerp(1, 1.55, ez);
      const z = lerp(bankZ(rt.expert), zs, ez);
      marks.set(j, w / 2 + 0.24 + k * 0.21, lift + h / 2 - 0.1, z, 0.15, 0.15, 0.06);
      marks.alpha(j, ez > 0.04 ? 1 : 0);
      if (reuse) marks.paint(j, k < 4 ? "teal" : "ochre", "hair", 0.45);
      else marks.paint(j, k === 0 ? "ink" : "crimson", "hair", 0.45);
    }

    const n = tier === "turbo" ? slotCount() : order.length;
    const span = 16;
    const pitch = Math.min(0.62, span / Math.max(1, n));
    for (let i = 0; i < 128; i++) {
      if (i < n) {
        if (tier === "turbo") {
          const busy = i < U;
          slots.set(i, (i - (n - 1) / 2) * pitch, SLOT_Y, 0, pitch * 0.72, 0.34, 0.34);
          slots.alpha(i, busy ? 1 : 0.22);
          slots.paint(i, busy ? "teal" : "slab", "hair", 0.6);
        } else if (tier === "fused") {
          const isLeader = i === 0 || routing.sorted[i]!.expert !== routing.sorted[i - 1]!.expert;
          slots.set(i, (i - (n - 1) / 2) * pitch, SLOT_Y, 0, pitch * 0.72, 0.34, 0.34);
          slots.alpha(i, isLeader ? 1 : 0.22);
          slots.paint(i, isLeader ? "teal" : "slab", "hair", 0.6);
        } else {
          slots.set(i, (i - (n - 1) / 2) * pitch, SLOT_Y, 0, pitch * 0.72, 0.34, 0.34);
          slots.alpha(i, 1);
          const repeat = isRepeat(i);
          slots.paint(i, repeat ? "crimson" : "ink", "hair", 0.6);
        }
      } else slots.hide(i);
    }
    const mg = magGeom();
    const zones: GeoZone[] = [
      { min: [-KW / 2 - 0.1, -NH / 2 - 0.1, bankZ(0) - 0.15], max: [KW / 2 + 0.4, lift + NH / 2 + 0.1, bankZ(127) + 0.15], padPx: 2 },
      { min: [-8.1, SLOT_Y - 0.22, -0.22], max: [8.1, SLOT_Y + 0.22, 0.22], padPx: 2 },
      { min: [FOCUS_X - plateW() / 2 - 0.15, -plateH() / 2 - ey * 2.0 - 0.15, -0.22], max: [FOCUS_X + plateW() / 2 + 0.15, plateH() / 2 + ey * 2.0 + 0.15, 0.22], padPx: 2 },
      { min: [MAG.x - mg.totalW / 2 - 0.1, MAG.y - 0.95, MAG.z - 0.25], max: [MAG.x + mg.totalW / 2 + 5.05, MAG.y + 0.95, MAG.z + 0.25], padPx: 2 },
    ];
    ctx.labels.setGeoZones(zones);
    layoutFocus();
    layoutMag();
  }

  function isRepeat(routeIdx: number) {
    const rt = routing.routes[routeIdx];
    if (!rt) return false;
    const list = routing.byExpert.get(rt.expert)!;
    return list[0]!.idx !== rt.idx && list.some((x) => x.idx < rt.idx);
  }

  function layoutFocus() {
    const nT = N() / 8;
    const w = plateW();
    const tileH = plateH() / nT;
    const gap = ey * (phase === "up" ? 0.032 : 0.01);
    for (let y = 0; y < 288; y++) {
      if (y < nT) {
        tiles.set(y, FOCUS_X, (y - (nT - 1) / 2) * (tileH + gap), 0, w, tileH * 0.88, PLATE_T * 2);
        tiles.alpha(y, y % 16 === 0 ? 0.22 : 0.05);
        tiles.paint(y, "slab", y % 16 === 0 ? "inkSoft" : "hair", y % 16 === 0 ? 0.65 : 0.15);
      } else tiles.hide(y);
    }
    litTile = -1;
  }

  function magGeom() {
    const gpr = groupsPerRow();
    const gps = groupsPerSlice();
    const slices = Math.ceil(gpr / gps);
    const sliceGap = ex * 0.34;
    const totalW = MAG.w * (K() / 2304) + sliceGap * (slices - 1);
    const gw = (MAG.w * (K() / 2304)) / gpr;
    return { gpr, gps, slices, sliceGap, totalW, gw };
  }

  function layoutMag() {
    const { gpr, gps, sliceGap, totalW, gw } = magGeom();
    const t = thick();
    for (let r = 0; r < 8; r++) {
      // Clear 0.28 gap between SG 0 (rows 0..3) and SG 1 (rows 4..7)
      const sgGap = (r < 4 ? 0.16 : -0.16) * (1 + ex);
      const y = MAG.y + (3.5 - r) * (ROWH + 0.09 + ex * 0.04) + sgGap;
      for (let g = 0; g < 144; g++) {
        const i = r * 144 + g;
        if (g < gpr) {
          const s = Math.floor(g / gps);
          const x = MAG.x - totalW / 2 + g * gw + gw / 2 + s * sliceGap;
          micro.set(i, x, y, MAG.z, gw * (1 - 0.16 * ex), ROWH, t);
          micro.alpha(i, 1);
          micro.paint(i, "slab", "hair", 0.28 + 0.45 * ex);
          caps.set(i, x, y + ROWH / 2 + 0.025 + ex * 0.05, MAG.z, gw * (1 - 0.16 * ex), 0.036, t);
          caps.alpha(i, 1);
          caps.paint(i, "ochre", "hair", 0.0);
        } else {
          micro.hide(i);
          caps.hide(i);
        }
      }
    }

    const tier = execTier();
    const reuse = reusesWeights(tier);
    const right = MAG.x + totalW / 2;
    regs.set(0, right + 0.9, MAG.y, MAG.z, 0.42, 0.42, 0.42);
    regs.alpha(0, fmt.globalScale ? 1 : 0);
    regs.paint(0, "ochre", "ink", 0.6);

    regs.set(1, right + 2.3, MAG.y, MAG.z, 0.8, 0.9, 0.3);
    regs.alpha(1, 1);
    regs.paint(1, reuse ? "teal" : "crimson", "ink", 0.8);

    const V = Math.min(4, routing.byExpert.get(focus)?.length ?? 1);
    for (let v = 0; v < 4; v++) {
      if (v < V) {
        regs.set(2 + v, right + 4.3, MAG.y + (v - (V - 1) / 2) * 0.48, MAG.z, 1.45, 0.2, 0.2);
        regs.alpha(2 + v, 1);
        regs.paint(2 + v, reuse ? "inkSoft" : v === 0 ? "inkSoft" : "crimson", "hair", 0.5);
      } else regs.hide(2 + v);
    }

    litSlice = -1;
    L.mag?.setAt([MAG.x - totalW / 2 - 0.25, MAG.y, MAG.z], [-0.95, 0, 0]);
    L.regs?.setHtml(
      tier === "turbo"
        ? "Turbo: <b>d[VPT] decoded once</b>"
        : tier === "fused"
          ? "Fused: <b>d[VPT] decoded once</b>"
          : `Stock: <b>decoded ${V}× (mx.gather_qmm)</b>`,
    );
    L.regs?.el.classList.toggle("acc-teal", reuse);
    L.regs?.el.classList.toggle("acc-crimson", !reuse);
    L.regs?.setAt([right + 2.3, MAG.y + 0.98, MAG.z], [0.35, 1.15, 0]);
    L.xt?.setHtml(
      reuse ? `xt[0..${V - 1}][VPT] · ${V} routes share it` : `${V} separate route loads`,
    );
    L.xt?.setAt([right + 4.3, MAG.y - 0.98, MAG.z], [0.45, -1.05, 0]);
    L.gscale?.setHtml(tier === "stock" ? "weight_scale_2 FP32" : "g<sub>e</sub>/2,688 FP32");
    L.gscale?.setAt([right + 0.9, MAG.y - 0.4, MAG.z], [-0.35, -1.55, 0]);
    L.gscale?.show(fmt.globalScale);
  }

  function relabel() {
    const w = KW;
    const h = NH;
    const lift = ez * (h + 1.5);
    const proj = phase === "up" ? "up_proj" : "down_proj";
    const passTag = layer >= 6 && layer <= 17 ? ` · pass ${passNum}` : "";
    L.title.setHtml(
      `<b>${proj}</b> <span class="n">[128 × ${fmtInt(N())} × ${fmtInt(K())}]</span> · layer ${layer}${passTag} · ${fmt.label}`,
    );
    L.title.setAt([0, Math.max(h / 2, lift + h / 2) + 0.9, -2], [0, 1.35, 0]);
    L.bank.setAt([w / 2 + 0.35, -h / 2 - 0.15, bankZ(0)], [2.2, -0.75, 0]);

    const R = rows();
    const reuse = reusesWeights(execTier());
    const nInter = routing.routes.length;
    L.tokens.setHtml(
      phase === "up"
        ? `x <span class="n">[${R} × 2,304]</span> bf16`
        : `HID <span class="n">[${nInter} × 1,152]</span> bf16 · ${reuse ? "sorted" : "route"}`,
    );
    const tokTop =
      phase === "down"
        ? (Math.max(0, nInter - 1) * Math.min(0.24, 5.6 / Math.max(1, nInter))) / 2 + 0.18
        : (R * 0.36) / 2 + 0.15;
    L.tokens.setAt([TOK_X - 0.3, lift * 0.8 + tokTop, 0], [0.15, 1.35, 0]);

    const U = routing.unique;
    const n = routing.routes.length;
    const tier = execTier();
    L.slots.setHtml(
      tier === "turbo"
        ? `<b>${slotCount()} persistent slots</b> · stride u += ${slotCount()} · <span class="n">${U}</span> runs (${totalPasses} passes)`
        : tier === "fused"
          ? `<b>${n} route Z-slots</b> · <span class="n">${U}</span> leaders (${totalPasses} passes) · ${n - U} early-exit`
          : `<b>${n} Stock routes</b> · no run_tile grouping · <span class="n">${n - U}</span> repeat visits`,
    );
    // Anchor clearly below the slot row so text never overlaps boxes (f_041)
    L.slots.setAt([-1.5, SLOT_Y - 0.28, 0], [0, -0.78, 0]);

    L.focus.setHtml(
      tier === "stock"
        ? `<b>Expert #${focus}</b> · ${N() / 8}×8 weight slices (illustrative; mx.gather_qmm)`
        : `<b>Expert #${focus}</b> · ${N() / 8}×8 tiles (2 SGs)`,
    );
    L.focus.setAt([FOCUS_X + plateW() / 2, plateH() / 2 + ey * 2.0 + 0.2, 0], [0, 1.15, 0]);

    const g = geo();
    L.mag.setHtml(
      `1 tile: 8×${fmtInt(K())}<br>BLOCK ${g.block} (${fmt.bits}b/${fmt.gs})`,
    );
    L.summary.setHtml(
      tier === "stock"
        ? `<b>${n}</b> Stock routes across <b>${U}</b> experts`
        : `<b>${U}</b> experts · <b>${totalPasses}</b> run_tile passes (V≤4)`,
    );
    L.summary.setAt([w / 2 + 0.55, lift + h / 2 + 0.2, 0], [1.65, 1.05, 0]);
  }

  function drawLines(step: number, p: number) {
    lines.begin();
    const tier = execTier();
    const reuse = reusesWeights(tier);
    const h = NH;
    const w = KW;
    const showRoutes = step >= 2;
    const ra = step === 2 ? smooth(0, 0.6, p) : 1;
    if (showRoutes) {
      if (phase === "down") {
        const order = reuse ? routing.sorted : routing.routes;
        for (let i = 0; i < order.length; i++) {
          const rt = order[i]!;
          const isFoc = rt.expert === focus;
          tokens.center(i, _vA);
          lit.center(rt.expert, _vB);
          lines.seg(
            TOK_X + 1.2,
            _vA.y,
            0,
            _vB.x - w / 2,
            _vB.y - h * 0.3,
            _vB.z,
            isFoc ? (reuse ? "teal" : "crimson") : "muted",
            (isFoc ? 0.42 : 0.16) * ra,
          );
        }
      } else {
        for (const rt of routing.routes) {
          tokens.center(rt.row, _vA);
          lit.center(rt.expert, _vB);
          lines.seg(TOK_X + 1.6, _vA.y, 0, _vB.x - w / 2, _vB.y - h * 0.3, _vB.z, "muted", 0.24 * ra);
        }
      }
      if (tier === "turbo") {
        const n = slotCount();
        routing.runs.forEach((run, u) => {
          const z = u % n;
          slots.center(z, _vA);
          lit.center(run.expert, _vB);
          lines.seg(_vB.x, _vB.y - h / 2, _vB.z, _vA.x, _vA.y + 0.17, _vA.z, "teal", 0.55 * ra);
        });
      } else if (tier === "fused") {
        routing.runs.forEach((run) => {
          slots.center(run.first, _vA);
          lit.center(run.expert, _vB);
          lines.seg(_vB.x, _vB.y - h / 2, _vB.z, _vA.x, _vA.y + 0.17, _vA.z, "teal", 0.55 * ra);
        });
      } else {
        routing.routes.forEach((rt, i) => {
          slots.center(i, _vA);
          lit.center(rt.expert, _vB);
          lines.seg(_vB.x, _vB.y - h / 2, _vB.z, _vA.x, _vA.y + 0.17, _vA.z, isRepeat(i) ? "crimson" : "inkSoft", 0.45 * ra);
        });
      }
    }

    lit.center(focus, _vA);
    tiles.center(0, _vB);
    lines.seg(_vA.x + w / 2, _vA.y, _vA.z, _vB.x - plateW() / 2, _vB.y + plateH() / 2, _vB.z, "muted", 0.42);

    const ty = litTile >= 0 ? litTile : 12;
    tiles.center(ty, _vA);
    lines.box(_vA.x, _vA.y, _vA.z, plateW() + 0.12, plateH() / (N() / 8) + 0.06, 0.18, "ink", 0.9);
    lines.seg(_vA.x - plateW() / 2, _vA.y, _vA.z, MAG.x + 3, MAG.y + 1.25, MAG.z, "muted", 0.35);

    if (litSlice >= 0) {
      const gps = groupsPerSlice();
      const first = litSlice * gps;
      micro.center(first, _vA);
      micro.center(Math.min(groupsPerRow() - 1, first + gps - 1), _vB);
      const gw = micro.size(first, _vA).x;
      micro.center(first, _vA);
      const x0 = _vA.x - gw / 2;
      const x1 = _vB.x + gw / 2;
      const yTop = MAG.y + 4 * (ROWH + 0.09 + ex * 0.04) + 0.42;
      for (let l = 0; l <= 32; l++) {
        const x = lerp(x0, x1, l / 32);
        lines.seg(x, yTop, MAG.z + 0.1, x, yTop + (l % 8 === 0 ? 0.22 : 0.1), MAG.z + 0.1, "muted", 0.72);
      }

      regs.center(1, _vA);
      lines.seg((x0 + x1) / 2, MAG.y, MAG.z + 0.1, _vA.x - 0.45, _vA.y, _vA.z, reuse ? "teal" : "crimson", 0.9);
      const V = Math.min(4, routing.byExpert.get(focus)?.length ?? 1);
      for (let v = 0; v < V; v++) {
        regs.center(2 + v, _vB);
        if (reuse) {
          lines.seg(_vA.x + 0.45, _vA.y, _vA.z, _vB.x - 0.8, _vB.y, _vB.z, "teal", 0.9);
          lines.arrow(_vB.x - 0.8, _vB.y, _vB.z, _vB.x - 0.8 - (_vA.x + 0.45), _vB.y - _vA.y, 0, 0.2, "teal", 0.9);
        } else {
          // Stock: V separate re-decodes from micro slice into each route
          lines.seg(_vA.x + 0.45, _vA.y + (v - (V - 1) / 2) * 0.16, _vA.z, _vB.x - 0.8, _vB.y, _vB.z, "crimson", 0.8);
        }
      }
      if (fmt.globalScale) {
        regs.center(0, _vB);
        lines.seg(_vB.x, _vB.y + 0.25, _vB.z, _vA.x - 0.2, _vA.y + 0.5, _vA.z, "ochre", 0.65);
      }
    }
    lines.end();
  }

  // Decoupled smooth K-slice cadence (~1.5 slices/sec instead of unreadable 250–550 Hz strobing!)
  function highlight(tile: number, sl: number) {
    const reuse = reusesWeights(execTier());
    const nT = N() / 8;
    if (tile !== litTile) {
      if (litTile >= 0 && litTile < nT) {
        tiles.alpha(litTile, litTile % 16 === 0 ? 0.22 : 0.05);
        tiles.paint(litTile, "slab", litTile % 16 === 0 ? "inkSoft" : "hair", litTile % 16 === 0 ? 0.65 : 0.15);
      }
      if (tile >= 0) {
        tiles.alpha(tile, 1);
        tiles.paint(tile, "teal", "ink", 1);
      }
      litTile = tile;
    }

    if (sl !== litSlice) {
      const gps = groupsPerSlice();
      const gpr = groupsPerRow();
      const paintSlice = (s: number, on: boolean) => {
        for (let r = 0; r < 8; r++) {
          for (let g = s * gps; g < Math.min(gpr, (s + 1) * gps); g++) {
            micro.paint(r * 144 + g, on ? (reuse ? "teal" : "crimson") : "slab", "hair", 0.28 + 0.45 * ex);
          }
        }
      };
      if (litSlice >= 0) paintSlice(litSlice, false);
      if (sl >= 0) paintSlice(sl, true);
      litSlice = sl;
      regs.paint(1, sl >= 0 ? (reuse ? "teal" : "crimson") : "slab", "ink", 0.85);
    }
  }

  function setPhase(next: "up" | "down") {
    if (next === phase) return;
    phase = next;
    layoutCube();
    relabel();
  }

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(s, meta);
    const lNum = parseLayer(meta ? meta.opt("moe-cube", "layer", "3") : s.opts["moe-cube.layer"]);
    const fm = layerFormat(lNum, rm.cfg);
    const isToyNow = parseScale(meta ? meta.opt("moe-cube", "scale", "full") : s.opts["moe-cube.scale"]) === "toy";
    const R = rm.activeWidth;
    const tier = rm.effectiveTier;
    const reuse = reusesWeights(tier);
    const afterToy = toyAfter(s, meta);
    const rSample = rm.routing.sample;
    const focExp = focalExpert(rSample.runs);

    if (field === "toyW" || field === "toyX" || field === "toyD" || field === "toyS" || field === "toyY") {
      if (!isToyNow) return null;
      const isStock = tier === "stock";
      if (field === "toyY") {
        if (index >= 4) return null;
        const r = Math.floor(index / 2);
        const k = index % 2;
        return {
          title: `Output Y[${r},${k}]`,
          rows: [
            ["Dot Σ x·w", `${TOY_DOTS[r]![k]!.toFixed(2)}`],
            [
              "Scaled",
              `${fm.globalScale ? (isStock ? "weight_scale_2(1.0) · " : "(g_e/2688=1.0) · ") : ""}${TOY_SCALES[k]!.toFixed(2)} · ${TOY_DOTS[r]![k]!.toFixed(2)} = ${TOY_OUT[r]![k]}`,
            ],
          ],
          eq: EQ(fm, "y", isStock),
        };
      }
      if (field === "toyS") {
        if (index >= (fm.globalScale ? 3 : 2)) return null;
        return index < 2
          ? {
              title: `Group scale s_${index} (${fm.scale})`,
              rows: [
                ["Scale", `${TOY_SCALES[index]!.toFixed(2)}`],
                ["Covers", `row ${index} (k = 0..2)`],
              ],
              eq: EQ(fm, "s", isStock),
            }
          : isStock
            ? {
                title: "Expert global scale weight_scale_2 (FP32)",
                rows: [
                  ["Multiplier", "weight_scale_2 = 1.0 (direct FP32 factor)"],
                  ["Format", "NVFP4 two-level scaling (Stock MLX QuantizedSwitchLinear → mx.gather_qmm)"],
                ],
                eq: EQ(fm, "g", true),
              }
            : {
                title: "Expert global scale g_e / 2,688 (FP32)",
                rows: [
                  ["Stored g_e", "2,688 (= 2,688 × weight_scale_2, inkling_kernels.py:352)"],
                  ["Effective", "g_e / 2,688 = 1.0"],
                  ["Format", "NVFP4 two-level scaling (custom Metal kernel)"],
                ],
                eq: EQ(fm, "g", false),
              };
      }
      if (index >= 6) return null;
      const r = Math.floor(index / 3);
      const k = index % 3;
      if (field === "toyW") {
        return {
          title: `Weight w[${r},${k}] (${fm.elem})`,
          rows: [
            ["Encoding", fm.bits === 4 ? `${TOY_W_HEX[r]![k]!} (FP4 E2M1)` : `${TOY_W[r]![k]!.toFixed(1)} (${fm.elem})`],
            ["Row", `w[${r}] = [${TOY_W[r]!.join(", ")}]`],
            ["Group scale", `s_${r} = ${TOY_SCALES[r]!.toFixed(2)} (${fm.scale})`],
          ],
          eq: EQ(fm, "w", isStock),
        };
      }
      if (field === "toyX") {
        const tr = pickToyRun(rSample.runs);
        return {
          title: `Activation x${r}[${k}] (BF16)`,
          rows: [
            ["Value", `${TOY_X[r]![k]!.toFixed(1)}`],
            ["Vector", `x${r} = [${TOY_X[r]!.join(", ")}]`],
            ["Shared expert", tr ? `#${tr.expert} (${tr.exactV2 ? "exact V=2 run" : `V=${tr.count} slice`})` : "Illustrative V=2 pair (R=1 has V=1)"],
          ],
          eq: EQ(fm, "x", isStock),
        };
      }
      return {
        title: `Register d[${r},${k}]`,
        rows: [
          ["Decoded value", `${TOY_W[r]![k]!.toFixed(1)}`],
          ["Loads (After / Before)", afterToy ? "1 load broadcast to x₀, x₁" : "2 illustrative stock loads (fused tier already reuses)"],
        ],
        eq: EQ(fm, "w", isStock),
      };
    }

    if (isToyNow) return null;

    const planNow = meta?.plan() ?? ctx?.plan();
    const tNow = meta ? meta.t() : ctx ? ctx.t() : 0;
    const ph = moeProjectionAt(planNow, tNow);
    const Kval = ph === "up" ? 2304 : 1152;
    const Nval = ph === "up" ? 1152 : 2304;
    const projName = ph === "up" ? "up_proj" : "down_proj";
    const bytesPer = projBytes(fm, Kval, Nval);
    const g = tileGeometry(fm.bits, Kval, fm.gs);

    if (field === "plates") {
      if (index > 128) return null;
      if (index === 128) {
        return {
          title: `${projName} · 128-expert bank`,
          rows: [
            ["Shape", `[128, ${fmtInt(Nval)}, ${fmtInt(Kval)}]`],
            ["Format", `${fm.elem} + ${fm.scale} / ${fm.gs}${fm.globalScale ? " + FP32 global" : ""}`],
            ["Total bytes", `${fmtInt(128 * bytesPer)} B`],
          ],
          eq: EQ(fm, "none", tier === "stock"),
        };
      }
      return {
        title: `${projName} · Expert #${index}`,
        rows: [
          ["Slice", `Z = ${index} of 128`],
          ["Shape", `[${fmtInt(Nval)} × ${fmtInt(Kval)}]`],
          ["Format", `${fm.elem} + ${fm.scale} / ${fm.gs}${fm.globalScale ? " + FP32 global" : ""}`],
          ["Bytes", `${fmtInt(bytesPer)} B`],
          ["This visit", rSample.byExpert.has(index) ? `${rSample.byExpert.get(index)!.length} routes` : "not routed"],
        ],
        eq: EQ(fm, "none", tier === "stock"),
      };
    }

    if (field === "lit") {
      if (index >= 128 || !rSample.byExpert.has(index)) return null;
      const list = rSample.byExpert.get(index) ?? [];
      if (tier === "stock") {
        return {
          title: `${projName} · Expert #${index} (active · Stock SwitchMLP)`,
          rows: [
            ["Routes", list.map((r) => `row ${r.row}·k${r.rank}`).join(", ") || "—"],
            ["Execution", "Stock MLX _route + switch_mlp → mx.gather_qmm (no run_tile&lt;V≤4&gt; grouping)"],
            ["Expert reads", `${list.length} routed gather${list.length === 1 ? "" : "s"} via mx.gather_qmm (${fmtInt(bytesPer * Math.max(1, list.length))} B logical)`],
            ["Distinct expert", `${fmtInt(bytesPer)} B (${fm.label})`],
          ],
          eq: EQ(fm, "w", true),
          note: "Native Stock MLX calls _route + self.switch_mlp(x, indices) (language.py:542–565) without run_tile&lt;V≤4&gt; route sorting or cross-route register reuse.",
        };
      }
      const run = rSample.runs.find((r) => r.expert === index);
      const passes = run ? decomposePasses(run.count) : [];
      return {
        title: `${projName} · Expert #${index} (active)`,
        rows: [
          ["Routes", list.map((r) => `row ${r.row}·k${r.rank}`).join(", ") || "—"],
          ["Run", run ? `[${run.expert}, ${run.first}, ${run.count}]` : "—"],
          ["Passes (V≤4)", passes.length ? passes.map((v) => `run_tile&lt;V=${v}&gt;`).join(" + ") : "—"],
          ["Distinct / Logical", `${fmtInt(bytesPer)} B / ${fmtInt(bytesPer * Math.max(1, passes.length))} B`],
          ["Before (stock)", `${list.length} separate decodes`],
        ],
        eq: EQ(fm, "w"),
        note: "Template never pads up to an oversized V (inkling_kernels.py:198); count=5 uses V=4 + V=1.",
      };
    }

    if (field === "tokens") {
      if (ph === "down") {
        const order = reuse ? rSample.sorted : rSample.routes;
        if (index >= order.length) return null;
        const rt = order[index]!;
        return {
          title: `SwiGLU intermediate row ${index} (tok ${rt.row}·k${rt.rank} → #${rt.expert})`,
          rows: [
            ["Tensor", `${rm.effectiveAfter ? "HID" : "SwiGLU intermediate"} [${order.length}, 1,152] bf16`],
            [
              "Ordering",
              reuse
                ? `Sorted slot ${index} of ${order.length} (run group for #${rt.expert})`
                : `Route slot ${index} of ${order.length} (original t=${rt.idx})`,
            ],
            ["Bytes", "2,304 B per active intermediate row"],
            ["Route", `token row ${rt.row}, rank ${rt.rank} → expert #${rt.expert} (w = ${rt.w.toFixed(3)})`],
          ],
          eq: EQ(fm, "x", tier === "stock"),
        };
      }
      if (index >= R) return null;
      return {
        title: `Activation row ${index}`,
        rows: [
          ["Tensor", `x [${R}, 2,304] bf16`],
          ["Bytes", "4,608 B per token row"],
          ["Routes", rSample.routes.filter((x) => x.row === index).map((x) => `#${x.expert}`).join(" ") || "masked by D-Cut"],
        ],
        eq: EQ(fm, "x", tier === "stock"),
      };
    }

    if (field === "slots") {
      if (tier === "turbo") {
        const nSlots = rm.gridSlots;
        if (index >= nSlots) return null;
        const mine = rSample.runs.filter((_, u) => u % nSlots === index);
        return {
          title: `Logical grid slot z = ${index} of ${nSlots} (slots_cap = 32)`,
          rows: [
            ["Grid", `(1, ${Nval / 8}, ${nSlots}) × (32, 2, 1)`],
            ["Runs", mine.length ? mine.map((r) => `#${r.expert}×${r.count}`).join(", ") : "exits early"],
            ["Loop", `for (u = first; u &lt; count[0]; u += ${nSlots})`],
            ["Exp 03", `64-slot run grid ${EXP03.grid64.v} → 32-slot ${EXP03.after.v} ms (installed MLX ${EXP03.before.v} ms)`],
          ],
          eq: EQ(fm, "y"),
        };
      }
      if (tier === "fused") {
        if (index >= rSample.sorted.length) return null;
        const run = rSample.runs.find((r) => index >= r.first && index < r.first + r.count)!;
        const passes = decomposePasses(run.count).map((v) => `run_tile&lt;V=${v}&gt;`).join(" + ");
        if (index === run.first) {
          return {
            title: `Fused route slot z = ${index} (run leader · expert #${run.expert}×${run.count})`,
            rows: [
              ["Grid", `(1, ${Nval / 8}, ${rSample.sorted.length}) × (32, 2, 1)`],
              ["Role", `Run leader — executes run_tile&lt;V≤4&gt; (${passes}) for ${run.count} sorted routes`],
              ["Source", "inkling_kernels.py:201–239 (d[VPT] decoded once per pass)"],
            ],
            eq: EQ(fm, "y"),
          };
        }
        return {
          title: `Fused route slot z = ${index} (early exit · expert #${run.expert})`,
          rows: [
            ["Grid", `(1, ${Nval / 8}, ${rSample.sorted.length}) × (32, 2, 1)`],
            ["Role", `Early exit (eids[${index}-1] == eids[${index}]) — processed by leader z=${run.first}`],
            ["Source", "inkling_kernels.py:206"],
          ],
          eq: EQ(fm, "y"),
        };
      }
      if (index >= rSample.routes.length) return null;
      const rt = rSample.routes[index]!;
      const isRep = rSample.routes.some((x) => x.idx < rt.idx && x.expert === rt.expert);
      return {
        title: `Stock route ${index} (SwitchMLP, no run_tile&lt;V&gt;)`,
        rows: [
          ["Route", `row ${rt.row}, rank ${rt.rank} → expert #${rt.expert}`],
          ["Execution", "Stock MLX QuantizedSwitchLinear → mx.gather_qmm (no run_tile&lt;V≤4&gt; weight sharing)"],
          [
            "Ref micro-cost",
            isRep
              ? "~4.4 µs/route repeat (M4 Pro 1-proj up_proj ref, inkling_kernels.py:242–244)"
              : "~6.6 µs/route new (M4 Pro 1-proj up_proj ref, inkling_kernels.py:242–244)",
          ],
        ],
        eq: EQ(fm, "w", true),
      };
    }

    if (field === "marks") {
      const order = reuse ? rSample.sorted : rSample.routes;
      if (index >= order.length) return null;
      const rt = order[index]!;
      return {
        title: `Route t = ${rt.idx} → expert #${rt.expert}`,
        rows: [
          ["Row, rank", `${rt.row}, ${rt.rank}`],
          ["Weight", `${rt.w.toFixed(3)} (norm(σ(logits)) × 8.0)`],
          ["Sorted pos", `${rSample.sorted.indexOf(rt)}`],
        ],
      };
    }

    if (field === "tiles") {
      if (index >= Nval / 8) return null;
      return {
        title: `Expert #${focExp} · Tile Y = ${index}${tier === "stock" ? " (illustrative)" : ""}`,
        rows: [
          ["Rows", `${8 * index}–${8 * index + 7}`],
          ...(tier === "stock"
            ? ([["Execution", "Illustrative 8-row weight slice (Stock calls QuantizedSwitchLinear → mx.gather_qmm, not custom run_tile threadgroups)"]] as [string, string][])
            : ([
                ["SIMD groups", `SG 0 rows ${8 * index}–${8 * index + 3} · SG 1 rows ${8 * index + 4}–${8 * index + 7}`],
                ["Threadgroup", `(0, ${index}, slot) · 64 threads`],
              ] as [string, string][])),
          ["Bytes", `${fmtInt((8 * Kval * fm.bits) / 8 + (8 * Kval) / fm.gs)} B`],
          ["Format", fm.label],
        ],
        eq: EQ(fm, "y", tier === "stock"),
      };
    }

    if (field === "micro") {
      const r = Math.floor(index / 144);
      const gi = index % 144;
      if (r >= 8 || gi >= Kval / fm.gs) return null;
      const tileY = moeTileStateAt(planNow, tNow, fm).tileY;
      const k0 = gi * fm.gs;
      const slIdx = Math.floor(k0 / g.block);
      const lane0 = Math.floor((k0 % g.block) / g.vpt);
      const lanes = fm.gs / g.vpt;
      return {
        title: `Tile Y = ${tileY} · row ${r} · group ${gi}`,
        rows: [
          [
            "Output row",
            tier === "stock" ? `${8 * tileY + r} (illustrative row)` : `${8 * tileY + r} · SG ${r < 4 ? 0 : 1}`,
          ],
          [
            "K-block",
            tier === "stock"
              ? `${k0}..${k0 + fm.gs - 1} (weight group ${gi})`
              : `${k0}..${k0 + fm.gs - 1} · slice ${slIdx} of ${g.slices}`,
          ],
          tier === "stock"
            ? ["Layout", "Illustrative weight group (Stock calls QuantizedSwitchLinear → mx.gather_qmm, not run_tile VPT lanes)"]
            : ["Lanes", lanes >= 1 ? `${lane0}–${lane0 + lanes - 1} (VPT ${g.vpt})` : `${lane0} (part)`],
          ["Packing", fm.bits === 4 ? "FP4 E2M1 (2 nibbles/byte, 8/uint32)" : "FP8 E4M3 (1 byte/weight, 4/uint32)"],
          ["Bytes", `${(fm.gs * fm.bits) / 8} B + 1 B scale`],
        ],
        eq: EQ(fm, "w", tier === "stock"),
      };
    }

    if (field === "caps") {
      const r = Math.floor(index / 144);
      const gi = index % 144;
      if (r >= 8 || gi >= Kval / fm.gs) return null;
      return {
        title: `Group scale s · row ${r} · group ${gi}`,
        rows: [
          ["Data type", fm.scale],
          ["Covers", `${fm.gs} weights (K ${gi * fm.gs}..${gi * fm.gs + fm.gs - 1})`],
          tier === "stock"
            ? ["Layout", `${fm.gs} quantized weights per scale byte (illustrative; Stock uses mx.gather_qmm, not custom SSTEP lanes)`]
            : ["Shared by", `${Math.max(1, fm.gs / g.vpt)} lanes (SSTEP)`],
          ["Bytes", "1 B"],
        ],
        eq: EQ(fm, "s", tier === "stock"),
      };
    }

    if (field === "regs") {
      const V = Math.min(4, rSample.byExpert.get(focExp)?.length ?? 1);
      if (index >= 2 + V) return null;
      if (index === 0) {
        if (!fm.globalScale) return null;
        if (tier === "stock") {
          return {
            title: "Expert global scale (NVFP4 weight_scale_2, FP32)",
            rows: [
              ["Execution", "Stock MLX QuantizedSwitchLinear → mx.gather_qmm (native MLX scaled matmul)"],
              ["Format", "NVFP4 per-tensor weight_scale_2 folded into quantized matmul"],
            ],
            eq: EQ(fm, "g", true),
          };
        }
        return {
          title: "Expert global scale (FP32)",
          rows: [
            ["Kernel", "inv_scale_enc = g[expert] / 2,688"],
            ["Convention", "g[e] stores 2,688 × weight_scale_2; /2688 recovers scale"],
            ["Applied", "once per output, after non-FMA simd_sum"],
          ],
          eq: EQ(fm, "g"),
        };
      }
      if (index === 1) {
        if (tier === "stock") {
          return {
            title: "Stock MLX weight gather (no shared d[VPT])",
            rows: [
              ["Format", fm.label],
              ["Execution", "QuantizedSwitchLinear calls mx.gather_qmm(rhs_indices=indices) per projection"],
              ["Reuse", "Stock SwitchMLP does not fuse run_tile&lt;V≤4&gt; across sorted routes"],
            ],
            eq: EQ(fm, "w", true),
          };
        }
        const tierLabel = tier === "turbo" ? "Turbo" : "Fused";
        return {
          title: `${tierLabel} d[VPT]: decoded once, shared across V`,
          rows: [
            ["Format", fm.label],
            ["Per lane", `${g.vpt} values per slice, 4 output rows`],
            ["Reuse", `${tierLabel} run_tile&lt;V≤4&gt;: decoded once → broadcast to all v &lt; V`],
          ],
          eq: EQ(fm, "w"),
        };
      }
      if (tier === "stock") {
        return {
          title: `Stock route ${index - 2} activation slice (SwitchMLP)`,
          rows: [
            ["Execution", "Stock MLX QuantizedSwitchLinear → mx.gather_qmm(rhs_indices=indices) (no run_tile&lt;V≤4&gt; sharing)"],
            ["Weight path", "Each SwitchGLU projection (up/gate/down) runs mx.gather_qmm independently without shared d[VPT]"],
          ],
          eq: EQ(fm, "x", true),
        };
      }
      const tierLabel = tier === "turbo" ? "Turbo" : "Fused";
      return {
        title: `xt[${index - 2}][VPT]: route ${index - 2} activations`,
        rows: [
          ["Template", `${tierLabel} run_tile&lt;…, V = ${V}&gt;`],
          ["Accum", "p = sv * accum; result[v][r] = result[v][r] + p (non-FMA)"],
        ],
        eq: EQ(fm, "x"),
      };
    }

    return null;
  }

  function wire() {
    plates.describe = (e) => describeField("plates", e, st);
    lit.describe = (e) => describeField("lit", e, st);
    tokens.describe = (r) => describeField("tokens", r, st);
    slots.describe = (i) => describeField("slots", i, st);
    marks.describe = (j) => describeField("marks", j, st);
    tiles.describe = (y) => describeField("tiles", y, st);
    micro.describe = (i) => describeField("micro", i, st);
    caps.describe = (i) => describeField("caps", i, st);
    regs.describe = (i) => describeField("regs", i, st);
    toyX.describe = (i) => describeField("toyX", i, st);
    toyW.describe = (i) => describeField("toyW", i, st);
    toyS.describe = (i) => describeField("toyS", i, st);
    toyD.describe = (i) => describeField("toyD", i, st);
    toyY.describe = (i) => describeField("toyY", i, st);
  }

  return {
    id: "moe-cube",
    title: "Expert cube: route sorting and register reuse",
    tab: "Expert cube",
    options: [
      {
        key: "scale",
        label: "Mode",
        def: "full",
        values: [
          { v: "full", label: "128-expert tensor" },
          { v: "toy", label: "Toy 2×3 stepper" },
        ],
      },
      {
        key: "layer",
        label: "Layer",
        def: "3",
        values: [
          { v: "3", label: "3 · NVFP4", also: { pass: "1" } },
          { v: "21", label: "21 · L20–23 format", also: { pass: "1" } },
        ],
        match(s) {
          const l = parseLayer(s.opts["moe-cube.layer"]);
          return l === 3 ? "3" : l === 21 ? "21" : "";
        },
        activeNote(s, meta) {
          const l = parseLayer(s.opts["moe-cube.layer"]);
          if (l === 3 || l === 21) return null;
          const p = parsePass(s.opts["moe-cube.pass"], l);
          const v = visitFor(meta.plan(), l, s.opts["moe-cube.pass"]);
          const fm = layerFormat(l, meta.round().cfg);
          const passStr = l >= 6 && l <= 17 ? ` · pass ${p}` : " · pass 1";
          return `Active: L${l}${passStr} (visit ${v.visit + 1}/48 · ${fm.label})`;
        },
      },
    ],
    views: [
      {
        name: "Overview",
        pos: [17, 15.5, 58],
        target: [1.2, -1.6, 0],
        bounds: { min: [-12.5, -10.5, -7.5], max: [16.5, 10.5, 7.5] },
      },
      { name: "Expert stack", pos: [14, 15, 32], target: [-1, 2.2, 0] },
      { name: "Output tiles", pos: [26, 6, 21], target: [FOCUS_X, 0, 0] },
      { name: "K-slices", pos: [3, -2.5, 22], target: [-1.2, -8.0, 3.4] },
      { name: "Register reuse", pos: [14, -4, 17], target: [7.5, -8.2, 3.4] },
    ],
    window(plan, s) {
      const l = parseLayer(s.opts["moe-cube.layer"]);
      const v = visitFor(plan, l, s.opts["moe-cube.pass"]);
      // Start directly at tAttn (skip dead Attention pause) and keep end strictly < v.t1 so slider max stays inside this visit
      return [v.tAttn, inclusiveWindowEnd(v.tAttn, v.t1)];
    },
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-9.8);
      plates = c.field({ count: 129, name: "plates", edgeOpacity: 0.45 });
      lit = c.field({ count: 128, name: "lit", renderOrder: 3 });
      tokens = c.field({ count: 128, name: "tokens", opaque: true });
      slots = c.field({ count: 128, name: "slots", opaque: true });
      marks = c.field({ count: 128, name: "marks", opaque: true, edges: false });
      tiles = c.field({ count: 288, name: "tiles", edgeOpacity: 0.5 });
      micro = c.field({ count: 8 * 144, name: "micro", opaque: true, edgeOpacity: 0.5 });
      caps = c.field({ count: 8 * 144, name: "caps", opaque: true, edges: false });
      regs = c.field({ count: 6, name: "regs", opaque: true });
      toyX = c.field({ count: 6, name: "toyX", opaque: true, edgeOpacity: 0.65 });
      toyW = c.field({ count: 6, name: "toyW", opaque: true, edgeOpacity: 0.65 });
      toyD = c.field({ count: 6, name: "toyD", opaque: true, edgeOpacity: 0.65 });
      toyS = c.field({ count: 3, name: "toyS", opaque: true, edgeOpacity: 0.6 });
      toyY = c.field({ count: 4, name: "toyY", opaque: true, edgeOpacity: 0.65 });
      lines = c.lines(700);
      L.title = c.labels.add({ html: "", at: [0, 3, 0], cls: "t", priority: 10 });
      L.bank = c.labels.add({ html: "128 expert plates in unified memory", at: [0, 0, 0], cls: "m", priority: 3 });
      L.tokens = c.labels.add({ html: "", at: [0, 0, 0], priority: 8.2, align: "l" });
      L.slots = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, align: "l" });
      L.focus = c.labels.add({ html: "", at: [0, 0, 0], priority: 7.5, align: "r" });
      L.mag = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "r", noNudge: true });
      L.regs = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, accent: "teal" });
      L.xt = c.labels.add({ html: "", at: [0, 0, 0], priority: 6 });
      L.gscale = c.labels.add({ html: "g<sub>e</sub>/2,688 FP32", at: [0, 0, 0], priority: 5, accent: "ochre", cls: "m" });
      L.summary = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, align: "l" });
      L.toyX = c.labels.add({ html: "", at: [0, 0, 0], priority: 8 });
      L.toyW = c.labels.add({ html: "", at: [0, 0, 0], priority: 8 });
      L.toyS = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7, accent: "ochre" });
      L.toyD = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, accent: "teal" });
      L.toyY = c.labels.add({ html: "", at: [0, 0, 0], priority: 8 });
      L.toyStep = c.labels.add({ html: "", at: [0, 0, 0], priority: 9.5, noNudge: true });
      wire();
    },
    sync(s, ch) {
      st = s;
      const all = ch === null;
      const has = (k: Key) => all || ch!.has(k);
      const nextLayer = parseLayer(ctx.opt("layer"));
      const nextPass = parsePass(ctx.opt("pass"), nextLayer);
      const nextScale = parseScale(ctx.opt("scale"));
      const cfg = ctx.round().cfg;
      if (all || has("opts") || has("l2023") || has("R") || has("workload") || has("preset") || has("after") || has("explode") || has("dcut")) {
        layer = nextLayer;
        passNum = nextPass;
        scaleMode = nextScale;
        fmt = layerFormat(layer, cfg);
        ez = smooth(0, 0.4, s.explode);
        ey = smooth(0.3, 0.7, s.explode);
        ex = smooth(0.6, 1, s.explode);
        rebuildRouting();
        if (scaleMode === "toy") {
          layoutToy();
        } else {
          layoutCube();
          relabel();
        }
        lastStep = -1;
      }
    },
    frame(_dt, t) {
      const plan = ctx.plan();
      if (scaleMode === "toy") {
        const v = visitFor(plan, layer, st.opts["moe-cube.pass"]);
        const span = Math.max(1e-6, v.t1 - v.tAttn);
        const frac = clamp01((t - v.tAttn) / span);
        const sIdx = Math.min(5, Math.floor(frac * 6));
        const inStep = frac * 6 - sIdx;
        frameToy(sIdx, inStep);
        return;
      }
      const { visit } = stepAt(plan, t);
      if (!visit) return;
      const ts = moeTileStateAt(plan, t, fmt);
      setPhase(ts.phase);
      if (ts.step !== lastStep) lastStep = ts.step;
      highlight(ts.litTile, ts.litSlice);
      drawLines(ts.step, ts.progress);
    },
    phaseLabel(t, s, meta?: SceneMetaCtx) {
      if (parseScale(s.opts["moe-cube.scale"]) !== "toy") return null;
      const plan = ctx?.plan() ?? meta?.plan();
      const l = parseLayer(s.opts["moe-cube.layer"]);
      const rm = roundFor(s, meta);
      const fm = layerFormat(l, rm.cfg);
      const tr = pickToyRun(rm.routing.sample.runs);
      const toyWho = tr ? `Expert #${tr.expert}` : "illustrative pair";
      const specs = toyStepSpecs(toyAfter(s, meta), fm, toyWho, rm.effectiveTier === "stock");
      if (!plan) return specs[0]!.label;
      const v = visitFor(plan, l, s.opts["moe-cube.pass"]);
      const frac = clamp01((t - v.tAttn) / Math.max(1e-6, v.t1 - v.tAttn));
      const idx = Math.min(5, Math.floor(frac * 6));
      return specs[idx]!.label;
    },
    timeDisplay(t, s, meta?: SceneMetaCtx) {
      if (parseScale(s.opts["moe-cube.scale"]) !== "toy") return null;
      const plan = ctx?.plan() ?? meta?.plan();
      const l = parseLayer(s.opts["moe-cube.layer"]);
      if (!plan) return "Toy 2×3 · Step 1/6";
      const v = visitFor(plan, l, s.opts["moe-cube.pass"]);
      const frac = clamp01((t - v.tAttn) / Math.max(1e-6, v.t1 - v.tAttn));
      const idx = Math.min(5, Math.floor(frac * 6));
      return `Toy 2×3 · Step ${idx + 1}/6`;
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const rm = roundFor(s, meta);
      const lNum = parseLayer(s.opts["moe-cube.layer"]);
      const fm = layerFormat(lNum, rm.cfg);
      const isToyNow = parseScale(s.opts["moe-cube.scale"]) === "toy";
      if (isToyNow) {
        const isStockToy = rm.effectiveTier === "stock";
        let sIdx = toyStepIdx;
        if (plan) {
          const v = visitFor(plan, lNum, s.opts["moe-cube.pass"]);
          const frac = clamp01((t - v.tAttn) / Math.max(1e-6, v.t1 - v.tAttn));
          sIdx = Math.min(5, Math.floor(frac * 6));
        }
        const tr = pickToyRun(rm.routing.sample.runs);
        const toyWho = tr ? `Expert #${tr.expert}` : "illustrative pair";
        const spec = toyStepSpecs(toyAfter(s, meta), fm, toyWho, isStockToy)[sIdx]!;
        return {
          label: `Toy 2×3 · ${spec.label}`,
          html: EQ(fm, spec.hot, isStockToy),
        };
      }
      const phNow = moeProjectionAt(plan, t);
      const isStockEq = rm.effectiveTier === "stock";
      if (!plan) return { label: `${phNow}_proj · ${fm.label}`, html: EQ(fm, "none", isStockEq) };
      const { step } = stepAt(plan, t);
      const hot = step === 3 || step === 5 ? "w" : step === 2 ? "x" : step === 6 ? "y" : "none";
      return {
        label: `${phNow}_proj · ${fm.label}`,
        html: EQ(fm, hot, isStockEq),
      };
    },
    objects(s: State, meta?: SceneMetaCtx): SceneObjectRef[] {
      const rmNow = roundFor(s, meta);
      if (parseScale(s.opts["moe-cube.scale"]) === "toy") {
        const lNum = parseLayer(s.opts["moe-cube.layer"]);
        const fmToy = layerFormat(lNum, rmNow.cfg);
        const toyObjs: SceneObjectRef[] = [
          { label: fmToy.bits === 4 ? "W[0,1] (−2.0 FP4 nibble)" : "W[0,1] (−2.0 FP8 E4M3)", field: "toyW", index: 1 },
          { label: "Scale cap s₀ (0.50)", field: "toyS", index: 0 },
          { label: "Register d[0,1]", field: "toyD", index: 1 },
          { label: "Activation x₁[0]", field: "toyX", index: 3 },
          { label: "Output Y[0,0] (+1.75)", field: "toyY", index: 0 },
        ];
        if (fmToy.globalScale) {
          toyObjs.push({
            label: rmNow.effectiveTier === "stock" ? "Global scale weight_scale_2" : "Global scale g_e/2688",
            field: "toyS",
            index: 2,
          });
        }
        return toyObjs;
      }
      const rm = ctx?.round() ?? meta?.round() ?? rmNow;
      const fExp = rm ? focalExpert(rm.routing.sample.runs) : focus;
      const ph = moeProjectionAt(meta?.plan() ?? ctx?.plan(), meta ? meta.t() : ctx ? ctx.t() : 0);
      const tier = rm.effectiveTier;
      return [
        { label: `Focal Expert #${fExp} (${ph}_proj)`, field: "lit", index: fExp },
        { label: ph === "down" ? "Intermediate Row #0 (HID)" : "Activation Row #0 (x)", field: "tokens", index: 0 },
        {
          label: tier === "turbo" ? "Logical Slot #0" : tier === "fused" ? "Fused Route Slot #0" : "Stock Route #0",
          field: "slots",
          index: 0,
        },
        { label: tier === "stock" ? "Stock Weight Gather" : "d[VPT] Register Tile", field: "regs", index: 1 },
        {
          label: tier === "stock" ? "Weight Group K0 (illustrative)" : "Weight Group K0 (row 0)",
          field: "micro",
          index: 0,
        },
        {
          label: tier === "stock" ? "Weight Tile Y=12 (illustrative)" : "Tile Y=12 (rows 96–103)",
          field: "tiles",
          index: 12,
        },
        { label: tier === "stock" ? "Group Scale Cap (G0)" : "Scale Cap (SG0, G0)", field: "caps", index: 0 },
      ];
    },
    describeObject(field: string, index: number, s: State, meta: SceneMetaCtx) {
      return describeField(field, index, s, meta);
    },
    events(plan, s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const l = parseLayer(s.opts["moe-cube.layer"]);
      const v = visitFor(plan, l, s.opts["moe-cube.pass"]);
      if (parseScale(s.opts["moe-cube.scale"]) === "toy") {
        const span = Math.max(1e-6, v.t1 - v.tAttn);
        const fm = layerFormat(l, rm.cfg);
        const tr = pickToyRun(rm.routing.sample.runs);
        const toyWho = tr ? `Expert #${tr.expert}` : "illustrative pair";
        return toyStepSpecs(toyAfter(s, meta), fm, toyWho, rm.effectiveTier === "stock").map((sp, idx) => ({
          start: v.tAttn + span * (idx / 6),
          t: v.tAttn + span * (idx === 0 ? 0 : (idx + 0.15) / 6),
          label: sp.label,
        }));
      }
      const upSpan = v.tUpGate - v.tRoute;
      const dnSpan = v.tDown - v.tSwiglu;
      return [
        { start: v.tAttn, t: v.tAttn, label: `1 · ${rm.routerOp}` },
        { start: v.tRoute, t: v.tRoute + upSpan * 0.05, label: "2 · up_proj K-slice 0" },
        { start: v.tRoute + upSpan * 0.4, t: v.tRoute + upSpan * 0.45, label: "3 · up_proj K-slice mid" },
        { start: v.tUpGate, t: v.tUpGate + 0.002, label: "4 · SwiGLU" },
        { start: v.tSwiglu, t: v.tSwiglu + dnSpan * 0.1, label: "5 · down_proj (HID)" },
        { start: v.tDown, t: v.tDown + 0.002, label: "6 · combine" },
      ];
    },
    caption(s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const cfg = rm.cfg;
      const lNum = parseLayer(s.opts["moe-cube.layer"]);
      const pNum = parsePass(s.opts["moe-cube.pass"], lNum);
      const isToyNow = parseScale(s.opts["moe-cube.scale"]) === "toy";
      const f = layerFormat(lNum, cfg);
      const afterToy = toyAfter(s, meta);
      const activeR = rm.execRows;
      const u = rm.uniqueExperts;
      const U = rm.routing.sample.unique;
      const P = rm.routing.totalPasses;
      const pb = projBytes(f);
      const g = tileGeometry(f.bits, 2304, f.gs);
      const gd = tileGeometry(f.bits, 1152, f.gs);
      const passLabel = lNum >= 6 && lNum <= 17 ? ` · pass ${pNum}` : "";
      const routeOpName =
        rm.routerOp === "_route_ops"
          ? `<span class="hl">_route_ops</span> (R·128=${activeR * 128} > 1,024 fallback)`
          : `<span class="hl">${rm.routerOp}</span>`;
      const dcutNote =
        rm.draft.drafterInvoked && !rm.gpuRowSkip && rm.cfg.dcut !== "off"
          ? ` (all ${activeR}/${rm.activeWidth} rows executed — ${rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal"} has no GPU row_mask; tree retention is ${rm.activeTreeRows}/${rm.activeWidth})`
          : "";
      if (isToyNow) {
        const isStockToy = rm.effectiveTier === "stock";
        const toyContext =
          rm.activeWidth <= 1
            ? `Illustrative V=2 teaching example (independent of R=${rm.activeWidth} sample, where all runs have V=1). Step through 2 routed tokens (<span class="n">x₀, x₁</span>) sharing one <b>2×3</b> weight tile on Layer <b>${lNum}${passLabel}</b>.`
            : `Step through 2 routed tokens (<span class="n">x₀, x₁</span>) sharing one <b>2×3</b> weight tile of <b>${toyLabelFor(rm.routing.sample.runs)}</b> on Layer <b>${lNum}${passLabel}</b>.`;
        const scaleRuleText = f.globalScale
          ? isStockToy
            ? `Group scales <span class="n">s₀=0.50, s₁=0.25</span> (${f.scale}) and FP32 global scale <span class="n">weight_scale_2=1.0</span>. Stock MLX folds E4M3 group scales and <span class="n">weight_scale_2</span> inside QuantizedSwitchLinear → mx.gather_qmm; custom Turbo/Fused Metal avoids fused multiply-add so FP32 accumulation matches reference numerics.`
            : `Group scales <span class="n">s₀=0.50, s₁=0.25</span> (${f.scale}) and FP32 global scale (stored <span class="n">g_e=2,688</span>, effective <span class="n">g_e/2688=1.0</span>). The custom Metal inner loop avoids fused multiply-add so FP32 accumulation matches reference numerics.`
          : isStockToy
            ? `Group scales <span class="n">s₀=0.50, s₁=0.25</span> (${f.scale}); MXFP8 uses E8M0 power-of-two group scales only, with no global FP32 scale. Stock MLX folds these E8M0 group scales inside QuantizedSwitchLinear → mx.gather_qmm.`
            : `Group scales <span class="n">s₀=0.50, s₁=0.25</span> (${f.scale}); MXFP8 uses E8M0 power-of-two group scales only, with no global FP32 scale. The custom Metal inner loop applies E8M0 group scales directly and avoids fused multiply-add so FP32 accumulation matches reference numerics.`;
        return `<h2>1 · Toy 2×3 ${f.label} stepper</h2>
<p><b>Question:</b> What actually executes inside <span class="n">run_tile&lt;V=2&gt;</span>? ${toyContext}</p>
<table><tbody>
<tr><td>W[2×3] (${f.elem})</td><td class="r">w₀=[1.5, −2, 0.5] · w₁=[−1, 1.5, 1]</td><td class="s">toy</td></tr>
<tr><td>x₀ → dot → Y₀</td><td class="r">(+3.50, +0.25) → (+1.750, +0.0625)</td><td class="s">exact</td></tr>
<tr><td>x₁ → dot → Y₁</td><td class="r">(−0.50, +2.50) → (−0.250, +0.625)</td><td class="s">exact</td></tr>
<tr><td>Weight loads (V=2)</td><td class="r">${afterToy ? "1 shared dequant" : "2 stock per-route decodes (illustrative)"}</td><td class="s">${afterToy ? "Fused / After" : "Before"}</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> Because <b>d[r,k]</b> stays in SIMD registers across <span class="n">x₀</span> and <span class="n">x₁</span>, doubling routes sharing an expert adds zero extra weight bandwidth${afterToy ? "" : " (independent teaching comparison: Before shows a stock per-route baseline with 2 redundant loads, whereas the native fused Metal tier in inkling_kernels.py:195 already reuses decoded weights inside a run)"}.</p>
<details class="more"><summary>${isStockToy ? "Scale factors &amp; Stock vs Metal rule" : "Scale factors &amp; non-FMA kernel rule"}</summary>
<p class="m">${scaleRuleText}</p>
</details>`;
      }
      const tier = rm.effectiveTier;
      const questionBody =
        tier === "stock"
          ? `Layer <b>${lNum}${passLabel}</b> (${f.label}): ${activeR} executed rows × top-8 = <b>${activeR * 8}</b> routes${dcutNote}. Stock MLX ${routeOpName} + SwitchMLP processes <b>${activeR * 8}</b> routes across <b>${U}</b> distinct experts without <span class="n">run_tile&lt;V≤4&gt;</span> weight sharing (${activeR * 8 - U} repeat expert visits).`
          : tier === "fused"
            ? `Layer <b>${lNum}${passLabel}</b> (${f.label}): ${activeR} executed rows × top-8 = <b>${activeR * 8}</b> routes${dcutNote}. Fused Metal ${routeOpName} sorts routes into <b>${U}</b> runs across <b>${activeR * 8}</b> route-indexed Z-grid slots: <b>${U}</b> run leaders execute <b>${P}</b> <span class="n">run_tile&lt;V≤4&gt;</span> passes (each decoded slice feeds up to V=4 routes), while <b>${activeR * 8 - U}</b> non-leaders exit early (<span class="n">inkling_kernels.py:206</span>).`
            : `Layer <b>${lNum}${passLabel}</b> (${f.label}): ${activeR} executed rows × top-8 = <b>${activeR * 8}</b> routes${dcutNote}. Without sorting, shared experts re-decode per route; ${routeOpName} compacts them into <b>${U}</b> runs (<b>${P}</b> <span class="n">run_tile&lt;V≤4&gt;</span> passes across <b>${rm.gridSlots}</b> persistent grid slots) so each decoded slice feeds up to V=4 routes.`;
      const takeawayBody =
        tier === "stock"
          ? `Without sorting into <span class="n">run_tile&lt;V≤4&gt;</span> runs, Stock SwitchMLP re-reads expert weights per route across ${activeR * 8} routes (${U} distinct experts).`
          : tier === "fused"
            ? `Fused Metal sorts ${activeR * 8} routes into ${U} runs (${P} <span class="n">run_tile&lt;V≤4&gt;</span> passes) where ${U} leaders share d[VPT] across up to V=4 routes and ${activeR * 8 - U} non-leading slots exit early.`
            : `Grouping ${activeR * 8} routes into ${U} runs lets each weight fetch feed up to V=4 tokens at ~0 µs marginal bandwidth cost across ${rm.gridSlots} persistent grid slots.`;
      return `<h2>1 · Expert cube</h2>
<p><b>Question:</b> Why does sorting routes cut memory traffic? ${questionBody}</p>
<table><tbody>
<tr><td>Routes (exec ${activeR}×8)</td><td class="r">${activeR * 8}</td><td class="s">derived</td></tr>
<tr><td>Distinct · Passes</td><td class="r">${U} · ${tier === "stock" ? "no run_tile" : P}</td><td class="s">sample</td></tr>
<tr><td>Distinct (${WORKLOADS[s.workload].label.toLowerCase()})</td><td class="r">${u.v.toFixed(2)}</td><td class="s">${u.kind}</td></tr>
<tr><td>Distinct vs logical read</td><td class="r">${((U * pb) / 1e6).toFixed(1)} / ${(((tier === "stock" ? activeR * 8 : P) * pb) / 1e6).toFixed(1)} MB</td><td class="s">derived</td></tr>
<tr><td>64 → 32 grid slots</td><td class="r">${EXP03.grid64.v} → ${EXP03.after.v} ms</td><td class="s">Exp 03</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> ${takeawayBody}</p>
<details class="more"><summary>K-slice tiles &amp; M4 Pro micro-timings</summary>
<p class="m">${tier === "stock" ? "Stock calls QuantizedSwitchLinear → mx.gather_qmm(rhs_indices=indices) per projection; custom Metal kernel K-slice geometry for this layer: " : ""}up/gate K=2,304: VPT ${g.vpt}, BLOCK ${g.block}, ${g.slices} slices · down K=1,152: VPT ${gd.vpt}, BLOCK ${gd.block}${
        gd.tail ? ", last slice half used" : ""
      }. M4 Pro comment: new/repeat per-route 6.6 / 4.4 µs; inside run (V≤4) ~0 µs; 8 quads 160 → 79 µs.</p>
</details>`;
    },
  };
}
