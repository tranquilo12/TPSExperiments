import * as THREE from "three";
import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { type Key, type State, config } from "../core/state";
import type { Role } from "../core/theme";
import {
  DISPATCH_COUNTS,
  EXP05,
  MEGA_DISPATCHES,
  NVFP4,
  SCRATCH,
  fmtInt,
  projBytes,
  scratchLayout,
  type DispatchId,
  type ScratchSubId,
} from "../data/facts";
import { PRESETS } from "../data/presets";
import { COMBINE_SCONV_EQ, NON_TURBO_COMBINE_EQ, buildRoundModel } from "../data/roundModel";
import { inclusiveWindowEnd, stepAt } from "../data/telemetry";
import { smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

// Scene 2 — MegaMoESConvOp v3: one pre-allocated L2/SLC scratch block, carved into 256-byte-aligned
// sub-slabs, 6 dispatches in 5 barrier-separated steps, plus the Exp 05 shared-x counter-example.

const SLAB_Y = -2.6;
const SLAB_H = 0.9;
const SLAB_D = 2.0;
const X0 = -8.0;
const HW = 3.4;
const BREAK = 0.5;
const DW = 12.2;
const DATA_BYTES = SCRATCH.TOTAL - SCRATCH.DATA;
const HEADER_SCALE = HW / 4096 / (DW / DATA_BYTES);

const SUB_IDS: ScratchSubId[] = ["EIDS", "SRC", "ORDER", "WTS", "RUNS", "COUNT", "UP", "GATE", "HID", "DOWN"];
const SUB_TEXT: Record<ScratchSubId, string> = {
  EIDS: "expert id per sorted route (int32; bound at buf 4)",
  SRC: "source row per sorted route (int32)",
  ORDER: "original route slot per sorted route (int32)",
  WTS: "route weight = norm(σ(logits)) × 8.0 (fp32), 0 if masked",
  RUNS: "run descriptors [expert, first, count] (uint32 × 3)",
  COUNT: "count[0] = unique experts, count[1] = active routes",
  UP: "up_proj output, routes × 1,152 bf16",
  GATE: "gate_proj output, routes × 1,152 bf16",
  HID: "softcapped SwiGLU output, routes × 1,152 bf16",
  DOWN: "down_proj output, routes × 2,304 bf16",
};

const COL_X = [-6.6, -3.0, 0.5, 3.8, 7.2];
const BARRIER_X = [-5.0, -1.4, 2.15, 5.5, 8.6];
const STOCK_N = 22;
const INS_IDX: Record<string, number> = { logits: 0, mask: 1, x: 2, w: 3, res: 4 };

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vD = new THREE.Vector3();
const _subPos = { x: 0, w: 0 };

function exp05Share(R: number) {
  const xb = R * 4608;
  const wb = 2 * projBytes(NVFP4);
  const pctStr = ((100 * xb) / wb).toFixed(1);
  return { xb, wb, pctStr };
}

const STEP_EQ = (stepIdx: number): { label: string; html: string } => {
  switch (stepIdx) {
    case 0:
      return { label: "Step 1/5 · turbo_route", html: `<b class="hot">top8(σ+b) → norm(σ)·8</b> → RUNS[e, first, count]` };
    case 1:
      return { label: "Step 2/5 · up ∥ gate", html: `<b class="hot">U = W<sup>up</sup><sub>e</sub>·x</b> ∥ <b class="hot">G = W<sup>gate</sup><sub>e</sub>·x</b> (disjoint)` };
    case 2:
      return { label: "Step 3/5 · SwiGLU", html: `HID = <b class="hot">(4·tanh(G/4)·σ(G)) · (25·tanh(U/25))</b>` };
    case 3:
      return { label: "Step 4/5 · down_proj", html: `DOWN = <b class="hot">W<sup>down</sup><sub>e</sub>·HID</b> (288 Y-tiles)` };
    case 4:
      return { label: "Step 5/5 · combine+sconv", html: `out[0]: <b class="hot">${COMBINE_SCONV_EQ.inlineHtml}</b>` };
    default:
      return { label: "MegaMoESConvOp v3", html: `route → up ∥ gate → SwiGLU(4, 25) → down → combine+sconv<sub>4</sub>` };
  }
};

const EQ = (hot: DispatchId | "none") => {
  const H = (k: DispatchId, s: string) => (hot === k ? `<b class="hot">${s}</b>` : s);
  if (hot === "combine") return `out[0]: <b class="hot">${COMBINE_SCONV_EQ.inlineHtml}</b>`;
  return `u<sub>t</sub>=BF16(Σw<sub>e</sub>·${H("down", "D<sub>e</sub>")}[${H(
    "swiglu",
    "((4·tanh(G/4)·σ(G))·tanh(U/25))·25",
  )}]); h'<sub>t</sub>=BF16(r<sub>t</sub>+BF16((u<sub>t</sub>+Σc<sub>j</sub>u<sub>p(t,j)</sub>)/√5)) [masked: BF16(r<sub>t</sub>)] · ${H(
    "up",
    "U=W<sup>up</sup><sub>e</sub>x",
  )}, ${H("gate", "G=W<sup>gate</sup><sub>e</sub>x")}, ${H("route", "top8(σ+b)→norm(σ)·8")}`;
};

export function scratchScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let outline: BoxField; // 0 header, 1 data, 2 unused remainder
  let subs: BoxField; // 10 sub-slabs
  let disp: BoxField; // 6 v3 dispatches or 22 stock ones
  let tiles: BoxField; // 144 up + 144 gate + 288 down Y-tiles (sampled cleanly)
  let barr: BoxField; // 5 barrier planes
  let temps: BoxField; // 22 MLX temporaries (stock)
  let ins: BoxField; // 0 logits, 1 mask, 2 x, 3 weights, 4 residual, 5 out[0] hidden, 6 out[1] conv_win
  let x05: BoxField; // Exp 05 pieces
  let pulses: BoxField; // animated data packets along active read/write paths
  let lines: LineBatch;
  const L = {} as {
    title: Label;
    block: Label;
    header: Label;
    unused: Label;
    temps: Label;
    w: Label;
    inLogits: Label;
    inMask: Label;
    inX: Label;
    inRes: Label;
    out0: Label;
    out1: Label;
    steps: [Label, Label, Label, Label, Label];
    e1: Label;
    e2: Label;
    e3: Label;
    e3a: Label;
    e3b: Label;
    e3c: Label;
    eTicks: Label[];
  };
  const LS: Label[] = [];
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let mode: "v3" | "stock" | "exp05" = "v3";
  let lastMode: "v3" | "stock" | "exp05" = "v3";
  let activeStep = -1;
  let litTile = -1;

  const rows = () => (PRESETS[st.preset].drafter ? st.R : 1);
  const lay = () => scratchLayout(rows());
  const dispY = () => 1.4 + ey * 1.5;
  const inY = () => dispY() + 2.9;

  function subRange(id: ScratchSubId): [number, number] {
    const l = lay();
    switch (id) {
      case "EIDS":
        return [SCRATCH.EIDS, 512];
      case "SRC":
        return [SCRATCH.SRC, 512];
      case "ORDER":
        return [SCRATCH.ORDER, 512];
      case "WTS":
        return [SCRATCH.WTS, 512];
      case "RUNS":
        return [SCRATCH.RUNS, 1536];
      case "COUNT":
        return [SCRATCH.COUNT, 512];
      case "UP":
        return [l.up, l.blk];
      case "GATE":
        return [l.gate, l.blk];
      case "HID":
        return [l.hid, l.blk];
      case "DOWN":
        return [l.down, l.downBytes];
    }
  }

  function bx(b: number) {
    if (b <= SCRATCH.DATA) return X0 + (b / SCRATCH.DATA) * HW;
    return X0 + HW + BREAK + ((b - SCRATCH.DATA) / DATA_BYTES) * DW;
  }
  const gap = (i: number) => (i - 4.5) * ex * 0.32;

  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  const stockDispatches = () => ctx.round().dispatchCount;

  function subCenter(id: ScratchSubId, out = _subPos) {
    const i = SUB_IDS.indexOf(id);
    const [o, n] = subRange(id);
    const x0 = bx(o) + gap(i);
    const x1 = bx(o + n) + gap(i);
    out.x = (x0 + x1) / 2;
    out.w = x1 - x0;
    return out;
  }

  function layout() {
    const l = lay();
    const v3 = mode === "v3";
    // Hide the unrelated scratch slab completely during Exp 05!
    const scratchOn = mode === "v3";

    const oa = 1 - ex;
    if (scratchOn) {
      outline.set(0, X0 + HW / 2 + gap(2.5), SLAB_Y, 0, HW + 0.08, SLAB_H + 0.12, SLAB_D + 0.12);
      outline.alpha(0, 0.05 * oa);
      outline.paint(0, "slab", "ink", 0.5 * oa);
      const dx0 = bx(SCRATCH.DATA);
      const dx1 = bx(SCRATCH.TOTAL);
      outline.set(1, (dx0 + dx1) / 2 + gap(7.5), SLAB_Y, 0, dx1 - dx0 + 0.08, SLAB_H + 0.12, SLAB_D + 0.12);
      outline.alpha(1, 0.05 * oa);
      outline.paint(1, "slab", "ink", 0.5 * oa);
      const ux0 = bx(l.end) + gap(9);
      const ux1 = bx(SCRATCH.TOTAL) + gap(9);
      if (ux1 - ux0 > 0.02) {
        outline.set(2, (ux0 + ux1) / 2, SLAB_Y, 0, ux1 - ux0, SLAB_H, SLAB_D);
        outline.alpha(2, 0.12);
        outline.paint(2, "slab", "hair", 0.8);
      } else outline.hide(2);
    } else {
      for (let i = 0; i < 3; i++) outline.hide(i);
    }

    SUB_IDS.forEach((id, i) => {
      const c = subCenter(id);
      if (scratchOn) {
        subs.set(i, c.x, SLAB_Y, 0, Math.max(0.04, c.w - 0.02), SLAB_H, SLAB_D);
        subs.alpha(i, 0.45);
        subs.paint(i, "ochre", "ochre", 0.9);
      } else {
        subs.hide(i);
      }
      const lb = LS[i]!;
      lb.setHtml(id);
      const top = i % 2 === 0;
      const yAnchor = SLAB_Y + (top ? SLAB_H / 2 : -SLAB_H / 2);
      const tier = i < 6 ? Math.floor(i / 2) : 0;
      const dxLead = i === 1 ? -1.05 : i === 3 ? -0.15 : i === 5 ? 0.85 : 0;
      const dyLead = top ? (i < 6 ? 0.65 : 0.72) + tier * 0.45 : i === 3 ? -1.15 : -0.72;
      lb.setAt([c.x, yAnchor, SLAB_D / 2], [dxLead, dyLead, 0.2]);
      lb.show(scratchOn);
    });

    const dy = dispY();
    const nDisp = mode === "stock" ? stockDispatches() : 0;
    for (let i = 0; i < STOCK_N; i++) {
      if (mode === "stock" && i < nDisp) {
        const x = nDisp > 1 ? -7.8 + i * (15.6 / (nDisp - 1)) : 0;
        disp.set(i, x, dy, 0, 0.46, 0.46, 0.46);
        disp.alpha(i, 0.35);
        disp.paint(i, "slab", "ink", 0.8);
      } else if (v3 && i < MEGA_DISPATCHES.length) {
        const d = MEGA_DISPATCHES[i]!;
        const x = COL_X[d.col]!;
        const z = d.id === "up" ? -(0.62 + ez * 1.0) : d.id === "gate" ? 0.62 + ez * 1.0 : 0;
        const [w, h, dd] =
          d.id === "route"
            ? [0.9, 0.9, 0.9]
            : d.id === "swiglu"
              ? [1.3, 0.7, 1.0]
              : d.id === "combine"
                ? [1.6, 0.8, 1.2]
                : d.id === "down"
                  ? [1.9, 2.4, 1.0]
                  : [1.9, 1.5, 1.0];
        disp.set(i, x, dy + (h - 0.9) / 2, z, w, h, dd);
        disp.alpha(i, 0.14);
        disp.paint(i, "slab", "ink", 0.9);
      } else disp.hide(i);
    }

    const tileOn = v3;
    for (let k = 0; k < 576; k++) {
      if (!tileOn) {
        tiles.hide(k);
        continue;
      }
      const which = k < 144 ? 1 : k < 288 ? 2 : 4;
      const j = k < 144 ? k : k < 288 ? k - 144 : k - 288;
      const n = which === 4 ? 288 : 144;
      const d = MEGA_DISPATCHES[which]!;
      const h = d.id === "down" ? 2.4 : 1.5;
      const z = d.id === "up" ? -(0.62 + ez * 1.0) : d.id === "gate" ? 0.62 + ez * 1.0 : 0;
      const yc = dy + (h - 0.9) / 2;
      const th = h / n;
      const y = yc - h / 2 + (j + 0.5) * th;
      tiles.set(k, COL_X[d.col]!, y, z, 1.7, th * 0.62, 0.72);
      tiles.alpha(k, j % 12 === 0 ? 0.2 : 0.015);
      tiles.paint(k, "slab", "hair", 0);
    }
    litTile = -1;

    for (let b = 0; b < 5; b++) {
      if (v3) {
        barr.set(b, BARRIER_X[b]!, dy + 0.35, 0, 0.04, 3.0, 3.6 + ez * 2);
        barr.alpha(b, 0.14);
        barr.paint(b, "ink", "ink", 0.75);
      } else barr.hide(b);
    }

    for (let i = 0; i < STOCK_N; i++) {
      if (mode === "stock" && i < nDisp) {
        const x = nDisp > 1 ? -7.8 + i * (15.6 / (nDisp - 1)) : 0;
        const yy = SLAB_Y - 0.2 + ((i * 7) % 5) * 0.32 - 0.5;
        const zz = (((i * 11) % 7) - 3) * 0.45;
        temps.set(i, x, yy, zz, 0.44, 0.22, 0.44);
        temps.alpha(i, 1);
        temps.paint(i, "crimson", "ink", 0.6);
      } else temps.hide(i);
    }

    const iy = inY();
    const insPos: [number, number, number, number, number, number][] = [
      [-7.4, iy, 0, 0.8, 0.3, 0.6], // 0 logits
      [-6.0, iy, 0, 0.45, 0.18, 0.3], // 1 row_mask
      [-4.2, iy, 0, 1.4, 0.3, 0.3], // 2 x
      [0.4, iy, 0, 6.4, 0.4, 1.2], // 3 expert weights
      [6.4, iy, 0, 1.4, 0.3, 0.3], // 4 residual
      [9.4, dy + 0.35, 0, 1.0, 0.32, 0.32], // 5 out[0] hidden
      [9.4, dy - 0.38, 0, 1.0, 0.28, 0.32], // 6 out[1] conv_win [1,3+R,2304] fp32
    ];
    insPos.forEach((p, i) => {
      if (!v3) {
        ins.hide(i);
        return;
      }
      ins.set(i, ...p);
      ins.alpha(i, i === 3 ? 0.1 : i === 6 ? 0.65 : 0.45);
      ins.paint(i, i === 6 ? "ochre" : "slab", "ink", 0.75);
    });

    layoutExp05();
    relabel();
    activeStep = -2;
  }

  // Exp 05: cleaner side-by-side spatial architecture + consistent full-verifier AC % bar chart
  function layoutExp05() {
    const on = mode === "exp05";
    const R = rows();
    const xBytes = R * 2304 * 2;
    const dy = dispY() - 0.2;
    const BX = 2.8 / projBytes(NVFP4);
    const Hh = 2.4;
    const D = 1.5;
    const xw = Math.max(0.03, xBytes * BX);
    const g = 0.2 + ez * 0.45;
    const x0 = -7.8;
    const set = (i: number, v: [number, number, number, number, number, number], a: number, role: Role, edge: Role, ek = 1) => {
      if (!on) return x05.hide(i);
      x05.set(i, ...v);
      x05.alpha(i, a);
      x05.paint(i, role, edge, ek);
    };

    // Left zone: byte proportionality (x sliver vs 2 × 1.49 MB weight slabs)
    set(2, [x0 + xw / 2, dy, 0, xw, Hh, D], 1, "teal", "teal");
    set(0, [x0 + xw + g + 1.4, dy, 0, 2.8, Hh, D], 0.26, "slab", "ink");
    set(1, [x0 + xw + 2 * g + 4.2, dy, 0, 2.8, Hh, D], 0.26, "slab", "ink");

    // Middle zone: register state hypothesis
    set(3, [0.4, dy - 0.55, 0, 0.7, 0.7, 0.7], 1, "inkSoft", "hair", 0.6);
    set(4, [1.3, dy - 0.55, 0, 0.7, 0.7, 0.7], 1, "inkSoft", "hair", 0.6);
    set(5, [0.4, dy + 0.8 + ey * 0.25, 0, 0.7, 1.4, 0.7], 0.18, "crimson", "crimson", 0.9);
    set(6, [1.3, dy + 0.8 + ey * 0.25, 0, 0.7, 1.4, 0.7], 0.18, "crimson", "crimson", 0.9);

    // Right zone: consistent full-verifier AC % slower range chart (-2% to +16%, 0.22 unit per %)
    const y0 = dy - 1.3;
    const u = 0.22;
    const bar = (i: number, x: number, lo: number, hi: number, role: Role) =>
      set(i, [x, y0 + ((lo + hi) / 2) * u, 0, 0.65, Math.max(0.08, (hi - lo) * u), 0.55], 0.92, role, "ink", 0.75);
    bar(7, 3.8, EXP05.sharedRange[0], EXP05.sharedRange[1], "crimson");
    bar(8, 5.4, EXP05.splitSimdRange[0], EXP05.splitSimdRange[1], "crimson");
    bar(9, 7.0, EXP05.joinedFullRange[0], EXP05.joinedFullRange[1], "inkSoft");

    const zones: GeoZone[] = on
      ? [
          { min: [-7.9, dy - 0.8, -0.8], max: [0.0, dy + 0.8, 0.8], padPx: 2 },
          { min: [3.4, y0, -0.4], max: [7.4, y0 + 16 * u, 0.4], padPx: 2 },
        ]
      : mode === "stock"
        ? [
            { min: [-8.0, dy - 0.35, -0.35], max: [8.0, dy + 0.35, 0.35], padPx: 2 },
            { min: [-8.0, SLAB_Y - 0.35, -0.35], max: [8.0, SLAB_Y + 0.35, 0.35], padPx: 2 },
          ]
        : [
            { min: [X0 - 0.1, SLAB_Y - SLAB_H / 2, -SLAB_D / 2], max: [bx(SCRATCH.TOTAL) + gap(9) + 0.1, SLAB_Y + SLAB_H / 2, SLAB_D / 2], padPx: 2 },
            { min: [COL_X[0]! - 0.8, dy - 0.65, -0.6], max: [COL_X[4]! + 0.8, dy + 1.15, 0.6], padPx: 2 },
          ];
    ctx.labels.setGeoZones(zones);
  }

  function relabel() {
    const l = lay();
    const R = rows();
    const dy = dispY();
    const v3 = mode === "v3";
    const rm = ctx.round();
    const titlePrefix = rm.effectiveTier === "fused" ? "Fused Metal MoE" : "Stock MLX MoE";
    const dispText =
      rm.dispatchCountExact !== null
        ? `${rm.dispatchCountExact} launches/visit`
        : "unmeasured launches/visit (7 + _route_ops)";
    L.title.setHtml(
      mode === "stock"
        ? rm.effectiveTier === "fused" && R === 1
          ? `<b>Fused Metal MoE (R=1)</b> · 8 launches/visit (down from 16 Stock) → MLX temporaries`
          : `<b>${titlePrefix}</b> · ${dispText} → MLX temporaries`
        : `<b>MegaMoESConvOp v3</b> · 1 MLX primitive · 6 dispatches · 5 barrier-separated steps`,
    );
    L.title.setAt([0.5, inY() + 1.15, 0], [0, 0.65, 0]);
    L.title.show(mode !== "exp05");

    L.block.setHtml(
      `Scratch extent · <span class="n">${fmtInt(SCRATCH.TOTAL)}</span> B static · R = ${R} uses <span class="n">${fmtInt(l.end)}</span> B (${(l.end / 1024).toFixed(0)} KiB)`,
    );
    L.block.setAt([bx(SCRATCH.DATA) + 6.2, SLAB_Y - SLAB_H / 2 - 0.15, SLAB_D / 2], [0, -1.65, 0.5]);
    L.block.show(v3);

    L.header.setHtml(`4,096 B header ×${Math.round(HEADER_SCALE)} scale`);
    L.header.setAt([X0 + HW / 2 + gap(2.5), SLAB_Y + SLAB_H / 2 + 0.55, 0], [-0.4, 0.9, 0]);
    L.header.show(v3);

    L.unused.setHtml(`unused at R = ${R} · comment "${SCRATCH.commentLabel}"`);
    const ux = (bx(l.end) + bx(SCRATCH.TOTAL)) / 2 + gap(9);
    L.unused.setAt([ux, SLAB_Y + SLAB_H / 2, 0], [0.6, 0.85, 0]);
    L.unused.show(v3 && l.end < SCRATCH.TOTAL - 4096);

    L.w.setAt([0.4, inY() + 0.25, 0], [0, 0.55, 0]);
    L.w.show(v3);
    L.inLogits.setAt([-7.6, inY() + 0.18, 0], [-0.5, 0.65, 0]);
    L.inLogits.show(v3);
    L.inMask.setAt([-6.0, inY() + 0.12, 0], [0.15, 0.55, 0]);
    L.inMask.show(v3);
    L.inX.setAt([-4.2, inY() + 0.18, 0], [0.2, 0.45, 0]);
    L.inX.show(v3);
    L.inRes.setAt([6.4, inY() + 0.18, 0], [0, 0.55, 0]);
    L.inRes.show(v3);
    L.out0.setAt([8.95, dy + 0.55, 0], [0.05, 0.65, 0]);
    L.out0.show(v3);
    L.out1.setAt([8.95, dy - 0.55, 0], [0.05, -0.65, 0]);
    L.out1.show(v3);

    L.temps.setHtml("Separate intermediate buffers (conceptual DRAM spill; unmeasured)");
    L.temps.setAt([0, SLAB_Y - 1.2, 0], [0, -0.9, 0]);
    L.temps.show(mode === "stock");

    const names = ["turbo_route", "up ∥ gate · no barrier", "softcapped SwiGLU", "down_proj · 288 tiles", "combine + sconv + res"];
    names.forEach((n, i) => {
      const lb = L.steps[i]!;
      lb.setHtml(n);
      const top = dy + (i === 3 ? 1.25 : i === 1 ? 0.8 : 0.48) + 0.22;
      lb.setAt([COL_X[i]!, top, 0], [0, 0.45, 0]);
      lb.show(v3);
    });

    // Exp 05 labels — clearly positioned without overlaps
    const xb = R * 2304 * 2;
    const wb = 2 * projBytes(NVFP4);
    const edy = dispY() - 0.2;
    const y0 = edy - 1.3;
    const u = 0.22;
    L.e1.setHtml(
      `x <span class="n">[${R} × 2,304]</span> = ${fmtInt(xb)} B vs up+gate = ${fmtInt(wb)} B (<b>${((100 * xb) / wb).toFixed(1)}%</b>)`,
    );
    L.e1.setAt([-5.0, edy + 1.3, 0], [0, 0.75, 0]);
    L.e1.show(mode === "exp05");

    L.e2.setHtml(`hypothesis: 2× live registers → lower occupancy<br><span class="m">(trace timed out)</span>`);
    L.e2.setAt([0.2, edy + 1.55 + ey * 0.25, 0], [0, 0.9, 0]);
    L.e2.show(mode === "exp05");

    L.e3.setHtml(`Full-verifier AC % vs control`);
    L.e3.setAt([5.8, y0 + 18.6 * u, 0], null);
    L.e3.show(mode === "exp05");
    L.e3a.setHtml(`Shared x<br><span class="n">+8.1..+14.8%</span>`);
    L.e3a.setAt([3.8, y0 - 0.55, 0], [0, -0.45, 0]);
    L.e3a.show(mode === "exp05");
    L.e3b.setHtml(`Split SIMD<br><span class="n">+3.9..+8.8%</span>`);
    L.e3b.setAt([5.4, y0 - 0.55, 0], [0, -1.45, 0]);
    L.e3b.show(mode === "exp05");
    L.e3c.setHtml(`Joined<br><span class="n">−0.3..+2.0%</span>`);
    L.e3c.setAt([7.0, y0 - 0.55, 0], [0, -0.45, 0]);
    L.e3c.show(mode === "exp05");
    [0, 5, 10, 15].forEach((pct, idx) => {
      const lb = L.eTicks[idx]!;
      lb.setAt([3.0, y0 + pct * u, 0.35], null);
      lb.show(mode === "exp05");
    });
  }

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(s, meta);
    const R = rm.activeWidth;
    const l = scratchLayout(R);
    const variant = meta ? meta.opt("scratch", "variant", "v3") : s.opts["scratch.variant"] ?? "v3";
    const mNow: "v3" | "stock" | "exp05" = !rm.effectiveAfter ? "stock" : variant === "exp05" ? "exp05" : "v3";

    if (field === "outline") {
      if (mNow !== "v3" || index >= 3) return null;
      if (index === 2) {
        return {
          title: "Scratch · unused remainder",
          rows: [
            ["Range", `${fmtInt(l.end)} … ${fmtInt(SCRATCH.TOTAL - 1)}`],
            ["Bytes", `${fmtInt(SCRATCH.TOTAL - l.end)} B`],
            ["Why", "TOTAL is sized for R = 16 (128 routes)"],
          ],
        };
      }
      return {
        title: "shared_scratch_buffer",
        rows: [
          ["Static allocation", `${fmtInt(SCRATCH.TOTAL)} B (one buffer)`],
          ["Extent at R = " + R, `${fmtInt(l.end)} B`],
          ["Header", "0 … 4,095: EIDS SRC ORDER WTS RUNS COUNT"],
          ["Data", "4,096 …: UP GATE HID DOWN sized to 8R routes"],
        ],
        note: 'File header mentions "2-slot ping-pong"; implementation allocates one buffer (cache residency unmeasured).',
      };
    }

    if (field === "subs") {
      if (mNow !== "v3" || index >= SUB_IDS.length) return null;
      const id = SUB_IDS[index]!;
      const [o, n] = (() => {
        switch (id) {
          case "EIDS": return [SCRATCH.EIDS, 512];
          case "SRC": return [SCRATCH.SRC, 512];
          case "ORDER": return [SCRATCH.ORDER, 512];
          case "WTS": return [SCRATCH.WTS, 512];
          case "RUNS": return [SCRATCH.RUNS, 1536];
          case "COUNT": return [SCRATCH.COUNT, 512];
          case "UP": return [l.up, l.blk];
          case "GATE": return [l.gate, l.blk];
          case "HID": return [l.hid, l.blk];
          case "DOWN": return [l.down, l.downBytes];
        }
      })();
      const writer = MEGA_DISPATCHES.filter((d) => d.writes.includes(id)).map((d) => d.id);
      const readers = MEGA_DISPATCHES.filter((d) => d.reads.includes(id)).map((d) => d.id);
      const rMax = l.routes;
      const rAct = rm.execRoutes;
      const used =
        id === "EIDS" || id === "SRC" || id === "ORDER" || id === "WTS"
          ? { active: rAct * 4, reserved: rMax * 4 }
          : id === "RUNS"
            ? { active: rm.routing.sample.unique * 12, reserved: rMax * 12 }
            : id === "COUNT"
              ? { active: 8, reserved: 8 }
              : id === "DOWN"
                ? { active: rAct * 2304 * 2, reserved: rMax * 2304 * 2 }
                : { active: rAct * 1152 * 2, reserved: rMax * 1152 * 2 };
      return {
        title: `Scratch · ${id}`,
        rows: [
          ["Offset", `${fmtInt(o)} … ${fmtInt(o + n - 1)}`],
          ["Reserved", `${fmtInt(n)} B (256-byte aligned)`],
          [`Active / Max (R=${R})`, `${fmtInt(used.active)} B / ${fmtInt(used.reserved)} B`],
          ["Holds", SUB_TEXT[id]],
          ["Written by", writer.join(", ") || "—"],
          ["Read by", readers.join(", ") || "—"],
        ],
        eq: EQ(writer[0] ?? "none"),
        note: "Offsets from bridge.cpp ScratchOff and eval_gpu.",
      };
    }

    if (field === "disp") {
      if (mNow === "stock") {
        const nDisp = rm.dispatchCount;
        if (index >= nDisp) return null;
        const isFused = rm.effectiveTier === "fused";
        return {
          title: `${isFused ? "Fused" : "Stock"} op ${index + 1} of ${rm.dispatchCountExact !== null ? nDisp : `${nDisp} (ref)`}`,
          rows: [
            [
              "Active count",
              isFused
                ? rm.dispatchCountExact !== null
                  ? `${DISPATCH_COUNTS.fused} Fused Metal ops / MoE visit on R ≤ 8 fused_route path (inkling_kernels.py)`
                  : `unmeasured wide fallback (R·128=${R * 128} > 1,024): 7 fixed Metal ops + _route_ops (multiple MLX ops; 8 boxes shown from R ≤ 8 reference)`
                : `${nDisp} Stock MLX ops / MoE visit (${DISPATCH_COUNTS.stockSingle} at R=1, ~${DISPATCH_COUNTS.stockVerify} at verify; ${DISPATCH_COUNTS.src})`,
            ],
            ["Output", "separate intermediate buffer (conceptual DRAM spill; physical bus traffic unmeasured)"],
          ],
          eq: EQ("none"),
        };
      }
      if (mNow !== "v3") return null;
      const d = MEGA_DISPATCHES[index];
      if (!d) return null;
      return {
        title: `${d.id} · ${d.kernel}`,
        rows: [
          ["Step", `${d.step + 1} of 5${d.id === "up" || d.id === "gate" ? " (no dependency barrier between up & gate)" : ""}`],
          ["Grid", d.grid],
          ["Reads", [...d.ins, ...d.reads].join(", ") || "—"],
          ["Writes", d.writes.join(", ") || d.outs.join(", ") || "—"],
          ...(d.note ? ([["Note", d.note]] as [string, string][]) : []),
        ],
        eq: EQ(d.id),
      };
    }

    if (field === "tiles") {
      if (mNow !== "v3" || index >= 576) return null;
      const which = index < 144 ? "up" : index < 288 ? "gate" : "down";
      const j = index < 144 ? index : index < 288 ? index - 144 : index - 288;
      const n = which === "down" ? 2304 : 1152;
      return {
        title: `${which} · Y-tile ${j}`,
        rows: [
          ["Rows", `${8 * j}–${8 * j + 7} of ${fmtInt(n)}`],
          ["Threadgroup", `(0, ${j}, slot) · 2 SIMD groups × 4 rows`],
          ["Writes", `${which.toUpperCase()}[route][${8 * j}…${8 * j + 7}]`],
        ],
        eq: EQ(which as DispatchId),
      };
    }

    if (field === "barriers") {
      if (mNow !== "v3" || index >= 5) return null;
      return {
        title: `enc.barrier() #${index + 1}`,
        rows: [
          ["After", ["route", "up + gate", "SwiGLU", "down", "combine"][index]!],
          ["Why", index === 1 ? "SwiGLU reads both UP and GATE" : index === 4 ? "Next MLX op reads out[0]/out[1]" : "Synchronizes scratch reads before next step"],
          ["Note", "Removing the barrier between up and gate removes dependency serialization; actual HW overlap is not measured."],
        ],
      };
    }

    if (field === "temps") {
      if (mNow !== "stock" || index >= rm.dispatchCount) return null;
      const isFused = rm.effectiveTier === "fused";
      return {
        title: `${isFused ? "Fused" : "Stock"} intermediate buffer ${index + 1} of ${rm.dispatchCountExact !== null ? rm.dispatchCount : `${rm.dispatchCount} (ref)`}`,
        rows: [
          [
            "Owner",
            `one ${isFused ? "Fused Metal" : "Stock MLX"} op (${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact}/visit` : "unmeasured wide _route_ops; 8-op R≤8 ref"})`,
          ],
          ["Cost", "separate intermediate allocation (potential extra memory traffic vs shared scratch; physical bus traffic unmeasured)"],
        ],
      };
    }

    if (field === "ins") {
      if (mNow !== "v3" || index >= 7) return null;
      const t: [string, [string, string][]][] = [
        ["in[1] logits + in[2] bias", [["Shape", `[${R}, 128] fp32 + [128] fp32`], ["Read by", "turbo_route"]]],
        ["in[16] row_mask", [["Shape", `[${R}] uint8`], ["Read by", "route, combine (no CPU sync)"]]],
        ["in[0] x", [["Shape", `[${R}, 2,304] bf16`], ["Bytes", `${fmtInt(R * 4608)} B`], ["Read by", "up, gate"]]],
        ["Expert weights (unified memory)", [["Per expert", `${fmtInt(3 * projBytes(NVFP4))} B (NVFP4 up+gate+down)`], ["Read by", "up, gate, down (with identity index)"]]],
        ["in[15] residual + conv_state", [["Shape", `res [1, ${R}, 2,304] fp32 · conv_state [1, 3, 2,304]`], ["Read by", "combine"]]],
        ["out[0] hidden", [["Shape", `[1, ${R}, 2,304] bf16`], ["Formula", COMBINE_SCONV_EQ.inlinePlain]]],
        ["out[1] conv_win (2nd output)", [["Shape", `[1, ${3 + R}, 2,304] fp32`], ["Role", "Carries updated causal sconv window to next layer pass"]]],
      ];
      const [title, r] = t[index]!;
      return { title, rows: r, eq: EQ(index <= 1 ? "route" : index >= 4 ? "combine" : "up") };
    }

    if (field === "exp05") {
      if (mNow !== "exp05" || index >= 10) return null;
      const { xb, wb, pctStr } = exp05Share(R);
      const names: [string, [string, string][], string?][] = [
        ["Expert up_proj weights", [["Bytes", `${fmtInt(projBytes(NVFP4))} B`], ["Shape", "[1,152 × 2,304] NVFP4"]]],
        ["Expert gate_proj weights", [["Bytes", `${fmtInt(projBytes(NVFP4))} B`], ["Shape", "[1,152 × 2,304] NVFP4"]]],
        [
          "Shared input x",
          [["Bytes", `${fmtInt(xb)} B at R = ${R}`], ["Share", `${pctStr}% of ${fmtInt(wb)} B up+gate`]],
          `Sharing x trims ${pctStr}% of projection reads at R = ${R}.`,
        ],
        ["SIMD group 0 (installed)", [["State", "one projection's accumulators"]]],
        ["SIMD group 1 (installed)", [["State", "one projection's accumulators"]]],
        ["SIMD group 0 (shared-x)", [["State", "two projections' accumulators"], ["Status", "hypothesis — Metal System Trace timed out"]]],
        ["SIMD group 1 (shared-x)", [["State", "two projections' accumulators"], ["Status", "hypothesis — Metal System Trace timed out"]]],
        ["Shared input tile", [["Full verifier (AC)", `${EXP05.sharedSlower}`], ["Chat verify", `${EXP05.chatControl.v} → ${EXP05.chatShared.v} ms`]]],
        ["Split SIMD groups", [["Full verifier (AC)", `${EXP05.splitSimdSlower}`]]],
        [
          "Joined dispatch",
          [
            ["Full verifier (AC)", `${EXP05.joinedFullDelta} (43.65 vs 43.79 chat, 43.41 vs 42.57 short code)`],
            ["Isolated 48 visits", `${EXP05.joinedIsolatedBefore.v} → ${EXP05.joinedIsolatedAfter.v} ms (−2.03%)`],
          ],
        ],
      ];
      const [title, r, note] = names[index]!;
      return { title, rows: r, eq: EQ(index <= 2 ? "up" : "none"), note };
    }

    return null;
  }

  function wire() {
    subs.describe = (i) => describeField("subs", i, st);
    outline.describe = (i) => describeField("outline", i, st);
    disp.describe = (i) => describeField("disp", i, st);
    tiles.describe = (k) => describeField("tiles", k, st);
    barr.describe = (b) => describeField("barriers", b, st);
    temps.describe = (i) => describeField("temps", i, st);
    ins.describe = (i) => describeField("ins", i, st);
    x05.describe = (i) => describeField("exp05", i, st);
  }

  function stepOf(t: number) {
    const plan = ctx.plan();
    const { step, visit } = stepAt(plan, t);
    if (!visit) return { s: -1, p: 0, frac: 0 };
    const v = visit;
    const span = v.t1 - v.tAttn;
    const frac = (t - v.tAttn) / Math.max(1e-9, span);
    const b = [v.tAttn, v.tRoute, v.tUpGate, v.tSwiglu, v.tDown, v.t1];
    const s = Math.min(4, Math.max(0, step - 2));
    const p = (t - b[s]!) / Math.max(1e-9, b[s + 1]! - b[s]!);
    return { s: step < 2 ? -1 : s, p: Math.min(0.9999, Math.max(0, p)), frac: Math.min(0.9999, Math.max(0, frac)) };
  }

  function paintStep(s: number) {
    if (s === activeStep) return;
    activeStep = s;
    if (mode === "v3") {
      MEGA_DISPATCHES.forEach((d, i) => {
        const on = d.step === s;
        disp.alpha(i, on ? 0.56 : 0.14);
        disp.paint(i, on ? "teal" : "slab", on ? "teal" : "ink", 0.9);
      });
      const written = new Set<ScratchSubId>();
      MEGA_DISPATCHES.filter((d) => d.step === s).forEach((d) => d.writes.forEach((w) => written.add(w)));
      SUB_IDS.forEach((id, i) => {
        subs.alpha(i, written.has(id) ? 0.95 : 0.42);
        subs.paint(i, "ochre", written.has(id) ? "ink" : "ochre", 0.9);
      });
      // Pulse the barrier plane trailing the active step
      for (let b = 0; b < 5; b++) {
        const activeBarr = b === s;
        barr.alpha(b, activeBarr ? 0.35 : 0.12);
        barr.paint(b, activeBarr ? "teal" : "ink", activeBarr ? "teal" : "ink", activeBarr ? 1 : 0.7);
      }
    }
  }

  function drawLinesAndPulses(s: number, p: number, frac: number) {
    lines.begin();
    const dy = dispY();
    const bxm = X0 + HW + BREAK / 2;
    if (mode === "v3" && ex < 0.5) {
      for (const dxm of [-0.08, 0.08]) {
        lines.seg(bxm + dxm - 0.12, SLAB_Y - SLAB_H / 2 - 0.2, SLAB_D / 2, bxm + dxm + 0.12, SLAB_Y + SLAB_H / 2 + 0.2, SLAB_D / 2, "muted", 0.8);
      }
    }

    let pulseIdx = 0;
    const emitPulse = (ax: number, ay: number, az: number, bx_: number, by_: number, bz_: number, phaseP: number, role: Role) => {
      if (pulseIdx >= 16) return;
      const t = (phaseP * 1.8) % 1;
      pulses.set(pulseIdx, THREE.MathUtils.lerp(ax, bx_, t), THREE.MathUtils.lerp(ay, by_, t), THREE.MathUtils.lerp(az, bz_, t), 0.14, 0.14, 0.14, true);
      pulses.alpha(pulseIdx, 0.95, true);
      pulses.paint(pulseIdx, role, "ink", 0.3);
      pulseIdx++;
    };

    if (mode === "v3") {
      MEGA_DISPATCHES.forEach((d, i) => {
        const on = d.step === s;
        const a = on ? 0.9 : 0.16;
        disp.center(i, _vA);
        disp.size(i, _vB);
        for (const w of d.writes) {
          const sc = subCenter(w);
          lines.seg(_vA.x, _vA.y - _vB.y / 2, _vA.z, sc.x, SLAB_Y + SLAB_H / 2, 0, on ? "ochre" : "muted", a);
          if (on) emitPulse(_vA.x, _vA.y - _vB.y / 2, _vA.z, sc.x, SLAB_Y + SLAB_H / 2, 0, p, "ochre");
        }
        for (const r of d.reads) {
          const sc = subCenter(r);
          lines.seg(sc.x, SLAB_Y + SLAB_H / 2, 0.4, _vA.x - _vB.x * 0.25, _vA.y - _vB.y / 2, _vA.z, on ? "teal" : "muted", on ? 0.58 : 0.08);
          if (on) emitPulse(sc.x, SLAB_Y + SLAB_H / 2, 0.4, _vA.x - _vB.x * 0.25, _vA.y - _vB.y / 2, _vA.z, p, "teal");
        }
        for (const nm of d.ins) {
          const idx = INS_IDX[nm];
          if (idx === undefined) continue;
          ins.center(idx, _vC);
          const isy = ins.size(idx, _vD).y;
          const ox = nm === "w" ? Math.max(-3, Math.min(3, _vA.x - _vC.x)) : 0;
          lines.seg(_vC.x + ox, _vC.y - isy / 2, _vC.z, _vA.x, _vA.y + _vB.y / 2, _vA.z, on ? "teal" : "muted", on ? 0.78 : 0.14);
        }
      });

      disp.center(5, _vA);
      ins.center(5, _vB);
      lines.seg(_vA.x + 0.8, _vA.y + 0.12, _vA.z, _vB.x - 0.55, _vB.y, _vB.z, s === 4 ? "teal" : "muted", s === 4 ? 0.92 : 0.25);
      ins.center(6, _vB);
      lines.seg(_vA.x + 0.8, _vA.y - 0.12, _vA.z, _vB.x - 0.55, _vB.y, _vB.z, s === 4 ? "ochre" : "muted", s === 4 ? 0.92 : 0.25);
      if (s === 4) emitPulse(_vA.x + 0.8, _vA.y, _vA.z, _vB.x - 0.55, _vB.y, _vB.z, p, "teal");

      if (s >= 0) {
        const x = COL_X[s]! + (p - 0.5) * (s === 1 || s === 3 ? 2.2 : 1.2);
        lines.seg(x, dy - 0.9, -1.8 - ez, x, dy + 1.8, -1.8 - ez, "teal", 0.95);
      }
    } else if (mode === "stock") {
      const nDisp = stockDispatches();
      const k = Math.min(nDisp - 1, Math.floor(frac * nDisp));
      for (let i = 0; i < nDisp; i++) {
        disp.center(i, _vA);
        temps.center(i, _vB);
        lines.seg(_vA.x, _vA.y - 0.28, _vA.z, _vB.x, _vB.y + 0.11, _vB.z, i === k ? "crimson" : "muted", i === k ? 0.92 : 0.25);
        if (i === k) emitPulse(_vA.x, _vA.y - 0.28, _vA.z, _vB.x, _vB.y + 0.11, _vB.z, (frac * nDisp) % 1, "crimson");
        if (i > 0) {
          temps.center(i - 1, _vC);
          lines.seg(_vC.x, _vC.y, _vC.z, _vA.x - 0.28, _vA.y, _vA.z, "muted", i === k ? 0.72 : 0.12);
        }
      }
    } else {
      // Exp 05: real axis gridlines at 0%, +5%, +10%, +15% + pulsing byte stream from x sliver + weight slabs into registers
      const edy = dispY() - 0.2;
      const y0 = edy - 1.3;
      const u = 0.22;
      for (const pct of [0, 5, 10, 15]) {
        const gy = y0 + pct * u;
        lines.seg(3.1, gy, 0.35, 7.8, gy, 0.35, pct === 0 ? "ink" : "hair", pct === 0 ? 0.75 : 0.45);
      }
      lines.seg(3.1, y0 - 0.5, 0.35, 3.1, y0 + 16 * u, 0.35, "ink", 0.7);
      x05.center(2, _vA);
      x05.center(0, _vB);
      x05.center(1, _vC);
      lines.seg(_vA.x, _vA.y - 1.35, 0, _vC.x, _vC.y - 1.35, 0, "teal", 0.85);
      lines.seg(_vA.x, _vA.y - 1.35, 0, _vA.x, _vA.y - 1.15, 0, "teal", 0.85);
      lines.seg(_vB.x, _vB.y - 1.35, 0, _vB.x, _vB.y - 1.15, 0, "teal", 0.85);
      lines.seg(_vC.x, _vC.y - 1.35, 0, _vC.x, _vC.y - 1.15, 0, "teal", 0.85);
      // Animate weight vs x pulses into registers
      emitPulse(_vA.x, _vA.y, 0, 0.4, edy + 0.8, 0, frac, "teal");
      emitPulse(_vB.x, _vB.y, 0, 0.4, edy + 0.8, 0, frac, "crimson");
      emitPulse(_vC.x, _vC.y, 0, 1.3, edy + 0.8, 0, frac, "crimson");
    }

    for (let j = pulseIdx; j < 16; j++) pulses.hide(j, true);
    lines.end();
  }

  function paintStock(frac: number) {
    if (mode !== "stock") return;
    const nDisp = stockDispatches();
    const k = Math.min(nDisp - 1, Math.floor(frac * nDisp));
    if (k === activeStep) return;
    activeStep = k;
    for (let i = 0; i < nDisp; i++) {
      disp.paint(i, i === k ? "teal" : "slab", i === k ? "teal" : "ink", 0.8);
      disp.alpha(i, i === k ? 0.72 : 0.3);
      temps.paint(i, i === k ? "crimson" : "slab", "ink", 0.6);
    }
  }

  function sweepTiles(s: number, p: number) {
    let k = -1;
    if (mode === "v3" && s === 1) k = Math.floor(p * 144);
    if (mode === "v3" && s === 3) k = 288 + Math.floor(p * 288);
    if (k === litTile) return;
    const set = (idx: number, on: boolean) => {
      if (idx < 0) return;
      const list = idx < 288 ? [idx, idx + 144] : [idx];
      for (const j of list) {
        if (j >= 576) continue;
        tiles.alpha(j, on ? 1 : j % 12 === 0 ? 0.2 : 0.015);
        tiles.paint(j, on ? "teal" : "slab", "hair", 0);
      }
    };
    set(litTile, false);
    set(k, true);
    litTile = k;
  }

  return {
    id: "scratch",
    title: "Single-primitive L2 scratch",
    tab: "L2 scratch",
    options: [
      {
        key: "variant",
        label: "Kernel",
        def: "v3",
        values: [
          { v: "v3", label: "v3 pipelined" },
          { v: "exp05", label: "Exp 05 shared-x" },
        ],
      },
    ],
    views: [
      { name: "Overview", pos: [5, 10, 42.5], target: [0.6, 0.2, 0] },
      { name: "Scratch block", pos: [-1, 3, 18], target: [-1.6, -2.6, 0] },
      { name: `Header ×${Math.round(HEADER_SCALE)}`, pos: [-6, 1.2, 10], target: [-6.9, -2.6, 0] },
      { name: "Dispatches", pos: [3, 6, 19], target: [0.5, 1.8, 0] },
      { name: "Exp 05 shared-x", pos: [0.0, 3.8, 36.5], target: [0.0, 0.8, 0] },
    ],
    window(plan) {
      const v = plan.visits.find((x) => x.layer === 3) ?? plan.visits[0]!;
      return [v.tAttn, inclusiveWindowEnd(v.tAttn, v.t1)];
    },
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-4.6);
      outline = c.field({ count: 3, name: "outline", edgeOpacity: 0.8 });
      subs = c.field({ count: 10, name: "subs", edgeOpacity: 0.9 });
      disp = c.field({ count: STOCK_N, name: "disp" });
      tiles = c.field({ count: 576, name: "tiles", edges: false, renderOrder: 3 });
      barr = c.field({ count: 5, name: "barriers", edgeOpacity: 0.65 });
      temps = c.field({ count: STOCK_N, name: "temps", opaque: true });
      ins = c.field({ count: 7, name: "ins", opaque: true });
      x05 = c.field({ count: 10, name: "exp05", edgeOpacity: 0.9 });
      pulses = c.field({ count: 16, name: "pulses", opaque: true, edges: false });
      lines = c.lines(512);
      L.title = c.labels.add({ html: "", at: [0, 0, 0], cls: "t", priority: 10 });
      L.block = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, accent: "ochre" });
      L.header = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6 });
      L.unused = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 5 });
      L.temps = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6 });
      L.w = c.labels.add({ html: "expert weights · unified memory · once/run", at: [0, 0, 0], cls: "m", priority: 5 });
      L.inLogits = c.labels.add({ html: "logits, bias", at: [0, 0, 0], cls: "m", priority: 4 });
      L.inMask = c.labels.add({ html: "row_mask", at: [0, 0, 0], cls: "m", priority: 4 });
      L.inX = c.labels.add({ html: "x", at: [0, 0, 0], cls: "m", priority: 4 });
      L.inRes = c.labels.add({ html: "res+conv", at: [0, 0, 0], cls: "m", priority: 4 });
      L.out0 = c.labels.add({ html: "out[0] hidden", at: [0, 0, 0], cls: "m", priority: 6, align: "l" });
      L.out1 = c.labels.add({ html: "out[1] conv_win", at: [0, 0, 0], cls: "m", priority: 6, accent: "ochre", align: "l" });
      for (let i = 0; i < 10; i++) LS.push(c.labels.add({ html: SUB_IDS[i]!, at: [0, 0, 0], cls: "m", priority: 7 - (i % 2) * 0.2, noNudge: i === 1 || i === 3 || i === 5 }));
      L.steps = [
        c.labels.add({ html: "", at: [0, 0, 0], priority: 7 }),
        c.labels.add({ html: "", at: [0, 0, 0], priority: 8 }),
        c.labels.add({ html: "", at: [0, 0, 0], priority: 7 }),
        c.labels.add({ html: "", at: [0, 0, 0], priority: 7 }),
        c.labels.add({ html: "", at: [0, 0, 0], priority: 7 }),
      ];
      L.e1 = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, accent: "teal" });
      L.e2 = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, accent: "crimson" });
      L.e3 = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, noNudge: true });
      L.e3a = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7, accent: "crimson" });
      L.e3b = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7, accent: "crimson" });
      L.e3c = c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 7 });
      L.eTicks = [0, 5, 10, 15].map((pct) =>
        c.labels.add({ html: `${pct > 0 ? "+" : ""}${pct}%`, at: [0, 0, 0], cls: "m", priority: 6.5, align: "r", noNudge: true }),
      );
      wire();
    },
    sync(s, ch) {
      st = s;
      const all = ch === null;
      const has = (k: Key) => all || ch!.has(k);
      if (all || has("opts") || has("R") || has("preset") || has("after") || has("explode") || has("dcut")) {
        ez = smooth(0, 0.4, s.explode);
        ey = smooth(0.3, 0.7, s.explode);
        ex = smooth(0.6, 1, s.explode);
        mode = !roundFor(s).effectiveAfter ? "stock" : ctx.opt("variant") === "exp05" ? "exp05" : "v3";
        layout();
        if (mode !== lastMode) {
          lastMode = mode;
          if (s.mode === "phase") return;
          if (mode === "exp05") ctx.engine.flyTo([0.0, 3.8, 36.5], [0.0, 0.8, 0], 600);
          else ctx.engine.flyTo([5, 10, 42.5], [0.6, 0.2, 0], 600);
        }
      }
    },
    frame(_dt, t) {
      const { s, p, frac } = stepOf(t);
      if (mode === "v3") {
        paintStep(s);
        sweepTiles(s, p);
      } else paintStock(frac);
      drawLinesAndPulses(s, p, frac);
    },
    phaseLabel(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      if (!plan) return null;
      const evs = this.events!(plan, s, meta);
      if (!evs.length) return null;
      let chosen = evs[0]!;
      for (const ev of evs) {
        if ((ev.start ?? ev.t) <= t + 1e-6) chosen = ev;
      }
      return chosen.label;
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const R = rm.activeWidth;
      const variant = meta ? meta.opt("scratch", "variant", "v3") : s.opts["scratch.variant"] ?? "v3";
      const mNow = !rm.effectiveAfter ? "stock" : variant === "exp05" ? "exp05" : "v3";
      if (mNow === "exp05") {
        const { pctStr } = exp05Share(R);
        return {
          label: "Exp 05 shared-x",
          html: `x = ${pctStr}% of up+gate (R=${R}) · <b class="hot">2× accum (hyp.)</b> → +8.1..14.8%`,
        };
      }
      if (mNow === "stock") {
        const isFused = rm.effectiveTier === "fused";
        const prefix = isFused ? "Fused Metal" : "Stock MLX";
        const plan = ctx?.plan() ?? meta?.plan();
        if (!plan) {
          return {
            label: `${prefix} MoE (${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact} ops` : rm.dispatchLabel})`,
            html:
              rm.dispatchCountExact !== null
                ? `<b class="hot">${rm.dispatchCountExact} separate Metal launches</b>/visit → separate intermediate buffers`
                : `<b class="hot">unmeasured Metal/MLX launches</b>/visit (7 + _route_ops) → separate intermediate buffers`,
          };
        }
        const { step } = stepAt(plan, t);
        const stepIdx = step >= 2 && step <= 6 ? step - 2 : -1;
        switch (stepIdx) {
          case 0: {
            const routerThreshold =
              rm.routerOp === "fused_route"
                ? `R·128=${R * 128} ≤ 1,024`
                : rm.routerOp === "_route_ops"
                  ? `R·128=${R * 128} > 1,024 fallback`
                  : "MLX ops";
            return {
              label: `Step 1/5 · ${rm.routerOp}`,
              html: `<b class="hot">s = σ(logits); top8(s + bias)</b> → unbiased norm(s)·8 (${routerThreshold}; all R=${R} → ${rm.execRoutes} routes)`,
            };
          }
          case 1:
            return {
              label: `Step 2/5 · ${isFused ? "run_qmv up & gate" : "stock up & gate"}`,
              html: `<b class="hot">U = W<sup>up</sup><sub>e</sub>·x</b>, <b class="hot">G = W<sup>gate</sup><sub>e</sub>·x</b> (separate Metal launches)`,
            };
          case 2:
            return {
              label: "Step 3/5 · Separate SwiGLU",
              html: `act = <b class="hot">(4·tanh(G/4)·σ(G)) · (25·tanh(U/25))</b> (${rm.execRoutes} routes, separate buffer)`,
            };
          case 3:
            return {
              label: `Step 4/5 · ${isFused ? "run_qmv down_proj" : "stock down_proj"}`,
              html: `<b class="hot">W<sup>down</sup><sub>e</sub>·act</b> → separate down_proj temp buffer`,
            };
          case 4:
            return isFused
              ? {
                  label: "Step 5/5 · Fused combine + _sconv_step",
                  html: `${NON_TURBO_COMBINE_EQ.inlineFusedHtml} (inkling_fused.py)`,
                }
              : {
                  label: "Step 5/5 · Stock combine + mlp_sconv + res",
                  html: `${NON_TURBO_COMBINE_EQ.inlineStockHtml} (separate launches)`,
                };
          default:
            return {
              label: `${prefix} MoE (${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact} ops` : rm.dispatchLabel})`,
              html:
                rm.dispatchCountExact !== null
                  ? `<b class="hot">${rm.dispatchCountExact} separate Metal launches</b>/visit → separate intermediate buffers`
                  : `<b class="hot">unmeasured Metal/MLX launches</b>/visit (7 + _route_ops) → separate intermediate buffers`,
            };
        }
      }
      const plan = ctx?.plan() ?? meta?.plan();
      if (!plan) return STEP_EQ(-1);
      const { step } = stepAt(plan, t);
      const stepIdx = step >= 2 && step <= 6 ? step - 2 : -1;
      return STEP_EQ(stepIdx);
    },
    objects(s, meta?: SceneMetaCtx): SceneObjectRef[] {
      const rm = roundFor(s, meta);
      const mNow = !rm.effectiveAfter ? "stock" : s.opts["scratch.variant"] === "exp05" ? "exp05" : "v3";
      if (mNow === "exp05") {
        return [
          { label: "x sliver", field: "exp05", index: 2 },
          { label: "up_proj weights (1.49 MB)", field: "exp05", index: 0 },
          { label: "Shared-x tile bar (+8.1..14.8%)", field: "exp05", index: 7 },
        ];
      }
      if (mNow === "stock") {
        return [
          { label: "Dispatch #0 (separate launch)", field: "disp", index: 0 },
          { label: "Separate intermediate buffer #0", field: "temps", index: 0 },
        ];
      }
      return [
        { label: "UP scratch slab", field: "subs", index: 6 },
        { label: "GATE scratch slab", field: "subs", index: 7 },
        { label: "RUNS header", field: "subs", index: 4 },
        { label: "Barrier #2 (after up∥gate)", field: "barriers", index: 1 },
        { label: "out[1] conv_win", field: "ins", index: 6 },
      ];
    },
    describeObject(field, index, s, meta) {
      return describeField(field, index, s, meta);
    },
    events(plan, s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const mNow = !rm.effectiveAfter ? "stock" : s.opts["scratch.variant"] === "exp05" ? "exp05" : "v3";
      const v = plan.visits.find((x) => x.layer === 3) ?? plan.visits[0]!;
      if (mNow === "exp05") {
        const u = (v.tUpGate - v.tRoute) / 2;
        return [
          { start: v.tAttn, t: v.tAttn, label: "1 · Share x across [gate; up] weights" },
          { start: v.tRoute + u, t: v.tRoute + u, label: "2 · 2× live SIMD accumulators (register-pressure hypothesis)" },
          { start: v.tSwiglu, t: v.tSwiglu + 1e-4, label: "3 · Exp 05 result: +8.1..+14.8% slower (rejected)" },
        ];
      }
      if (mNow === "stock") {
        const R = rm.activeWidth;
        if (rm.effectiveTier === "fused") {
          const fusedRouterScope =
            rm.routerOp === "fused_route" ? `fused_route, R·128=${R * 128} ≤ 1,024` : `_route_ops, R·128=${R * 128} > 1,024`;
          return [
            { start: v.tAttn, t: v.tAttn, label: `1 · Fused Metal router launch (${fusedRouterScope}, all R=${R} rows)` },
            { start: v.tRoute, t: v.tRoute + 1e-4, label: `2 · Fused Metal up & gate launches (run_qmv, ${rm.dispatchCountExact !== null ? `${rm.dispatchCountExact}/visit` : "unmeasured >8 rows"})` },
            { start: v.tUpGate, t: v.tUpGate + 1e-4, label: "3 · Separate SwiGLU launch (intermediate tensor)" },
            { start: v.tSwiglu, t: v.tSwiglu + 1e-4, label: "4 · Fused Metal down_proj launch (separate temp buffer)" },
            { start: v.tDown, t: v.tDown + 1e-4, label: "5 · Combine + fused _sconv_step(residual) (inkling_fused.py)" },
          ];
        }
        return [
          { start: v.tAttn, t: v.tAttn, label: `1 · Stock MLX _route launch (all R=${R} rows, separate buffers)` },
          { start: v.tRoute, t: v.tRoute + 1e-4, label: `2 · Stock MLX up & gate launches (${rm.dispatchCount}/visit)` },
          { start: v.tUpGate, t: v.tUpGate + 1e-4, label: "3 · Separate SwiGLU launch (intermediate tensor)" },
          { start: v.tSwiglu, t: v.tSwiglu + 1e-4, label: "4 · Stock MLX down_proj launch (separate temp buffer)" },
          { start: v.tDown, t: v.tDown + 1e-4, label: "5 · Separate combine + mlp_sconv(residual) (single /√5 inside)" },
        ];
      }
      return [
        { start: v.tAttn, t: v.tAttn, label: "1 · turbo_route → header" },
        { start: v.tRoute, t: v.tRoute + 1e-4, label: "2 · up ∥ gate (no barrier)" },
        { start: v.tUpGate, t: v.tUpGate + 1e-4, label: "3 · SwiGLU (active routes)" },
        { start: v.tSwiglu, t: v.tSwiglu + 1e-4, label: "4 · down_proj → DOWN" },
        { start: v.tDown, t: v.tDown + 1e-4, label: "5 · combine + sconv → out[0,1]" },
      ];
    },
    caption(s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const R = rm.activeWidth;
      const l = scratchLayout(R);
      const variant = s.opts["scratch.variant"] ?? "v3";
      const { xb, wb, pctStr } = exp05Share(R);
      if (rm.effectiveAfter && variant === "exp05")
        return `<h2>2 · Exp 05: why shared-x lost</h2>
<p><b>Question:</b> Why did fusing <span class="n">gate+up</span> to share <span class="n">x</span> lose? Per expert, <span class="n">x</span> is only <b>${pctStr}%</b> of the weight bytes read, so sharing it saves negligible bandwidth while doubling live SIMD accumulators.</p>
<table><tbody>
<tr><td>x / weights (R=${R})</td><td class="r">${fmtInt(xb)} / ${fmtInt(wb)} B</td><td class="s">derived</td></tr>
<tr><td>Shared-x tile (AC)</td><td class="r">${EXP05.sharedSlower}</td><td class="s">measured</td></tr>
<tr><td>Split SIMD (AC)</td><td class="r">${EXP05.splitSimdSlower}</td><td class="s">measured</td></tr>
<tr><td>Joined dispatch (AC)</td><td class="r">${EXP05.joinedFullDelta}</td><td class="s">measured</td></tr>
<tr><td>Joined isolated (MoE)</td><td class="r">${EXP05.joinedIsolatedBefore.v} → ${EXP05.joinedIsolatedAfter.v} ms</td><td class="s">measured</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> Sharing <span class="n">x</span> eliminates tiny activation reads while doubling live SIMD state, whereas separate pipelined <span class="n">up ∥ gate</span> streams through a single shared scratch extent with zero dependency barrier (physical cache residency unmeasured).</p>
<details class="more"><summary>Caveats & hardware trace status</summary>
<p class="m">Register pressure / lower occupancy is a hypothesis: Metal System Trace timed out. All variants stayed bit-exact.</p>
</details>`;

      if (!rm.effectiveAfter)
        return `<h2>2 · ${rm.effectiveTier === "fused" ? "Fused Metal MoE" : "Stock MoE"}: separate ops</h2>
<p><b>Question:</b> ${
          rm.effectiveTier === "fused" && R === 1
            ? `How does Fused Metal lift 1-token decode from 30.20 → 46.94 tok/s? Custom Metal kernels collapse Stock MLX's 16 launches/visit to <b>${rm.dispatchCountExact ?? 8}</b> ops/visit (${DISPATCH_COUNTS.src}) and drop the head from 1.85 GB FP32 to 926 MB BF16 — with 1 token (R=1, before multi-token weight reuse).`
            : `What does <span class="n">MegaMoESConvOp</span> replace? ${
                rm.effectiveTier === "fused"
                  ? rm.dispatchCountExact !== null
                    ? `Fused Metal launches ${rm.dispatchCountExact} separate ops per visit (${DISPATCH_COUNTS.src}), writing separate intermediate buffers (conceptual DRAM spill / potential extra memory traffic; physical bus traffic unmeasured).`
                    : `Wide Fused Metal (R·128=${R * 128} > 1,024) runs 7 fixed Metal ops + <span class="n">_route_ops</span> (exact Metal dispatch count unmeasured; 8 boxes shown from the R ≤ 8 fused_route path), writing separate intermediate buffers.`
                  : `Stock MLX launches ${rm.dispatchCount} separate ops per visit (${DISPATCH_COUNTS.src}), writing separate intermediate buffers (conceptual DRAM spill / potential extra memory traffic; physical bus traffic unmeasured).`
              }`
        }</p>
<table><tbody>
<tr><td>Stock MLX (${R === 1 ? "R=1" : "verify"})</td><td class="r">${R === 1 ? DISPATCH_COUNTS.stockSingle : `~${DISPATCH_COUNTS.stockVerify}`}</td><td class="s">derived</td></tr>
<tr><td>Active launches / visit</td><td class="r">${rm.dispatchLabel}</td><td class="s">${rm.dispatchCountKind === "unknown" ? "unmeasured" : rm.dispatchCountKind}</td></tr>
<tr><td>Fused tier (R ≤ 8)</td><td class="r">${DISPATCH_COUNTS.fused}</td><td class="s">derived</td></tr>
<tr><td>v3 (1 primitive)</td><td class="r">${DISPATCH_COUNTS.turbo} dispatches</td><td class="s">derived</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> ${
          rm.effectiveTier === "fused" && R === 1
            ? `Fusing Stock SwitchMLP launches (16 → 8/visit) and cutting the FP32 head halves single-token latency (33.13 → 21.32 ms), while intermediates still pass through separate MLX buffers until MegaMoE v3 (physical cache/DRAM hit rates unmeasured; press <kbd>B</kbd>).`
            : `Separate MLX dispatches allocate separate intermediate buffers between ops (potential additional memory traffic vs a single shared scratch extent; physical cache/DRAM hit rates unmeasured).`
        }</p>
<p class="m">Press <kbd>B</kbd> for v3 pipelined execution.</p>`;

      return `<h2>2 · Single-primitive L2 scratch</h2>
<p><b>Question:</b> How does 1 primitive replace ~22 ops? 6 dispatches in 5 barrier steps share one pre-allocated <b>${fmtInt(SCRATCH.TOTAL)} B</b> buffer. <span class="hl">up</span> and <span class="hl">gate</span> write disjoint slabs with no dependency barrier between them.</p>
<table><tbody>
<tr><td>Buffer extent (R=${R})</td><td class="r">${fmtInt(l.end)} B</td><td class="s">derived</td></tr>
<tr><td>UP / GATE / HID slab</td><td class="r">${fmtInt(l.blk)} B</td><td class="s">derived</td></tr>
<tr><td>DOWN slab</td><td class="r">${fmtInt(l.downBytes)} B</td><td class="s">derived</td></tr>
<tr><td>Dispatches · barriers</td><td class="r">6 · 5</td><td class="s">derived</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> Packing all MoE intermediates into one <b>${fmtInt(l.end)} B</b> scratch block collapses ${R === 1 ? DISPATCH_COUNTS.stockSingle : `~${DISPATCH_COUNTS.stockVerify}`} MLX ops into 1 primitive with disjoint <span class="n">up ∥ gate</span> writes.</p>
<details class="more"><summary>Shader equations & caveats</summary>
<p class="m">bridge.cpp comments "~722 KB for R≤8" (exact extent ${fmtInt(scratchLayout(8).end)} B = 724 KiB; cache residency unmeasured). out[1] passes updated conv_win [1,3+R,2304] fp32. SwiGLU uses non-reassociated ((4·tanh(G/4)·σ(G))·tanh(U/25))·25.</p>
</details>`;
    },
  };
}
