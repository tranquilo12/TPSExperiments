import * as THREE from "three";
import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { type Key, type State, config } from "../core/state";
import { MODEL, fmtBytes, fmtInt } from "../data/facts";
import { PACKED_MAX_ROWS, PACKED_MIN_ROWS, Q_PER_KV_GROUP, VECTOR_ROWS, buildRoundModel, resolveAttnPrep, resolvePackedAttn } from "../data/roundModel";
import { inclusiveWindowEnd } from "../data/telemetry";
import { clamp01, lerp, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

// Scene 4 — Packed attention + fused head prep:
// Sliding layers (0..4, 6..10, 12..16, 18..22): fused_kv_sconv_head_prep (4-tap static sconv + L2 clip on K + RMSNorm on V).
// Global layers (5, 11, 17, 23): DynamicShortConvolution (_dyn_sconv_step, /3) + fused_head_prep_strided.
// Stock vector SDPA gives every (Q head, row) its own pass over K/V: GROUP * R = 3R passes!

const NKV = MODEL.kvHeads; // 8
const NH = MODEL.qHeads; // 24
const HD = MODEL.headDim; // 128
const GROUP = Q_PER_KV_GROUP; // 3 query heads per KV head
const PACKED_BLOCKS = 16;
const PACKED_TILE = 16;
const W = MODEL.sconvK; // 4-tap causal sconv
const SLOTS = 2 * NH + 2 * NKV; // 64 per row
const KVH = 1.0;
const CELL = 0.16; // magnified prep window cell for clarity

const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();

function packedMeta(size: number) {
  const blocks = size <= 256 ? PACKED_BLOCKS / 2 : PACKED_BLOCKS;
  const per = Math.ceil(size / blocks);
  const chunk = Math.max(PACKED_TILE, Math.ceil(per / PACKED_TILE) * PACKED_TILE);
  const nb = Math.ceil(size / chunk);
  return { blocks, per, chunk, nb };
}

const LEN: Record<number, number> = { 512: 5.8, 1024: 7.4, 4096: 10.6 };

const prepMode = (isSl: boolean, effectiveAfter: boolean) => resolveAttnPrep(isSl, effectiveAfter, SLOTS);

type Hot = "s" | "v" | "part" | "merge" | "sconv" | "gemm" | "gemmOut" | "vector" | "vectorOut" | "none";
const EQ = (hot: Hot, isSliding: boolean, passes = 1, effectiveAfter = true, R = 8) => {
  const gemmWhy = R > PACKED_MAX_ROWS ? "R &gt; 12" : `R = ${R} &gt; ${VECTOR_ROWS}`;
  if (hot === "gemm")
    return `O<sub>raw</sub> = <b class="hot">softmax(Q·K<sup>T</sup> / √128 + M<sub>rel</sub>) · V</b> &nbsp;(MLX GEMM, ${gemmWhy})`;
  if (hot === "gemmOut")
    return `o<sub>r</sub> = <b class="hot">bf16( σ(gate) · bf16(O<sub>raw</sub>) )</b> &nbsp;(MLX GEMM, ${gemmWhy})`;
  if (hot === "vector")
    return `O<sub>vec</sub> = <b class="hot">SDPA<sub>vec</sub>(q<sub>h,r</sub>, K, V)</b> &nbsp;(${passes}× KV sweep${passes > 1 ? "s" : ""})`;
  if (hot === "vectorOut")
    return `o<sub>r</sub> = <b class="hot">bf16( σ(gate) · O<sub>vec</sub> )</b> &nbsp;(vector SDPA)`;
  if (hot === "merge")
    return `o<sub>r</sub> = <b class="hot">bf16( σ(gate) · bf16( (Σ<sub>b</sub> e<sup>m<sub>b</sub>−M</sup> o<sub>b</sub>) ⁄ (e<sup>sk−M</sup> + Σ<sub>b</sub> e<sup>m<sub>b</sub>−M</sup> l<sub>b</sub>) ) )</b>`;
  if (hot === "sconv")
    return `<b class="hot">${prepMode(isSliding, effectiveAfter).eqHtml}</b>`;
  const H = (k: Hot, s: string) => (hot === k ? `<b class="hot">${s}</b>` : s);
  return `${H("part", "(o<sub>b</sub>, m<sub>b</sub>, l<sub>b</sub>)")} = softmax_block( ${H("s", "s<sub>j</sub>=q·k<sub>j</sub>/√128+rel<sub>j</sub>")}, ${H(
    "v",
    "v<sub>j</sub>",
  )} )`;
};

export function packedAttnScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let kv: BoxField;
  let q: BoxField;
  let win: BoxField;
  let fresh: BoxField;
  let part: BoxField;
  let out: BoxField;
  let lines: LineBatch;
  const L = {} as {
    title: Label;
    blocks: Label;
    q: Label;
    win: Label;
    part: Label;
    out: Label;
    status: Label;
  };
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let x0 = 0;
  let xe = 0;
  let total = 12;
  let blockX: { x: number; w: number }[] = [];
  let lastLitRow = -2;
  let lastPartA = -1;

  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  const parseLayer = (v: string | undefined) => {
    const n = Number(v ?? "3");
    return Number.isInteger(n) && n >= 0 && n < 24 ? n : 3;
  };
  const layer = (sNow: State = st) => parseLayer(ctx ? ctx.opt("layer") : sNow.opts["packed-attn.layer"]);
  const sliding = (sNow: State = st) => !(MODEL.globalLayers as readonly number[]).includes(layer(sNow));
  const keys = (sNow: State = st) => Number((ctx ? ctx.opt("keys") : sNow.opts["packed-attn.keys"]) ?? "512");
  const rows = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).activeWidth;
  const dispatch = (sNow: State = st, metaNow?: SceneMetaCtx) => {
    const rm = roundFor(sNow, metaNow);
    return resolvePackedAttn(rm.activeWidth, keys(sNow), rm.effectiveAfter, sliding(sNow));
  };
  const attended = () => dispatch().attendedKeys;
  const meta = () => packedMeta(attended());
  const packed = () => dispatch().mode === "packed";
  const headZ = (h: number) => (h - (NKV - 1) / 2) * lerp(0.45, 0.88, ez);
  const kvGap = () => lerp(0.1, 0.72, ey);
  const kY = () => KVH / 2 + kvGap() / 2;
  const vY = () => -(KVH / 2 + kvGap() / 2);

  function reason(): string {
    return dispatch().reason;
  }

  function layout() {
    const m = meta();
    const len = LEN[attended()] ?? 10.6;
    const gap = ex * 0.14;
    total = len + gap * (m.nb - 1);
    x0 = -total / 2 - 0.5;
    xe = x0 + total;
    blockX = [];
    let x = x0;
    for (let b = 0; b < PACKED_BLOCKS; b++) {
      if (b < m.nb) {
        const keysIn = Math.min(m.chunk, attended() - b * m.chunk);
        const w = (len * keysIn) / attended();
        blockX.push({ x: x + w / 2, w });
        x += w + gap;
      }
    }

    for (let h = 0; h < NKV; h++) {
      const z = headZ(h);
      for (let b = 0; b < PACKED_BLOCKS; b++) {
        for (let s = 0; s < 2; s++) {
          const i = (h * PACKED_BLOCKS + b) * 2 + s;
          if (b < m.nb) {
            kv.set(i, blockX[b]!.x, s === 0 ? kY() : vY(), z, blockX[b]!.w * 0.985, KVH, 0.2);
            kv.alpha(i, 0.11);
            kv.paint(i, "slab", "hair", 0.45);
          } else kv.hide(i);
        }
        const pi = h * PACKED_BLOCKS + b;
        if (b < m.nb) {
          part.set(pi, blockX[b]!.x, kY() + KVH / 2 + 0.28 + ey * 0.3, z, Math.min(0.18, blockX[b]!.w * 0.5), 0.14, 0.14);
          part.alpha(pi, 0);
          part.paint(pi, "ochre", "hair", 0.5);
        } else part.hide(pi);
      }
    }

    const R = rows();
    const qp = Math.min(0.12, 2.6 / (GROUP * R));
    for (let h = 0; h < NKV; h++) {
      for (let j = 0; j < GROUP; j++) {
        for (let r = 0; r < 16; r++) {
          const i = (h * GROUP + j) * 16 + r;
          if (r < R) {
            const c = j * R + r;
            q.set(i, x0 - 0.65 - c * qp - j * 0.08, kY(), headZ(h), qp * 0.62, KVH * 0.92, 0.1);
            q.alpha(i, 1);
            q.paint(i, "inkSoft", "hair", 0.4);
          } else q.hide(i);
        }
      }
    }

    // Magnified 4-tap conv / head prep zone on the right
    for (let h = 0; h < NKV; h++) {
      for (let s = 0; s < 2; s++) {
        for (let c = 0; c < W - 1; c++) {
          const i = (h * 2 + s) * (W - 1) + c;
          win.set(i, xe + 0.45 + c * CELL, s === 0 ? kY() : vY(), headZ(h), CELL * 0.82, KVH * 0.9, 0.14);
          win.alpha(i, 1);
          win.paint(i, sliding() ? "ochre" : "inkSoft", "hair", 0.4);
        }
        for (let r = 0; r < 16; r++) {
          const i = (h * 2 + s) * 16 + r;
          if (r < R) {
            fresh.set(i, xe + 0.45 + (W - 1 + r) * CELL, s === 0 ? kY() : vY(), headZ(h), CELL * 0.82, KVH * 0.9, 0.14);
            fresh.alpha(i, 1);
            fresh.paint(i, "slab", "hair", 0.5);
          } else fresh.hide(i);
        }
      }
    }

    const ox = xe + 0.45 + (W - 1 + R) * CELL + 0.8;
    for (let r = 0; r < 16; r++) {
      if (r < R) {
        out.set(r, ox + r * 0.13, 0, 0, 0.09, 2.2, 0.12);
        out.alpha(r, 1);
        out.paint(r, "slab", "hair", 0.5);
      } else out.hide(r);
    }

    lastLitRow = -2;
    lastPartA = -1;
    const zones: GeoZone[] = [
      { min: [x0, vY() - KVH / 2, headZ(NKV - 1) - 0.15], max: [xe, kY() + KVH / 2, headZ(0) + 0.15], padPx: 2 },
      { min: [x0 - 3.3, kY() - KVH / 2, headZ(NKV - 1) - 0.15], max: [x0 - 0.6, kY() + KVH / 2, headZ(0) + 0.15], padPx: 2 },
      { min: [xe + 0.35, vY() - KVH / 2, headZ(NKV - 1) - 0.15], max: [xe + 0.45 + (W - 1 + R) * CELL + 0.1, kY() + KVH / 2, headZ(0) + 0.15], padPx: 2 },
      { min: [ox - 0.1, -1.15, -0.15], max: [ox + Math.max(1, R) * 0.13 + 0.1, 1.15, 0.15], padPx: 2 },
    ];
    ctx.labels.setGeoZones(zones);
    relabel(ox);
  }

  function relabel(ox: number) {
    const m = meta();
    const zTop = headZ(0);
    L.title.setHtml(
      `KV cache <span class="n">[${NKV} × ${fmtInt(attended())} × ${HD}]</span> bf16 · layer ${layer()} · ${
        sliding() ? "sliding (window 1,024)" : "global (full)"
      }`,
    );
    L.title.setAt([(x0 + xe) / 2, kY() + KVH / 2 + 0.6 + ey * 0.3, zTop], [0, 1.35, 0]);
    L.blocks.setHtml(`<span class="n">${m.nb}</span> blocks × <span class="n">${fmtInt(m.chunk)}</span> keys · 16-key tiles`);
    L.blocks.setAt([(x0 + xe) / 2, vY() - KVH / 2, headZ(NKV - 1)], [0.4, -0.7, 0]);

    const qCenter = x0 - 0.65 - (GROUP * rows() * Math.min(0.12, 2.6 / (GROUP * rows()))) / 2;
    L.q.setHtml(`q <span class="n">[${rows()} × 24 × 128]</span> · 3 Q/KV`);
    L.q.setAt([qCenter, kY() - KVH / 2 - 0.1, headZ(NKV - 1)], [0, -1.1, 0]);

    const pm = prepMode(sliding(), ctx.round().effectiveAfter);
    L.win.setHtml(pm.winLabel(rows()));
    L.win.setAt([xe + 0.45 + 1.5 * CELL, kY() + KVH / 2 + 0.1, zTop], [0.2, 1.15, 0]);

    L.part.setHtml(`pass 1 → (o<sub>b</sub>, m<sub>b</sub>, l<sub>b</sub>) per block`);
    L.part.show(packed());
    // Clear vertical offset so label is never buried behind KV blocks (f_113)
    L.part.setAt([blockX[0]?.x ?? x0, kY() + KVH / 2 + 0.55 + ey * 0.3, headZ(NKV - 1)], [-0.6, 1.15, 0]);

    const outPrefix =
      dispatch().mode === "gemm" ? "GEMM out" : dispatch().mode === "packed" ? "pass 2" : "vector SDPA";
    L.out.setHtml(`${outPrefix} → σ(gate)·o <span class="n">[${rows()} × 3,072]</span>`);
    L.out.setAt([ox + (rows() - 1) * 0.065, 1.15, 0], [0, 1.0, 0]);

    L.status.setHtml(reason());
    L.status.el.classList.toggle("acc-teal", packed());
    L.status.el.classList.toggle("acc-crimson", !packed());
    L.status.setAt([(x0 + xe) / 2, vY() - KVH / 2, headZ(NKV - 1)], [0, -1.7, 0]);
  }

  function frame(t: number) {
    const plan = ctx.plan();
    const v = plan.visits.find((x) => x.layer === layer()) ?? plan.visits[0]!;
    const span = Math.max(1e-6, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0);
    const p = clamp01((t - v.t0) / span);
    const R = rows();
    const m = meta();
    const isPacked = packed();
    const prepEnd = 0.2;
    const p1End = 0.78;
    lines.begin();

    if (p < prepEnd) {
      const f = p / prepEnd;
      const r = Math.min(R - 1, Math.floor(f * R));
      const cx = xe + 0.45 + (r + 1.5) * CELL;
      for (let h = 0; h < NKV; h++) {
        lines.box(cx, kY(), headZ(h), W * CELL, KVH + 0.08, 0.26, ctx.round().effectiveAfter ? "ochre" : "crimson", 0.9);
        lines.box(cx, vY(), headZ(h), W * CELL, KVH + 0.08, 0.26, ctx.round().effectiveAfter ? "ochre" : "crimson", 0.9);
      }
      paintFresh(r);
    } else paintFresh(R);

    let litRow = -1;
    let activeBlk = -1;
    const isGemm = dispatch().mode === "gemm";
    if (p >= prepEnd && p < p1End) {
      const f = (p - prepEnd) / (p1End - prepEnd);
      if (isPacked) {
        for (let h = 0; h < NKV; h++) {
          for (let b = 0; b < m.nb; b++) {
            const bx = blockX[b]!;
            const x = bx.x - bx.w / 2 + f * bx.w;
            lines.seg(x, kY() + KVH / 2 + 0.05, headZ(h), x, vY() - KVH / 2 - 0.05, headZ(h), "teal", 0.95);
          }
        }
        litRow = 99;
        setPartials(f);
      } else if (isGemm) {
        // Batched MLX GEMM (R > 12 or R > 8 outside packed): all rows multiply across KV tiles together
        activeBlk = Math.min(m.nb - 1, Math.floor(f * m.nb));
        const bx = blockX[activeBlk]!;
        for (let h = 0; h < NKV; h++) {
          lines.box(bx.x, 0, headZ(h), bx.w * 0.96, kY() - vY() + KVH + 0.14, 0.34, "ochre", 0.72);
        }
        litRow = 99;
        setPartials(0);
      } else {
        // 3R logical passes across (Q head, row)
        const totalPasses = GROUP * R;
        const pf = f * totalPasses;
        litRow = Math.min(R - 1, Math.floor(pf / GROUP));
        const fx = pf - Math.floor(pf);
        const x = x0 + fx * total;
        activeBlk = Math.min(m.nb - 1, Math.floor(fx * m.nb));
        for (let h = 0; h < NKV; h++) {
          lines.seg(x, kY() + KVH / 2 + 0.05, headZ(h), x, vY() - KVH / 2 - 0.05, headZ(h), "crimson", 0.95);
        }
        setPartials(0);
      }
    } else if (p >= p1End) {
      setPartials(isPacked ? 1 : 0);
      const f = (p - p1End) / (1 - p1End);
      // Connect ALL m.nb partials cleanly into out center
      for (let r = 0; r < R; r++) {
        out.center(r, _vB);
        for (let h = 0; h < NKV; h++) {
          if (isPacked) {
            for (let b = 0; b < m.nb; b++) {
              part.center(h * PACKED_BLOCKS + b, _vA);
              lines.seg(_vA.x, _vA.y, _vA.z, _vB.x, _vB.y, _vB.z, "teal", 0.16 * f + 0.08);
            }
          } else {
            q.center(h * GROUP * 16 + r, _vA);
            lines.seg(_vA.x, _vA.y, _vA.z, _vB.x, _vB.y, _vB.z, isGemm ? "ochre" : "crimson", 0.2 * f + 0.1);
          }
        }
      }
      litRow = -1;
    } else setPartials(0);

    paintQueries(litRow);
    paintKVActive(p >= prepEnd && p < p1End ? activeBlk : -1);
    paintOut(p >= p1End);
    lines.end();
  }

  let lastKVBlk = -2;
  function paintKVActive(blk: number) {
    if (blk === lastKVBlk) return;
    lastKVBlk = blk;
    const nb = meta().nb;
    for (let h = 0; h < NKV; h++) {
      for (let b = 0; b < nb; b++) {
        const on = blk === b;
        for (let s = 0; s < 2; s++) {
          const i = (h * PACKED_BLOCKS + b) * 2 + s;
          kv.alpha(i, on ? 0.34 : 0.11);
          kv.paint(i, on ? "teal" : "slab", "hair", on ? 0.8 : 0.45);
        }
      }
    }
  }

  function paintQueries(litRow: number) {
    if (litRow === lastLitRow) return;
    lastLitRow = litRow;
    const R = rows();
    for (let h = 0; h < NKV; h++) {
      for (let j = 0; j < GROUP; j++) {
        for (let r = 0; r < R; r++) {
          const on = litRow === 99 || litRow === r;
          q.paint((h * GROUP + j) * 16 + r, on ? "teal" : "inkSoft", on ? "ink" : "hair", 0.4);
        }
      }
    }
  }

  let freshLit = -1;
  function paintFresh(upTo: number) {
    if (upTo === freshLit) return;
    freshLit = upTo;
    const R = rows();
    for (let h = 0; h < NKV; h++) {
      for (let s = 0; s < 2; s++) {
        for (let r = 0; r < R; r++) fresh.paint((h * 2 + s) * 16 + r, r < upTo ? "teal" : "slab", "hair", 0.5);
      }
    }
  }

  function setPartials(f: number) {
    const a = Math.round(f * 10) / 10;
    if (a === lastPartA) return;
    lastPartA = a;
    const nb = meta().nb;
    for (let h = 0; h < NKV; h++) for (let b = 0; b < nb; b++) part.alpha(h * PACKED_BLOCKS + b, a > 0 ? 0.3 + 0.7 * a : 0);
  }

  let outLit = false;
  function paintOut(on: boolean) {
    if (on === outLit) return;
    outLit = on;
    for (let r = 0; r < rows(); r++) out.paint(r, on ? "teal" : "slab", "hair", 0.5);
  }

  function describeField(field: string, index: number, sNow: State, metaNow?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(sNow, metaNow);
    const lNum = parseLayer(metaNow ? metaNow.opt("packed-attn", "layer", "3") : sNow.opts["packed-attn.layer"]);
    const isSl = !(MODEL.globalLayers as readonly number[]).includes(lNum);
    const kVal = Number((metaNow ? metaNow.opt("packed-attn", "keys", "512") : sNow.opts["packed-attn.keys"]) ?? "512");
    const R = rm.activeWidth;
    const d = resolvePackedAttn(R, kVal, rm.effectiveAfter, isSl);
    const att = d.attendedKeys;
    const m = packedMeta(att);
    const pm = prepMode(isSl, rm.effectiveAfter);

    if (field === "kv") {
      if (index >= NKV * PACKED_BLOCKS * 2) return null;
      const side = index % 2;
      const hb = Math.floor(index / 2);
      const h = Math.floor(hb / PACKED_BLOCKS);
      const b = hb % PACKED_BLOCKS;
      if (h >= NKV || b >= m.nb) return null;
      const k0 = b * m.chunk;
      const k1 = Math.min(att, k0 + m.chunk) - 1;
      const n = k1 - k0 + 1;
      const pathLabel = d.mode === "gemm" ? "GEMM path" : d.mode === "packed" ? "Pass 1 TG" : "Vector SDPA";
      const vecPasses = d.passes ?? d.qRowsPerKv;
      const pathVal =
        d.mode === "gemm"
          ? `MLX batched GEMM · R=${R} rows, ${att} keys`
          : d.mode === "packed"
            ? `head ${h}, block ${b}: ${d.sgs} SGs × 32, rows ${d.qRowsPerKv}`
            : `${vecPasses}× individual head-row sweeps (packed inactive)`;
      return {
        title: `${side === 0 ? "K" : "V"} cache · KV head ${h} · block ${b}/${m.nb}`,
        rows: [
          ["Keys", `${fmtInt(k0)}–${fmtInt(k1)} (${fmtInt(n)}, ${Math.ceil(n / PACKED_TILE)} tiles of 16)`],
          ["Shape", `[${fmtInt(n)} × ${HD}] bf16`],
          ["Bytes", `${fmtInt(n * HD * 2)} B`],
          ["Q heads", `${GROUP * h}–${GROUP * h + 2} (3:1 grouping)`],
          [pathLabel, pathVal],
        ],
        eq: EQ(d.mode === "gemm" ? "gemm" : d.mode === "vector" ? "vector" : side === 0 ? "s" : "v", isSl, vecPasses, rm.effectiveAfter, R),
      };
    }

    if (field === "q") {
      if (index >= NH * 16) return null;
      const r = index % 16;
      const hj = Math.floor(index / 16);
      const h = Math.floor(hj / GROUP);
      const j = hj % GROUP;
      if (h >= NKV || r >= R) return null;
      const vecPasses = d.passes ?? d.qRowsPerKv;
      const rowRole = d.mode === "gemm" ? "Batched row" : d.mode === "packed" ? "Packed row" : "Vector sweep";
      const rowDetail =
        d.mode === "gemm"
          ? `row ${r} of ${R} in batched GEMM`
          : d.mode === "packed"
            ? `${j * R + r} of ${d.qRowsPerKv} for this KV head`
            : `head ${h * GROUP + j}, token ${r} (pass ${j * R + r + 1} of ${vecPasses})`;
      return {
        title: `q · row ${r} · Q head ${h * GROUP + j}`,
        rows: [
          ["Shape", `[${HD}] bf16, from q [1, R, 24, 128]`],
          ["KV head", `${h} (shared by Q heads ${h * GROUP}–${h * GROUP + 2})`],
          [rowRole, rowDetail],
          ["Path", d.reason],
        ],
        eq: EQ(d.mode === "gemm" ? "gemm" : d.mode === "vector" ? "vector" : "s", isSl, vecPasses, rm.effectiveAfter, R),
      };
    }

    if (field === "win") {
      if (index >= NKV * 2 * (W - 1)) return null;
      const c = index % (W - 1);
      const hs = Math.floor(index / (W - 1));
      return {
        title: `${hs % 2 === 0 ? "k" : "v"}_win state · head ${Math.floor(hs / 2)} · slot ${c}`,
        rows: [
          ["Role", "W − 1 = 3 cached raw positions"],
          ["Tensor", `${hs % 2 === 0 ? "k" : "v"}_win [1, 3 + R, 1,024] fp32`],
          ["Kernel", pm.kernel],
          ["After conv", pm.afterConv],
        ],
        eq: EQ("sconv", isSl, d.passes ?? d.qRowsPerKv, rm.effectiveAfter, R),
      };
    }

    if (field === "fresh") {
      if (index >= NKV * 2 * 16) return null;
      const r = index % 16;
      const hs = Math.floor(index / 16);
      if (r >= R) return null;
      const isK = hs % 2 === 0;
      return {
        title: `New ${isK ? "key" : "value"} · row ${r} · KV head ${Math.floor(hs / 2)}`,
        rows: [
          ["Written by", pm.writtenBy],
          ["Norm / Clip", pm.afterConv],
          ["Output", `${isK ? "k" : "v"} [1, 8, R, 128] bf16`],
        ],
        eq: EQ("sconv", isSl, d.passes ?? d.qRowsPerKv, rm.effectiveAfter, R),
      };
    }

    if (field === "part") {
      if (d.mode !== "packed" || index >= NKV * PACKED_BLOCKS) return null;
      const h = Math.floor(index / PACKED_BLOCKS);
      const b = index % PACKED_BLOCKS;
      if (h >= NKV || b >= m.nb) return null;
      const rp = d.sgs * 8;
      return {
        title: `Pass 1 partials · head ${h} · block ${b}`,
        rows: [
          ["o part", `[${rp} × ${HD}] fp32`],
          ["m, l", `[${rp}] fp32 each (running max, sum)`],
          ["Bytes", `${fmtInt(rp * HD * 4 + 2 * rp * 4)} B`],
          ["Grid", `(${NKV} × 32 × ${d.sgs}, 1, ${m.nb})`],
        ],
        eq: EQ("part", isSl, d.passes ?? d.qRowsPerKv, rm.effectiveAfter, R),
      };
    }

    if (field === "out") {
      if (index >= R) return null;
      const vecPasses = d.passes ?? d.qRowsPerKv;
      return {
        title: `Attention output · row ${index}`,
        rows: [
          ["Shape", "[24 × 128] = [3,072] bf16"],
          [
            d.mode === "gemm" ? "GEMM path" : d.mode === "vector" ? "Vector SDPA" : "Pass 2",
            d.mode === "gemm"
              ? `MLX batched GEMM (${R > PACKED_MAX_ROWS ? "R > 12" : `R = ${R} > ${VECTOR_ROWS}, < ${d.minKeys} keys`})`
              : d.mode === "vector"
                ? `${vecPasses}× individual head-row sweeps`
                : `grid (128, ${GROUP * R}, 8): merge ${m.nb} blocks + sink e^{sk-m} + σ(gate)`,
          ],
        ],
        eq: EQ(d.mode === "gemm" ? "gemmOut" : d.mode === "vector" ? "vectorOut" : "merge", isSl, vecPasses, rm.effectiveAfter, R),
      };
    }

    return null;
  }

  function wire() {
    kv.describe = (i) => describeField("kv", i, st);
    q.describe = (i) => describeField("q", i, st);
    win.describe = (i) => describeField("win", i, st);
    fresh.describe = (i) => describeField("fresh", i, st);
    part.describe = (i) => describeField("part", i, st);
    out.describe = (r) => describeField("out", r, st);
  }

  return {
    id: "packed-attn",
    title: "Packed attention & fused KV-sconv head prep",
    tab: "Packed attention",
    options: [
      {
        key: "keys",
        label: "Cache keys",
        def: "512",
        values: [
          { v: "64", label: "64" },
          { v: "512", label: "512" },
          { v: "1024", label: "1,024" },
          { v: "4096", label: "4,096" },
        ],
      },
      {
        key: "layer",
        label: "Layer",
        def: "3",
        values: [
          { v: "3", label: "3 · sliding" },
          { v: "5", label: "5 · global" },
        ],
        match(s) {
          const l = parseLayer(s.opts["packed-attn.layer"]);
          return l === 3 ? "3" : l === 5 ? "5" : "";
        },
        activeNote(s) {
          const l = parseLayer(s.opts["packed-attn.layer"]);
          if (l === 3 || l === 5) return null;
          const isSl = !(MODEL.globalLayers as readonly number[]).includes(l);
          return `Active: L${l} (${isSl ? "sliding" : "global"})`;
        },
      },
    ],
    views: [
      { name: "Overview", pos: [4.2, 9.6, 35.5], target: [0.4, -0.2, 0] },
      { name: "Key blocks", pos: [2, 6, 13.5], target: [-0.6, 0.4, 0] },
      { name: "Query groups", pos: [-3.5, 4, 10.5], target: [-5.6, 0.5, 0] },
      { name: "sconv window", pos: [8.5, 3, 10], target: [4.2, 0, 0] },
      { name: "End on", pos: [-19, 3, 2], target: [0, 0, 0] },
    ],
    window(plan, s) {
      const l = parseLayer(s.opts["packed-attn.layer"]);
      const v = plan.visits.find((x) => x.layer === l) ?? plan.visits[0]!;
      return [v.t0, inclusiveWindowEnd(v.t0, v.tAttn)];
    },
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-3.4);
      kv = c.field({ count: NKV * PACKED_BLOCKS * 2, name: "kv", edgeOpacity: 0.45 });
      q = c.field({ count: NKV * GROUP * 16, name: "q", opaque: true, edgeOpacity: 0.4 });
      win = c.field({ count: NKV * 2 * (W - 1), name: "win", opaque: true });
      fresh = c.field({ count: NKV * 2 * 16, name: "fresh", opaque: true });
      part = c.field({ count: NKV * PACKED_BLOCKS, name: "part", opaque: true });
      out = c.field({ count: 16, name: "out", opaque: true });
      lines = c.lines(2048);
      L.title = c.labels.add({ html: "", at: [0, 0, 0], cls: "t", priority: 10 });
      L.blocks = c.labels.add({ html: "", at: [0, 0, 0], priority: 7 });
      L.q = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "r" });
      L.win = c.labels.add({ html: "", at: [0, 0, 0], priority: 6, accent: "ochre" });
      L.part = c.labels.add({ html: "", at: [0, 0, 0], priority: 6.5, accent: "ochre", cls: "m" });
      L.out = c.labels.add({ html: "", at: [0, 0, 0], priority: 6 });
      L.status = c.labels.add({ html: "", at: [0, 0, 0], priority: 9 });
      wire();
    },
    sync(s, ch) {
      st = s;
      const has = (k: Key) => ch === null || ch.has(k);
      if (has("explode") || has("after") || has("R") || has("preset") || has("opts")) {
        ez = smooth(0, 0.4, s.explode);
        ey = smooth(0.3, 0.7, s.explode);
        ex = smooth(0.6, 1, s.explode);
        freshLit = -1;
        outLit = false;
        lastKVBlk = -2;
        layout();
      }
    },
    frame(_dt, t) {
      frame(t);
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const rm = roundFor(s, meta);
      const l = parseLayer(s.opts["packed-attn.layer"]);
      const k = Number(s.opts["packed-attn.keys"] ?? "512");
      const isSl = !(MODEL.globalLayers as readonly number[]).includes(l);
      const R = rm.activeWidth;
      const d = resolvePackedAttn(R, k, rm.effectiveAfter, isSl);
      const v = plan ? plan.visits.find((x) => x.layer === l) ?? plan.visits[0]! : null;
      const span = v ? Math.max(1e-6, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0) : 1;
      const p = v ? clamp01((t - v.t0) / span) : 0;
      const hot: Hot =
        p < 0.2
          ? "sconv"
          : d.mode === "gemm"
            ? p < 0.78
              ? "gemm"
              : "gemmOut"
            : d.mode === "vector"
              ? p < 0.78
                ? "vector"
                : "vectorOut"
              : p < 0.78
                ? "part"
                : "merge";
      const vecPasses = d.passes ?? d.qRowsPerKv;
      const label =
        hot === "sconv"
          ? "Head prep"
          : hot === "gemm"
            ? R > PACKED_MAX_ROWS
              ? "MLX GEMM (R>12)"
              : `MLX GEMM (R=${R})`
            : hot === "gemmOut" || hot === "vectorOut"
              ? "Gate & BF16 cast"
              : hot === "vector"
                ? `Vector SDPA (${vecPasses}×)`
                : hot === "part"
                  ? "Pass 1 (tiles)"
                  : "Pass 2 (merge)";
      return { label, html: EQ(hot, isSl, vecPasses, rm.effectiveAfter, R) };
    },
    objects(s, metaCtx?: SceneMetaCtx): SceneObjectRef[] {
      const rm = roundFor(s, metaCtx);
      const l = parseLayer(metaCtx ? metaCtx.opt("packed-attn", "layer", "3") : s.opts["packed-attn.layer"]);
      const k = Number((metaCtx ? metaCtx.opt("packed-attn", "keys", "512") : s.opts["packed-attn.keys"]) ?? "512");
      const isSl = !(MODEL.globalLayers as readonly number[]).includes(l);
      const d = resolvePackedAttn(rm.activeWidth, k, rm.effectiveAfter, isSl);
      const list: SceneObjectRef[] = [
        { label: "K cache (head 0, blk 0)", field: "kv", index: 0 },
        { label: "Query q (row 0, Q head 0)", field: "q", index: 0 },
        { label: "k_win 4-tap window", field: "win", index: 0 },
      ];
      if (d.mode === "packed") list.push({ label: "Pass 1 partial (head 0, blk 0)", field: "part", index: 0 });
      list.push({ label: "Attention out[0]", field: "out", index: 0 });
      return list;
    },
    describeObject(field, index, s, metaCtx?: SceneMetaCtx) {
      return describeField(field, index, s, metaCtx);
    },
    phaseLabel(t, s, metaCtx?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? metaCtx?.plan();
      const rm = roundFor(s, metaCtx);
      const l = parseLayer(metaCtx ? metaCtx.opt("packed-attn", "layer", "3") : s.opts["packed-attn.layer"]);
      const k = Number((metaCtx ? metaCtx.opt("packed-attn", "keys", "512") : s.opts["packed-attn.keys"]) ?? "512");
      const isSl = !(MODEL.globalLayers as readonly number[]).includes(l);
      const R = rm.activeWidth;
      const d = resolvePackedAttn(R, k, rm.effectiveAfter, isSl);
      const pm = prepMode(isSl, rm.effectiveAfter);
      const v = plan ? plan.visits.find((x) => x.layer === l) ?? plan.visits[0]! : null;
      const span = v ? Math.max(1e-6, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0) : 1;
      const p = v ? clamp01((t - v.t0) / span) : 0;
      if (p < 0.2) return pm.event1;
      if (d.mode === "gemm") {
        if (p < 0.45) return "2 · MLX batched GEMM Q·Kᵀ/√128";
        if (p < 0.78) return "3 · Softmax + rel_pos · V";
        return "4 · σ(gate) · bf16(O)";
      }
      if (d.mode === "vector") {
        const vecPasses = d.passes ?? d.qRowsPerKv;
        if (p < 0.45) return `2 · Vector SDPA sweep 1..${vecPasses}`;
        if (p < 0.78) return `3 · Repeat KV reads (${vecPasses}×)`;
        return "4 · σ(gate) · bf16(O)";
      }
      if (p < 0.45) return "2 · Pass 1 KV sweep (1 pass)";
      if (p < 0.78) return "3 · Pass 1 FP32 partials (o,m,l)";
      return "4 · Pass 2 bf16(σ(gate)·bf16(N/D))";
    },
    events(plan, s, metaCtx?: SceneMetaCtx) {
      const rm = roundFor(s, metaCtx);
      const l = parseLayer(metaCtx ? metaCtx.opt("packed-attn", "layer", "3") : s.opts["packed-attn.layer"]);
      const k = Number((metaCtx ? metaCtx.opt("packed-attn", "keys", "512") : s.opts["packed-attn.keys"]) ?? "512");
      const isSl = !(MODEL.globalLayers as readonly number[]).includes(l);
      const v = plan.visits.find((x) => x.layer === l) ?? plan.visits[0]!;
      const span = Math.max(1e-6, inclusiveWindowEnd(v.t0, v.tAttn) - v.t0);
      const R = rm.activeWidth;
      const d = resolvePackedAttn(R, k, rm.effectiveAfter, isSl);
      const pm = prepMode(isSl, rm.effectiveAfter);
      if (d.mode === "gemm") {
        return [
          { start: v.t0, t: v.t0, label: pm.event1 },
          { start: v.t0 + span * 0.2, t: v.t0 + span * 0.25, label: "2 · MLX batched GEMM Q·Kᵀ/√128" },
          { start: v.t0 + span * 0.45, t: v.t0 + span * 0.55, label: "3 · Softmax + rel_pos · V" },
          { start: v.t0 + span * 0.78, t: v.t0 + span * 0.84, label: "4 · σ(gate) · bf16(O)" },
        ];
      }
      if (d.mode === "vector") {
        const vecPasses = d.passes ?? d.qRowsPerKv;
        return [
          { start: v.t0, t: v.t0, label: pm.event1 },
          { start: v.t0 + span * 0.2, t: v.t0 + span * 0.25, label: `2 · Vector SDPA sweep 1..${vecPasses}` },
          { start: v.t0 + span * 0.45, t: v.t0 + span * 0.55, label: `3 · Repeat KV reads (${vecPasses}×)` },
          { start: v.t0 + span * 0.78, t: v.t0 + span * 0.84, label: "4 · σ(gate) · bf16(O)" },
        ];
      }
      return [
        { start: v.t0, t: v.t0, label: pm.event1 },
        { start: v.t0 + span * 0.2, t: v.t0 + span * 0.25, label: "2 · Pass 1 KV sweep (1 pass)" },
        { start: v.t0 + span * 0.45, t: v.t0 + span * 0.55, label: "3 · Pass 1 FP32 partials (o,m,l)" },
        { start: v.t0 + span * 0.78, t: v.t0 + span * 0.84, label: "4 · Pass 2 bf16(σ(gate)·bf16(N/D))" },
      ];
    },
    caption(s, metaCtx?: SceneMetaCtx) {
      const rm = roundFor(s, metaCtx);
      const l = parseLayer(s.opts["packed-attn.layer"]);
      const isSliding = !(MODEL.globalLayers as readonly number[]).includes(l);
      const k = Number(s.opts["packed-attn.keys"] ?? "512");
      const R = rm.activeWidth;
      const dBefore = resolvePackedAttn(R, k, false, isSliding);
      const dAfter = resolvePackedAttn(R, k, true, isSliding);
      const dCur = resolvePackedAttn(R, k, rm.effectiveAfter, isSliding);
      const bytes = dCur.attendedKeys * NKV * HD * 2 * 2;
      const modeCell = (d: ReturnType<typeof resolvePackedAttn>) =>
        d.mode === "gemm"
          ? { val: `<span class="hl">MLX GEMM</span> · tiled (unmodelled)`, src: "derived" }
          : d.mode === "packed"
            ? { val: `<span class="hl">packed</span> · ${fmtBytes(bytes)}`, src: "logical" }
            : { val: `<span class="bad">${d.passes}× vector SDPA</span> · ${fmtBytes(bytes * (d.passes ?? d.qRowsPerKv))}`, src: "logical" };
      const bCell = modeCell(dBefore);
      const aCell = modeCell(dAfter);
      const activeSummary =
        dCur.mode === "gemm"
          ? R > PACKED_MAX_ROWS
            ? `MLX batched GEMM (R &gt; ${PACKED_MAX_ROWS})`
            : `MLX batched GEMM (R=${R} &gt; ${VECTOR_ROWS}, &lt; ${fmtInt(dCur.minKeys)} keys)`
          : dCur.mode === "packed"
            ? `1-pass packed SDPA (3–12 rows)`
            : `${dCur.passes}× stock vector SDPA`;
      const qLead =
        R > VECTOR_ROWS
          ? `With R=${R} (&gt; ${VECTOR_ROWS}-row MLX vector SDPA limit), non-packed paths use <b>MLX matmul/GEMM</b> rather than scalar vector sweeps.`
          : `With 3 Q heads per KV head, vector SDPA (R ≤ ${VECTOR_ROWS}) reads K+V <b>${dCur.qRowsPerKv}×</b>.`;
      const takeaway =
        dCur.mode === "gemm"
          ? R > PACKED_MAX_ROWS
            ? `At R=${R} (&gt; 12 rows), Turbo switches to MLX batched GEMM rather than the packed kernel (which caps at 12 rows), matching Before and After without scalar KV-sweep byte estimates.`
            : `At R=${R} (&gt; ${VECTOR_ROWS}-row MLX vector limit) and ${fmtInt(dCur.attendedKeys)} keys (&lt; 1,024), Before falls back to MLX's tiled matmul/GEMM path while After's lowered ≥64-key floor still activates 1-pass packed SDPA (${fmtBytes(bytes)}).`
          : dCur.mode === "packed" && dBefore.mode === "gemm"
            ? `At R=${R} (${PACKED_MIN_ROWS}–${PACKED_MAX_ROWS} rows, &gt; ${VECTOR_ROWS}-row vector limit) and ${fmtInt(dCur.attendedKeys)} keys (64–1,023), Before falls back to MLX batched GEMM while After's ≥64-key floor engages 1-pass packed SDPA (${fmtBytes(bytes)}).`
            : dCur.mode === "vector"
              ? `Below ${PACKED_MIN_ROWS} rows or ${dCur.minKeys} keys, the active path executes ${dCur.passes}× stock vector SDPA sweeps (packing engages at 3–12 rows and ≥ 64 keys in Turbo).`
              : dBefore.mode === "packed"
                ? `At ${fmtInt(dCur.attendedKeys)} attended keys (≥ 1,024), both stock and Turbo already use 1-pass packed SDPA (${fmtBytes(bytes)}); lowering the floor to 64 keys pays off on shorter contexts (64–1,023 keys).`
                : `At ${fmtInt(dCur.attendedKeys)} keys (64–1,023), lowering packed attention's floor 1,024 → 64 turns ${dBefore.passes}× stock vector sweeps (${fmtBytes(bytes * (dBefore.passes ?? dBefore.qRowsPerKv))}) into 1 shared pass (${fmtBytes(bytes)}).`;
      return `<h2>4 · Packed attention</h2>
<p><b>Question:</b> How do ${R} rows avoid re-reading the KV cache? ${qLead} Active path: <b>${activeSummary}</b>.</p>
<table><tbody>
<tr><td>Keys attended${isSliding ? " (window)" : ""}</td><td class="r">${fmtInt(dCur.attendedKeys)}</td><td class="s">derived</td></tr>
<tr><td>Q rows / KV · SGs</td><td class="r">${dCur.qRowsPerKv} · ${dCur.sgs}</td><td class="s">derived</td></tr>
<tr><td>K + V (1 pass)</td><td class="r">${fmtBytes(bytes)}</td><td class="s">derived</td></tr>
<tr><td>Before (floor ≥1,024)</td><td class="r">${bCell.val}</td><td class="s">${bCell.src}</td></tr>
<tr><td>After (floor ≥64 · ${isSliding ? "fused" : "dyn"})</td><td class="r">${aCell.val}</td><td class="s">${aCell.src}</td></tr>
</tbody></table>
<p class="m takeaway"><b>Takeaway:</b> ${takeaway}</p>
<details class="more"><summary>Global vs sliding prep & M4 Pro timings</summary>
<p class="m">Sliding layers use fused_kv_sconv_head_prep ((Σw·k+k)/√5, K clip 22.627, V RMSNorm). Global layers use DynamicShortConvolution (/3) + fused_head_prep_strided (log_scaling >8,192). M4 Pro comments: 3–4 rows ≥1,024 keys +3–5%, 9–12 rows 2,600 keys −3 ms; stops at 12 rows. Logical reads exclude physical L2/SLC cache hits.</p>
</details>`;
    },
  };
}
