import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { config, type Key, type State } from "../core/state";
import { EXP12, MXFP8, NVFP4, NVFP4_MXFP8_RATIO, expertBytes, fmtInt } from "../data/facts";
import { buildRoundModel } from "../data/roundModel";
import { clamp01, lerp, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule } from "./types";

// Scene 6 — Quantization speed ceiling (Exp 12):
// Requantizing layers 20–23 from MXFP8 (8b gs32) to NVFP4 (4b gs16) cuts round time −3.4% (35.74 → 34.53 ms),
// but quantization noise lowers draft acceptance −9.3% (3.89 → 3.53 tok/rd), dropping net speed −6.1%
// and breaching the 0.50% M=1 perplexity gate (+0.262% → +0.532%, +0.270 pp) and failing code_07 (21/22 tasks).

const CUBE_X0 = -8.4;
const EQ_X0 = 1.0;
const TOK_W = 0.88;
const MS_SCALE = 0.115;
const TPS_SCALE = 0.036;
const PPL_SCALE = 7.0;

// Clean true-math vertical stack: Numerator (tokens) ON TOP, Division Bar, Denominator (seconds), = Quotient (tok/s), Perplexity Gate
const Y_NUM = 3.2; // Numerator: accepted tokens / round
const Y_DIV = 2.15; // Fraction rule
const Y_DEN = 1.25; // Denominator: seconds / round
const Y_RES = -0.65; // = Quotient: tokens/s
const Y_PPL = -3.35; // Perplexity gate meter

export function quantCeilingScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let plates: BoxField; // 4 × 128 expert plates
  let ghost: BoxField; // 4 outlines of MXFP8 depth
  let bars: BoxField; // 0/1 denom (ms), 2/3 result (tok/s), 4/5 ppl, 6 gate line
  let toks: BoxField; // 0..3 MXFP8 tokens, 4..7 NVFP4 tokens, 8..11 speculative noise packets peeling off
  let lines: LineBatch;
  const L = {} as {
    cubes: Label;
    saved: Label;
    tok: Label;
    ms: Label;
    tps: Label;
    ppl: Label;
    verdict: Label;
  };
  let ez = 0;
  let ey = 0;

  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx) =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  // Bind through RoundModel so Exp 12 Before (MXFP8 control arm) matches every other scene
  const nv = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).l2023Effective === "nvfp4";
  const fmt = (sNow: State = st, metaNow?: SceneMetaCtx) => (nv(sNow, metaNow) ? NVFP4 : MXFP8);

  function layout() {
    const d8 = 2.25;
    // Exact packed+scale ratio: (0.5 + 1/16) / (1 + 1/32) = 6/11 (0.5455x)
    const depth = nv() ? d8 * NVFP4_MXFP8_RATIO : d8;
    const pitch = depth / 128;
    for (let l = 0; l < 4; l++) {
      const cx = CUBE_X0 + l * lerp(2.15, 2.6, ey);
      const spread = lerp(1, 2.5, ez);
      for (let e = 0; e < 128; e++) {
        const i = l * 128 + e;
        const z = (e - 63.5) * pitch * spread;
        const landmark = e % 16 === 0;
        const hotSample = e === 24 || e === 72 || e === 104;
        plates.set(i, cx, 0, z, 1.68, 2.35, pitch * (hotSample ? 1.8 : 0.9));
        plates.alpha(i, hotSample ? (nv() ? 0.72 : 0.55) : landmark ? 0.14 : 0.015);
        plates.paint(
          i,
          hotSample ? (nv() ? "crimson" : "teal") : "slab",
          hotSample ? "ink" : landmark ? "inkSoft" : "hair",
          hotSample ? 0.9 : landmark ? 0.7 : 0,
        );
      }
      ghost.set(l, cx, 0, 0, 1.74, 2.42, d8 * spread);
      ghost.alpha(l, nv() ? 0.05 : 0);
      ghost.paint(l, "slab", "muted", nv() ? 0.9 : 0);
    }

    const rows = [
      { y: Y_DEN, a: EXP12.mxfp8.ms.v * MS_SCALE, b: EXP12.nvfp4.ms.v * MS_SCALE },
      { y: Y_RES, a: EXP12.mxfp8.tps.v * TPS_SCALE, b: EXP12.nvfp4.tps.v * TPS_SCALE },
      { y: Y_PPL, a: EXP12.mxfp8.ppl.v * PPL_SCALE, b: EXP12.nvfp4.ppl.v * PPL_SCALE },
    ];
    rows.forEach((r, k) => {
      const sel = nv() ? r.b : r.a;
      const oth = nv() ? r.a : r.b;
      bars.set(2 * k, EQ_X0 + sel / 2, r.y, 0, sel, 0.4, 0.42);
      bars.alpha(2 * k, 1);
      const role = k === 2 ? (nv() ? "crimson" : "teal") : k === 1 && nv() ? "crimson" : k === 0 && nv() ? "teal" : "inkSoft";
      bars.paint(2 * k, role, "ink", 0.65);

      bars.set(2 * k + 1, EQ_X0 + oth / 2, r.y - 0.4, 0, oth, 0.16, 0.42);
      bars.alpha(2 * k + 1, 0.2);
      bars.paint(2 * k + 1, "slab", "muted", 0.8);
    });

    // Gate marker at +0.50%
    bars.set(6, EQ_X0 + EXP12.pplGate * PPL_SCALE, Y_PPL - 0.15, 0, 0.03, 1.15, 0.35);
    bars.alpha(6, 1);
    bars.paint(6, "crimson", "crimson", 1);

    // Numerator: accepted tokens / round (MXFP8 3.89 vs NVFP4 3.53)
    const sets = [EXP12.mxfp8.tokens.v, EXP12.nvfp4.tokens.v];
    sets.forEach((tk, s) => {
      const isSel = (s === 1) === nv();
      for (let i = 0; i < 4; i++) {
        const f = clamp01(tk - i);
        const j = s * 4 + i;
        const w = TOK_W * f;
        toks.set(j, EQ_X0 + i * (TOK_W + 0.06) + w / 2, Y_NUM - s * 0.38, 0, Math.max(0.01, w), isSel ? 0.28 : 0.12, 0.32);
        toks.alpha(j, f > 0 ? (isSel ? 1 : 0.2) : 0);
        toks.paint(j, isSel ? (nv() ? "crimson" : "teal") : "slab", "ink", isSel ? 0.65 : 0.3);
      }
    });

    const zones: GeoZone[] = [
      { min: [CUBE_X0 - 0.9, -1.25, -2.9], max: [CUBE_X0 + 3 * lerp(2.15, 2.6, ey) + 0.9, 1.25, 2.9], padPx: 2 },
      { min: [EQ_X0 - 0.05, Y_NUM - 0.55, -0.3], max: [EQ_X0 + 4.1, Y_NUM + 0.18, 0.3], padPx: 2 },
      { min: [EQ_X0 - 0.05, Y_DEN - 0.55, -0.3], max: [EQ_X0 + 4.4, Y_DEN + 0.24, 0.3], padPx: 2 },
      { min: [EQ_X0 - 0.05, Y_RES - 0.55, -0.3], max: [EQ_X0 + 4.4, Y_RES + 0.24, 0.3], padPx: 2 },
      { min: [EQ_X0 - 0.05, Y_PPL - 0.55, -0.3], max: [EQ_X0 + 4.2, Y_PPL + 0.42, 0.3], padPx: 2 },
    ];
    ctx.labels.setGeoZones(zones);
    relabel();
  }

  function relabel() {
    const f = fmt();
    const per = 128 * expertBytes(f);
    L.cubes.setHtml(
      `Layers 20–23 · <b>${f.label}</b> · ${f.bits}b ${f.elem}, ${f.scale}/${f.gs} · <span class="n">${((4 * per) / 1e9).toFixed(3)}</span> GB`,
    );
    L.cubes.setAt([CUBE_X0 + 3.2, 1.35, 0], [0, 0.95, 0]);

    L.saved.setHtml(
      nv()
        ? `−<span class="n">${EXP12.ramSavedGB.v.toFixed(3)}</span> GB RAM (0.545× depth) · outline = MXFP8`
        : `NVFP4 would save <span class="n">${EXP12.ramSavedGB.v.toFixed(3)}</span> GB (toggle NVFP4 or <kbd>B</kbd>)`,
    );
    L.saved.setAt([CUBE_X0 + 3.2, -1.3, 0], [0, -0.95, 0]);

    const ms = nv() ? EXP12.nvfp4.ms.v : EXP12.mxfp8.ms.v;
    const tk = nv() ? EXP12.nvfp4.tokens.v : EXP12.mxfp8.tokens.v;
    const tps = nv() ? EXP12.nvfp4.tps.v : EXP12.mxfp8.tps.v;
    const ppl = nv() ? EXP12.nvfp4.ppl.v : EXP12.mxfp8.ppl.v;

    L.tok.setHtml(`<b>Numerator:</b> accept/rd · <span class="n">${tk.toFixed(2)}</span>${nv() ? " (−9.3%)" : ""}`);
    L.tok.setAt([EQ_X0, Y_NUM + 0.42, 0], null);

    L.ms.setHtml(`<b>Denominator:</b> ms/rd · <span class="n">${ms.toFixed(2)}</span> ms${nv() ? " (−3.4%)" : ""}`);
    L.ms.setAt([EQ_X0, Y_DEN + 0.45, 0], null);

    L.tps.setHtml(`<b>= Net speed:</b> <span class="n">${tps.toFixed(2)}</span> tok/s${nv() ? " (−6.1%)" : ""}`);
    L.tps.setAt([EQ_X0, Y_RES + 0.45, 0], null);

    L.ppl.setHtml(`<b>PPL gate (M=1):</b> <span class="n">+${ppl.toFixed(3)}%</span> vs +0.50% · ${nv() ? "21/22" : "22/22"}`);
    L.ppl.setAt([EQ_X0, Y_PPL + 0.65, 0], null);

    L.verdict.setHtml(
      nv() ? "REJECTED: 3.4% faster round lost to 9.3% accept drop + PPL gate" : "KEPT: MXFP8 holds 3.89 tok/rd & 22/22 tasks",
    );
    L.verdict.el.classList.toggle("acc-crimson", nv());
    L.verdict.el.classList.toggle("acc-teal", !nv());
    L.verdict.setAt([-0.8, -5.05, 0], null);
  }

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const isNv = nv(s, meta);
    const f = fmt(s, meta);

    if (field === "plates") {
      if (index >= 512) return null;
      const l = 20 + Math.floor(index / 128);
      const e = index % 128;
      return {
        title: `Layer ${l} · Expert #${e}`,
        rows: [
          ["Format", `${f.label}: ${f.elem} + ${f.scale} per ${f.gs}${f.globalScale ? " + FP32 global" : ""}`],
          ["Bytes (up+gate+down)", `${fmtInt(expertBytes(f))} B`],
          ["Other format", `${fmtInt(expertBytes(f === NVFP4 ? MXFP8 : NVFP4))} B (ratio 6/11 = 0.5455×)`],
        ],
        eq: `RAM saved = 512 × (<b class="hot">8,211,456 − 4,478,976</b>) B = 1.911 GB`,
      };
    }

    if (field === "ghost") {
      if (!isNv || index >= 4) return null;
      return {
        title: `Layer ${20 + index} · MXFP8 reference envelope`,
        rows: [
          ["Depth comparison", "NVFP4 occupies 6/11 (0.5455×) of MXFP8 depth"],
          ["Bytes saved per layer", fmtInt(128 * (expertBytes(MXFP8) - expertBytes(NVFP4))) + " B"],
        ],
      };
    }

    if (field === "bars") {
      if (index > 6) return null;
      if (index === 6) return { title: "Perplexity gate", rows: [["Limit", "+0.50% relative perplexity at M = 1"]] };
      const k = Math.floor(index / 2);
      const names = ["Round time (denominator)", "Net throughput (= quotient)", "Perplexity change (M=1)"];
      const a = [EXP12.mxfp8.ms.v, EXP12.mxfp8.tps.v, EXP12.mxfp8.ppl.v][k]!;
      const b = [EXP12.nvfp4.ms.v, EXP12.nvfp4.tps.v, EXP12.nvfp4.ppl.v][k]!;
      const unit = ["ms", "tok/s", "%"][k]!;
      const deltaStr = k === 2 ? `+${EXP12.pplPpDelta.toFixed(3)} pp` : `${(((b - a) / a) * 100).toFixed(1)}%`;
      return {
        title: `${names[k]} · Exp 12`,
        rows: [
          ["MXFP8 (8-bit, kept)", `${a.toFixed(k === 2 ? 3 : 2)} ${unit}`],
          ["NVFP4 (4-bit, rejected)", `${b.toFixed(k === 2 ? 3 : 2)} ${unit}`],
          ["Delta", deltaStr],
        ],
        eq: `tokens/s = tokens per round ÷ <b class="hot">seconds per round</b>`,
      };
    }

    if (field === "toks") {
      if (index >= 12) return null;
      if (index >= 8) {
        return {
          title: "4-bit noise → rejected draft token (−0.36 tok/rd)",
          rows: [
            ["Cause", "L20–23 4-bit logit divergence breaks drafter/target agreement"],
            ["Impact", "3.8935 → 3.5310 tok/rd (−9.3%), outweighing −3.4% round speedup"],
          ],
          eq: `<b class="hot">3.531</b> ÷ 0.03453 s = 102.26 tok/s (&lt; 108.94 tok/s)`,
        };
      }
      const armIdx = Math.floor(index / 4);
      const tk = armIdx === 0 ? EXP12.mxfp8.tokens.v : EXP12.nvfp4.tokens.v;
      const ms = armIdx === 0 ? EXP12.mxfp8.ms.v : EXP12.nvfp4.ms.v;
      return {
        title: `Accepted tokens · ${armIdx === 0 ? "MXFP8" : "NVFP4"}`,
        rows: [
          ["Per round", tk.toFixed(3)],
          ["Change", `${(((EXP12.nvfp4.tokens.v - EXP12.mxfp8.tokens.v) / EXP12.mxfp8.tokens.v) * 100).toFixed(1)}%`],
        ],
        eq: `tokens/s = <b class="hot">${tk.toFixed(3)}</b> ÷ ${(ms / 1000).toFixed(5)} s`,
      };
    }

    return null;
  }

  function wire() {
    plates.describe = (i) => describeField("plates", i, st);
    ghost.describe = (i) => describeField("ghost", i, st);
    bars.describe = (i) => describeField("bars", i, st);
    toks.describe = (j) => describeField("toks", j, st);
  }

  return {
    id: "quant-ceiling",
    title: "Quantization speed ceiling (Exp 12)",
    tab: "Speed ceiling",
    views: [
      { name: "Overview", pos: [-0.8, 4.4, 38.5], target: [-0.4, -0.4, 0] },
      { name: "Expert cubes", pos: [-7, 4.5, 13], target: [-5.2, 0, 0] },
      { name: "Equation", pos: [5, 1.5, 15], target: [3.2, -0.3, 0] },
    ],
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-5.8);
      plates = c.field({ count: 512, name: "plates", edgeOpacity: 0.5 });
      ghost = c.field({ count: 4, name: "ghost" });
      bars = c.field({ count: 7, name: "bars", opaque: true });
      toks = c.field({ count: 12, name: "toks", opaque: true });
      lines = c.lines(160);
      L.cubes = c.labels.add({ html: "", at: [0, 0, 0], priority: 8 });
      L.saved = c.labels.add({ html: "", at: [0, 0, 0], priority: 6, cls: "m" });
      L.tok = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "l" });
      L.ms = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "l" });
      L.tps = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "l" });
      L.ppl = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, align: "l" });
      L.verdict = c.labels.add({ html: "", at: [0, 0, 0], priority: 9, cls: "t", align: "c" });
      wire();
    },
    sync(s, ch) {
      st = s;
      const has = (k: Key) => ch === null || ch.has(k);
      if (has("explode") || ch === null) {
        ez = smooth(0, 0.6, s.explode);
        ey = smooth(0.4, 1, s.explode);
      }
      if (has("preset") || has("l2023") || has("explode") || has("theme") || has("after") || ch === null) layout();
    },
    frame(_dt, t) {
      const plan = ctx.plan();
      const p = clamp01(t / Math.max(1e-6, plan.total));
      lines.begin();

      // Animate speculative verification packets flowing from Layers 20-23 → Numerator (with 0.36 token peeling off in crimson under NVFP4!)
      for (let i = 0; i < 4; i++) {
        const q = (p * 1.4 - i * 0.18 + 1) % 1;
        const drop = nv() && i === 3 && q > 0.45;
        const px = lerp(CUBE_X0 + 6.4, EQ_X0 + i * (TOK_W + 0.06) + 0.3, q);
        const py = drop ? lerp(0.8, -1.6, (q - 0.45) / 0.55) : lerp(0.2, Y_NUM - (nv() ? 0.38 : 0), q);
        toks.set(8 + i, px, py, 0.25, 0.22, 0.22, 0.22, true);
        toks.alpha(8 + i, q > 0.04 && q < 0.96 ? 0.92 : 0, true);
        toks.paint(8 + i, drop ? "crimson" : nv() ? "ochre" : "teal", "ink", 0.5);
      }

      // Fraction division rule between Numerator & Denominator
      lines.seg(EQ_X0 - 0.1, Y_DIV, 0.2, EQ_X0 + 4.5, Y_DIV, 0.2, "ink", 0.85);
      // Playhead along denominator bar
      const ms = (nv() ? EXP12.nvfp4.ms.v : EXP12.mxfp8.ms.v) * MS_SCALE;
      const x = EQ_X0 + ms * p;
      lines.seg(x, Y_DEN - 0.35, 0.3, x, Y_DEN + 0.35, 0.3, "ink", 0.92);

      // Perplexity axis ticks (0%, +0.25%, +0.50% gate, +0.60%)
      lines.seg(EQ_X0, Y_PPL - 0.65, 0, EQ_X0 + 0.65 * PPL_SCALE, Y_PPL - 0.65, 0, "hair", 0.7);
      for (const pct of [0, 0.25, 0.5, 0.6]) {
        const tx = EQ_X0 + pct * PPL_SCALE;
        lines.seg(tx, Y_PPL - 0.72, 0, tx, Y_PPL - 0.58, 0, pct === 0.5 ? "crimson" : "muted", 0.8);
      }
      lines.end();
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const p = plan ? clamp01(t / Math.max(1e-6, plan.total)) : 0;
      const isNv = nv(s, meta);
      const a = isNv ? EXP12.nvfp4 : EXP12.mxfp8;
      const numHot = p < 0.45;
      const denHot = p >= 0.45 && p < 0.75;
      const resHot = p >= 0.75;
      const H = (on: boolean, txt: string) => (on ? `<b class="hot">${txt}</b>` : txt);
      return {
        label: isNv ? "NVFP4 (rejected)" : "MXFP8 (kept)",
        html: `tokens/s = ${H(numHot, `${a.tokens.v.toFixed(3)} tok/rd`)} ÷ ${H(denHot, `${(a.ms.v / 1000).toFixed(5)} s`)} = ${H(
          resHot,
          `${a.tps.v.toFixed(2)} tok/s`,
        )}`,
      };
    },
    objects(s, meta?: SceneMetaCtx) {
      const isNv = nv(s, meta);
      return [
        { label: "Layer 20 · Expert #24", field: "plates", index: 24 },
        { label: "Numerator: accepted tokens", field: "toks", index: isNv ? 4 : 0 },
        { label: "Rejected draft token (−9.3%)", field: "toks", index: 11 },
        { label: "Denominator: round time", field: "bars", index: 0 },
        { label: "Perplexity +0.50% gate", field: "bars", index: 6 },
      ];
    },
    describeObject(field, index, s, meta) {
      return describeField(field, index, s, meta);
    },
    phaseLabel(t, _s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const p = plan ? clamp01(t / Math.max(1e-6, plan.total)) : 0;
      if (p < 0.45) return "1 · Numerator: accepted tokens (−9.3%)";
      if (p < 0.75) return "2 · Denominator: round time (−3.4%)";
      return "3 · Quotient & +0.50% gate check";
    },
    timeDisplay(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const p = plan ? clamp01(t / Math.max(1e-6, plan.total)) : 0;
      const ms = (nv(s, meta) ? EXP12.nvfp4.ms.v : EXP12.mxfp8.ms.v).toFixed(2);
      return `Equation ${Math.round(p * 100)}% · ${ms} ms round`;
    },
    events(plan) {
      return [
        { start: 0, t: 0, label: "1 · Numerator: accepted tokens (−9.3%)" },
        { start: plan.total * 0.45, t: plan.total * 0.55, label: "2 · Denominator: round time (−3.4%)" },
        { start: plan.total * 0.75, t: plan.total * 0.85, label: "3 · Quotient & +0.50% gate check" },
      ];
    },
    caption(s, meta?: SceneMetaCtx) {
      const a = EXP12.mxfp8;
      const b = EXP12.nvfp4;
      const sel = nv(s, meta);
      const r = (x: number, y: number) => `${(((y - x) / x) * 100).toFixed(1)}%`;
      const presetHint =
        s.preset !== "exp12" && s.preset !== "exp12-mxfp8"
          ? `<p class="m">Plots the paired Exp 12 ablation (current preset: <b>${s.preset}</b>). Format buttons below switch to the corresponding Exp 12 preset.</p>`
          : "";
      return `<h2>6 · Speed ceiling</h2>
<p><b>Question:</b> Why did faster rounds yield slower throughput? Requantizing L20–23 to NVFP4 saved 1.91 GB and cut round time <b>−3.4%</b>, but 4-bit divergence cut draft acceptance <b>−9.3%</b> and breached the +0.50% perplexity gate at M=1.</p>
<div class="inline-switch" role="group" aria-label="Layers 20–23 format">
  <button type="button" class="${!sel ? "on" : ""}" data-set-l2023="mxfp8">MXFP8 (Kept · 108.94)</button>
  <button type="button" class="${sel ? "on bad" : ""}" data-set-l2023="nvfp4">NVFP4 (Rejected · 102.26)</button>
</div>
<table><tbody>
<tr class="${!sel ? "on" : ""}"><td>MXFP8 · ${a.tokens.v.toFixed(3)} ÷ ${a.ms.v.toFixed(2)} ms</td><td class="r">${a.tps.v.toFixed(2)} tok/s</td><td class="s">measured</td></tr>
<tr class="${sel ? "bad" : ""}"><td>NVFP4 · ${b.tokens.v.toFixed(3)} ÷ ${b.ms.v.toFixed(2)} ms</td><td class="r">${b.tps.v.toFixed(2)} tok/s</td><td class="s">measured</td></tr>
<tr><td>Round / Accept / TPS Δ</td><td class="r">${r(a.ms.v, b.ms.v)} / ${r(a.tokens.v, b.tokens.v)} / ${r(a.tps.v, b.tps.v)}</td><td class="s">measured</td></tr>
<tr><td>PPL M=1 (+0.50% gate)</td><td class="r">+${a.ppl.v}% → +${b.ppl.v}% (+${EXP12.pplPpDelta.toFixed(2)} pp)</td><td class="s">measured</td></tr>
</tbody></table>${presetHint}
<p class="m takeaway"><b>Takeaway:</b> Speeding up L20–23 rounds (−3.4%) still loses net throughput (−6.1%) when 4-bit error cuts draft acceptance −9.3% and breaches the +0.50% M=1 gate.</p>
<details class="more"><summary>M=4/8 & Tier 4 task breakdown</summary>
<p class="m">At M=4 and M=8, NVFP4 passed perplexity (+0.272% / +0.199%), but M=1 breached (+0.532% &gt; 0.50%) and Tier 4 tasks dropped ${EXP12.tasksBefore}/${EXP12.taskTotal} → ${EXP12.tasksAfter}/${EXP12.taskTotal} (${EXP12.failedTask}). RAM saved: ${EXP12.ramSavedGB.v} GB. NVFP4 remains opt-in off.</p>
</details>`;
    },
  };
}
