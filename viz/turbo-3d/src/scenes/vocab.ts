import type { BoxField, InspectInfo } from "../core/boxfield";
import type { GeoZone, Label } from "../core/labels";
import type { LineBatch } from "../core/lines";
import { config, type Key, type State } from "../core/state";
import { MODEL, SHORTLIST, fmtBytes, fmtInt } from "../data/facts";
import { type Shortlist } from "../data/presets";
import { TARGET_HEAD_SPEC, buildRoundModel, parseDcutTau, targetHeadEqHtml, type HeadMode, type RoundModel } from "../data/roundModel";
import { HEAD_BF16, HEAD_FP32, HEAD_Q8, type RoundPlan } from "../data/telemetry";
import { clamp01, rng, smooth, type SceneCtx, type SceneMetaCtx, type SceneModule, type SceneObjectRef } from "./types";

// Scene 5 — Vocabulary monolith lm_head [201,024 × 2,304], cut three ways:
//  1. 8-bit gs64 sharing (eliminating 521 MB separate drafter head copy or 1.85 GB stock fp32 copy)
//  2. Drafter shortlist (200,058 full vocab → 65,536 stock rank → 49,152 empirical freq rank + ≤2,048 OOV prompt rows)
//  3. Canonical cumulative D-Cut tree pruning → GPU row_mask[R]

const VOCAB = MODEL.vocab; // 201,024
const UNP = MODEL.vocabUnpadded; // 200,058
const CH = 2048;
const NCH = Math.ceil(VOCAB / CH); // 99: chunks 0..97 cover 0..200,057, chunk 98 covers exact 966 padding rows (200,058..201,023)!
const SLAB_H = 12;
const SLAB_W = 2.6;
const SLAB_X = 2.2;
const PROMPT_SLIVERS = 16;
const TREE_X = -10.8;

type VocabPhase = "draft" | "dcut" | "verify";

function shortlistRankMeta(sl: Shortlist) {
  if (sl === "200058") {
    return {
      axisLabel: "unpadded vocab (0..200,057)",
      rankTag: "full vocab",
      desc: "the full 200,058-row unpadded vocabulary",
      shortEq: "200,058 full vocab",
      shortlistRow: "200,058 (0 OOV)",
      noteShort: "full unpadded vocabulary",
    };
  }
  if (sl === "65536") {
    return {
      axisLabel: "stock-ranked rows (65k)",
      rankTag: "stock rank",
      desc: "a 65,536-row stock-ranked shortlist (+ ≤2,048 OOV prompt tokens)",
      shortEq: "65,536 stock + ≤2,048 OOV",
      shortlistRow: "65,536 stock + ≤2,048 OOV",
      noteShort: "65,536 stock-ranked shortlist",
    };
  }
  return {
    axisLabel: "empirical freq-ranked rows (49k)",
    rankTag: "freq rank",
    desc: "a 49,152-row empirical frequency-ranked shortlist (+ ≤2,048 OOV prompt tokens)",
    shortEq: "49,152 freq + ≤2,048 OOV",
    shortlistRow: "49,152 freq + ≤2,048 OOV",
    noteShort: "49,152 empirical frequency-ranked shortlist",
  };
}

const effectiveShortlist = (rm: RoundModel): Shortlist => (rm.draftHead.shortlistActive ? rm.cfg.shortlist : "200058");

export function vocabScene(): SceneModule {
  let ctx: SceneCtx;
  let st: State;
  let chunks: BoxField;
  let cut: BoxField;
  let caps: BoxField;
  let prompt: BoxField;
  let nodes: BoxField;
  let mask: BoxField;
  let blocks: BoxField; // 0 drafter, 1 target verify, 2 unshared 521 MB drafter head copy (inspectable!)
  let lines: LineBatch;
  const L = {} as {
    title: Label;
    rank: Label;
    short: Label;
    pad: Label;
    caps: Label;
    drafter: Label;
    target: Label;
    tree: Label;
    mask: Label;
    acc: Label;
    warn: Label;
    ghost: Label;
    shared: Label;
  };
  const LT: Label[] = []; // per-node labels (0..15 tree nodes + 16 bonus target token)
  let kept: boolean[] = [];
  let acceptedDrafts = new Set<number>();
  let bonusFrom = -1;
  let bonusPos: [number, number] = [TREE_X, 0];
  let nodePos: [number, number][] = [];
  let ex = 0;
  let ey = 0;
  let ez = 0;
  let litChunk = -1;
  let litMode: "none" | "draft" | "dcut" | "verify" = "none";
  let lastVerifyReveal = false;

  const promptRanks: number[] = (() => {
    const r = rng(0x9f15);
    const out: number[] = [];
    for (let i = 0; i < PROMPT_SLIVERS; i++) out.push(49_152 + Math.floor(r() * (UNP - 49_152 - 128)));
    return out.sort((a, b) => a - b);
  })();

  const roundFor = (sNow: State = st, metaNow?: SceneMetaCtx): RoundModel =>
    metaNow?.round() ?? ctx?.round() ?? buildRoundModel(config(sNow), sNow.preset, sNow.after);
  const drafter = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).draft.drafterInvoked;
  const hasResidentDrafter = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).preset.drafter;
  const rows = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).activeWidth;
  const mode = (sNow: State = st, metaNow?: SceneMetaCtx): HeadMode => roundFor(sNow, metaNow).headMode;
  const shared = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).sharedHead;
  const isDcutOn = (rm: RoundModel) => rm.draft.drafterInvoked && rm.cfg.dcut !== "off";
  const GHOST_DX = -SLAB_W - 1.1;
  const headBytes = (sNow: State = st, metaNow?: SceneMetaCtx) => {
    const hm = mode(sNow, metaNow);
    return hm === "fp32" ? HEAD_FP32 : hm === "bf16" ? HEAD_BF16 : HEAD_Q8;
  };
  const slRows = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).draftHead.projectedRows;
  const isShortlistActive = (sNow: State = st, metaNow?: SceneMetaCtx) => roundFor(sNow, metaNow).draftHead.shortlistActive;
  const phaseOf = (t: number, plan: RoundPlan | undefined, hasD: boolean): { phase: VocabPhase; frac: number } => {
    if (!plan) return { phase: "verify", frac: hasD ? 1 : 0 };
    const headStage = plan.stages[plan.stages.length - 1]!;
    if (!hasD) {
      const frac = clamp01((t - headStage.t0) / Math.max(1e-6, headStage.t1 - headStage.t0));
      return { phase: "verify", frac };
    }
    const draftStage = plan.stages[0]!;
    if (t < draftStage.t1) {
      return { phase: "draft", frac: clamp01((t - draftStage.t0) / Math.max(1e-6, draftStage.t1 - draftStage.t0)) };
    }
    if (t < headStage.t0) {
      return { phase: "dcut", frac: clamp01((t - draftStage.t1) / Math.max(1e-6, headStage.t0 - draftStage.t1)) };
    }
    return { phase: "verify", frac: clamp01((t - headStage.t0) / Math.max(1e-6, headStage.t1 - headStage.t0)) };
  };
  const rowY = (rank: number) => SLAB_H / 2 - (rank / VOCAB) * SLAB_H - ey * 2.2 * (rank / VOCAB);
  const thick = () => (mode() === "fp32" ? 1.52 : mode() === "bf16" ? 0.76 : 0.43);

  function chunkBounds(c: number): [number, number, boolean] {
    if (c < NCH - 1) {
      const r0 = c * CH;
      const r1 = Math.min(UNP, r0 + CH);
      return [r0, r1, false];
    }
    return [UNP, VOCAB, true]; // exact 966 padding rows (200,058..201,023)
  }

  function computeTree() {
    const rm = ctx.round();
    const R = rows();
    kept = rm.tree.map((n) => n.keep);

    // Strictly use RoundModel.verification (null when unmeasured -> highlight NO false matches or bonus!)
    acceptedDrafts = new Set(rm.verification?.acceptedDraftIds ?? []);
    bonusFrom = rm.verification ? rm.verification.bonusFromNodeId : -1;

    const byDepth = new Map<number, number[]>();
    for (const n of rm.tree) {
      if (n.id >= R) continue;
      const list = byDepth.get(n.depth) ?? [];
      list.push(n.id);
      byDepth.set(n.depth, list);
    }
    nodePos = rm.tree.map(() => [0, 0] as [number, number]);
    for (const [d, ids] of byDepth) {
      const sp = d === 0 ? 0 : Math.min(2.05, 9.0 / ids.length);
      ids.forEach((id, k) => (nodePos[id] = [TREE_X + d * 2.2, 0.35 + (k - (ids.length - 1) / 2) * sp]));
    }
    const anchorPos = bonusFrom >= 0 ? nodePos[bonusFrom] : nodePos[0];
    bonusPos = anchorPos ? [anchorPos[0] + 0.85, anchorPos[1] - 1.15] : [TREE_X + 1.0, -1.2];
  }

  function layout() {
    const rm = ctx.round();
    const t = thick();
    const m = mode();
    const shortActive = isShortlistActive();
    const nShort = shortActive ? Math.ceil(slRows() / CH) : drafter() ? NCH : 0;
    const carve = ex * 2.1;
    const hRow = SLAB_H / VOCAB;

    for (let c = 0; c < NCH; c++) {
      const [r0, r1, pad] = chunkBounds(c);
      const h = Math.max(0.03, (r1 - r0) * hRow * (1 + ey * 0.17) * 0.985);
      const y = (rowY(r0) + rowY(r1)) / 2;
      const inShort = shortActive && c < nShort && !pad;
      chunks.set(c, SLAB_X, y, 0, SLAB_W, h, t);
      chunks.alpha(c, pad ? 0.06 : inShort ? 0.03 : 0.14);
      chunks.paint(c, pad ? "crimson" : "slab", pad ? "crimson" : "hair", pad ? 0.45 : 0.55);
      if (inShort) {
        cut.set(c, SLAB_X + carve, y, 0, SLAB_W, h, t * 1.02);
        cut.alpha(c, 0.52);
        cut.paint(c, "teal", "teal", 0.55);
      } else cut.hide(c);

      if (m === "q8" && !pad) {
        caps.set(c, SLAB_X - SLAB_W / 2 - SLAB_W / 16 - 0.04 - ez * 0.35, y, 0, SLAB_W / 8, h, t);
        caps.alpha(c, 0.78);
        caps.paint(c, "ochre", "hair", 0.22);
      } else caps.hide(c);
    }

    for (let i = 0; i < PROMPT_SLIVERS; i++) {
      if (shortActive && rm.cfg.shortlist === "49152") {
        const y = rowY(promptRanks[i]! + 64);
        prompt.set(i, SLAB_X + carve, y, 0, SLAB_W, Math.max(0.04, 128 * hRow), t * 1.05);
        prompt.alpha(i, 1);
        prompt.paint(i, "teal", "ink", 0.6);
      } else prompt.hide(i);
    }

    computeTree();
    const R = rows();
    for (let i = 0; i < 16; i++) {
      if (i < R && drafter()) {
        const [x, y] = nodePos[i]!;
        const n = rm.tree[i]!;
        nodes.set(i, x, y, 0, 0.44, 0.44, 0.44);
        nodes.alpha(i, n.keep ? 1 : 0.36);
        // Row 0 is prev-round anchor ("ink"); never spoil draft matches before verify phase!
        nodes.paint(i, i === 0 ? "ink" : n.keep ? "inkSoft" : "crimson", n.keep ? "hair" : "crimson", 0.75);
        mask.set(i, TREE_X - 0.4 + i * 0.44, -4.35, 0, 0.33, 0.33, 0.33);
        mask.alpha(i, 1);
        mask.paint(i, n.keep ? "teal" : "crimson", "hair", 0.55);

        const lb = LT[i]!;
        lb.setHtml(i === 0 ? `<b>${n.token}</b> <span class="m">prev</span>` : `<b>${n.token}</b> <span class="n">${n.cumP.toFixed(2)}</span>`);
        lb.setAt([x + 0.16, y - 0.44, 0], null);
        lb.el.classList.toggle("acc-crimson", !n.keep);
        lb.show(i < 10);
      } else {
        nodes.hide(i);
        mask.hide(i);
        LT[i]?.show(false);
      }
    }
    if (drafter() && rm.verification) {
      nodes.set(16, bonusPos[0], bonusPos[1], 0, 0.44, 0.44, 0.44);
      nodes.alpha(16, 0);
      nodes.paint(16, "ochre", "ink", 0.85);
      const blb = LT[16]!;
      blb.setHtml(`+1 <b>${rm.verification.bonusToken}</b> <span class="m">bonus</span>`);
      blb.setAt([bonusPos[0] + 0.16, bonusPos[1] - 0.44, 0], null);
      blb.show(false);
    } else {
      nodes.hide(16);
      LT[16]?.show(false);
    }

    blocks.set(0, TREE_X + 2.8, 5.1, 0, 3.8, 0.85, 0.85);
    blocks.alpha(0, drafter() ? 1 : hasResidentDrafter() ? 0.42 : 0.25);
    blocks.paint(0, "inkSoft", "hair", 0.6);

    blocks.set(1, TREE_X + 2.8, -6.1, 0, 3.8, 0.85, 0.85);
    blocks.alpha(1, 1);
    blocks.paint(1, "inkSoft", "hair", 0.6);

    // Inspectable unshared 521 MB 8-bit drafter head copy (visible in Before mode when drafter is active!)
    if (drafter() && !shared()) {
      blocks.set(2, SLAB_X + GHOST_DX, 0, -t * 0.65, SLAB_W * 0.94, SLAB_H, 0.43);
      blocks.alpha(2, 0.28);
      blocks.paint(2, "ochre", "crimson", 0.85);
    } else {
      blocks.hide(2);
    }

    litChunk = -1;
    litMode = "none";
    lastVerifyReveal = false;
    const zones: GeoZone[] = [
      {
        min: [SLAB_X - SLAB_W / 2 - (m === "q8" ? SLAB_W / 8 + 0.4 : 0.1), -SLAB_H / 2 - 0.1, -1.0],
        max: [SLAB_X + carve + SLAB_W / 2 + 0.1, SLAB_H / 2 + 0.1, 1.0],
        padPx: 2,
      },
      { min: [TREE_X + 0.85, 4.65, -0.45], max: [TREE_X + 4.75, 5.55, 0.45], padPx: 2 },
      { min: [TREE_X + 0.85, -6.55, -0.45], max: [TREE_X + 4.75, -5.65, 0.45], padPx: 2 },
      ...(drafter()
        ? [
            {
              min: [TREE_X - 0.62, -4.56, -0.28] as [number, number, number],
              max: [TREE_X - 0.18 + Math.max(0, R - 1) * 0.44, -4.14, 0.28] as [number, number, number],
              padPx: 3,
            },
          ]
        : []),
    ];
    ctx.labels.setGeoZones(zones);
    relabel();
  }

  function relabel() {
    const rm = ctx.round();
    const m = rm.headMode;
    const t = thick();
    const rMeta = shortlistRankMeta(effectiveShortlist(rm));
    const name = m === "fp32" ? "fp32 copy" : m === "bf16" ? "bf16 target" : "8-bit gs64 · fp32 scale+bias (shared)";
    L.title.setHtml(`<b>lm_head</b> <span class="n">[201,024×2,304]</span> · ${name} · <span class="n">${fmtBytes(headBytes())}</span>`);
    L.title.setAt([SLAB_X - 2.6, SLAB_H / 2 + 0.4, t / 2], [0, 0.75, 0]);
    L.rank.setHtml(rMeta.axisLabel);
    L.rank.setAt([SLAB_X + SLAB_W / 2, rowY(VOCAB * 0.66), t / 2], [0.85, 0, 0]);

    const carve = ex * 2.1;
    L.short.setHtml(
      !rm.draftHead.shortlistActive
        ? rm.draftHead.shortlistRequestedButInactive
          ? `drafter: <span class="n">201,024</span> full Q8 (shortlist requires Turbo)`
          : `drafter: <span class="n">201,024</span> full Q8`
        : `shortlist <span class="n">${fmtInt(rm.draftHead.projectedRows)}</span> (${rMeta.rankTag})`,
    );
    L.short.show(drafter());
    L.short.setAt(
      [SLAB_X + (rm.draftHead.shortlistActive ? carve : 0) + SLAB_W / 2, rowY(Math.min(rm.draftHead.projectedRows || VOCAB, 120_000) * 0.55), t / 2],
      [0.85, 0.15, 0],
    );

    L.pad.setHtml("966 pad rows (200,058..)");
    L.pad.setAt([SLAB_X + SLAB_W / 2, rowY(VOCAB - 480), t / 2], [0.85, -0.2, 0]);
    L.caps.show(m === "q8");
    L.caps.setAt([SLAB_X - SLAB_W / 2 - SLAB_W / 16 - 0.04 - ez * 0.35, -SLAB_H / 2 - 0.15, t / 2], [-0.4, -0.65, 0]);

    L.drafter.setHtml(
      !hasResidentDrafter()
        ? `no drafter in this milestone`
        : drafter()
          ? `DFlash 2 drafter · 5 layers`
          : `DFlash 2 bypassed at R=1 (resident · 0 B/rd)`,
    );
    L.drafter.setAt([TREE_X + 2.8, 5.55, 0], [0, 0.45, 0]);
    L.target.setHtml(`target verify · ${rows()} × 201,024 [:200,058] · 30·tanh`);
    L.target.setAt([TREE_X + 2.8, -6.55, 0], [0, -0.45, 0]);

    const dcutOn = isDcutOn(rm);
    L.tree.setHtml(dcutOn ? `draft tree · D-Cut τ = ${st.dcut} · ∏p rule` : `draft tree · D-Cut off (all ${rows()} rows active)`);
    L.tree.show(drafter());
    L.tree.setAt([TREE_X + 3.2, 4.15, 0], null);

    const masked = kept.slice(0, rows()).filter((k) => !k).length;
    L.mask.setHtml(
      dcutOn
        ? rm.effectiveTier === "turbo"
          ? `row_mask[${rows()}] uint8 · ${masked} cut → MegaMoESConvOp`
          : `D-Cut tree (${masked} cut · Fused Metal runs all R=${rows()} rows)`
        : `R=${rows()} active rows · D-Cut off (no pruning)`,
    );
    L.mask.show(drafter());
    L.mask.setAt([TREE_X - 0.4 + Math.max(0, rows() - 1) * 0.22, -4.55, 0], [0, -0.62, 0]);

    const tk = rm.acceptedTokensTarget;
    const ver = rm.verification;
    L.acc.setHtml(
      ver && tk !== null
        ? `emit <b>${ver.emitted.length} new</b> (${ver.acceptedDraftIds.length} draft + 1 bonus · mean <span class="n">${tk.toFixed(2)}</span>)`
        : `emitted: unmeasured`,
    );
    L.acc.show(drafter());
    const last = ver ? ver.bonusFromNodeId : 0;
    L.acc.setAt([nodePos[last]?.[0] ?? TREE_X, (nodePos[last]?.[1] ?? 0) + 0.35, 0], [0.8, 2.35, 0]);

    L.warn.show(rm.draftHead.shortlistActive && st.shortlist === "49152");
    L.ghost.show(drafter() && !shared());
    L.ghost.setAt([SLAB_X + GHOST_DX, rowY(VOCAB * 0.22), -t * 0.65], [-0.8, 0.6, 0]);
    L.shared.show(drafter() && shared());
    L.shared.setAt([SLAB_X - SLAB_W / 2, rowY(VOCAB * 0.04), t / 2], [-1.3, 0.6, 0]);
  }

  function frame(t: number) {
    const plan = ctx.plan();
    const rm = ctx.round();
    const shortActive = rm.draftHead.shortlistActive;
    const nShort = shortActive ? Math.ceil(rm.draftHead.projectedRows / CH) : drafter() ? NCH : 0;
    const { phase, frac } = phaseOf(t, plan, drafter());
    let c = -1;
    if (phase === "draft") {
      c = Math.min(nShort - 1, Math.floor(frac * nShort));
    } else if (phase === "verify") {
      c = Math.min(NCH - 1, Math.floor(frac * NCH));
    }

    const revealNow = phase === "verify";
    if (revealNow !== lastVerifyReveal) {
      lastVerifyReveal = revealNow;
      const R = rows();
      for (let i = 0; i < R; i++) {
        const k = kept[i];
        const acc = revealNow && acceptedDrafts.has(i);
        nodes.paint(i, i === 0 ? "ink" : !k ? "crimson" : acc ? "teal" : "inkSoft", !k ? "crimson" : acc ? "ink" : "hair", 0.75);
      }
      const showBonus = revealNow && drafter() && rm.verification !== null;
      nodes.alpha(16, showBonus ? 1 : 0);
      LT[16]?.show(showBonus);
    }

    if (c !== litChunk || phase !== litMode) {
      if (litChunk >= 0) {
        const inShort = shortActive && litChunk < nShort && litChunk < NCH - 1;
        const pad = litChunk === NCH - 1;
        chunks.alpha(litChunk, pad ? 0.06 : inShort ? 0.03 : 0.14);
        chunks.paint(litChunk, pad ? "crimson" : "slab", pad ? "crimson" : "hair", pad ? 0.45 : 0.55);
        if (inShort) cut.paint(litChunk, "teal", "teal", 0.55);
      }
      if (c >= 0) {
        if (phase === "draft" && shortActive && c < NCH - 1) cut.paint(c, "teal", "ink", 1);
        else {
          chunks.alpha(c, 0.65);
          chunks.paint(c, "ink", "ink", 1);
        }
      }
      litChunk = c;
      litMode = phase;
    }

    lines.begin();
    const tt = thick();
    const dA = phase === "draft" ? 0.92 : 0.28;
    const vA = phase === "verify" ? 0.92 : 0.28;
    const carve = shortActive ? ex * 2.1 : 0;
    if (drafter()) {
      const yS = rowY((rm.draftHead.projectedRows || VOCAB) / 2);
      if (shared()) {
        lines.seg(TREE_X + 4.7, 5.1, 0, SLAB_X + carve - SLAB_W / 2, yS, tt / 2, phase === "draft" ? "teal" : "muted", dA);
      } else {
        const gx = SLAB_X + GHOST_DX;
        lines.seg(TREE_X + 4.7, 5.1, 0, gx - SLAB_W * 0.47, yS, -tt * 0.65, phase === "draft" ? "crimson" : "muted", dA);
      }
    }
    lines.seg(TREE_X + 4.7, -6.1, 0, SLAB_X - SLAB_W / 2, 0, tt / 2, phase === "verify" ? "teal" : "muted", vA);

    const R = rows();
    if (drafter()) {
      for (const n of rm.tree) {
        if (n.parent < 0 || n.id >= R) continue;
        const [ax, ay] = nodePos[n.parent]!;
        const [bx, by] = nodePos[n.id]!;
        const role = !n.keep ? "crimson" : revealNow && acceptedDrafts.has(n.id) ? "teal" : "muted";
        lines.seg(ax + 0.22, ay, 0, bx - 0.22, by, 0, role, n.keep ? 0.85 : 0.5);
      }
      if (revealNow && rm.verification && bonusFrom >= 0) {
        const [fx, fy] = nodePos[bonusFrom]!;
        lines.seg(fx, fy - 0.22, 0, bonusPos[0], bonusPos[1] + 0.22, 0, "ochre", 0.9);
      }
    }
    lines.end();
  }

  function describeField(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null {
    if (!Number.isInteger(index) || index < 0) return null;
    const rm = roundFor(s, meta);
    const hasD = rm.draft.drafterInvoked;
    const hasResidentD = rm.preset.drafter;
    const R = rm.activeWidth;
    const m = rm.headMode;
    const hb = headBytes(s, meta);
    const slN = rm.draftHead.projectedRows;
    const rMeta = shortlistRankMeta(effectiveShortlist(rm));

    if (field === "chunks") {
      if (index >= NCH) return null;
      const [r0, r1, pad] = chunkBounds(index);
      const n = r1 - r0;
      const b = m === "fp32" ? n * 2304 * 4 : m === "bf16" ? n * 2304 * 2 : n * 2304 + n * 36 * 8;
      return {
        title: pad ? `lm_head padding rows ${fmtInt(r0)}–${fmtInt(r1 - 1)}` : `lm_head rows ${fmtInt(r0)}–${fmtInt(r1 - 1)} (${rMeta.rankTag})`,
        rows: [
          ["Shape", `[${fmtInt(n)} × 2,304]`],
          ["Format", m === "fp32" ? "fp32 copy" : m === "bf16" ? "bf16" : "8-bit affine gs64 + fp32 scale, bias"],
          ["Bytes", `${fmtInt(b)} B`],
          [
            "Status",
            pad
              ? "966 padding rows (computed then sliced [:200,058])"
              : hasD && rm.draftHead.shortlistActive && r0 < slN
                ? `in drafter ${rMeta.noteShort}`
                : hasD && !rm.draftHead.shortlistActive
                  ? "target verify + full Q8 draft copy"
                  : "target verify only",
          ],
        ],
        eq: `logits = ${pad ? "" : '<b class="hot">'}${targetHeadEqHtml(m)}${pad ? "" : "</b>"}`,
      };
    }
    if (field === "cut") {
      if (!rm.draftHead.shortlistActive) return null;
      const nShort = Math.ceil(slN / CH);
      if (!hasD || index >= nShort || index >= NCH - 1) return null;
      return {
        title: `Drafter shortlist rows ${fmtInt(index * CH)}–${fmtInt(Math.min(slN, (index + 1) * CH) - 1)}`,
        rows: [
          ["Selection", rMeta.shortlistRow],
          ["Materialized", "Contiguous shortlist weights, scales, biases (+ multilingual fallback >5% non-ASCII)"],
          ["Verify", "Every emitted token is verified by full 200,058 target head"],
        ],
        eq: `draft logits = <b class="hot">h<sub>d</sub> · W<sub>S</sub><sup>T</sup></b>, S = ${rMeta.rankTag}`,
      };
    }
    if (field === "caps") {
      if (m !== "q8" || index >= NCH - 1) return null;
      const [r0, r1] = chunkBounds(index);
      return {
        title: `Scale + bias · rows ${fmtInt(r0)}–${fmtInt(r1 - 1)}`,
        rows: [
          ["Per group", "64 weights → fp32 scale + fp32 bias (8 B)"],
          ["Groups / row", "2,304 ⁄ 64 = 36"],
          ["Whole head", `${fmtInt(VOCAB * 36 * 8)} B`],
        ],
        eq: `w = <b class="hot">s · q + b</b>, q ∈ [0, 255]`,
      };
    }
    if (field === "prompt") {
      if (!hasD || !rm.draftHead.shortlistActive || rm.cfg.shortlist !== "49152" || index >= PROMPT_SLIVERS) return null;
      return {
        title: `OOV Prompt sliver ${index}`,
        rows: [
          ["Rank", `${fmtInt(promptRanks[index]!)}–${fmtInt(promptRanks[index]! + 127)} (illustrative)`],
          ["Rule", "0..2,048 distinct OOV prompt token ids join the 49,152 freq-ranked list"],
        ],
        eq: `S = <b class="hot">top-49,152 empirical freq ∪ prompt OOV ids</b>`,
      };
    }
    if (field === "nodes") {
      if (!hasD) return null;
      if (index === 16) {
        const ver = rm.verification;
        if (!ver) return null;
        const srcTok = rm.tree[ver.bonusFromNodeId]?.token ?? `#${ver.bonusFromNodeId}`;
        return {
          title: `Bonus target token (+1): "${ver.bonusToken}"`,
          rows: [
            ["Predicted at", `row ${ver.bonusFromNodeId} ("${srcTok}") via target_next[${ver.bonusFromNodeId}]`],
            ["Why emitted", `No surviving child of row ${ver.bonusFromNodeId} proposed "${ver.bonusToken}" — walk_masked stops and emits target's next prediction for free`],
            [
              "Output sequence",
              `${ver.emitted.map((e) => e.text).join(" ")} (${ver.acceptedDraftIds.length} matched drafts + 1 bonus = ${ver.emitted.length} new; row 0 "def" was previous round)`,
            ],
          ],
          eq: `committed = [tree[r] for r in path[1:]] + [<b class="hot">bonus</b>]`,
        };
      }
      if (index >= R || index >= rm.tree.length) return null;
      const n = rm.tree[index]!;
      const dcutOn = isDcutOn(rm);
      const ver = rm.verification;
      const pred = ver ? ver.targetPreds[index] : rm.execRowMask[index] ? n.targetNext : null;
      return {
        title: index === 0 ? `Row 0 · prev-round anchor ("${n.token}")` : `Draft node ${index} ("${n.token}") · depth ${n.depth}`,
        rows: [
          ["Conditional p", index === 0 ? "1.00 (anchor)" : `${n.condP.toFixed(2)} (illustrative)`],
          ["Cumulative ∏p", `${n.cumP.toFixed(3)}`],
          ["D-Cut decision", dcutOn ? n.reason : "unpruned (D-Cut off; tree_sampling.py returns row_mask = None)"],
          ["Role", index === 0 ? "Already emitted last round (not counted in this round's output)" : `Candidate draft #${index} proposed after "${rm.tree[n.parent]?.token ?? ""}"`],
          ["Target predicts", pred !== null ? `target_next[${index}] = "${pred}" (illustrative)` : "skipped by GPU row_mask (pruned)"],
          [
            "Verify (walk_masked)",
            ver === null
              ? "unmeasured for this control combination"
              : index === 0
                ? `Starts walk at anchor 0; target_next[0] = "${n.targetNext}" checks child drafts`
                : ver.acceptedDraftIds.includes(index)
                  ? `Matched parent's target_next → emitted draft token${index === ver.bonusFromNodeId ? ` (then +1 bonus "${ver.bonusToken}")` : ""}`
                  : !n.keep
                    ? "pruned by D-Cut before walk"
                    : "surviving branch not chosen by target_next",
          ],
        ],
        eq: dcutOn
          ? `keep<sub>i</sub> = (i ≤ 1) ∨ (<b class="hot">∏p ≥ τ</b> ∧ keep<sub>parent</sub>)`
          : `all <b class="hot">R = ${R} rows active</b> (D-Cut off; τ = 0)`,
      };
    }
    if (field === "mask") {
      if (!hasD || index >= R || index >= rm.tree.length) return null;
      const n = rm.tree[index]!;
      const dcutOn = isDcutOn(rm);
      if (!dcutOn) {
        return {
          title: `Draft row ${index} · active (D-Cut off)`,
          rows: [
            ["Decision", "unpruned (D-Cut off; tree_sampling.py returns row_mask = None)"],
            [
              "Type",
              rm.effectiveTier === "turbo"
                ? "no pruning mask (Turbo bridge substitutes all-ones mask internally)"
                : "no GPU pruning mask (Fused Metal runs all R rows)",
            ],
          ],
          eq: `all <b class="hot">R = ${R} rows active</b> (D-Cut off; τ = 0)`,
        };
      }
      const turboMask = rm.effectiveTier === "turbo";
      return {
        title: turboMask ? `row_mask[${index}] = ${n.keep ? 1 : 0}` : `Draft tree row ${index} · ${n.keep ? "kept" : "cut"} (no Fused GPU row_mask)`,
        rows: [
          ["Decision", n.reason],
          [
            "Type",
            turboMask
              ? "uint8 on GPU, zero CPU sync; MegaMoESConvOp skips masked rows"
              : "D-Cut tree mask (in-kernel GPU row_mask skip requires Turbo MegaMoE; Fused Metal runs all R rows)",
          ],
        ],
        eq: turboMask ? `row_act = <b class="hot">row_mask[row] ≠ 0</b>` : `all <b class="hot">R = ${R} rows executed</b> in ${rm.effectiveTier === "stock" ? "Stock MLX" : "Fused Metal"}`,
      };
    }
    if (field === "blocks") {
      if (index === 0) {
        return {
          title: "DFlash 2 drafter",
          rows: [
            [
              "Layers",
              hasD
                ? "5 · H 2,304 · 32 heads · 8 KV heads"
                : hasResidentD
                  ? "5 · H 2,304 · bypassed at R=1 (0 B read/rd; resident checkpoint)"
                  : "inactive (no drafter in preset)",
            ],
            ["Head", !hasResidentD ? "none" : rm.sharedHead ? "shares target's 8-bit head (−521 MB)" : "separate 521.05 MB 8-bit drafter copy"],
            [
              "Rows",
              !hasD
                ? hasResidentD
                  ? "0 read (bypassed at R=1)"
                  : "—"
                : rm.draftHead.shortlistActive
                  ? rMeta.shortlistRow
                  : `201,024 full Q8${rm.draftHead.shortlistRequestedButInactive ? " (shortlist requires Turbo)" : ""}`,
            ],
            ["Draft head read", hasD ? (rm.draftHead.shortlistActive ? `${fmtBytes(rm.draftHead.readBytes)} base (${fmtInt(rm.draftHead.projectedRows)} rows; +0..2,048 OOV ≤ +${fmtBytes(rm.draftHead.maxExtraBytes)})` : `${fmtBytes(rm.draftHead.readBytes)} (${fmtInt(rm.draftHead.projectedRows)} rows)`) : "0 B"],
          ],
        };
      }
      if (index === 1) {
        return {
          title: "Target verify head",
          rows: [
            ["Matmul", `${R} rows × ${fmtInt(TARGET_HEAD_SPEC.projectedRows)}, 30·tanh → [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}] (${TARGET_HEAD_SPEC.paddingRows} pad rows)`],
            ["Precision", m],
            ["Softcap", `${TARGET_HEAD_SPEC.softcap} · tanh(z ⁄ ${TARGET_HEAD_SPEC.softcap})[:200,058]`],
            ["Bytes", `${fmtInt(hb)} B (${fmtBytes(hb)})`],
          ],
          eq: `logits = <b class="hot">${targetHeadEqHtml(m)}</b>`,
        };
      }
      if (index === 2) {
        if (!hasD || rm.sharedHead) return null;
        return {
          title: "Separate 8-bit drafter head copy (Before sharing)",
          rows: [
            ["Bytes", `${fmtInt(HEAD_Q8)} B (${fmtBytes(HEAD_Q8)}, DFLASH_HEAD_BITS = 8)`],
            ["Target head", `${m} (${fmtBytes(hb)})`],
            ["Saved by sharing", "−521.05 MB when Candidate B / Turbo shares target's 8-bit head"],
          ],
        };
      }
    }
    return null;
  }

  function wire() {
    chunks.describe = (c) => describeField("chunks", c, st);
    cut.describe = (c) => describeField("cut", c, st);
    caps.describe = (c) => describeField("caps", c, st);
    prompt.describe = (i) => describeField("prompt", i, st);
    nodes.describe = (i) => describeField("nodes", i, st);
    mask.describe = (i) => describeField("mask", i, st);
    blocks.describe = (i) => describeField("blocks", i, st);
  }

  return {
    id: "vocab",
    title: "Vocabulary monolith: 8-bit share, shortlist & D-Cut",
    tab: "lm_head",
    // Angled Overview makes FP32 -> BF16 -> Q8 Z-thickness jump visible at a glance
    views: [
      { name: "Overview", pos: [14.0, 5.2, 40.5], target: [-1.4, 0.0, 0] },
      { name: "Head slab", pos: [12, 4, 15], target: [2.2, 0.5, 0] },
      { name: "Shortlist", pos: [13, 6.5, 13], target: [3.2, 3.8, 0] },
      { name: "D-Cut tree", pos: [-6.6, 0.8, 19.5], target: [-6.8, -0.5, 0] },
      { name: "Edge on (bit depth)", pos: [22, 2, 1.5], target: [2.2, 0, 0] },
    ],
    build(c) {
      ctx = c;
      st = c.store.s;
      ctx.engine.setFloorY(-7.2);
      chunks = c.field({ count: NCH, name: "chunks", edgeOpacity: 0.35 });
      cut = c.field({ count: NCH, name: "cut", renderOrder: 3, edgeOpacity: 0.5 });
      caps = c.field({ count: NCH, name: "caps", opaque: true, edgeOpacity: 0.3 });
      prompt = c.field({ count: PROMPT_SLIVERS, name: "prompt", opaque: true });
      nodes = c.field({ count: 17, name: "nodes", opaque: true });
      mask = c.field({ count: 16, name: "mask", opaque: true });
      blocks = c.field({ count: 3, name: "blocks", opaque: true });
      lines = c.lines(260);
      L.title = c.labels.add({ html: "", at: [0, 0, 0], cls: "t", priority: 10 });
      L.rank = c.labels.add({ html: "stock-ranked rows (65k)", at: [0, 0, 0], cls: "m", priority: 3, align: "l" });
      L.short = c.labels.add({ html: "", at: [0, 0, 0], priority: 8, accent: "teal", align: "l" });
      L.pad = c.labels.add({ html: "966 padding rows (200,058..201,023)", at: [0, 0, 0], cls: "m", priority: 2, align: "l" });
      L.caps = c.labels.add({ html: "fp32 scale + bias", at: [0, 0, 0], cls: "m", priority: 4, accent: "ochre" });
      L.drafter = c.labels.add({ html: "", at: [0, 0, 0], priority: 7 });
      L.target = c.labels.add({ html: "", at: [0, 0, 0], priority: 7 });
      L.tree = c.labels.add({ html: "", at: [0, 0, 0], priority: 6 });
      L.mask = c.labels.add({ html: "", at: [0, 0, 0], priority: 6 });
      L.acc = c.labels.add({ html: "", at: [0, 0, 0], priority: 7, accent: "teal" });
      L.warn = c.labels.add({
        html: "9/24 greedy differed (7 ≤ 1 ULP, 2 beyond; F3 NOT MET; local use)",
        at: [SLAB_X - 1.0, -SLAB_H / 2 - 1.9, 0],
        priority: 5,
        accent: "crimson",
        cls: "m",
      });
      L.ghost = c.labels.add({ html: "521 MB separate 8b drafter copy", at: [0, 0, 0], cls: "m", priority: 5, accent: "crimson", align: "r" });
      L.shared = c.labels.add({ html: "one 8b head shared (−521 MB)", at: [0, 0, 0], priority: 6, accent: "teal", align: "r" });
      for (let i = 0; i < 16; i++) {
        LT.push(c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 5.5 - i * 0.05 }));
      }
      LT.push(c.labels.add({ html: "", at: [0, 0, 0], cls: "m", priority: 6.2, accent: "ochre" }));
      wire();
    },
    sync(s, ch) {
      st = s;
      const has = (k: Key) => ch === null || ch.has(k);
      if (has("explode") || has("after") || has("R") || has("preset") || has("shortlist") || has("dcut") || has("attn") || has("l2023")) {
        ez = smooth(0, 0.4, s.explode);
        ey = smooth(0.3, 0.7, s.explode);
        ex = smooth(0.6, 1, s.explode);
        layout();
      }
    },
    frame(_dt, t) {
      frame(t);
    },
    window(plan, s): [number, number] {
      if (!roundFor(s).draft.drafterInvoked) {
        const headStage = plan.stages[plan.stages.length - 1]!;
        return [headStage.t0, headStage.t1];
      }
      return [0, plan.total];
    },
    equation(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const rm = roundFor(s, meta);
      const hasD = rm.draft.drafterInvoked;
      const dcutOn = isDcutOn(rm);
      const { phase, frac } = phaseOf(t, plan, hasD);
      if (!hasD) {
        const bypassTag = rm.preset.drafter ? " (DFlash 2 bypassed at R=1)" : "";
        if (frac < 0.8) {
          return {
            label: `Stage 1 · Full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)} matmul${bypassTag}`,
            html: `z = <b class="hot">h · W<sub>head</sub><sup>T</sup></b> (${fmtInt(TARGET_HEAD_SPEC.projectedRows)} rows → softcap &amp; [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}])`,
          };
        }
        return {
          label: `Stage 2 · 30·tanh softcap & slice [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}]${bypassTag}`,
          html: `logits = <b class="hot">${targetHeadEqHtml(rm.headMode)}</b> (${TARGET_HEAD_SPEC.paddingRows} pad dropped)`,
        };
      }
      if (phase === "draft") {
        const slLabel = rm.draftHead.shortlistActive
          ? shortlistRankMeta(rm.cfg.shortlist).shortEq
          : `full 201,024 Q8${rm.draftHead.shortlistRequestedButInactive ? " (shortlist requires Turbo)" : ""}`;
        return {
          label: rm.draftHead.shortlistActive ? "Stage 1 · Shortlist draft" : "Stage 1 · Full Q8 draft",
          html: `L = <b class="hot">h<sub>d</sub>[1:${1 + rm.draft.selectorDepth}] · W<sub>${rm.draftHead.shortlistActive ? "shortlist" : "head"}</sub><sup>T</sup></b> → Top-16 lattice → 30·tanh (${slLabel})`,
        };
      }
      if (phase === "dcut") {
        if (!dcutOn) {
          return { label: "Stage 2 · 48L spine (D-Cut off)", html: `all <b class="hot">R = ${rm.activeWidth} rows active</b> · no pruning mask (τ = off)` };
        }
        if (!rm.gpuRowSkip) {
          return {
            label: "Stage 2 · 48L spine (no Fused GPU mask)",
            html: `all <b class="hot">R = ${rm.activeWidth} rows executed</b> in Fused Metal (tree retains ${rm.activeTreeRows}/${rm.activeWidth})`,
          };
        }
        const tau = parseDcutTau(rm.cfg.dcut);
        return { label: "Stage 2 · Cumulative D-Cut", html: `keep<sub>i</sub> = (i ≤ 1) ∨ (<b class="hot">∏p ≥ ${tau ? tau.toFixed(2) : "0"}</b> ∧ keep<sub>parent</sub>)` };
      }
      return {
        label: "Stage 3 · Target verify",
        html: `z = h·W<sub>head</sub><sup>T</sup> → <b class="hot">${targetHeadEqHtml(rm.headMode)}</b> (${fmtInt(TARGET_HEAD_SPEC.projectedRows)} → [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}])`,
      };
    },
    phaseLabel(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      const rm = roundFor(s, meta);
      const hasD = rm.draft.drafterInvoked;
      const dcutOn = isDcutOn(rm);
      const { phase, frac } = phaseOf(t, plan, hasD);
      if (!hasD) {
        const bypassTag = rm.preset.drafter ? " (R=1 bypass)" : "";
        return frac < 0.8 ? `Stage 1/2 · Full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)} matmul${bypassTag}` : `Stage 2/2 · 30·tanh & slice [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}]${bypassTag}`;
      }
      if (phase === "draft") return rm.draftHead.shortlistActive ? "Stage 1/3 · Shortlist draft" : "Stage 1/3 · Full Q8 draft";
      if (phase === "dcut") return rm.gpuRowSkip ? "Stage 2/3 · D-Cut → 48L" : dcutOn ? "Stage 2/3 · 48L verify (no Fused GPU mask)" : "Stage 2/3 · 48L verify (D-Cut off)";
      return "Stage 3/3 · Full 201,024 verify";
    },
    timeDisplay(t, s, meta?: SceneMetaCtx) {
      const plan = ctx?.plan() ?? meta?.plan();
      if (!plan) return null;
      const rm = roundFor(s, meta);
      const hasD = rm.draft.drafterInvoked;
      const { phase, frac } = phaseOf(t, plan, hasD);
      const pct = Math.round(frac * 100);
      const tag = !hasD ? (rm.preset.drafter ? "Bypassed draft" : "Decode") : phase === "draft" ? "Draft" : phase === "dcut" ? (rm.gpuRowSkip ? "Spine mask" : "48L spine") : "Verify";
      return `${tag} ${pct}% · ${plan.total.toFixed(2)} ms round`;
    },
    describeObject(field, index, s, meta) {
      return describeField(field, index, s, meta);
    },
    objects(_s, meta?: SceneMetaCtx) {
      const rm = ctx?.round() ?? meta?.round();
      if (!rm) return [];
      const rMeta = shortlistRankMeta(effectiveShortlist(rm));
      const nodeIdx = Math.min(5, rm.activeWidth - 1);
      const dcutOn = isDcutOn(rm);
      const list: SceneObjectRef[] = [
        { label: `lm_head chunk 0 (${rMeta.rankTag})`, field: "chunks", index: 0 },
        { label: "Padding chunk 98 (966 rows)", field: "chunks", index: NCH - 1 },
        { label: "Target verify head", field: "blocks", index: 1 },
      ];
      if (rm.draft.drafterInvoked) {
        if (!rm.sharedHead) list.push({ label: "Separate Q8 drafter head", field: "blocks", index: 2 });
        if (rm.draftHead.shortlistActive) list.push({ label: "Shortlist slice 0", field: "cut", index: 0 });
        else list.push({ label: "DFlash 2 full Q8 draft head", field: "blocks", index: 0 });
        list.push({ label: `Draft node #${nodeIdx}`, field: "nodes", index: nodeIdx });
        list.push({
          label: dcutOn
            ? rm.effectiveTier === "turbo"
              ? `row_mask[${nodeIdx}]`
              : `Draft tree row ${nodeIdx} (no Fused GPU mask)`
            : `Draft row ${nodeIdx} (D-Cut off)`,
          field: "mask",
          index: nodeIdx,
        });
      } else if (rm.preset.drafter) {
        list.push({ label: "DFlash 2 drafter (bypassed R=1)", field: "blocks", index: 0 });
      }
      return list;
    },
    events(plan, s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const hasD = rm.draft.drafterInvoked;
      const dcutOn = isDcutOn(rm);
      const headStage = plan.stages[plan.stages.length - 1]!;
      const hT = headStage.t0 + Math.min(0.002, (headStage.t1 - headStage.t0) * 0.1);
      if (!hasD) {
        const hSpan = Math.max(1e-6, headStage.t1 - headStage.t0);
        return [
          { start: headStage.t0, t: headStage.t0, label: rm.preset.drafter ? `1 · Full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)} target matmul (DFlash 2 bypassed at R=1)` : `1 · Full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)} target matmul (chunks 0..98)` },
          { start: headStage.t0 + hSpan * 0.8, t: headStage.t0 + hSpan * 0.85, label: `2 · 30·tanh softcap & slice [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}]` },
        ];
      }
      const dStage = plan.stages[0]!;
      return [
        { start: dStage.t0, t: dStage.t0, label: rm.draftHead.shortlistActive ? "1 · Drafter scores shortlist" : "1 · Drafter scores full 201,024 Q8 head" },
        {
          start: dStage.t1,
          t: dStage.t1 + 0.002,
          label: rm.gpuRowSkip
            ? "2 · D-Cut row_mask active across 48 visits"
            : dcutOn
              ? `2 · All R=${rm.activeWidth} rows walk 48 visits (no Fused GPU mask)`
              : "2 · All R rows walk 48 visits (D-Cut off)",
        },
        { start: headStage.t0, t: hT, label: `3 · Full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)} target verify + 30·tanh → [:${fmtInt(TARGET_HEAD_SPEC.vocabRows)}]` },
      ];
    },
    caption(s, meta?: SceneMetaCtx) {
      const rm = roundFor(s, meta);
      const p = rm.preset;
      const m = rm.headMode;
      const activeD = rm.draft.drafterInvoked;
      const dcutOn = isDcutOn(rm);
      const rMeta = shortlistRankMeta(effectiveShortlist(rm));
      const rowsScored = rm.draftHead.projectedRows;
      const cutPct = (1 - rowsScored / UNP) * 100;
      const R = rm.activeWidth;
      const masked = rm.rowMask.filter((k) => !k).length;
      const keptN = rm.activeTreeRows;
      const T = SHORTLIST.codeTop16;
      const tk = rm.acceptedTokensTarget;
      const carveSummary = rm.draftHead.shortlistActive
        ? `carves ${rMeta.desc}`
        : rm.draftHead.shortlistRequestedButInactive
          ? `projects the <b>full 201,024-row Q8 draft copy</b> (${fmtBytes(rm.draftHead.readBytes)}; FR-Spec shortlist requires Turbo)`
          : `projects the <b>full 201,024-row Q8 draft copy</b> (${fmtBytes(rm.draftHead.readBytes)}; 200,058 vocab, 0 OOV)`;
      const summaryLine = !p.drafter
        ? `Single-token decode without a drafter runs the full ${fmtInt(TARGET_HEAD_SPEC.projectedRows)}-row ${m === "q8" ? "8-bit gs64" : m.toUpperCase()} target <span class="n">lm_head</span> (${fmtBytes(headBytes(s, meta))}, 30·tanh → [:200,058]).`
        : !activeD
          ? `R=1 control bypasses the DFlash 2 drafter and shortlist scoring (<b>0 B read/rd</b> for drafter &amp; draft_head; ${fmtBytes(rm.residentDrafterBytes)} checkpoint${rm.sharedHead ? " sharing target's 8-bit head" : " + 521 MB copy"} remains resident), while target <span class="n">lm_head</span> verifies <b>1</b> row.`
          : `${rm.sharedHead ? "Shares <b>1</b> 8-bit head between target &amp; drafter (<b>−521 MB</b>)" : `Uses a <b>separate</b> 521 MB 8-bit drafter head alongside the ${m.toUpperCase()} target head`}, ${carveSummary}, and ${
              rm.gpuRowSkip
                ? `runs cumulative D-Cut (<span class="n">∏p ≥ ${rm.cfg.dcut}</span>) on GPU`
                : dcutOn
                  ? `illustrates cumulative D-Cut (<span class="n">∏p ≥ ${rm.cfg.dcut}</span>) on the draft tree (Fused Metal executes all R=${R} rows; Turbo MegaMoE required for GPU row_mask skip)`
                  : "keeps D-Cut <b>off</b> (all R draft rows active)"
            }.`;
      return `<h2>5 · Vocabulary monolith</h2>
<p><b>Question:</b> How do we stop scoring 201k rows twice? ${summaryLine}</p>
<table><tbody>
<tr class="${m === "fp32" || m === "bf16" ? "on" : ""}"><td>Stock fp32 / BF16 head</td><td class="r">${fmtBytes(HEAD_FP32)} / ${fmtBytes(HEAD_BF16)}</td><td class="s">derived</td></tr>
<tr class="${m === "q8" ? "on" : ""}"><td>Shared 8-bit head (gs64)</td><td class="r">${fmtBytes(HEAD_Q8)}</td><td class="s">derived</td></tr>
<tr><td>Shortlist (${!activeD ? (p.drafter ? "bypassed (R=1)" : "—") : rm.draftHead.shortlistActive ? `−${cutPct.toFixed(1)}%` : rm.draftHead.shortlistRequestedButInactive ? "inactive (Turbo only)" : "full Q8"})</td><td class="r">${!activeD ? (p.drafter ? "0 rows (0 B read)" : "—") : rm.draftHead.shortlistActive ? `${rMeta.shortlistRow} · ${fmtBytes(rm.draftHead.readBytes)} base (≤ +${fmtBytes(rm.draftHead.maxExtraBytes)} OOV)` : `201,024 full Q8 · ${fmtBytes(rm.draftHead.readBytes)}`}</td><td class="s">config</td></tr>
<tr class="${rm.draftHead.shortlistActive && rm.cfg.shortlist === "49152" ? "on" : ""}"><td>Code top-16 (65k → freq 49k)</td><td class="r">${T.old65536.v}% → ${T.freq49152.v}%</td><td class="s">measured</td></tr>
</tbody></table>
${
  p.drafter
    ? `<p class="m"><b>Why these four branch counts differ:</b></p><table><tbody>
<tr><td>1. Draft budget R</td><td class="r">${R} rows</td><td class="s">1 prev + ${Math.max(0, R - 1)} drafts</td></tr>
<tr><td>2. Illustrative tree</td><td class="r">${activeD ? `${keptN} of ${R}` : "bypassed (R=1)"}</td><td class="s">${!activeD ? "drafter idle" : dcutOn ? `${masked} cut` : "D-Cut off"}</td></tr>
<tr><td>3. ${!activeD ? "Executed rows" : rm.gpuRowSkip ? "Exp 11 probe" : dcutOn ? "Executed (no GPU mask)" : "Executed rows"}</td><td class="r">${rm.effectiveRows.toFixed(2)} rows</td><td class="s">${rm.effectiveRowsKind}</td></tr>
<tr><td>4. Tokens / round (emitted)</td><td class="r">${tk !== null ? `${tk.toFixed(2)} tok/rd${rm.verification ? ` (${rm.verification.acceptedDraftIds.length}d + 1 bonus)` : ""}` : "unmeasured"}</td><td class="s">${tk !== null ? rm.acceptedProvenance : "unmeasured"}</td></tr>
</tbody></table>`
    : ""
}
<p class="m takeaway"><b>Takeaway:</b> Sharing 1 8-bit head saves 521 MB; the 65k stock-ranked shortlist cuts drafter logit scoring (−67.2%) and shipped in paired 29 Nov Turbo v3 (+4.83%, 107.84 → 113.05 tok/s) bundled with GPU Metal tree building and D-Cut (0.25 → 0.20) — individual shares cannot be isolated; 49k empirical frequency ranking (−75.4%) keeps 9/24 greedy tie-shift caveats local.</p>
<details class="more"><summary>Shortlist fallback, first-token convention &amp; Exp 15 caveats</summary>
<p class="m">Note: ${SHORTLIST.greedyNote}. Part II per-round token counts (3.87, 4.01) include the first token from prompt processing (m3max-turbo-v2-v3.md). Turbo v3 falls back to full 200k if &gt;5% of prompt tokens are non-ASCII, and materializes contiguous shortlist weights. D-Cut T=0 keeps rows 0 and 1 unconditionally (tree_sampling.py:230); T&gt;0 uses depth-scaled τ = 0.08·1.35^(d−1).</p>
</details>`;
    },
  };
}
