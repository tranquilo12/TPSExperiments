import path from "node:path";
import * as THREE from "three";
import { parseFragment } from "parse5";
import { build as viteBuild } from "vite";
import { describe, expect, it } from "vitest";
import { BoxField } from "../core/boxfield";
import { SceneHost } from "../core/host";
import { projectGeoZone } from "../core/labels";
import { LineBatch } from "../core/lines";
import { DEFAULT_STATE, Store, fromHashString, mergeHashNavigation, toHashString, type Key } from "../core/state";
import { ROLE_INDEX } from "../core/theme";
import { EXP12, MXFP8, WORKLOADS, decomposePasses, fmtBytes, fmtInt, projBytes, type WorkloadId } from "../data/facts";
import { PRESETS, PRESET_ORDER, configEquals, type Dcut, type PresetId } from "../data/presets";
import {
  COMBINE_SCONV_EQ,
  DFLASH2_SPEC,
  HEAD_Q8_BYTES,
  MOE_EXEC_TIER_META,
  NON_TURBO_COMBINE_EQ,
  ROUTE_MAX_THREADS,
  SHORTLIST_MAX_EXTRA_BYTES,
  SHORTLIST_MAX_EXTRA_ROWS,
  TARGET_HEAD_SPEC,
  VECTOR_ROWS,
  formatActiveKernels,
  resolveRouterOp,
  routeTopK,
  targetHeadEqHtml,
  VISITS,
  VISIT_PASS,
  buildRoundModel,
  draftGeometry,
  effectiveBenchmarkMeta,
  evalDcutTree,
  projPrecTag,
  resolveAttnPacking,
  resolveAttnPrep,
  resolvePackedAttn,
} from "../data/roundModel";
import { HEAD_BF16, HEAD_Q8, STEP_NAMES, attnBytesPerVisit, buildTimelineEvents, computeTelemetry, layerFormat, roundPlan, stepAt } from "../data/telemetry";
import { CAKE_SLICES, PHASES, nextPhaseForSlice } from "../data/phases";
import { STORY_CHAPTERS } from "../data/walkthrough";
import { SCENE_META, SCENE_ORDER } from "../scenes/manifest";
import { attnPackScene } from "../scenes/attnPack";
import { moeCube, moeProjectionAt, moeTileStateAt } from "../scenes/moeCube";
import { packedAttnScene } from "../scenes/packedAttn";
import { pipelineScene } from "../scenes/pipeline";
import { quantCeilingScene } from "../scenes/quantCeiling";
import { SCENES } from "../scenes/registry";
import { scratchScene } from "../scenes/scratch";
import type { SceneCtx } from "../scenes/types";
import { vocabScene } from "../scenes/vocab";
import { Hud, buildInspectorMarkup, sanitizeInspectorInlineHtml } from "../ui/hud";
import { PhaseShell } from "../ui/phaseShell";
import { createGlobalKeyHandler } from "../ui/shortcuts";

function collectParse5Text(node: unknown, out: string[]): void {
  if (!node || typeof node !== "object") return;
  const n = node as { nodeName?: string; value?: string; childNodes?: unknown[]; content?: unknown };
  if (n.nodeName === "#text" && typeof n.value === "string") out.push(n.value);
  if (n.content) collectParse5Text(n.content, out);
  if (Array.isArray(n.childNodes)) {
    for (const c of n.childNodes) collectParse5Text(c, out);
  }
}

function parseHtml5VisibleText(html: string): string {
  const out: string[] = [];
  collectParse5Text(parseFragment(html), out);
  return out.join("");
}

/** Shared lightweight DOM shim that detaches overwritten button children on innerHTML updates. */
class MiniEl {
  tag: string;
  attrs: Record<string, string> = {};
  children: MiniEl[] = [];
  parent: MiniEl | null = null;
  style: Record<string, string> = {};
  listeners = new Map<string, ((e: unknown) => void)[]>();
  value = "";
  _text = "";
  _html = "";
  tabIndex = 0;
  private cls = new Set<string>();
  constructor(tag: string, private doc: MiniDoc) {
    this.tag = tag.toLowerCase();
  }
  get tagName() {
    return this.tag.toUpperCase();
  }
  get dataset() {
    const self = this;
    return new Proxy(
      {},
      {
        get(_t, prop: string) {
          const k = "data-" + prop.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
          return self.attrs[k];
        },
        set(_t, prop: string, val: string) {
          const k = "data-" + prop.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
          self.attrs[k] = String(val);
          return true;
        },
      },
    );
  }
  get className() {
    return [...this.cls].join(" ");
  }
  set className(v: string) {
    this.cls = new Set(v.split(/\s+/).filter(Boolean));
  }
  classList = {
    add: (...names: string[]) => names.forEach((n) => this.cls.add(n)),
    remove: (...names: string[]) => names.forEach((n) => this.cls.delete(n)),
    toggle: (n: string, force?: boolean) => {
      const on = force ?? !this.cls.has(n);
      if (on) this.cls.add(n);
      else this.cls.delete(n);
      return on;
    },
    contains: (n: string) => this.cls.has(n),
  };
  setAttribute(k: string, v: string) {
    this.attrs[k] = String(v);
    if (k === "class") this.className = v;
    if (k === "value") this.value = String(v);
  }
  getAttribute(k: string) {
    return k === "class" ? this.className : (this.attrs[k] ?? null);
  }
  removeAttribute(k: string) {
    delete this.attrs[k];
  }
  get id() {
    return this.attrs.id ?? "";
  }
  set id(v: string) {
    this.attrs.id = v;
  }
  appendChild(c: MiniEl) {
    c.parent = this;
    this.children.push(c);
    return c;
  }
  append(...nodes: (MiniEl | string)[]) {
    for (const n of nodes) {
      if (typeof n === "string") {
        const sp = new MiniEl("span", this.doc);
        sp.textContent = n;
        this.appendChild(sp);
      } else this.appendChild(n);
    }
  }
  insertBefore(n: MiniEl, ref: MiniEl | null) {
    const idx = ref ? this.children.indexOf(ref) : -1;
    n.parent = this;
    if (idx >= 0) this.children.splice(idx, 0, n);
    else this.children.push(n);
    return n;
  }
  remove() {
    if (!this.parent) return;
    const i = this.parent.children.indexOf(this);
    if (i >= 0) this.parent.children.splice(i, 1);
    this.parent = null;
  }
  set textContent(v: string) {
    this._text = v;
    this.children = [];
  }
  get textContent(): string {
    return this._text + this.children.map((c) => c.textContent).join("");
  }
  set innerHTML(html: string) {
    if (this.doc.activeElement && this !== this.doc.activeElement && this.contains(this.doc.activeElement)) {
      this.doc.activeElement = this.doc.body;
    }
    this._html = html;
    this._text = "";
    this.children = [];
    const re = /<button([^>]*)>([\s\S]*?)<\/button>/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(html)) !== null) {
      const btn = new MiniEl("button", this.doc);
      const attrStr = m[1]!;
      for (const a of attrStr.matchAll(/([a-zA-Z0-9_-]+)="([^"]*)"/g)) btn.setAttribute(a[1]!, a[2]!);
      btn._text = m[2]!.replace(/<[^>]+>/g, "");
      this.appendChild(btn);
    }
  }
  get innerHTML() {
    return this._html || this.children.map((c) => c.innerHTML || c.textContent).join(" ");
  }
  contains(target: MiniEl | null): boolean {
    if (!target) return false;
    let cur: MiniEl | null = target;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parent;
    }
    return false;
  }
  matches(sel: string): boolean {
    if (sel.includes(",")) return sel.split(",").some((p) => this.matches(p.trim()));
    const clean = sel.replace(/:not\([^)]+\)/g, "").trim();
    if (!clean) return false;
    const dm = /^([a-z0-9]+)?\[data-iact="(\d+)"\]$/.exec(clean);
    if (dm) return (!dm[1] || this.tag === dm[1]) && this.attrs["data-iact"] === dm[2];
    const parts = clean.split(/\s+/);
    if (parts.length > 1) {
      return this.matches(parts[parts.length - 1]!) && Boolean(this.parent?.closest(parts.slice(0, -1).join(" ")));
    }
    const s = parts[0]!;
    const tc = /^([a-z0-9]+)\.([a-zA-Z0-9_-]+)$/.exec(s);
    if (tc) return this.tag === tc[1] && this.cls.has(tc[2]!);
    if (s.startsWith(".")) return this.cls.has(s.slice(1));
    if (s.startsWith("#")) return this.attrs.id === s.slice(1);
    const am = /^([a-z0-9]+)?\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]$/.exec(s);
    if (am) {
      const tagOk = !am[1] || this.tag === am[1];
      const attrVal = this.attrs[am[2]!];
      return tagOk && (am[3] !== undefined ? attrVal === am[3] : attrVal !== undefined);
    }
    return this.tag === s;
  }
  querySelector(sel: string): MiniEl | null {
    for (const c of this.children) {
      if (c.matches(sel)) return c;
      const deep = c.querySelector(sel);
      if (deep) return deep;
    }
    return null;
  }
  querySelectorAll(sel: string): MiniEl[] {
    const out: MiniEl[] = [];
    for (const c of this.children) {
      if (c.matches(sel)) out.push(c);
      out.push(...c.querySelectorAll(sel));
    }
    return out;
  }
  closest(sel: string): MiniEl | null {
    let cur: MiniEl | null = this;
    while (cur) {
      if (cur.matches(sel)) return cur;
      cur = cur.parent;
    }
    return null;
  }
  focus() {
    this.doc.activeElement = this;
  }
  blur() {
    if (this.doc.activeElement === this) this.doc.activeElement = this.doc.body;
  }
  addEventListener(type: string, fn: (e: unknown) => void) {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  removeEventListener(type: string, fn: (e: unknown) => void) {
    const list = this.listeners.get(type) ?? [];
    this.listeners.set(
      type,
      list.filter((x) => x !== fn),
    );
  }
  dispatchEvent(ev: { type?: string; target?: MiniEl; [k: string]: unknown }) {
    let cur: MiniEl | null = this;
    const eventObj = { ...ev, target: ev.target ?? this, preventDefault() {}, stopPropagation() {} };
    while (cur) {
      for (const fn of cur.listeners.get(ev.type ?? "click") ?? []) fn(eventObj);
      cur = cur.parent;
    }
  }
  click() {
    this.dispatchEvent({ type: "click", target: this });
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 100, bottom: 10, width: 100, height: 10 };
  }
  get scrollWidth() {
    return 100;
  }
  get clientWidth() {
    return 100;
  }
  get offsetLeft() {
    return 0;
  }
  get offsetWidth() {
    return 20;
  }
}

class MiniDoc {
  body: MiniEl;
  activeElement: MiniEl | null;
  listeners = new Map<string, ((e: unknown) => void)[]>();
  constructor() {
    this.body = new MiniEl("body", this);
    this.activeElement = this.body;
  }
  createElement(tag: string) {
    return new MiniEl(tag, this);
  }
  querySelector(sel: string) {
    return this.body.querySelector(sel);
  }
  querySelectorAll(sel: string) {
    return this.body.querySelectorAll(sel);
  }
  addEventListener(type: string, fn: (e: unknown) => void) {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  removeEventListener(type: string, fn: (e: unknown) => void) {
    const list = this.listeners.get(type) ?? [];
    this.listeners.set(
      type,
      list.filter((x) => x !== fn),
    );
  }
}

async function withMiniDom<T>(fn: (miniDoc: MiniDoc, root: HTMLElement) => Promise<T>): Promise<T> {
  const prevDoc = (globalThis as { document?: unknown }).document;
  const prevWin = (globalThis as { window?: unknown }).window;
  const prevGCS = (globalThis as { getComputedStyle?: unknown }).getComputedStyle;
  const prevHtmlEl = (globalThis as { HTMLElement?: unknown }).HTMLElement;
  const miniDoc = new MiniDoc();
  (globalThis as { document?: unknown }).document = miniDoc;
  (globalThis as { window?: unknown }).window = {
    innerWidth: 1440,
    addEventListener() {},
    removeEventListener() {},
  };
  (globalThis as { getComputedStyle?: unknown }).getComputedStyle = () => ({ display: "block" });
  (globalThis as { HTMLElement?: unknown }).HTMLElement = MiniEl;
  const root = miniDoc.createElement("div") as unknown as HTMLElement;
  miniDoc.body.appendChild(root as unknown as MiniEl);
  try {
    return await fn(miniDoc, root);
  } finally {
    (globalThis as { document?: unknown }).document = prevDoc;
    (globalThis as { window?: unknown }).window = prevWin;
    (globalThis as { getComputedStyle?: unknown }).getComputedStyle = prevGCS;
    (globalThis as { HTMLElement?: unknown }).HTMLElement = prevHtmlEl;
  }
}

describe("Scientific validity of interactive experiments & RoundModel", () => {
  it("suppresses impossible tok/s when R=1 or other unmeasured knobs change on Turbo v3", () => {
    const baseCfg = PRESETS["turbo-v3"].config;
    // R=1 must NEVER claim 4.01 tokens/round or 187.13 tok/s!
    const r1Cfg = { ...baseCfg, R: 1 };
    const r1Model = buildRoundModel(r1Cfg, "turbo-v3", true);
    const r1Tele = computeTelemetry(r1Cfg, "turbo-v3", true, r1Model);

    expect(r1Tele.regime).toBe("what-if");
    expect(r1Tele.tokensPerRound).toBeNull();
    expect(r1Tele.tps).toBeNull();
    expect(r1Tele.qualityVerdict).toBe("Not tested");

    // Recorded preset remains exact
    const recModel = buildRoundModel(baseCfg, "turbo-v3", true);
    const recTele = computeTelemetry(baseCfg, "turbo-v3", true, recModel);
    expect(recTele.regime).toBe("recorded");
    expect(recTele.tps).toBeCloseTo(113.05, 2);
    expect(recTele.qualityVerdict).toBe("Pass");
  });

  it("distinguishes workload changes from the recorded single-chat anchor", () => {
    const baseCfg = PRESETS["turbo-v3"].config;
    expect(baseCfg.workload).toBe("chat1");
    expect(configEquals(baseCfg, { ...baseCfg, workload: "chatcode" })).toBe(false);
  });

  it("models D-Cut active row reduction monotonically in bytes and roundMs", () => {
    const baseCfg = PRESETS["turbo-v3"].config;
    const tOff = computeTelemetry({ ...baseCfg, dcut: "off" }, "turbo-v3", true, buildRoundModel({ ...baseCfg, dcut: "off" }, "turbo-v3", true));
    const t20 = computeTelemetry({ ...baseCfg, dcut: "0.20" }, "turbo-v3", true, buildRoundModel({ ...baseCfg, dcut: "0.20" }, "turbo-v3", true));
    const t25 = computeTelemetry({ ...baseCfg, dcut: "0.25" }, "turbo-v3", true, buildRoundModel({ ...baseCfg, dcut: "0.25" }, "turbo-v3", true));

    expect(tOff.bytes.moe).toBeGreaterThan(t20.bytes.moe);
    expect(t20.bytes.moe).toBeGreaterThan(t25.bytes.moe);
    expect(tOff.roundMs).toBeGreaterThan(t20.roundMs);
    expect(t20.roundMs).toBeGreaterThan(t25.roundMs);
  });

  it("sums byte breakdown components cleanly to bytes.total", () => {
    for (const pid of Object.keys(PRESETS) as (keyof typeof PRESETS)[]) {
      const p = PRESETS[pid];
      const rm = buildRoundModel(p.config, pid, p.tier === "turbo");
      const tel = computeTelemetry(p.config, pid, p.tier === "turbo", rm);
      const b = tel.bytes;
      expect(b.moe + b.attn + b.router + b.ctrl + b.head + b.drafter + b.draftHead).toBeCloseTo(b.total, 0);
    }
  });

  it("enforces exact T=0 cumulative D-Cut rule and i <= 1 unconditional retention", () => {
    const tree20 = evalDcutTree(8, "0.20");
    // Row 0 & 1 unconditional
    expect(tree20[0]!.keep).toBe(true);
    expect(tree20[1]!.keep).toBe(true);
    // Node 5 has condP=0.23 >= 0.20, but parent 1 has 0.62 -> cumP = 0.1426 < 0.20 -> MUST CUT!
    expect(tree20[5]!.condP).toBeCloseTo(0.23, 4);
    expect(tree20[5]!.cumP).toBeCloseTo(0.62 * 0.23, 4);
    expect(tree20[5]!.keep).toBe(false);
    // Node 2 has condP=0.24 -> kept at 0.20, cut at 0.25
    expect(tree20[2]!.keep).toBe(true);
    const tree25 = evalDcutTree(8, "0.25");
    expect(tree25[2]!.keep).toBe(false);
  });

  it("resolves single_in attention packing only on pass 1 of sliding layers", () => {
    const pass1Sliding = resolveAttnPacking("qvgo8", false, true);
    expect(pass1Sliding.packs[0]!.name).toContain("[Q; Gate; V]");

    const pass2Sliding = resolveAttnPacking("qvgo8", false, false);
    expect(pass2Sliding.packs[0]!.name).toContain("[Q; Gate]");
    expect(pass2Sliding.packs.some((p) => p.name.startsWith("V"))).toBe(true);

    const global = resolveAttnPacking("qvgo8", true, true);
    expect(global.packs[0]!.name).toContain("[Q; Gate]");
  });

  it("partitions roundPlan and builds continuous timeline events across all 48 visits", () => {
    const plan = roundPlan(35.48, true, PRESETS["turbo-v3"].config);
    expect(plan.visits).toHaveLength(48);
    expect(plan.visits[0]!.t0).toBeCloseTo(plan.stages[0]!.t1, 6);
    expect(plan.visits[47]!.t1).toBeCloseTo(plan.stages[2]!.t0, 6);
    expect(plan.stages[2]!.t1).toBeCloseTo(35.48, 6);

    const events = buildTimelineEvents(plan, 0, plan.total, true);
    // Draft + 48 visits + Head verify = 50 ordered events
    expect(events).toHaveLength(50);
    for (let i = 1; i < events.length; i++) {
      expect(events[i]!.t).toBeGreaterThan(events[i - 1]!.t);
    }
  });

  it("matches computeTelemetry with and without RoundModel across all 192 sampled configs", () => {
    const widths = [1, 4, 8, 12];
    const dcuts: Dcut[] = ["off", "0.20", "0.25"];
    for (const pid of PRESET_ORDER) {
      const base = PRESETS[pid].config;
      for (const after of [true, false]) {
        for (const R of widths) {
          for (const dcut of dcuts) {
            const cfg = { ...base, R, dcut };
            const rm = buildRoundModel(cfg, pid, after);
            const withModel = computeTelemetry(cfg, pid, after, rm);
            const withoutModel = computeTelemetry(cfg, pid, after);

            expect(withModel.bytes.total).toBeCloseTo(withoutModel.bytes.total, 0);
            expect(withModel.bytes.drafter).toBe(withoutModel.bytes.drafter);
            expect(withModel.cells.find((c) => c.key === "experts")).toEqual(
              withoutModel.cells.find((c) => c.key === "experts"),
            );
            expect(withModel.cells.find((c) => c.key === "launch")!.value).toBe(
              withoutModel.cells.find((c) => c.key === "launch")!.value,
            );
            expect(withModel.cells.find((c) => c.key === "launch")!.value).toBe(rm.dispatchLabel);
            expect(withModel.cells.find((c) => c.key === "launch")!.kind).toBe(rm.dispatchCountKind);
          }
        }
      }
    }
  });

  it("sets acceptedPath=null for unmeasured combinations and surfaces honest untested caveats/risks", () => {
    const baseCfg = PRESETS["turbo-v3"].config;
    const unmeasCfg = { ...baseCfg, R: 4, dcut: "0.25" as const };
    const rmUnmeas = buildRoundModel(unmeasCfg, "turbo-v3", true);
    expect(rmUnmeas.acceptedPath).toBeNull();
    expect(rmUnmeas.acceptedKind).toBe("unmeasured");

    const k8Untested = computeTelemetry({ ...baseCfg, R: 4, attn: "k8" }, "turbo-v3", true);
    expect(k8Untested.qualityVerdict).toBe("Risk (untested)");

    const nvUntested = computeTelemetry({ ...baseCfg, R: 4, l2023: "nvfp4" }, "turbo-v3", true);
    expect(nvUntested.qualityVerdict).toBe("Risk (untested)");

    const slUntested = computeTelemetry({ ...baseCfg, R: 4, shortlist: "49152" }, "turbo-v3", true);
    expect(slUntested.qualityVerdict).toBe("Caution (untested)");
  });

  it("models paired Exp 12 L20-23 toggle and enforces quality caveats/failures", () => {
    const expRefCfg = PRESETS["exp12-mxfp8"].config;
    const expRefTel = computeTelemetry(expRefCfg, "exp12-mxfp8", true, buildRoundModel(expRefCfg, "exp12-mxfp8", true));
    const expNvTel = computeTelemetry(PRESETS.exp12.config, "exp12", true, buildRoundModel(PRESETS.exp12.config, "exp12", true));

    expect(expNvTel.roundMs).toBeLessThan(expRefTel.roundMs);
    expect(expNvTel.tps).not.toBeNull();
    expect(expNvTel.tps!).toBeLessThan(expRefTel.tps!);
    expect(expNvTel.qualityVerdict).toBe("Fail");

    const baseCfg = PRESETS["turbo-v3"].config;
    const nvUntestedTel = computeTelemetry({ ...baseCfg, l2023: "nvfp4" }, "turbo-v3", true);
    expect(nvUntestedTel.qualityVerdict).toBe("Risk (untested)");

    const sl49 = computeTelemetry({ ...baseCfg, shortlist: "49152" }, "turbo-v3", true);
    expect(sl49.qualityVerdict).toBe("Caveat");

    const k8 = computeTelemetry({ ...baseCfg, attn: "k8" }, "turbo-v3", true);
    expect(k8.qualityVerdict).toBe("Risk (untested)");

    const broad8 = computeTelemetry({ ...baseCfg, attn: "broad8" }, "turbo-v3", true);
    expect(broad8.qualityVerdict).toBe("Risk (untested)");

    const v1Cfg = PRESETS["turbo-v1"].config;
    const exp10K8 = computeTelemetry({ ...v1Cfg, attn: "k8" }, "turbo-v1", true);
    expect(exp10K8.qualityVerdict).toBe("Risk (KL)");

    const exp10Broad8 = computeTelemetry({ ...v1Cfg, attn: "broad8" }, "turbo-v1", true);
    expect(exp10Broad8.qualityVerdict).toBe("Fail");
  });

  it("supports full metadata, objects, events, equations & describeObject across all 7 scenes without WebGL", async () => {
    expect(SCENE_ORDER).toHaveLength(7);
    const store = new Store("");
    store.applyPreset("turbo-v3" as PresetId);
    const host = new SceneHost(null, store, SCENES.load);

    for (const id of SCENE_ORDER) {
      const mod = await host.mount(id, 0);
      expect(mod).not.toBeNull();
      const m = mod!;
      const meta = host.metaCtx();
      const cap = m.caption(store.s, meta);
      expect(cap.length).toBeGreaterThan(80);

      const eq = m.equation?.(host.t, store.s, meta) ?? null;
      expect(eq).not.toBeNull();
      expect(eq!.label.length).toBeGreaterThan(2);
      expect(eq!.html.length).toBeGreaterThan(5);

      const objs = m.objects?.(store.s, meta) ?? [];
      expect(objs.length).toBeGreaterThan(0);
      for (const ref of objs) {
        const desc = m.describeObject?.(ref.field, ref.index, store.s, meta) ?? null;
        expect(desc).not.toBeNull();
        expect(desc!.title.length).toBeGreaterThan(2);
        expect(desc!.rows.length).toBeGreaterThan(0);
      }

      const evs = host.events(store.s);
      if (id === "pipeline") expect(evs).toHaveLength(50);
      if (id === "scratch") expect(evs).toHaveLength(5);
      if (id === "attn-pack") expect(evs).toHaveLength(4);
      for (let i = 1; i < evs.length; i++) {
        expect(evs[i]!.t).toBeGreaterThan(evs[i - 1]!.t);
      }

      if (id === "vocab" && m.phaseLabel) {
        const total = host.plan.total;
        expect(m.phaseLabel(host.plan.stages[0]!.t1 * 0.5, store.s, meta)).toContain("Shortlist draft");
        expect(m.phaseLabel(total * 0.5, store.s, meta)).toContain("D-Cut");
        expect(m.phaseLabel(total * 0.96, store.s, meta)).toContain("Full 201,024 verify");
      }
    }
    store.dispose();
  });

  it("keeps Exp 12 Before as Turbo MXFP8 control (108.935 tok/s, qvgo8, 6 dispatches)", () => {
    const rmBefore = buildRoundModel(PRESETS.exp12.config, "exp12", false);
    expect(rmBefore.effectiveTier).toBe("turbo");
    expect(rmBefore.attnPrecEffective).toBe("qvgo8");
    expect(rmBefore.headMode).toBe("q8");
    expect(rmBefore.dispatchCount).toBe(6);
    expect(rmBefore.l2023Effective).toBe("mxfp8");

    const telBefore = computeTelemetry(PRESETS.exp12.config, "exp12", false, rmBefore);
    expect(telBefore.regime).toBe("recorded");
    expect(telBefore.tps).toBeCloseTo(EXP12.mxfp8.tps.v, 3);
    expect(telBefore.qualityVerdict).toBe("Pass");
  });

  it("reports Risk (untested) when failing components are mixed into untested D-Cut or shortlist combos", () => {
    const baseCfg = PRESETS["turbo-v1"].config;
    const mixed = { ...baseCfg, attn: "broad8" as const, dcut: "0.25" as const, shortlist: "49152" as const };
    const tel = computeTelemetry(mixed, "turbo-v1", true);
    expect(tel.qualityVerdict).toBe("Risk (untested)");
  });

  it("keeps RoundModel, telemetry, and vocab coherent when Stock toggles After (q8 head)", async () => {
    const cfg = PRESETS.stock.config;
    const rm = buildRoundModel(cfg, "stock", true);
    expect(rm.headMode).toBe("q8");
    const tel = computeTelemetry(cfg, "stock", true, rm);
    expect(tel.bytes.head).toBe(HEAD_Q8);

    const store = new Store("#scene=vocab&preset=stock&ab=after");
    const host = new SceneHost(null, store, SCENES.load);
    const mod = (await host.mount("vocab", 0))!;
    const cap = mod.caption(store.s, host.metaCtx());
    expect(cap).toContain('<tr class="on"><td>Shared 8-bit head (gs64)</td>');
    expect(mod.describeObject!("chunks", 0, store.s, host.metaCtx())!.rows[1]![1]).toBe(
      "8-bit affine gs64 + fp32 scale, bias",
    );
    store.dispose();
  });

  it("preserves exact step/visit for all 50/50 Pipeline timeline events across toFixed(5) URL round-trip", () => {
    const p = PRESETS["turbo-v3"];
    const plan = roundPlan(p.anchor.roundMs.v, p.drafter, p.config);
    const evs = buildTimelineEvents(plan, 0, plan.total, p.drafter);
    expect(evs).toHaveLength(50);

    for (const ev of evs) {
      const hash = toHashString({ ...DEFAULT_STATE, preset: "turbo-v3", scene: "pipeline", tMs: ev.t });
      const parsed = fromHashString(hash, DEFAULT_STATE);
      expect(parsed.tMs).toBeDefined();
      const expected = stepAt(plan, ev.t);
      const actual = stepAt(plan, parsed.tMs!);
      expect(actual.step).toBe(expected.step);
      expect(actual.visit?.visit).toBe(expected.visit?.visit);
    }
  });

  it("resolves R=12 vs R=16 GEMM fallback and Wave 10 Toy 2x3 + vocab contracts", async () => {
    const d12 = resolvePackedAttn(12, 64, true, true);
    expect(d12.mode).toBe("packed");
    const d16 = resolvePackedAttn(16, 64, true, true);
    expect(d16.mode).toBe("gemm");

    const store = new Store("#scene=packed-attn&preset=turbo-v3&R=16");
    const host = new SceneHost(null, store, SCENES.load);
    const packedMod = (await host.mount("packed-attn", 0))!;
    const packedEvs = packedMod.events!(host.plan, store.s);
    expect(packedEvs.some((e) => e.label.includes("GEMM"))).toBe(true);

    store.set({ scene: "moe-cube", opts: { "moe-cube.scale": "toy", "moe-cube.layer": "3" } });
    const moeMod = (await host.mount("moe-cube", 0))!;
    const toyEvs = moeMod.events!(host.plan, store.s);
    expect(toyEvs).toHaveLength(6);
    expect(moeMod.timeDisplay?.(toyEvs[2]!.t, store.s, host.metaCtx())).toBe("Toy 2×3 · Step 3/6");
    expect(moeMod.objects!(store.s, host.metaCtx())).toHaveLength(6);
    const toyCap = moeMod.caption(store.s, host.metaCtx());
    expect(toyCap).toContain("+1.750");
    expect(toyCap).toContain("+0.0625");
    expect(toyCap).toContain("−0.250");
    expect(toyCap).toContain("+0.625");

    store.set({ scene: "vocab" });
    const vocabMod = (await host.mount("vocab", 0))!;
    const vEvs = vocabMod.events!(host.plan, store.s);
    expect(vEvs).toHaveLength(3);
    expect(vEvs[0]!.label).toContain("Draft");
    expect(vEvs[1]!.label).toContain("D-Cut");
    expect(vEvs[2]!.label).toContain("Full 201,024 target verify");
    expect(vEvs[2]!.label).toContain("[:200,058]");
    expect(vEvs[0]!.t).toBeLessThan(host.plan.stages[0]!.t1);
    expect(vEvs[1]!.t).toBeGreaterThan(host.plan.stages[1]!.t0);
    expect(vEvs[1]!.t).toBeLessThan(host.plan.stages[1]!.t1);
    expect(vEvs[2]!.t).toBeGreaterThan(host.plan.stages[2]!.t0);
    store.dispose();
  });

  it("keeps Exp 12 Before coherent across all 7 scenes (MXFP8 L21, qvgo8, v3, packed, 3.89 tok/rd)", async () => {
    const store = new Store("#preset=exp12&ab=before");
    const host = new SceneHost(null, store, SCENES.load);
    expect(host.round.acceptedTokensTarget).toBeCloseTo(EXP12.mxfp8.tokens.v, 4);
    expect(host.round.acceptedProvenance).toBe("measured");
    expect(host.round.acceptedPath).toHaveLength(4);

    // Live-sync SceneHost on config changes just like main.ts
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
    });

    // Pipeline
    const pipeMod = (await host.mount("pipeline", 0))!;
    const pipeCap = pipeMod.caption(store.s, host.metaCtx());
    expect(pipeCap).toContain("3.89");
    expect(pipeCap).not.toContain("3.53");

    // Expert cube at L21 -> MXFP8
    store.set({ scene: "moe-cube", opts: { "moe-cube.layer": "21" } });
    const moeMod = (await host.mount("moe-cube", 0))!;
    const moeCap = moeMod.caption(store.s, host.metaCtx());
    expect(moeCap).toContain("MXFP8");
    const litExp = host.round.routing.sample.runs[0]!.expert;
    const litDesc = moeMod.describeObject!("lit", litExp, store.s, host.metaCtx())!;
    expect(litDesc.rows.find((r) => r[0] === "Distinct / Logical")?.[1]).toContain(
      `${projBytes(MXFP8).toLocaleString("en-US")} B`,
    );

    // L2 scratch -> v3 (6 dispatches, not 22)
    store.set({ scene: "scratch" });
    const scMod = (await host.mount("scratch", 0))!;
    expect(scMod.caption(store.s, host.metaCtx())).toContain("Single-primitive L2 scratch");

    // Attention pack -> qvgo8 (33.14 MB)
    store.set({ scene: "attn-pack" });
    const attnMod = (await host.mount("attn-pack", 0))!;
    expect(attnMod.caption(store.s, host.metaCtx())).toContain("Active: <b>qvgo8</b>");

    // Packed attn -> packed (not stock vector)
    store.set({ scene: "packed-attn" });
    const paMod = (await host.mount("packed-attn", 0))!;
    expect(paMod.caption(store.s, host.metaCtx())).toContain("1-pass packed SDPA");

    // Vocab -> 3.89 tok/rd measured
    store.set({ scene: "vocab" });
    const vMod = (await host.mount("vocab", 0))!;
    const vCap = vMod.caption(store.s, host.metaCtx());
    expect(vCap).toContain("3.89 tok/rd");
    expect(vCap).toContain('<td class="s">measured</td>');

    // Speed ceiling -> highlights MXFP8 (not NVFP4)
    store.set({ scene: "quant-ceiling" });
    const qcMod = (await host.mount("quant-ceiling", 0))!;
    const qcCap = qcMod.caption(store.s, host.metaCtx());
    expect(qcCap).toContain('<tr class="on"><td>MXFP8');
    expect(qcMod.equation!(host.t, store.s, host.metaCtx())!.label).toContain("MXFP8");
    store.dispose();
  });

  it("guards Pipeline R=1 takeaway against stale 4.01 claim and checks vocab provenance matrix", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3&R=1");
    const host = new SceneHost(null, store, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
    });
    const pipeMod = (await host.mount("pipeline", 0))!;
    const pipeCap = pipeMod.caption(store.s, host.metaCtx());
    expect(pipeCap).not.toContain("4.01");
    expect(pipeCap).toContain("unmeasured");

    // vocab provenance matrix
    store.set({ scene: "vocab", R: 1 });
    expect(host.round.effectiveRowsKind).toBe("derived");

    store.applyPreset("turbo-v3");
    store.set({ scene: "vocab" });
    expect(host.round.effectiveRowsKind).toBe("measured");
    expect(host.round.acceptedProvenance).toBe("measured");

    store.set({ R: 12 });
    const vMod = (await host.mount("vocab", 0))!;
    expect(host.round.effectiveRowsKind).toBe("modelled");
    const cap12 = vMod.caption(store.s, host.metaCtx());
    expect(cap12).toContain('<td class="s">modelled</td>');
    expect(cap12).toContain('<td class="s">unmeasured</td>');

    store.set({ R: 8, l2023: "nvfp4" });
    expect(host.round.acceptedProvenance).toBe("modelled");
    const capNv = vMod.caption(store.s, host.metaCtx());
    expect(capNv).toContain("3.64 tok/rd");
    expect(capNv).toContain('<td class="s">modelled</td>');
    store.dispose();
  });

  it("keeps packedAttn coherent across vector, packed (64-key URL), and gemm modes", async () => {
    const store64 = new Store("#scene=packed-attn&preset=turbo-v3&o.packed-attn.keys=64");
    const host64 = new SceneHost(null, store64, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store64.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host64.recompute(s);
    });
    const pa = (await host64.mount("packed-attn", 0))!;
    expect(store64.opt("packed-attn", "keys", "512")).toBe("64");
    const tMidNow = () => {
      const v3 = host64.plan.visits[3]!;
      return v3.t0 + (v3.tAttn - v3.t0) * 0.5;
    };

    // packed mode (R=8, keys=64)
    expect(pa.caption(store64.s, host64.metaCtx())).toContain("At 64 keys (64–1,023)");
    expect(pa.equation!(tMidNow(), store64.s, host64.metaCtx())!.html).toContain("softmax_block");
    expect(pa.describeObject!("out", 0, store64.s, host64.metaCtx())!.rows[1]![1]).toContain("merge 4 blocks");

    // vector mode (R=1)
    store64.set({ R: 1 });
    expect(pa.caption(store64.s, host64.metaCtx())).toContain("stock vector SDPA sweeps");
    expect(pa.equation!(tMidNow(), store64.s, host64.metaCtx())!.html).toContain("SDPA");
    expect(pa.describeObject!("out", 0, store64.s, host64.metaCtx())!.rows[1]![1]).toContain("head-row sweeps");

    // gemm mode (R=16)
    store64.set({ R: 16 });
    expect(pa.caption(store64.s, host64.metaCtx())).toContain("switches to MLX batched GEMM");
    expect(pa.equation!(tMidNow(), store64.s, host64.metaCtx())!.label).toContain("GEMM");
    expect(pa.describeObject!("out", 0, store64.s, host64.metaCtx())!.rows[1]![1]).toContain("batched GEMM");
    store64.dispose();
  });

  it("restores all 50/50 events cleanly on a fresh SceneHost for turbo-v3, exp12 After, and exp12 Before", async () => {
    const cases: { preset: PresetId; after: boolean; ab: "before" | "after" }[] = [
      { preset: "turbo-v3", after: true, ab: "after" },
      { preset: "exp12", after: true, ab: "after" },
      { preset: "exp12", after: false, ab: "before" },
    ];
    for (const c of cases) {
      const p = PRESETS[c.preset];
      const seedStore = new Store(`#scene=pipeline&preset=${c.preset}&ab=${c.ab}`);
      const seedHost = new SceneHost(null, seedStore, SCENES.load);
      const evs = buildTimelineEvents(seedHost.plan, 0, seedHost.plan.total, p.drafter);
      expect(evs).toHaveLength(50);

      for (const ev of evs) {
        const hash = `#scene=pipeline&preset=${c.preset}&ab=${c.ab}&t=${ev.t.toFixed(5)}`;
        const freshStore = new Store(hash);
        const freshHost = new SceneHost(null, freshStore, SCENES.load);
        await freshHost.mount("pipeline", 0);
        const expected = stepAt(seedHost.plan, ev.t);
        const actual = stepAt(freshHost.plan, freshStore.s.tMs!);
        expect(actual.step).toBe(expected.step);
        expect(actual.visit?.visit).toBe(expected.visit?.visit);
        freshStore.dispose();
      }
      seedStore.dispose();
    }
  });

  it("verifies Toy 2x3 matrix oracle and moeCube phaseLabel consistency", async () => {
    // Independent matrix oracle for Toy 2x3 (V=2 rows, N=2 outputs, K=3 inputs)
    const X = [
      [1.0, -0.5, 2.0],
      [0.5, 1.0, 1.5],
    ];
    const W = [
      [1.5, -2.0, 0.5],
      [-1.0, 1.5, 1.0],
    ];
    const s = [0.5, 0.25];
    const g = 1.0;

    const store = new Store("#scene=moe-cube&preset=turbo-v1&o.moe-cube.scale=toy&o.moe-cube.layer=3");
    const host = new SceneHost(null, store, SCENES.load);
    const moeMod = (await host.mount("moe-cube", 0))!;
    const meta = host.metaCtx();

    for (let v = 0; v < 2; v++) {
      for (let r = 0; r < 2; r++) {
        let dot = 0;
        for (let k = 0; k < 3; k++) dot += X[v]![k]! * W[r]![k]!;
        const expectedY = g * s[r]! * dot;
        const info = moeMod.describeObject!("toyY", v * 2 + r, store.s, meta)!;
        expect(info.title).toBe(`Output Y[${v},${r}]`);
        expect(info.rows[0]![1]).toBe(dot.toFixed(2));
        expect(info.rows[1]![1]).toContain(expectedY.toString());
      }
    }

    const toyEvs = moeMod.events!(host.plan, store.s);
    expect(toyEvs).toHaveLength(6);
    for (const ev of toyEvs) {
      expect(moeMod.phaseLabel!(ev.t, store.s, meta)).toBe(ev.label);
    }

    // Switching back to full returns null phaseLabel
    store.setOpt("moe-cube", "scale", "full");
    expect(moeMod.phaseLabel!(toyEvs[0]!.t, store.s, meta)).toBeNull();
    store.dispose();
  });

  it("distinguishes Candidate A (attn=bf16) from Candidate B (attn=head8) in head mode & bytes", () => {
    const baseCfg = PRESETS["turbo-v3"].config;
    const candA = { ...baseCfg, attn: "bf16" as const };
    const candB = { ...baseCfg, attn: "head8" as const };
    const rmA = buildRoundModel(candA, "turbo-v3", true);
    const rmB = buildRoundModel(candB, "turbo-v3", true);

    expect(rmA.headMode).toBe("bf16");
    expect(rmA.sharedHead).toBe(false);
    expect(rmB.headMode).toBe("q8");
    expect(rmB.sharedHead).toBe(true);

    const telA = computeTelemetry(candA, "turbo-v3", true, rmA);
    const telB = computeTelemetry(candB, "turbo-v3", true, rmB);
    expect(telA.bytes.head).toBe(HEAD_BF16);
    expect(telB.bytes.head).toBe(HEAD_Q8);
    expect(telA.bytes.total).toBeGreaterThan(telB.bytes.total + (HEAD_BF16 - HEAD_Q8) - 1);
    expect(telA.roundMs).toBeGreaterThan(telB.roundMs);
  });

  it("treats #preset=exp12&ab=before&l20=mxfp8 identically to #preset=exp12&ab=before", () => {
    const cfgBefore = PRESETS.exp12.config;
    const cfgExplicitMxfp8 = { ...PRESETS.exp12.config, l2023: "mxfp8" as const };
    const rm1 = buildRoundModel(cfgBefore, "exp12", false);
    const rm2 = buildRoundModel(cfgExplicitMxfp8, "exp12", false);
    const tel1 = computeTelemetry(cfgBefore, "exp12", false, rm1);
    const tel2 = computeTelemetry(cfgExplicitMxfp8, "exp12", false, rm2);

    expect(rm1.effectivePresetId).toBe("exp12-mxfp8");
    expect(rm2.effectivePresetId).toBe("exp12-mxfp8");
    expect(tel2.regime).toBe("recorded");
    expect(tel2.tps).toBeCloseTo(tel1.tps!, 4);
    expect(tel2.qualityVerdict).toBe("Pass");
    expect(tel2.bytes.total).toBeCloseTo(tel1.bytes.total, 0);
  });

  it("keeps packedAttn production WebGL field inspectors & 1,024-key comparison coherent across modes", async () => {
    const store = new Store("#scene=packed-attn&preset=turbo-v3&o.packed-attn.keys=64");
    const host = new SceneHost(null, store, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
    });

    const mod = (await SCENES.load("packed-attn"))();
    const fields = new Map<string, BoxField>();
    const root = new THREE.Group();
    const batches: LineBatch[] = [];
    const stubLabel = () => ({
      el: { classList: { toggle() {} } },
      setHtml() {},
      setAt() {},
      show() {},
    });
    const fakeCtx = {
      engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
      root,
      labels: { add: stubLabel, setGeoZones() {}, allowGeoOverlap() {} } as unknown as SceneCtx["labels"],
      store,
      field: (o: Parameters<SceneCtx["field"]>[0]) => {
        const bf = new BoxField(o);
        fields.set(o.name, bf);
        return bf;
      },
      lines: (cap: number) => {
        const b = new LineBatch(cap);
        batches.push(b);
        return b;
      },
      tele: () => host.tele,
      plan: () => host.plan,
      round: () => host.round,
      opt: (k: string) => store.opt("packed-attn", k, mod.options?.find((o) => o.key === k)?.def ?? ""),
      t: () => host.t,
    } as SceneCtx;

    mod.build(fakeCtx);
    mod.sync(store.s, null);

    // R=1 vector SDPA: WebGL kv/q/part fields must NOT claim packed Pass 1 TG or partials
    store.set({ R: 1 });
    mod.sync(store.s, new Set<Key>(["R"]));
    expect(fields.get("kv")!.describe!(0)!.rows[4]![0]).toBe("Vector SDPA");
    expect(fields.get("part")!.describe!(0)).toBeNull();
    expect(mod.objects!(store.s, host.metaCtx()).some((o) => o.field === "part")).toBe(false);

    // R=16 GEMM: WebGL kv/q/part fields reflect batched GEMM and omit partials object
    store.set({ R: 16 });
    mod.sync(store.s, new Set<Key>(["R"]));
    expect(fields.get("kv")!.describe!(0)!.rows[4]![0]).toBe("GEMM path");
    expect(fields.get("q")!.describe!(0)!.rows[2]![0]).toBe("Batched row");
    expect(fields.get("part")!.describe!(0)).toBeNull();
    expect(mod.objects!(store.s, host.metaCtx()).some((o) => o.field === "part")).toBe(false);

    // R=8, 1024 keys: both Before and After use packed attention; takeaway must say so honestly
    store.set({ R: 8 });
    store.setOpt("packed-attn", "keys", "1024");
    mod.sync(store.s, new Set<Key>(["R", "opts"]));
    const cap1024 = mod.caption(store.s, host.metaCtx());
    expect(cap1024).toContain("both stock and Turbo already use 1-pass packed SDPA");
    expect(cap1024).not.toContain("turns 24× KV sweeps into 1 shared pass");

    for (const bf of fields.values()) bf.dispose();
    for (const b of batches) b.dispose();
    store.dispose();
  });

  it("picks an exact V=2 expert run in Toy 2x3 mode and prevents false hardware/text claims", async () => {
    // R5-05: turbo-v1 Toy 2x3 must pick an expert with exact count===2, matching WebGL & fallback
    const storeV1 = new Store("#scene=moe-cube&preset=turbo-v1&o.moe-cube.scale=toy");
    const hostV1 = new SceneHost(null, storeV1, SCENES.load);
    const moeMod = (await hostV1.mount("moe-cube", 0))!;
    const runs = hostV1.round.routing.sample.runs;
    const expectedV2 = runs.find((r) => r.count === 2)!;
    expect(expectedV2).toBeDefined();

    const capV1 = moeMod.caption(storeV1.s, hostV1.metaCtx());
    expect(capV1).toContain(`Expert #${expectedV2.expert}`);
    expect(capV1).toContain("exact V=2 run");
    expect(moeMod.describeObject!("toyX", 0, storeV1.s, hostV1.metaCtx())!.rows.some((r) => r[1].includes(`#${expectedV2.expert}`))).toBe(true);

    // R=1 Toy mode clearly states illustrative V=2 independent of R=1
    const storeR1 = new Store("#scene=moe-cube&preset=turbo-v3&R=1&o.moe-cube.scale=toy");
    const hostR1 = new SceneHost(null, storeR1, SCENES.load);
    const moeR1 = (await hostR1.mount("moe-cube", 0))!;
    expect(moeR1.caption(storeR1.s, hostR1.metaCtx())).toContain("independent of R=1");

    // R5-06 & R5-10: Stock Pipeline omits L2/SLC scratch & states 6.42 GB without claiming qvgo8
    const storeStock = new Store("#scene=pipeline&preset=stock&ab=before");
    const hostStock = new SceneHost(null, storeStock, SCENES.load);
    const pipeStock = (await hostStock.mount("pipeline", 0))!;
    expect(pipeStock.objects!(storeStock.s, hostStock.metaCtx()).some((o) => o.label.includes("L2/SLC scratch"))).toBe(false);
    expect(pipeStock.describeObject!("gpu", 1, storeStock.s, hostStock.metaCtx())!.title).toContain("Attention weights (bf16");
    hostStock.seek(hostStock.plan.visits[0]!.tRoute);
    expect(pipeStock.describeObject!("gpu", 1, storeStock.s, hostStock.metaCtx())!.title).toContain("Stock weight fetch");
    expect(pipeStock.describeObject!("gpu", 35, storeStock.s, hostStock.metaCtx())!.title).toContain("DRAM temp spill");
    const stockCap = pipeStock.caption(storeStock.s, hostStock.metaCtx());
    const stockSummary = stockCap.split('<details class="more iter-map">')[0]!;
    expect(stockSummary).toContain("6.42 GB");
    expect(stockSummary).not.toContain("qvgo8");

    // R5-06: vocab at full vocabulary (200058) omits "+ <=2,048 OOV" and gives accurate paired 29 Nov bundle attribution
    const storeVoc = new Store("#scene=vocab&preset=turbo-v3&sl=200058");
    const hostVoc = new SceneHost(null, storeVoc, SCENES.load);
    const vocMod = (await hostVoc.mount("vocab", 0))!;
    const vocCap = vocMod.caption(storeVoc.s, hostVoc.metaCtx());
    expect(vocCap).not.toContain("+ ≤2,048 OOV");
    expect(vocCap).toContain("0 OOV");
    expect(vocCap).toContain("individual shares cannot be isolated");

    storeV1.dispose();
    storeR1.dispose();
    storeStock.dispose();
    storeVoc.dispose();
  });

  it("validates R6-01 quality provenance and R6-02 shortlist ranking & first-token note", async () => {
    const v3Base = PRESETS["turbo-v3"].config;
    const v3k8 = computeTelemetry({ ...v3Base, attn: "k8" }, "turbo-v3", true);
    expect(v3k8.qualityVerdict).toBe("Risk (untested)");
    expect(v3k8.cells.find((c) => c.key === "gate")?.kind).toBe("unknown");

    const v1Base = PRESETS["turbo-v1"].config;
    const e10k8 = computeTelemetry({ ...v1Base, attn: "k8" }, "turbo-v1", true);
    expect(e10k8.qualityVerdict).toBe("Risk (KL)");
    expect(e10k8.cells.find((c) => c.key === "gate")?.kind).toBe("measured");

    const e10broad8 = computeTelemetry({ ...v1Base, attn: "broad8" }, "turbo-v1", true);
    expect(e10broad8.qualityVerdict).toBe("Fail");
    expect(e10broad8.cells.find((c) => c.key === "gate")?.kind).toBe("measured");

    const store = new Store("#scene=vocab&preset=turbo-v3");
    const host = new SceneHost(null, store, SCENES.load);
    const vMod = (await host.mount("vocab", 0))!;
    const cap65 = vMod.caption(store.s, host.metaCtx());
    expect(cap65).toContain("Tokens / round");
    expect(cap65.toLowerCase()).toContain("first");

    store.set({ shortlist: "49152" });
    host.recompute(store.s);
    const cap49 = vMod.caption(store.s, host.metaCtx());
    expect(cap49).toContain("49,152");
    expect(cap49.toLowerCase()).toContain("empirical");
    store.dispose();
  });

  it("handles R6-03 Stock After, scratch Exp 05 shares, and packed-attn prepMode", async () => {
    const store = new Store("#scene=pipeline&preset=stock&ab=after");
    const host = new SceneHost(null, store, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
    });
    const pMod = (await host.mount("pipeline", 0))!;
    const pCap = pMod.caption(store.s, host.metaCtx());
    const pSummary = pCap.split('<details class="more iter-map">')[0]!;
    expect(pSummary).toContain("521.05 MB 8-bit head");
    expect(pSummary).toContain("Turbo v3 single-primitive MoE");
    store.set({ after: false });
    await host.mount("pipeline", 0);
    expect(host.describeField("gpu", 35)?.title).toContain("DRAM temp spill");

    store.applyPreset("turbo-v3");
    store.set({ scene: "scratch", opts: { "scratch.variant": "exp05" } });
    const sMod = (await host.mount("scratch", 0))!;
    const sCap = sMod.caption(store.s, host.metaCtx());
    expect(sCap).toContain("1.2%");
    const sEq = sMod.equation!(0, store.s, host.metaCtx())!;
    expect(sEq.html.replace(/<[^>]+>/g, "").length).toBeLessThan(180);

    store.set({ scene: "packed-attn", after: false, opts: { "packed-attn.keys": "1024" } });
    const paMod = (await host.mount("packed-attn", 0))!;
    const paCap = paMod.caption(store.s, host.metaCtx());
    expect(paCap).toContain("1,024");
    expect(paMod.events!(host.plan, store.s, host.metaCtx())[0]!.label).toContain("separate sconv");
    expect(paMod.describeObject!("win", 0, store.s, host.metaCtx())!.rows[2]![1]).toContain("unfused sconv step");
    store.dispose();
  });

  it("enforces R6-04 bounds/visibility validation and R6-05 BoxField parity across all 7 scenes", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3");
    const host = new SceneHost(null, store, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    store.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
    });

    async function mountBoxFields(sceneId: (typeof SCENE_ORDER)[number]) {
      const mod = (await SCENES.load(sceneId))();
      await host.mount(sceneId, 0);
      const fields = new Map<string, BoxField>();
      const batches: LineBatch[] = [];
      let geoZones: unknown[] = [];
      const stubLabel = () => ({
        el: { classList: { toggle() {} } },
        setHtml() {},
        setAt() {},
        show() {},
      });
      const fakeCtx = {
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: {
          add: stubLabel,
          setGeoZones(z: unknown[]) {
            geoZones = z;
          },
          allowGeoOverlap() {},
        } as unknown as SceneCtx["labels"],
        store,
        field: (o: Parameters<SceneCtx["field"]>[0]) => {
          const bf = new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: (cap: number) => {
          const b = new LineBatch(cap);
          batches.push(b);
          return b;
        },
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k: string) => store.opt(sceneId, k, mod.options?.find((o) => o.key === k)?.def ?? ""),
        t: () => host.t,
      } as SceneCtx;
      mod.build(fakeCtx);
      mod.sync(store.s, null);
      return {
        mod,
        fields,
        getZones: () => geoZones,
        dispose() {
          mod.dispose?.();
          for (const bf of fields.values()) bf.dispose();
          for (const b of batches) b.dispose();
        },
      };
    }

    // Pipeline 4-stage GPU micro-architecture, BoxField parity, GeoZones & Input Token Tape
    const pBuild = await mountBoxFields("pipeline");
    const pCap = pBuild.mod.caption(store.s, host.metaCtx());
    expect(pCap).toContain("tok-tape");
    expect(pCap).toContain("data-start-story");
    expect(pCap).toContain("data-jump-scene");
    expect(pBuild.getZones().length).toBeGreaterThan(0);
    expect(pBuild.fields.get("gpu")!.describe!(1)?.title).toContain("Drafter decode");
    const pL3 = host.plan.visits.find((v) => v.layer === 3)!;
    host.seek(pL3.tRoute);
    pBuild.mod.frame(0.016, pL3.tRoute, store.s);
    expect(pBuild.fields.get("gpu")!.describe!(1)?.title).toContain("Decode d[VPT]");
    expect(pBuild.fields.get("gpu")!.describe!(3)?.title).toContain("Logical dispatch slot");
    expect(pBuild.fields.get("gpu")!.describe!(36)?.title).toContain("L2");
    expect(pBuild.fields.get("gpu")!.describe!(40)?.title).toContain("Writeback");
    const snapInfo = (x: ReturnType<NonNullable<BoxField["describe"]>> | null) =>
      x ? { ...x, actions: x.actions?.map((a) => a.label) } : null;
    for (const [f, i] of [["gpu", 1], ["gpu", 3], ["gpu", 36], ["gpu", 40], ["layers", 3]] as const) {
      expect(snapInfo(pBuild.fields.get(f)!.describe!(i) ?? null)).toEqual(
        snapInfo(pBuild.mod.describeObject!(f, i, store.s, host.metaCtx())),
      );
    }
    pBuild.dispose();

    // packed-attn bounds at 64 keys
    store.set({ scene: "packed-attn", after: true, opts: { "packed-attn.keys": "64" } });
    const paBuild = await mountBoxFields("packed-attn");
    expect(paBuild.fields.get("kv")!.describe!(30)).toBeNull();
    expect(paBuild.fields.get("q")!.describe!(0)).toEqual(paBuild.mod.describeObject!("q", 0, store.s, host.metaCtx()));
    store.set({ after: false });
    paBuild.mod.sync(store.s, new Set<Key>(["after"]));
    expect(paBuild.fields.get("part")!.describe!(0)).toBeNull();
    paBuild.dispose();

    // moe-cube Toy bounds, MXFP8 L21 step specs (R6-06), GeoZones & Before slots parity
    store.set({ scene: "moe-cube", after: false, opts: { "moe-cube.scale": "toy", "moe-cube.layer": "21" } });
    const mBuild = await mountBoxFields("moe-cube");
    expect(mBuild.getZones().length).toBeGreaterThan(0);
    expect(mBuild.fields.get("toyW")!.describe!(9999)).toBeNull();
    expect(mBuild.fields.get("toyS")!.describe!(2)).toBeNull();
    const toyEvs = mBuild.mod.events!(host.plan, store.s, host.metaCtx());
    expect(mBuild.mod.phaseLabel!(toyEvs[1]!.t, store.s, host.metaCtx())).toContain("FP8 E4M3");
    expect(mBuild.mod.equation!(toyEvs[1]!.t, store.s, host.metaCtx())?.html).not.toContain("· Σ<sub>b</sub>");
    expect(mBuild.fields.get("toyS")!.describe!(0)?.title).toContain("E8M0");
    expect(mBuild.mod.phaseLabel!(toyEvs[5]!.t, store.s, host.metaCtx())).toBe("6 · Apply s → Y[2×2]");
    expect(mBuild.mod.equation!(toyEvs[0]!.t, store.s, host.metaCtx())?.label).toContain("Unsorted");

    store.set({ after: false, opts: { "moe-cube.scale": "full", "moe-cube.layer": "2" } });
    mBuild.mod.sync(store.s, new Set<Key>(["after", "opts"]));
    expect(mBuild.fields.get("slots")!.describe!(0)).toEqual(mBuild.mod.describeObject!("slots", 0, store.s, host.metaCtx()));
    mBuild.dispose();

    // vocab blocks:2 null when shared head (turbo-v3), present when separate (dflash2)
    store.set({ scene: "vocab", after: true });
    const vBuild = await mountBoxFields("vocab");
    expect(vBuild.fields.get("blocks")!.describe!(2)).toBeNull();
    store.applyPreset("dflash2");
    vBuild.mod.sync(store.s, new Set<Key>(["preset"]));
    expect(vBuild.fields.get("blocks")!.describe!(2)).toEqual(vBuild.mod.describeObject!("blocks", 2, store.s, host.metaCtx()));
    vBuild.dispose();

    // scratch, attn-pack, packed-attn, vocab, quant-ceiling BoxField parity & GeoZone registration (R7-09)
    store.applyPreset("turbo-v3");
    for (const [sc, f, idx] of [
      ["scratch", "subs", 0],
      ["attn-pack", "slabs", 0],
      ["packed-attn", "kv", 0],
      ["vocab", "chunks", 0],
      ["quant-ceiling", "plates", 0],
    ] as const) {
      store.set({ scene: sc });
      const bld = await mountBoxFields(sc);
      expect(bld.getZones().length, `${sc} GeoZones`).toBeGreaterThan(0);
      expect(bld.fields.get(f)!.describe!(idx)).toEqual(bld.mod.describeObject!(f, idx, store.s, host.metaCtx()));
      bld.dispose();
    }
    store.dispose();
  });

  it("validates all 11 walkthrough chapters, fallback actions, 48-packet bounds, MXFP8 GPU rules & hash clear (Wave 14)", async () => {
    expect(STORY_CHAPTERS).toHaveLength(11);
    const chStore = new Store("");
    const chHost = new SceneHost(null, chStore, SCENES.load);
    const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    chStore.subscribe((s, ch) => {
      if (cfgKeys.some((k) => ch.has(k))) chHost.recompute(s);
    });

    const expectedTiers = ["stock", "fused", "fused", "fused", "turbo", "turbo", "turbo", "turbo", "turbo", "turbo", "turbo"] as const;
    const expectedTps = [30.2, 46.94, 96.58, 96.58, 99.08, 99.08, 105.98, 107.84, 107.84, 113.05, 102.26];
    const expectedDispatches = [16, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6];
    for (let k = 0; k < STORY_CHAPTERS.length; k++) {
      const ch = STORY_CHAPTERS[k]!;
      chStore.applyPreset(ch.preset);
      chStore.set({
        scene: ch.scene,
        after: ch.after,
        explode: ch.explode,
        viewIdx: ch.viewIdx ?? 0,
        opts: { ...(ch.opts ?? {}) },
        ...(ch.attn ? { attn: ch.attn } : {}),
        ...(ch.shortlist ? { shortlist: ch.shortlist } : {}),
        ...(ch.dcut ? { dcut: ch.dcut } : {}),
      });
      await chHost.mount(ch.scene, 0);
      expect(chHost.round.effectiveTier, `ch ${k + 1} tier`).toBe(expectedTiers[k]);
      expect(chHost.round.dispatchCount, `ch ${k + 1} dispatches`).toBe(expectedDispatches[k]);
      expect(chHost.tele.regime, `ch ${k + 1} regime`).toBe("recorded");
      expect(chHost.tele.tps, `ch ${k + 1} tps`).toBeCloseTo(expectedTps[k]!, 2);
      if (k === 1) {
        expect(ch.scene).toBe("scratch");
        expect(chHost.round.activeWidth).toBe(1);
        expect(chHost.active!.caption(chStore.s, chHost.metaCtx())).toContain("16 launches/visit to <b>8</b>");
      }
      if (k === 3) {
        expect(ch.scene).toBe("moe-cube");
        expect(chHost.round.activeWidth).toBe(8);
        const moeCh4Cap = chHost.active!.caption(chStore.s, chHost.metaCtx());
        expect(moeCh4Cap).toContain("1 shared dequant");
        expect(moeCh4Cap).not.toContain("R=1 sample has V=1 only");
      }
    }

    // R7-03: Every fallback inspector action on pipeline executes safely without WebGL
    chStore.applyPreset("turbo-v3");
    chStore.set({ scene: "pipeline", opts: {} });
    await chHost.mount("pipeline", 0);
    for (const [f, i, seekLayer, dest] of [
      ["gpu", 1, -1, "vocab"],
      ["gpu", 1, 3, "moe-cube"],
      ["gpu", 2, 3, "moe-cube"],
      ["gpu", 3, 3, "moe-cube"],
      ["gpu", 36, 3, "scratch"],
      ["gpu", 41, 3, "scratch"],
      ["layers", 3, 3, "moe-cube"],
      ["attn", 3, 3, "attn-pack"],
    ] as const) {
      chStore.set({ scene: "pipeline" });
      await chHost.mount("pipeline", 0);
      if (seekLayer >= 0) {
        const vs = chHost.plan.visits.find((v) => v.layer === seekLayer)!;
        chHost.seek(vs.tRoute);
      }
      const info = chHost.describeField(f, i);
      expect(info, `${f}:${i}`).not.toBeNull();
      expect(info!.actions?.length ?? 0).toBeGreaterThan(0);
      expect(() => info!.actions![0]!.onClick()).not.toThrow();
      expect(chStore.s.scene).toBe(dest);
    }

    // R7-04 & R7-05: 48-packet strict R bounds & Stage A format-accurate equation + Stage B grid spec
    chStore.applyPreset("turbo-v3");
    chStore.set({ scene: "pipeline" });
    await chHost.mount("pipeline", 0);
    chHost.seek(chHost.plan.visits.find((v) => v.layer === 3)!.tRoute);
    expect(chHost.describeField("gpu", 1)!.eq).toContain("dequant_fp4");
    expect(chHost.describeField("gpu", 1)!.eq).toContain("2688");
    expect(chHost.describeField("gpu", 3)!.title).toContain("Logical dispatch slot");

    // Seek onto MXFP8 layer 21 in Exp 12 Before -> Stage A switches to dequant_fp8 without global scale
    chStore.applyPreset("exp12-mxfp8");
    await chHost.mount("pipeline", 0);
    const l21Visit = chHost.plan.visits.find((v) => v.layer === 21)!;
    chHost.seek(l21Visit.tRoute);
    const l21Gpu1 = chHost.describeField("gpu", 1)!;
    expect(l21Gpu1.eq).toContain("dequant_fp8");
    expect(l21Gpu1.eq).not.toContain("2688");

    chStore.applyPreset("turbo-v3");
    chStore.set({ R: 1 });
    await chHost.mount("pipeline", 0);
    expect(chHost.describeField("packets", 16)).not.toBeNull();
    expect(chHost.describeField("packets", 23)).toBeNull();
    expect(chHost.describeField("packets", 32)).not.toBeNull();
    expect(chHost.describeField("packets", 39)).toBeNull();

    chStore.set({ R: 16 });
    await chHost.mount("pipeline", 0);
    expect(chHost.describeField("packets", 31)).not.toBeNull();
    expect(chHost.describeField("packets", 47)).not.toBeNull();
    expect(chHost.describeField("packets", 48)).toBeNull();

    // R7-07 & R7-08: Token tape accessibility + provenance, scratch events per mode, MXFP8 Toy object label
    chStore.applyPreset("turbo-v3");
    const pCap = chHost.active!.caption(chStore.s, chHost.metaCtx());
    expect(pCap).toContain("aria-label=");
    expect(pCap).toContain("Exp 10");
    expect(pCap).toContain("F3 fail");

    chStore.set({ scene: "scratch", opts: { "scratch.variant": "v3" } });
    const scMod = (await chHost.mount("scratch", 0))!;
    expect(scMod.events!(chHost.plan, chStore.s, chHost.metaCtx())[0]!.label).toContain("turbo_route");
    chStore.setOpt("scratch", "variant", "exp05");
    expect(scMod.events!(chHost.plan, chStore.s, chHost.metaCtx())[0]!.label).toContain("Share x");
    chStore.applyPreset("stock");
    expect(scMod.events!(chHost.plan, chStore.s, chHost.metaCtx())[0]!.label).toContain("Stock MLX");

    chStore.applyPreset("turbo-v3");
    chStore.set({ scene: "moe-cube", opts: { "moe-cube.scale": "toy", "moe-cube.layer": "21" } });
    const mToy = (await chHost.mount("moe-cube", 0))!;
    expect(mToy.objects!(chStore.s, chHost.metaCtx())[0]!.label).not.toContain("nibble");
    expect(mToy.objects!(chStore.s, chHost.metaCtx())[0]!.label).toContain("FP8 E4M3");

    chStore.dispose();

    // R7-06: Replacing full URL with shorter URL explicitly clears pinKey, viewIdx, tMs
    const navStore = new Store("#scene=pipeline&preset=turbo-v3&pin=gpu:40&v=3&t=7");
    expect(navStore.s.pinKey).toBe("gpu:40");
    expect(navStore.s.viewIdx).toBe(3);
    expect(navStore.s.tMs).toBe(7);
    navStore.applyHash("#scene=pipeline&preset=turbo-v3");
    expect(navStore.s.pinKey).toBeUndefined();
    expect(navStore.s.viewIdx).toBeUndefined();
    expect(navStore.s.tMs).toBeUndefined();
    const outHash = toHashString(navStore.s);
    expect(outHash).not.toContain("&pin=");
    expect(outHash).not.toContain("&v=");
    expect(outHash).not.toContain("&t=");
    navStore.dispose();
  });

  it("supports R6-07 in-place hash seeking and R6-08 GeoZone screen projection", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3&t=8.0");
    const mergedZero = mergeHashNavigation(store.s, "#scene=pipeline&preset=turbo-v3&t=0");
    expect(mergedZero.playing).toBe(false);
    expect(mergedZero.tMs).toBe(0);

    store.applyHash("#scene=pipeline&preset=turbo-v3&t=15.25");
    expect(store.s.playing).toBe(false);
    expect(store.s.tMs).toBeCloseTo(15.25, 2);

    const host = new SceneHost(null, store, SCENES.load);
    await host.mount("pipeline", 0);
    host.seek(15.25);
    expect(host.t).toBeCloseTo(15.25, 2);

    const cam = new THREE.PerspectiveCamera(32, 16 / 10, 0.1, 200);
    cam.position.set(0, 0, 10);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    const rect = projectGeoZone(
      { min: [-1, -1, -1], max: [1, 1, 1], padPx: 4 },
      new THREE.Matrix4(),
      cam,
      1280,
      800,
    );
    expect(rect).not.toBeNull();
    expect(rect!.x0).toBeLessThan(640);
    expect(rect!.x1).toBeGreaterThan(640);
    expect(rect!.y0).toBeLessThan(400);
    expect(rect!.y1).toBeGreaterThan(400);
    store.dispose();
  });

  it("reports zero GPU pruning claims across all vocabulary surfaces when D-Cut is off or drafter is absent (R9-01)", async () => {
    const cases: { hash: string; hasD: boolean; label: string }[] = [
      { hash: "#scene=vocab&preset=dflash2&ab=before", hasD: true, label: "dflash2" },
      { hash: "#scene=vocab&preset=turbo-v1&attn=bf16&ab=after", hasD: true, label: "Cand A" },
      { hash: "#scene=vocab&preset=turbo-v1&attn=head8&ab=after", hasD: true, label: "Cand B" },
      { hash: "#scene=vocab&preset=stock&ab=before", hasD: false, label: "stock" },
      { hash: "#scene=vocab&preset=fused&ab=before", hasD: false, label: "fused" },
    ];
    for (const c of cases) {
      const store = new Store(c.hash);
      const host = new SceneHost(null, store, SCENES.load);
      const mod = (await host.mount("vocab", 0))!;
      const meta = host.metaCtx();

      // Build vocab scene with Label capture to verify geometry annotations (L.tree, L.mask)
      const built = vocabScene();
      const labels: { html: string; shown: boolean }[] = [];
      const stubFields: BoxField[] = [];
      const stubBatches: LineBatch[] = [];
      built.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: {
          add(opts: { html: string }) {
            const rec = { html: opts.html, shown: true };
            labels.push(rec);
            return {
              el: { classList: { toggle() {} } },
              setHtml(h: string) {
                rec.html = h;
              },
              setAt() {},
              show(v: boolean) {
                rec.shown = v;
              },
            };
          },
          setGeoZones() {},
          allowGeoOverlap() {},
        } as unknown as SceneCtx["labels"],
        store,
        field(o) {
          const bf = new BoxField(o);
          stubFields.push(bf);
          return bf;
        },
        lines(cap) {
          const b = new LineBatch(cap);
          stubBatches.push(b);
          return b;
        },
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k) => store.opt("vocab", k, ""),
        t: () => host.window[0],
      } as SceneCtx);
      built.sync(store.s, null);

      const shownHtml = labels.filter((l) => l.shown).map((l) => l.html).join(" | ");
      expect(shownHtml, c.label).not.toContain("MegaMoESConvOp");
      expect(shownHtml, c.label).not.toContain("row_mask[");

      const objs = mod.objects!(store.s, meta).map((o) => o.label).join(" | ");
      expect(objs, c.label).not.toContain("row_mask[");

      const midSpineT = c.hasD ? host.plan.stages[1]!.t0 + 1 : host.window[0];
      const eq = mod.equation!(midSpineT, store.s, meta)!;
      const pl = mod.phaseLabel!(midSpineT, store.s, meta)!;
      const td = mod.timeDisplay!(midSpineT, store.s, meta)!;
      const evs = mod.events!(host.plan, store.s, meta);
      const cap = mod.caption(store.s, meta);

      expect(eq).not.toBeNull();
      expect(pl).not.toBeNull();
      expect(td).not.toBeNull();
      expect(eq.label + eq.html, c.label).not.toContain("Cumulative D-Cut");
      expect(pl, c.label).not.toContain("D-Cut →");
      expect(td, c.label).not.toContain("Spine mask");
      expect(evs.map((e) => e.label).join(" "), c.label).not.toContain("row_mask active");
      expect(cap, c.label).not.toContain("runs cumulative D-Cut");

      if (c.hasD) {
        expect(shownHtml, c.label).toContain("D-Cut off");
        expect(objs, c.label).toContain("D-Cut off");
        expect(mod.describeObject!("mask", 0, store.s, meta)!.title, c.label).toContain("D-Cut off");
        expect(mod.describeObject!("mask", 0, store.s, meta)!.rows[1]![1], c.label).not.toContain("MegaMoESConvOp skips");
        expect(mod.describeObject!("nodes", 2, store.s, meta)!.rows[2]![1], c.label).toContain("row_mask = None");
        expect(pl, c.label).toContain("D-Cut off");
        expect(evs[1]!.label, c.label).toContain("D-Cut off");
        if (c.label === "dflash2" || c.label === "Cand A") {
          expect(cap, c.label).not.toContain("Shares <b>1</b> 8-bit head");
        }
      } else {
        expect(cap, c.label).toContain("without a drafter");
        expect(td, c.label).toContain("Decode 0%");
      }

      built.dispose?.();
      for (const bf of stubFields) bf.dispose();
      for (const b of stubBatches) b.dispose();
      store.dispose();
    }

    // Positive check: Turbo v3 with D-Cut=0.20 DOES use MegaMoESConvOp row_mask
    const v3Store = new Store("#scene=vocab&preset=turbo-v3");
    const v3Host = new SceneHost(null, v3Store, SCENES.load);
    const v3Mod = (await v3Host.mount("vocab", 0))!;
    expect(v3Mod.describeObject!("mask", 0, v3Store.s, v3Host.metaCtx())!.title).toContain("row_mask[0]");
    expect(v3Mod.phaseLabel!(v3Host.plan.stages[1]!.t0 + 1, v3Store.s, v3Host.metaCtx())).toContain("D-Cut →");
    v3Store.dispose();
  });

  it("differentiates Stage B across all 8 operations including fixed checkpoint Draft block/softcap order, full Attention width, Route, SwiGLU, Down HID, Combine, and Head (R9-02 & R10-02/03/04 & R12-01/03)", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3");
    const host = new SceneHost(null, store, SCENES.load);
    for (const R of [1, 4, 8, 12, 16]) {
      store.set({ R });
      await host.mount("pipeline", 0);
      const rm = host.round;
      const expectedDepth = R === 1 ? 0 : Math.min(7, R - 1);
      expect(rm.draft).toEqual({
        verifyWidth: R,
        drafterInvoked: R > 1,
        backboneBlock: 8,
        backboneMasks: 7,
        selectorDepth: expectedDepth,
        treeNodes: R - 1,
        wideTree: R > 8,
      });
      const v3 = host.plan.visits.find((v) => v.layer === 3)!;

      // Step 0 Draft: distinguishes fixed trained block (8 = 1 anchor + 7 masks, is_causal=false), selector depth cap = min(7, R-1), verify width R, and after_correction softcap order
      host.seek(0);
      const aDraft = host.describeField("gpu", 1)!;
      const bDraft = host.describeField("gpu", 3)!;
      if (R === 1) {
        // R=1 bypasses DFlash 2 drafter: roundPlan starts at L0 Attention (no Draft stage)
        expect(host.plan.stages.map((st) => st.id)).toEqual(["layers", "head"]);
        expect(aDraft.title).toContain("Attention weights");
        expect(bDraft.rows.find(([k]) => k === "Grid")![1]).toContain("Attention projections");
      } else {
        const cap = Math.min(7, R - 1);
        expect(aDraft.rows.find(([k]) => k === "Backbone block")![1]).toContain("Fixed trained block 8 (1 anchor + 7 mask slots, is_causal=false)");
        expect(aDraft.rows.find(([k]) => k === "Backbone block")![1]).toContain("projected target context h_ctx");
        expect(aDraft.rows.find(([k]) => k === "Selector depth")![1]).toContain(`logits_start=1 [${cap}, 2,304]`);
        expect(aDraft.rows.find(([k]) => k === "Selector depth")![1]).toContain("Top-16 selector lattice S → 30·tanh(S/30) (after_correction)");
        expect(aDraft.eq).toContain("Lattice(Top16(L)");
        expect(aDraft.eq).toContain("30·tanh(S/30)");
        expect(aDraft.eq).not.toContain("30·tanh(h<sub>d</sub>[1:]");
        expect(bDraft.rows.find(([k]) => k === "Grid")![1]).toContain(`trained block 8: 1 anchor + 7 masks; selector cap=${cap} → verify width R=${R}`);
        expect(bDraft.rows.find(([k]) => k === "Source buffer")![1]).toContain("Trained draft block [8: 1 anchor + 7 mask slots, is_causal=false]");
        expect(bDraft.rows.find(([k]) => k === "Source buffer")![1]).toContain(`logits_start=1, ${cap} × 2,304`);
        expect(bDraft.rows.find(([k]) => k === "Source buffer")![1]).not.toContain("11 × 2,304");
        expect(bDraft.rows.find(([k]) => k === "Source buffer")![1]).not.toContain("15 × 2,304");
        expect(bDraft.rows.find(([k]) => k === "Source buffer")![1]).not.toContain("15 mask slots");
        expect(bDraft.rows.find(([k]) => k === "Inputs")![1]).toContain("Top-16 selector lattice S → 30·tanh(S/30) (after_correction)");
        expect(bDraft.rows.find(([k]) => k === "Output")![1]).toContain(`${cap} proposal hidden rows → [${cap}, 16, 16] corrected lattice (softcapped after correction)`);
        expect(bDraft.rows.find(([k]) => k === "Output")![1]).toContain(`1 anchor + ${R - 1} draft proposals (verify width R=${R})`);
        expect(bDraft.rows.find(([k]) => k === "Output")![1]).not.toContain(`R=${R} draft proposals`);
      }

      // Step 1 Attention: full R-row verification tensor (D-Cut is MoE-only)
      host.seek(v3.t0 + 0.001);
      const bAttn = host.describeField("gpu", 3)!;
      expect(bAttn.rows.find(([k]) => k === "Grid")![1]).toContain("Attention projections (qvgo8");
      const attnSrc = bAttn.rows.find(([k]) => k === "Source buffer")![1];
      expect(attnSrc).toContain(`Full verification tensor x [${R}, 2,304]`);
      if (R === 1) {
        expect(attnSrc).toContain("single-row R=1 control (DFlash 2 drafter & D-Cut bypassed)");
      } else {
        expect(attnSrc).toContain(`all R=${R} verification rows projected`);
      }
      expect(bAttn.rows.find(([k]) => k === "Output")![1]).toContain("O_proj");

      // Step 2 Route: turbo_route grid, NOT Up/Gate (1, 144, slots)
      host.seek(v3.tAttn + 0.001);
      const bRoute = host.describeField("gpu", 3)!;
      expect(bRoute.rows[0]![1]).toContain("turbo_route");
      expect(bRoute.rows[0]![1]).not.toContain("(1, 144");

      // Step 3 Up/Gate (K=2,304, UP/GATE slabs, grid (1, 144, slots))
      host.seek(v3.tRoute + 0.01);
      const bUp = host.describeField("gpu", 3)!;
      expect(bUp.rows[0]![1]).toContain(`(1, 144, ${rm.gridSlots})`);
      expect(bUp.rows.find(([k]) => k === "Source buffer")![1]).toContain(`Incoming x [${R}, 2,304]`);
      expect(bUp.rows.find(([k]) => k === "Inputs")![1]).toContain("K=2,304");
      expect(bUp.rows.find(([k]) => k === "Output")![1]).toContain(`UP / GATE slabs [${8 * R} reserved routes × 1,152 bf16]`);

      // Step 4 SwiGLU: elementwise SwiGLU + COUNT[1] active routes, NOT COUNT[0] active routes
      host.seek(v3.tUpGate + 0.001);
      const bSwi = host.describeField("gpu", 3)!;
      expect(bSwi.rows[0]![1]).toContain("elementwise SwiGLU");
      expect(bSwi.rows[0]![1]).not.toContain("(1, 144");
      expect(bSwi.rows.find(([k]) => k === "Inputs")![1]).toContain("COUNT[1] active routes");
      expect(bSwi.rows.find(([k]) => k === "Inputs")![1]).not.toContain("COUNT[0] active");

      // Step 5 Down (HID K=1,152, DOWN slab, grid (1, 288, slots))
      host.seek(v3.tSwiglu + 0.01);
      const bDn = host.describeField("gpu", 3)!;
      expect(bDn.rows[0]![1]).toContain(`(1, 288, ${rm.gridSlots})`);
      expect(bDn.rows.find(([k]) => k === "Source buffer")![1]).toContain("HID scratch slab (off_hid");
      expect(bDn.rows.find(([k]) => k === "Inputs")![1]).toContain(`HID slab [K=1,152, bf16] (${8 * rm.activeTreeRows} active / ${8 * R} reserved routes)`);
      expect(bDn.rows.find(([k]) => k === "Output")![1]).toContain(`DOWN slab [${8 * R} reserved routes × 2,304 bf16]`);

      // Step 6 Combine+SConv: combine_sconv grid, NOT Up/Gate (1, 144, slots)
      host.seek(v3.tDown + 0.001);
      const bComb = host.describeField("gpu", 3)!;
      expect(bComb.rows[0]![1]).toContain("combine_sconv");
      expect(bComb.rows[0]![1]).toContain(`(32, ${R}, 1)`);
      expect(bComb.rows[0]![1]).not.toContain("(1, 144");

      // Step 7 Head: 8th Stage B operation (target lm_head verify)
      const headS = host.plan.stages[host.plan.stages.length - 1]!;
      host.seek(headS.t0 + 0.05);
      const bHead = host.describeField("gpu", 3)!;
      expect(bHead.rows.find(([k]) => k === "Grid")![1]).toContain(`Target lm_head projection (${R} × 201,024`);
      expect(bHead.rows.find(([k]) => k === "Source buffer")![1]).toContain(`[${R}, 2,304]`);
      expect(bHead.rows.find(([k]) => k === "Inputs")![1]).toContain("Q8 lm_head");
      expect(bHead.rows.find(([k]) => k === "Output")![1]).toContain(`Softcapped logits [${R}, 200,058]`);
    }
    store.dispose();
  });

  it("matches native combine_sconv arithmetic, /sqrt(5), and masked bypass in GPU Stage D (R9-03)", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3");
    const host = new SceneHost(null, store, SCENES.load);
    await host.mount("pipeline", 0);
    const v3 = host.plan.visits.find((v) => v.layer === 3)!;

    // Attention Stage D
    host.seek(v3.t0 + 0.001);
    const dAttn = host.describeField("gpu", 40)!;
    expect(dAttn.eq).toContain("o<sub>attn</sub>");

    // Turbo MoE Combine+SConv Stage D
    host.seek(v3.tDown + 0.001);
    const dTurbo = host.describeField("gpu", 40)!;
    const dText = dTurbo.rows.map(([k, v]) => `${k}:${v}`).join(" | ");
    expect(dText).toContain("u_t = BF16(Σ");
    expect(dText).toContain("/ √5)");
    expect(dText).toContain("masked row (!act): bypass h'_t = BF16(r_t)");
    expect(dTurbo.rows.find(([k]) => k === "Short-conv")![1]).not.toContain("conv_win");
    expect(dTurbo.rows.find(([k]) => k === "Outputs")![1]).toContain("out[1] conv_win");
    expect(dTurbo.eq).not.toContain("sconv(res)");
    expect(dTurbo.eq).toContain("/√5");
    expect(dTurbo.eq).toContain("[masked: BF16(r<sub>t</sub>)]");

    // Stock/Fused non-turbo MoE Stage D (single 1/√5 inside mlp_sconv / _sconv_step)
    store.applyPreset("stock");
    await host.mount("pipeline", 0);
    host.seek(host.plan.visits[0]!.tDown + 0.001);
    const dStock = host.describeField("gpu", 40)!;
    expect(dStock.rows[1]![1]).toContain("mlp_sconv(u, residual=r_t)");
    expect(dStock.rows[1]![1]).toContain("single 1/√5");
    expect(dStock.eq).toContain("mlp_sconv(u, residual=r<sub>t</sub>)");
    expect(dStock.eq).toContain("/√5");
    expect(dStock.eq).not.toContain("mlp_sconv(u)/√5");
    store.dispose();
  });

  it("updates Stage A & rear weight packets for Draft, Attention, MoE, Head verify and preserves L14 pass navigation (R9-04 & R10-05)", async () => {
    for (const isSliding of [true, false]) {
      expect(resolveAttnPrep(isSliding, false).shortLabel).toBe("");
      expect(resolveAttnPrep(isSliding, true).shortLabel).toBe(isSliding ? "fused_kv_sconv" : "dyn_sconv + strided prep");
      expect(resolvePackedAttn(1, 512, true, isSliding).mode).toBe("vector");
      expect(resolvePackedAttn(8, 512, true, isSliding).mode).toBe("packed");
      expect(resolvePackedAttn(16, 512, true, isSliding).mode).toBe("gemm");
    }

    const store = new Store("#scene=pipeline&preset=turbo-v3&v=6");
    const host = new SceneHost(null, store, SCENES.load);
    await host.mount("pipeline", 0);

    // R10-05: Draft Stage A & Draft packets separate drafter backbone format from Q8 shortlist head across mixed presets
    for (const cfgCase of [
      { preset: "dflash2" as const, attn: "bf16" as const, after: false, backbone: "BF16", headSub: "separate 521 MB" },
      { preset: "turbo-v1" as const, attn: "bf16" as const, after: true, backbone: "BF16", headSub: "separate 521 MB" },
      { preset: "turbo-v1" as const, attn: "head8" as const, after: true, backbone: "BF16", headSub: "shared target head" },
      { preset: "turbo-v1" as const, attn: "qvgo8" as const, after: true, backbone: "BF16", headSub: "shared target head" },
      { preset: "turbo-v3" as const, attn: "qvgo8" as const, after: true, backbone: "8-bit affine gs64", headSub: "shared target head" },
    ]) {
      store.applyPreset(cfgCase.preset);
      store.set({ scene: "pipeline", attn: cfgCase.attn, after: cfgCase.after });
      await host.mount("pipeline", 0);
      host.seek(0.2);
      const gpuDraft = host.describeField("gpu", 1)!;
      expect(gpuDraft.title).toContain("Drafter decode");
      expect(gpuDraft.rows.find(([lbl]) => lbl === "Backbone block")![1]).toContain("7 mask slots, is_causal=false) + projected target context h_ctx");
      expect(gpuDraft.rows.find(([lbl]) => lbl === "Selector depth")![1]).toContain("30·tanh(S/30) (after_correction)");
      expect(gpuDraft.rows.find(([lbl]) => lbl === "Verify width")![1]).toContain("7 draft proposals (verify width R=8)");
      expect(gpuDraft.rows.find(([lbl]) => lbl === "Drafter backbone")![1]).toContain(cfgCase.backbone);
      const gpuDraftScales = host.describeField("gpu", 2)!;
      expect(gpuDraftScales.title).toContain("Drafter scale factors");
      expect(gpuDraftScales.rows[0]![1]).toContain(cfgCase.backbone === "BF16" ? "None (BF16" : "8-bit affine");
      const pktDraft = host.describeField("packets", 0)!;
      expect(pktDraft.rows.find(([lbl]) => lbl === "Backbone format")![1]).toContain(cfgCase.backbone);
      expect(pktDraft.rows.find(([lbl]) => lbl === "Shortlist head" || lbl === "Draft head")![1]).toContain(cfgCase.headSub);
    }

    store.applyPreset("turbo-v3");
    await host.mount("pipeline", 0);
    host.seek(0.2);
    host.describeField("gpu", 1)!.actions![0]!.onClick();
    expect(store.s.scene).toBe("vocab");

    // Attention Stage A & rear weight packets across L14 passes 1, 2, 3
    for (let k = 0; k < 3; k++) {
      store.set({ scene: "pipeline", viewIdx: 6 });
      await host.mount("pipeline", 0);
      const l14Visits = host.plan.visits.filter((v) => v.layer === 14);
      expect(l14Visits).toHaveLength(3);
      host.seek(l14Visits[k]!.t0 + 0.001);

      const gpuAttn = host.describeField("gpu", 1)!;
      expect(gpuAttn.title).toContain("Attention weights (qvgo8, L14 sliding)");
      const expectedAttnBytes = fmtBytes(attnBytesPerVisit("qvgo8"));
      expect(gpuAttn.rows.find(([lbl]) => lbl === "Packs")![1]).toBeTruthy();
      expect(gpuAttn.rows.find(([lbl]) => lbl === "Bytes / visit")![1]).toBe(expectedAttnBytes);
      expect(host.describeField("gpu", 2)!.title).toContain("Attention scale factors (qvgo8, L14)");
      const pktAttn = host.describeField("packets", 0)!;
      expect(pktAttn.rows.find(([lbl]) => lbl === "Source")![1]).toContain("layer 14 attention (qvgo8, sliding)");
      expect(pktAttn.rows.find(([lbl]) => lbl === "Bytes / visit")![1]).toBe(expectedAttnBytes);

      gpuAttn.actions![0]!.onClick();
      expect(store.s.scene).toBe("attn-pack");
      expect(store.s.opts["attn-pack.layer"]).toBe("14");
      expect(store.s.opts["attn-pack.pass"]).toBe(String(k + 1));
      expect(store.s.viewIdx).toBeUndefined();
    }

    // Global layer check (L11 pass 1)
    store.set({ scene: "pipeline", viewIdx: 6 });
    await host.mount("pipeline", 0);
    const l11Visit = host.plan.visits.find((v) => v.layer === 11)!;
    host.seek(l11Visit.t0 + 0.001);
    expect(host.describeField("gpu", 1)!.title).toContain("Attention weights (qvgo8, L11 global)");
    expect(host.describeField("packets", 0)!.rows.find(([lbl]) => lbl === "Source")![1]).toContain("layer 11 attention (qvgo8, global)");

    // Head verify & Exp 12 Stage A MoE scales at L20
    store.applyPreset("exp12");
    await host.mount("pipeline", 0);
    const l20Visit = host.plan.visits.find((v) => v.layer === 20)!;
    host.seek(l20Visit.tRoute + 0.01);
    expect(host.describeField("gpu", 2)!.rows[1]![1]).toContain("FP8 E4M3");
    const headStage = host.plan.stages[host.plan.stages.length - 1]!;
    host.seek(headStage.t0 + 0.1);
    expect(host.describeField("gpu", 1)!.title).toContain("lm_head decode");
    expect(host.describeField("gpu", 2)!.title).toContain("lm_head scale factors");
    store.dispose();
  });

  it("qualifies Scratch memory statements as conceptual/unmeasured across all variants (R9-05)", async () => {
    const store = new Store("#scene=scratch&preset=turbo-v3&ab=after");
    const host = new SceneHost(null, store, SCENES.load);

    for (const [preset, ab, variant] of [
      ["turbo-v3", true, "v3"],
      ["turbo-v3", true, "exp05"],
      ["stock", false, "v3"],
      ["fused", false, "v3"],
    ] as const) {
      store.applyPreset(preset);
      store.set({ scene: "scratch", after: ab, opts: { "scratch.variant": variant } });
      const mod = (await host.mount("scratch", 0))!;
      const meta = host.metaCtx();
      const cap = mod.caption(store.s, meta);
      expect(cap).not.toContain("fills L2 cleanly");
      expect(cap).not.toContain("bouncing intermediates through DRAM");
      expect(cap).not.toContain("spill intermediate slabs back to DRAM");
      expect(cap).toContain("unmeasured");
      if (!ab) {
        const tempDesc = mod.describeObject!("temps", 0, store.s, meta)!;
        expect(tempDesc.rows[1]![1]).toContain("unmeasured");
      }
      if (ab && variant === "v3") {
        expect(mod.describeObject!("ins", 5, store.s, meta)!.rows[1]![1]).toBe(COMBINE_SCONV_EQ.inlinePlain);
      }
    }
    store.dispose();
  });

  it("aligns events[0].t with window[0] and advances visibly on first forward step across all 7 scenes (R9-06)", async () => {
    const scenarios = [
      { hash: "#scene=pipeline&preset=turbo-v3", wantFirstZero: true, diffStep: true },
      { hash: "#scene=pipeline&preset=stock", wantFirstZero: true, diffStep: false },
      { hash: "#scene=moe-cube&preset=turbo-v3&o.moe-cube.scale=full", wantFirstZero: true, diffStep: true },
      { hash: "#scene=moe-cube&preset=fused&o.moe-cube.scale=toy", wantFirstZero: true, diffStep: true },
      { hash: "#scene=scratch&preset=turbo-v3&o.scratch.variant=v3", wantFirstZero: true, diffStep: true },
      { hash: "#scene=scratch&preset=turbo-v1&o.scratch.variant=exp05", wantFirstZero: true, diffStep: true },
      { hash: "#scene=scratch&preset=stock", wantFirstZero: true, diffStep: true },
      { hash: "#scene=attn-pack&preset=turbo-v3", wantFirstZero: true, diffStep: true },
      { hash: "#scene=packed-attn&preset=turbo-v3&R=8", wantFirstZero: true, diffStep: true },
      { hash: "#scene=packed-attn&preset=turbo-v3&R=1", wantFirstZero: true, diffStep: true },
      { hash: "#scene=packed-attn&preset=turbo-v3&R=16", wantFirstZero: true, diffStep: true },
      { hash: "#scene=vocab&preset=turbo-v3", wantFirstZero: true, diffStep: true },
      { hash: "#scene=vocab&preset=dflash2", wantFirstZero: true, diffStep: true },
      { hash: "#scene=vocab&preset=stock", wantFirstZero: true, diffStep: true },
      { hash: "#scene=vocab&preset=fused", wantFirstZero: true, diffStep: true },
      { hash: "#scene=quant-ceiling&preset=exp12", wantFirstZero: true, diffStep: true },
    ];

    const labelFor = (host: SceneHost, store: Store, t: number) => {
      const mod = host.active!;
      const pl = mod.phaseLabel?.(t, store.s, host.metaCtx()) ?? null;
      if (pl) return pl;
      const st = stepAt(host.plan, t);
      return `${STEP_NAMES[st.step]}:${st.visit?.visit ?? -1}`;
    };

    for (const sc of scenarios) {
      const store = new Store(sc.hash);
      const host = new SceneHost(null, store, SCENES.load);
      const mod = (await host.mount(store.s.scene, 0))!;
      const evs = host.events(store.s);
      expect(evs.length, sc.hash).toBeGreaterThanOrEqual(2);
      if (sc.wantFirstZero) {
        expect(Math.abs(evs[0]!.t - host.window[0]), sc.hash).toBeLessThan(1e-6);
      }
      const lbl0 = labelFor(host, store, host.window[0]);
      const lbl1 = labelFor(host, store, evs[1]!.t);
      if (sc.diffStep) {
        expect(lbl1, sc.hash).not.toBe(lbl0);
      } else {
        // On Drafter-off Pipeline (visit 0 Attention -> visit 1 Attention), visit advances visibly
        expect(stepAt(host.plan, evs[1]!.t).visit?.visit, sc.hash).toBeGreaterThan(
          stepAt(host.plan, evs[0]!.t).visit?.visit ?? -1,
        );
      }
      if (store.s.scene === "vocab" && !PRESETS[store.s.preset].drafter) {
        const td0 = mod.timeDisplay!(host.window[0], store.s, host.metaCtx())!;
        expect(td0, sc.hash).toContain("Decode 0%");
      }
      store.dispose();
    }
  });

  it("preserves live inspector button focus across playback transitions and exposes fallback detail selectors (R9-07 & R9-08)", async () => {
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=pipeline&preset=turbo-v3");
      const host = new SceneHost(null, store, SCENES.load);
      const hud = new Hud(root, store, host, null, SCENE_META);
      try {
        const mod = (await host.mount("pipeline", 0))!;
        hud.setScene(mod);
        hud.onState(store.s, null);
        hud.frame();

      // R9-08: Verify fallback detail controls appear and inspect Layer 14 passes 1/2/3 cleanly
      const objs = mod.objects!(store.s, host.metaCtx());
      expect(objs.some((o) => o.field === "detail" && o.index === 0)).toBe(true);
      expect(objs.some((o) => o.field === "detail" && o.index === 3)).toBe(true);

      const projSel = miniDoc.querySelector(".obj-sel")!;
      const expIn = miniDoc.querySelector(".obj-num")!;
      const expGo = miniDoc.querySelector(".obj-exp-go")!;
      expect(projSel).not.toBeNull();
      expect(expIn).not.toBeNull();

      // Check L14 pass 2 via visible Expert selector
      const l14Visits = host.plan.visits.filter((v) => v.layer === 14);
      host.seek(l14Visits[1]!.tRoute);
      expIn.value = "42";
      expGo.click();
      expect(hud.pinnedInfo?.title).toBe("Layer 14 · expert #42");

      // Check all 135 details across all 3 L14 passes resolve and preserve exact layer/pass on click
      for (let pIdx = 0; pIdx < 3; pIdx++) {
        store.set({ scene: "pipeline", viewIdx: 6 });
        await host.mount("pipeline", 0);
        host.seek(l14Visits[pIdx]!.tRoute);
        for (let idx = 0; idx < 135; idx++) {
          const info = host.describeField("detail", idx);
          expect(info, `pass=${pIdx + 1} detail=${idx}`).not.toBeNull();
        }
        const attnInfo = host.describeField("attn", 14)!;
        attnInfo.actions![0]!.onClick();
        expect(store.s.scene).toBe("attn-pack");
        expect(store.s.opts["attn-pack.layer"]).toBe("14");
        expect(store.s.opts["attn-pack.pass"]).toBe(String(pIdx + 1));
        expect(store.s.viewIdx).toBeUndefined();
      }

      // R9-07: Pin gpu:1 at Draft, focus action button, seek across Draft -> L3 Attn -> L3 Up/Gate -> L21 Up/Gate
      store.set({ scene: "pipeline" });
      await host.mount("pipeline", 0);
      hud.setScene(host.active!);
      host.seek(0);
      hud.inspect({ ...host.describeField("gpu", 1)!, field: "gpu", index: 1 }, true);
      hud.frame();

      const btn0 = miniDoc.querySelector('button[data-iact="0"]')!;
      btn0.focus();
      expect(miniDoc.activeElement).toBe(btn0);

      const v3 = host.plan.visits.find((v) => v.layer === 3)!;
      const v21 = host.plan.visits.find((v) => v.layer === 21)!;
      for (const tTarget of [v3.t0 + 0.001, v3.tRoute + 0.01, v21.tRoute + 0.01]) {
        host.seek(tTarget);
        hud.frame();
        expect(miniDoc.activeElement).not.toBeNull();
        expect(miniDoc.activeElement!.matches('button[data-iact="0"]')).toBe(true);
      }

      // Clicking preserved button at L21 Up/Gate jumps cleanly to Expert Cube at L21
      miniDoc.activeElement!.click();
      expect(store.s.scene).toBe("moe-cube");
      expect(store.s.opts["moe-cube.layer"]).toBe("21");

      // Also verify .insp-close keeps focus across transitions
      store.set({ scene: "pipeline" });
      await host.mount("pipeline", 0);
      hud.setScene(host.active!);
      host.seek(0);
      hud.inspect({ ...host.describeField("gpu", 1)!, field: "gpu", index: 1 }, true);
      hud.frame();
      miniDoc.querySelector(".insp-close")!.focus();
      host.seek(v3.t0 + 0.001);
      hud.frame();
      expect(miniDoc.activeElement!.matches(".insp-close")).toBe(true);
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });

  it("verifies Candidate A/B isolation, 48-packet completion across R=1/8/16, walkthrough Ch3/Ch5, and R=1 bank:29 (R8-03..05/10)", async () => {
    // Packet boundary completion at R=1, 8, 16
    const pktStore = new Store("#scene=pipeline&preset=turbo-v3");
    const pktHost = new SceneHost(null, pktStore, SCENES.load);
    for (const R of [1, 8, 16]) {
      pktStore.set({ scene: "pipeline", R });
      await pktHost.mount("pipeline", 0);
      const pMod = pipelineScene();
      const fields = new Map<string, BoxField>();
      const batches: LineBatch[] = [];
      let curT = 0;
      const stubLabel = () => ({
        el: { classList: { toggle() {} } },
        setHtml() {},
        setAt() {},
        show() {},
      });
      pMod.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: { add: stubLabel, setGeoZones() {}, allowGeoOverlap() {} } as unknown as SceneCtx["labels"],
        store: pktStore,
        field: (o) => {
          const bf = new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          batches.push(b);
          return b;
        },
        tele: () => pktHost.tele,
        plan: () => pktHost.plan,
        round: () => pktHost.round,
        opt: (k) => pktStore.opt("pipeline", k, ""),
        t: () => curT,
      } as SceneCtx);
      pMod.sync(pktStore.s, null);
      const pk = fields.get("packets")!;
      const v3 = pktHost.plan.visits[3]!;
      const dStage = pktHost.plan.stages.find((x) => x.id === "draft");
      if (R === 1) expect(dStage).toBeUndefined();
      else expect(dStage).toBeDefined();
      const hStage = pktHost.plan.stages[pktHost.plan.stages.length - 1]!;
      const boundaries = [...(dStage ? [dStage.t1 - 1e-4] : []), v3.t1 - 1e-4, hStage.t1 - 1e-4];
      for (const boundaryT of boundaries) {
        curT = boundaryT;
        pMod.frame(0.016, boundaryT, pktStore.s);
        for (let i = 0; i < 48; i++) {
          expect(pk.visibleAlpha(i), `R=${R} t=${boundaryT} pkt=${i}`).toBe(0);
        }
      }
      curT = v3.tAttn - 1e-4;
      pMod.frame(0.016, curT, pktStore.s);
      for (let i = 32; i < 48; i++) {
        expect(pk.visibleAlpha(i), `R=${R} attnEnd wb=${i}`).toBe(0);
      }
      const tLate = v3.t0 + (v3.t1 - v3.t0) * 0.975;
      curT = tLate;
      pMod.frame(0.016, tLate, pktStore.s);
      expect(pk.visibleAlpha(15)).toBeGreaterThan(0.5);
      expect(pk.center(15).x).toBeLessThan(-6.0);
      pMod.dispose?.();
      for (const f of fields.values()) f.dispose();
      for (const b of batches) b.dispose();
    }
    pktStore.dispose();

    // Walkthrough Ch3/Ch6 & Candidate A/B negative isolation (must NEVER mention Candidate C)
    expect(STORY_CHAPTERS[2]!.takeaway).toContain("row 0");
    expect(STORY_CHAPTERS[2]!.takeaway).toContain("7 draft tokens");
    expect(STORY_CHAPTERS[5]!.takeaway).toContain("hypothesis");
    expect(STORY_CHAPTERS[5]!.takeaway).not.toContain("proving");

    const candA = buildRoundModel({ ...PRESETS["turbo-v1"].config, attn: "bf16" }, "turbo-v1", true);
    const candB = buildRoundModel({ ...PRESETS["turbo-v1"].config, attn: "head8" }, "turbo-v1", true);
    expect(effectiveBenchmarkMeta(candA).short).toBe("Cand A");
    expect(effectiveBenchmarkMeta(candA).notes[0]).toContain("Candidate A");
    expect(effectiveBenchmarkMeta(candA).notes.join(" ")).not.toContain("Candidate C");
    expect(effectiveBenchmarkMeta(candB).short).toBe("Cand B");
    expect(effectiveBenchmarkMeta(candB).notes[0]).toContain("Candidate B");
    expect(effectiveBenchmarkMeta(candB).notes.join(" ")).not.toContain("Candidate C");

    const sStore = new Store("#scene=pipeline&preset=turbo-v1&attn=bf16&ab=after");
    const sHost = new SceneHost(null, sStore, SCENES.load);
    await sHost.mount("pipeline", 0);
    expect(sHost.active!.caption(sStore.s, sHost.metaCtx())).not.toContain("Candidate C");

    // DFlash 2 unpruned Pipeline semantics + 8 listitems + Fused R=1 bank:29
    sStore.applyPreset("dflash2");
    sStore.set({ scene: "pipeline", after: false });
    await sHost.mount("pipeline", 0);
    const dCap = sHost.active!.caption(sStore.s, sHost.metaCtx());
    expect(dCap).not.toContain("kept by GPU");
    expect(dCap).toContain("D-Cut off");
    expect((dCap.match(/role="listitem"/g) ?? []).length).toBe(8);
    expect(sHost.describeField("mask", 0)!.title).toContain("D-Cut off");

    sStore.applyPreset("fused");
    await sHost.mount("pipeline", 0);
    expect(sHost.describeField("bank", 29)!.rows[1]![1]).toBe("bf16 (target only; no drafter)");

    expect(VISITS.length).toBe(48);
    expect(typeof scratchScene).toBe("function");
    sStore.dispose();
  });

  it("blocks global scene shortcuts inside numeric expert inputs for all 128 IDs while preserving keyboard submit & K precision sync (R10-01/08)", () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3");
    const host = new SceneHost(null, store, SCENES.load);
    const fakeHud = {
      isHelpOpen: () => false,
      toggleHelp() {},
      stepScene() {},
      resetCamera() {},
      toggleStory() {},
      toggleChrome() {},
      closeDrawers() {},
      inspect() {},
      step() {},
    } as unknown as Hud;
    const onKeyDown = createGlobalKeyHandler({ store, host, hud: fakeHud, engine: null });

    const numInput = {
      tagName: "INPUT",
      type: "number",
      isContentEditable: false,
      getAttribute: (k: string) => (k === "type" ? "number" : null),
      closest: () => null,
    } as unknown as HTMLElement;

    for (let id = 0; id < 128; id++) {
      for (const ch of String(id)) {
        let prevented = false;
        onKeyDown({
          key: ch,
          target: numInput,
          metaKey: false,
          ctrlKey: false,
          altKey: false,
          preventDefault() {
            prevented = true;
          },
        } as unknown as KeyboardEvent);
        expect(prevented, `id=${id} ch=${ch}`).toBe(false);
        expect(store.s.scene, `id=${id} ch=${ch}`).toBe("pipeline");
      }
    }

    // Pressing '4' on non-input body STILL navigates to packed-attn
    const bodyTarget = { tagName: "BODY", isContentEditable: false, getAttribute: () => null, closest: () => null } as unknown as HTMLElement;
    onKeyDown({
      key: "4",
      target: bodyTarget,
      metaKey: false,
      ctrlKey: false,
      altKey: false,
      preventDefault() {},
    } as unknown as KeyboardEvent);
    expect(store.s.scene).toBe("packed-attn");

    // K precision label sync across qvgo8, k8, broad8
    expect(projPrecTag("qvgo8", "k")).toBe("BF16");
    expect(projPrecTag("k8", "k")).toBe("8b gs32");
    expect(projPrecTag("broad8", "k")).toBe("8b gs64");
    store.dispose();
  });

  it("unifies combine_sconv output equations and enforces exact Fused/Stock dispatch bounds in Scratch (R10-06 & R10-07)", async () => {
    const store = new Store("#scene=scratch&preset=turbo-v3&ab=after");
    const host = new SceneHost(null, store, SCENES.load);
    const scMod = (await host.mount("scratch", 0))!;
    const meta = host.metaCtx();
    const l3 = host.plan.visits.find((v) => v.layer === 3)!;

    // R10-06: Step 5 equation ribbon, combine dispatch inspector, and ins:5 all match COMBINE_SCONV_EQ without undefined h
    const eqStep5 = scMod.equation!(l3.tDown + 0.001, store.s, meta)!;
    const dispComb = scMod.describeObject!("disp", 5, store.s, meta)!;
    const out0 = scMod.describeObject!("ins", 5, store.s, meta)!;
    expect(eqStep5.html).toContain(COMBINE_SCONV_EQ.inlineHtml);
    expect(eqStep5.html).not.toContain("+ h)/√5");
    expect(dispComb.eq).toContain(COMBINE_SCONV_EQ.inlineHtml);
    expect(dispComb.eq).not.toContain("+ h)/√5");
    expect(out0.rows[1]![1]).toBe(COMBINE_SCONV_EQ.inlinePlain);
    expect(out0.eq).toContain(COMBINE_SCONV_EQ.inlineHtml);

    // R10-07: Fused reports 8 ops/visit & rejects index >= 8; Stock reports 16 ops/visit & rejects index >= 16
    store.applyPreset("fused");
    store.set({ scene: "scratch", after: false });
    const fusedMod = (await host.mount("scratch", 0))!;
    expect(fusedMod.describeObject!("disp", 7, store.s, host.metaCtx())!.title).toBe("Fused op 8 of 8");
    expect(fusedMod.describeObject!("disp", 7, store.s, host.metaCtx())!.rows[0]![1]).toContain("8 Fused Metal ops");
    expect(fusedMod.describeObject!("disp", 8, store.s, host.metaCtx())).toBeNull();
    expect(fusedMod.describeObject!("temps", 7, store.s, host.metaCtx())!.title).toContain("intermediate buffer 8 of 8");
    expect(fusedMod.describeObject!("temps", 8, store.s, host.metaCtx())).toBeNull();

    store.applyPreset("stock");
    store.set({ scene: "scratch", after: false });
    const stockMod = (await host.mount("scratch", 0))!;
    expect(stockMod.describeObject!("disp", 15, store.s, host.metaCtx())!.title).toBe("Stock op 16 of 16");
    expect(stockMod.describeObject!("disp", 16, store.s, host.metaCtx())).toBeNull();
    expect(stockMod.describeObject!("temps", 16, store.s, host.metaCtx())).toBeNull();

    // R10-08: pipeline.objects() K label reflects qvgo8 vs k8 vs broad8 matching detail:3 inspector
    for (const [attn, tag] of [
      ["qvgo8", "BF16"],
      ["k8", "8b gs32"],
      ["broad8", "8b gs64"],
    ] as const) {
      store.applyPreset("turbo-v3");
      store.set({ scene: "pipeline", attn });
      const pMod = (await host.mount("pipeline", 0))!;
      const kObj = pMod.objects!(store.s, host.metaCtx()).find((o) => o.field === "detail" && o.index === 3)!;
      expect(kObj.label).toContain(`K projection (${tag})`);
      const kDesc = pMod.describeObject!("detail", 3, store.s, host.metaCtx())!;
      expect(kDesc.rows[1]![1]).toContain(attn === "qvgo8" ? "bf16" : attn === "k8" ? "gs32" : "gs64");
    }
    store.dispose();
  });

  it("unifies Turbo vs Fused vs Stock execution, byte estimates, Expert Cube, and Vocabulary across all R when D-Cut is enabled (R11-01/02 & R12-02)", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3&ab=before");
    const host = new SceneHost(null, store, SCENES.load);

    for (const hash of [
      "#scene=pipeline&preset=turbo-v3&ab=before&R=1",
      "#scene=pipeline&preset=turbo-v3&ab=before&R=4",
      "#scene=pipeline&preset=turbo-v3&ab=before&R=8",
      "#scene=pipeline&preset=turbo-v3&ab=before&R=16",
      "#scene=pipeline&preset=turbo-v2&ab=before&R=8",
      "#scene=pipeline&preset=stock&ab=before",
    ]) {
      store.applyHash(hash);
      await host.mount("pipeline", 0);
      const rm = host.round;
      const R = rm.activeWidth;
      const v3 = host.plan.visits.find((v) => v.layer === 3)!;
      const l14p2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
      const execRoutes = 8 * R;

      expect(rm.gpuRowSkip, hash).toBe(false);
      expect(rm.execRows, hash).toBe(R);
      expect(rm.execRoutes, hash).toBe(execRoutes);
      expect(rm.routing.sample.routes.length, hash).toBe(execRoutes);

      // Cross-scene byte agreement: Layer 14 inspector === Rear weight packet === RoundModel.uniqueExperts!
      host.seek(l14p2.tRoute + 0.01);
      const layer14Bytes = host.describeField("layers", 14)!.rows.find(([k]) => k === "Read / visit")![1].split(" → ")[1]!;
      const pkt14Bytes = host.describeField("packets", 0)!.rows.find(([k]) => k === "Bytes / visit")![1];
      expect(layer14Bytes, `${hash} layer14 == packet bytes`).toBe(pkt14Bytes);

      for (const [name, tMs] of [
        ["Attn", v3.t0 + 0.001],
        ["Route", v3.tAttn + 0.001],
        ["UpGate", v3.tRoute + 0.01],
        ["SwiGLU", v3.tUpGate + 0.001],
        ["Down", v3.tSwiglu + 0.01],
        ["Combine", v3.tDown + 0.001],
      ] as const) {
        host.seek(tMs);
        const b = host.describeField("gpu", 3)!;
        const flat = b.rows.map(([k, v]) => `${k}:${v}`).join(" | ");
        expect(flat, `${hash} ${name} no COUNT[`).not.toContain("COUNT[");
        expect(flat, `${hash} ${name} no count[`).not.toContain("count[");
        expect(flat, `${hash} ${name} no HID slab`).not.toContain("HID ");
        expect(flat, `${hash} ${name} no UP/GATE slabs`).not.toContain("UP / GATE slabs");
        expect(flat, `${hash} ${name} no DOWN slab`).not.toContain("DOWN slab");
        expect(flat, `${hash} ${name} no out[1] conv_win`).not.toContain("out[1] conv_win");
        expect(b.rows.find(([k]) => k === "Source buffer")![1], `${hash} ${name} no GPU row_mask`).not.toContain("+ row_mask[");
        if (name === "Route" || name === "UpGate" || name === "SwiGLU" || name === "Down") {
          expect(flat, `${hash} ${name} executes all ${execRoutes} routes`).toContain(`${execRoutes}`);
        }
      }

      if (rm.preset.drafter) {
        const pipeMask = host.describeField("mask", 0)!;
        if (R === 1) {
          expect(pipeMask.title).toContain("bypassed at R=1");
          expect(pipeMask.rows.find(([k]) => k === "Decision")![1]).toContain("DFlash 2 & D-Cut bypassed");
        } else {
          expect(pipeMask.title).toContain("no Fused GPU row_mask");
          expect(pipeMask.rows.find(([k]) => k === "Sync")![1]).toContain(`Fused Metal executes all R=${R} rows`);
        }

        // Connected Expert Cube agrees with Stage B route count and native Fused router op (fused_route <= 8, _route_ops > 8)
        const cubeStore = new Store(`#scene=moe-cube&preset=${rm.preset.id}&ab=before&R=${R}`);
        const cubeHost = new SceneHost(null, cubeStore, SCENES.load);
        const cubeMod = (await cubeHost.mount("moe-cube", 0))!;
        const cubeCap = cubeMod.caption(cubeStore.s, cubeHost.metaCtx());
        expect(cubeCap, `${hash} cube routes`).toContain(`${R} executed rows × top-8 = <b>${execRoutes}</b> routes`);
        expect(cubeCap, `${hash} cube router op`).toContain(`<span class="hl">${rm.routerOp}</span>`);
        if (R > 8) {
          expect(rm.routerOp, `${hash} R>8 uses _route_ops`).toBe("_route_ops");
          expect(cubeCap, `${hash} R>8 explains fallback`).toContain("> 1,024 fallback");
        } else {
          expect(rm.routerOp, `${hash} R<=8 uses fused_route`).toBe("fused_route");
        }
        cubeStore.dispose();

        // Connected Vocabulary scene does NOT claim active GPU row_mask across 48 visits (and bypasses drafter at R=1)
        const vocStore = new Store(`#scene=vocab&preset=${rm.preset.id}&ab=before&R=${R}`);
        const vocHost = new SceneHost(null, vocStore, SCENES.load);
        const vocMod = (await vocHost.mount("vocab", 0))!;
        const vocEvs = vocMod.events!(vocHost.plan, vocStore.s, vocHost.metaCtx());
        if (R === 1) {
          expect(vocHost.describeField("mask", 0)).toBeNull();
          expect(vocEvs[0]!.label).toContain("bypassed at R=1");
        } else {
          const vocMask = vocHost.describeField("mask", 0)!;
          expect(vocMask.title).toContain("no Fused GPU row_mask");
          expect(vocMask.rows.find(([k]) => k === "Type")![1]).toContain("Fused Metal runs all R rows");
          const dcutT = vocEvs[1]!.t;
          expect(vocEvs[1]!.label, `${hash} vocab event[1]`).toContain("no Fused GPU mask");
          expect(vocEvs[1]!.label, `${hash} vocab event[1]`).not.toContain("D-Cut row_mask active");
          expect(vocMod.phaseLabel!(dcutT, vocStore.s, vocHost.metaCtx()), `${hash} vocab phaseLabel`).toContain("no Fused GPU mask");
          expect(vocMod.timeDisplay!(dcutT, vocStore.s, vocHost.metaCtx()), `${hash} vocab timeDisplay`).not.toContain("Spine mask");
        }
        vocStore.dispose();
      }
    }

    // Positive check on Turbo v3: SwiGLU cites COUNT[1] active routes and Up/Gate + Down Loop cites count[0] / COUNT[0]
    store.applyHash("#scene=pipeline&preset=turbo-v3&ab=after");
    await host.mount("pipeline", 0);
    const v3t = host.plan.visits.find((v) => v.layer === 3)!;
    host.seek(v3t.tUpGate + 0.001);
    const swiTurbo = host.describeField("gpu", 3)!.rows.find(([k]) => k === "Inputs")![1];
    expect(swiTurbo).toContain("COUNT[1] active routes");
    expect(swiTurbo).toContain("COUNT[0] holds distinct expert runs");
    host.seek(v3t.tRoute + 0.01);
    expect(host.describeField("gpu", 3)!.rows.find(([k]) => k === "Loop")![1]).toContain("count[0]");
    host.seek(v3t.tSwiglu + 0.01);
    expect(host.describeField("gpu", 3)!.rows.find(([k]) => k === "Loop")![1]).toContain("count[0]");
    store.dispose();
  });

  it("illuminates Stage B projection slots to exact RUNS COUNT[0] and dims them during Route, SwiGLU, and Combine (R11-03 & R12-04)", async () => {
    class RecordingBoxField extends BoxField {
      fills: string[] = [];
      override paint(i: number, fill: Parameters<BoxField["paint"]>[1], edge?: Parameters<BoxField["paint"]>[2], edgeAlpha?: number) {
        this.fills[i] = fill;
        super.paint(i, fill, edge, edgeAlpha);
      }
    }

    const stubLabel = () => ({ setHtml() {}, setAt() {}, show() {}, el: { classList: { toggle() {} } } });
    const countTealSlots = (gpuField: RecordingBoxField, slots: number) => {
      let n = 0;
      for (let i = 0; i < slots; i++) {
        if (gpuField.fills[3 + i] === "teal") n++;
      }
      return n;
    };

    for (const [after, R, dcut] of [
      [true, 8, "0.20"],
      [true, 8, "0.25"],
      [true, 8, "off"],
      [true, 1, "0.20"],
      [true, 4, "0.20"],
      [true, 16, "0.20"],
      [false, 8, "0.20"],
    ] as const) {
      const store = new Store(`#scene=pipeline&preset=turbo-v3&ab=${after ? "after" : "before"}&R=${R}&dcut=${dcut}`);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      const pMod = pipelineScene();
      const fields = new Map<string, BoxField>();
      const batches: LineBatch[] = [];
      let curT = 0;

      pMod.build({
        engine: { setFloorY() {}, flyTo() {}, pin() {}, highlight() {}, markDirty() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: { add: stubLabel, setGeoZones() {}, allowGeoOverlap() {} } as unknown as SceneCtx["labels"],
        store,
        field: (o) => {
          const bf = o.name === "gpu" ? new RecordingBoxField(o) : new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          batches.push(b);
          return b;
        },
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k) => store.opt("pipeline", k, ""),
        t: () => curT,
      } as SceneCtx);
      pMod.sync(store.s, null);

      const gpuField = fields.get("gpu") as RecordingBoxField;
      const v3 = host.plan.visits.find((v) => v.layer === 3)!;
      const headS = host.plan.stages[host.plan.stages.length - 1]!;
      const rm = host.round;
      const slotsShown = after ? Math.min(32, rm.gridSlots) : 8;
      // Exact oracle from illustrated routing sample RUNS (COUNT[0]), NOT rounded statistical uniqueExperts!
      const sampleRuns = rm.routing.sample.runs.length;
      if (after && R === 8 && dcut === "0.20") expect(sampleRuns).toBe(22);

      const frameAt = (tMs: number) => {
        curT = tMs;
        pMod.frame(0.016, tMs, store.s);
      };

      // Route (step 2): ALL projection slots idle (0 teal); Turbo HDR (35) teal
      frameAt(v3.tAttn + 0.001);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Route`).toBe(0);
      if (after) expect(gpuField.fills[35]).toBe("teal");

      // SwiGLU (step 4): ALL projection slots idle (0 teal); Turbo UP/GATE (36,37) ochre & HID (38) teal
      frameAt(v3.tUpGate + 0.001);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} SwiGLU`).toBe(0);
      if (after) {
        expect(gpuField.fills[36]).toBe("ochre");
        expect(gpuField.fills[37]).toBe("ochre");
        expect(gpuField.fills[38]).toBe("teal");
      }

      // Combine+SConv (step 6): ALL projection slots idle (0 teal); Turbo DOWN (39) ochre & Writeback (40) teal
      frameAt(v3.tDown + 0.001);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Combine`).toBe(0);
      expect(gpuField.fills[40]).toBe("teal");
      if (after) expect(gpuField.fills[39]).toBe("ochre");

      // Up/Gate (step 3) and Down (step 5): illuminate exact min(slotsShown, sampleRuns) projection slots
      frameAt(v3.tRoute + 0.01);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Up/Gate`).toBe(Math.min(slotsShown, sampleRuns));
      if (after) {
        expect(gpuField.fills[36]).toBe("teal");
        expect(gpuField.fills[37]).toBe("teal");
      }
      frameAt(v3.tSwiglu + 0.01);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Down`).toBe(Math.min(slotsShown, sampleRuns));
      if (after) expect(gpuField.fills[39]).toBe("teal");

      // Attention (step 1), Draft (step 0 when R>1; R=1 starts directly at L0 Attention step 1), Head (step 7)
      frameAt(v3.t0 + 0.001);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Attn`).toBe(after ? Math.min(slotsShown, Math.max(4, R * 2)) : 8);
      frameAt(0);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} t=0`).toBe(
        rm.draft.drafterInvoked ? slotsShown : Math.min(slotsShown, Math.max(4, R * 2)),
      );
      frameAt(headS.t0 + 0.05);
      expect(countTealSlots(gpuField, slotsShown), `${after}/${R}/${dcut} Head`).toBe(slotsShown);

      pMod.dispose?.();
      for (const f of fields.values()) f.dispose();
      for (const b of batches) b.dispose();
      store.dispose();
    }
  });

  it("opens exact operation step and equation from Turbo, Fused, and Stock Pipeline actions without misleading Scratch labels (R11-05 & R12-05)", async () => {
    const store = new Store("#scene=pipeline&preset=turbo-v3&o.scratch.variant=exp05");
    const host = new SceneHost(null, store, SCENES.load);

    // 1. Turbo v3 (L14 Pass 2) — Stage B Route, SwiGLU, Combine + Stage C UP/HID actions
    await host.mount("pipeline", 0);
    const l14Pass2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
    for (const c of [
      { tMs: l14Pass2.tAttn + 0.001, labelMatch: "Open Route Header in L2 Scratch", phaseMatch: "1 · turbo_route", eqLabel: "Step 1/5 · turbo_route", eqHtml: "top8(σ+b)" },
      { tMs: l14Pass2.tUpGate + 0.001, labelMatch: "Inspect SwiGLU in L2 Scratch", phaseMatch: "3 · SwiGLU", eqLabel: "Step 3/5 · SwiGLU", eqHtml: "4·tanh(G/4)" },
      { tMs: l14Pass2.tDown + 0.001, labelMatch: "Inspect Combine+SConv in L2 Scratch", phaseMatch: "5 · combine + sconv", eqLabel: "Step 5/5 · combine+sconv", eqHtml: COMBINE_SCONV_EQ.inlineHtml },
    ]) {
      store.set({ scene: "pipeline", after: true, opts: { ...store.s.opts, "scratch.variant": "exp05" } });
      await host.mount("pipeline", 0);
      host.seek(c.tMs);
      const act = host.describeField("gpu", 3)!.actions?.find((a) => a.label.includes(c.labelMatch));
      expect(act, c.labelMatch).toBeTruthy();
      act!.onClick();

      expect(store.s.scene).toBe("scratch");
      expect(store.s.opts["scratch.variant"]).toBe("v3");
      const scMod = (await host.mount("scratch", 0))!;
      const eq = scMod.equation!(host.t, store.s, host.metaCtx())!;
      expect(scMod.phaseLabel!(host.t, store.s, host.metaCtx()), c.labelMatch).toContain(c.phaseMatch);
      expect(eq.label, c.labelMatch).toContain(c.eqLabel);
      expect(eq.html, c.labelMatch).toContain(c.eqHtml);
    }

    for (const [idx, phaseMatch] of [
      [36, "2 · up ∥ gate"],
      [38, "3 · SwiGLU"],
    ] as const) {
      store.set({ scene: "pipeline", after: true, opts: { ...store.s.opts, "scratch.variant": "exp05" } });
      await host.mount("pipeline", 0);
      host.seek(l14Pass2.tUpGate + 0.001);
      host.describeField("gpu", idx)!.actions![0]!.onClick();
      expect(store.s.opts["scratch.variant"]).toBe("v3");
      const scMod = (await host.mount("scratch", 0))!;
      expect(scMod.phaseLabel!(host.t, store.s, host.metaCtx())).toContain(phaseMatch);
    }

    // 2. Fused Metal (turbo-v3, ab=before) AND Stock MLX (stock, ab=before) — ALL 3 actions Route, SwiGLU, Combine
    for (const [presetHash, cases] of [
      [
        "#scene=pipeline&preset=turbo-v3&ab=before&o.scratch.variant=exp05",
        [
          { stepName: "Route", op: "tAttn", labelMatch: "Inspect Fused Metal Router Launches", phaseMatch: "1 · Fused Metal router launch (fused_route, R·128=1024 ≤ 1,024", eqLabel: "Step 1/5 · fused_route", eqHtml: "s = σ(logits); top8(s + bias)" },
          { stepName: "SwiGLU", op: "tUpGate", labelMatch: "Inspect Fused Metal SwiGLU Launch", phaseMatch: "3 · Separate SwiGLU launch", eqLabel: "Separate SwiGLU", eqHtml: "64 routes, separate buffer" },
          { stepName: "Combine", op: "tDown", labelMatch: "Inspect Fused Combine + _sconv_step", phaseMatch: "5 · Combine + fused _sconv_step", eqLabel: "Fused combine + _sconv_step", eqHtml: "_sconv_step(mlp_sconv, u, r<sub>t</sub>)" },
        ],
      ],
      [
        "#scene=pipeline&preset=stock&ab=before&o.scratch.variant=exp05",
        [
          { stepName: "Route", op: "tAttn", labelMatch: "Inspect Stock MLX Router Launches", phaseMatch: "1 · Stock MLX _route launch", eqLabel: "Step 1/5 · _route", eqHtml: "s = σ(logits); top8(s + bias)" },
          { stepName: "SwiGLU", op: "tUpGate", labelMatch: "Inspect Stock MLX SwiGLU Launch", phaseMatch: "3 · Separate SwiGLU launch", eqLabel: "Separate SwiGLU", eqHtml: "8 routes, separate buffer" },
          { stepName: "Combine", op: "tDown", labelMatch: "Inspect Stock Combine + Residual", phaseMatch: "5 · Separate combine + mlp_sconv(residual)", eqLabel: "Stock combine + mlp_sconv + res", eqHtml: "mlp_sconv(u, residual=r<sub>t</sub>)" },
        ],
      ],
    ] as const) {
      for (const c of cases) {
        store.applyHash(presetHash);
        await host.mount("pipeline", 0);
        const p2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
        host.seek(p2[c.op] + 0.001);
        const act = host.describeField("gpu", 3)!.actions![0]!;
        expect(act.label, `${presetHash} ${c.stepName}`).toContain(c.labelMatch);
        expect(act.label, `${presetHash} ${c.stepName}`).not.toContain("L2 Scratch");
        expect(act.label, `${presetHash} ${c.stepName}`).not.toContain("Route Header");
        act.onClick();

        expect(store.s.scene).toBe("scratch");
        const scMod = (await host.mount("scratch", 0))!;
        const meta = host.metaCtx();
        const eq = scMod.equation!(host.t, store.s, meta)!;
        expect(scMod.phaseLabel!(host.t, store.s, meta), `${presetHash} ${c.stepName} phase`).toContain(c.phaseMatch);
        expect(eq.label, `${presetHash} ${c.stepName} eqLabel`).toContain(c.eqLabel);
        expect(eq.html, `${presetHash} ${c.stepName} eqHtml`).toContain(c.eqHtml);
      }
    }
    store.dispose();
  });

  it("enforces Wave 20 scientific truth: R=1 drafter bypass, Fused ROUTE_MAX_THREADS=1024 boundary, sigmoid+bias routing math, and single /√5 Combine (R13-01..05)", async () => {
    // 1. Independent literal DFlash2 checkpoint assertions (never tautological vs source constants)
    expect(DFLASH2_SPEC.blockSize).toBe(8);
    expect(DFLASH2_SPEC.maxCap).toBe(7);
    expect(DFLASH2_SPEC.isCausal).toBe(false);
    expect(DFLASH2_SPEC.selectorTopK).toBe(16);
    expect(DFLASH2_SPEC.selectorRank).toBe(256);
    expect(DFLASH2_SPEC.softcap).toBe(30.0);
    expect(DFLASH2_SPEC.softcapMode).toBe("after_correction");
    expect(ROUTE_MAX_THREADS).toBe(1024);

    const dg1 = draftGeometry(1);
    const dg8 = draftGeometry(8);
    const dg16 = draftGeometry(16);
    expect([dg1.drafterInvoked, dg1.selectorDepth, dg1.treeNodes, dg1.wideTree]).toEqual([false, 0, 0, false]);
    expect([dg8.drafterInvoked, dg8.backboneBlock, dg8.backboneMasks, dg8.selectorDepth, dg8.treeNodes, dg8.wideTree]).toEqual([true, 8, 7, 7, 7, false]);
    expect([dg16.drafterInvoked, dg16.backboneBlock, dg16.backboneMasks, dg16.selectorDepth, dg16.treeNodes, dg16.wideTree]).toEqual([true, 8, 7, 7, 15, true]);

    // 2. R=1 Drafter Bypass across RoundModel, Telemetry, Timeline, Pipeline, and Vocab (R13-01)
    for (const presetId of ["turbo-v3", "turbo-v2"] as const) {
      const baseCfg = PRESETS[presetId].config;
      const anchorRm = buildRoundModel(baseCfg, presetId, true);
      const anchorTele = computeTelemetry(baseCfg, presetId, true, anchorRm);
      const r1Cfg = { ...baseCfg, R: 1 };
      const rmR1 = buildRoundModel(r1Cfg, presetId, true);
      const teleR1 = computeTelemetry(r1Cfg, presetId, true, rmR1);

      expect(rmR1.draft.drafterInvoked).toBe(false);
      expect(rmR1.gpuRowSkip).toBe(false);
      expect(rmR1.residentDrafterBytes).toBeGreaterThan(400_000_000);
      expect(rmR1.drafterBytes).toBe(0);
      expect(teleR1.bytes.drafter).toBe(0);
      expect(teleR1.bytes.draftHead).toBe(0);
      expect(teleR1.bytes.total).toBeLessThan(anchorTele.bytes.total - rmR1.residentDrafterBytes);
      expect(teleR1.cells.find((c) => c.key === "bytes")!.note).toContain("drafter bypassed at R=1: 0 B read");

      const store = new Store(`#scene=pipeline&preset=${presetId}&R=1`);
      const host = new SceneHost(null, store, SCENES.load);
      expect(host.plan.stages.map((st) => st.id)).toEqual(["layers", "head"]);

      const pipeMod = (await host.mount("pipeline", 0))!;
      const pipeEvs = pipeMod.events!(host.plan, store.s, host.metaCtx());
      expect(pipeEvs.some((e) => e.label.includes("Draft"))).toBe(false);
      expect(pipeMod.equation!(0.5, store.s, host.metaCtx())!.html).toContain("BypassDraft(R=1)");
      expect(pipeMod.caption(store.s, host.metaCtx())).toContain("bypassed at R=1");
      expect(host.describeField("bank", 24)!.rows.find(([k]) => k === "Read / round")![1]).toBe("0 B (bypassed at R=1)");
      expect(host.describeField("mask", 0)!.title).toContain("bypassed at R=1");

      store.set({ scene: "vocab" });
      const vocMod = (await host.mount("vocab", 0))!;
      const headS = host.plan.stages[host.plan.stages.length - 1]!;
      expect(host.window[0]).toBeCloseTo(headS.t0, 6);
      expect(host.window[1]).toBeCloseTo(headS.t1, 6);
      const vocEvs = vocMod.events!(host.plan, store.s, host.metaCtx());
      expect(vocEvs).toHaveLength(2);
      expect(vocEvs[0]!.label).toContain("bypassed at R=1");
      expect(vocMod.equation!(host.window[0], store.s, host.metaCtx())!.label).toContain("DFlash 2 bypassed at R=1");
      expect(host.describeField("blocks", 0)!.rows.find(([k]) => k === "Rows")![1]).toContain("bypassed at R=1");
      expect(host.describeField("cut", 0)).toBeNull();
      expect(host.describeField("nodes", 0)).toBeNull();
      expect(host.describeField("mask", 0)).toBeNull();
      expect(vocMod.caption(store.s, host.metaCtx())).toContain("0 B read/rd");
      store.dispose();
    }

    // 3. Fused Metal ROUTE_MAX_THREADS=1024 exact R=8 vs R=9/R=16 boundary across all surfaces (R13-03)
    expect(resolveRouterOp("fused", 8)).toBe("fused_route");
    expect(resolveRouterOp("fused", 9)).toBe("_route_ops");
    expect(resolveRouterOp("fused", 16)).toBe("_route_ops");
    expect(resolveRouterOp("stock", 1)).toBe("_route");
    expect(resolveRouterOp("turbo", 16)).toBe("turbo_route");

    const boundaryCases = [
      { R: 8, expectedOp: "fused_route", forbiddenOp: "_route_ops", clause: "≤ 1,024" },
      { R: 9, expectedOp: "_route_ops", forbiddenOp: "fused_route", clause: "> 1,024" },
      { R: 16, expectedOp: "_route_ops", forbiddenOp: "fused_route", clause: "> 1,024" },
    ] as const;
    for (const tc of boundaryCases) {
      const store = new Store(`#scene=pipeline&preset=turbo-v3&ab=before&R=${tc.R}`);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      host.seek(host.plan.visits[0]!.tAttn + 0.001);
      const stageBRoute = host.describeField("gpu", 3)!;
      const grid = stageBRoute.rows.find(([k]) => k === "Grid")![1];
      const inputs = stageBRoute.rows.find(([k]) => k === "Inputs")![1];
      expect(grid).toContain(tc.expectedOp);
      expect(grid).not.toContain(tc.forbiddenOp);
      expect(inputs).toContain("s=σ(logits), top8(s+bias), unbiased norm(s)·8");

      store.set({ scene: "moe-cube" });
      const cubeMod = (await host.mount("moe-cube", 0))!;
      const cubeEv0 = cubeMod.events!(host.plan, store.s, host.metaCtx())[0]!;
      expect(cubeEv0.label).toContain(tc.expectedOp);
      expect(cubeMod.caption(store.s, host.metaCtx())).toContain(`<span class="hl">${tc.expectedOp}</span>`);

      store.set({ scene: "scratch" });
      const scMod = (await host.mount("scratch", 0))!;
      const scEv0 = scMod.events!(host.plan, store.s, host.metaCtx())[0]!;
      host.seek(scEv0.t + 1e-4);
      const scEq0 = scMod.equation!(host.t, store.s, host.metaCtx())!;
      expect(scEv0.label).toContain(tc.expectedOp);
      expect(scEv0.label).toContain(tc.clause);
      expect(scEq0.label).toBe(`Step 1/5 · ${tc.expectedOp}`);
      expect(scEq0.html).toContain("s = σ(logits); top8(s + bias)");
      expect(scEq0.html).not.toContain("top8(logits + bias)");
      store.dispose();
    }

    // 4. Numerical MoE Routing Math test: σ(logits)+bias ranking diverges from logits+bias, unbiased weight norm (R13-02)
    // Expert 0: logit=0.0 (σ=0.5), bias=+0.45 => σ+bias=0.95 (rank 1 under σ+bias, vs 0.45 rank 9 under wrong logits+bias!)
    // Experts 1..7: logit=2.0 (σ≈0.8808), bias=0.0 => σ+bias≈0.8808
    // Expert 8: logit=1.5 (σ≈0.8176), bias=0.0 => σ+bias≈0.8176 (rank 9 under σ+bias, excluded!)
    // Experts 9..11: logit=-2.0 (σ≈0.1192), bias=0.0
    const testLogits = [0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5, -2.0, -2.0, -2.0];
    const testBias = [0.45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const picks = routeTopK(testLogits, testBias, 8, 8);
    expect(picks).toHaveLength(8);
    expect(picks[0]!.expert).toBe(0);
    expect(picks.some((p) => p.expert === 8)).toBe(false);
    const weightSum = picks.reduce((acc, p) => acc + p.weight, 0);
    expect(weightSum).toBeCloseTo(8.0, 6);
    const s0 = 1 / (1 + Math.exp(0));
    const s1 = 1 / (1 + Math.exp(-2));
    // Unbiased weight ratio must equal s0 / s1 (NOT (s0 + bias0) / s1!)
    expect(picks[0]!.weight / picks[1]!.weight).toBeCloseTo(s0 / s1, 6);

    // 5. Cross-scene Non-Turbo Combine single-1/√5 parity across Stage B, Stage D, and Scratch Step 5 (R13-04)
    for (const { hash, helper } of [
      { hash: "#scene=pipeline&preset=turbo-v3&ab=before", helper: "_sconv_step" },
      { hash: "#scene=pipeline&preset=stock&ab=before", helper: "mlp_sconv" },
    ]) {
      const store = new Store(hash);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      const v3 = host.plan.visits.find((x) => x.layer === 3)!;
      host.seek(v3.tDown + 0.001);
      const bComb = host.describeField("gpu", 3)!;
      const dComb = host.describeField("gpu", 40)!;
      expect(bComb.rows.find(([k]) => k === "Inputs")![1]).toContain(helper);
      expect(bComb.rows.find(([k]) => k === "Inputs")![1]).toContain("single 1/√5");
      expect(dComb.rows.find(([k]) => k === "Short-conv + res")![1]).toContain(helper);
      expect(dComb.rows.find(([k]) => k === "Short-conv + res")![1]).toContain("single 1/√5");
      expect(dComb.eq).not.toContain(`${helper}(u)/√5`);

      store.set({ scene: "scratch" });
      const scMod = (await host.mount("scratch", 0))!;
      host.seek(v3.tDown + 0.001);
      const eqComb = scMod.equation!(host.t, store.s, host.metaCtx())!;
      expect(eqComb.html).toContain(helper);
      expect(eqComb.html).not.toContain(`${helper}(u)/√5`);
      expect(eqComb.html).toBe(
        helper === "_sconv_step" ? `${NON_TURBO_COMBINE_EQ.inlineFusedHtml} (inkling_fused.py)` : `${NON_TURBO_COMBINE_EQ.inlineStockHtml} (separate launches)`,
      );
      store.dispose();
    }
  });

  it("enforces Wave 21 scientific truth across 3-tier Expert Cube, multi-frame R=1 bypass, all-196 draft_head byte parity, wide Fused launch provenance, and target head equations (R14-01..05)", async () => {
    class FillsBoxField extends BoxField {
      readonly fills: string[] = [];
      override paint(i: number, fill: Parameters<BoxField["paint"]>[1], edge: Parameters<BoxField["paint"]>[2], edgeA?: number) {
        this.fills[i] = fill;
        super.paint(i, fill, edge, edgeA);
      }
    }
    const stubLabels = (captured: string[]) => ({
      add(o?: { html?: string }) {
        const idx = captured.length;
        captured.push(o?.html ?? "");
        return {
          el: { classList: { toggle() {} } },
          setHtml(html: string) {
            captured[idx] = html;
          },
          setAt() {},
          show() {},
        };
      },
      setGeoZones() {},
      allowGeoOverlap() {},
    });

    // 1. R14-01: Instantiate real moeCube across Stock, Fused (R=8 & R=16), and Turbo
    for (const tc of [
      { hash: "#scene=moe-cube&preset=turbo-v3&ab=before&R=8", tier: "fused" as const },
      { hash: "#scene=moe-cube&preset=turbo-v3&ab=before&R=16", tier: "fused" as const },
      { hash: "#scene=moe-cube&preset=stock&ab=before", tier: "stock" as const },
      { hash: "#scene=moe-cube&preset=turbo-v3&ab=after&R=8", tier: "turbo" as const },
    ]) {
      const store = new Store(tc.hash);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("moe-cube", 0);
      const mMod = moeCube();
      const fields = new Map<string, BoxField>();
      const batches: LineBatch[] = [];
      const labels: string[] = [];
      mMod.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels(labels) as unknown as SceneCtx["labels"],
        store,
        field: (o) => {
          const bf = o.name === "slots" ? new FillsBoxField(o) : new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          batches.push(b);
          return b;
        },
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k) => store.opt("moe-cube", k, ""),
        t: () => host.t,
      } as SceneCtx);
      mMod.sync(store.s, null);
      const v0 = host.plan.visits[0]!;
      mMod.frame(0.016, v0.tSwiglu + 0.01, store.s);

      const slotsField = fields.get("slots") as FillsBoxField;
      const joinedLabels = labels.join(" | ");
      const rSample = host.round.routing.sample;
      const cap = mMod.caption(store.s, host.metaCtx());

      expect(joinedLabels).not.toContain("Route program");
      expect(joinedLabels).not.toContain("Before: <b>decoded");

      if (tc.tier === "fused") {
        expect(joinedLabels).toContain(`${rSample.sorted.length} route Z-slots`);
        expect(joinedLabels).toContain(`${rSample.unique}</span> leaders`);
        expect(joinedLabels).toContain("Fused: <b>d[VPT] decoded once</b>");
        let tealCount = 0;
        let slabCount = 0;
        for (let i = 0; i < rSample.sorted.length; i++) {
          if (slotsField.fills[i] === "teal") tealCount++;
          if (slotsField.fills[i] === "slab") slabCount++;
        }
        expect(tealCount).toBe(rSample.unique);
        expect(slabCount).toBe(rSample.sorted.length - rSample.unique);

        const parsedInspectorText = (info: Parameters<typeof buildInspectorMarkup>[0]) =>
          parseHtml5VisibleText(buildInspectorMarkup(info, false));
        const multiRun = rSample.runs.find((r) => r.count > 1)!;
        const leaderSlot = mMod.describeObject!("slots", multiRun.first, store.s, host.metaCtx())!;
        const followerSlot = mMod.describeObject!("slots", multiRun.first + 1, store.s, host.metaCtx())!;
        expect(leaderSlot.title).toContain("run leader");
        const leaderRole = leaderSlot.rows.find(([k]) => k === "Role")![1];
        expect(leaderRole).toContain("run_tile&lt;V≤4&gt;");
        expect(parsedInspectorText(leaderSlot)).toContain("run_tile<V≤4>");
        expect(followerSlot.title).toContain("early exit");
        expect(followerSlot.rows.find(([k]) => k === "Source")![1]).toContain("inkling_kernels.py:206");
        expect(leaderSlot.title).not.toContain("per-route, stock");
        expect(mMod.describeObject!("regs", 1, store.s, host.metaCtx())!.title).toContain("Fused d[VPT]: decoded once");
        expect(cap).toContain("route-indexed Z-grid");
        expect(cap).toContain("non-leaders exit early");
      } else if (tc.tier === "stock") {
        expect(joinedLabels).toContain("Stock routes</b> · no run_tile grouping");
        expect(joinedLabels).toContain("Stock: <b>decoded");
        const slot0 = mMod.describeObject!("slots", 0, store.s, host.metaCtx())!;
        expect(slot0.title).toContain("Stock route 0 (SwitchMLP, no run_tile&lt;V&gt;)");
        expect(parseHtml5VisibleText(buildInspectorMarkup(slot0, false))).toContain(
          "Stock route 0 (SwitchMLP, no run_tile<V>)",
        );
        expect(mMod.describeObject!("regs", 1, store.s, host.metaCtx())!.title).toContain("Stock MLX weight gather (no shared d[VPT])");
        expect(cap).toContain("without <span class=\"n\">run_tile&lt;V≤4&gt;</span> weight sharing");
      } else {
        expect(joinedLabels).toContain("persistent slots");
        expect(joinedLabels).toContain("Turbo: <b>d[VPT] decoded once</b>");
        expect(mMod.describeObject!("slots", 0, store.s, host.metaCtx())!.title).toContain("Logical grid slot z = 0 of 32");
        expect(mMod.describeObject!("regs", 1, store.s, host.metaCtx())!.title).toContain("Turbo d[VPT]: decoded once");
        expect(cap).toContain("persistent grid slots");
      }

      mMod.dispose?.();
      for (const f of fields.values()) f.dispose();
      for (const b of batches) b.dispose();
      store.dispose();
    }

    // 2. R14-02: formatActiveKernels + multi-frame R=1 Pipeline animation + moeCube R=1 caption
    for (const sliding of [true, false]) {
      const rmR1 = buildRoundModel({ ...PRESETS["turbo-v3"].config, R: 1 }, "turbo-v3", true);
      const kern = formatActiveKernels(rmR1, 512, sliding).join(" · ");
      expect(kern).toContain("DFlash 2 bypassed (R=1; 0 B/rd)");
      expect(kern).not.toContain("65k stock");
      expect(kern).not.toContain("GPU D-Cut");
    }
    const rmFused = buildRoundModel(PRESETS["turbo-v3"].config, "turbo-v3", false);
    expect(formatActiveKernels(rmFused, 512, true).join(" · ")).not.toContain("GPU D-Cut");

    const r1Store = new Store("#scene=pipeline&preset=turbo-v3&R=1");
    const r1Host = new SceneHost(null, r1Store, SCENES.load);
    await r1Host.mount("pipeline", 0);
    const r1Mod = pipelineScene();
    const r1Fields = new Map<string, BoxField>();
    const r1Batches: LineBatch[] = [];
    const r1Labels: string[] = [];
    let curT = 0;
    r1Mod.build({
      engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
      root: new THREE.Group(),
      labels: stubLabels(r1Labels) as unknown as SceneCtx["labels"],
      store: r1Store,
      field: (o) => {
        const bf = new BoxField(o);
        r1Fields.set(o.name, bf);
        return bf;
      },
      lines: (cap) => {
        const b = new LineBatch(cap);
        r1Batches.push(b);
        return b;
      },
      tele: () => r1Host.tele,
      plan: () => r1Host.plan,
      round: () => r1Host.round,
      opt: (k) => r1Store.opt("pipeline", k, ""),
      t: () => curT,
    } as SceneCtx);
    r1Mod.sync(r1Store.s, null);
    const r1DraftField = r1Fields.get("draft")!;
    const r1MaskField = r1Fields.get("mask")!;
    for (const tSample of [0, 1.5, r1Host.plan.visits[3]!.tRoute, r1Host.plan.total - 0.1]) {
      curT = tSample;
      r1Mod.frame(0.016, tSample, r1Store.s);
      r1DraftField.snapAll();
      r1DraftField.update(0.016);
      r1MaskField.snapAll();
      r1MaskField.update(0.016);
      expect(r1DraftField.visibleAlpha(7)).toBe(0);
      expect(r1MaskField.visibleAlpha(0)).toBe(0);
    }
    expect(r1Mod.describeObject!("draft", 7, r1Store.s, r1Host.metaCtx())).toBeNull();
    expect(r1Mod.equation!(0.5, r1Store.s, r1Host.metaCtx())!.html).not.toContain("MegaMoE<sub>v3</sub>(h, mask)");
    r1Mod.dispose?.();
    for (const f of r1Fields.values()) f.dispose();
    for (const b of r1Batches) b.dispose();

    r1Store.set({ scene: "moe-cube" });
    const cubeR1 = (await r1Host.mount("moe-cube", 0))!;
    expect(cubeR1.caption(r1Store.s, r1Host.metaCtx())).not.toContain("Fused Metal");
    r1Store.dispose();

    // 3. R14-03: All-196 configuration sweep + shortlist matrix checking Pipeline == Telemetry == RoundModel.draftHead parity
    expect(HEAD_Q8_BYTES).toBe(521_054_208);
    let sweepCount = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          sweepCount++;
          const cfg = { ...p.config, R };
          const rm = buildRoundModel(cfg, pid, after);
          const tel = computeTelemetry(cfg, pid, after, rm);
          expect(tel.bytes.draftHead, `${pid}/${after}/${R}`).toBe(rm.draftHead.readBytes);
          expect(tel.cells.find((c) => c.key === "launch")!.value).toBe(rm.dispatchLabel);
          expect(tel.cells.find((c) => c.key === "launch")!.kind).toBe(rm.dispatchCountKind);
        }
      }
    }
    expect(sweepCount).toBe(196);

    for (const { after, shortlist, expectedBytes, expectedRows } of [
      { after: false, shortlist: "200058" as const, expectedBytes: HEAD_Q8_BYTES, expectedRows: 201_024 },
      { after: false, shortlist: "65536" as const, expectedBytes: HEAD_Q8_BYTES, expectedRows: 201_024 },
      { after: false, shortlist: "49152" as const, expectedBytes: HEAD_Q8_BYTES, expectedRows: 201_024 },
      { after: true, shortlist: "200058" as const, expectedBytes: HEAD_Q8_BYTES, expectedRows: 201_024 },
      { after: true, shortlist: "65536" as const, expectedBytes: 65_536 * 2592, expectedRows: 65_536 },
      { after: true, shortlist: "49152" as const, expectedBytes: 49_152 * 2592, expectedRows: 49_152 },
    ]) {
      const store = new Store(`#scene=pipeline&preset=turbo-v3&ab=${after ? "after" : "before"}&R=8&sl=${shortlist}`);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      expect(host.tele.bytes.draftHead).toBe(expectedBytes);
      expect(host.round.draftHead.projectedRows).toBe(expectedRows);
      host.seek(0);
      const pktDraft = host.describeField("packets", 0)!;
      expect(pktDraft.rows.find(([k]) => k === "Bytes / round")![1]).toContain(
        `${fmtBytes(expectedBytes)} draft_head (${expectedRows.toLocaleString("en-US")}${after && shortlist !== "200058" ? " base rows" : " rows"}`,
      );

      store.set({ scene: "vocab" });
      const vocMod = (await host.mount("vocab", 0))!;
      expect(vocMod.caption(store.s, host.metaCtx())).toContain(fmtBytes(expectedBytes));
      store.dispose();
    }

    // 4. R14-04: Wide Fused launch-count provenance at R=8 vs R=9 vs R=16
    for (const { R, exact, kind, label } of [
      { R: 8, exact: 8, kind: "derived", label: "8" },
      { R: 9, exact: null, kind: "unknown", label: "unmeasured (7 + _route_ops)" },
      { R: 16, exact: null, kind: "unknown", label: "unmeasured (7 + _route_ops)" },
    ]) {
      const store = new Store(`#scene=scratch&preset=turbo-v3&ab=before&R=${R}`);
      const host = new SceneHost(null, store, SCENES.load);
      const scMod = (await host.mount("scratch", 0))!;
      expect(host.round.dispatchCountExact).toBe(exact);
      expect(host.round.dispatchCountKind).toBe(kind);
      expect(host.round.dispatchLabel).toBe(label);
      const launchCell = host.tele.cells.find((c) => c.key === "launch")!;
      expect(launchCell.value).toBe(label);
      expect(launchCell.kind).toBe(kind);
      const kern = formatActiveKernels(host.round, 512, true).join(" · ");
      if (exact === null) {
        expect(kern).toContain("unmeasured ops; _route_ops");
        expect(scMod.caption(store.s, host.metaCtx())).toContain('<td class="s">unmeasured</td>');
      } else {
        expect(kern).toContain("Fused SwitchMLP (8 ops");
      }
      store.dispose();
    }

    // 5. R14-05: Literal target-head dimensions, 30·tanh softcap, and [:200,058] slice across fp32, bf16, and q8
    expect(TARGET_HEAD_SPEC).toEqual({ projectedRows: 201_024, vocabRows: 200_058, paddingRows: 966, softcap: 30.0 });
    for (const { hash, mode } of [
      { hash: "#scene=pipeline&preset=stock&ab=before", mode: "fp32" as const },
      { hash: "#scene=pipeline&preset=turbo-v1&attn=bf16&ab=after", mode: "bf16" as const },
      { hash: "#scene=pipeline&preset=turbo-v3&ab=after", mode: "q8" as const },
    ]) {
      const store = new Store(hash);
      const host = new SceneHost(null, store, SCENES.load);
      const pMod = (await host.mount("pipeline", 0))!;
      const hStage = host.plan.stages[host.plan.stages.length - 1]!;
      host.seek(hStage.t0 + 0.01);
      const eq = pMod.equation!(host.t, store.s, host.metaCtx())!;
      expect(eq.html).toContain(targetHeadEqHtml(mode));
      expect(eq.html).toContain("30·tanh");
      expect(eq.html).toContain("[:200,058]");
      const pHead0 = host.describeField("head", 0)!;
      expect(pHead0.rows.find(([k]) => k === "Matmul")![1]).toContain("201,024");
      expect(pHead0.rows.find(([k]) => k === "Matmul")![1]).toContain("[:200,058]");
      expect(pHead0.eq).toContain(targetHeadEqHtml(mode));

      store.set({ scene: "vocab" });
      const vMod = (await host.mount("vocab", 0))!;
      const vBlock1 = host.describeField("blocks", 1)!;
      expect(vBlock1.rows.find(([k]) => k === "Matmul")![1]).toContain("201,024");
      expect(vBlock1.rows.find(([k]) => k === "Matmul")![1]).toContain("966 pad rows");
      expect(vBlock1.eq).toContain(targetHeadEqHtml(mode));
      const vEqVerify = vMod.equation!(hStage.t1 - 0.01, store.s, host.metaCtx())!;
      expect(vEqVerify.html).toContain("30·tanh");
      expect(vEqVerify.html).toContain("[:200,058]");
      store.dispose();
    }
  });

  it("enforces Wave 22 scientific truth: selectorDepth equation, Stock inspectors, HTML5-safe run_tile args, fallback down_proj, settled R=1 lines, and inactive shortlist bounds (R15-01..06)", async () => {
    const stubLabels = () => ({
      add() {
        return { el: { classList: { toggle() {} } }, setHtml() {}, setAt() {}, show() {} };
      },
      setGeoZones() {},
      allowGeoOverlap() {},
    });

    // 1. R15-01: All 180 active-drafter configs report selectorDepth (<=7) separately from verification width R
    let activeDraftCount = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          const store = new Store(`#scene=pipeline&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const host = new SceneHost(null, store, SCENES.load);
          const pMod = (await host.mount("pipeline", 0))!;
          const rm = host.round;
          if (rm.draft.drafterInvoked) {
            activeDraftCount++;
            const eq = pMod.equation!(0.5, store.s, host.metaCtx())!;
            expect(eq.html).toContain(`Draft(${rm.draft.selectorDepth}×${fmtInt(rm.draftHead.projectedRows)})`);
            expect(eq.html).toContain(`<sub>R=${rm.activeWidth}</sub>`);
            expect(eq.html).not.toContain(`Draft(${rm.activeWidth}×`);
          }
          store.dispose();
        }
      }
    }
    expect(activeDraftCount).toBe(180);

    // 2. R15-02: Stock Expert Cube inspectors never claim Fused run_tile / template execution
    {
      const store = new Store("#scene=moe-cube&preset=stock&ab=before");
      const host = new SceneHost(null, store, SCENES.load);
      const mMod = (await host.mount("moe-cube", 0))!;
      const focExp = host.round.routing.sample.runs[0]!.expert;
      const lit = mMod.describeObject!("lit", focExp, store.s, host.metaCtx())!;
      const slot0 = mMod.describeObject!("slots", 0, store.s, host.metaCtx())!;
      const reg1 = mMod.describeObject!("regs", 1, store.s, host.metaCtx())!;
      const reg2 = mMod.describeObject!("regs", 2, store.s, host.metaCtx())!;
      const tile12 = mMod.describeObject!("tiles", 12, store.s, host.metaCtx())!;
      const micro0 = mMod.describeObject!("micro", 0, store.s, host.metaCtx())!;
      const cap0 = mMod.describeObject!("caps", 0, store.s, host.metaCtx())!;
      const objs = mMod.objects!(store.s, host.metaCtx());

      expect(lit.title).toContain("Stock SwitchMLP");
      expect(lit.rows.find(([k]) => k === "Execution")![1]).toContain("_route + switch_mlp");
      expect(lit.rows.find(([k]) => k === "Passes (V≤4)")).toBeUndefined();
      expect(lit.note).not.toContain("Template never pads");
      expect(slot0.rows.find(([k]) => k === "Execution")![1]).toContain("Stock MLX QuantizedSwitchLinear → mx.gather_qmm");
      expect(reg1.title).toContain("Stock MLX weight gather (no shared d[VPT])");
      expect(reg2.title).toContain("Stock route 0 activation slice (SwitchMLP)");
      expect(reg2.rows.find(([k]) => k === "Template")).toBeUndefined();
      expect(tile12.title).toContain("(illustrative)");
      expect(tile12.rows.find(([k]) => k === "Execution")![1]).toContain("mx.gather_qmm");
      expect(micro0.rows.find(([k]) => k === "Layout")![1]).toContain("mx.gather_qmm");
      expect(micro0.rows.find(([k]) => k === "Layout")![1]).not.toContain("quantized_matmul");
      expect(cap0.rows.find(([k]) => k === "Layout")![1]).toContain("mx.gather_qmm, not custom SSTEP");
      expect(objs.some((o) => o.label.includes("Stock Route #0"))).toBe(true);
      store.dispose();
    }

    // 3. R15-03: Escaped template args survive HTML5 parsing across all 81 Fused configs + sanitizeInspectorInlineHtml unit check
    expect(sanitizeInspectorInlineHtml("Lead <b>ok</b> run_tile<V≤4> and v < V")).toBe(
      "Lead <b>ok</b> run_tile&lt;V≤4&gt; and v &lt; V",
    );
    expect(decomposePasses(5)).toEqual([4, 1]);
    let fusedConfigs = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          const rm = buildRoundModel({ ...p.config, R }, pid, after);
          if (rm.effectiveTier !== "fused") continue;
          fusedConfigs++;
          const store = new Store(`#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const host = new SceneHost(null, store, SCENES.load);
          const mMod = (await host.mount("moe-cube", 0))!;
          const run = host.round.routing.sample.runs.find((r) => r.count > 1) ?? host.round.routing.sample.runs[0]!;
          const slotInfo = mMod.describeObject!("slots", run.first, store.s, host.metaCtx())!;
          const reg1 = mMod.describeObject!("regs", 1, store.s, host.metaCtx())!;
          const rawSlotRole = slotInfo.rows.find(([k]) => k === "Role")![1];
          // Check raw HTML5 parsing directly AND full HUD markup through WHATWG parse5
          expect(parseHtml5VisibleText(rawSlotRole)).toContain("run_tile<V≤4>");
          expect(parseHtml5VisibleText(rawSlotRole)).toContain(`run_tile<V=${Math.min(4, run.count)}>`);
          const visSlot = parseHtml5VisibleText(buildInspectorMarkup(slotInfo, false));
          const visReg1 = parseHtml5VisibleText(buildInspectorMarkup(reg1, false));
          expect(visSlot).toContain("run_tile<V≤4>");
          expect(visReg1).toContain("run_tile<V≤4>");
          expect(visReg1).toContain("v < V");
          store.dispose();
        }
      }
    }
    expect(fusedConfigs).toBe(81);

    // 4. R15-04: Headless fallback up_proj vs down_proj parity across ALL 196 configs + 3D equivalence
    let fallbackPhaseCount = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          fallbackPhaseCount++;
          const store = new Store(`#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const host = new SceneHost(null, store, SCENES.load);
          const mMod = (await host.mount("moe-cube", 0))!;
          const v3 = host.plan.visits.find((v) => v.layer === 3)!;
          const fExp = host.round.routing.sample.runs[0]!.expert;

          host.seek((v3.tRoute + v3.tUpGate) / 2);
          expect(moeProjectionAt(host.plan, host.t)).toBe("up");
          expect(mMod.equation!(host.t, store.s, host.metaCtx())!.label).toMatch(/^up_proj/);
          expect(host.describeField("lit", fExp)!.title).toMatch(/^up_proj/);
          expect(host.describeField("lit", fExp)!.rows.find(([k]) => k === "Distinct / Logical" || k === "Distinct expert")).toBeDefined();
          expect(mMod.objects!(store.s, host.metaCtx())[0]!.label).toContain("(up_proj)");
          if (host.round.effectiveTier !== "stock") {
            expect(host.describeField("slots", 0)!.rows.find(([k]) => k === "Grid")![1]).toContain("(1, 144,");
          }

          host.seek((v3.tSwiglu + v3.tDown) / 2);
          expect(moeProjectionAt(host.plan, host.t)).toBe("down");
          expect(mMod.equation!(host.t, store.s, host.metaCtx())!.label).toMatch(/^down_proj/);
          const downLit = host.describeField("lit", fExp)!;
          const downSlot = host.describeField("slots", 0)!;
          expect(downLit.title).toMatch(/^down_proj/);
          expect(mMod.objects!(store.s, host.metaCtx())[0]!.label).toContain("(down_proj)");
          if (host.round.effectiveTier !== "stock") {
            expect(downSlot.rows.find(([k]) => k === "Grid")![1]).toContain("(1, 288,");
          }
          // Byte count flips from up (N=1152,K=2304) to down (N=2304,K=1152) on non-square geometry checks: ensure plate0 updates too
          expect(host.describeField("plates", 0)!.rows.find(([k]) => k === "Shape")![1]).toBe("[2,304 × 1,152]");
          store.dispose();
        }
      }
    }
    expect(fallbackPhaseCount).toBe(196);

    // Direct 3D vs fallback equality check at down_proj
    for (const after of [false, true]) {
      const sFb = new Store(`#scene=moe-cube&preset=turbo-v3&ab=${after ? "after" : "before"}&R=8`);
      const hFb = new SceneHost(null, sFb, SCENES.load);
      await hFb.mount("moe-cube", 0);
      const v3Fb = hFb.plan.visits.find((v) => v.layer === 3)!;
      const tDown = (v3Fb.tSwiglu + v3Fb.tDown) / 2;
      hFb.seek(tDown);
      const fbExp = hFb.round.routing.sample.runs[0]!.expert;

      const m3d = moeCube();
      const f3d: BoxField[] = [];
      const b3d: LineBatch[] = [];
      m3d.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels() as unknown as SceneCtx["labels"],
        store: sFb,
        field: (o) => {
          const bf = new BoxField(o);
          f3d.push(bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          b3d.push(b);
          return b;
        },
        tele: () => hFb.tele,
        plan: () => hFb.plan,
        round: () => hFb.round,
        opt: (k) => sFb.opt("moe-cube", k, ""),
        t: () => tDown,
      } as SceneCtx);
      m3d.sync(sFb.s, null);
      m3d.frame(0.016, tDown, sFb.s);
      expect(m3d.describeObject!("lit", fbExp, sFb.s, hFb.metaCtx())).toEqual(hFb.describeField("lit", fbExp));
      expect(m3d.describeObject!("slots", 0, sFb.s, hFb.metaCtx())).toEqual(hFb.describeField("slots", 0));
      m3d.dispose?.();
      f3d.forEach((f) => f.dispose());
      b3d.forEach((b) => b.dispose());
      sFb.dispose();
    }

    // 5. R15-05: Settled BoxField opacity + active R=8 control + LineBatch draft->spine check + Fused R=1 Stage B Attn
    const inspectPipelineLines = async (after: boolean, R: number) => {
      const store = new Store(`#scene=pipeline&preset=turbo-v3&ab=${after ? "after" : "before"}&R=${R}`);
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      const pMod = pipelineScene();
      const fields = new Map<string, BoxField>();
      const batches: LineBatch[] = [];
      let curT = host.plan.visits[3]!.tRoute;
      pMod.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels() as unknown as SceneCtx["labels"],
        store,
        field: (o) => {
          const bf = new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          batches.push(b);
          return b;
        },
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k) => store.opt("pipeline", k, ""),
        t: () => curT,
      } as SceneCtx);
      pMod.sync(store.s, null);
      const dField = fields.get("draft")!;
      const mField = fields.get("mask")!;
      const activeArcsAt = (tSample: number) => {
        curT = tSample;
        pMod.frame(0.016, tSample, store.s);
        dField.snapAll();
        dField.update(0.016);
        mField.snapAll();
        mField.update(0.016);
        const lb = batches[0]!;
        const count = lb.obj.geometry.drawRange.count / 2;
        const posArr = (lb.obj.geometry.getAttribute("position") as THREE.BufferAttribute).array as Float32Array;
        const colArr = (lb.obj.geometry.getAttribute("color") as THREE.BufferAttribute).array as Float32Array;
        let matches = 0;
        for (let i = 0; i < count; i++) {
          const ax = posArr[i * 6]!;
          const ay = posArr[i * 6 + 1]!;
          const alpha = colArr[i * 8 + 3]!;
          if (Math.abs(ax - -8.7) < 0.08 && Math.abs(ay) < 0.08 && alpha >= 0.8) matches++;
        }
        return matches;
      };
      const matchesVisit3 = activeArcsAt(host.plan.visits[3]!.tRoute);
      const matchesVerify = activeArcsAt(host.plan.total - 0.1);
      const draft0 = dField.visibleAlpha(0);
      const draft7 = dField.visibleAlpha(7);
      const mask0 = mField.visibleAlpha(0);
      pMod.dispose?.();
      fields.forEach((f) => f.dispose());
      batches.forEach((b) => b.dispose());
      store.dispose();
      return { matchesVisit3, matchesVerify, draft0, draft7, mask0 };
    };

    const posR8 = await inspectPipelineLines(true, 8);
    expect(posR8.draft7).toBe(1);
    expect(posR8.mask0).toBe(1);
    expect(posR8.matchesVisit3).toBeGreaterThanOrEqual(1);

    for (const after of [false, true]) {
      const negR1 = await inspectPipelineLines(after, 1);
      expect(negR1.draft0).toBeGreaterThan(0);
      expect(negR1.draft0).toBeLessThan(0.2);
      expect(negR1.draft7).toBe(0);
      expect(negR1.mask0).toBe(0);
      expect(negR1.matchesVisit3).toBe(0);
      expect(negR1.matchesVerify).toBe(0);
    }

    {
      const fR1Store = new Store("#scene=pipeline&preset=turbo-v3&ab=before&R=1");
      const fR1Host = new SceneHost(null, fR1Store, SCENES.load);
      await fR1Host.mount("pipeline", 0);
      fR1Host.seek(fR1Host.plan.visits[0]!.t0 + 0.001);
      const fAttnSrc = fR1Host.describeField("gpu", 3)!.rows.find(([k]) => k === "Source buffer")![1];
      expect(fAttnSrc).toContain("single-row R=1 control");
      expect(fAttnSrc).not.toContain("illustrated tree retention");
      fR1Store.dispose();
    }

    // 6. R15-06: Inactive shortlist labels + Pipeline objects() + SHORTLIST_MAX_EXTRA_BYTES qualification
    expect(SHORTLIST_MAX_EXTRA_ROWS).toBe(2048);
    expect(SHORTLIST_MAX_EXTRA_BYTES).toBe(5_308_416);
    {
      const fVocStore = new Store("#scene=vocab&preset=turbo-v3&ab=before&R=8&sl=49152");
      const fVocHost = new SceneHost(null, fVocStore, SCENES.load);
      const vMod = (await fVocHost.mount("vocab", 0))!;
      expect(fVocHost.describeField("chunks", 0)!.title).toContain("(full vocab)");
      expect(fVocHost.describeField("chunks", 0)!.title).not.toContain("freq rank");
      expect(vMod.objects!(fVocStore.s, fVocHost.metaCtx())[0]!.label).toBe("lm_head chunk 0 (full vocab)");
      expect(fVocHost.describeField("blocks", 0)!.rows.find(([k]) => k === "Rows")![1]).toContain("201,024 full Q8");
      fVocStore.dispose();
    }
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          const store = new Store(`#scene=pipeline&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const host = new SceneHost(null, store, SCENES.load);
          const pMod = (await host.mount("pipeline", 0))!;
          if (!host.round.draftHead.shortlistActive) {
            expect(pMod.objects!(store.s, host.metaCtx()).some((o) => o.label.toLowerCase().includes("shortlist"))).toBe(false);
          }
          store.dispose();
        }
      }
    }
    {
      const tStore = new Store("#scene=pipeline&preset=turbo-v3&ab=after&R=8&sl=65536");
      const tHost = new SceneHost(null, tStore, SCENES.load);
      await tHost.mount("pipeline", 0);
      expect(tHost.tele.cells.find((c) => c.key === "bytes")!.note).toContain("5.31 MB");
      tHost.seek(0);
      expect(tHost.describeField("draft", 6)!.rows.find(([k]) => k === "Bytes / round")![1]).toContain("base (+0..2,048 OOV ≤ +5.31 MB)");
      expect(tHost.describeField("packets", 0)!.rows.find(([k]) => k === "Bytes / round")![1]).toContain("base rows; +0..2,048 OOV ≤ +5.31 MB");
      tStore.set({ scene: "vocab" });
      const vMod = (await tHost.mount("vocab", 0))!;
      expect(tHost.describeField("blocks", 0)!.rows.find(([k]) => k === "Draft head read")![1]).toContain("base (65,536 rows; +0..2,048 OOV ≤ +5.31 MB)");
      expect(vMod.caption(tStore.s, tHost.metaCtx())).toContain("5.31 MB OOV");
      tStore.dispose();
    }
  });

  it("enforces Wave 23 scientific truth: Pipeline vs Cube tier parity, full-head draft wording, parse5 HTML5 sweep, full-field 3D/fallback parity across 196 configs, and Turbo R=1 default mask (R16-01..05)", async () => {
    const stubLabels = (captured?: string[]) => ({
      add(o?: { html?: string }) {
        const idx = captured ? captured.length : -1;
        if (captured) captured.push(o?.html ?? "");
        return {
          el: { classList: { toggle() {} } },
          setHtml(html: string) {
            if (captured && idx >= 0) captured[idx] = html;
          },
          setAt() {},
          show() {},
        };
      },
      setGeoZones() {},
      allowGeoOverlap() {},
    });

    // 1. R16-01: Stock Pipeline Stage A/B vs Expert Cube terminology + Fused/Turbo run_tile parity + M4 Pro attribution
    expect(MOE_EXEC_TIER_META.stock.reusesDequant).toBe(false);
    expect(MOE_EXEC_TIER_META.fused.reusesDequant).toBe(true);
    expect(MOE_EXEC_TIER_META.turbo.reusesDequant).toBe(true);
    {
      const sStore = new Store("#scene=pipeline&preset=stock&ab=before");
      const sHost = new SceneHost(null, sStore, SCENES.load);
      await sHost.mount("pipeline", 0);
      const v0 = sHost.plan.visits[0]!;
      sHost.seek(v0.tRoute + 0.01);
      const stA = sHost.describeField("gpu", 1)!;
      const stBUp = sHost.describeField("gpu", 3)!;
      expect(stA.title).toContain("Stock weight fetch");
      expect(stA.rows.find(([k]) => k === "Kernel rule")![1]).toContain("mx.gather_qmm");
      expect(stA.rows.find(([k]) => k === "Kernel rule")![1]).not.toContain("reuse across co-routed x");
      expect(stA.rows.find(([k]) => k === "Reuse")![1]).toContain("mx.gather_qmm");
      expect(stA.actions![0]!.label).toBe(MOE_EXEC_TIER_META.stock.cubeActionLabel);
      expect(stBUp.rows.find(([k]) => k === "Grid")![1]).toContain("mx.gather_qmm");
      expect(stBUp.rows.find(([k]) => k === "Inputs")![1]).not.toContain("Decoded d[VPT]");
      expect(stBUp.actions![0]!.label).toBe(MOE_EXEC_TIER_META.stock.cubeActionLabel);
      sHost.seek(v0.tSwiglu + 0.01);
      const stBDn = sHost.describeField("gpu", 3)!;
      expect(stBDn.rows.find(([k]) => k === "Grid")![1]).toContain("mx.gather_qmm");
      expect(stBDn.rows.find(([k]) => k === "Loop")![1]).toContain("mx.gather_qmm");

      sStore.set({ scene: "moe-cube" });
      await sHost.mount("moe-cube", 0);
      const mc = moeCube();
      const mLabels: string[] = [];
      const mFields: BoxField[] = [];
      const mBatches: LineBatch[] = [];
      mc.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels(mLabels) as unknown as SceneCtx["labels"],
        store: sStore,
        field: (o) => {
          const bf = new BoxField(o);
          mFields.push(bf);
          return bf;
        },
        lines: (cap) => {
          const b = new LineBatch(cap);
          mBatches.push(b);
          return b;
        },
        tele: () => sHost.tele,
        plan: () => sHost.plan,
        round: () => sHost.round,
        opt: (k) => sStore.opt("moe-cube", k, ""),
        t: () => sHost.t,
      } as SceneCtx);
      mc.sync(sStore.s, null);
      expect(mLabels.join(" | ")).not.toContain("(2 SGs)");
      expect(mLabels.join(" | ")).toContain("mx.gather_qmm");
      const slot0 = sHost.describeField("slots", 0)!;
      expect(slot0.rows.find(([k]) => k === "Execution")![1]).toContain("mx.gather_qmm");
      expect(slot0.rows.find(([k]) => k === "Ref micro-cost")![1]).toContain("M4 Pro");
      expect(slot0.rows.find(([k]) => k === "Ref micro-cost")![1]).toContain("inkling_kernels.py:242–244");
      mc.dispose?.();
      mFields.forEach((f) => f.dispose());
      mBatches.forEach((b) => b.dispose());
      sStore.dispose();
    }

    // 2. R16-02: Zero shortlist terminology on all 120 active-drafter inactive-shortlist configs (Stage A, Scales, Stage B, Packets)
    let inactiveShortlistCount = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          const store = new Store(`#scene=pipeline&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const host = new SceneHost(null, store, SCENES.load);
          await host.mount("pipeline", 0);
          host.seek(0);
          const rm = host.round;
          if (rm.draft.drafterInvoked && !rm.draftHead.shortlistActive) {
            inactiveShortlistCount++;
            const a1 = host.describeField("gpu", 1)!;
            const a2 = host.describeField("gpu", 2)!;
            const b3 = host.describeField("gpu", 3)!;
            const p0 = host.describeField("packets", 0)!;
            for (const info of [a1, a2, b3, p0]) {
              const allText = `${info.title} | ${info.rows.map(([k, v]) => `${k}:${v}`).join(" | ")} | ${info.eq ?? ""}`;
              expect(allText).not.toContain("raw shortlist logits");
              expect(allText).not.toContain("W<sub>sl</sub>");
              expect(info.rows.some(([k]) => k === "Shortlist head")).toBe(false);
            }
            expect(a1.eq).toContain("W<sub>head</sub><sup>T</sup>)[:200,058]");
            expect(a1.rows.some(([k]) => k === "Draft head")).toBe(true);
            expect(p0.rows.some(([k]) => k === "Draft head")).toBe(true);
          }
          store.dispose();
        }
      }
    }
    expect(inactiveShortlistCount).toBe(120);

    // Positive check: active shortlist retains W_sl & shortlist logits
    {
      const activeSlStore = new Store("#scene=pipeline&preset=turbo-v3&ab=after&R=8&sl=65536");
      const activeSlHost = new SceneHost(null, activeSlStore, SCENES.load);
      await activeSlHost.mount("pipeline", 0);
      activeSlHost.seek(0);
      const g1 = activeSlHost.describeField("gpu", 1)!;
      expect(g1.eq).toContain("W<sub>sl</sub>");
      expect(g1.rows.find(([k]) => k === "Selector depth")![1]).toContain("raw shortlist logits L");
      expect(g1.rows.some(([k]) => k === "Shortlist head")).toBe(true);
      activeSlStore.dispose();
    }

    // 3. R16-03 & R16-05: True parse5 HTML5 parsing + 196-config 4-timestamp (up 25%/75%, down 25%/75%) ALL-8-field 3D vs fallback parity + URL pin=micro:0
    let parityConfigs = 0;
    let totalFieldComparisons = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          parityConfigs++;
          const store = new Store(`#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const hFb = new SceneHost(null, store, SCENES.load);
          await hFb.mount("moe-cube", 0);
          const m3d = moeCube();
          const fields3d = new Map<string, BoxField>();
          const batches3d: LineBatch[] = [];
          m3d.build({
            engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
            root: new THREE.Group(),
            labels: stubLabels() as unknown as SceneCtx["labels"],
            store,
            field: (o) => {
              const bf = new BoxField(o);
              fields3d.set(o.name, bf);
              return bf;
            },
            lines: (cap) => {
              const b = new LineBatch(cap);
              batches3d.push(b);
              return b;
            },
            tele: () => hFb.tele,
            plan: () => hFb.plan,
            round: () => hFb.round,
            opt: (k) => store.opt("moe-cube", k, ""),
            t: () => hFb.t,
          } as SceneCtx);
          m3d.sync(store.s, null);

          const v3 = hFb.plan.visits.find((v) => v.layer === 3)!;
          const up25 = v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.25;
          const up75 = v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.75;
          const dn25 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.25;
          const dn75 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.75;
          const fExp = hFb.round.routing.sample.runs[0]!.expert;

          let upTile25 = "";
          let upTile75 = "";
          let dnTile25 = "";
          let dnTile75 = "";
          for (const [tag, tSample] of [
            ["up25", up25],
            ["up75", up75],
            ["dn25", dn25],
            ["dn75", dn75],
          ] as const) {
            hFb.seek(tSample);
            m3d.frame(0.016, tSample, store.s);
            for (const [fName, idx] of [
              ["lit", fExp],
              ["plates", 0],
              ["slots", 0],
              ["regs", 1],
              ["tokens", 0],
              ["tiles", 12],
              ["micro", 0],
              ["caps", 0],
            ] as const) {
              const fbInfo = hFb.describeField(fName, idx);
              const meshInfo = fields3d.get(fName)!.describe!(idx);
              expect(fbInfo, `${pid}/${after}/${R}/${tag}/${fName}`).toEqual(meshInfo);
              totalFieldComparisons++;
              if (fName === "micro") {
                if (tag === "up25") upTile25 = fbInfo!.title;
                if (tag === "up75") upTile75 = fbInfo!.title;
                if (tag === "dn25") dnTile25 = fbInfo!.title;
                if (tag === "dn75") dnTile75 = fbInfo!.title;
              }
            }
          }
          expect(upTile25).not.toBe(upTile75);
          expect(dnTile25).not.toBe(dnTile75);
          expect(moeTileStateAt(hFb.plan, dn75, layerFormat(3, hFb.round.cfg)).phase).toBe("down");

          // parse5 check on every Fused leader slot across all 81 Fused configs + Stock slots:0
          if (hFb.round.effectiveTier === "fused") {
            for (const run of hFb.round.routing.sample.runs) {
              const slotHtml = buildInspectorMarkup(hFb.describeField("slots", run.first)!, false);
              const txt = parseHtml5VisibleText(slotHtml);
              expect(txt).toContain("run_tile<V≤4>");
              expect(txt).toContain(`run_tile<V=${Math.min(4, run.count)}>`);
              for (const vPass of decomposePasses(run.count)) {
                expect(txt).toContain(`run_tile<V=${vPass}>`);
              }
            }
          } else if (hFb.round.effectiveTier === "turbo") {
            expect(parseHtml5VisibleText(buildInspectorMarkup(hFb.describeField("slots", 0)!, false))).toContain("u < count[0]");
          }

          m3d.dispose?.();
          fields3d.forEach((f) => f.dispose());
          batches3d.forEach((b) => b.dispose());
          store.dispose();
        }
      }
    }
    expect(parityConfigs).toBe(196);
    expect(totalFieldComparisons).toBe(196 * 4 * 8);

    // Saved URL pin=micro:0 at tDown75 parity between fallback SceneHost and 3D moeCube
    {
      const probeStore = new Store("#scene=moe-cube&preset=turbo-v3&ab=before&R=8");
      const probeHost = new SceneHost(null, probeStore, SCENES.load);
      await probeHost.mount("moe-cube", 0);
      const v3 = probeHost.plan.visits.find((v) => v.layer === 3)!;
      const tDown75 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.75;
      probeStore.dispose();

      const urlStore = new Store(`#scene=moe-cube&preset=turbo-v3&ab=before&R=8&t=${tDown75.toFixed(5)}&pin=micro:0`);
      const urlHost = new SceneHost(null, urlStore, SCENES.load);
      await urlHost.mount("moe-cube", 0);
      const pinFb = urlHost.describeField("micro", 0)!;
      expect(pinFb.title).toContain(`Tile Y = ${moeTileStateAt(urlHost.plan, urlHost.t, layerFormat(3, urlHost.round.cfg)).tileY}`);
      expect(pinFb.title).not.toContain("Tile Y = 12 ");
      urlStore.dispose();
    }

    // 4. R16-04: Turbo R=1 & dcut=off mask:0 default all-ones mask vs Fused R=1 unallocated mask
    {
      const tR1Store = new Store("#scene=pipeline&preset=turbo-v3&ab=after&R=1");
      const tR1Host = new SceneHost(null, tR1Store, SCENES.load);
      await tR1Host.mount("pipeline", 0);
      const tMask0 = tR1Host.describeField("mask", 0)!;
      expect(tMask0.rows.find(([k]) => k === "Decision")![1]).toContain("preallocated all-ones default mask");
      expect(tMask0.rows.find(([k]) => k === "Decision")![1]).not.toContain("GPU row_mask allocated");

      const tOffStore = new Store("#scene=pipeline&preset=turbo-v3&ab=after&R=8&dcut=off");
      const tOffHost = new SceneHost(null, tOffStore, SCENES.load);
      await tOffHost.mount("pipeline", 0);
      expect(tOffHost.describeField("mask", 0)!.rows.find(([k]) => k === "Sync")![1]).toContain("preallocated all-ones default mask");

      const fR1Store = new Store("#scene=pipeline&preset=turbo-v3&ab=before&R=1");
      const fR1Host = new SceneHost(null, fR1Store, SCENES.load);
      await fR1Host.mount("pipeline", 0);
      expect(fR1Host.describeField("mask", 0)!.rows.find(([k]) => k === "Decision")![1]).toContain("no draft tree or GPU row_mask allocated");

      tR1Store.dispose();
      tOffStore.dispose();
      fR1Store.dispose();
    }
  });

  it("enforces Wave 24 scientific truth, UX state integrity, and chunk isolation (R17-01..06)", async () => {
    const stubLabels = (captured?: string[]) => ({
      add(o?: { html?: string }) {
        const idx = captured ? captured.length : -1;
        if (captured) captured.push(o?.html ?? "");
        return {
          el: { classList: { toggle() {} } },
          setHtml(html: string) {
            if (captured && idx >= 0) captured[idx] = html;
          },
          setAt() {},
          show() {},
        };
      },
      setGeoZones() {},
      allowGeoOverlap() {},
    });

    // 1. R17-01: Down intermediate rows use order.length (up to 128) across all pruned configs & 3D tokens field has 128 slots
    let prunedConfigsChecked = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          for (const dcut of ["0.20", "0.25"] as const) {
            const store = new Store(`#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}&dcut=${dcut}`);
            const hFb = new SceneHost(null, store, SCENES.load);
            await hFb.mount("moe-cube", 0);
            const rm = hFb.round;
            if (!rm.gpuRowSkip || rm.execRows >= rm.activeWidth) {
              store.dispose();
              continue;
            }
            prunedConfigsChecked++;
            const v3 = hFb.plan.visits.find((v) => v.layer === 3)!;
            const up25 = v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.25;
            const dn25 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.25;

            hFb.seek(up25);
            expect(hFb.describeField("tokens", R - 1)!.title).toContain(`Activation row ${R - 1}`);
            expect(hFb.describeField("tokens", R)).toBeNull();

            const order = rm.routing.sample.sorted;
            expect(order.length).toBe(rm.execRows * 8);
            hFb.seek(dn25);
            for (let i = 0; i < order.length; i++) {
              const info = hFb.describeField("tokens", i)!;
              const rt = order[i]!;
              expect(info, `${pid}/${after}/${R}/${dcut}/tokens:${i}`).not.toBeNull();
              expect(info.title).toContain(`(tok ${rt.row}·k${rt.rank} → #${rt.expert})`);
              expect(info.rows.find(([k]) => k === "Ordering")![1]).toContain(`Sorted slot ${i} of ${order.length}`);
            }
            expect(hFb.describeField("tokens", order.length)).toBeNull();
            store.dispose();
          }
        }
      }
    }
    expect(prunedConfigsChecked).toBeGreaterThanOrEqual(66);

    {
      const m3d = moeCube();
      const sStore = new Store("#scene=moe-cube&preset=stock&ab=before");
      const sHost = new SceneHost(null, sStore, SCENES.load);
      await sHost.mount("moe-cube", 0);
      const fields = new Map<string, BoxField>();
      const mLabels: string[] = [];
      m3d.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels(mLabels) as unknown as SceneCtx["labels"],
        store: sStore,
        field: (o) => {
          const bf = new BoxField(o);
          fields.set(o.name, bf);
          return bf;
        },
        lines: () => new LineBatch(700),
        tele: () => sHost.tele,
        plan: () => sHost.plan,
        round: () => sHost.round,
        opt: (k) => sStore.opt("moe-cube", k, ""),
        t: () => sHost.t,
      } as SceneCtx);
      m3d.sync(sStore.s, null);
      expect(fields.get("tokens")!.n).toBe(128);
      const v3 = sHost.plan.visits.find((v) => v.layer === 3)!;
      sHost.seek(v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.5);
      m3d.frame(0.016, sHost.t, sStore.s);
      m3d.sync(sStore.s, null);
      expect(sHost.describeField("tokens", 1)!.rows.find(([k]) => k === "Ordering")![1]).toContain("Route slot 1 of 8 (original t=1)");

      // 2. R17-02: Complete Stock MLX cleanup in moeCube & pipeline
      const micro0 = sHost.describeField("micro", 0)!;
      expect(micro0.rows.find(([k]) => k === "Output row")![1]).not.toMatch(/\bSG\s*[01]\b/);
      expect(micro0.rows.find(([k]) => k === "K-block")![1]).not.toContain("slice ");
      const reg0 = sHost.describeField("regs", 0)!;
      expect(reg0.title).toContain("weight_scale_2");
      expect(reg0.eq).toContain("weight_scale_2");
      expect(reg0.eq).not.toContain("2688");
      expect(JSON.stringify(reg0.rows)).not.toContain("simd_sum");
      const reg1 = sHost.describeField("regs", 1)!;
      expect(reg1.title).toBe("Stock MLX weight gather (no shared d[VPT])");
      expect(reg1.rows.find(([k]) => k === "Per lane")).toBeUndefined();
      expect(reg1.rows.find(([k]) => k === "Execution")![1]).toContain("mx.gather_qmm(rhs_indices=indices) per projection");
      expect(mLabels.join(" | ")).toContain("weight_scale_2 FP32");
      expect(mLabels.join(" | ")).not.toContain("g<sub>e</sub>/2,688 FP32");
      const eqStock = m3d.equation!(sHost.t, sStore.s, sHost.metaCtx())!;
      expect(eqStock.html).toContain("weight_scale_2");
      expect(eqStock.html).not.toContain("2688");
      const objsStock = m3d.objects!(sStore.s, sHost.metaCtx());
      expect(objsStock.some((o) => o.field === "micro" && o.index === 0)).toBe(true);
      expect(objsStock.find((o) => o.field === "caps" && o.index === 0)!.label).toBe("Group Scale Cap (G0)");

      m3d.dispose?.();
      fields.forEach((f) => f.dispose());

      sStore.set({ scene: "pipeline" });
      const pMod = pipelineScene();
      const pHost = new SceneHost(null, sStore, SCENES.load);
      await pHost.mount("pipeline", 0);
      const pLabels: string[] = [];
      const pFields: BoxField[] = [];
      pMod.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels(pLabels) as unknown as SceneCtx["labels"],
        store: sStore,
        field: (o) => {
          const bf = new BoxField(o);
          pFields.push(bf);
          return bf;
        },
        lines: () => new LineBatch(400),
        tele: () => pHost.tele,
        plan: () => pHost.plan,
        round: () => pHost.round,
        opt: (k) => sStore.opt("pipeline", k, ""),
        t: () => pHost.t,
      } as SceneCtx);
      pMod.sync(sStore.s, null);
      const pv3 = pHost.plan.visits.find((v) => v.layer === 3)!;
      pHost.seek(pv3.tRoute + 0.005);
      pMod.frame(0.016, pHost.t, sStore.s);
      expect(pLabels.join(" | ")).toContain("Gather QMM");
      expect(pLabels.join(" | ")).not.toContain("Dequant <span class=\"n\">d[VPT]");
      expect(pLabels.join(" | ")).not.toContain("SIMD MAC");
      const pg1 = pHost.describeField("gpu", 1)!;
      expect(pg1.rows.find(([k]) => k === "Kernel rule")![1]).toContain("mx.gather_qmm(rhs_indices=indices) per projection");
      expect(pg1.eq).toContain("weight_scale_2");
      expect(pg1.eq).not.toContain("2688");
      const pg2 = pHost.describeField("gpu", 2)!;
      expect(pg2.rows.find(([k]) => k === "Application")![1]).toContain("mx.gather_qmm");
      expect(pg2.rows.find(([k]) => k === "Active layer")![1]).not.toContain("2,688");
      const pg3 = pHost.describeField("gpu", 3)!;
      expect(pg3.title).toContain("Gather QMM lane");
      expect(pg3.rows.find(([k]) => k === "Inputs")![1]).toContain("SwitchGLU → mx.gather_qmm(rhs_indices=indices)");
      const pk0 = pHost.describeField("packets", 0)!;
      const pk16 = pHost.describeField("packets", 16)!;
      expect(pk0.title).not.toContain("Dequant");
      expect(pk16.rows.find(([k]) => k === "Target")![1]).not.toContain("d[VPT]");
      const pObjs = pMod.objects!(sStore.s, pHost.metaCtx());
      expect(pObjs[0]!.label).toBe("Stage A · Stock weight fetch (MLX)");
      expect(pObjs[1]!.label).toBe("Stage B · Gather QMM lane #0");
      pMod.dispose?.();
      pFields.forEach((f) => f.dispose());
      sStore.dispose();
    }

    // 3. R17-03 & R17-04 & R17-05 (HUD stationary hover->click pin live refresh, 1px re-hover, Toy->Down jump, Hud.applyPinKey)
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=moe-cube&preset=turbo-v3&ab=before&R=8");
      const host = new SceneHost(null, store, SCENES.load);
      const hud = new Hud(root, store, host, null, SCENE_META);
      try {
        const mod = (await host.mount("moe-cube", 0))!;
        hud.setScene(mod);
        const v3 = host.plan.visits.find((v) => v.layer === 3)!;
        const fm3 = layerFormat(3, host.round.cfg);
        const t25 = v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.25;
        const t75 = v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.75;
        const dn25 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.25;
        const dn75 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.75;

        // Stationary hover -> click pin (WITHOUT pointer exit) -> live timeline refresh
        host.seek(t25);
        const hit25 = { ...host.describeField("micro", 0)!, field: "micro", index: 0 };
        hud.inspect(hit25, false);
        const insp = miniDoc.querySelector(".insp")!;
        expect(insp.classList.contains("pinned")).toBe(false);
        expect(parseHtml5VisibleText(insp.innerHTML)).toContain(`Tile Y = ${moeTileStateAt(host.plan, t25, fm3).tileY}`);

        hud.inspect(hit25, true);
        expect(insp.classList.contains("pinned")).toBe(true);
        host.seek(t75);
        hud.frame();
        expect(insp.classList.contains("pinned")).toBe(true);
        expect(parseHtml5VisibleText(insp.innerHTML)).toContain(`Tile Y = ${moeTileStateAt(host.plan, t75, fm3).tileY}`);

        // 1px mouse move still over pinned micro:0 keeps .pinned & live updates
        hud.inspect({ ...host.describeField("micro", 0)!, field: "micro", index: 0 }, false);
        expect(insp.classList.contains("pinned")).toBe(true);
        host.seek(dn25);
        hud.frame();
        expect(insp.classList.contains("pinned")).toBe(true);
        expect(parseHtml5VisibleText(insp.innerHTML)).toContain(`Tile Y = ${moeTileStateAt(host.plan, dn25, fm3).tileY}`);

        // Pure hover (unpinned) also live-updates on seek
        hud.inspect(null, true);
        hud.inspect({ ...host.describeField("micro", 0)!, field: "micro", index: 0 }, false);
        expect(insp.classList.contains("pinned")).toBe(false);
        host.seek(dn75);
        hud.frame();
        expect(parseHtml5VisibleText(insp.innerHTML)).toContain(`Tile Y = ${moeTileStateAt(host.plan, dn75, fm3).tileY}`);

        // R17-04: Toy -> Pipeline L14 pass 2 Down Stage B jump forces Full Cube & preserves down_proj
        store.setOpt("moe-cube", "scale", "toy");
        store.set({ scene: "pipeline" });
        const pMod = (await host.mount("pipeline", 0))!;
        hud.setScene(pMod);
        const l14p2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
        host.seek(l14p2.tSwiglu + (l14p2.tDown - l14p2.tSwiglu) * 0.5);
        host.describeField("gpu", 3)!.actions![0]!.onClick();
        expect(store.s.scene).toBe("moe-cube");
        expect(store.s.opts["moe-cube.scale"]).toBe("full");
        expect(store.s.opts["moe-cube.layer"]).toBe("14");
        expect(store.s.opts["moe-cube.pass"]).toBe("2");
        expect(store.s.playing).toBe(false);
        expect(store.s.tMs).toBeDefined();
        expect(moeProjectionAt(host.plan, store.s.tMs!)).toBe("down");
      } finally {
        hud.dispose();
        store.dispose();
      }
    });

    // R17-05: Real Store + Hud.applyPinKey cold URL restoration
    await withMiniDom(async (miniDoc, root) => {
      const probeStore = new Store("#scene=moe-cube&preset=turbo-v3&ab=before&R=8");
      const probeHost = new SceneHost(null, probeStore, SCENES.load);
      await probeHost.mount("moe-cube", 0);
      const v3 = probeHost.plan.visits.find((v) => v.layer === 3)!;
      const tDown75 = v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.75;
      probeStore.dispose();

      const urlStore = new Store(`#scene=moe-cube&preset=turbo-v3&ab=before&R=8&t=${tDown75.toFixed(5)}&pin=micro:0`);
      const urlHost = new SceneHost(null, urlStore, SCENES.load);
      const urlHud = new Hud(root, urlStore, urlHost, null, SCENE_META);
      try {
        const mod = (await urlHost.mount("moe-cube", 0))!;
        urlHud.setScene(mod);
        urlHud.applyPinKey(urlStore.s.pinKey);
        urlHud.frame();
        const insp = miniDoc.querySelector(".insp")!;
        const wantTileY = moeTileStateAt(urlHost.plan, urlHost.t, layerFormat(3, urlHost.round.cfg)).tileY;
        expect(insp.classList.contains("pinned")).toBe(true);
        expect(parseHtml5VisibleText(insp.innerHTML)).toContain(`Tile Y = ${wantTileY}`);
        expect(wantTileY).not.toBe(12);
      } finally {
        urlHud.dispose();
        urlStore.dispose();
      }
    });

    // R17-05: 196-config 3D/fallback parity for marks:0, tokens:3, tokens:8, micro:0 in objects(), plus Toy mode fields
    let extConfigs = 0;
    for (const pid of PRESET_ORDER) {
      const p = PRESETS[pid];
      const widths = p.drafter ? Array.from({ length: 16 }, (_, i) => i + 1) : [1];
      for (const after of [false, true]) {
        for (const R of widths) {
          extConfigs++;
          const store = new Store(`#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&R=${R}`);
          const hFb = new SceneHost(null, store, SCENES.load);
          const mFb = (await hFb.mount("moe-cube", 0))!;
          expect(mFb.objects!(store.s, hFb.metaCtx()).some((o) => o.field === "micro" && o.index === 0)).toBe(true);

          const m3d = moeCube();
          const fields3d = new Map<string, BoxField>();
          m3d.build({
            engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
            root: new THREE.Group(),
            labels: stubLabels() as unknown as SceneCtx["labels"],
            store,
            field: (o) => {
              const bf = new BoxField(o);
              fields3d.set(o.name, bf);
              return bf;
            },
            lines: () => new LineBatch(700),
            tele: () => hFb.tele,
            plan: () => hFb.plan,
            round: () => hFb.round,
            opt: (k) => store.opt("moe-cube", k, ""),
            t: () => hFb.t,
          } as SceneCtx);
          m3d.sync(store.s, null);

          const v3 = hFb.plan.visits.find((v) => v.layer === 3)!;
          for (const tSample of [v3.tRoute + (v3.tUpGate - v3.tRoute) * 0.25, v3.tSwiglu + (v3.tDown - v3.tSwiglu) * 0.75]) {
            hFb.seek(tSample);
            m3d.frame(0.016, tSample, store.s);
            for (const [fName, idx] of [
              ["marks", 0],
              ["tokens", 3],
              ["tokens", 8],
            ] as const) {
              const fbInfo = hFb.describeField(fName, idx);
              const meshInfo = fields3d.get(fName)!.describe!(idx);
              expect(fbInfo, `${pid}/${after}/${R}/${fName}:${idx}`).toEqual(meshInfo);
              if (fName === "tokens" && idx === 8 && tSample > v3.tSwiglu && R >= 2) {
                expect(fbInfo, `${pid}/${after}/${R}/down/tokens:8`).not.toBeNull();
              }
            }
          }

          store.setOpt("moe-cube", "scale", "toy");
          m3d.sync(store.s, null);
          hFb.seek((v3.tAttn + v3.t1) * 0.5);
          m3d.frame(0.016, hFb.t, store.s);
          for (const [fName, idx] of [
            ["toyW", 1],
            ["toyS", 0],
            ["toyD", 1],
            ["toyX", 3],
            ["toyY", 0],
          ] as const) {
            expect(hFb.describeField(fName, idx)).toEqual(fields3d.get(fName)!.describe!(idx));
          }

          m3d.dispose?.();
          fields3d.forEach((f) => f.dispose());
          store.dispose();
        }
      }
    }
    expect(extConfigs).toBe(196);

    // 4. R17-06: Vite bundle keeps all 7 scene modules out of entry chunk and splits moeCube separately
    const buildResult = await viteBuild({
      configFile: path.resolve(__dirname, "../../vite.config.ts"),
      root: path.resolve(__dirname, "../.."),
      logLevel: "silent",
      build: { write: false },
    });
    const rollOut = Array.isArray(buildResult) ? buildResult[0]! : (buildResult as { output: unknown[] });
    const chunks = (rollOut as { output: { type: string; isEntry?: boolean; code?: string; moduleIds?: string[]; fileName: string }[] }).output.filter(
      (o) => o.type === "chunk",
    );
    const entry = chunks.find((c) => c.isEntry)!;
    expect(entry).toBeDefined();
    expect(Buffer.byteLength(entry.code!, "utf8")).toBeLessThan(150_000);
    for (const sceneFile of [
      "/scenes/moeCube.ts",
      "/scenes/pipeline.ts",
      "/scenes/scratch.ts",
      "/scenes/attnPack.ts",
      "/scenes/packedAttn.ts",
      "/scenes/vocab.ts",
      "/scenes/quantCeiling.ts",
    ]) {
      expect(entry.moduleIds!.some((id) => id.endsWith(sceneFile)), `entry must not bundle ${sceneFile}`).toBe(false);
    }
    const moeChunk = chunks.find((c) => !c.isEntry && c.moduleIds!.some((id) => id.endsWith("/scenes/moeCube.ts")));
    expect(moeChunk).toBeDefined();
  });

  it("enforces Wave 25 route preservation, lossless URL precision, window endpoints, Stock Toy scale parity, and keyboard row selection (R18-01..05)", async () => {
    const stubLabels = (captured?: string[]) => ({
      add(o?: { html?: string }) {
        const idx = captured ? captured.length : -1;
        if (captured) captured.push(o?.html ?? "");
        return {
          el: { classList: { toggle() {} } },
          setHtml(html: string) {
            if (captured && idx >= 0) captured[idx] = html;
          },
          setAt() {},
          show() {},
        };
      },
      setGeoZones() {},
      allowGeoOverlap() {},
    });

    // 1. R18-01: Retained token routes, sorted routes, runs, unique & passes match independently filtered dcut=off sample across all 486 pruned configs
    const drafterPresets = PRESET_ORDER.filter((id) => PRESETS[id].drafter);
    const workloadIds = Object.keys(WORKLOADS) as WorkloadId[];
    let prunedVerified = 0;
    for (const pid of drafterPresets) {
      for (const wl of workloadIds) {
        for (let R = 1; R <= 16; R++) {
          const baseCfg = { ...PRESETS[pid].config, R, workload: wl, dcut: "off" as const };
          const offRm = buildRoundModel(baseCfg, pid, true);
          for (const dcut of ["0.20", "0.25"] as const) {
            const cutRm = buildRoundModel({ ...baseCfg, dcut }, pid, true);
            if (!cutRm.gpuRowSkip || cutRm.execRows >= cutRm.activeWidth) continue;
            prunedVerified++;
            const expectedRoutes = offRm.routing.sample.routes.filter((rt) => cutRm.execRowMask[rt.row]);
            expect(cutRm.routing.sample.routes).toEqual(expectedRoutes);

            const expectedSorted = [...expectedRoutes].sort((a, b) => a.expert - b.expert || a.idx - b.idx);
            expect(cutRm.routing.sample.sorted).toEqual(expectedSorted);

            const expRuns: { expert: number; first: number; count: number }[] = [];
            expectedSorted.forEach((rt, idx) => {
              const last = expRuns[expRuns.length - 1];
              if (last && last.expert === rt.expert) last.count++;
              else expRuns.push({ expert: rt.expert, first: idx, count: 1 });
            });
            expect(cutRm.routing.sample.runs).toEqual(expRuns);
            expect(cutRm.routing.sample.unique).toBe(expRuns.length);
            const expPasses = expRuns.reduce((sum, run) => sum + decomposePasses(run.count).length, 0);
            expect(cutRm.routing.totalPasses).toBe(expPasses);
          }
        }
      }
    }
    expect(prunedVerified).toBe(486);

    // 2. R18-02: Zero tile/output-row drift across all 1,536 (8 presets × 2 kernel states × 48 visits × 2 projections) Pipeline->Cube URL round-trips
    let navCount = 0;
    for (const pid of PRESET_ORDER) {
      for (const after of [false, true]) {
        const store = new Store(`#scene=pipeline&preset=${pid}&ab=${after ? "after" : "before"}`);
        const host = new SceneHost(null, store, SCENES.load);
        await host.mount("pipeline", 0);
        const visits = host.plan.visits;
        for (const v of visits) {
          for (const [projTag, tProbe] of [
            ["up", (v.tRoute + v.tUpGate) * 0.5],
            ["down", (v.tSwiglu + v.tDown) * 0.5],
          ] as const) {
            navCount++;
            store.set({ scene: "pipeline", playing: false, opts: { "moe-cube.scale": "toy" } });
            await host.mount("pipeline", 0);
            host.seek(tProbe);
            const gpu3 = host.describeField("gpu", 3)!;
            gpu3.actions![0]!.onClick();
            expect(store.s.scene).toBe("moe-cube");
            expect(store.s.opts["moe-cube.scale"]).toBe("full");
            expect(store.s.opts["moe-cube.layer"]).toBe(String(v.layer));
            expect(store.s.opts["moe-cube.pass"]).toBe(String(VISIT_PASS[v.visit] ?? 1));
            await host.mount("moe-cube", 0);
            const beforeMicro0 = host.describeField("micro", 0)!;
            expect(moeProjectionAt(host.plan, host.t), `${pid}/${after}/v${v.visit}/${projTag}`).toBe(projTag);

            const sharedHash = toHashString({ ...store.s, pinKey: "micro:0", tMs: host.t });
            const freshStore = new Store(sharedHash);
            const freshHost = new SceneHost(null, freshStore, SCENES.load);
            await freshHost.mount("moe-cube", 0);
            const afterMicro0 = freshHost.describeField("micro", 0)!;
            expect(afterMicro0.title, `${pid}/${after}/v${v.visit}/${projTag}`).toBe(beforeMicro0.title);
            expect(afterMicro0.rows.find(([k]) => k === "Output row")![1]).toBe(
              beforeMicro0.rows.find(([k]) => k === "Output row")![1],
            );
            freshStore.dispose();
          }
        }
        store.dispose();
      }
    }
    expect(navCount).toBe(1536);

    // Full Hud.applyPinKey restoration check on the exact turbo-v3/before/L14p2/up midpoint case flagged in R18-02
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=pipeline&preset=turbo-v3&ab=before");
      const host = new SceneHost(null, store, SCENES.load);
      await host.mount("pipeline", 0);
      const l14p2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
      host.seek((l14p2.tRoute + l14p2.tUpGate) * 0.5);
      host.describeField("gpu", 3)!.actions![0]!.onClick();
      await host.mount("moe-cube", 0);
      const beforeMicro0 = host.describeField("micro", 0)!;
      const beforeOutRow = beforeMicro0.rows.find(([k]) => k === "Output row")![1];
      const urlHash = toHashString({ ...store.s, pinKey: "micro:0", tMs: host.t });
      store.dispose();

      const freshStore = new Store(urlHash);
      const freshHost = new SceneHost(null, freshStore, SCENES.load);
      const freshHud = new Hud(root, freshStore, freshHost, null, SCENE_META);
      try {
        const mod = (await freshHost.mount("moe-cube", 0))!;
        freshHud.setScene(mod);
        freshHud.applyPinKey(freshStore.s.pinKey);
        freshHud.frame();
        const inspText = parseHtml5VisibleText(miniDoc.querySelector(".insp")!.innerHTML);
        expect(miniDoc.querySelector(".insp")!.classList.contains("pinned")).toBe(true);
        expect(inspText).toContain(beforeMicro0.title);
        expect(inspText).toContain(beforeOutRow);
      } finally {
        freshHud.dispose();
        freshStore.dispose();
      }
    });

    // 3. R18-03: Single-visit scene endpoints (slider=1, overview click=1, legacy exact v.t1 URL) stay inside selected layer & pass
    for (const pid of PRESET_ORDER) {
      for (const after of [false, true]) {
        for (const layerTarget of [3, 23] as const) {
          await withMiniDom(async (miniDoc, root) => {
            const store = new Store(
              `#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&o.moe-cube.layer=${layerTarget}`,
            );
            const host = new SceneHost(null, store, SCENES.load);
            const hud = new Hud(root, store, host, null, SCENE_META);
            try {
              const mod = (await host.mount("moe-cube", 0))!;
              hud.setScene(mod);
              hud.onState(store.s, null);
              const wantTokIdx = host.round.routing.sample.routes.length > 8 ? 8 : 0;
              host.seek(host.window[0] + (host.window[1] - host.window[0]) * 0.7);
              hud.inspect({ ...host.describeField("tokens", wantTokIdx)!, field: "tokens", index: wantTokIdx }, true);
              hud.frame();

              const scrub = miniDoc.querySelector(".scrubwrap input")!;
              scrub.value = "1";
              scrub.dispatchEvent({ type: "input" });
              scrub.dispatchEvent({ type: "change" });
              hud.frame();

              const stEnd = stepAt(host.plan, host.t);
              expect(stEnd.visit?.layer, `${pid}/${after}/L${layerTarget}`).toBe(layerTarget);
              expect(stEnd.step).toBe(6);
              expect(moeProjectionAt(host.plan, host.t)).toBe("down");
              expect(hud.pinnedInfo?.field).toBe("tokens");
              expect(hud.pinnedInfo?.index).toBe(wantTokIdx);
              expect(miniDoc.querySelector(".insp")!.classList.contains("pinned")).toBe(true);

              // Overview click at right edge stays inside target layer
              miniDoc.querySelector(".overview")!.dispatchEvent({ type: "click", clientX: 500 } as unknown as { type: string });
              expect(stepAt(host.plan, host.t).visit?.layer).toBe(layerTarget);

              // Legacy URL with exact v.t1 clamps onto inclusive window end instead of resetting to tAttn
              const targetV = host.plan.visits.find((v) => v.layer === layerTarget)!;
              const legStore = new Store(
                `#scene=moe-cube&preset=${pid}&ab=${after ? "after" : "before"}&o.moe-cube.layer=${layerTarget}&t=${targetV.t1}`,
              );
              const legHost = new SceneHost(null, legStore, SCENES.load);
              await legHost.mount("moe-cube", 0);
              expect(stepAt(legHost.plan, legHost.t).visit?.layer).toBe(layerTarget);
              expect(stepAt(legHost.plan, legHost.t).step).toBe(6);
              legStore.dispose();
            } finally {
              hud.dispose();
              store.dispose();
            }
          });
        }
      }
    }

    // Other single-visit scenes (`scratch`, `attn-pack`, `packed-attn`) also stay inside their layer at window[1]
    {
      const sStore = new Store("#scene=scratch&preset=turbo-v3&ab=after");
      const sHost = new SceneHost(null, sStore, SCENES.load);
      for (const [sc, expLayer, expStep] of [
        ["scratch", 3, 6],
        ["attn-pack", 14, 1],
        ["packed-attn", 14, 1],
      ] as const) {
        sStore.set({
          scene: sc,
          opts: sc === "attn-pack" ? { "attn-pack.layer": "14", "attn-pack.pass": "2" } : sc === "packed-attn" ? { "packed-attn.layer": "14" } : {},
        });
        await sHost.mount(sc, 0);
        sHost.seek(sHost.window[1]);
        const stEnd = stepAt(sHost.plan, sHost.t);
        expect(stEnd.visit?.layer).toBe(expLayer);
        expect(stEnd.step).toBe(expStep);
        if (sc === "attn-pack") expect(VISIT_PASS[stEnd.visit!.visit]).toBe(2);
      }
      sStore.dispose();
    }

    // 4. R18-04 & R19-04: Toy 2x3 global scale notation & expanded caption coherent across Stock/Metal × NVFP4/MXFP8
    for (const tc of [
      { pid: "stock" as PresetId, after: false, layer: 3, expectStock: true, hasGlobal: true },
      { pid: "stock" as PresetId, after: false, layer: 21, expectStock: true, hasGlobal: false },
      { pid: "turbo-v3" as PresetId, after: true, layer: 3, expectStock: false, hasGlobal: true },
      { pid: "turbo-v3" as PresetId, after: false, layer: 3, expectStock: false, hasGlobal: true },
      { pid: "turbo-v3" as PresetId, after: true, layer: 21, expectStock: false, hasGlobal: false },
    ]) {
      const store = new Store(
        `#scene=moe-cube&preset=${tc.pid}&ab=${tc.after ? "after" : "before"}&o.moe-cube.scale=toy&o.moe-cube.layer=${tc.layer}`,
      );
      const host = new SceneHost(null, store, SCENES.load);
      const mod = (await host.mount("moe-cube", 0))!;
      const labels: string[] = [];
      const m3d = moeCube();
      const fields3d: BoxField[] = [];
      m3d.build({
        engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
        root: new THREE.Group(),
        labels: stubLabels(labels) as unknown as SceneCtx["labels"],
        store,
        field: (o) => {
          const bf = new BoxField(o);
          fields3d.push(bf);
          return bf;
        },
        lines: () => new LineBatch(700),
        tele: () => host.tele,
        plan: () => host.plan,
        round: () => host.round,
        opt: (k) => store.opt("moe-cube", k, ""),
        t: () => host.t,
      } as SceneCtx);
      m3d.sync(store.s, null);

      const objs = mod.objects!(store.s, host.metaCtx());
      expect(objs).toHaveLength(tc.hasGlobal ? 6 : 5);
      const evs = mod.events!(host.plan, store.s, host.metaCtx());
      expect(evs).toHaveLength(6);

      const toyY0 = mod.describeObject!("toyY", 0, store.s, host.metaCtx())!;
      const toyS2 = mod.describeObject!("toyS", 2, store.s, host.metaCtx());
      const eq = mod.equation!(evs[5]!.t, store.s, host.metaCtx())!;
      const cap = mod.caption(store.s, host.metaCtx());
      const capPlain = parseHtml5VisibleText(cap);
      const joined3d = labels.join(" | ");

      if (!tc.hasGlobal) {
        expect(toyS2).toBeNull();
        expect(joined3d).toContain("scales s₀=0.50, s₁=0.25 (FP8 E8M0)");
        expect(evs[5]!.label).not.toContain("2688");
        expect(eq.html).not.toContain("weight_scale_2");
        expect(capPlain).toContain("E8M0 power-of-two group scales only");
        expect(capPlain).not.toContain("weight_scale_2");
        expect(capPlain).not.toContain("g_e");
        expect(capPlain).not.toContain("2688");
        expect(capPlain).not.toContain("2,688");
      } else if (tc.expectStock) {
        expect(evs[5]!.label).toBe("6 · Apply s · weight_scale_2 → Y[2×2]");
        expect(joined3d).toContain("weight_scale_2=1.0");
        expect(joined3d).not.toContain("2688");
        expect(toyS2!.title).toBe("Expert global scale weight_scale_2 (FP32)");
        expect(toyS2!.eq).toContain("weight_scale_2");
        expect(toyS2!.eq).not.toContain("2688");
        expect(toyY0.rows[1]![1]).toContain("weight_scale_2(1.0)");
        expect(eq.html).toContain("weight_scale_2");
        expect(eq.html).not.toContain("2688");
        expect(capPlain).toContain("weight_scale_2=1.0");
        expect(capPlain).not.toContain("g_e");
        expect(capPlain).not.toContain("2688");
        expect(capPlain).not.toContain("2,688");
      } else {
        expect(evs[5]!.label).toBe("6 · Apply s · (g_e/2688) → Y[2×2]");
        expect(joined3d).toContain("gₑ=2,688 (gₑ/2688=1.0)");
        expect(toyS2!.title).toBe("Expert global scale g_e / 2,688 (FP32)");
        expect(toyS2!.rows.find(([k]) => k === "Stored g_e")![1]).toContain("2,688");
        expect(toyS2!.rows.find(([k]) => k === "Effective")![1]).toBe("g_e / 2,688 = 1.0");
        expect(toyY0.rows[1]![1]).toContain("(g_e/2688=1.0)");
        expect(eq.html).toContain("g<sub>e</sub>/2688");
        expect(cap).toContain("g_e=2,688");
        expect(cap).toContain("g_e/2688=1.0");
      }
      m3d.dispose?.();
      fields3d.forEach((f) => f.dispose());
      store.dispose();
    }

    // 5. R18-05: Expert Cube keyboard row selector updates Up vs Down range, inspects rows, and rejects out-of-range input cleanly
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=moe-cube&preset=turbo-v3&ab=after&R=8&dcut=0.20");
      const host = new SceneHost(null, store, SCENES.load);
      const hud = new Hud(root, store, host, null, SCENE_META);
      const onKeyDown = createGlobalKeyHandler({ store, host, hud, engine: null });
      try {
        const mod = (await host.mount("moe-cube", 0))!;
        hud.setScene(mod);
        hud.onState(store.s, null);
        hud.frame();

        const tokIn = miniDoc.querySelector(".moe-row-picker .obj-tok-num")!;
        const tokRange = miniDoc.querySelector(".moe-row-picker .obj-tok-range")!;
        const liveEl = miniDoc.querySelector('[aria-live="polite"]')!;
        expect(tokIn).not.toBeNull();
        expect(tokRange.textContent).toBe("x 0–7");
        expect(tokIn.getAttribute("max")).toBe("7");

        // Numeric input must block global scene shortcuts 0..6
        tokIn.focus();
        onKeyDown({ key: "0", target: tokIn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(store.s.scene).toBe("moe-cube");

        // Up projection: valid row 3 accepted, invalid row 8 rejected with aria-invalid + polite live announcement
        tokIn.value = "3";
        tokIn.dispatchEvent({ type: "keydown", key: "Enter" });
        expect(hud.pinnedInfo?.field).toBe("tokens");
        expect(hud.pinnedInfo?.index).toBe(3);
        expect(hud.pinnedInfo?.title).toBe("Activation row 3");
        expect(tokIn.getAttribute("aria-invalid")).toBeNull();

        tokIn.value = "8";
        tokIn.dispatchEvent({ type: "keydown", key: "Enter" });
        expect(tokIn.getAttribute("aria-invalid")).toBe("true");
        expect(liveEl.textContent).toContain("valid range 0–7");
        expect(hud.pinnedInfo?.title).toBe("Activation row 3");

        // Down projection: frame() updates live range to 0..routes.length-1 (0..39) & allows 3, 8, and final row
        const v3 = host.plan.visits.find((v) => v.layer === 3)!;
        const maxDown = host.round.routing.sample.routes.length - 1;
        expect(maxDown).toBe(39);
        host.seek((v3.tSwiglu + v3.tDown) * 0.5);
        hud.frame();
        expect(tokRange.textContent).toBe(`HID 0–${maxDown}`);
        expect(tokIn.getAttribute("max")).toBe(String(maxDown));
        expect(tokIn.getAttribute("aria-invalid")).toBeNull();

        for (const validIdx of [3, 8, maxDown]) {
          tokIn.value = String(validIdx);
          tokIn.dispatchEvent({ type: "keydown", key: "Enter" });
          expect(tokIn.getAttribute("aria-invalid")).toBeNull();
          expect(hud.pinnedInfo?.field).toBe("tokens");
          expect(hud.pinnedInfo?.index).toBe(validIdx);
          expect(hud.pinnedInfo?.title).toContain(`SwiGLU intermediate row ${validIdx}`);
        }

        for (const badIdx of [String(maxDown + 1), "-1", ""]) {
          tokIn.value = badIdx;
          tokIn.dispatchEvent({ type: "keydown", key: "Enter" });
          expect(tokIn.getAttribute("aria-invalid")).toBe("true");
          expect(liveEl.textContent).toContain(`valid range 0–${maxDown}`);
          expect(hud.pinnedInfo?.index).toBe(maxDown);
        }
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });

  it("Wave 26 (R19-01..R19-05): attention pass-atomic buttons, Exp 12/Before effective controls, narrow-drawer inspector reveal + live announcements + reverse clamp, and Cube D-Cut relevance", async () => {
    const CFG_KEYS: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=pipeline&preset=turbo-v3&ab=after");
      const host = new SceneHost(null, store, SCENES.load);
      let curMountScene = store.s.scene;
      // Match main.ts subscriber ordering so host.recompute & host.updateWindow run before hud.onState
      store.subscribe((sNow, ch) => {
        if (CFG_KEYS.some((k) => ch.has(k))) host.recompute(sNow);
        if (ch.has("opts") || CFG_KEYS.some((k) => ch.has(k))) host.updateWindow(sNow);
        if (ch.has("tMs")) {
          if (sNow.tMs !== undefined) host.seek(sNow.tMs);
          else if (!sNow.playing) host.seek(host.window[0]);
        } else if (ch.has("opts") && !sNow.playing) {
          host.seek(host.t);
        }
      });
      const hud = new Hud(root, store, host, null, SCENE_META);
      const onKeyDown = createGlobalKeyHandler({ store, host, hud, engine: null });
      const syncMountIfNeeded = async () => {
        if (store.s.scene !== curMountScene || host.active?.id !== store.s.scene) {
          curMountScene = store.s.scene;
          const m = (await host.mount(store.s.scene, 0))!;
          hud.setScene(m);
          hud.onState(store.s, null);
        }
        hud.frame();
      };
      const elLabel = (el: MiniEl | undefined) =>
        (el?.textContent || parseHtml5VisibleText(el?.innerHTML ?? "")).trim();
      const findRailRow = (lblPrefix: string) =>
        miniDoc.querySelectorAll(".rail .row").find((r) => elLabel(r.children[0]).startsWith(lblPrefix))!;
      const findCapOptRow = (lbl: string) =>
        miniDoc.querySelectorAll(".capopts .row").find((r) => elLabel(r.children[0]) === lbl)!;
      const checkedDataV = (container: MiniEl) =>
        container.querySelector('button[aria-checked="true"]')?.getAttribute("data-v") ?? null;

      try {
        await syncMountIfNeeded();

        // 1. R19-01: Pipeline turbo-v3 L3 attention -> Inspect L3 in qvgo8 -> click L6 · sliding (pass 2-3)
        const v3Init = host.plan.visits.find((v) => v.layer === 3)!;
        store.set({ playing: false, tMs: (v3Init.t0 + v3Init.tAttn) * 0.5 });
        const gpu3 = { ...host.describeField("gpu", 3)!, field: "gpu", index: 3 };
        hud.inspect(gpu3, true);
        expect(gpu3.actions![0]!.label).toBe("Inspect L3 in qvgo8 →");
        miniDoc.querySelector('button[data-iact="0"]')!.click();
        await syncMountIfNeeded();
        expect(store.s.scene).toBe("attn-pack");
        expect(store.s.opts["attn-pack.layer"]).toBe("3");
        expect(store.s.opts["attn-pack.pass"]).toBe("1");

        const layerOptRow = findCapOptRow("Layer");
        const l6Btn = layerOptRow.querySelectorAll("button").find((b) => b.getAttribute("data-v") === "6")!;
        l6Btn.click();
        await syncMountIfNeeded();
        expect(store.s.opts["attn-pack.layer"]).toBe("6");
        expect(store.s.opts["attn-pack.pass"]).toBe("2");
        expect(checkedDataV(layerOptRow)).toBe("6");
        expect(host.metaCtx().plan() ? host.t : 0).toBeGreaterThan(10);
        const stAfterL6 = stepAt(host.plan, host.t);
        expect(stAfterL6.visit!.visit + 1).toBe(19);
        const capAfterL6 = parseHtml5VisibleText(host.active!.caption(store.s, host.metaCtx()));
        expect(capAfterL6).toContain("L6 · pass 2 (controller-split)");
        const eqAfterL6 = host.active!.equation!(host.t, store.s, host.metaCtx())!;
        expect(eqAfterL6.label).toContain("Q");
        expect(eqAfterL6.label).not.toContain("V]");

        // Round-trip URL for L6 pass 2 preserves exact selection & visit
        const hashL6 = toHashString({ ...store.s, tMs: host.t });
        const rtStore = new Store(hashL6);
        const rtHost = new SceneHost(null, rtStore, SCENES.load);
        await rtHost.mount("attn-pack", 0);
        expect(rtStore.s.opts["attn-pack.layer"]).toBe("6");
        expect(rtStore.s.opts["attn-pack.pass"]).toBe("2");
        expect(stepAt(rtHost.plan, rtHost.t).visit!.visit + 1).toBe(19);
        rtStore.dispose();

        // Pipeline jump to L6 pass 1 leaves no predefined qvgo8 layer radio checked & shows off-preset indicator; clicking L6 pass 2-3 still fires!
        store.set({ scene: "pipeline", playing: false, opts: {} });
        await syncMountIfNeeded();
        const l6p1 = host.plan.visits.find((v) => v.layer === 6)!;
        host.seek(l6p1.t0 + 0.001);
        const gpuL6p1 = { ...host.describeField("gpu", 3)!, field: "gpu", index: 3 };
        gpuL6p1.actions![0]!.onClick();
        await syncMountIfNeeded();
        expect(store.s.scene).toBe("attn-pack");
        expect(store.s.opts["attn-pack.layer"]).toBe("6");
        expect(store.s.opts["attn-pack.pass"]).toBe("1");
        const layerOptRow2 = findCapOptRow("Layer");
        expect(checkedDataV(layerOptRow2)).toBeNull();
        expect(layerOptRow2.querySelector(".opt-active-note")!.textContent).toContain("Active: L6 · pass 1");
        layerOptRow2.querySelectorAll("button").find((b) => b.getAttribute("data-v") === "6")!.click();
        await syncMountIfNeeded();
        expect(store.s.opts["attn-pack.pass"]).toBe("2");
        expect(checkedDataV(layerOptRow2)).toBe("6");
        layerOptRow2.querySelectorAll("button").find((b) => b.getAttribute("data-v") === "5")!.click();
        await syncMountIfNeeded();
        expect(store.s.opts["attn-pack.layer"]).toBe("5");
        expect(store.s.opts["attn-pack.pass"]).toBe("1");

        // Pipeline L14 pass 2 -> moe-cube leaves L3/L21 unchecked & displays active L14 · pass 2 note
        store.set({ scene: "pipeline", playing: false, opts: {} });
        await syncMountIfNeeded();
        const l14p2 = host.plan.visits.filter((v) => v.layer === 14)[1]!;
        host.seek(l14p2.tRoute + 0.005);
        host.describeField("gpu", 3)!.actions![0]!.onClick();
        await syncMountIfNeeded();
        expect(store.s.scene).toBe("moe-cube");
        const cubeLayerRow = findCapOptRow("Layer");
        expect(checkedDataV(cubeLayerRow)).toBeNull();
        expect(cubeLayerRow.querySelector(".opt-active-note")!.textContent).toContain("Active: L14 · pass 2");

        // 2. R19-02: Exp 12 Before & Stock/Before attention precision sync effective format + requested note
        store.applyPreset("exp12");
        store.set({ after: false, scene: "moe-cube", opts: { "moe-cube.scale": "full", "moe-cube.layer": "21" } });
        await syncMountIfNeeded();
        const l20Row = findRailRow("Layers 20");
        expect(checkedDataV(l20Row)).toBe("mxfp8");
        expect(l20Row.querySelector(".ctl-note")!.textContent).toContain("Before forces MXFP8 control (requested: NVFP4)");
        expect(parseHtml5VisibleText(host.active!.caption(store.s, host.metaCtx()))).toContain("MXFP8");
        expect(host.active!.equation!(host.t, store.s, host.metaCtx())!.label).toContain("MXFP8");
        // Clicking NVFP4 from Exp 12 Before switches into Exp 12 After (NVFP4)
        l20Row.querySelectorAll("button").find((b) => b.getAttribute("data-v") === "nvfp4")!.click();
        await syncMountIfNeeded();
        expect(store.s.after).toBe(true);
        expect(checkedDataV(l20Row)).toBe("nvfp4");
        expect(l20Row.querySelector(".ctl-note")!.classList.contains("hidden")).toBe(true);

        // Attention effective sync when Turbo Before / Stock forces BF16
        store.applyPreset("turbo-v3");
        store.set({ after: false, scene: "attn-pack", opts: { "attn-pack.layer": "3" } });
        await syncMountIfNeeded();
        const attnRow = findRailRow("Attention");
        expect(checkedDataV(attnRow)).toBe("bf16");
        expect(attnRow.querySelector(".ctl-note")!.textContent).toContain("Before forces BF16 baseline (requested: qvgo8)");
        store.applyPreset("stock");
        store.set({ attn: "qvgo8", after: false });
        await syncMountIfNeeded();
        expect(checkedDataV(attnRow)).toBe("bf16");
        expect(attnRow.querySelector(".ctl-note")!.textContent).toContain("Stock forces BF16 (requested: qvgo8)");

        // 3. R19-03 & R19-05: D-Cut relevance + Notes drawer open -> row selection closes drawer, announces & focuses inspector, Esc closes drawer from input, reverse projection clamps value
        store.applyPreset("turbo-v3");
        store.set({ scene: "moe-cube", after: true, R: 8, dcut: "0.20", playing: false, opts: { "moe-cube.scale": "full", "moe-cube.layer": "3" } });
        await syncMountIfNeeded();
        const dcutRow = findRailRow("D-Cut");
        expect(dcutRow.classList.contains("dim")).toBe(false);
        expect(dcutRow.getAttribute("title")!).not.toContain("Does not alter");
        expect(dcutRow.querySelector(".ctl-note")!.textContent).toContain("5/8 rows");
        expect(dcutRow.querySelector(".ctl-note")!.textContent).toContain("40 routes");
        expect(dcutRow.querySelector(".ctl-note")!.textContent).toContain("22 experts");

        store.set({ after: false });
        await syncMountIfNeeded();
        expect(dcutRow.querySelector(".ctl-note")!.textContent).toContain("Fused Metal runs all 8 rows");
        store.set({ R: 1, after: true });
        await syncMountIfNeeded();
        expect(dcutRow.querySelector(".ctl-note")!.textContent).toContain("R = 1: no draft tree");

        // Restore R=8, dcut=0.20, Down projection, simulate narrow viewport Notes drawer open
        store.set({ R: 8, dcut: "0.20", after: true });
        await syncMountIfNeeded();
        const v3 = host.plan.visits.find((v) => v.layer === 3)!;
        host.seek((v3.tSwiglu + v3.tDown) * 0.5);
        hud.frame();

        const capEl = miniDoc.querySelector(".cap")!;
        const liveEl = miniDoc.querySelector('[aria-live="polite"]')!;
        hud.toggleDrawer("cap");
        expect(capEl.classList.contains("open")).toBe(true);

        const tokIn = miniDoc.querySelector(".moe-row-picker .obj-tok-num")!;
        tokIn.focus();
        // Digit inside tokIn must NOT fire scene shortcut
        onKeyDown({ key: "2", target: tokIn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(store.s.scene).toBe("moe-cube");

        // Esc while focused inside tokIn closes open Notes drawer instead of doing nothing
        onKeyDown({ key: "Escape", target: tokIn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(capEl.classList.contains("open")).toBe(false);
        expect(miniDoc.activeElement).not.toBe(tokIn);

        // Re-open drawer and submit row 39 -> drawer closes, inspector pinned, live announcement populated, focus on .insp-close
        hud.toggleDrawer("cap");
        expect(capEl.classList.contains("open")).toBe(true);
        tokIn.focus();
        tokIn.value = "39";
        tokIn.dispatchEvent({ type: "keydown", key: "Enter" });
        expect(capEl.classList.contains("open")).toBe(false);
        expect(hud.pinnedInfo?.title).toContain("SwiGLU intermediate row 39");
        expect(liveEl.textContent).toContain("down_proj");
        expect(liveEl.textContent).toContain("row 39");
        expect(liveEl.textContent).toContain("tok");
        expect(liveEl.textContent).toContain("#");
        expect(miniDoc.activeElement?.classList.contains("insp-close")).toBe(true);

        // Reverse projection Down (max=39, val=39) -> Up (max=7) clamps tokIn.value to "7" and keeps aria-invalid cleared
        host.seek((v3.tRoute + v3.tUpGate) * 0.5);
        hud.frame();
        expect(tokIn.getAttribute("max")).toBe("7");
        expect(tokIn.value).toBe("7");
        expect(tokIn.getAttribute("aria-invalid")).toBeNull();
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });

  it("Wave 27 (R20-01..R20-08): live metric popover refresh, unified attn-pack schedule & x/O separation, L20-23 activeNote refresh, paused URL t/pin sync, walkthrough/L11/L17 copy, and Notes accessible name", async () => {
    const CFG_KEYS: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=pipeline&preset=turbo-v3&ab=after");
      const host = new SceneHost(null, store, SCENES.load);
      let curMountScene = store.s.scene;
      store.subscribe((sNow, ch) => {
        if (CFG_KEYS.some((k) => ch.has(k))) host.recompute(sNow);
        if (ch.has("opts") || CFG_KEYS.some((k) => ch.has(k))) host.updateWindow(sNow);
        if (ch.has("tMs")) {
          if (sNow.tMs !== undefined) host.seek(sNow.tMs);
          else if (!sNow.playing) host.seek(host.window[0]);
        } else if (ch.has("opts") && !sNow.playing) {
          host.seek(host.t);
        }
        if (sNow.tMs !== undefined && !sNow.playing && (ch.has("opts") || CFG_KEYS.some((k) => ch.has(k))) && host.t !== sNow.tMs) {
          store.set({ tMs: host.t });
        }
      });
      const hud = new Hud(root, store, host, null, SCENE_META);
      const syncMountIfNeeded = async () => {
        if (store.s.scene !== curMountScene || host.active?.id !== store.s.scene) {
          curMountScene = store.s.scene;
          const m = (await host.mount(store.s.scene, 0))!;
          if (store.s.tMs !== undefined && !store.s.playing && store.s.tMs !== host.t) {
            store.set({ tMs: host.t });
          }
          hud.setScene(m);
          hud.onState(store.s, null);
        }
        hud.frame();
      };
      const elLabel = (el: MiniEl | undefined) =>
        (el?.textContent || parseHtml5VisibleText(el?.innerHTML ?? "")).trim();
      const findRailRow = (lblPrefix: string) =>
        miniDoc.querySelectorAll(".rail .row").find((r) => elLabel(r.children[0]).startsWith(lblPrefix))!;
      const findCapOptRow = (lbl: string) =>
        miniDoc.querySelectorAll(".capopts .row").find((r) => elLabel(r.children[0]) === lbl)!;

      try {
        await syncMountIfNeeded();

        // 1. R20-01: Open Quality gate popover on Turbo v3 -> switch to Exp 12 -> popover updates immediately from Pass to Fail
        const teleBtns = miniDoc.querySelectorAll(".tele button");
        const qGateBtn = teleBtns[teleBtns.length - 1]!;
        qGateBtn.click();
        const pop = miniDoc.querySelector(".popover")!;
        expect(pop.classList.contains("hidden")).toBe(false);
        expect(parseHtml5VisibleText(pop.innerHTML)).toContain("Quality gate: Pass [measured]");

        store.applyPreset("exp12");
        expect(pop.classList.contains("hidden")).toBe(false);
        const popFail = parseHtml5VisibleText(pop.innerHTML);
        expect(popFail).toContain("Quality gate: Fail [measured]");
        expect(popFail).not.toContain("Quality gate: Pass");
        expect(popFail).toContain("0.532%");
        expect(popFail).toContain("21 / 22");

        store.applyPreset("turbo-v3");
        expect(parseHtml5VisibleText(pop.innerHTML)).toContain("Quality gate: Pass [measured]");

        miniDoc.querySelector("#pop-close")!.click();
        expect(pop.classList.contains("hidden")).toBe(true);
        store.applyPreset("exp12");
        expect(pop.classList.contains("hidden")).toBe(true);

        // 2. R20-02 & R20-03: Unified attn-pack schedule & accurate x vs O equations across all 5 precisions x 3 visits
        store.applyPreset("turbo-v3");
        store.set({ scene: "attn-pack", playing: false });
        await syncMountIfNeeded();

        for (const prec of ["bf16", "head8", "qvgo8", "k8", "broad8"] as const) {
          for (const [lStr, pStr] of [
            ["3", "1"],
            ["6", "2"],
            ["5", "1"],
          ] as const) {
            store.set({ attn: prec, after: true, opts: { "attn-pack.layer": lStr, "attn-pack.pass": pStr } });
            const a3d = attnPackScene();
            const aFields: BoxField[] = [];
            const noopLabels = {
              add: () => ({ el: { classList: { toggle() {} } }, setHtml() {}, setAt() {}, show() {} }),
              setGeoZones() {},
              allowGeoOverlap() {},
            };
            a3d.build({
              engine: { setFloorY() {} } as unknown as SceneCtx["engine"],
              root: new THREE.Group(),
              labels: noopLabels as unknown as SceneCtx["labels"],
              store,
              field: (o) => {
                const bf = new BoxField(o);
                aFields.push(bf);
                return bf;
              },
              lines: () => new LineBatch(320),
              tele: () => host.tele,
              plan: () => host.plan,
              round: () => host.round,
              opt: (k) => store.opt("attn-pack", k, ""),
              t: () => host.t,
            } as SceneCtx);
            a3d.sync(store.s, null);

            const mod = host.active!;
            const evs = mod.events!(host.plan, store.s, host.metaCtx());
            const pPlan = resolveAttnPacking(host.round.attnPrecEffective, lStr === "5", pStr === "1");
            expect(evs).toHaveLength(pPlan.packs.length + 1);
            if (lStr === "6" && (prec === "qvgo8" || prec === "k8" || prec === "broad8")) {
              expect(evs.some((e) => e.label.includes("V 8-bit"))).toBe(true);
              expect(evs.some((e) => e.label.includes("K ") && e.label.includes(prec === "qvgo8" ? "bf16" : "8-bit"))).toBe(true);
            }

            const slabsField = aFields.find((f) => f.name === "slabs") as unknown as { role: Uint8Array; dispose(): void };
            for (let ei = 0; ei < evs.length; ei++) {
              const ev = evs[ei]!;
              host.seek(ev.t);
              a3d.frame(0.016, ev.t, store.s);
              expect(mod.phaseLabel!(ev.t, store.s, host.metaCtx())).toBe(ev.label);
              const eq = mod.equation!(ev.t, store.s, host.metaCtx())!;
              const strippedStep = ev.label.replace(/^\d+ · /, "");
              if (strippedStep.includes("Attention")) {
                expect(eq.label).toBe("Attention Core");
                expect(eq.html).toContain("σ(gate) ⊙ Attn(Q, K, V, R, Sink)");
                expect(eq.html).toContain("[R, 3,072]");
              } else {
                expect(eq.label).toBe(strippedStep);
                // O step uses gated attn_out 'a'; single_in uses 'x'; split/global uses p0, p1 (K), p2 (V)
                const expSym =
                  ei === evs.length - 1
                    ? "a<sub>i</sub>"
                    : lStr === "3"
                      ? "x<sub>i</sub>"
                      : strippedStep.startsWith("K ")
                        ? "p<sub>1,i</sub>"
                        : strippedStep.startsWith("V ")
                          ? "p<sub>2,i</sub>"
                          : "p<sub>0,i</sub>";
                expect(eq.html).toContain(expSym);
                if (ei === evs.length - 1) {
                  expect(eq.html).not.toContain("x<sub>i</sub>");
                  expect(eq.html).not.toContain("p<sub>0,i</sub>");
                }
              }
              // Verify 3D highlight agrees with step pack
              if (ei === evs.length - 1) {
                expect(slabsField.role[432]).toBe(ROLE_INDEX.teal); // SLAB_OFF.o = 6 * 72 = 432
              } else if (ei === 0) {
                expect(slabsField.role[0]).toBe(ROLE_INDEX.teal); // Q is always in pack 0
              }
            }

            const x0 = mod.describeObject!("x", 0, store.s, host.metaCtx())!;
            const inputPacksRow = x0.rows.find(([k]) => k === "Input packs")![1];
            expect(inputPacksRow).not.toContain("O ");
            expect(x0.rows.find(([k]) => k === "O projection")![1]).toContain("attn_out [8, 3,072]");
            if (lStr === "3") {
              expect(x0.eq).toContain("x<sub>i</sub>");
            } else {
              expect(x0.title).toContain("Input stream p0");
              expect(x0.eq).toContain("p<sub>0,i</sub>");
            }
            if (prec === "bf16" || prec === "head8") {
              expect(x0.eq).toContain("(bf16)");
              expect(x0.eq).not.toContain("g(32)");
            } else if (prec === "broad8") {
              expect(x0.eq).toContain("g(64)");
              expect(x0.eq).not.toContain("g(32)");
            } else {
              expect(x0.eq).toContain("g(32)");
            }
            const o0 = mod.describeObject!("slabs", 432, store.s, host.metaCtx())!;
            expect(o0.rows.find(([k]) => k === "Input")![1]).toContain("attn_out [8, 3,072]");
            expect(o0.eq).toContain("a<sub>i</sub>");

            a3d.dispose?.();
            aFields.forEach((f) => f.dispose());
          }
        }

        // 3. R20-06: Ordinary layer change & object selection while paused updates store tMs and pinKey -> full URL
        store.applyPreset("turbo-v3");
        store.set({ scene: "attn-pack", playing: false, opts: { "attn-pack.layer": "3", "attn-pack.pass": "1" } });
        await syncMountIfNeeded();
        const attnLayerRow = findCapOptRow("Layer");
        attnLayerRow.querySelectorAll("button").find((b) => b.getAttribute("data-v") === "6")!.click();
        await syncMountIfNeeded();
        expect(store.s.tMs).toBeCloseTo(host.plan.visits[18]!.t0, 6);
        const qObjBtn = miniDoc.querySelector(".capobjs .obj-btn")!;
        qObjBtn.click();
        expect(store.s.pinKey).toBe("slabs:0");
        const liveHash = toHashString(store.s);
        expect(liveHash).toContain(`t=${store.s.tMs}`);
        expect(liveHash).toContain("pin=slabs%3A0");
        expect(liveHash).toContain("o.attn-pack.layer=6");
        expect(liveHash).toContain("o.attn-pack.pass=2");
        miniDoc.querySelector(".insp-close")!.click();
        expect(store.s.pinKey).toBeUndefined();

        // 4. R20-04: Expert Cube L20, L22, L23 activeNote updates immediately when l2023 toggles MXFP8 <-> NVFP4
        store.applyPreset("exp12-mxfp8");
        for (const layerStr of ["20", "22", "23"]) {
          store.set({ scene: "moe-cube", l2023: "mxfp8", after: true, opts: { "moe-cube.scale": "full", "moe-cube.layer": layerStr } });
          await syncMountIfNeeded();
          const noteEl = findCapOptRow("Layer").querySelector(".opt-active-note")!;
          expect(noteEl.textContent).toContain(`L${layerStr}`);
          expect(noteEl.textContent).toContain("MXFP8");

          findRailRow("Layers 20").querySelectorAll("button").find((b) => b.getAttribute("data-v") === "nvfp4")!.click();
          await syncMountIfNeeded();
          expect(noteEl.textContent).toContain("NVFP4");
          expect(host.active!.equation!(host.t, store.s, host.metaCtx())!.label).toContain("NVFP4");

          findRailRow("Layers 20").querySelectorAll("button").find((b) => b.getAttribute("data-v") === "mxfp8")!.click();
          await syncMountIfNeeded();
          expect(noteEl.textContent).toContain("MXFP8");
        }

        // 5. R20-07: Packed attention chapter (Ch 8) cites 3R (24 at R=8); Pipeline attn inspector separates L11/L17 global split from L6/L14 sliding single_in
        expect(STORY_CHAPTERS[7]!.takeaway).toContain("3R");
        expect(STORY_CHAPTERS[7]!.takeaway).toContain("24 at R=8");
        const pMod = pipelineScene();
        for (const gl of [11, 17]) {
          const d = pMod.describeObject!("attn", gl, store.s, host.metaCtx())!;
          expect(d.rows.some(([k]) => k.includes("single_in"))).toBe(false);
          expect(d.rows.some(([k]) => k === "Passes 1–3 (global split)")).toBe(true);
          expect(d.note).toContain("split packs on all 3 passes");
        }
        for (const sl of [6, 14]) {
          const d = pMod.describeObject!("attn", sl, store.s, host.metaCtx())!;
          expect(d.rows.some(([k]) => k === "Pass 1 (single_in)")).toBe(true);
          expect(d.rows.some(([k]) => k === "Passes 2–3 (ctrl-split)")).toBe(true);
        }

        // 6. R20-08: Notes fold button accessible name updates on toggle and restores cleanly on startStory
        const foldBtn = miniDoc.querySelector(".capfold")!;
        expect(foldBtn.getAttribute("aria-expanded")).toBe("true");
        expect(foldBtn.getAttribute("aria-label")).toBe("Collapse notes");
        foldBtn.click();
        expect(foldBtn.getAttribute("aria-expanded")).toBe("false");
        expect(foldBtn.getAttribute("aria-label")).toBe("Expand notes");
        hud.startStory(0);
        expect(foldBtn.getAttribute("aria-expanded")).toBe("true");
        expect(foldBtn.getAttribute("aria-label")).toBe("Collapse notes");
        foldBtn.click();
        foldBtn.click();
        expect(foldBtn.getAttribute("aria-label")).toBe("Collapse notes");
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });

  it("Wave 28 (R21-01..R21-08): VECTOR_ROWS=8 SDPA dispatch, (p0,p1,p2) + output gate, tier-aware packing, phase-aligned step(), paused vocab jumps, & focus-safe telemetry Escape", async () => {
    // 1. R21-01: resolvePackedAttn distinguishes packed (3..12 & keys+1>=min), GEMM (>8 when not packed), vector (<=8)
    expect(VECTOR_ROWS).toBe(8);
    expect(resolvePackedAttn(8, 512, false, true)).toMatchObject({ mode: "vector", passes: 24 });
    expect(resolvePackedAttn(9, 512, false, true)).toMatchObject({ mode: "gemm", passes: null });
    expect(resolvePackedAttn(12, 512, false, true)).toMatchObject({ mode: "gemm", passes: null });
    expect(resolvePackedAttn(9, 512, true, true)).toMatchObject({ mode: "packed", passes: 1 });
    expect(resolvePackedAttn(12, 512, true, true)).toMatchObject({ mode: "packed", passes: 1 });
    expect(resolvePackedAttn(13, 512, true, true)).toMatchObject({ mode: "gemm", passes: null });
    expect(resolvePackedAttn(12, 1024, false, true)).toMatchObject({ mode: "packed", passes: 1 });

    // 2. R21-03: Tier-aware attention packing (Fused/Stock separate vs Turbo packed)
    for (const tier of ["stock", "fused"] as const) {
      const pPlan = resolveAttnPacking("bf16", false, true, tier);
      expect(pPlan.packs).toHaveLength(7);
      expect(pPlan.packs.every((pk) => pk.members.length === 1)).toBe(true);
      expect(pPlan.packs.some((pk) => pk.name.includes("bf16_all4"))).toBe(false);
    }
    const turboBf16 = resolveAttnPacking("bf16", false, true, "turbo");
    expect(turboBf16.packs).toHaveLength(4);
    expect(turboBf16.packs[0]!.name).toContain("bf16_all4");

    const CFG_KEYS: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=packed-attn&preset=turbo-v3&ab=before&R=12");
      const host = new SceneHost(null, store, SCENES.load);
      let curMountScene = store.s.scene;
      store.subscribe((sNow, ch) => {
        if (CFG_KEYS.some((k) => ch.has(k))) host.recompute(sNow);
        if (ch.has("opts") || CFG_KEYS.some((k) => ch.has(k))) host.updateWindow(sNow);
        if (ch.has("tMs")) {
          if (sNow.tMs !== undefined) host.seek(sNow.tMs);
          else if (!sNow.playing) host.seek(host.window[0]);
        } else if (ch.has("opts") && !sNow.playing) {
          host.seek(host.t);
        }
        if (sNow.tMs !== undefined && !sNow.playing && (ch.has("opts") || CFG_KEYS.some((k) => ch.has(k))) && host.t !== sNow.tMs) {
          store.set({ tMs: host.t });
        }
      });
      const hud = new Hud(root, store, host, null, SCENE_META);
      const onKeyDown = createGlobalKeyHandler({ store, host, hud, engine: null });
      const syncMountIfNeeded = async () => {
        if (store.s.scene !== curMountScene || host.active?.id !== store.s.scene) {
          curMountScene = store.s.scene;
          const m = (await host.mount(store.s.scene, 0))!;
          if (store.s.tMs !== undefined && !store.s.playing && store.s.tMs !== host.t) {
            store.set({ tMs: host.t });
          }
          hud.setScene(m);
          hud.onState(store.s, null);
        }
        hud.frame();
      };

      try {
        await syncMountIfNeeded();
        // Verify packed-attn R=12 Before 512 keys shows GEMM without 36x vector sweep or 75.50 MB
        const paCap = packedAttnScene().caption(store.s, host.metaCtx());
        expect(paCap).toContain("MLX GEMM");
        expect(paCap).toContain("tiled (unmodelled)");
        expect(paCap).not.toContain("36× stock vector SDPA");
        expect(paCap).not.toContain("75.50 MB");
        const paEvs = host.events(store.s);
        expect(paEvs.some((e) => e.label.includes("Vector SDPA sweep"))).toBe(false);
        expect(paEvs.some((e) => e.label.includes("MLX batched GEMM"))).toBe(true);

        // Switch to Fused Metal in attn-pack -> 8 steps, 7 separate packs, NO bf16_all4
        store.applyPreset("fused");
        store.set({ scene: "attn-pack", playing: false, opts: { "attn-pack.layer": "3", "attn-pack.pass": "1" } });
        await syncMountIfNeeded();
        const fusedEvs = host.events(store.s);
        expect(fusedEvs).toHaveLength(8);
        expect(fusedEvs.some((e) => e.label.includes("bf16_all4"))).toBe(false);
        expect(attnPackScene().caption(store.s, host.metaCtx())).toContain("Fused Metal");

        // R21-02: L6 pass 2, L5 global, L11 pass 2 expose distinct p0, p1, p2 streams & gated O input
        store.applyPreset("turbo-v3");
        for (const [lStr, pStr] of [
          ["6", "2"],
          ["5", "1"],
          ["11", "2"],
        ] as const) {
          store.set({ scene: "attn-pack", attn: "qvgo8", after: true, playing: false, opts: { "attn-pack.layer": lStr, "attn-pack.pass": pStr } });
          await syncMountIfNeeded();
          const mod = host.active!;
          expect(mod.objects!(store.s, host.metaCtx()).map((o) => `${o.field}:${o.index}`)).toContain("x:16");
          expect(mod.objects!(store.s, host.metaCtx()).map((o) => `${o.field}:${o.index}`)).toContain("x:32");
          const xP0 = mod.describeObject!("x", 0, store.s, host.metaCtx())!;
          const xP1 = mod.describeObject!("x", 16, store.s, host.metaCtx())!;
          const xP2 = mod.describeObject!("x", 32, store.s, host.metaCtx())!;
          expect(xP0.title).toContain("p0");
          expect(xP1.title).toContain("p1");
          expect(xP2.title).toContain("p2");
          expect(xP1.eq).toContain("p<sub>1,i</sub>");
          expect(xP1.eq).toContain("(bf16)");
          expect(xP2.eq).toContain("p<sub>2,i</sub>");
          expect(xP2.eq).toContain("g(32)");
          const oSlab = mod.describeObject!("slabs", 432, store.s, host.metaCtx())!;
          expect(oSlab.rows.find(([k]) => k === "Input")![1]).toContain("σ(gate) ⊙ attn_out");
          expect(oSlab.eq).toContain("a<sub>i</sub>");
        }
        // On single_in L3 pass 1, p1 (x:16) & p2 (x:32) are hidden/null
        store.set({ opts: { "attn-pack.layer": "3", "attn-pack.pass": "1" } });
        await syncMountIfNeeded();
        expect(host.active!.describeObject!("x", 16, store.s, host.metaCtx())).toBeNull();

        // Pipeline detail inspector reflects (p0, p1, p2) & gated O
        const pMod = pipelineScene();
        store.set({ scene: "pipeline", playing: false });
        await syncMountIfNeeded();
        const l6v = host.plan.visits[18]!;
        host.seek(l6v.t0 + 0.001);
        const detK = pMod.describeObject!("detail", 3, store.s, host.metaCtx())!;
        const detO = pMod.describeObject!("detail", 6, store.s, host.metaCtx())!;
        expect(detK.eq).toContain("p<sub>1</sub>");
        expect(detO.eq).toContain("σ(gate) ⊙ attn_out");

        // R21-04: Intermediate slider positions match displayed phase and Next/Prev step cleanly
        store.set({ scene: "attn-pack", playing: false, opts: { "attn-pack.layer": "6", "attn-pack.pass": "2" } });
        await syncMountIfNeeded();
        const [a0, a1] = host.window;
        const evsL6 = host.events(store.s);
        for (const frac of [0.17, 0.33, 0.49, 0.65, 0.83]) {
          const tMid = a0 + (a1 - a0) * frac;
          host.seek(tMid);
          hud.frame();
          const curLabel = host.active!.phaseLabel!(host.t, store.s, host.metaCtx())!;
          const curIdx = evsL6.findIndex((e) => e.label === curLabel);
          expect(curIdx).toBeGreaterThanOrEqual(1);

          hud.step(1);
          expect(host.active!.phaseLabel!(host.t, store.s, host.metaCtx())).toBe(evsL6[(curIdx + 1) % evsL6.length]!.label);

          host.seek(tMid);
          hud.frame();
          hud.step(-1);
          expect(host.active!.phaseLabel!(host.t, store.s, host.metaCtx())).toBe(evsL6[(curIdx - 1 + evsL6.length) % evsL6.length]!.label);
        }
        // Check other custom-phase scenes at intermediate boundary offsets
        for (const sc of ["packed-attn", "vocab", "quant-ceiling"] as const) {
          store.set({ scene: sc, playing: false });
          await syncMountIfNeeded();
          const scEvs = host.events(store.s);
          const scWin = host.window;
          for (let ei = 0; ei < scEvs.length; ei++) {
            const stT = scEvs[ei]!.start ?? scEvs[ei]!.t;
            const nxT = ei + 1 < scEvs.length ? (scEvs[ei + 1]!.start ?? scEvs[ei + 1]!.t) : scWin[1];
            const probeT = stT + (nxT - stT) * 0.2;
            host.seek(probeT);
            hud.frame();
            const lbl = host.active!.phaseLabel!(host.t, store.s, host.metaCtx())!;
            if (sc === "vocab") {
              expect(["Stage 1/3 · Shortlist draft", "Stage 2/3 · D-Cut → 48L", "Stage 3/3 · Full 201,024 verify"][ei]).toBe(lbl);
            } else {
              expect(lbl).toBe(scEvs[ei]!.label);
            }
            hud.step(1);
            const nextLbl = host.active!.phaseLabel!(host.t, store.s, host.metaCtx())!;
            if (sc === "vocab") {
              expect(nextLbl).toBe(["Stage 1/3 · Shortlist draft", "Stage 2/3 · D-Cut → 48L", "Stage 3/3 · Full 201,024 verify"][(ei + 1) % 3]);
            } else {
              expect(nextLbl).toBe(scEvs[(ei + 1) % scEvs.length]!.label);
            }
            host.seek(probeT);
            hud.frame();
            hud.step(-1);
            const prevLbl = host.active!.phaseLabel!(host.t, store.s, host.metaCtx())!;
            if (sc === "vocab") {
              expect(prevLbl).toBe(["Stage 1/3 · Shortlist draft", "Stage 2/3 · D-Cut → 48L", "Stage 3/3 · Full 201,024 verify"][(ei + 2) % 3]);
            } else {
              expect(prevLbl).toBe(scEvs[(ei - 1 + scEvs.length) % scEvs.length]!.label);
            }
          }
        }
        expect(quantCeilingScene().events!(host.plan, store.s, host.metaCtx())[1]!.start).toBeCloseTo(host.plan.total * 0.45, 5);

        // R21-05: Paused Pipeline verification jump preserves verification phase & paused state across hash reload
        store.applyPreset("turbo-v3");
        store.set({ scene: "pipeline", playing: false, tMs: 35 });
        await syncMountIfNeeded();
        host.seek(35);
        hud.frame();
        const gpuVerify = host.describeField("gpu", 1)!;
        expect(gpuVerify.title).toContain("lm_head decode");
        gpuVerify.actions![0]!.onClick();
        await syncMountIfNeeded();
        expect(store.s.scene).toBe("vocab");
        expect(store.s.playing).toBe(false);
        expect(host.active!.phaseLabel!(host.t, store.s, host.metaCtx())).toContain("Stage 3/3");
        const verifyHash = toHashString(store.s);
        expect(verifyHash).toContain("t=35");
        const restoredVerify = fromHashString(verifyHash, DEFAULT_STATE);
        expect(restoredVerify.playing).toBe(false);
        expect(restoredVerify.tMs).toBeCloseTo(store.s.tMs!, 4);

        // R21-07: Keyboard focus & Escape layering over independent pin
        store.set({ scene: "attn-pack", playing: false, opts: { "attn-pack.layer": "3", "attn-pack.pass": "1" } });
        await syncMountIfNeeded();
        hud.applyPinKey("slabs:0");
        expect(hud.pinnedInfo?.field).toBe("slabs");
        const qGateBtn = miniDoc.querySelectorAll(".tele button.tcell").at(-1)!;
        qGateBtn.focus();
        qGateBtn.click();
        expect(miniDoc.querySelector(".popover")!.classList.contains("hidden")).toBe(false);

        const liveEl = miniDoc.querySelector('[aria-live="polite"]')!;
        onKeyDown({ key: "b", target: qGateBtn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(miniDoc.activeElement).toBe(qGateBtn);
        expect(liveEl.textContent).toContain("Updated Quality gate");

        onKeyDown({ key: "Escape", target: qGateBtn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(miniDoc.querySelector(".popover")!.classList.contains("hidden")).toBe(true);
        expect(hud.pinnedInfo?.field).toBe("slabs");

        onKeyDown({ key: "Escape", target: qGateBtn, preventDefault() {} } as unknown as KeyboardEvent);
        expect(hud.pinnedInfo).toBeNull();
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });

  it("R23 fixes: 5-step walk_masked verification + separate output sequence, contradiction-free sequence pacing, and R=1 vs R=8 story separation", async () => {
    // 1. walk_masked emits [matched drafts..., +1 bonus] and NEVER includes row 0 prev anchor "def"
    const rmV3 = buildRoundModel(PRESETS["turbo-v3"].config, "turbo-v3", true);
    expect(rmV3.verification).not.toBeNull();
    expect(rmV3.verification!.treePath).toEqual([0, 1, 4, 6]);
    expect(rmV3.verification!.acceptedDraftIds).toEqual([1, 4, 6]);
    expect(rmV3.verification!.bonusFromNodeId).toBe(6);
    expect(rmV3.verification!.bonusToken).toBe(",");
    expect(rmV3.verification!.emitted.map((e) => e.text)).toEqual(["forward", "(", "self", ","]);
    expect(rmV3.verification!.emitted.map((e) => e.kind)).toEqual(["draft-match", "draft-match", "draft-match", "bonus"]);
    expect(rmV3.verification!.emitted.some((e) => e.text === "def")).toBe(false);
    // Pruned rows have null targetPreds under Turbo GPU row_mask
    expect(rmV3.verification!.targetPreds[3]).toBeNull();
    expect(rmV3.verification!.targetPreds[5]).toBeNull();
    expect(rmV3.verification!.targetPreds[7]).toBeNull();
    expect(rmV3.verification!.targetPreds[0]).toBe("forward");
    expect(rmV3.verification!.targetPreds[6]).toBe(",");

    // Stock / Fused R=1 emit 1 new token ("forward") after prev anchor "def"
    for (const pid of ["stock", "fused"] as const) {
      const rm1 = buildRoundModel(PRESETS[pid].config, pid, false);
      expect(rm1.verification).not.toBeNull();
      expect(rm1.verification!.acceptedDraftIds).toEqual([]);
      expect(rm1.verification!.emitted.map((e) => e.text)).toEqual(["forward"]);
      expect(rm1.verification!.emitted[0]!.kind).toBe("target-next");
    }

    // Unmeasured What-if keeps verification === null
    const rmWhatIf = buildRoundModel({ ...PRESETS["turbo-v3"].config, R: 4, dcut: "0.25" }, "turbo-v3", true);
    expect(rmWhatIf.verification).toBeNull();
    expect(rmWhatIf.acceptedPath).toBeNull();

    // 2. Pipeline & Vocab captions, inspectors, and HUD timeline readout
    await withMiniDom(async (miniDoc, root) => {
      const store = new Store("#scene=pipeline&preset=turbo-v3&play=0");
      const host = new SceneHost(null, store, SCENES.load);
      const hud = new Hud(root, store, host, null, SCENE_META);
      const cfgKeys: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
      store.subscribe((s, ch) => {
        if (cfgKeys.some((k) => ch.has(k))) host.recompute(s);
        hud.onState(s, ch);
      });
      try {
        const pipeMod = (await host.mount("pipeline", 0))!;
        hud.setScene(pipeMod);
        hud.onState(store.s, null);
        hud.frame();

        const v3Cap = pipeMod.caption(store.s, host.metaCtx());
        expect(v3Cap).toContain("1 · Input tree");
        expect(v3Cap).toContain("2 · Prune");
        expect(v3Cap).toContain("3 · Verify");
        expect(v3Cap).toContain("4 · Accept");
        expect(v3Cap).toContain("5 · Output emitted");
        expect(v3Cap).toContain("tok-chip anchor");
        expect(v3Cap).toContain("tok-chip bonus");
        expect(v3Cap).not.toContain('illustrative accepted: <span class="n">def');
        expect(v3Cap).not.toContain("Fig. 4");
        expect(v3Cap).not.toContain("MoE / Attn+Glue");
        expect(v3Cap).toContain("35.48 ms");

        // Bonus cube head:4 and Stock emitted head:1 inspectors
        const bonusDesc = pipeMod.describeObject!("head", 4, store.s, host.metaCtx())!;
        expect(bonusDesc.title).toContain("+1 bonus");
        expect(bonusDesc.title).toContain(",");

        // HUD timeline readout shows sequence position + round total, never fabricated stage ms
        host.seek(host.plan.visits[14]!.t0);
        hud.frame();
        const tReadV3 = miniDoc.querySelector(".tread")!.textContent!;
        expect(tReadV3).toContain("Visit 15/48 · L14");
        expect(tReadV3).toContain("35.48 ms round");
        expect(tReadV3).not.toMatch(/\d+\.\d+\s*\/\s*35\.48 ms/);

        // Stock MLX: zero 2.2 ms / Fig. 4 contradiction; head floor matches 1.85 GB / 329.1 GB/s = 5.6 ms
        store.applyPreset("stock");
        await host.mount("pipeline", 0);
        hud.setScene(host.active!);
        hud.onState(store.s, null);
        host.seek(host.plan.stages[host.plan.stages.length - 1]!.t0);
        hud.frame();
        const stockCap = host.active!.caption(store.s, host.metaCtx());
        expect(stockCap).not.toContain("2.2 ms");
        expect(stockCap).not.toContain("Fig. 4");
        expect(stockCap).toContain("33.13 ms");
        expect(stockCap).toContain("5.6 ms");
        expect(stockCap).toContain("+1 <b>forward</b>");
        const stockHead1 = host.active!.describeObject!("head", 1, store.s, host.metaCtx())!;
        expect(stockHead1.title).toContain("forward");
        const stockTRead = miniDoc.querySelector(".tread")!.textContent!;
        expect(stockTRead).toContain("Stage 2/2");
        expect(stockTRead).toContain("33.13 ms round");
        expect(stockTRead).not.toMatch(/\d+\.\d+\s*\/\s*33\.13 ms/);

        // Vocab bonus node:16 + timeDisplay without fabricated elapsed ms
        store.applyPreset("turbo-v3");
        store.set({ scene: "vocab" });
        const vocabMod = (await host.mount("vocab", 0))!;
        const vBonus = vocabMod.describeObject!("nodes", 16, store.s, host.metaCtx())!;
        expect(vBonus.title).toContain("+1");
        expect(vBonus.title).toContain(",");
        const vTd = vocabMod.timeDisplay!(host.plan.stages[0]!.t0, store.s, host.metaCtx())!;
        expect(vTd).toContain("35.48 ms round");
        expect(vTd).not.toMatch(/\d+\.\d+\s*\/\s*35\.48 ms/);

        // 3. Guided Story Ch 2 (Fused Metal R=1 dispatches, no 2nd token) vs Ch 3 (DFlash 2 R=8 tree) vs Ch 4 (R=8 run_tile<V>)
        expect(STORY_CHAPTERS[1]!.preset).toBe("fused");
        expect(STORY_CHAPTERS[1]!.scene).toBe("scratch");
        expect(STORY_CHAPTERS[2]!.preset).toBe("dflash2");
        expect(STORY_CHAPTERS[2]!.scene).toBe("pipeline");
        expect(STORY_CHAPTERS[3]!.preset).toBe("dflash2");
        expect(STORY_CHAPTERS[3]!.scene).toBe("moe-cube");
        expect(STORY_CHAPTERS[3]!.opts?.["moe-cube.scale"]).toBe("toy");
      } finally {
        hud.dispose();
        store.dispose();
      }
    });
  });
});

describe("Guided phase evidence and navigation", () => {
  it("mounts every paired and rejected state with both lenses without WebGL", async () => {
    expect(PHASES).toHaveLength(6);
    expect(PHASES.flatMap(p => p.states)).toHaveLength(17);
    expect(PHASES.flatMap(p => p.lenses)).toHaveLength(12);
    let mounts = 0;
    for (const p of PHASES) {
      for (const st of p.states) {
        expect(st.metrics.length).toBeGreaterThan(0);
        for (const metric of st.metrics) {
          expect(metric.label && metric.value).toBeTruthy();
          expect(["measured", "derived"]).toContain(metric.kind);
        }
        for (const lens of p.lenses) {
          const store = new Store(`#phase=${p.id}&side=${st.id}&lens=${lens.id}`);
          const host = new SceneHost(null, store, SCENES.load);
          const mod = (await host.mount(store.s.scene, 0))!;
          expect(mod.id).toBe(lens.scene);
          expect(mod.views[store.s.viewIdx!]?.name).toBeTruthy();
          const meta = host.metaCtx();
          const eq = mod.equation?.(host.t, store.s, meta);
          expect(eq?.label && eq.html).toBeTruthy();
          const objects = mod.objects?.(store.s, meta) ?? [];
          expect(objects.length).toBeGreaterThan(0);
          for (const obj of objects) {
            const desc = mod.describeObject?.(obj.field, obj.index, store.s, meta);
            expect(desc?.rows.length, `${p.id} ${st.id} ${lens.id} ${obj.label}`).toBeGreaterThan(0);
          }
          host.dispose();
          store.dispose();
          mounts++;
        }
      }
    }
    expect(mounts).toBe(34);
  });

  it("cycles each architecture slice through the phases that use it", () => {
    expect(CAKE_SLICES).toHaveLength(5);
    for (const slice of CAKE_SLICES) {
      for (const p of PHASES) {
        const idx = slice.phases.indexOf(p.id);
        expect(p.activeSlices.includes(slice.id)).toBe(idx >= 0);
        expect(nextPhaseForSlice(slice.id, p.id)).toBe(slice.phases[(idx + 1) % slice.phases.length]);
      }
    }
  });

  it("refreshes label positions on a paused stage after the card changes size", async () => {
    await withMiniDom(async () => {
      const store = new Store("");
      let redraws = 0;
      const engine = { markDirty: () => redraws++ } as unknown as SceneCtx["engine"];
      const host = new SceneHost(engine, store, SCENES.load);
      host.invalidateBlockers();
      expect(redraws).toBe(1);
      store.dispose();
    });
  });

  it("connects the shell to the comparison keys, token example, drawer, fold and Sandbox", async () => {
    await withMiniDom(async (doc, root) => {
      const store = new Store("");
      const host = new SceneHost(null, store, SCENES.load);
      const hud = new Hud(root, store, host, null, SCENES.titles);
      let layouts = 0;
      const phaseShell = new PhaseShell(root, store, host, hud, () => layouts++);
      const key = createGlobalKeyHandler({ store, host, hud, engine: null, phaseShell });
      const press = (keyName: string) => key({ key: keyName, preventDefault() {} } as KeyboardEvent);
      store.subscribe((s, ch) => {
        host.recompute(s);
        phaseShell.onState(s, ch);
        phaseShell.frame();
      });
      const mount = async () => phaseShell.setScene((await host.mount(store.s.scene))!);
      await mount();
      expect(doc.querySelector(".phase-metrics")!.textContent).toContain("30.20 tok/s");
      expect(doc.querySelector(".phase-eq-math")!.innerHTML).toBeTruthy();
      doc.querySelector(".phase-fold")!.click();
      expect(phaseShell.isFolded()).toBe(true);
      expect(layouts).toBe(1);
      doc.querySelector(".phase-fold")!.click();
      press("]");
      expect(store.s.phase).toBe(2);
      expect(doc.querySelector(".phase-tokflow")!.textContent).toContain("+1 bonus");
      press("b");
      expect(doc.querySelector(".phase-tokflow")!.textContent).toContain("1 target token");
      press("[");
      expect(store.s.phase).toBe(1);
      press("4");
      await mount();
      doc.querySelector('.phase-ctls [data-v="6"]')!.click();
      doc.querySelector(".phase-compare button")!.dispatchEvent({ type: "keydown", key: "End" });
      expect(store.s.phaseSide).toBe("broad8");
      expect(doc.activeElement?.getAttribute("aria-checked")).toBe("true");
      press("B");
      expect(store.s.phaseSide).toBe("after");
      expect(store.s.opts["attn-pack.pass"]).toBe("2");
      doc.querySelector(".phase-objects button")!.click();
      expect(store.s.pinKey).toBeTruthy();
      phaseShell.toggleDrawer(true);
      press("Escape");
      expect(phaseShell.isDrawerOpen()).toBe(false);
      expect(store.s.pinKey).toBeTruthy();
      press("Escape");
      expect(store.s.pinKey).toBeUndefined();
      press("s");
      expect(store.s.mode).toBe("sandbox");
      press("S");
      expect(store.s.mode).toBe("phase");
      phaseShell.dispose();
      hud.dispose();
      host.dispose();
      store.dispose();
    });
  });
});
