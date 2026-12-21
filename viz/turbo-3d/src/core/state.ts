import { CONTROL_SCHEMAS, type Config, type Dcut } from "../data/profiles";
import { getPhase, getPhaseLens, getPhaseState, type PhaseId } from "../data/phases";
import { PRESETS, type PresetId } from "../data/presets";
import { SCENE_ORDER, type SceneId } from "../scenes/manifest";
import type { ThemeName } from "./theme";

export type AppMode = "phase" | "sandbox";

export interface State extends Config {
  mode: AppMode;
  phase: PhaseId;
  phaseSide: string;
  phaseLens: string;
  scene: SceneId;
  preset: PresetId;
  explode: number;
  after: boolean;
  theme: ThemeName;
  proj: "persp" | "ortho";
  playing: boolean;
  speed: number;
  opts: Record<string, string>; // scene options, key "<scene>.<option>"
  viewIdx?: number; // saved camera preset index for shareable URLs
  pinKey?: string; // saved "<field>:<index>" pinned object for shareable URLs
  tMs?: number; // saved clock timestamp (when paused/shared)
}

export type Key = keyof State;
type Listener = (s: State, changed: Set<Key>) => void;

const hasWindow = typeof window !== "undefined";
const prefersDark = () =>
  hasWindow && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: dark)").matches
    : false;
const prefersReducedMotion = () =>
  hasWindow && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
    : false;

export function phaseStatePatch(phaseId: PhaseId, sideId?: string, lensId?: string): Partial<State> {
  const phase = getPhase(phaseId);
  const st = getPhaseState(phase, sideId);
  const lens = getPhaseLens(phase, lensId);
  const opts = { ...lens.opts, ...st.optsPatch };
  if (lens.scene === "pipeline" && lens.pipelineFocus) opts["pipeline.focus"] = lens.pipelineFocus;
  if (lens.scene === "attn-pack" && opts["attn-pack.layer"]) {
    opts["attn-pack.pass"] ??= opts["attn-pack.layer"] === "6" ? "2" : "1";
  }
  return {
    ...PRESETS[st.preset].config, ...st.configPatch,
    mode: "phase", phase: phase.id, phaseSide: st.id, phaseLens: lens.id,
    preset: st.preset, after: st.after, scene: lens.scene,
    explode: lens.explode ?? 0.25, viewIdx: lens.viewIdx ?? 0, opts,
  };
}

const SANDBOX_BASE: State = {
  mode: "sandbox",
  phase: 1,
  phaseSide: "before",
  phaseLens: "overview",
  ...PRESETS["turbo-v3"].config,
  scene: "pipeline",
  preset: "turbo-v3",
  explode: 0.35,
  after: true,
  theme: prefersDark() ? "dark" : "light",
  proj: "persp",
  playing: !prefersReducedMotion(),
  speed: 1,
  opts: {},
  viewIdx: undefined,
  pinKey: undefined,
  tMs: undefined,
};

export const DEFAULT_STATE: State = {
  ...SANDBOX_BASE,
  ...phaseStatePatch(1),
  playing: false,
};

const ONE_OF = <T extends string>(v: string | undefined, allowed: readonly T[], d: T): T =>
  v !== undefined && (allowed as readonly string[]).includes(v) ? (v as T) : d;

const ALLOWED_WL = CONTROL_SCHEMAS.workload.options.map((o) => o.v);
const ALLOWED_DCUT = CONTROL_SCHEMAS.dcut.options.map((o) => o.v);
const ALLOWED_ATTN = CONTROL_SCHEMAS.attn.options.map((o) => o.v);
const ALLOWED_SL = CONTROL_SCHEMAS.shortlist.options.map((o) => o.v);
const ALLOWED_L2023 = CONTROL_SCHEMAS.l2023.options.map((o) => o.v);

export function parseDcutInput(raw: string | undefined, fallback: Dcut): Dcut {
  if (!raw) return fallback;
  if (ALLOWED_DCUT.includes(raw as Dcut)) return raw as Dcut;
  return fallback;
}

export function fromHashString(hashStr: string, base: State = DEFAULT_STATE): Partial<State> {
  const h = new URLSearchParams(hashStr.replace(/^#/, ""));
  const g = (k: string) => h.get(k) ?? undefined;
  const out: Partial<State> = {};

  const mode = g("mode");
  const legacy = ["scene", "preset", "ab", "R", "wl", "dcut", "attn", "sl", "l20"];
  if (mode === "phase" || (mode === undefined && h.has("phase"))) {
    const phase = getPhase(Number(g("phase")));
    Object.assign(out, phaseStatePatch(phase.id, g("side"), g("lens")), { playing: false });
  } else if (mode === "sandbox" || legacy.some((k) => h.has(k)) || [...h.keys()].some((k) => k.startsWith("o."))) {
    out.mode = "sandbox";
    if (base.mode === "phase") base = SANDBOX_BASE;
    if (h.has("scene")) out.scene = ONE_OF(g("scene"), SCENE_ORDER, base.scene);
    if (h.has("preset")) {
      const id = ONE_OF(g("preset"), Object.keys(PRESETS) as PresetId[], base.preset);
      out.preset = id;
      Object.assign(out, PRESETS[id].config);
      out.after = PRESETS[id].tier === "turbo";
    }
    if (h.has("ab")) out.after = g("ab") !== "before";
  }

  const rawExplode = g("explode");
  if (rawExplode !== undefined) {
    const n = Number(rawExplode);
    if (Number.isFinite(n)) out.explode = Math.min(1, Math.max(0, n));
  }

  const rawR = g("R");
  if (rawR !== undefined) {
    const n = Number(rawR);
    // Correctly clamp R=0 to 1 rather than treating 0 as falsy and defaulting to 8!
    if (Number.isFinite(n)) {
      out.R = Math.min(CONTROL_SCHEMAS.R.max, Math.max(CONTROL_SCHEMAS.R.min, Math.round(n)));
    }
  }

  if (g("wl") !== undefined) out.workload = ONE_OF(g("wl"), ALLOWED_WL, out.workload ?? base.workload);
  if (g("dcut") !== undefined) out.dcut = parseDcutInput(g("dcut"), out.dcut ?? base.dcut);
  if (g("attn") !== undefined) out.attn = ONE_OF(g("attn"), ALLOWED_ATTN, out.attn ?? base.attn);
  if (g("sl") !== undefined) out.shortlist = ONE_OF(g("sl"), ALLOWED_SL, out.shortlist ?? base.shortlist);
  if (g("l20") !== undefined) out.l2023 = ONE_OF(g("l20"), ALLOWED_L2023, out.l2023 ?? base.l2023);
  if (g("theme") !== undefined) out.theme = ONE_OF<ThemeName>(g("theme"), ["light", "dark"], base.theme);
  if (g("proj") !== undefined) out.proj = ONE_OF(g("proj"), ["persp", "ortho"] as const, "persp");
  if (g("speed") !== undefined) out.speed = Number(ONE_OF(g("speed"), ["0.25", "1", "2"] as const, "1"));
  if (g("v") !== undefined) {
    const vn = Number(g("v"));
    if (Number.isInteger(vn) && vn >= 0 && vn < 16) out.viewIdx = vn;
  }
  if (g("t") !== undefined) {
    const tn = Number(g("t"));
    if (Number.isFinite(tn) && tn >= 0 && tn < 1000) {
      out.tMs = tn;
      out.playing = false;
    }
  }
  if (g("pin") !== undefined) {
    const pv = g("pin")!;
    if (/^[a-zA-Z0-9_-]{1,32}:\d{1,4}$/.test(pv)) out.pinKey = pv;
  }

  const opts: Record<string, string> = out.opts ?? {};
  const validScenePrefix = new Set<string>(SCENE_ORDER);
  h.forEach((v, k) => {
    if (!k.startsWith("o.")) return;
    const key = k.slice(2);
    const dot = key.indexOf(".");
    if (dot <= 0) return;
    const scenePart = key.slice(0, dot);
    if (!validScenePrefix.has(scenePart)) return;
    if (/^[a-zA-Z0-9_.-]{1,48}$/.test(key) && /^[a-zA-Z0-9_.-]{1,32}$/.test(v)) {
      opts[key] = v;
    }
  });
  if (Object.keys(opts).length) out.opts = opts;
  return out;
}

export function toHashString(s: State): string {
  const p = new URLSearchParams();
  const phase = s.mode === "phase" ? phaseStatePatch(s.phase, s.phaseSide, s.phaseLens) : undefined;
  if (phase) {
    p.set("mode", "phase");
    p.set("phase", String(s.phase));
    p.set("side", s.phaseSide);
    p.set("lens", s.phaseLens);
    if (s.explode !== phase.explode) p.set("explode", String(s.explode));
  } else {
    p.set("scene", s.scene);
    p.set("preset", s.preset);
    p.set("explode", s.explode.toFixed(2));
    p.set("ab", s.after ? "after" : "before");
  }
  const pc = phase ?? PRESETS[s.preset].config;
  if (s.R !== pc.R) p.set("R", String(s.R));
  if (s.workload !== pc.workload) p.set("wl", s.workload);
  if (s.dcut !== pc.dcut) p.set("dcut", s.dcut);
  if (s.attn !== pc.attn) p.set("attn", s.attn);
  if (s.shortlist !== pc.shortlist) p.set("sl", s.shortlist);
  if (s.l2023 !== pc.l2023) p.set("l20", s.l2023);
  p.set("theme", s.theme);
  if (s.proj !== "persp") p.set("proj", s.proj);
  if (s.speed !== 1) p.set("speed", String(s.speed));
  if (s.viewIdx !== undefined && (phase ? s.viewIdx !== phase.viewIdx : s.viewIdx > 0)) p.set("v", String(s.viewIdx));
  if (s.pinKey) p.set("pin", s.pinKey);
  if (s.tMs !== undefined && s.tMs >= 0) p.set("t", String(s.tMs));
  for (const [k, v] of Object.entries(s.opts)) {
    if (phase?.opts?.[k] !== v) p.set(`o.${k}`, v);
  }
  return "#" + p.toString().replace(/%2C/g, ",");
}

function stateFromParsed(parsed: Partial<State>): State {
  if (parsed.mode === "sandbox") {
    return {
      ...SANDBOX_BASE, ...parsed, opts: parsed.opts ?? {},
      playing: parsed.tMs === undefined && !prefersReducedMotion(),
    };
  }
  const opts = parsed.mode === "phase" ? parsed.opts ?? {} : { ...DEFAULT_STATE.opts, ...parsed.opts };
  return { ...DEFAULT_STATE, ...parsed, opts };
}

export function mergeHashNavigation(_current: State, rawHash: string): State {
  return stateFromParsed(fromHashString(rawHash));
}

export class Store {
  s: State;
  userSetTheme = false;
  private listeners = new Set<Listener>();
  private hashTimer = 0;
  private cleanupFns: (() => void)[] = [];

  constructor(initialHash?: string) {
    const rawHash = initialHash ?? (hasWindow ? location.hash : "");
    const parsed = fromHashString(rawHash, DEFAULT_STATE);
    if (parsed.theme !== undefined) this.userSetTheme = true;
    this.s = stateFromParsed(parsed);

    if (hasWindow) {
      const onHashChange = () => this.applyHash(location.hash);
      window.addEventListener("hashchange", onHashChange);
      this.cleanupFns.push(() => window.removeEventListener("hashchange", onHashChange));

      if (typeof window.matchMedia === "function") {
        const mq = window.matchMedia("(prefers-color-scheme: dark)");
        const onColorChange = (e: MediaQueryListEvent) => {
          if (!this.userSetTheme) this.set({ theme: e.matches ? "dark" : "light" });
        };
        mq.addEventListener("change", onColorChange);
        this.cleanupFns.push(() => mq.removeEventListener("change", onColorChange));
      }
    }
  }

  applyHash(rawHash: string) {
    const fullNext = mergeHashNavigation(this.s, rawHash);
    if (
      toHashString(fullNext) !== toHashString(this.s) ||
      fullNext.playing !== this.s.playing ||
      fullNext.tMs !== this.s.tMs ||
      fullNext.pinKey !== this.s.pinKey ||
      fullNext.viewIdx !== this.s.viewIdx
    ) {
      this.set(fullNext);
    }
  }

  set(patch: Partial<State>) {
    if (patch.theme !== undefined) this.userSetTheme = true;
    const changed = new Set<Key>();
    for (const k of Object.keys(patch) as Key[]) {
      const a = this.s[k];
      const b = patch[k];
      if (k === "opts" ? JSON.stringify(a) !== JSON.stringify(b) : a !== b) changed.add(k);
    }
    if (!changed.size) return;
    this.s = { ...this.s, ...patch };
    for (const l of this.listeners) l(this.s, changed);
    if (hasWindow) {
      clearTimeout(this.hashTimer);
      this.hashTimer = window.setTimeout(() => {
        const h = toHashString(this.s);
        if (h !== location.hash) history.replaceState(null, "", h);
      }, 150);
    }
  }

  applyPhase(phaseId: PhaseId, sideId?: string, lensId?: string) {
    const phase = getPhase(phaseId);
    const st = getPhaseState(phase, sideId);
    const lens = getPhaseLens(phase, lensId);
    const sameViewFlip = this.s.mode === "phase" && this.s.phase === phase.id &&
      this.s.phaseLens === lens.id && this.s.scene === lens.scene;
    const patch = phaseStatePatch(phase.id, st.id, lens.id);
    if (sameViewFlip) {
      patch.explode = this.s.explode;
      patch.viewIdx = this.s.viewIdx;
      patch.playing = this.s.playing;
      const opts = { ...this.s.opts };
      // Discard the previous arm's variant when the new arm has no override.
      for (const key of Object.keys(getPhaseState(phase, this.s.phaseSide).optsPatch ?? {})) delete opts[key];
      patch.opts = { ...patch.opts, ...opts, ...st.optsPatch };
    } else {
      patch.playing = false;
      patch.tMs = undefined;
      patch.pinKey = undefined;
    }
    this.set(patch);
  }

  setMode(mode: AppMode) {
    if (mode === "phase") {
      this.applyPhase(this.s.phase, this.s.phaseSide, this.s.phaseLens);
    } else {
      const opts = { ...this.s.opts };
      delete opts["pipeline.focus"];
      this.set({ mode, opts });
    }
  }

  applyPreset(id: PresetId) {
    const p = PRESETS[id];
    this.set({ preset: id, ...p.config, after: p.tier === "turbo" });
  }

  resetToPreset() {
    this.applyPreset(this.s.preset);
  }

  opt(scene: SceneId, key: string, def: string): string {
    return this.s.opts[`${scene}.${key}`] ?? def;
  }
  setOpt(scene: SceneId, key: string, v: string) {
    this.set({ opts: { ...this.s.opts, [`${scene}.${key}`]: v } });
  }

  validateSceneOpts(scene: SceneId, options: { key: string; values: readonly { v: string }[]; def: string }[]) {
    if (!options.length) return;
    const next = { ...this.s.opts };
    let dirty = false;
    for (const o of options) {
      const fullKey = `${scene}.${o.key}`;
      const cur = next[fullKey];
      const isLayerOpt = o.key === "layer" && cur !== undefined && /^\d+$/.test(cur) && Number(cur) >= 0 && Number(cur) < 24;
      const isPassOpt = o.key === "pass" && (cur === "1" || cur === "2" || cur === "3");
      if (cur !== undefined && !isLayerOpt && !isPassOpt && !o.values.some((x) => x.v === cur)) {
        next[fullKey] = o.def;
        dirty = true;
      }
    }
    if (dirty) this.set({ opts: next });
  }

  subscribe(l: Listener) {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  dispose() {
    clearTimeout(this.hashTimer);
    for (const fn of this.cleanupFns) fn();
    this.cleanupFns = [];
    this.listeners.clear();
  }
}

export function config(s: State): Config {
  return { R: s.R, workload: s.workload, dcut: s.dcut, attn: s.attn, shortlist: s.shortlist, l2023: s.l2023 };
}
