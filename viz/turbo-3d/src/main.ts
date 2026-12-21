import * as THREE from "three";
import "./ui/styles.css";
import { Engine } from "./core/engine";
import { SceneHost } from "./core/host";
import { Store, type AppMode, type Key, type State } from "./core/state";
import { theme } from "./core/theme";
import { type SceneId } from "./scenes/manifest";
import { SCENES } from "./scenes/registry";
import type { PhaseId } from "./data/phases";
import { PhaseShell } from "./ui/phaseShell";
import { Hud } from "./ui/hud";
import { createGlobalKeyHandler } from "./ui/shortcuts";

const store = new Store();
theme.set(store.s.theme);

const stageEl = document.getElementById("stage")!;
let engine: Engine | null = null;
let webglErr: string | null = null;

try {
  engine = new Engine(stageEl);
  engine.setProjection(store.s.proj, false);
  engine.isPlaying = () => store.s.playing;
} catch (err) {
  webglErr = err instanceof Error ? err.message : "WebGL context unavailable";
}

const host = new SceneHost(engine, store, SCENES.load);
const CFG: Key[] = ["preset", "R", "workload", "dcut", "attn", "shortlist", "l2023", "after"];
const app = document.getElementById("app")!;
function syncMode() {
  app.classList.toggle("mode-phase", store.s.mode === "phase");
  app.classList.toggle("mode-sandbox", store.s.mode === "sandbox");
}
syncMode();

function frame() {
  hud.frame(); // Only the inspector needs updates in phase mode.
  if (store.s.mode === "phase") phaseShell.frame();
}

async function mount(id: SceneId, fly = 900, opts?: { preserveCamera?: boolean }) {
  const mod = await host.mount(id, fly, opts);
  if (mod) {
    if (store.s.viewIdx !== undefined && (store.s.viewIdx < 0 || store.s.viewIdx >= mod.views.length)) {
      store.set({ viewIdx: undefined });
    }
    if (store.s.tMs !== undefined && !store.s.playing && store.s.tMs !== host.t) {
      store.set({ tMs: host.t });
    }
    hud.setScene(mod);
    if (store.s.mode === "phase") phaseShell.setScene(mod);
    hud.applyPinKey(store.s.pinKey);
    frame();
  }
}

store.subscribe((s: State, ch: Set<Key>) => {
  if (ch.has("mode")) syncMode();
  if (ch.has("theme")) theme.set(s.theme);
  if (ch.has("proj") && engine) engine.setProjection(s.proj, true);
  if (CFG.some((k) => ch.has(k))) host.recompute(s);
  if (s.mode === "phase" || ch.has("mode")) phaseShell.onState(s, ch);
  if (ch.has("mode")) measure();
  const preserveCamera = s.mode === "phase" && ch.has("phaseSide") && !ch.has("mode") &&
    !ch.has("phase") && !ch.has("phaseLens") && !ch.has("viewIdx");
  if (ch.has("scene")) {
    void mount(s.scene, 900, { preserveCamera });
    return;
  }
  // A lazy scene import can still be pending after a second input.
  if (host.active?.id !== s.scene) return;
  host.sync(s, ch);
  if (s.mode === "phase" && ch.has("mode")) phaseShell.setScene(host.active);
  if (ch.has("opts") || CFG.some((k) => ch.has(k))) host.updateWindow(s);
  const newLens = s.mode === "phase" && (ch.has("phase") || ch.has("phaseLens") || ch.has("mode"));
  if (ch.has("tMs") || newLens) {
    if (s.tMs !== undefined) host.seek(s.tMs);
    else if (!s.playing) host.seek(host.window[0]);
  } else if (ch.has("opts") && !s.playing) {
    host.seek(host.t);
  }
  if (s.tMs !== undefined && !s.playing && (ch.has("opts") || CFG.some((k) => ch.has(k))) && host.t !== s.tMs) {
    store.set({ tMs: host.t });
  }
  if (ch.has("pinKey")) hud.applyPinKey(s.pinKey);
  if (engine && (preserveCamera || ch.has("viewIdx") || ch.has("phase") || ch.has("phaseLens"))) {
    const v = host.active.views[s.viewIdx ?? 0] ?? host.active.views[0];
    if (preserveCamera) {
      if (engine.isCameraSettled) engine.updateViewBoundsOnly(v?.bounds);
    } else if (v) engine.flyTo(v.pos, v.target, 500, v.bounds);
  }
  frame();
});

const hud = new Hud(app, store, host, engine, SCENES.titles);
const phaseShell = new PhaseShell(app, store, host, hud, measure);
if (webglErr) hud.showFallback(webglErr);
void mount(store.s.scene, 0).then(() => {
  hud.onState(store.s, null);
  frame();
});

// Single shared ResizeObserver tracks dynamic panel heights & free stage rect
function measure() {
  const W = window.innerWidth;
  const H = window.innerHeight;
  const q = (sel: string) => document.querySelector(sel) as HTMLElement | null;
  if (store.s.mode === "phase") {
    const top = Math.ceil(q(".phase-top")!.getBoundingClientRect().bottom);
    const bottom = Math.ceil(H - q(".phase-play")!.getBoundingClientRect().top);
    const card = q(".phase-card")!.getBoundingClientRect();
    const left = W > 1060 && !app.classList.contains("hud-hidden") && card.width > 0 && !phaseShell.isFolded()
      ? Math.ceil(card.right) + 8 : 0;
    document.documentElement.style.setProperty("--top-h", `${top}px`);
    document.documentElement.style.setProperty("--bottom-h", `${bottom}px`);
    engine?.setInsets({ left, right: 12, top, bottom });
    host.invalidateBlockers();
    return;
  }
  const top = q(".top");
  const bottom = q(".bottom");
  const cap = q(".cap");
  const rail = q(".rail");

  const topH = top ? Math.ceil(top.getBoundingClientRect().bottom) : 56;
  const bottomH = bottom ? Math.ceil(H - bottom.getBoundingClientRect().top) : 136;
  document.documentElement.style.setProperty("--top-h", `${topH}px`);
  document.documentElement.style.setProperty("--bottom-h", `${bottomH}px`);

  const desktop = W > 1140 && !document.getElementById("app")?.classList.contains("hud-hidden");
  const vis = (e: HTMLElement | null) => !!e && getComputedStyle(e).display !== "none";
  const left = desktop && vis(cap) ? cap!.getBoundingClientRect().right : 0;
  const right = desktop && vis(rail) ? W - rail!.getBoundingClientRect().left : 0;
  engine?.setInsets({ left, right, top: topH, bottom: bottomH });
  host.invalidateBlockers();
}

const obs = new ResizeObserver(measure);
obs.observe(document.body);
for (const sel of [".top", ".cap", ".rail", ".bottom", ".phase-top", ".phase-card", ".cake-map", ".phase-play"]) {
  const e = document.querySelector(sel);
  if (e) obs.observe(e);
}
measure();

if (engine) {
  engine.onHover = (hit) => hud.inspect(hit?.info ?? null);
  engine.onClick = (hit) => hud.inspect(hit?.info ?? null, true);
  engine.onContextLost = (lost) => {
    if (lost) hud.showFallback("The browser paused or reset the WebGL context. Restoring automatically when ready…");
    else hud.hideFallback();
  };
  engine.onFrame = (dt) => {
    host.frame(dt, store.s);
    frame();
  };
  engine.start();
}

let noGlRaf = 0;
let noGlLast = 0;
if (!engine && typeof requestAnimationFrame === "function") {
  const stepNoGl = (now: number) => {
    noGlRaf = requestAnimationFrame(stepNoGl);
    const dt = noGlLast ? Math.min(0.1, (now - noGlLast) / 1000) : 0.016;
    noGlLast = now;
    if (store.s.playing) {
      host.frame(dt, store.s);
      frame();
    }
  };
  noGlRaf = requestAnimationFrame(stepNoGl);
}

const onKeyDown = createGlobalKeyHandler({ store, host, hud, engine, phaseShell });
window.addEventListener("keydown", onKeyDown);

// Test hook gated to dev mode or ?debug=1
const debugOn = import.meta.env.DEV || (typeof location !== "undefined" && new URLSearchParams(location.search).has("debug"));
if (debugOn) {
  const probe = (fieldName: string, i: number) => {
    if (!engine) return null;
    for (const f of engine.fields) {
      if (f.name !== fieldName) continue;
      const c = f.center(i).project(engine.camera);
      const r = engine.renderer.domElement.getBoundingClientRect();
      return { x: r.left + ((c.x + 1) / 2) * r.width, y: r.top + ((1 - c.y) / 2) * r.height };
    }
    return null;
  };
  Object.assign(window, {
    __viz: {
      store,
      engine,
      host,
      hud,
      setMode: (mode: AppMode) => store.setMode(mode),
      setPhase: (id: PhaseId, side?: string, lens?: string) => store.applyPhase(id, side, lens),
      setSide: (side: string) => store.applyPhase(store.s.phase, side, store.s.phaseLens),
      setLens: (lens: string) => store.applyPhase(store.s.phase, store.s.phaseSide, lens),
      set: (p: Partial<State>) => store.set(p),
      preset: (id: Parameters<Store["applyPreset"]>[0]) => store.applyPreset(id),
      startStory: (idx = 0) => hud.startStory(idx),
      stopStory: () => hud.stopStory(),
      storyIndex: () => hud.storyIndex(),
      mount,
      info: () => ({
        mode: store.s.mode,
        phase: store.s.phase,
        phaseSide: store.s.phaseSide,
        phaseLens: store.s.phaseLens,
        scene: store.s.scene,
        preset: store.s.preset,
        calls: engine?.drawCalls ?? 0,
        triangles: engine?.renderer.info.render.triangles ?? 0,
        fps: +(engine?.fps ?? 0).toFixed(1),
        frameMs: +(engine?.frameMs ?? 0).toFixed(2),
        fields: engine ? [...engine.fields].map((f) => `${f.name}:${f.n}`) : [],
        camera: engine?.cameraState() ?? null,
        t: +host.t.toFixed(5),
        window: host.window.map((x) => +x.toFixed(5)),
        tele: host.tele.cells.map((c) => `${c.label}=${c.value} [${c.kind}]`),
      }),
      matrixVersions: () => (engine ? [...engine.fields].map((f) => ({ name: f.name, ver: f.mesh.instanceMatrix.version })) : []),
      lineVersions: () => {
        if (!engine) return [];
        const out: { posVer: number; colVer: number; dropped: number }[] = [];
        engine.scene.traverse((obj) => {
          if (obj instanceof THREE.LineSegments) {
            const pos = obj.geometry.getAttribute("position");
            const col = obj.geometry.getAttribute("color");
            if (pos && col) {
              const batch = obj.userData.batch as { dropped?: number } | undefined;
              out.push({ posVer: pos.version, colVer: col.version, dropped: batch?.dropped ?? 0 });
            }
          }
        });
        return out;
      },
      pickAt: (x: number, y: number) => engine?.pickAt(x, y)?.info ?? null,
      tick: (n = 60, dtMs = 16.7) => {
        if (!engine) return 0;
        engine.settleCamera();
        for (let i = 0; i < n; i++) engine.tick(dtMs);
        return engine.drawCalls;
      },
      labels: () =>
        ((host.labels as unknown as { labels: { el: HTMLElement; shown: boolean }[] } | null)?.labels ?? []).map((l) => ({
          text: l.el.textContent,
          shown: l.shown,
          rect: ((r) => [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)])(
            l.el.getBoundingClientRect(),
          ),
        })),
      geoRects: () => host.getGeoRects().map((g) => [Math.round(g.x0), Math.round(g.y0), Math.round(g.x1), Math.round(g.y1)]),
      probe,
      pickField: (name: string, i: number) => {
        const p = probe(name, i);
        return p && engine ? engine.pickAt(p.x, p.y)?.info ?? null : null;
      },
    },
  });
}

window.addEventListener("beforeunload", () => {
  if (noGlRaf) cancelAnimationFrame(noGlRaf);
  window.removeEventListener("keydown", onKeyDown);
  obs.disconnect();
  phaseShell.dispose();
  hud.dispose();
  host.dispose();
  engine?.dispose();
  store.dispose();
});
