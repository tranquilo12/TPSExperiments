import * as THREE from "three";
import "./ui/styles.css";
import { Engine } from "./core/engine";
import { SceneHost } from "./core/host";
import { Store, type Key, type State } from "./core/state";
import { theme } from "./core/theme";
import { type SceneId } from "./scenes/manifest";
import { SCENES } from "./scenes/registry";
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
let hud: Hud;

async function mount(id: SceneId, fly = 900) {
  const mod = await host.mount(id, fly);
  if (mod) {
    if (store.s.viewIdx !== undefined && (store.s.viewIdx < 0 || store.s.viewIdx >= mod.views.length)) {
      store.set({ viewIdx: undefined });
    }
    if (store.s.tMs !== undefined && !store.s.playing && store.s.tMs !== host.t) {
      store.set({ tMs: host.t });
    }
    hud.setScene(mod);
    hud.applyPinKey(store.s.pinKey);
    hud.frame();
  }
}

store.subscribe((s: State, ch: Set<Key>) => {
  if (ch.has("theme")) theme.set(s.theme);
  if (ch.has("proj") && engine) engine.setProjection(s.proj, true);
  if (CFG.some((k) => ch.has(k))) host.recompute(s);
  if (ch.has("scene")) {
    void mount(s.scene);
    return;
  }
  host.sync(s, ch);
  if (ch.has("opts") || CFG.some((k) => ch.has(k))) host.updateWindow(s);
  if (ch.has("tMs")) {
    if (s.tMs !== undefined) host.seek(s.tMs);
    else if (!s.playing) host.seek(host.window[0]);
  } else if (ch.has("opts") && !s.playing) {
    host.seek(host.t);
  }
  if (s.tMs !== undefined && !s.playing && (ch.has("opts") || CFG.some((k) => ch.has(k))) && host.t !== s.tMs) {
    store.set({ tMs: host.t });
  }
  if (ch.has("pinKey")) hud.applyPinKey(s.pinKey);
  if (ch.has("viewIdx") && host.active && engine) {
    const v = host.active.views[s.viewIdx ?? 0] ?? host.active.views[0];
    if (v) engine.flyTo(v.pos, v.target, 500, v.bounds);
  }
  hud.frame();
});

hud = new Hud(document.getElementById("app")!, store, host, engine, SCENES.titles);
if (webglErr) hud.showFallback(webglErr);
void mount(store.s.scene, 0).then(() => {
  hud.onState(store.s, null);
  hud.frame();
});

// Single shared ResizeObserver tracks dynamic panel heights & free stage rect
const measure = () => {
  const W = window.innerWidth;
  const H = window.innerHeight;
  const q = (sel: string) => document.querySelector(sel) as HTMLElement | null;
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
};

const obs = new ResizeObserver(measure);
obs.observe(document.body);
for (const sel of [".top", ".cap", ".rail", ".bottom"]) {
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
    hud.frame();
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
      hud.frame();
    }
  };
  noGlRaf = requestAnimationFrame(stepNoGl);
}

const onKeyDown = createGlobalKeyHandler({ store, host, hud, engine });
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
      set: (p: Partial<State>) => store.set(p),
      preset: (id: Parameters<Store["applyPreset"]>[0]) => store.applyPreset(id),
      startStory: (idx = 0) => hud.startStory(idx),
      stopStory: () => hud.stopStory(),
      storyIndex: () => hud.storyIndex(),
      mount,
      info: () => ({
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
  hud.dispose();
  host.dispose();
  engine?.dispose();
  store.dispose();
});
