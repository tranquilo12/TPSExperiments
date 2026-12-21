import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { BoxField } from "../core/boxfield";
import { fitCameraToBounds } from "../core/engine";
import { LineBatch } from "../core/lines";
import { DEFAULT_STATE, Store, fromHashString, toHashString } from "../core/state";
import { getPhase, getPhaseState } from "../data/phases";
import { PRESETS } from "../data/presets";
import { SCENES } from "../scenes/registry";

describe("URL hash state & BoxField spring sleep behavior", () => {
  it("parses R=0 cleanly to clamped 1 and strips invalid opts", () => {
    const parsed = fromHashString("#scene=moe-cube&R=0&o.moe-cube.layer=21&o.bad_scene.x=1&explode=2");
    expect(parsed.scene).toBe("moe-cube");
    expect(parsed.R).toBe(1); // never falsy-fallbacks to 8!
    expect(parsed.explode).toBe(1);
    expect(parsed.opts).toEqual({ "moe-cube.layer": "21" });
  });

  it("round-trips state cleanly through toHashString / fromHashString including tMs, viewIdx & pinKey", () => {
    const store = new Store("#scene=vocab&preset=turbo-v3&R=12&dcut=0.25&theme=dark&ab=before&t=12.45&v=2&pin=nodes:5");
    expect(store.s.scene).toBe("vocab");
    expect(store.s.R).toBe(12);
    expect(store.s.dcut).toBe("0.25");
    expect(store.s.theme).toBe("dark");
    expect(store.s.after).toBe(false);
    expect(store.s.tMs).toBeCloseTo(12.45, 2);
    expect(store.s.viewIdx).toBe(2);
    expect(store.s.pinKey).toBe("nodes:5");

    const hash = toHashString(store.s);
    const reparsed = { ...DEFAULT_STATE, ...fromHashString(hash, DEFAULT_STATE) };
    expect(reparsed.R).toBe(12);
    expect(reparsed.dcut).toBe("0.25");
    expect(reparsed.after).toBe(false);
    expect(reparsed.tMs).toBeCloseTo(12.45, 2);
    expect(reparsed.viewIdx).toBe(2);
    expect(reparsed.pinKey).toBe("nodes:5");
    store.dispose();
  });

  it("sleeps BoxField springs cleanly after settling and skips matrix rebuild on color-only paint()", () => {
    const bf = new BoxField({ count: 4, name: "test-bf", opaque: true });
    bf.set(0, 1, 2, 3, 4, 5, 6, true);
    bf.alpha(0, 0.8, true);
    bf.update(0.016);
    const v1 = bf.mesh.instanceMatrix.version;

    // Repeated identical calls must NOT wake up or increment GPU buffer versions!
    bf.set(0, 1, 2, 3, 4, 5, 6);
    bf.alpha(0, 0.8);
    expect(bf.isMoving).toBe(false);
    bf.update(0.016);
    bf.update(0.016);
    expect(bf.mesh.instanceMatrix.version).toBe(v1);

    // Color-only paint() must NOT trigger instanceMatrix upload
    bf.paint(0, "teal", "ink", 0.9);
    bf.update(0.016);
    expect(bf.mesh.instanceMatrix.version).toBe(v1);

    // Real spring motion converges and stops incrementing version
    bf.set(0, 5, 2, 3, 4, 5, 6);
    expect(bf.isMoving).toBe(true);
    for (let i = 0; i < 180; i++) bf.update(0.016);
    expect(bf.isMoving).toBe(false);
    const settledVer = bf.mesh.instanceMatrix.version;
    bf.update(0.016);
    expect(bf.mesh.instanceMatrix.version).toBe(settledVer);

    bf.dispose();
  });

  it("avoids Float32 dirty-loop buffer bumps in LineBatch over 60 identical frames", () => {
    const lb = new LineBatch(8);
    const drawOnce = () => {
      lb.begin();
      lb.seg(0, 0, 0, 1.5, 2.5, 0.3, "teal", 0.52);
      lb.end();
    };
    drawOnce();
    const posAttr = lb.obj.geometry.getAttribute("position") as THREE.BufferAttribute;
    const colAttr = lb.obj.geometry.getAttribute("color") as THREE.BufferAttribute;
    const posVer0 = posAttr.version;
    const colVer0 = colAttr.version;

    for (let i = 0; i < 60; i++) drawOnce();
    expect(posAttr.version).toBe(posVer0);
    expect(colAttr.version).toBe(colVer0);

    lb.dispose();
  });

  it("hides BoxField reliably on setVisible(false) even when update() runs 160 frames", () => {
    const bf = new BoxField({ count: 6, name: "vis-test", opaque: false });
    for (let i = 0; i < 6; i++) {
      bf.set(i, i, 0, 0, 1, 1, 1);
      bf.alpha(i, 0.8);
    }
    for (let f = 0; f < 30; f++) bf.update(0.016);
    expect(bf.mesh.count).toBe(6);
    expect(bf.group.visible).toBe(true);

    // Hide while springs are still moving (e.g. Full -> Toy mid-transition!)
    bf.setVisible(false);
    for (let f = 0; f < 160; f++) bf.update(0.016);
    expect(bf.group.visible).toBe(false);
    expect(bf.mesh.visible).toBe(false);
    expect(bf.mesh.count).toBe(0);
    expect((bf.edges?.geometry as { instanceCount: number } | undefined)?.instanceCount).toBe(0);

    // Re-show restores count cleanly (Toy -> Full)
    bf.setVisible(true);
    bf.update(0.016);
    expect(bf.group.visible).toBe(true);
    expect(bf.mesh.visible).toBe(true);
    expect(bf.mesh.count).toBe(6);

    bf.dispose();
  });

  it("serializes and restores paused t=0 and sub-microsecond timestamps losslessly in URL hash state", () => {
    const hashZero = toHashString({ ...DEFAULT_STATE, playing: false, tMs: 0 });
    expect(hashZero).toMatch(/(?:^|[#&])t=0(?:&|$)/);
    const storeZero = new Store(hashZero);
    expect(storeZero.s.playing).toBe(false);
    expect(storeZero.s.tMs).toBe(0);
    storeZero.dispose();

    const exactT = 23.34447426739544;
    const hashExact = toHashString({ ...DEFAULT_STATE, playing: false, tMs: exactT });
    const parsedExact = fromHashString(hashExact, DEFAULT_STATE);
    expect(parsedExact.tMs).toBe(exactT);
  });

  it("frames all Pipeline drafter, layer, and head geometry inside free stage across all 5 viewports", async () => {
    const mod = (await SCENES.load("pipeline"))();
    const overview = mod.views[0]!;
    expect(overview.bounds).toBeDefined();

    const viewports = [
      { name: "1440x900", w: 1440, h: 900, insets: { left: 312, right: 266, top: 62, bottom: 136 } },
      { name: "1280x800", w: 1280, h: 800, insets: { left: 312, right: 266, top: 62, bottom: 136 } },
      { name: "1024x768", w: 1024, h: 768, insets: { left: 0, right: 0, top: 94, bottom: 186 } },
      { name: "768x1024", w: 768, h: 1024, insets: { left: 0, right: 0, top: 94, bottom: 186 } },
      { name: "390x844", w: 390, h: 844, insets: { left: 0, right: 0, top: 100, bottom: 236 } },
    ];

    const pointsX = [-15.6, -15.05, -14.5, -13.95, -13.4, -12.3, -9.8, 0, 9.8, 11.6, 13.6];
    for (const vp of viewports) {
      const camPos = fitCameraToBounds(overview.pos, overview.target, overview.bounds!, vp.w, vp.h, vp.insets, 32);
      const cam = new THREE.PerspectiveCamera(32, vp.w / vp.h, 0.1, 2000);
      const dx = -(vp.insets.left - vp.insets.right) / 2;
      const dy = -(vp.insets.top - vp.insets.bottom) / 2;
      cam.setViewOffset(vp.w, vp.h, dx, dy, vp.w, vp.h);
      cam.position.copy(camPos);
      cam.lookAt(overview.target[0], overview.target[1], overview.target[2]);
      cam.updateProjectionMatrix();
      cam.updateMatrixWorld();

      for (const px of pointsX) {
        const p = new THREE.Vector3(px, 0, 0).project(cam);
        const cssX = ((p.x + 1) / 2) * vp.w;
        const cssY = ((1 - p.y) / 2) * vp.h;
        expect(cssX, `${vp.name} x=${px} cssX=${cssX}`).toBeGreaterThanOrEqual(vp.insets.left + 2);
        expect(cssX, `${vp.name} x=${px} cssX=${cssX}`).toBeLessThanOrEqual(vp.w - vp.insets.right - 2);
        expect(cssY, `${vp.name} x=${px} cssY=${cssY}`).toBeGreaterThanOrEqual(vp.insets.top + 2);
        expect(cssY, `${vp.name} x=${px} cssY=${cssY}`).toBeLessThanOrEqual(vp.h - vp.insets.bottom - 2);
      }
    }
  });
});

describe("Guided phases and legacy Sandbox links", () => {
  it("opens the stock single-row run at rest and keeps presentation-only hashes in Phase 1", () => {
    for (const hash of ["", "#theme=dark&proj=ortho", "#mode=phase&phase=99&side=missing&lens=missing"]) {
      const store = new Store(hash);
      expect(store.s).toMatchObject({
        mode: "phase", phase: 1, phaseSide: "before", phaseLens: "overview", scene: "pipeline",
        preset: "stock", R: 1, after: false, explode: 0.25, playing: false, viewIdx: 0,
        opts: { "pipeline.focus": "overhead" },
      });
      const st = getPhaseState(getPhase(store.s.phase), store.s.phaseSide);
      expect(st.label).toBe("Stock MLX · R=1");
      expect(st.metrics[0]?.value).toBe("30.20 tok/s");
      store.dispose();
    }
  });

  it("uses the Sandbox base for legacy links and clears phase options on hash navigation", () => {
    const store = new Store("");
    for (const hash of ["#scene=pipeline&preset=turbo-v3", "#scene=pipeline", "#mode=sandbox", "#ab=after"]) {
      store.applyHash(hash);
      expect(store.s).toMatchObject({ ...PRESETS["turbo-v3"].config, mode: "sandbox", preset: "turbo-v3", playing: true });
      expect(store.s.opts).toEqual({});
      expect(store.s.viewIdx).toBeUndefined();
      expect(toHashString(store.s)).toBe(`#scene=pipeline&preset=turbo-v3&explode=0.35&ab=after&theme=${store.s.theme}`);
      store.applyHash("");
      expect(store.s).toEqual(DEFAULT_STATE);
    }
    store.applyHash("#o.moe-cube.scale=toy&t=0");
    expect(store.s.mode).toBe("sandbox");
    expect(store.s.playing).toBe(false);
    expect(store.s.opts).toEqual({ "moe-cube.scale": "toy" });
    store.dispose();
  });

  it("round-trips phase links, exact clocks, a zero camera override and only nondefault options", () => {
    const store = new Store("#mode=phase&phase=4&side=k8&lens=attn&t=10.5&pin=slabs:3");
    expect(store.s).toMatchObject({
      mode: "phase", phase: 4, phaseSide: "k8", phaseLens: "attn", scene: "attn-pack",
      playing: false, tMs: 10.5, pinKey: "slabs:3", attn: "k8",
    });
    expect(store.s.opts).toEqual({ "attn-pack.layer": "3", "attn-pack.pass": "1" });
    const hash = toHashString(store.s);
    expect(hash).toMatch(/^#mode=phase&phase=4&side=k8&lens=attn&theme=/);
    expect(hash).not.toContain("o.attn-pack");
    store.applyHash("#phase=2");
    expect(store.s.opts).toEqual({ "pipeline.focus": "drafter" });
    store.applyHash(hash);
    expect(toHashString(store.s)).toBe(hash);
    store.applyHash("#phase=4&lens=head&v=0&explode=0.123&R=12&speed=2&proj=ortho&dcut=0.25&t=0");
    expect(toHashString(store.s)).toContain("&v=0");
    expect(new Store(toHashString(store.s)).s).toEqual(store.s);
    store.dispose();
  });

  it("retains user controls on the same lens, and resets the camera and clock on a lens change", () => {
    const store = new Store("");
    for (const [id, lens, opts] of [
      [4, "attn", { "attn-pack.layer": "6", "attn-pack.pass": "2" }],
      [2, "reuse", { "moe-cube.scale": "full" }],
      [3, "packed", { "packed-attn.keys": "4096" }],
    ] as const) {
      store.applyPhase(id, "before", lens);
      store.set({ opts: { ...store.s.opts, ...opts }, explode: 0.79, viewIdx: 1, playing: true });
      store.applyPhase(id, "after", lens);
      expect(store.s).toMatchObject({ opts, explode: 0.79, viewIdx: 1, playing: true });
      expect(new Store(toHashString(store.s)).s.opts).toEqual(store.s.opts);
      store.applyPhase(id, "before", lens);
      expect(store.s).toMatchObject({ opts, explode: 0.79, viewIdx: 1, playing: true });
      expect(store.s.opts["scratch.variant"]).toBeUndefined();
    }
    store.set({ pinKey: "slabs:3", tMs: 2, playing: false });
    store.applyPhase(3, "exp05", "scratch");
    expect(store.s).toMatchObject({ playing: false, viewIdx: 0, explode: 0.3, tMs: undefined, pinKey: undefined });
    expect(store.s.opts).toEqual({ "scratch.variant": "exp05" });
    store.applyPhase(3, "after", "scratch");
    expect(store.s.opts).toEqual({ "scratch.variant": "v3" });
    store.dispose();
  });

  it("keeps the scene on entry to Sandbox and restores the paired configuration on return", () => {
    const store = new Store("#phase=5&side=before&lens=round");
    store.setMode("sandbox");
    expect(store.s).toMatchObject({ mode: "sandbox", scene: "pipeline", preset: "turbo-v2" });
    expect(store.s.opts).toEqual({});
    store.set({ scene: "vocab", R: 12, playing: true, opts: { "moe-cube.scale": "toy" } });
    store.setMode("phase");
    expect(store.s).toMatchObject({ mode: "phase", phase: 5, phaseSide: "before", phaseLens: "round",
      scene: "pipeline", preset: "turbo-v2", R: 8, playing: false, viewIdx: 1 });
    expect(store.s.opts).toEqual({ "pipeline.focus": "drafter" });
    store.dispose();
  });
});
