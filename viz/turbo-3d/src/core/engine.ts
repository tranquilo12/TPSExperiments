import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import type { ViewBounds } from "../scenes/types";
import type { BoxField, InspectInfo } from "./boxfield";
import { theme } from "./theme";

export interface PickHit {
  field: BoxField;
  index: number;
  info: InspectInfo;
}

const FOV = 32;
const WORLD_UP = new THREE.Vector3(0, 1, 0);

/** Pull camera along its pos→target ray so an axis-aligned 3D bounding box fits inside the free stage rectangle. */
export function fitCameraToBounds(
  pos: readonly [number, number, number],
  target: readonly [number, number, number],
  bounds: ViewBounds,
  w: number,
  h: number,
  insets: { left: number; right: number; top: number; bottom: number },
  fovDeg = FOV,
): THREE.Vector3 {
  const t = new THREE.Vector3(target[0], target[1], target[2]);
  const p = new THREE.Vector3(pos[0], pos[1], pos[2]);
  const delta = p.sub(t);
  const baseDist = Math.max(1e-3, delta.length());
  const dir = delta.clone().divideScalar(baseDist);

  const right = new THREE.Vector3().crossVectors(WORLD_UP, dir);
  if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
  else right.normalize();
  const up = new THREE.Vector3().crossVectors(dir, right).normalize();

  const freeW = Math.max(180, w - insets.left - insets.right);
  const freeH = Math.max(160, h - insets.top - insets.bottom);
  const halfTanY = Math.tan(THREE.MathUtils.degToRad(fovDeg / 2));
  const halfTanXFree = Math.max(0.05, halfTanY * (freeW / Math.max(1, h))) * 0.94;
  const halfTanYFree = Math.max(0.05, halfTanY * (freeH / Math.max(1, h))) * 0.92;

  let reqDist = baseDist;
  const rel = new THREE.Vector3();
  for (let ix = 0; ix < 2; ix++) {
    const cx = ix === 0 ? bounds.min[0] : bounds.max[0];
    for (let iy = 0; iy < 2; iy++) {
      const cy = iy === 0 ? bounds.min[1] : bounds.max[1];
      for (let iz = 0; iz < 2; iz++) {
        const cz = iz === 0 ? bounds.min[2] : bounds.max[2];
        rel.set(cx - t.x, cy - t.y, cz - t.z);
        const xc = Math.abs(rel.dot(right));
        const yc = Math.abs(rel.dot(up));
        const dTowards = rel.dot(dir);
        reqDist = Math.max(reqDist, dTowards + xc / halfTanXFree, dTowards + yc / halfTanYFree);
      }
    }
  }
  return t.addScaledVector(dir, Math.min(260, reqDist));
}
const easeInOut = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const reducedMotion = () =>
  typeof window !== "undefined" &&
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v4 = new THREE.Vector3();
const _isoDir = new THREE.Vector3(0.76, 0.48, 0.88).normalize();

export class Engine {
  readonly renderer: THREE.WebGLRenderer;
  readonly css: CSS2DRenderer;
  readonly scene = new THREE.Scene();
  readonly root = new THREE.Group();
  readonly persp: THREE.PerspectiveCamera;
  readonly ortho: THREE.OrthographicCamera;
  camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  readonly controls: OrbitControls;
  readonly fields = new Set<BoxField>();
  onFrame: (dt: number, playing?: boolean) => void = () => {};
  onHover: (hit: PickHit | null) => void = () => {};
  onClick: (hit: PickHit | null) => void = () => {};
  onContextLost: (lost: boolean) => void = () => {};
  isPlaying: () => boolean = () => true;

  fps = 60;
  frameMs = 16.7;
  private last = performance.now();
  private rafId = 0;
  private disposed = false;
  private dirty = true;
  private fly: null | {
    p0: THREE.Vector3;
    p1: THREE.Vector3;
    t0: THREE.Vector3;
    t1: THREE.Vector3;
    start: number;
    dur: number;
  } = null;
  private orthoH = 20;
  private raycaster = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private downAt: { x: number; y: number } | null = null;
  private hoverPending: { x: number; y: number } | null = null;
  private hoverBox: THREE.LineSegments;
  private pinnedBox: THREE.LineSegments;
  private pinnedTarget: { field: BoxField; index: number } | null = null;
  private datumGrid: THREE.GridHelper;
  private hemi: THREE.HemisphereLight;
  private keyLight: THREE.DirectionalLight;
  private rimLight: THREE.DirectionalLight;
  private fog: THREE.FogExp2;
  private unitWireGeo: THREE.EdgesGeometry;
  private w = 1;
  private h = 1;
  private canvasRect = { left: 0, top: 0, width: 1, height: 1 };
  private insets = { left: 0, right: 0, top: 0, bottom: 0 };
  private lastView: { pos: [number, number, number]; target: [number, number, number]; bounds?: ViewBounds } | null = null;
  private userOrbited = false;
  private resizeObs: ResizeObserver;
  private unsubTheme: () => void;
  private cleanups: (() => void)[] = [];

  constructor(private host: HTMLElement) {
    const r = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.0;
    r.info.autoReset = true;
    host.appendChild(r.domElement);
    r.domElement.className = "gl";
    this.renderer = r;

    this.css = new CSS2DRenderer();
    this.css.domElement.className = "css2d";
    host.appendChild(this.css.domElement);

    this.persp = new THREE.PerspectiveCamera(FOV, 1, 0.1, 2000);
    this.persp.position.set(26, 18, 34);
    this.ortho = new THREE.OrthographicCamera(-10, 10, 10, -10, -500, 2000);
    this.camera = this.persp;

    this.controls = new OrbitControls(this.persp, r.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.screenSpacePanning = true;
    this.controls.maxDistance = 400;
    this.controls.addEventListener("start", () => {
      // User drag always wins over automated camera fly-to & resize refit
      this.fly = null;
      this.userOrbited = true;
      this.dirty = true;
    });
    this.controls.addEventListener("change", () => {
      this.dirty = true;
    });

    // Calibrated 3-point architectural lighting (eliminates top-face irradiance clipping)
    this.hemi = new THREE.HemisphereLight(0xffffff, 0xbdb6ae, 0.68);
    this.keyLight = new THREE.DirectionalLight(0xfffdf8, 1.05);
    this.keyLight.position.set(-9, 14, 10);
    this.rimLight = new THREE.DirectionalLight(0xdce6ef, 0.38);
    this.rimLight.position.set(12, 5, -9);
    this.fog = new THREE.FogExp2(0xfaf7ef, 0.0038);
    this.scene.fog = this.fog;

    // Subtle Tufte architectural datum grid on the floor plane
    this.datumGrid = new THREE.GridHelper(56, 28, 0x8b8391, 0xcbc5bc);
    this.datumGrid.position.set(0, -6.6, 0);
    const gm = this.datumGrid.material as THREE.Material;
    gm.transparent = true;
    gm.opacity = 0.14;
    gm.depthWrite = false;

    this.scene.add(this.hemi, this.keyLight, this.rimLight, this.datumGrid, this.root);

    const tmpBox = new THREE.BoxGeometry(1, 1, 1);
    this.unitWireGeo = new THREE.EdgesGeometry(tmpBox);
    tmpBox.dispose();

    this.hoverBox = new THREE.LineSegments(
      this.unitWireGeo,
      new THREE.LineBasicMaterial({ transparent: true, opacity: 0.72, depthTest: true }),
    );
    this.hoverBox.visible = false;
    this.hoverBox.renderOrder = 10;

    this.pinnedBox = new THREE.LineSegments(
      this.unitWireGeo,
      new THREE.LineBasicMaterial({ transparent: true, opacity: 0.96, depthTest: true }),
    );
    this.pinnedBox.visible = false;
    this.pinnedBox.renderOrder = 11;

    this.scene.add(this.hoverBox, this.pinnedBox);

    this.applyTheme();
    this.unsubTheme = theme.on(() => {
      this.applyTheme();
      this.dirty = true;
    });

    const el = r.domElement;
    const onDown = (e: PointerEvent) => {
      this.downAt = { x: e.clientX, y: e.clientY };
    };
    const onUp = (e: PointerEvent) => {
      if (!this.downAt) return;
      const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
      this.downAt = null;
      if (moved < 5) {
        const hit = this.pickAt(e.clientX, e.clientY);
        if (hit) hit.field.onClick?.(hit.index);
        this.pin(hit ? { field: hit.field, index: hit.index } : null);
        this.onClick(hit);
      }
    };
    const onMove = (e: PointerEvent) => {
      if (e.buttons) return;
      this.hoverPending = { x: e.clientX, y: e.clientY };
      this.dirty = true;
    };
    const onLeave = () => {
      this.hoverBox.visible = false;
      this.dirty = true;
      this.onHover(null);
    };
    const onCtxLost = (e: Event) => {
      e.preventDefault();
      this.onContextLost(true);
    };
    const onCtxRestored = () => {
      this.applyTheme();
      this.dirty = true;
      this.onContextLost(false);
    };
    const onScroll = () => this.refreshRect();

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerleave", onLeave);
    el.addEventListener("webglcontextlost", onCtxLost);
    el.addEventListener("webglcontextrestored", onCtxRestored);
    window.addEventListener("scroll", onScroll, true);

    this.cleanups.push(
      () => el.removeEventListener("pointerdown", onDown),
      () => el.removeEventListener("pointerup", onUp),
      () => el.removeEventListener("pointermove", onMove),
      () => el.removeEventListener("pointerleave", onLeave),
      () => el.removeEventListener("webglcontextlost", onCtxLost),
      () => el.removeEventListener("webglcontextrestored", onCtxRestored),
      () => window.removeEventListener("scroll", onScroll, true),
    );

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(host);
    this.resize();
  }

  markDirty() {
    this.dirty = true;
  }

  setFloorY(y: number | null) {
    this.datumGrid.visible = y !== null;
    if (y !== null) this.datumGrid.position.y = y;
    this.dirty = true;
  }

  applyTheme() {
    const paper = theme.color("paper");
    this.scene.background = paper;
    this.renderer.setClearColor(paper);
    this.fog.color.copy(paper);
    const dark = theme.name === "dark";
    this.hemi.color.set(dark ? 0xd9d4e3 : 0xffffff);
    this.hemi.groundColor.set(dark ? 0x26222f : 0xcbc3b8);
    this.hemi.intensity = dark ? 0.58 : 0.7;
    this.keyLight.intensity = dark ? 1.15 : 1.05;
    this.rimLight.intensity = dark ? 0.48 : 0.36;
    const gm = this.datumGrid.material as THREE.LineBasicMaterial;
    gm.color.copy(theme.color("hair"));
    gm.opacity = dark ? 0.14 : 0.22;
    (this.hoverBox.material as THREE.LineBasicMaterial).color.copy(theme.color("ink"));
    (this.pinnedBox.material as THREE.LineBasicMaterial).color.copy(theme.color("teal"));
    for (const f of this.fields) f.themeChanged();
    this.dirty = true;
  }

  private refreshRect() {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.canvasRect = { left: rect.left, top: rect.top, width: Math.max(1, rect.width), height: Math.max(1, rect.height) };
  }

  resize() {
    const w = Math.max(1, this.host.clientWidth);
    const h = Math.max(1, this.host.clientHeight);
    this.w = w;
    this.h = h;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.css.setSize(w, h);
    this.refreshRect();
    this.persp.aspect = w / h;
    this.persp.updateProjectionMatrix();
    this.updateOrthoFrustum();
    this.applyViewOffset();
    if (!this.userOrbited && this.lastView) this.flyTo(this.lastView.pos, this.lastView.target, 0, this.lastView.bounds);
    this.dirty = true;
  }

  /** panel insets in CSS px; the projection centre moves to the middle of the free area */
  setInsets(i: { left: number; right: number; top: number; bottom: number }) {
    this.insets = i;
    this.applyViewOffset();
    if (!this.userOrbited && this.lastView) this.flyTo(this.lastView.pos, this.lastView.target, 0, this.lastView.bounds);
    this.dirty = true;
  }

  private applyViewOffset() {
    const dx = -(this.insets.left - this.insets.right) / 2;
    const dy = -(this.insets.top - this.insets.bottom) / 2;
    for (const c of [this.persp, this.ortho]) {
      c.setViewOffset(this.w, this.h, dx, dy, this.w, this.h);
      c.updateProjectionMatrix();
    }
  }

  get viewW() {
    return this.w;
  }
  get viewH() {
    return this.h;
  }

  private updateOrthoFrustum() {
    const a = this.w / this.h;
    const h = this.orthoH;
    this.ortho.left = (-h * a) / 2;
    this.ortho.right = (h * a) / 2;
    this.ortho.top = h / 2;
    this.ortho.bottom = -h / 2;
    this.ortho.updateProjectionMatrix();
    if (this.ortho.view) {
      this.ortho.setViewOffset(this.w, this.h, this.ortho.view.offsetX, this.ortho.view.offsetY, this.w, this.h);
    }
  }

  setProjection(p: "persp" | "ortho", snapIsometric = true) {
    const target = this.controls.target;
    if (p === "ortho" && this.camera !== this.ortho) {
      const d = this.persp.position.distanceTo(target);
      this.orthoH = 2 * d * Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      this.ortho.zoom = 1;
      this.ortho.position.copy(this.persp.position);
      this.ortho.up.copy(this.persp.up);
      this.ortho.lookAt(target);
      this.updateOrthoFrustum();
      this.camera = this.ortho;
      if (snapIsometric) {
        // Snap smoothly to an architectural isometric three-quarter angle
        const isoPos = _v1.copy(target).addScaledVector(_isoDir, Math.max(d, 60));
        const dur = reducedMotion() ? 0 : 420;
        if (dur <= 0) this.ortho.position.copy(isoPos);
        else {
          this.fly = {
            p0: this.ortho.position.clone(),
            p1: isoPos.clone(),
            t0: target.clone(),
            t1: target.clone(),
            start: performance.now(),
            dur,
          };
        }
      }
    } else if (p === "persp" && this.camera !== this.persp) {
      _v1.copy(this.ortho.position).sub(target).normalize();
      const d = this.orthoH / this.ortho.zoom / (2 * Math.tan(THREE.MathUtils.degToRad(FOV / 2)));
      this.persp.position.copy(target).addScaledVector(_v1, d);
      this.persp.lookAt(target);
      this.camera = this.persp;
    } else return;
    this.controls.object = this.camera;
    this.controls.update();
    this.dirty = true;
  }

  /** Pull back camera to keep scene framed cleanly inside the free area between side panels. */
  private fitScale() {
    const freeW = Math.max(240, this.w - this.insets.left - this.insets.right);
    const freeH = Math.max(200, this.h - this.insets.top - this.insets.bottom);
    const effAspect = freeW / Math.max(1, this.h);
    const widthPressure = Math.pow(Math.max(1, (this.w * 0.72) / freeW), 0.6);
    const heightPressure = Math.pow(Math.max(1, (this.h * 0.72) / freeH), 0.45);
    const aspectPressure = Math.pow(Math.max(1, 1.08 / effAspect), 0.92);
    return Math.min(3.15, Math.max(1, widthPressure, heightPressure, aspectPressure));
  }

  flyTo(pos: [number, number, number], target: [number, number, number], ms = 900, bounds?: ViewBounds) {
    this.lastView = { pos: [...pos], target: [...target], bounds };
    this.userOrbited = false;
    const dur = reducedMotion() ? 0 : ms;
    const t1 = new THREE.Vector3(...target);
    const p1 = bounds
      ? fitCameraToBounds(pos, target, bounds, this.w, this.h, this.insets, FOV)
      : new THREE.Vector3(...pos).sub(t1).multiplyScalar(this.fitScale()).add(t1);
    this.fog.density = Math.min(0.0038, 0.22 / Math.max(40, p1.distanceTo(t1)));
    if (dur <= 0) {
      this.fly = null;
      this.place(p1, t1);
      this.dirty = true;
      return;
    }
    this.fly = {
      p0: this.camera.position.clone(),
      p1,
      t0: this.controls.target.clone(),
      t1,
      start: performance.now(),
      dur,
    };
    this.dirty = true;
  }

  private place(p: THREE.Vector3, t: THREE.Vector3) {
    this.controls.target.copy(t);
    if (this.camera === this.ortho) {
      const d = p.distanceTo(t);
      this.orthoH = 2 * d * Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      this.ortho.zoom = 1;
      this.updateOrthoFrustum();
      _v4.copy(p).sub(t).normalize();
      this.ortho.position.copy(t).addScaledVector(_v4, Math.max(d, 60));
    } else {
      this.persp.position.copy(p);
    }
    this.camera.lookAt(t);
  }

  cameraState() {
    return {
      pos: this.camera.position.toArray().map((v) => +v.toFixed(2)),
      target: this.controls.target.toArray().map((v) => +v.toFixed(2)),
      proj: this.camera === this.ortho ? "ortho" : "persp",
    };
  }

  pickAt(cx: number, cy: number): PickHit | null {
    const rect = this.canvasRect;
    this.ndc.set(((cx - rect.left) / rect.width) * 2 - 1, -((cy - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.ndc, this.camera);
    const meshes: THREE.Object3D[] = [];
    for (const f of this.fields) if (f.describe && f.group.visible) meshes.push(f.mesh);
    const hits = this.raycaster.intersectObjects(meshes, false);
    const cand: { f: BoxField; i: number; a: number; c: THREE.Vector3; s: THREE.Vector3 }[] = [];
    const seen = new Set<string>();
    for (const h of hits) {
      const f = h.object.userData.field as BoxField | undefined;
      if (!f || h.instanceId === undefined) continue;
      const key = `${f.name}:${h.instanceId}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const a = f.visibleAlpha(h.instanceId);
      if (a < 0.006) continue;
      cand.push({ f, i: h.instanceId, a, c: f.center(h.instanceId), s: f.size(h.instanceId) });
    }
    const vol = (o: (typeof cand)[0]) => o.s.x * o.s.y * o.s.z;
    const inside = (o: (typeof cand)[0], x: (typeof cand)[0]) =>
      vol(x) < 0.8 * vol(o) &&
      Math.abs(x.c.x - o.c.x) + x.s.x / 2 <= o.s.x / 2 + 1e-4 &&
      Math.abs(x.c.y - o.c.y) + x.s.y / 2 <= o.s.y / 2 + 1e-4 &&
      Math.abs(x.c.z - o.c.z) + x.s.z / 2 <= o.s.z / 2 + 1e-4;
    const open = cand.filter((o, k) => !cand.slice(k + 1).some((x) => x.f !== o.f && inside(o, x)));
    const order = [...open.filter((o) => o.a >= 0.3), ...open.filter((o) => o.a < 0.3)];
    for (const o of order) {
      const info = o.f.describe?.(o.i);
      if (info) return { field: o.f, index: o.i, info: { ...info, field: o.f.name, index: o.i } };
    }
    return null;
  }

  highlight(hit: { field: BoxField; index: number } | null) {
    if (!hit) {
      this.hoverBox.visible = false;
      this.dirty = true;
      return;
    }
    hit.field.center(hit.index, _v1);
    hit.field.size(hit.index, _v2);
    this.hoverBox.position.copy(_v1);
    this.hoverBox.scale.set(_v2.x * 1.03 + 0.025, _v2.y * 1.03 + 0.025, _v2.z * 1.03 + 0.025);
    this.hoverBox.visible = true;
    this.dirty = true;
  }

  pin(target: { field: BoxField; index: number } | null) {
    this.pinnedTarget = target;
    if (!target) this.pinnedBox.visible = false;
    this.dirty = true;
  }

  pinByName(fieldName: string, index: number): PickHit | null {
    if (!Number.isInteger(index) || index < 0) return null;
    for (const f of this.fields) {
      if (f.name !== fieldName) continue;
      if (!f.group.visible) return null;
      const info = f.describe?.(index);
      if (!info) return null;
      this.pin({ field: f, index });
      return { field: f, index, info: { ...info, field: f.name, index } };
    }
    return null;
  }

  /** one frame: camera flight, hover pick, scene update, springs, demand render */
  tick(dtMs: number, measured = false, rawDtMs = dtMs) {
    const now = performance.now();
    const dt = dtMs / 1000;
    let activeMotion = this.dirty || this.isPlaying();

    if (this.fly) {
      const k = Math.min(1, (now - this.fly.start) / this.fly.dur);
      const e = easeInOut(k);
      _v1.copy(this.fly.p0).lerp(this.fly.p1, e);
      _v2.copy(this.fly.t0).lerp(this.fly.t1, e);
      this.place(_v1, _v2);
      if (k >= 1) this.fly = null;
      activeMotion = true;
    }
    if (this.hoverPending) {
      const hp = this.hoverPending;
      this.hoverPending = null;
      const hit = this.pickAt(hp.x, hp.y);
      this.highlight(hit);
      this.onHover(hit);
      this.renderer.domElement.style.cursor = hit ? "pointer" : "";
      activeMotion = true;
    }

    if (activeMotion || this.fieldsMoving()) {
      this.onFrame(dt, this.isPlaying());
    }

    let anyMoving = false;
    const snap = reducedMotion();
    for (const f of this.fields) {
      if (snap && f.isMoving) f.snapAll();
      f.update(dt);
      if (f.isMoving) anyMoving = true;
    }

    // Track pinned item dynamically as springs or animated positions update
    if (this.pinnedTarget && this.fields.has(this.pinnedTarget.field)) {
      const pf = this.pinnedTarget.field;
      const pi = this.pinnedTarget.index;
      if (pf.group.visible && pf.visibleAlpha(pi) > 0.004) {
        pf.center(pi, _v1);
        pf.size(pi, _v2);
        this.pinnedBox.position.copy(_v1);
        this.pinnedBox.scale.set(_v2.x * 1.035 + 0.03, _v2.y * 1.035 + 0.03, _v2.z * 1.035 + 0.03);
        this.pinnedBox.visible = true;
      } else {
        this.pinnedBox.visible = false;
      }
    }

    const controlsMoved = this.controls.update();

    if (activeMotion || anyMoving || controlsMoved) {
      this.renderer.render(this.scene, this.camera);
      this.css.render(this.scene, this.camera);
      this.dirty = false;
      if (measured) {
        this.frameMs = this.frameMs * 0.94 + rawDtMs * 0.06;
        this.fps = 1000 / Math.max(0.1, this.frameMs);
      }
    }
  }

  private fieldsMoving() {
    for (const f of this.fields) if (f.isMoving) return true;
    return false;
  }

  /** finish any camera flight at once (for scripted checks) */
  settleCamera() {
    if (!this.fly) return;
    this.place(this.fly.p1, this.fly.t1);
    this.fly = null;
    this.dirty = true;
  }

  start() {
    if (this.disposed) return;
    const loop = () => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(loop);
      const now = performance.now();
      const rawDtMs = Math.max(0.1, now - this.last);
      const dtMs = Math.min(100, rawDtMs);
      this.last = now;
      this.tick(dtMs, true, rawDtMs);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  get drawCalls() {
    return this.renderer.info.render.calls;
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObs.disconnect();
    this.unsubTheme();
    for (const fn of this.cleanups) fn();
    this.cleanups = [];
    this.controls.dispose();
    this.unitWireGeo.dispose();
    (this.hoverBox.material as THREE.Material).dispose();
    (this.pinnedBox.material as THREE.Material).dispose();
    this.datumGrid.geometry.dispose();
    (this.datumGrid.material as THREE.Material).dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.css.domElement.remove();
  }
}
