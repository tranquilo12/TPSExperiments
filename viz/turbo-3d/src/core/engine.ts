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
const VIEW_HEIGHT_PER_UNIT = 2 * Math.tan(THREE.MathUtils.degToRad(FOV / 2));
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

// Bake the panels once. Only the filtered cube map must survive the bake.
function studioEnvironment(renderer: THREE.WebGLRenderer) {
  const studio = new THREE.Scene();
  const plane = new THREE.PlaneGeometry();
  const materials: THREE.MeshBasicMaterial[] = [];
  let generator: THREE.PMREMGenerator | undefined;
  try {
    if (!renderer.capabilities?.isWebGL2) return null;
    studio.background = new THREE.Color(0x16151a);
    const panel = (x: number, y: number, z: number, w: number, h: number, tint: number, gain: number) => {
      const material = new THREE.MeshBasicMaterial({
        color: new THREE.Color(tint).multiplyScalar(gain),
        toneMapped: false,
      });
      materials.push(material);
      const mesh = new THREE.Mesh(plane, material);
      mesh.position.set(x, y, z);
      mesh.scale.set(w, h, 1);
      mesh.lookAt(0, 0, 0);
      studio.add(mesh);
    };
    panel(-3, 8, 2, 9, 5, 0xfff6e9, 3.2); // overhead key
    panel(1, 2, 8, 8, 6, 0xeaf2ff, 1.15); // front fill
    panel(7, 3, -4, 2, 8, 0xddeaff, 3.8); // narrow rim
    panel(0, -6, 1, 9, 7, 0xffedda, 0.45); // floor bounce
    generator = new THREE.PMREMGenerator(renderer);
    return generator.fromScene(studio);
  } catch {
    // Direct lights remain available on renderers without floating-point targets.
    return null;
  } finally {
    generator?.dispose();
    plane.dispose();
    for (const material of materials) material.dispose();
    studio.clear();
  }
}

function datumFloor() {
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    forceSinglePass: true,
    uniforms: {
      uMajorColor: { value: new THREE.Color() },
      uMinorColor: { value: new THREE.Color() },
      uMajorAlpha: { value: 0 },
      uMinorAlpha: { value: 0 },
    },
    // Three r187 requires WebGL 2. Smaller cells fade out before they alias.
    vertexShader: /* glsl */ `
varying vec2 vWorldXZ;
void main(){
  vec4 p=modelMatrix*vec4(position,1.);
  vWorldXZ=p.xz;
  gl_Position=projectionMatrix*viewMatrix*p;
}`,
    fragmentShader: /* glsl */ `
varying vec2 vWorldXZ;
uniform vec3 uMajorColor,uMinorColor;
uniform float uMajorAlpha,uMinorAlpha;
float grid(float s,float w,vec2 px){
  vec2 d=abs(fract(vWorldXZ/s+.5)-.5)*s/px;
  vec2 a=(1.-smoothstep(0.,w,d))*(1.-smoothstep(.18,.48,px/s));
  return max(a.x,a.y);
}
void main(){
  vec2 p=abs(vWorldXZ);
#if __VERSION__ >= 300
  vec2 px=max(fwidth(vWorldXZ),vec2(.0001));
#else
  vec2 px=vec2(.04);
#endif
  float r=length(p),m=grid(4.,1.12,px);
  p/=px;
  float tick=(1.-smoothstep(.4,1.6,min(p.x,p.y)))*(1.-smoothstep(.52,.62,r));
  float a=max(grid(1.,.78,px)*uMinorAlpha,(m+tick)*uMajorAlpha);
  gl_FragColor=vec4(mix(uMinorColor,uMajorColor,m),a*(1.-smoothstep(14.,42.,r)));
  #include <colorspace_fragment>
}`,
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(96, 96), material);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -6.6;
  floor.renderOrder = -1;
  return floor;
}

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
  private readonly datumGrid = datumFloor();
  private envRT: THREE.WebGLRenderTarget | null = null;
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
  private events = new AbortController();

  constructor(private host: HTMLElement) {
    const r = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping;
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

    const controls = new OrbitControls(this.persp, r.domElement);
    this.controls = controls;
    controls.enableDamping = true;
    controls.dampingFactor = 0.09;
    controls.maxDistance = 400;
    controls.addEventListener("start", () => {
      // User drag always wins over automated camera fly-to & resize refit
      this.fly = null;
      this.userOrbited = true;
      this.dirty = true;
    });
    controls.addEventListener("change", () => {
      this.dirty = true;
    });

    this.hemi = new THREE.HemisphereLight();
    this.keyLight = new THREE.DirectionalLight(0xfffaf2);
    this.keyLight.position.set(-9, 14, 10);
    this.rimLight = new THREE.DirectionalLight(0xdce6ef);
    this.rimLight.position.set(12, 5, -9);
    this.fog = new THREE.FogExp2(0xfaf7ef, 0.0028);
    this.scene.fog = this.fog;
    this.bakeEnvironment();
    this.scene.add(this.hemi, this.keyLight, this.rimLight, this.datumGrid, this.root);

    const tmpBox = new THREE.BoxGeometry(1, 1, 1);
    this.unitWireGeo = new THREE.EdgesGeometry(tmpBox);
    tmpBox.dispose();

    const outline = (opacity: number, order: number) => {
      const box = new THREE.LineSegments(this.unitWireGeo, new THREE.LineBasicMaterial({ transparent: true, opacity }));
      box.visible = false;
      box.renderOrder = order;
      return box;
    };
    this.hoverBox = outline(0.72, 10);
    this.pinnedBox = outline(0.96, 11);
    this.scene.add(this.hoverBox, this.pinnedBox);

    this.applyTheme();
    this.unsubTheme = theme.on(() => this.applyTheme());

    const el = r.domElement;
    const { signal } = this.events;
    const listen = <K extends keyof HTMLElementEventMap>(type: K, handler: (e: HTMLElementEventMap[K]) => void) =>
      el.addEventListener(type, handler, { signal });
    listen("pointerdown", (e) => {
      this.downAt = { x: e.clientX, y: e.clientY };
    });
    listen("pointerup", (e) => {
      if (!this.downAt) return;
      const moved = Math.hypot(e.clientX - this.downAt.x, e.clientY - this.downAt.y);
      this.downAt = null;
      if (moved < 5) {
        const hit = this.pickAt(e.clientX, e.clientY);
        if (hit) hit.field.onClick?.(hit.index);
        this.pin(hit ? { field: hit.field, index: hit.index } : null);
        this.onClick(hit);
      }
    });
    listen("pointermove", (e) => {
      if (e.buttons) return;
      this.hoverPending = { x: e.clientX, y: e.clientY };
      this.dirty = true;
    });
    listen("pointerleave", () => {
      this.hoverBox.visible = false;
      this.dirty = true;
      this.onHover(null);
    });
    el.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this.onContextLost(true);
    }, { signal });
    el.addEventListener("webglcontextrestored", () => {
      this.bakeEnvironment();
      this.applyTheme();
      this.onContextLost(false);
    }, { signal });
    window.addEventListener("scroll", () => this.refreshRect(), { signal, capture: true });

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

  private bakeEnvironment() {
    this.envRT?.dispose();
    this.envRT = studioEnvironment(this.renderer);
    this.scene.environment = this.envRT?.texture ?? null;
  }

  applyTheme() {
    const paper = theme.color("paper");
    this.scene.background = paper;
    this.renderer.setClearColor(paper);
    this.fog.color.copy(paper);
    const dark = theme.name === "dark";
    this.hemi.color.set(dark ? 0xd9d4e3 : 0xffffff);
    this.hemi.groundColor.set(dark ? 0x26222f : 0xcbc3b8);
    this.scene.environmentIntensity = dark ? 0.58 : 0.42;
    this.hemi.intensity = dark ? 0.44 : 0.52;
    this.keyLight.intensity = dark ? 1.02 : 0.94;
    this.rimLight.intensity = dark ? 0.44 : 0.32;
    const u = this.datumGrid.material.uniforms;
    u.uMajorColor!.value.copy(theme.color("muted"));
    u.uMinorColor!.value.copy(theme.color("slab"));
    u.uMajorAlpha!.value = dark ? 0.18 : 0.15;
    u.uMinorAlpha!.value = dark ? 0.16 : 0.085;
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
    this.updateOrthoFrustum();
    this.applyViewOffset();
  }

  /** panel insets in CSS px; the projection centre moves to the middle of the free area */
  setInsets(i: { left: number; right: number; top: number; bottom: number }) {
    const { left, right, top, bottom } = this.insets;
    if (i.left === left && i.right === right && i.top === top && i.bottom === bottom) return;
    this.insets = i;
    this.applyViewOffset();
  }

  private applyViewOffset() {
    const dx = -(this.insets.left - this.insets.right) / 2;
    const dy = -(this.insets.top - this.insets.bottom) / 2;
    for (const c of [this.persp, this.ortho]) {
      c.setViewOffset(this.w, this.h, dx, dy, this.w, this.h);
    }
    const view = this.lastView;
    if (!this.userOrbited && view) this.flyTo(view.pos, view.target, 0, view.bounds);
    this.dirty = true;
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
  }

  setProjection(p: "persp" | "ortho", snapIsometric = true) {
    const { persp, ortho, controls } = this;
    const target = controls.target;
    if (p === "ortho" && this.camera !== ortho) {
      const d = persp.position.distanceTo(target);
      this.orthoH = d * VIEW_HEIGHT_PER_UNIT;
      ortho.zoom = 1;
      ortho.position.copy(persp.position);
      ortho.up.copy(persp.up);
      ortho.lookAt(target);
      this.updateOrthoFrustum();
      this.camera = ortho;
      if (snapIsometric) {
        // Snap smoothly to an architectural isometric three-quarter angle
        const isoPos = _v1.copy(target).addScaledVector(_isoDir, Math.max(d, 60));
        const dur = reducedMotion() ? 0 : 420;
        if (dur <= 0) ortho.position.copy(isoPos);
        else {
          this.fly = {
            p0: ortho.position.clone(),
            p1: isoPos.clone(),
            t0: target.clone(),
            t1: target.clone(),
            start: performance.now(),
            dur,
          };
        }
      }
    } else if (p === "persp" && this.camera !== persp) {
      _v1.copy(ortho.position).sub(target).normalize();
      const d = this.orthoH / ortho.zoom / VIEW_HEIGHT_PER_UNIT;
      persp.position.copy(target).addScaledVector(_v1, d);
      persp.lookAt(target);
      this.camera = persp;
    } else return;
    controls.object = this.camera;
    controls.update();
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

  get isCameraSettled() {
    return this.fly === null;
  }

  /** Keep the current orbit, pan and zoom when a comparison replaces the same view. */
  updateViewBoundsOnly(bounds?: ViewBounds) {
    this.fly = null;
    if (this.lastView) this.lastView.bounds = bounds;
    this.userOrbited = true;
    this.dirty = true;
  }

  flyTo(pos: [number, number, number], target: [number, number, number], ms = 900, bounds?: ViewBounds) {
    this.lastView = { pos: [...pos], target: [...target], bounds };
    this.userOrbited = false;
    const dur = reducedMotion() ? 0 : ms;
    const t1 = new THREE.Vector3(...target);
    const p1 = bounds
      ? fitCameraToBounds(pos, target, bounds, this.w, this.h, this.insets, FOV)
      : new THREE.Vector3(...pos).sub(t1).multiplyScalar(this.fitScale()).add(t1);
    this.fog.density = Math.min(0.0028, 0.22 / Math.max(40, p1.distanceTo(t1)));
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
      this.orthoH = d * VIEW_HEIGHT_PER_UNIT;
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
    hit.field.center(hit.index, this.hoverBox.position);
    hit.field.size(hit.index, this.hoverBox.scale).multiplyScalar(1.03).addScalar(0.025);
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
        pf.center(pi, this.pinnedBox.position);
        pf.size(pi, this.pinnedBox.scale).multiplyScalar(1.035).addScalar(0.03);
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
    this.events.abort();
    this.controls.dispose();
    this.unitWireGeo.dispose();
    (this.hoverBox.material as THREE.Material).dispose();
    (this.pinnedBox.material as THREE.Material).dispose();
    this.datumGrid.geometry.dispose();
    this.datumGrid.material.dispose();
    this.scene.environment = null;
    this.envRT?.dispose();
    this.envRT = null;
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.css.domElement.remove();
  }
}
