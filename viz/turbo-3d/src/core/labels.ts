import * as THREE from "three";
import { CSS2DObject } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { LineBatch } from "./lines";

export interface GeoZone {
  min: [number, number, number];
  max: [number, number, number];
  padPx?: number;
}

export interface LabelOpts {
  html: string;
  at: THREE.Vector3 | [number, number, number];
  /** world offset from the anchor to the text; a hairline leader is drawn when set */
  lead?: [number, number, number];
  cls?: "t" | "b" | "m"; // title, body, marginalia
  priority?: number; // higher wins overlaps
  maxDist?: number; // hide beyond this camera distance
  minDist?: number;
  align?: "c" | "l" | "r";
  accent?: "teal" | "ochre" | "crimson";
  /** lock vertical position to exact projected coordinate (never displace off gridlines) */
  noNudge?: boolean;
  /** permit sitting over 3D geometry bounds (for interior zoom-revealed micro-labels) */
  allowGeoOverlap?: boolean;
}

export class Label {
  obj: CSS2DObject;
  el: HTMLDivElement;
  anchor = new THREE.Vector3();
  lead: THREE.Vector3 | null = null;
  priority: number;
  maxDist: number;
  minDist: number;
  readonly noNudge: boolean;
  readonly allowGeoOverlap: boolean;
  w = 0;
  h = 0;
  wanted = true;
  shown = true;
  nudgeY = 0;
  constructor(o: LabelOpts) {
    const el = document.createElement("div");
    el.className = `lbl lbl-${o.cls ?? "b"} lbl-${o.align ?? "c"}${o.accent ? ` acc-${o.accent}` : ""}`;
    el.innerHTML = o.html;
    this.el = el;
    this.obj = new CSS2DObject(el);
    if (o.align === "l") this.obj.center.set(0, 0.5);
    else if (o.align === "r") this.obj.center.set(1, 0.5);
    this.priority = o.priority ?? 1;
    this.maxDist = o.maxDist ?? Infinity;
    this.minDist = o.minDist ?? 0;
    this.noNudge = !!o.noNudge;
    this.allowGeoOverlap = !!o.allowGeoOverlap;
    this.setAt(o.at, o.lead);
  }
  setAt(at: THREE.Vector3 | [number, number, number], lead?: [number, number, number] | null) {
    if (Array.isArray(at)) this.anchor.set(at[0], at[1], at[2]);
    else this.anchor.copy(at);
    if (lead !== undefined) {
      if (lead === null || (lead[0] === 0 && lead[1] === 0 && lead[2] === 0)) {
        this.lead = null;
      } else {
        if (!this.lead) this.lead = new THREE.Vector3();
        this.lead.set(lead[0], lead[1], lead[2]);
      }
    }
    this.obj.position.copy(this.anchor);
    if (this.lead) this.obj.position.add(this.lead);
  }
  setHtml(html: string) {
    if (this.el.innerHTML !== html) {
      this.el.innerHTML = html;
      this.w = 0;
    }
  }
  show(v: boolean) {
    this.wanted = v;
  }
}

const tmp = new THREE.Vector3();
const tmpEnd = new THREE.Vector3();
const tmpGeo = new THREE.Vector3();
const NUDGE_OFFSETS = [0, -20, 20, -40, 40, -64, 64, -88, 88];

export interface ScreenRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export function projectGeoZone(
  zone: GeoZone,
  worldMatrix: THREE.Matrix4,
  camera: THREE.Camera,
  viewW: number,
  viewH: number,
): ScreenRect | null {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let anyInClip = false;
  for (let c = 0; c < 8; c++) {
    tmpGeo
      .set(c & 1 ? zone.max[0] : zone.min[0], c & 2 ? zone.max[1] : zone.min[1], c & 4 ? zone.max[2] : zone.min[2])
      .applyMatrix4(worldMatrix)
      .project(camera);
    if (tmpGeo.z >= -1 && tmpGeo.z <= 1) anyInClip = true;
    const sx = (tmpGeo.x * 0.5 + 0.5) * viewW;
    const sy = (-tmpGeo.y * 0.5 + 0.5) * viewH;
    if (sx < minX) minX = sx;
    if (sx > maxX) maxX = sx;
    if (sy < minY) minY = sy;
    if (sy > maxY) maxY = sy;
  }
  if (!anyInClip) return null;
  const pad = zone.padPx ?? 4;
  return { x0: minX - pad, y0: minY - pad, x1: maxX + pad, y1: maxY + pad };
}

export class LabelLayer {
  readonly group = new THREE.Group();
  readonly leaders = new LineBatch(512, 5);
  private labels: Label[] = [];
  private sorted: Label[] = [];
  private geoZones: GeoZone[] = [];
  private lastGeoRects: ScreenRect[] = [];
  private timer = 0;
  private forceNext = true;

  constructor(parent: THREE.Object3D) {
    parent.add(this.group);
    parent.add(this.leaders.obj);
  }

  setGeoZones(zones: GeoZone[]) {
    this.geoZones = zones;
    this.forceNext = true;
  }

  getLastGeoRects(): ScreenRect[] {
    return this.lastGeoRects;
  }

  add(o: LabelOpts): Label {
    const l = new Label(o);
    this.labels.push(l);
    this.sorted = [...this.labels].sort((a, b) => Number(b.noNudge) - Number(a.noNudge) || b.priority - a.priority);
    this.group.add(l.obj);
    this.forceNext = true;
    return l;
  }

  invalidate() {
    this.forceNext = true;
    this.timer = 0;
  }

  clear() {
    for (const l of this.labels) {
      l.obj.removeFromParent();
      l.el.remove();
    }
    this.labels = [];
    this.sorted = [];
    this.geoZones = [];
    this.lastGeoRects = [];
  }

  dispose() {
    this.clear();
    this.leaders.dispose();
    this.group.removeFromParent();
  }

  /** cached screen rects (CSS px) of panels */
  blockers: () => { left: number; top: number; right: number; bottom: number }[] = () => [];

  update(camera: THREE.Camera, viewW: number, viewH: number, dt: number, worldMatrix: THREE.Matrix4) {
    // Leader lines stop slightly short of the text anchor so they never pierce letters.
    this.leaders.begin();
    for (const l of this.labels) {
      if (!l.lead || !l.shown || !l.wanted) continue;
      const len = l.lead.length();
      if (len < 1e-4) continue;
      const pull = Math.max(0.45, 1 - Math.min(0.22, len * 0.25) / len);
      tmpEnd.copy(l.anchor).addScaledVector(l.lead, pull);
      this.leaders.seg(l.anchor.x, l.anchor.y, l.anchor.z, tmpEnd.x, tmpEnd.y, tmpEnd.z, "muted", 0.52);
    }
    this.leaders.end();

    this.timer -= dt;
    if (!this.forceNext && this.timer > 0) return;
    this.forceNext = false;
    this.timer = 0.1;

    // Pass 1: batch ALL DOM reads before any writes to eliminate forced synchronous reflows
    let missingMeasure = false;
    for (const l of this.sorted) {
      if (!l.w && l.el.isConnected) {
        l.w = l.el.offsetWidth;
        l.h = l.el.offsetHeight;
        if (!l.w) missingMeasure = true;
      } else if (!l.w) {
        missingMeasure = true;
      }
    }

    const camPos = (camera as THREE.PerspectiveCamera).position;
    const orthoCam = camera as THREE.OrthographicCamera;
    const isOrtho = !!orthoCam.isOrthographicCamera;
    const orthoHeight = isOrtho ? (orthoCam.top - orthoCam.bottom) / Math.max(0.05, orthoCam.zoom) : 1;

    const accepted: ScreenRect[] = [];
    for (const b of this.blockers()) {
      accepted.push({ x0: b.left, y0: b.top, x1: b.right, y1: b.bottom });
    }
    const geoRects: ScreenRect[] = [];
    for (const z of this.geoZones) {
      const r = projectGeoZone(z, worldMatrix, camera, viewW, viewH);
      if (r) geoRects.push(r);
    }
    this.lastGeoRects = geoRects;

    const showUpdates: [Label, boolean, number][] = [];

    for (const l of this.sorted) {
      if (!l.wanted) {
        showUpdates.push([l, false, 0]);
        continue;
      }
      tmp.copy(l.obj.position).applyMatrix4(worldMatrix);
      const dist = isOrtho ? orthoHeight * 1.75 : tmp.distanceTo(camPos);
      if (dist > l.maxDist || dist < l.minDist) {
        showUpdates.push([l, false, 0]);
        continue;
      }
      tmp.project(camera);
      if (tmp.z > 1 || tmp.z < -1) {
        showUpdates.push([l, false, 0]);
        continue;
      }
      if (!l.w) {
        showUpdates.push([l, true, 0]);
        this.timer = 0;
        continue;
      }
      const sx = (tmp.x * 0.5 + 0.5) * viewW;
      const sy = (-tmp.y * 0.5 + 0.5) * viewH;
      const cx = l.obj.center.x;
      const baseX0 = sx - l.w * cx - 4;
      const baseX1 = sx + l.w * (1 - cx) + 4;
      const baseY0 = sy - l.h / 2 - 3;
      const baseY1 = sy + l.h / 2 + 3;

      if (baseX0 < 4 || baseX1 > viewW - 4) {
        showUpdates.push([l, false, 0]);
        continue;
      }

      // Collision nudging: try vertical shifts before giving up (never displace noNudge quantitative ticks)
      let placed = false;
      let chosenNudge = 0;
      const offsets = l.noNudge ? [0] : NUDGE_OFFSETS;
      for (const dy of offsets) {
        const y0 = baseY0 + dy;
        const y1 = baseY1 + dy;
        if (y0 < 4 || y1 > viewH - 4) continue;
        const hitPanel = accepted.some((a) => baseX0 < a.x1 && baseX1 > a.x0 && y0 < a.y1 && y1 > a.y0);
        const hitGeo = !l.allowGeoOverlap && geoRects.some((g) => baseX0 < g.x1 && baseX1 > g.x0 && y0 < g.y1 && y1 > g.y0);
        if (!hitPanel && !hitGeo) {
          accepted.push({ x0: baseX0, y0, x1: baseX1, y1 });
          placed = true;
          chosenNudge = dy;
          break;
        }
      }
      showUpdates.push([l, placed, chosenNudge]);
    }

    // Pass 2: batch ALL DOM writes after reads
    for (const [l, vis, dy] of showUpdates) {
      if (l.shown !== vis) {
        l.shown = vis;
        l.el.classList.toggle("off", !vis);
      }
      if (l.nudgeY !== dy) {
        l.nudgeY = dy;
        l.el.style.marginTop = dy !== 0 ? `${dy}px` : "";
      }
    }

    if (missingMeasure) this.forceNext = true;
  }
}
