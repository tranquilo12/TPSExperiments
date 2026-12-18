import * as THREE from "three";
import { theme, type Role } from "./theme";

// One draw call for many segments, rebuilt by the owner when its content changes.
// Dirty-checked per vertex so static lines emit zero GPU uploads when unchanged.
export class LineBatch {
  readonly obj: THREE.LineSegments;
  private pos: Float32Array;
  private col: Float32Array;
  private n = 0;
  private prevN = -1;
  private dirty = false;
  dropped = 0;
  readonly cap: number;
  private posAttr: THREE.BufferAttribute;
  private colAttr: THREE.BufferAttribute;

  constructor(cap: number, renderOrder = 4) {
    this.cap = cap;
    this.pos = new Float32Array(cap * 6);
    this.col = new Float32Array(cap * 8);
    const g = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.colAttr = new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute("position", this.posAttr);
    g.setAttribute("color", this.colAttr);
    g.setDrawRange(0, 0);
    const m = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false });
    this.obj = new THREE.LineSegments(g, m);
    this.obj.frustumCulled = false;
    this.obj.renderOrder = renderOrder;
  }

  begin() {
    this.n = 0;
    this.dropped = 0;
    this.dirty = false;
  }

  seg(ax: number, ay: number, az: number, bx: number, by: number, bz: number, role: Role, alpha = 1, alphaB = alpha) {
    if (this.n >= this.cap) {
      this.dropped++;
      return;
    }
    const c = theme.color(role);
    const p = this.n * 6;
    const q = this.n * 8;
    const pos = this.pos;
    const col = this.col;

    // Compare in Float32 space so settled JS doubles like 0.52 never trigger spurious buffer invalidations
    const fax = Math.fround(ax);
    const fay = Math.fround(ay);
    const faz = Math.fround(az);
    const fbx = Math.fround(bx);
    const fby = Math.fround(by);
    const fbz = Math.fround(bz);

    if (
      pos[p] !== fax ||
      pos[p + 1] !== fay ||
      pos[p + 2] !== faz ||
      pos[p + 3] !== fbx ||
      pos[p + 4] !== fby ||
      pos[p + 5] !== fbz
    ) {
      pos[p] = fax;
      pos[p + 1] = fay;
      pos[p + 2] = faz;
      pos[p + 3] = fbx;
      pos[p + 4] = fby;
      pos[p + 5] = fbz;
      this.dirty = true;
    }

    const fr = Math.fround(c.r);
    const fg = Math.fround(c.g);
    const fb = Math.fround(c.b);
    const fa = Math.fround(alpha);
    const fab = Math.fround(alphaB);

    if (
      col[q] !== fr ||
      col[q + 1] !== fg ||
      col[q + 2] !== fb ||
      col[q + 3] !== fa ||
      col[q + 4] !== fr ||
      col[q + 5] !== fg ||
      col[q + 6] !== fb ||
      col[q + 7] !== fab
    ) {
      col[q] = fr;
      col[q + 1] = fg;
      col[q + 2] = fb;
      col[q + 3] = fa;
      col[q + 4] = fr;
      col[q + 5] = fg;
      col[q + 6] = fb;
      col[q + 7] = fab;
      this.dirty = true;
    }
    this.n++;
  }

  segV(a: THREE.Vector3, b: THREE.Vector3, role: Role, alpha = 1, alphaB = alpha) {
    this.seg(a.x, a.y, a.z, b.x, b.y, b.z, role, alpha, alphaB);
  }

  /** polyline through points */
  path(pts: THREE.Vector3[], role: Role, alpha = 1) {
    for (let i = 0; i + 1 < pts.length; i++) this.segV(pts[i]!, pts[i + 1]!, role, alpha);
  }

  /** directional arrowhead at tip along direction (dx, dy, dz) */
  arrow(tx: number, ty: number, tz: number, dx: number, dy: number, dz: number, size: number, role: Role, alpha = 1) {
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-5) return;
    const ux = dx / len;
    const uy = dy / len;
    const uz = dz / len;
    // Pick an orthogonal vector not parallel to u
    let px = -uy;
    let py = ux;
    let pz = 0;
    const plen = Math.hypot(px, py, pz);
    if (plen < 1e-4) {
      px = 0;
      py = -uz;
      pz = uy;
    } else {
      px /= plen;
      py /= plen;
    }
    const bx = tx - ux * size;
    const by = ty - uy * size;
    const bz = tz - uz * size;
    const w = size * 0.45;
    this.seg(tx, ty, tz, bx + px * w, by + py * w, bz + pz * w, role, alpha);
    this.seg(tx, ty, tz, bx - px * w, by - py * w, bz - pz * w, role, alpha);
  }

  /** zero-allocation axis-aligned box outline */
  box(cx: number, cy: number, cz: number, sx: number, sy: number, sz: number, role: Role, alpha = 1) {
    const x0 = cx - sx / 2;
    const x1 = cx + sx / 2;
    const y0 = cy - sy / 2;
    const y1 = cy + sy / 2;
    const z0 = cz - sz / 2;
    const z1 = cz + sz / 2;
    // bottom rectangle (y0)
    this.seg(x0, y0, z0, x1, y0, z0, role, alpha);
    this.seg(x1, y0, z0, x1, y0, z1, role, alpha);
    this.seg(x1, y0, z1, x0, y0, z1, role, alpha);
    this.seg(x0, y0, z1, x0, y0, z0, role, alpha);
    // top rectangle (y1)
    this.seg(x0, y1, z0, x1, y1, z0, role, alpha);
    this.seg(x1, y1, z0, x1, y1, z1, role, alpha);
    this.seg(x1, y1, z1, x0, y1, z1, role, alpha);
    this.seg(x0, y1, z1, x0, y1, z0, role, alpha);
    // verticals
    this.seg(x0, y0, z0, x0, y1, z0, role, alpha);
    this.seg(x1, y0, z0, x1, y1, z0, role, alpha);
    this.seg(x1, y0, z1, x1, y1, z1, role, alpha);
    this.seg(x0, y0, z1, x0, y1, z1, role, alpha);
  }

  end() {
    if (this.dirty || this.n !== this.prevN) {
      if (this.n > 0) {
        this.posAttr.clearUpdateRanges();
        this.posAttr.addUpdateRange(0, this.n * 6);
        this.colAttr.clearUpdateRanges();
        this.colAttr.addUpdateRange(0, this.n * 8);
      }
      this.posAttr.needsUpdate = true;
      this.colAttr.needsUpdate = true;
      this.obj.geometry.setDrawRange(0, this.n * 2);
      this.prevN = this.n;
    }
  }

  dispose() {
    this.obj.geometry.dispose();
    (this.obj.material as THREE.Material).dispose();
    this.obj.removeFromParent();
  }
}
