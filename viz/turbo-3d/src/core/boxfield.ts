import * as THREE from "three";
import { theme, ROLE_INDEX, type Role } from "./theme";

// A field of machined architectural boxes drawn with two instanced draw calls:
//   1. faces (THREE.InstancedMesh with MeshStandardMaterial + per-instance alpha)
//   2. crisp 1px outer edges (instanced LineSegments reading the same instance matrices)
// Positions, sizes, and opacities move on critically damped springs and sleep cleanly at rest.

export interface InspectAction {
  label: string;
  onClick: () => void;
}

export interface InspectInfo {
  title: string;
  rows: [string, string][];
  eq?: string; // HTML; wrap the executing term in <b class="hot">…</b>
  note?: string;
  actions?: InspectAction[];
  field?: string;
  index?: number;
}

export interface BoxFieldOpts {
  count: number;
  name: string;
  opaque?: boolean;
  edges?: boolean;
  edgeOpacity?: number;
  pickable?: boolean;
  stiffness?: number;
  renderOrder?: number;
}

/** Build a lightly chamfered 1×1×1 architectural prism so edges catch subtle key/rim highlights. */
function makeBeveledUnitBox(bevel = 0.028): THREE.BufferGeometry {
  const s = new THREE.Shape();
  const h = 0.5 - bevel;
  s.moveTo(-h, -0.5);
  s.lineTo(h, -0.5);
  s.quadraticCurveTo(0.5, -0.5, 0.5, -h);
  s.lineTo(0.5, h);
  s.quadraticCurveTo(0.5, 0.5, h, 0.5);
  s.lineTo(-h, 0.5);
  s.quadraticCurveTo(-0.5, 0.5, -0.5, h);
  s.lineTo(-0.5, -h);
  s.quadraticCurveTo(-0.5, -0.5, -h, -0.5);

  const g = new THREE.ExtrudeGeometry(s, {
    depth: 1 - 2 * bevel,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 1,
    curveSegments: 1,
  });
  g.center();
  g.computeVertexNormals();
  return g;
}

const UNIT_BOX_RAW = new THREE.BoxGeometry(1, 1, 1);
const UNIT_BEVEL_BOX = makeBeveledUnitBox(0.028);
const UNIT_EDGES = new THREE.EdgesGeometry(UNIT_BOX_RAW);

const EDGE_VERT = /* glsl */ `
attribute vec4 im0; attribute vec4 im1; attribute vec4 im2; attribute vec4 im3;
attribute float iEA; attribute vec3 iEC;
varying float vA; varying vec3 vC;
void main() {
  mat4 m = mat4(im0, im1, im2, im3);
  vA = iEA; vC = iEC;
  gl_Position = projectionMatrix * modelViewMatrix * m * vec4(position, 1.0);
}`;
const EDGE_FRAG = /* glsl */ `
uniform float uOpacity;
varying float vA; varying vec3 vC;
void main() {
  if (vA * uOpacity < 0.01) discard;
  gl_FragColor = vec4(vC, vA * uOpacity);
  #include <colorspace_fragment>
}`;

const EPS = 1e-5;

export class BoxField {
  readonly group = new THREE.Group();
  readonly mesh: THREE.InstancedMesh;
  readonly edges: THREE.LineSegments | null = null;
  readonly n: number;
  visibleCount: number;
  private fieldVisible = true;
  readonly name: string;
  readonly opaque: boolean;
  describe: ((i: number) => InspectInfo | null) | null = null;
  onClick: ((i: number) => void) | null = null;

  private cur: Float32Array;
  private tgt: Float32Array;
  private vel: Float32Array;
  private aCur: Float32Array;
  private aTgt: Float32Array;
  private aVel: Float32Array;
  private edgeAlpha: Float32Array;
  private edgeColor: Float32Array;
  private role: Uint8Array;
  private edgeRole: Uint8Array;
  private edgeK: Float32Array;
  private alphaAttr: THREE.InstancedBufferAttribute;
  private eaAttr: THREE.InstancedBufferAttribute | null = null;
  private ecAttr: THREE.InstancedBufferAttribute | null = null;
  private matBuf: THREE.InstancedInterleavedBuffer | null = null;
  private movingGeom = false;
  private movingAlpha = false;
  private recolor = true;
  private committedOnce = false;
  stiffness: number;
  private boundsTimer = 0;

  constructor(o: BoxFieldOpts) {
    this.n = o.count;
    this.name = o.name;
    this.opaque = !!o.opaque;
    this.stiffness = o.stiffness ?? 90;
    const n = o.count;
    this.cur = new Float32Array(6 * n);
    this.tgt = new Float32Array(6 * n);
    this.vel = new Float32Array(6 * n);
    this.aCur = new Float32Array(n);
    this.aTgt = new Float32Array(n);
    this.aVel = new Float32Array(n);
    this.edgeAlpha = new Float32Array(n);
    this.edgeColor = new Float32Array(3 * n);
    this.role = new Uint8Array(n).fill(ROLE_INDEX.slab);
    this.edgeRole = new Uint8Array(n).fill(ROLE_INDEX.hair);
    this.edgeK = new Float32Array(n).fill(1);

    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: o.opaque ? 0.52 : 0.22,
      metalness: o.opaque ? 0.06 : 0.08,
      transparent: !o.opaque,
      depthWrite: !!o.opaque,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    mat.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float instanceAlpha;\nvarying float vInstAlpha;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvInstAlpha = instanceAlpha;");
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying float vInstAlpha;")
        .replace(
          "#include <color_fragment>",
          "#include <color_fragment>\ndiffuseColor.a *= vInstAlpha;\nif (diffuseColor.a < 0.004) discard;",
        );
      if (!this.opaque) {
        sh.fragmentShader = sh.fragmentShader.replace(
          "#include <dithering_fragment>",
          /* glsl */ `
#ifndef FLAT_SHADED
  float facing=abs(dot(normalize(vNormal),normalize(vViewPosition)));
  gl_FragColor.rgb+=pow(max(0.,1.-facing),2.6)*.22*vInstAlpha;
#endif
#include <dithering_fragment>`,
        );
      }
    };
    mat.customProgramCacheKey = () => this.opaque ? "boxfield-std-alpha-opaque" : "boxfield-std-alpha-glass";

    const g = UNIT_BEVEL_BOX.clone();
    this.alphaAttr = new THREE.InstancedBufferAttribute(this.aCur, 1);
    this.alphaAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute("instanceAlpha", this.alphaAttr);

    const mesh = new THREE.InstancedMesh(g, mat, n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * n), 3);
    mesh.frustumCulled = false;
    mesh.renderOrder = o.renderOrder ?? (o.opaque ? 0 : 2);
    mesh.userData.field = this;
    mesh.name = o.name;
    this.mesh = mesh;
    this.visibleCount = n;
    this.group.add(mesh);

    if (o.edges !== false) {
      const eg = new THREE.InstancedBufferGeometry();
      eg.setAttribute("position", UNIT_EDGES.getAttribute("position").clone());
      this.matBuf = new THREE.InstancedInterleavedBuffer(mesh.instanceMatrix.array as Float32Array, 16, 1);
      this.matBuf.setUsage(THREE.DynamicDrawUsage);
      for (let c = 0; c < 4; c++) eg.setAttribute(`im${c}`, new THREE.InterleavedBufferAttribute(this.matBuf, 4, c * 4));
      this.eaAttr = new THREE.InstancedBufferAttribute(this.edgeAlpha, 1);
      this.ecAttr = new THREE.InstancedBufferAttribute(this.edgeColor, 3);
      eg.setAttribute("iEA", this.eaAttr);
      eg.setAttribute("iEC", this.ecAttr);
      eg.instanceCount = n;
      const em = new THREE.ShaderMaterial({
        vertexShader: EDGE_VERT,
        fragmentShader: EDGE_FRAG,
        uniforms: { uOpacity: { value: o.edgeOpacity ?? (o.opaque ? 0.85 : 0.65) } },
        transparent: true,
        depthWrite: false,
      });
      const edges = new THREE.LineSegments(eg, em);
      edges.frustumCulled = false;
      edges.renderOrder = 3;
      this.edges = edges;
      this.group.add(edges);
    }
  }

  get isMoving(): boolean {
    return this.movingGeom || this.movingAlpha || this.recolor || !this.committedOnce;
  }

  /** Set the target box (centre + size). No-ops cleanly if unchanged so settled fields sleep. */
  set(i: number, x: number, y: number, z: number, sx: number, sy: number, sz: number, immediate = false) {
    const t = this.tgt;
    const c = this.cur;
    const k = 6 * i;
    const tgtDiff =
      Math.abs(t[k]! - x) > EPS ||
      Math.abs(t[k + 1]! - y) > EPS ||
      Math.abs(t[k + 2]! - z) > EPS ||
      Math.abs(t[k + 3]! - sx) > EPS ||
      Math.abs(t[k + 4]! - sy) > EPS ||
      Math.abs(t[k + 5]! - sz) > EPS;
    const curDiff =
      immediate &&
      (Math.abs(c[k]! - x) > EPS ||
        Math.abs(c[k + 1]! - y) > EPS ||
        Math.abs(c[k + 2]! - z) > EPS ||
        Math.abs(c[k + 3]! - sx) > EPS ||
        Math.abs(c[k + 4]! - sy) > EPS ||
        Math.abs(c[k + 5]! - sz) > EPS);
    if (!tgtDiff && !curDiff && this.committedOnce) return;

    t[k] = x;
    t[k + 1] = y;
    t[k + 2] = z;
    t[k + 3] = sx;
    t[k + 4] = sy;
    t[k + 5] = sz;
    if (immediate) {
      for (let j = 0; j < 6; j++) {
        c[k + j] = t[k + j]!;
        this.vel[k + j] = 0;
      }
    }
    this.movingGeom = true;
  }

  /** Set target opacity. Early-returns when target (and cur if immediate) already matches. */
  alpha(i: number, a: number, immediate = false) {
    const tgtDiff = Math.abs(this.aTgt[i]! - a) > EPS;
    const curDiff = immediate && Math.abs(this.aCur[i]! - a) > EPS;
    if (!tgtDiff && !curDiff && this.committedOnce) return;

    this.aTgt[i] = a;
    if (immediate) {
      this.aCur[i] = a;
      this.aVel[i] = 0;
    }
    this.movingAlpha = true;
  }

  paint(i: number, role: Role, edge: Role = "hair", edgeK = 1) {
    const r = ROLE_INDEX[role];
    const e = ROLE_INDEX[edge];
    const kChanged = Math.abs(this.edgeK[i]! - edgeK) > EPS;
    if (this.role[i] !== r || this.edgeRole[i] !== e || kChanged) {
      this.role[i] = r;
      this.edgeRole[i] = e;
      this.edgeK[i] = edgeK;
      this.recolor = true;
      if (kChanged) this.movingAlpha = true;
    }
  }

  hide(i: number, immediate = false) {
    this.alpha(i, 0, immediate);
  }

  setVisible(on: boolean) {
    this.fieldVisible = on;
    this.group.visible = on;
    this.mesh.visible = on;
    if (this.edges) this.edges.visible = on;
    if (!on) {
      this.visibleCount = 0;
      this.mesh.count = 0;
      if (this.edges) (this.edges.geometry as THREE.InstancedBufferGeometry).instanceCount = 0;
    } else {
      let maxVis = -1;
      for (let i = 0; i < this.n; i++) {
        if (this.aCur[i]! > 0.003 || this.aTgt[i]! > 0.003) maxVis = i;
      }
      const c = maxVis + 1;
      this.visibleCount = c;
      this.mesh.count = c;
      if (this.edges) (this.edges.geometry as THREE.InstancedBufferGeometry).instanceCount = c;
      this.movingAlpha = true;
    }
  }

  /** Snap all active springs immediately (for reduced-motion mode). */
  snapAll() {
    this.cur.set(this.tgt);
    this.vel.fill(0);
    this.aCur.set(this.aTgt);
    this.aVel.fill(0);
    this.movingGeom = true;
    this.movingAlpha = true;
  }

  /** current centre of instance i */
  center(i: number, out = new THREE.Vector3()) {
    const k = 6 * i;
    return out.set(this.cur[k]!, this.cur[k + 1]!, this.cur[k + 2]!).applyMatrix4(this.group.matrixWorld);
  }
  size(i: number, out = new THREE.Vector3()) {
    const k = 6 * i;
    return out.set(this.cur[k + 3]!, this.cur[k + 4]!, this.cur[k + 5]!);
  }
  visibleAlpha(i: number) {
    return this.aCur[i]!;
  }

  themeChanged() {
    this.recolor = true;
  }

  update(dt: number) {
    if (!this.movingGeom && !this.movingAlpha && !this.recolor && this.committedOnce) return;
    const n = this.n;
    const k = this.stiffness;
    const c = 2 * Math.sqrt(k);
    const h = Math.min(dt, 1 / 30);

    let maxGeomErr = 0;
    let visChanged = !this.committedOnce;
    const cur = this.cur;
    const tgt = this.tgt;
    const vel = this.vel;

    if (this.movingGeom || !this.committedOnce) {
      for (let j = 0; j < 6 * n; j++) {
        const e = tgt[j]! - cur[j]!;
        if (e === 0 && vel[j] === 0) continue;
        vel[j] = vel[j]! + (k * e - c * vel[j]!) * h;
        cur[j] = cur[j]! + vel[j]! * h;
        const ae = Math.abs(e) + Math.abs(vel[j]!) * 0.05;
        if (ae < 1e-4) {
          cur[j] = tgt[j]!;
          vel[j] = 0;
        } else if (ae > maxGeomErr) maxGeomErr = ae;
      }
    }

    let maxAlphaErr = 0;
    if (this.movingAlpha || !this.committedOnce) {
      let maxVis = -1;
      for (let i = 0; i < n; i++) {
        const prevVis = this.aCur[i]! > 0.003;
        const e = this.aTgt[i]! - this.aCur[i]!;
        if (e !== 0 || this.aVel[i] !== 0) {
          this.aVel[i] = this.aVel[i]! + (k * e - c * this.aVel[i]!) * h;
          this.aCur[i] = Math.min(1, Math.max(0, this.aCur[i]! + this.aVel[i]! * h));
          if (Math.abs(e) < 1e-3) {
            this.aCur[i] = this.aTgt[i]!;
            this.aVel[i] = 0;
          } else if (Math.abs(e) > maxAlphaErr) maxAlphaErr = Math.abs(e);
        }
        const nowVis = this.aCur[i]! > 0.003;
        if (nowVis) maxVis = i;
        if (nowVis !== prevVis) visChanged = true;
        this.edgeAlpha[i] = Math.min(1, this.aCur[i]! * 4) * this.edgeK[i]!;
      }
      const drawCount = this.fieldVisible ? maxVis + 1 : 0;
      this.visibleCount = drawCount;
      this.mesh.count = drawCount;
      if (this.edges) (this.edges.geometry as THREE.InstancedBufferGeometry).instanceCount = drawCount;
      this.alphaAttr.needsUpdate = true;
      if (this.eaAttr) this.eaAttr.needsUpdate = true;
      if (maxAlphaErr < 1e-4) this.movingAlpha = false;
    }

    if (this.movingGeom || visChanged || !this.committedOnce) {
      const m = this.mesh.instanceMatrix.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const b = 6 * i;
        const o = 16 * i;
        const vis = this.aCur[i]! > 0.003;
        m[o] = vis ? cur[b + 3]! : 0;
        m[o + 1] = 0;
        m[o + 2] = 0;
        m[o + 3] = 0;
        m[o + 4] = 0;
        m[o + 5] = vis ? cur[b + 4]! : 0;
        m[o + 6] = 0;
        m[o + 7] = 0;
        m[o + 8] = 0;
        m[o + 9] = 0;
        m[o + 10] = vis ? cur[b + 5]! : 0;
        m[o + 11] = 0;
        m[o + 12] = cur[b]!;
        m[o + 13] = cur[b + 1]!;
        m[o + 14] = cur[b + 2]!;
        m[o + 15] = 1;
      }
      this.mesh.instanceMatrix.needsUpdate = true;
      if (this.matBuf) this.matBuf.needsUpdate = true;
      this.boundsTimer -= dt;
      if (maxGeomErr < 1e-4) this.movingGeom = false;
      if (!this.movingGeom || this.boundsTimer <= 0) {
        this.mesh.computeBoundingSphere();
        this.mesh.computeBoundingBox();
        this.boundsTimer = 0.25;
      }
    }

    if (this.recolor) {
      const col = this.mesh.instanceColor!.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const fc = theme.color(this.role[i]!);
        col[3 * i] = fc.r;
        col[3 * i + 1] = fc.g;
        col[3 * i + 2] = fc.b;
        const ec = theme.color(this.edgeRole[i]!);
        this.edgeColor[3 * i] = ec.r;
        this.edgeColor[3 * i + 1] = ec.g;
        this.edgeColor[3 * i + 2] = ec.b;
      }
      this.mesh.instanceColor!.needsUpdate = true;
      if (this.ecAttr) this.ecAttr.needsUpdate = true;
      this.recolor = false;
    }

    this.committedOnce = true;
  }

  dispose() {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
    this.mesh.dispose();
    if (this.edges) {
      this.edges.geometry.dispose();
      (this.edges.material as THREE.Material).dispose();
    }
    this.group.removeFromParent();
  }
}
