import * as THREE from "three";
import { configEquals } from "../data/presets";
import { buildRoundModel, type RoundModel } from "../data/roundModel";
import {
  buildTimelineEvents,
  computeTelemetry,
  roundPlan,
  type RoundPlan,
  type Telemetry,
  type TimelineEvent,
} from "../data/telemetry";
import type { SceneId } from "../scenes/manifest";
import type { SceneCtx, SceneFactory, SceneMetaCtx, SceneModule } from "../scenes/types";
import { BoxField, type BoxFieldOpts } from "./boxfield";
import type { Engine } from "./engine";
import { LabelLayer } from "./labels";
import { LineBatch } from "./lines";
import { config, type Key, type State, type Store } from "./state";

// Owns the active scene: builds it, routes state and frames to it, and frees its GPU objects.
export class SceneHost {
  active: SceneModule | null = null;
  private fields: BoxField[] = [];
  private batches: LineBatch[] = [];
  private group: THREE.Group | null = null;
  labels: LabelLayer | null = null;
  round: RoundModel;
  tele: Telemetry;
  plan: RoundPlan;
  t = 0; // ms in the round
  window: [number, number] = [0, 1];
  private mountSeq = 0;
  private cachedBlockers: { left: number; top: number; right: number; bottom: number }[] = [];

  constructor(
    private engine: Engine | null,
    private store: Store,
    private loadFactory: (id: SceneId) => Promise<SceneFactory>,
  ) {
    const s = store.s;
    const cfg = config(s);
    this.round = buildRoundModel(cfg, s.preset, s.after);
    this.tele = computeTelemetry(cfg, s.preset, s.after, this.round);
    this.plan = roundPlan(this.tele.roundMs, this.round.draft.drafterInvoked, this.round.cfg);
  }

  recompute(s: State) {
    const cfg = config(s);
    this.round = buildRoundModel(cfg, s.preset, s.after);
    this.tele = computeTelemetry(cfg, s.preset, s.after, this.round);
    this.plan = roundPlan(this.tele.roundMs, this.round.draft.drafterInvoked, this.round.cfg);
    this.updateWindow(s);
    this.engine?.markDirty();
  }

  metaCtx(): SceneMetaCtx {
    return {
      tele: () => this.tele,
      plan: () => this.plan,
      round: () => this.round,
      opt: (scene, key, def) => this.store.opt(scene, key, def),
      state: () => this.store.s,
      navigate: (patch) => this.store.set(patch),
      t: () => this.t,
    };
  }

  updateWindow(s: State) {
    const w = this.active?.window?.(this.plan, s) ?? [0, this.plan.total];
    this.window = w;
    if (this.t < w[0]) this.t = w[0];
    else if (this.t > w[1]) this.t = this.t <= w[1] + 1e-4 ? w[1] : w[0];
  }

  seek(tMs: number) {
    const [w0, w1] = this.window;
    this.t = Math.min(w1, Math.max(w0, tMs));
    if (this.engine) {
      this.active?.frame(0, this.t, this.store.s);
      this.engine.markDirty();
    }
  }

  getGeoRects() {
    return this.labels?.getLastGeoRects() ?? [];
  }

  events(s: State): TimelineEvent[] {
    if (this.active?.events) return this.active.events(this.plan, s, this.metaCtx());
    return buildTimelineEvents(this.plan, this.window[0], this.window[1], this.round.draft.drafterInvoked);
  }

  invalidateBlockers() {
    if (typeof document === "undefined") {
      this.cachedBlockers = [];
      return;
    }
    this.cachedBlockers = [
      ...document.querySelectorAll(".cap, .rail, .bottom, .top, .insp:not(.empty), .eqbar:not(.empty), .phase-top, .phase-card, .cake-map, .phase-play"),
    ]
      .filter((e) => getComputedStyle(e).display !== "none")
      .map((e) => {
        const r = e.getBoundingClientRect();
        return { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
      })
      .filter((r) => r.right > r.left && r.bottom > r.top);
    this.labels?.invalidate();
    this.engine?.markDirty();
  }

  async mount(id: SceneId, flyMs = 900, opts?: { preserveCamera?: boolean }): Promise<SceneModule | null> {
    const seq = ++this.mountSeq;
    const factory = await this.loadFactory(id);
    if (seq !== this.mountSeq) return null;

    this.unmount();
    const mod = factory();
    if (mod.options) this.store.validateSceneOpts(id, mod.options);
    const s = this.store.s;
    if (this.round.presetId !== s.preset || this.round.after !== s.after || !configEquals(this.round.cfg, config(s))) {
      this.recompute(s);
    }

    if (this.engine) {
      const group = new THREE.Group();
      group.name = id;
      this.engine.root.add(group);
      const labels = new LabelLayer(group);
      labels.blockers = () => this.cachedBlockers;
      this.group = group;
      this.labels = labels;
      const ctx: SceneCtx = {
        engine: this.engine,
        root: group,
        labels,
        store: this.store,
        field: (o: BoxFieldOpts) => {
          const f = new BoxField(o);
          this.fields.push(f);
          this.engine?.fields.add(f);
          group.add(f.group);
          return f;
        },
        lines: (cap: number, order?: number) => {
          const b = new LineBatch(cap, order);
          b.obj.userData.batch = b;
          this.batches.push(b);
          group.add(b.obj);
          return b;
        },
        tele: () => this.tele,
        plan: () => this.plan,
        round: () => this.round,
        opt: (key: string) => {
          const def = mod.options?.find((o) => o.key === key)?.def ?? "";
          return this.store.opt(id, key, def);
        },
        t: () => this.t,
      };
      this.active = mod;
      mod.build(ctx);
      mod.sync(s, null);
      this.updateWindow(s);
      this.t = this.window[0];
      const v = mod.views[s.viewIdx ?? 0] ?? mod.views[0];
      if (opts?.preserveCamera) this.engine.updateViewBoundsOnly(v?.bounds);
      else if (v) this.engine.flyTo(v.pos, v.target, flyMs, v.bounds);
      if (s.tMs !== undefined && s.tMs >= this.window[0] && s.tMs <= this.window[1] + 1e-4) {
        this.t = Math.min(this.window[1], s.tMs);
      }
      this.invalidateBlockers();
      this.engine.markDirty();
    } else {
      // Headless / WebGL-unavailable fallback: preserve metadata & equation without 3D allocations
      this.active = mod;
      this.updateWindow(s);
      this.t =
        s.tMs !== undefined && s.tMs >= this.window[0] && s.tMs <= this.window[1] + 1e-4
          ? Math.min(this.window[1], s.tMs)
          : this.window[0];
    }
    return mod;
  }

  unmount() {
    if (!this.active) return;
    this.active.dispose?.();
    for (const f of this.fields) {
      this.engine?.fields.delete(f);
      f.dispose();
    }
    for (const b of this.batches) b.dispose();
    this.labels?.dispose();
    this.group?.removeFromParent();
    this.fields = [];
    this.batches = [];
    this.labels = null;
    this.group = null;
    this.active = null;
    this.engine?.highlight(null);
    this.engine?.pin(null);
  }

  sync(s: State, changed: Set<Key>) {
    if (!this.engine) return;
    this.active?.sync(s, changed);
    this.engine.markDirty();
  }

  frame(dt: number, s: State) {
    const [w0, w1] = this.window;
    if (s.playing) {
      const span = Math.max(1e-6, w1 - w0);
      this.t += ((dt * 1000) / 12000) * span * s.speed;
      if (this.t > w1) this.t = w0 + ((this.t - w0) % span);
    }
    if (!this.engine) return;
    this.active?.frame(dt, this.t, s);
    if (this.labels && this.group) {
      this.group.updateMatrixWorld();
      this.labels.update(this.engine.camera, this.engine.viewW, this.engine.viewH, dt, this.group.matrixWorld);
    }
  }

  describeField(fieldName: string, index: number) {
    if (!Number.isInteger(index) || index < 0) return null;
    if (this.fields.length) {
      const f = this.fields.find((x) => x.name === fieldName);
      if (!f || !f.group.visible) return null;
      return f.describe?.(index) ?? null;
    }
    return this.active?.describeObject?.(fieldName, index, this.store.s, this.metaCtx()) ?? null;
  }

  dispose() {
    this.mountSeq++;
    this.unmount();
  }
}
