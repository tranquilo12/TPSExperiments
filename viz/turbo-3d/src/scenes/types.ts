import type * as THREE from "three";
import type { BoxField, BoxFieldOpts, InspectInfo } from "../core/boxfield";
import type { Engine } from "../core/engine";
import type { LabelLayer } from "../core/labels";
import type { LineBatch } from "../core/lines";
import type { Key, State, Store } from "../core/state";
import type { RoundModel } from "../data/roundModel";
import type { RoundPlan, Telemetry, TimelineEvent } from "../data/telemetry";
import type { SceneId } from "./manifest";

export interface ViewBounds {
  min: [number, number, number];
  max: [number, number, number];
}

export interface CameraView {
  name: string;
  pos: [number, number, number];
  target: [number, number, number];
  bounds?: ViewBounds;
}

export interface SceneOptionValue {
  v: string;
  label: string;
  title?: string;
  /** Sibling scene option updates applied atomically with this value (e.g., `pass` alongside `layer`). */
  also?: Readonly<Record<string, string>>;
}

export interface SceneOption {
  key: string;
  label: string;
  values: SceneOptionValue[];
  def: string;
  /** Optional matcher returning the active option value from state, or `""` when no predefined button matches. */
  match?(s: State): string;
  /** Optional status text shown beneath the option control when the active visit/pass is not covered by a predefined button (or distinguishes pass 3 vs pass 2). */
  activeNote?(s: State, meta: SceneMetaCtx): string | null;
}

export interface SceneObjectRef {
  label: string;
  field: string;
  index: number;
}

export interface SceneCtx {
  engine: Engine;
  root: THREE.Group;
  labels: LabelLayer;
  store: Store;
  field(o: BoxFieldOpts): BoxField;
  lines(cap: number, renderOrder?: number): LineBatch;
  tele(): Telemetry;
  plan(): RoundPlan;
  round(): RoundModel;
  opt(key: string): string;
  t(): number;
}

export interface SceneMetaCtx {
  tele(): Telemetry;
  plan(): RoundPlan;
  round(): RoundModel;
  opt(scene: SceneId, key: string, def: string): string;
  state(): State;
  navigate(patch: Partial<State>): void;
  t(): number;
}

export interface SceneModule {
  id: SceneId;
  title: string;
  tab: string;
  views: CameraView[];
  options?: SceneOption[];
  /** time window of the round that this scene plays, in ms (default: the whole round) */
  window?(plan: RoundPlan, s: State): [number, number];
  build(ctx: SceneCtx): void;
  /** state → targets. changed = null on first sync */
  sync(s: State, changed: Set<Key> | null): void;
  /** per frame. t = round time in ms */
  frame(dt: number, t: number, s: State): void;
  caption(s: State, meta?: SceneMetaCtx): string;
  /** live synchronized formula rendered in the bottom equation bar (works with or without WebGL) */
  equation?(t: number, s: State, meta?: SceneMetaCtx): { html: string; label: string } | null;
  /** optional display phase label overriding default STEP_NAMES[st.step] (for instructional clocks like vocab) */
  phaseLabel?(t: number, s: State, meta?: SceneMetaCtx): string | null;
  /** optional formatted progress / time readout overriding default ms readout in the bottom bar */
  timeDisplay?(t: number, s: State, meta?: SceneMetaCtx): string | null;
  /** keyboard-accessible list of principal inspectable objects in this scene */
  objects?(s: State, meta?: SceneMetaCtx): SceneObjectRef[];
  /** WebGL-free fallback object description for inspectable items */
  describeObject?(field: string, index: number, s: State, meta?: SceneMetaCtx): InspectInfo | null;
  /** ordered step events within this scene's active window */
  events?(plan: RoundPlan, s: State, meta?: SceneMetaCtx): TimelineEvent[];
  dispose?(): void;
}

export type SceneFactory = () => SceneModule;

export const smooth = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/** deterministic PRNG so every load shows the same routes */
export function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}
