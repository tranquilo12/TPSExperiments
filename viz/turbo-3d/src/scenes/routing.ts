import { solvePool, WORKLOADS, type WorkloadId } from "../data/facts";
import { rng } from "./types";

export interface Route {
  idx: number; // original route slot t = row·8 + rank
  row: number;
  rank: number;
  expert: number;
  w: number; // normalized gate weight × route_scale
}
export interface Run {
  expert: number;
  first: number;
  count: number;
}
export interface Routing {
  routes: Route[];
  sorted: Route[]; // turbo_route order: by expert, then original slot
  runs: Run[];
  unique: number;
  byExpert: Map<number, Route[]>;
}

// A seeded routing sample. Rows draw 8 distinct experts from an effective pool sized so that the
// expected distinct count at R = 8 equals the measured Exp 13 value for the workload.
export function sampleRouting(R: number, workload: WorkloadId, mask?: boolean[]): Routing {
  const pool = Math.round(solvePool(WORKLOADS[workload].u8.v));
  const r = rng(0x5eed + pool * 7);
  const perm = Array.from({ length: 128 }, (_, i) => i);
  for (let i = 127; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [perm[i], perm[j]] = [perm[j]!, perm[i]!];
  }
  const hot = perm.slice(0, pool);
  const routes: Route[] = [];
  for (let row = 0; row < R; row++) {
    const pick = new Set<number>();
    while (pick.size < 8) pick.add(hot[Math.floor(r() * hot.length)]!);
    const raw = [...pick].map((e) => ({ e, s: 0.2 + r() * 0.8 }));
    raw.sort((a, b) => b.s - a.s);
    const tot = raw.reduce((a, x) => a + x.s, 0);
    if (mask && mask[row] === false) continue;
    raw.forEach((x, rank) => routes.push({ idx: row * 8 + rank, row, rank, expert: x.e, w: (x.s / tot) * 8 }));
  }
  const sorted = [...routes].sort((a, b) => a.expert - b.expert || a.idx - b.idx);
  const runs: Run[] = [];
  const byExpert = new Map<number, Route[]>();
  sorted.forEach((rt, i) => {
    const last = runs[runs.length - 1];
    if (last && last.expert === rt.expert) last.count++;
    else runs.push({ expert: rt.expert, first: i, count: 1 });
    const list = byExpert.get(rt.expert) ?? [];
    list.push(rt);
    byExpert.set(rt.expert, list);
  });
  return { routes, sorted, runs, unique: runs.length, byExpert };
}
