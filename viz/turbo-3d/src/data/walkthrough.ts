import type { SceneId } from "../scenes/manifest";
import type { AttnPrec, Dcut, PresetId, Shortlist } from "./presets";
import { Q_PER_KV_GROUP } from "./roundModel";

export interface StoryChapter {
  readonly scene: SceneId;
  readonly preset: PresetId;
  readonly after: boolean;
  readonly explode: number;
  readonly title: string;
  readonly takeaway: string;
  readonly opts?: Readonly<Record<string, string>>;
  readonly viewIdx?: number;
  readonly attn?: AttnPrec;
  readonly shortlist?: Shortlist;
  readonly dcut?: Dcut;
}

/** Canonical 11-chapter guided sequence separating R=1 kernel fusion (Ch 2) from R=8 speculative batching & run_tile<V> weight reuse (Ch 3–4). */
export const STORY_CHAPTERS: readonly StoryChapter[] = [
  {
    scene: "pipeline",
    preset: "stock",
    after: false,
    explode: 0,
    title: "Input token (R=1) & bandwidth wall (30.20)",
    takeaway:
      "Without a drafter, 1 prev-round anchor ('def') walks all 48 visits (8 experts/visit + 1.85 GB fp32 head across 16 MoE launches/visit) to emit 1 new token ('forward').",
  },
  {
    scene: "scratch",
    preset: "fused",
    after: false,
    explode: 0.25,
    title: "Fusion #1: Fused Metal dispatches for 1 token (46.94)",
    takeaway:
      "Custom Metal kernels collapse 16 → 8 MoE launches/visit and drop lm_head from 1.85 GB FP32 to 926 MB BF16, lifting single-token (R=1) decode to 46.94 tok/s — before any multi-token weight reuse.",
  },
  {
    scene: "pipeline",
    preset: "dflash2",
    after: false,
    explode: 0.25,
    viewIdx: 0,
    title: "Speculative width: DFlash 2 R=8 rows (96.58)",
    takeaway:
      "A 5-layer drafter keeps row 0 (prev anchor 'def') and proposes 7 draft tokens (R=8 total rows); one 48-visit target sweep checks target_next via walk_masked and emits matched drafts + 1 bonus token (4.43 mean).",
  },
  {
    scene: "moe-cube",
    preset: "dflash2",
    after: false,
    explode: 0.35,
    opts: { "moe-cube.scale": "toy", "moe-cube.layer": "3" },
    title: "Weight reuse at R=8: run_tile<V> shares decoded tiles (96.58)",
    takeaway:
      "With R=8 rows dispatching 64 routes onto ~25.3 distinct experts/visit, co-routed tokens share an expert: run_tile<V> decodes one tile into d[r,k] registers once and broadcasts across tokens at ~0 µs extra weight bandwidth.",
  },
  {
    scene: "scratch",
    preset: "turbo-v1",
    attn: "bf16",
    after: true,
    explode: 0.25,
    opts: { "scratch.variant": "v3" },
    title: "Fusion #2: Cand A MegaMoESConvOp v3 + Exp 03 (99.08)",
    takeaway:
      "MegaMoESConvOp v3 packs 6 MoE dispatches into 1 primitive sharing a 741,376 B L2/SLC scratch block (zero barrier between up ∥ gate) with 32 grid slots — lifting Cand A (BF16 head/attn) to 99.08 tok/s.",
  },
  {
    scene: "scratch",
    preset: "turbo-v1",
    attn: "bf16",
    after: true,
    explode: 0.25,
    opts: { "scratch.variant": "exp05" },
    title: "Rejected fusion: Exp 05 shared-x (+8.1..14.8% slower)",
    takeaway:
      "Sharing x trims only ~1.2% of reads at R=8 while measured shared-x kernels ran +8.1..14.8% slower (register pressure / lower occupancy is the leading hypothesis; Metal System Trace timed out) — showing why Cand A keeps separate pipelined up ∥ gate.",
  },
  {
    scene: "attn-pack",
    preset: "turbo-v1",
    attn: "qvgo8",
    after: true,
    explode: 0.3,
    opts: { "attn-pack.layer": "3" },
    title: "Fusion #3: Cand B head8 (100.11) → Cand C qvgo8 (105.98)",
    takeaway:
      "Cand B shares one 8-bit lm_head (−521 MB, 100.11 tok/s); Cand C also halves Q/Gate/V/O to 8b (105.98 tok/s, 22/22 tasks) while keeping k_proj at BF16 to avoid a 14.9× pos-4 KL spike.",
  },
  {
    scene: "packed-attn",
    preset: "turbo-v2",
    after: true,
    explode: 0.2,
    title: "Fusion #4: fused_kv_sconv & packed SDPA ≥ 64",
    takeaway:
      `4-tap causal sconv fuses K clip/V norm in-flight and lowering packed attention from 1,024 → 64 keys replaces ${Q_PER_KV_GROUP}R separate vector SDPA KV sweeps (${Q_PER_KV_GROUP * 8} at R=8; ${Q_PER_KV_GROUP} Q heads/KV head) with 1 packed SDPA pass.`,
  },
  {
    scene: "vocab",
    preset: "turbo-v2",
    after: true,
    explode: 0.25,
    viewIdx: 3,
    title: "GPU pruning: D-Cut row_mask[R] (107.84 / 112.17)",
    takeaway:
      "Cumulative ∏p ≥ τ pruning builds row_mask[R] on GPU with zero CPU sync, skipping pruned draft branches directly inside MegaMoESConvOp.",
  },
  {
    scene: "vocab",
    preset: "turbo-v3",
    after: true,
    explode: 0.25,
    viewIdx: 2,
    title: "Turbo v3: 65k shortlist + Metal tree (113.05)",
    takeaway:
      "Paired 29 Nov (+4.83%): 65,536 stock shortlist (−67.2% draft logits), GPU Metal tree, and D-Cut 0.20 (separate Exp 15 evaluates 49k empirical freq ranking).",
  },
  {
    scene: "quant-ceiling",
    preset: "exp12",
    after: true,
    explode: 0,
    title: "Speed ceiling: Exp 12 rejected NVFP4 L20–23 (102.26)",
    takeaway:
      "Requantizing L20–23 shaved −3.4% round time and −1.91 GB RAM, yet −9.3% acceptance sank throughput (−6.1%) and failed +0.50% M=1 PPL.",
  },
];
