import type { SceneFactory } from "./types";

export type SceneId =
  | "pipeline"
  | "moe-cube"
  | "scratch"
  | "attn-pack"
  | "packed-attn"
  | "vocab"
  | "quant-ceiling";

export type RelevantControl = "after" | "R" | "workload" | "dcut" | "attn" | "shortlist" | "l2023";

export interface SceneMeta {
  id: SceneId;
  index: number;
  tab: string;
  title: string;
  question: string;
  relevantControls: readonly RelevantControl[];
  loader: () => Promise<SceneFactory>;
}

export const SCENE_ORDER: readonly SceneId[] = [
  "pipeline",
  "moe-cube",
  "scratch",
  "attn-pack",
  "packed-attn",
  "vocab",
  "quant-ceiling",
];

export const SCENE_META: Record<SceneId, SceneMeta> = {
  pipeline: {
    id: "pipeline",
    index: 0,
    tab: "Pipeline",
    title: "End-to-end speculative round",
    question: "Where does a round spend its time, and what bytes cross unified memory?",
    relevantControls: ["after", "R", "workload", "dcut", "attn", "shortlist", "l2023"],
    loader: async () => (await import("./pipeline")).pipelineScene,
  },
  "moe-cube": {
    id: "moe-cube",
    index: 1,
    tab: "Expert cube",
    title: "3D MoE expert cube, route sorting & register reuse",
    question: "How does sorting routes turn 64 separate weight reads into ~28 shared passes?",
    relevantControls: ["after", "R", "workload", "dcut", "l2023"],
    loader: async () => (await import("./moeCube")).moeCube,
  },
  scratch: {
    id: "scratch",
    index: 2,
    tab: "L2 scratch",
    title: "Single-primitive L2 scratch & Exp 05 counter-example",
    question: "How do 6 dispatches share 1 scratch buffer—and why did shared-x Exp 05 lose?",
    relevantControls: ["after", "R", "dcut", "l2023"],
    loader: async () => (await import("./scratch")).scratchScene,
  },
  "attn-pack": {
    id: "attn-pack",
    index: 3,
    tab: "qvgo8",
    title: "Selective 8-bit attention packing & why Keys stay BF16",
    question: "Why can Q, Gate, V, and O drop to 8-bit while K must stay 16-bit BF16?",
    relevantControls: ["after", "R", "attn"],
    loader: async () => (await import("./attnPack")).attnPackScene,
  },
  "packed-attn": {
    id: "packed-attn",
    index: 4,
    tab: "Packed attention",
    title: "Packed attention & fused KV-sconv head prep",
    question: "How do R verify rows sweep the KV cache in one shared pass instead of 3R passes?",
    relevantControls: ["after", "R"],
    loader: async () => (await import("./packedAttn")).packedAttnScene,
  },
  vocab: {
    id: "vocab",
    index: 5,
    tab: "lm_head",
    title: "Vocabulary head sharing, shortlist & D-Cut pruning",
    question: "How do 8-bit sharing, frequency shortlists, and D-Cut cut the 201k-row logit head?",
    relevantControls: ["after", "R", "dcut", "attn", "shortlist"],
    loader: async () => (await import("./vocab")).vocabScene,
  },
  "quant-ceiling": {
    id: "quant-ceiling",
    index: 6,
    tab: "Speed ceiling",
    title: "Quantization speed ceiling (Exp 12)",
    question: "Why did making rounds 3.4% faster by quantizing layers 20–23 to NVFP4 make throughput drop?",
    relevantControls: ["after", "l2023"],
    loader: async () => (await import("./quantCeiling")).quantCeilingScene,
  },
};
