import type { WorkloadId } from "./facts";

export type Dcut = "off" | "0.25" | "0.20";
export type AttnPrec = "bf16" | "head8" | "qvgo8" | "k8" | "broad8";
export type Shortlist = "200058" | "65536" | "49152";
export type L2023 = "mxfp8" | "nvfp4";
export type Tier = "stock" | "fused" | "turbo";

export interface Config {
  R: number;
  workload: WorkloadId;
  dcut: Dcut;
  attn: AttnPrec;
  shortlist: Shortlist;
  l2023: L2023;
}

export interface ControlOption<T extends string = string> {
  v: T;
  label: string;
  hint?: string;
}

export interface RangeControlSchema {
  kind: "range";
  key: "R";
  hashKey: "R";
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
}

export interface EnumControlSchema<K extends keyof Config = keyof Config, T extends string = string> {
  kind: "enum";
  key: K;
  hashKey: string;
  label: string;
  hint: string;
  defaultValue: T;
  options: readonly ControlOption<T>[];
}

export type ControlSchema =
  | RangeControlSchema
  | EnumControlSchema<"workload", WorkloadId>
  | EnumControlSchema<"dcut", Dcut>
  | EnumControlSchema<"attn", AttnPrec>
  | EnumControlSchema<"shortlist", Shortlist>
  | EnumControlSchema<"l2023", L2023>;

export const CONTROL_SCHEMAS = {
  R: {
    kind: "range",
    key: "R",
    hashKey: "R",
    label: "Rows R",
    hint: "Draft verification rows: routes = 8R; L2 scratch and expert overlap scale with active rows",
    min: 1,
    max: 16,
    step: 1,
    defaultValue: 8,
  },
  workload: {
    kind: "enum",
    key: "workload",
    hashKey: "wl",
    label: "Workload",
    hint: "Exp 13 measured routing overlap at R = 8 (affects unique experts lit per layer visit)",
    defaultValue: "chat1",
    options: [
      { v: "chat1", label: "1 chat", hint: "Single chat · 25.31 distinct experts at R = 8 (measured Exp 13)" },
      { v: "chat2", label: "2 chats", hint: "Two chats · 28.10 distinct experts at R = 8 (measured Exp 13)" },
      { v: "chatcode", label: "Chat + code", hint: "Chat + code · 31.85 distinct experts at R = 8 (measured Exp 13)" },
    ],
  },
  dcut: {
    kind: "enum",
    key: "dcut",
    hashKey: "dcut",
    label: "D-Cut τ",
    hint: "Prune draft branches with cumulative probability ∏p < τ (v2 0.25, v3 0.20; keeps root + row 1)",
    defaultValue: "off",
    options: [
      { v: "off", label: "off", hint: "No branch pruning (all R rows active)" },
      { v: "0.25", label: "0.25", hint: "Turbo v2 cutoff (τ = 0.25 at T = 0; 5.97/8 active rows in Exp 11 probe, dcut_telemetry_0325.json)" },
      { v: "0.20", label: "0.20", hint: "Turbo v3 cutoff (τ = 0.20 at T = 0; 6.52/8 active rows in Exp 11 probe, dcut_telemetry_0325.json)" },
    ],
  },
  attn: {
    kind: "enum",
    key: "attn",
    hashKey: "attn",
    label: "Attention",
    hint: "Attention & head precision profile",
    defaultValue: "bf16",
    options: [
      { v: "bf16", label: "bf16", hint: "Released BF16 attention projections & target head" },
      { v: "head8", label: "head8", hint: "Candidate B: 8-bit shared head only; all attention projections remain BF16" },
      { v: "qvgo8", label: "qvgo8", hint: "Candidate C: Q, Gate, V, O at 8-bit gs32; K, R, Sink stay BF16" },
      { v: "k8", label: "k 8b", hint: "Cand C + 8-bit k_proj (14.9× pos-4 KL spike; breaks [K;R;Sink] pack)" },
      { v: "broad8", label: "all 8b", hint: "naive_tb8: Q, K, V, Gate, O at 8-bit gs64 (R & Sink stay BF16; reverses spotlight winner)" },
    ],
  },
  shortlist: {
    kind: "enum",
    key: "shortlist",
    hashKey: "sl",
    label: "Shortlist",
    hint: "Drafter vocabulary candidate rows scored on lm_head",
    defaultValue: "200058",
    options: [
      { v: "200058", label: "200,058", hint: "Full unpadded vocabulary" },
      { v: "65536", label: "65,536", hint: "Turbo v3 shortlist + up to 2,048 OOV prompt tokens" },
      { v: "49152", label: "49,152", hint: "Exp 15 frequency-ranked shortlist + up to 2,048 OOV prompt tokens (local use)" },
    ],
  },
  l2023: {
    kind: "enum",
    key: "l2023",
    hashKey: "l20",
    label: "Layers 20–23",
    hint: "Expert weight quantization for the final four layers (20–23)",
    defaultValue: "mxfp8",
    options: [
      { v: "mxfp8", label: "MXFP8", hint: "Released 8-bit FP8 E4M3 + E8M0 scale per 32" },
      { v: "nvfp4", label: "NVFP4", hint: "Exp 12 trial: 4-bit FP4 E2M1 + E4M3 per 16 (rejected: −6.1% tok/s, +0.532% ppl)" },
    ],
  },
} as const satisfies Record<keyof Config, ControlSchema>;

export const CONTROL_ORDER: readonly (keyof Config)[] = ["R", "workload", "dcut", "attn", "shortlist", "l2023"];

export interface HardwareProfile {
  readonly id: string;
  readonly name: string;
  readonly rooflineGBs: number;
  readonly src: string;
}
