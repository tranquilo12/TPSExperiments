import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  ATTN_PRECISION_RESULTS,
  ATTN_SPOTLIGHT,
  DCUT_EMPIRICAL,
  DISPATCH_COUNTS,
  DRAFTER_BYTES_BF16,
  DRAFTER_BYTES_Q8,
  EXP12,
  MODEL,
  MXFP8,
  NVFP4,
  NVFP4_MXFP8_RATIO,
  SCRATCH,
  decomposePasses,
  expertBytes,
  projBytes,
  scratchLayout,
  tileGeometry,
} from "../data/facts";
import { EXP10_CAND_ARMS, PRESETS } from "../data/presets";
import { buildRoundModel, resolveAttnPacking, validateTreeProbabilities } from "../data/roundModel";
import { HEAD_Q8, attnBytesPerVisit, computeTelemetry } from "../data/telemetry";

describe("Kernel constants & tensor geometry ground truth", () => {
  it("computes exact L2 scratch offsets and R=8 / R=16 footprints", () => {
    const r8 = scratchLayout(8);
    expect(r8.end).toBe(741_376); // 724 KiB (bridge.cpp comment says ~722 KB)
    expect(SCRATCH.DATA).toBe(4096);

    const r16 = scratchLayout(16);
    expect(r16.end).toBe(SCRATCH.TOTAL);
    expect(r16.end).toBe(1_478_656);
  });

  it("computes exact NVFP4 and MXFP8 projection & expert bytes and depth ratio", () => {
    expect(projBytes(NVFP4)).toBe(1_492_992);
    expect(projBytes(MXFP8)).toBe(2_737_152);
    expect(NVFP4_MXFP8_RATIO).toBeCloseTo(6 / 11, 8);
    expect(512 * (expertBytes(MXFP8) - expertBytes(NVFP4))).toBe(1_911_029_760);
  });

  it("matches inkling_kernels.fast_variant tileGeometry across NVFP4 & MXFP8", () => {
    const nvUp = tileGeometry(4, 2304, 16);
    expect(nvUp).toEqual({ fast: false, vpt: 8, block: 256, sstep: 2, slices: 9, tail: 0 });

    const nvDown = tileGeometry(4, 1152, 16);
    expect(nvDown).toEqual({ fast: false, vpt: 8, block: 256, sstep: 2, slices: 5, tail: 128 });

    const mxUp = tileGeometry(8, 2304, 32);
    expect(mxUp).toEqual({ fast: true, vpt: 8, block: 256, sstep: 4, slices: 9, tail: 0 });

    const mxDown = tileGeometry(8, 1152, 32);
    expect(mxDown).toEqual({ fast: false, vpt: 4, block: 128, sstep: 8, slices: 9, tail: 0 });
  });

  it("decomposes run_tile<V> passes without padding to oversized V", () => {
    expect(decomposePasses(1)).toEqual([1]);
    expect(decomposePasses(4)).toEqual([4]);
    expect(decomposePasses(5)).toEqual([4, 1]);
    expect(decomposePasses(8)).toEqual([4, 4]);
    expect(decomposePasses(9)).toEqual([4, 4, 1]);
  });

  it("computes exact BF16, qvgo8, and naive_tb8 broad8 attention bytes & O groups", () => {
    expect(attnBytesPerVisit("bf16")).toBe(53_784_576);
    // broad8 = naive_tb8: Q,K,V,Gate,O at gs64 (1.0625 B/w), R & Sink stay bf16 (2 B/w)
    expect(attnBytesPerVisit("broad8")).toBe(29_454_336);
    expect(attnBytesPerVisit("broad8") * MODEL.visits).toBe(1_413_808_128);

    const qvgo = resolveAttnPacking("qvgo8", false, true);
    expect(qvgo.projections.o.kGroups).toBe(96);
    expect(qvgo.projections.q.kGroups).toBe(72);

    const broad = resolveAttnPacking("broad8", false, true);
    expect(broad.projections.o.kGroups).toBe(48);
    expect(broad.projections.r.bits).toBe(16);
    expect(broad.projections.sink.bits).toBe(16);
  });

  it("computes exact drafter BF16 & Q8 byte sizes and shared lm_head size", () => {
    expect(DRAFTER_BYTES_BF16).toBe(783_876_096);
    expect(DRAFTER_BYTES_Q8).toBe(429_428_736);
    expect(HEAD_Q8).toBe(521_054_208);
    expect(DISPATCH_COUNTS.stockSingle).toBe(16);
    expect(DISPATCH_COUNTS.stockVerify).toBe(22);
    expect(DISPATCH_COUNTS.fused).toBe(8);
    expect(DISPATCH_COUNTS.turbo).toBe(6);
    expect(PRESETS["exp12-mxfp8"].anchor.tps.v).toBeCloseTo(108.935, 3);
    expect(PRESETS["exp12-mxfp8"].anchor.roundMs.v).toBeCloseTo(35.7418, 4);
    expect(PRESETS["exp12-mxfp8"].anchor.tokensPerRound.v).toBeCloseTo(3.8935, 4);
    expect(PRESETS["turbo-v2"].anchor.tps.v).toBeCloseTo(107.84, 2);
    expect(PRESETS["turbo-v2"].headline).toBeCloseTo(112.17, 2);
    expect(DCUT_EMPIRICAL["0.20"].src).toContain("Exp 11");
    expect(DCUT_EMPIRICAL["0.25"].src).toContain("Exp 11");
    expect(validateTreeProbabilities()).toBe(true);
  });
});

describe("Source JSON cross-check against repo records", () => {
  const repoRoot = path.resolve(__dirname, "../../../../");
  const lockPath = path.join(repoRoot, "docs/paper/publication.lock.json");
  const exp10Path = path.join(repoRoot, "experiments/10-unified-single-stream-baseline/runs/unified_m3max.json");
  const exp11v2Path = path.join(repoRoot, "experiments/11-m3max-turbo-v2-v3/runs/m3max_turbo2_final.json");
  const exp11v3Path = path.join(repoRoot, "experiments/11-m3max-turbo-v2-v3/runs/m3max_turbo3_final.json");

  it("matches publication.lock.json & raw JSON benchmark files unconditionally", () => {
    expect(fs.existsSync(exp10Path)).toBe(true);
    const e10 = JSON.parse(fs.readFileSync(exp10Path, "utf8"));
    const candB: { text: string; prob: number }[] = e10.kl_visual.spotlights[0].distributions.cand_b_head8;
    expect(ATTN_PRECISION_RESULTS.head8.compose.v).toBeCloseTo(candB.find((x) => x.text === "compose")!.prob * 100, 3);
    expect(ATTN_PRECISION_RESULTS.head8.coding.v).toBeCloseTo(candB.find((x) => x.text === "coding")!.prob * 100, 3);

    const candK8: { text: string; prob: number }[] = e10.kl_visual.spotlights[0].distributions.cand_c_plus_kproj8;
    expect(ATTN_PRECISION_RESULTS.k8.compose.v).toBeCloseTo(candK8.find((x) => x.text === "compose")!.prob * 100, 3);
    expect(ATTN_PRECISION_RESULTS.k8.coding.v).toBeCloseTo(candK8.find((x) => x.text === "coding")!.prob * 100, 3);
    expect(ATTN_SPOTLIGHT.trueNext).toBe("couple");

    expect(fs.existsSync(exp11v2Path)).toBe(true);
    const v2 = JSON.parse(fs.readFileSync(exp11v2Path, "utf8"));
    expect(v2.t0.turbo2_mean_ms_rd).toBeCloseTo(35.84, 2);
    expect(PRESETS["turbo-v2"].headline).toBeCloseTo(v2.t0.turbo2_mean_tps, 2);

    expect(fs.existsSync(exp11v3Path)).toBe(true);
    const v3 = JSON.parse(fs.readFileSync(exp11v3Path, "utf8"));
    expect(PRESETS["turbo-v3"].anchor.tps.v).toBeCloseTo(v3.t0_summary.turbo3_tps, 2);
    const vals = Object.values(v3.t0_summary.per_workload) as { turbo2_accept: number; turbo3_accept: number }[];
    expect(PRESETS["turbo-v2"].anchor.tokensPerRound.v).toBeCloseTo(
      vals.reduce((a, w) => a + w.turbo2_accept, 0) / vals.length,
      3,
    );
    expect(PRESETS["turbo-v3"].anchor.tokensPerRound.v).toBeCloseTo(
      vals.reduce((a, w) => a + w.turbo3_accept, 0) / vals.length,
      3,
    );

    expect(fs.existsSync(lockPath)).toBe(true);
    const lock = JSON.parse(fs.readFileSync(lockPath, "utf8"));
    expect(Number(lock.values.C0)).toBeCloseTo(PRESETS["turbo-v1"].anchor.tps.v, 2);
    expect(Number(lock.values.Cms0)).toBeCloseTo(PRESETS["turbo-v1"].anchor.roundMs.v, 2);
    expect(Number(lock.values.turbo2_tps0)).toBeCloseTo(PRESETS["turbo-v2"].anchor.tps.v, 2);
    expect(Number(lock.values.turbo3_ms_rd0)).toBeCloseTo(PRESETS["turbo-v3"].anchor.roundMs.v, 2);
    expect(EXP12.nvfp4.tps.v).toBeCloseTo(Number(String(lock.values.four).split("|").pop()!.trim()), 1);

    const exp06Path = path.join(repoRoot, "experiments/06-turbo-megamoe-qvgo8/runs/turbo_final_bench.json");
    expect(fs.existsSync(exp06Path)).toBe(true);
    const e06 = JSON.parse(fs.readFileSync(exp06Path, "utf8"));
    const d4 = (["short_code", "long_code", "math_reasoning", "chat_prose"] as const).map(
      (k) => e06.t0.base[k].accept as number,
    );
    expect(PRESETS.dflash2.anchor.tokensPerRound.v).toBeCloseTo(d4.reduce((a, x) => a + x, 0) / 4, 3);
    expect(PRESETS.dflash2.anchor.tokensPerRound.src).toContain("t0.base");
    expect(PRESETS.dflash2.anchor.tokensPerRound.src).not.toContain("(mean_accept)");

    expect(EXP10_CAND_ARMS.bf16.tps.v).toBeCloseTo(e10.arms.turbo_cand_a_bf16.t0.mean_tps, 2);
    expect(EXP10_CAND_ARMS.bf16.roundMs.v).toBeCloseTo(e10.arms.turbo_cand_a_bf16.t0.mean_ms_per_round, 2);
    expect(EXP10_CAND_ARMS.bf16.tokensPerRound.v).toBeCloseTo(e10.arms.turbo_cand_a_bf16.t0.mean_accept, 3);
    expect(EXP10_CAND_ARMS.head8.tps.v).toBeCloseTo(e10.arms.turbo_cand_b_head8.t0.mean_tps, 2);
    expect(EXP10_CAND_ARMS.head8.roundMs.v).toBeCloseTo(e10.arms.turbo_cand_b_head8.t0.mean_ms_per_round, 2);
    expect(EXP10_CAND_ARMS.head8.tokensPerRound.v).toBeCloseTo(e10.arms.turbo_cand_b_head8.t0.mean_accept, 3);
  });

  it("matches an independent hand-computed byte & 329.1 GB/s roofline oracle (no helper reuse)", () => {
    const H = 2304;
    const I = 1152;
    const wPerProj = H * I; // 2,654,208
    const nvProj = wPerProj / 2 + wPerProj / 16; // 1,492,992 B
    const mxProj = wPerProj + wPerProj / 32; // 2,737,152 B
    const nvExpert = 3 * nvProj; // 4,478,976 B
    const mxExpert = 3 * mxProj; // 8,211,456 B

    // Attention dims: q=3072, gate=3072, v=1024, k=1024, r=384, sink=24, o=3072×2304
    const attnTotalWeights = H * (3072 + 3072 + 1024 + 1024 + 384 + 24) + 3072 * H; // 26,892,288
    const attnBf16Visit = attnTotalWeights * 2; // 53,784,576 B
    const qvgoWeights = H * (3072 + 3072 + 1024) + 3072 * H; // 23,592,960 (8b gs32 -> 1.125 B/w = 1 + 4/32)
    const krsWeights = H * (1024 + 384 + 24); // 3,299,328 (bf16 -> 2 B/w)
    const attnQvgo8Visit = qvgoWeights * (1 + 4 / 32) + krsWeights * 2; // 33,190,656 B

    const ctrlBytes = 24 * 4 * 589_824 * 2; // 113,246,208 B
    const headFp32 = 201_024 * H * 4;
    const headQ8 = 201_024 * H * (1 + 8 / 64);

    const drafterLayerW = H * (32 * 128) * 2 + H * (8 * 128) * 2 + 3 * H * 6912; // 71,303,168
    const drafterDense = 5 * drafterLayerW + 2304 * 9216;
    const drafterConvSel = 10 * 576 * 2304 + 256 * 2304;
    const drafterBf16 = (drafterDense + drafterConvSel) * 2;
    const drafterQ8 = drafterDense * (1 + 4 / 64) + drafterConvSel * 2;

    const oracle = (opts: {
      u: number;
      nvVisits: number;
      mxVisits: number;
      attnVisit: number;
      routerBpw: number;
      headBytes: number;
      drafterBytes: number;
      draftShortlistRows: number;
    }) => {
      const moe = opts.u * (opts.nvVisits * nvExpert + opts.mxVisits * mxExpert);
      const attn = 48 * opts.attnVisit;
      const router = 48 * 128 * H * opts.routerBpw;
      const draftHead = opts.draftShortlistRows * H * (1 + 8 / 64);
      const total = moe + attn + router + ctrlBytes + opts.headBytes + opts.drafterBytes + draftHead;
      const floorMs = (total / (329.1 * 1e9)) * 1000;
      return { total, floorMs };
    };

    // Independent coupon-collector bisection for u(6.52) from Exp 13 measured u(8)=25.3125
    let lo = 8.0001;
    let hi = 128;
    for (let i = 0; i < 80; i++) {
      const pPool = (lo + hi) / 2;
      const u = pPool * (1 - Math.pow(1 - 8 / pPool, 8));
      if (u < 25.3125) lo = pPool;
      else hi = pPool;
    }
    const pPool = (lo + hi) / 2;
    const uDcut20 = pPool * (1 - Math.pow(1 - 8 / pPool, 6.52));

    const cases = [
      {
        id: "stock" as const,
        expected: oracle({
          u: 8,
          nvVisits: 44,
          mxVisits: 4,
          attnVisit: attnBf16Visit,
          routerBpw: 2,
          headBytes: headFp32,
          drafterBytes: 0,
          draftShortlistRows: 0,
        }),
      },
      {
        id: "turbo-v1" as const,
        expected: oracle({
          u: 25.3125,
          nvVisits: 44,
          mxVisits: 4,
          attnVisit: attnQvgo8Visit,
          routerBpw: 4,
          headBytes: headQ8,
          drafterBytes: drafterBf16,
          draftShortlistRows: 201_024,
        }),
      },
      {
        id: "turbo-v3" as const,
        expected: oracle({
          u: uDcut20,
          nvVisits: 44,
          mxVisits: 4,
          attnVisit: attnQvgo8Visit,
          routerBpw: 4,
          headBytes: headQ8,
          drafterBytes: drafterQ8,
          draftShortlistRows: 65_536,
        }),
      },
      {
        id: "exp12-mxfp8" as const,
        expected: oracle({
          u: uDcut20,
          nvVisits: 44,
          mxVisits: 4,
          attnVisit: attnQvgo8Visit,
          routerBpw: 4,
          headBytes: headQ8,
          drafterBytes: drafterQ8,
          draftShortlistRows: 65_536,
        }),
      },
      {
        id: "exp12" as const,
        expected: oracle({
          u: uDcut20,
          nvVisits: 48,
          mxVisits: 0,
          attnVisit: attnQvgo8Visit,
          routerBpw: 4,
          headBytes: headQ8,
          drafterBytes: drafterQ8,
          draftShortlistRows: 65_536,
        }),
      },
    ];

    for (const c of cases) {
      const p = PRESETS[c.id];
      const rm = buildRoundModel(p.config, c.id, p.tier === "turbo");
      const tel = computeTelemetry(p.config, c.id, p.tier === "turbo", rm);
      expect(tel.bytes.total).toBeCloseTo(c.expected.total, 0);
      expect(tel.floorMs).toBeCloseTo(c.expected.floorMs, 6);
    }
  });

  it("records exact 27 Nov Part I benchmark dates and Candidate C source identifier", () => {
    expect(PRESETS.stock.session).toContain("27 Nov");
    expect(PRESETS.fused.session).toContain("27 Nov");
    expect(PRESETS["turbo-v1"].session).toContain("27 Nov");
    expect(PRESETS.dflash2.session).toContain("25 Nov");
    expect(PRESETS.dflash2.notes[0]).toContain("27 Nov paired session");
    expect(PRESETS["turbo-v1"].anchor.tokensPerRound.src).toContain("arms.turbo_cand_c_qvgo8.t0.mean_accept");
    expect(PRESETS["turbo-v2"].anchor.tokensPerRound.src).toContain("per_workload");
    expect(PRESETS["turbo-v2"].anchor.tokensPerRound.src).toContain("turbo2_accept");
    expect(PRESETS["turbo-v2"].anchor.tokensPerRound.src.toLowerCase()).toContain("first");
    expect(PRESETS["turbo-v3"].anchor.tokensPerRound.src).toContain("per_workload");
    expect(PRESETS["turbo-v3"].anchor.tokensPerRound.src).toContain("turbo3_accept");
    expect(PRESETS["turbo-v3"].anchor.tokensPerRound.src.toLowerCase()).toContain("first");
    expect(JSON.stringify(PRESETS)).not.toContain("26 Nov");
  });
});
