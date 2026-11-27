# Experiments and verification for Inkling

## Which research methods transfer to Metal?

### Takeaway

Use route metadata to map logical work to the GPU, and measure the cost of that mapping. Keep the order of floating-point operations within each result.

### Cited Findings

- Hoque et al. compared row-major, column-major and grouped tile traversal for small MoE inference GEMMs after observing poor L2 reuse. They also tested Split-K with inter-block atomic additions. Their results concern Triton on A100 and H100. The tile order is a useful independent variable. Atomic split reductions change the order of arithmetic. [Accelerating MoE model inference with Locality-Aware Kernel Design](https://pytorch.org/blog/accelerating-moe-model/)
- NVIDIA describes mapping a flat tile number to a specific matrix and its output tile. It compares GPU-side and host-precomputed schedules. A triangular example shows how mapping work only to active tiles can reduce empty work. This is a precedent for building a list of occupied expert runs on the GPU. [CUTLASS Grouped Kernel Schedulers](https://docs.nvidia.com/cutlass/4.5.0/media/docs/cpp/grouped_scheduler.html)
- Wright et al. use a persistent work distribution and grouped launch order to improve locality. Their comparison baseline loops over groups, and their training measurements use H100. Inkling already groups experts into a projection dispatch. Its logical mapping can change without adding one dispatch per expert. [Accelerating MoE’s with a Triton Persistent Cache-Aware Grouped GEMM Kernel](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/) · [Installed projection code](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx_dspark/inkling_kernels.py:317)
- Gale et al. represent variable expert occupancy with block-sparse operations. Their design keeps all selected routes and avoids a fixed capacity per expert. Their scope is training. At Inkling widths 1–8, constructing or padding blocks can cost more than the work saved. [MegaBlocks, MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/file/5a54f79333768effe7e8927bcccffe40-Paper-mlsys2023.pdf)
- Gong et al. separate dispatch gaps from time spent inside active kernels, discard numerically invalid variants, and tune on representative routing distributions. Their preprint studies fused MoE decoding with E4M3 activations and weights, 128×128 scales, Hopper tensor cores and CUDA graph execution. Retain the measurement method. The Apple quantization formats, synchronization and runtime differ. [MonoMoE, sections 2.1 and 3.4–4.1](https://arxiv.org/html/2609.04244v1)

### Inferences

- Rank two work mappings before changing arithmetic. First, use a GPU-built run table with a fixed set of threadgroups that stride over valid work. Second, change only the mapping of expert runs and output bands to logical group IDs. The second change does not enforce a physical execution order on Metal.
- Factor the experiment. Compare baseline and schedule only, then baseline and packing only. Run the combined design only if each passes parity. Record route metadata and inverse indices, weight bytes, scale bytes, output bytes and prepacking cost. A saved weight read is not a measured DRAM transaction. If small groups per expert preclude useful weight reuse, test input-activation reuse across output bands.
- Pin the original per-route reduction, rounding, scale order and original top-k combine order. An unordered atomic sum or Split-K reduction may reproduce a tolerance threshold and still fail the bitwise requirement.

### Gaps

- None of these sources provides an end-to-end TPS claim for this Inkling revision on M3 Max. Their results do not establish a winning swizzle, a resident grid size, or the cause of the previous regression.

## How should the first performance experiment work?

### Takeaway

Replay a fixed routing workload first. Accept a candidate for free generation only after it reduces whole verification time on held-out prefixes.

### Cited Findings

- The historical tile experiment used two real prefixes, 121 and 158 tokens, at one continuation offset. It timed widths 1, 6 and 8, with three warmups per arm and 12 paired observations per cell. Each sample started with a fresh cache. Timing included verification, evaluation and synchronization. The code reset the verification transaction after timing. [Kernel data](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_expert_tile.json) · [Verifier](/Users/shriramsunder/Projects/Research/inkling-bench/inkling_bench/expert_tile.py:324)
- The artifact records 2,016 launch replays, 126,720 routes, histograms and parity outcomes. The harness captured activation, projection and routing inputs in process. The saved JSON contains summaries and output hashes. Reproduce the captured tensors from the pinned weights, prompt and continuation files. It is not a saved binary tensor trace. [Capture logic](/Users/shriramsunder/Projects/Research/inkling-bench/inkling_bench/expert_tile.py:473) · [Saved artifacts](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_evidence_index.json)
- MLX documents `MTL_CAPTURE_ENABLED=1`, a fresh trace path, and `mx.metal.start_capture` and `stop_capture`. A debug MLX build can add shader sources and labels. Apple distinguishes utilization from limiter counters. Low occupancy alone does not identify register pressure. [MLX Metal Debugger](https://ml-explore.github.io/mlx/build/html/dev/metal_debugger.html) · [Apple, Metal Compute on MacBook Pro](https://developer.apple.com/videos/play/tech-talks/10580/)

### Inferences

1. Pin GPU, MLX, shader source, weight revision, cap, packing and attention dispatch. Keep production idle and use the isolated cache. Record setup time and peak allocation for every physical repack. Ensure two simultaneously loaded model copies do not distort measurements.
2. Use three stages. Time the isolated populated-route projection, then routing plus all expert projections and combine, then the synchronized target verification. Separate instrumentation from release timing. Report CPU encoding, dispatch counts and GPU elapsed time. Compare occupancy with limiter and memory bandwidth counters when available. Count launch dimensions and empty groups even if hardware counters are unavailable.
3. Include singletons, heavily shared experts, and mixed patterns from both NVFP4 and MXFP8 layers. Warm each compiled variant. Use rotated, real layer weights in addition to same-layer hot repeats. A hot single-layer replay can overstate cache benefits. Reserve several prefix positions from different prompts, including a long physical context and sampled generations, for confirmation. Fix the design and gates before inspecting these held-out inputs.
4. Proposed gate for a new exact kernel: retain the earlier 3% improvement at width 8 on both original prompts. Add a second session, held-out prefixes, and a predeclared width-1/6 regression limit of 2%. The prior protocol only flagged width-1 slowdowns above 2%; extending this to an acceptance rule and to width 6 is a new proposal. Alternate AB/BA with A/A controls. Report absolute differences in milliseconds and paired uncertainty. Include sync, metadata construction, copies and inverse scatter in the timed operator. Stop if the measured critical-path saving cannot exceed timing noise. [Original gate and timings](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_expert_tile.json)
5. The 100 TPS goal has a concrete budget. The previous greedy chat round committed about 3.15 tokens and took about 49.6 ms. With fixed acceptance, it must take about 31.5 ms, a saving of about 18.1 ms. If the removable critical-path cost is less than 18.1 ms, that candidate cannot achieve 100 TPS alone on that prompt. Overlapping dispatches must not be counted twice. [Recorded rounds](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_confirmation_raw.json.gz)

### Gaps

- Recorded whole-verify times cannot isolate memory bandwidth, register spills or CPU binding overhead. If source-level pipeline counters are unavailable, report the missing evidence and base decisions on paired synchronized timings.

## Which checks can detect a silent quality loss?

### Takeaway

Use bitwise equivalence against the installed kernel for an exact rewrite. Use a separate stock target and full generation checks to catch shared errors or cache corruption.

### Cited Findings

- The existing harness compares the candidate, installed kernel and MLX gather quantized multiplication. It compares finite logits and tapped features bitwise. It includes constructed and captured routes, both index conventions, and a deliberate one-bit corruption. The recorded widths for equality were 1, 5, 6, 7, 8, 12 and 16. Widths 12 and 16 exercise a different routing backend. [Kernel parity harness](/Users/shriramsunder/Projects/Research/inkling-bench/inkling_bench/expert_tile.py:281) · [Routing fallback](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx_dspark/inkling_kernels.py:541)
- The separate stock target scored distributions at widths 1, 4, 6, 7 and 8. The council also checked 768 greedy positions and 12,288 sampled tokens per arm. The sampled threshold used a one-sided 95% upper confidence bound of 0.05 nats/token in candidate-minus-control mean negative log likelihood. That is a finite quality diagnostic. [Distribution baseline](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_independent_logits.json) · [Quality decision](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_quality_decision.json)
- Speculative sampling preserves the target distribution when acceptance uses the correct target and proposal probabilities and rejection samples from their normalized positive difference. A kernel that silently changes target probabilities changes that premise. Equal seeds do not generally produce identical paths in two different samplers. [Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)

### Inferences

1. For each real route, compare the *logical* expert ID, top-k slot, unnormalized and normalized score, mapped source and destination, per-projection rounded value, and final result. Internal sorted lists may differ. Require no missing or duplicate writes by validating the route permutation. Test ties at ranks 8 and 9, cold/empty experts, all singleton experts, one hot expert, tails at tile boundaries, mixed precision and both fast/ordinary paths where they exist. Cover width 1, 6 and 8 plus the wider fallback. [Router tie and combine rules](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx_dspark/inkling_kernels.py:381)
2. Compare native stored payload bits for tensors with the same dtype and shape. Check finite outputs separately. Restore the same input tensors, active cache state, position and RNG inputs for each side. Compare every accepted position and features. Force rejection at the first, middle and last draft positions, plus full acceptance and EOS. For trees, choose a non-first branch. Following a rollback or prefix restore, compare the actual subsequent logits with a fresh reference prefill. Include cache boundaries at 2,047, 2,048 and 2,049 tokens. A stale uncommitted cache slot can be harmless; compare semantically live state and the next step rather than raw allocator padding.
3. When the algorithm and sampler are identical in both arms, replay the same predetermined proposals and uniforms. Require the same acceptance decisions, residual probabilities, next token and committed length. Compare to stock independently on shared prefixes. If changing a sampler, verify its law separately on small finite distributions, including disjoint and identical support. A histogram alone cannot establish exactness. Any bit difference from the installed path disqualifies a candidate claiming exact schedule-only equivalence, even if its stock score is within tolerance.
4. Only after these inexpensive checks, repeat the speed and quality confirmation on the same candidate artifact. Retain the original paired aggregate threshold of 3%, lower bound above zero gain, A/A noise check, all workload ratios at least 0.98, 16 sampled seeds and all 22 local tasks. Report chat separately and label subsequent greedy throughput continuation-specific after the first divergent token. [Predeclared protocol](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_protocol.json) · [Bench workflow](/Users/shriramsunder/Projects/Research/inkling-bench/README.md)

### Gaps

- Forced rejection/commit paths, live-state comparisons and held-out-route speed gates above are proposed additions. The existing fixed-prefix tile benchmark explicitly aborts each transaction. Short capture-only equality cannot establish correctness for rollback, sampling, tree verification or arbitrary prompts.
