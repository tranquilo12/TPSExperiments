# Metal on the local M3 Max

## What can this Mac run?

### Takeaway

Fixed-grid designs can run through Python MLX now. Native indirect dispatch and argument-buffer changes need additional integration.

### Cited Findings

- Direct queries on 25 November 2026 returned macOS 27.2.1 (26B131), Xcode 27.2 (27B52), SDK 27.2 and an Apple M3 Max with 40 GPU cores and 128 GiB of unified memory. MLX reports applegpu_g15s. The driver reports Metal 4. The hardware reports Apple GPU family 9 and rejects Apple family 10. [Apple architecture](https://developer.apple.com/videos/play/tech-talks/111375/) · [Original benchmark device](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_expert_tile.json)
- The device supports tier 2 argument buffers and 32,768 bytes of threadgroup memory. A trivial pipeline compiled with the runtime Metal API and launched no GPU work. It reported SIMD width 32 and 1,024 maximum threads per group. Query that limit on each actual pipeline. [Apple pipeline properties](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate) · [Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
- MLX and mlx-metal report 0.32.5, mlx-dspark 0.21.3, and mlx-vlm 0.8.1. All nine recorded live configuration and source hashes match. The unchanged target revision is c9d028302cd0f035fdf8e7e91f089a4ce94d2195. The DFlash 2 revision is 4f9088ea66c21f2b99ed657d1941c306b03e84d2. Both local snapshots exist. [Manifest](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_manifest.json)
- Provenance detail: the original DFlash file value c3daa870… is the final cache object's basename. The actual file SHA-256 is 217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee, over 989,975,616 bytes. It matches the pinned publisher LFS digest. Record revisions and byte hashes distinctly. [Pinned Hugging Face LFS metadata](https://huggingface.co/api/models/incoai/Inkling-2-Mini-DFlash2/revision/4f9088ea66c21f2b99ed657d1941c306b03e84d2?blobs=true)
- Reproducible direct queries were sw_vers, xcodebuild -version, system_profiler SPDisplaysDataType, xcrun --sdk macosx --show-sdk-version, mx.device_info(), and MTLCreateSystemDefaultDevice(). Swift inspected supportsFamily(.apple9/.apple10), argumentBuffersSupport == .tier2, counterSets, supportsCounterSampling and maxThreadgroupMemoryLength. No inference ran.

### Inferences

- Runtime compilation works for Python and a native implementation with runtime source compilation. xcrun finds the metal wrapper, but its version query gave “cannot execute tool 'metal' due to missing Metal Toolchain”. A native build that compiles a standalone metallib offline needs that optional component. The MLX wheel includes a precompiled metallib. [MLX Python kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) · [MLX extension build](https://ml-explore.github.io/mlx/build/html/dev/extensions.html)

### Gaps

- A whole-word search of the installed mlx-dspark Python code and benchmark implementation found no “guild” identifier. The records establish no dependency on a tool of that name. Grid geometry and GPU family have distinct meanings. An intended external scheduler or experiment tracker would need identification. [Protocol](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_protocol.json)

## Which changes belong in MLX or native Metal?

### Takeaway

Keep each output address and reduction unchanged. Test alternate tile traversal and group geometry before considering extra buffers or a new command encoder.

### Cited Findings

- MLX exposes source, header, templates, grid, threadgroup and named array inputs/outputs. Its default contiguous-input setting can copy non-contiguous views. With ensure_row_contiguous=False, a kernel can use supplied shape and strides. Outputs are row contiguous. The installed implementation supports a safe math mode by default. [MLX custom kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) · [Installed API](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx/core/fast.pyi:196)
- The installed expert dispatch uses a (32, 2, 1) threadgroup. Each of two SIMD groups owns four output channels. A launch binds stacked expert weight and scale arrays. The source already provides an eight-element buffer-view optimization for persistent weights to reduce early MLX command buffer commits. It does not bind a resource per expert. [Source and binding rationale](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx_dspark/inkling_kernels.py:275)
- Apple describes threadgroup walk order as a dense GEMM cache-locality variable, including Morton mapping. Its MPP neural accelerator discussion concerns M5. The traversal method transfers as an experiment on M3. [Apple MPP guide, §2.3.3](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
- Apple family 9 allocates shader-core storage dynamically among registers, threadgroup data and cache. Additional staging and barriers can reduce useful residency. Occupancy and cache behavior need measurement. [Apple GPU architecture](https://developer.apple.com/videos/play/tech-talks/111375/) · [Apple family 9 profiling](https://developer.apple.com/videos/play/tech-talks/111374/)
- Metal supports GPU-written indirect dispatch dimensions. A first pass produces descriptors and a count for a later pass. The Python kernel wrapper accepts host grid dimensions. It exposes no indirect grid, argument-buffer encoder or manual residency API. The installed MLX C++ wrapper offers fixed dispatch and dynamic threadgroup memory; its raw compute encoder getter is private. A native bridge or scoped backend extension must preserve MLX scheduling, lifetime and read/write tracking. [Apple indirect dispatch](https://developer.apple.com/documentation/metal/specifying-drawing-and-dispatch-arguments-indirectly) · [MLX extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html) · [Installed encoder interface](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx/include/mlx/backend/metal/device.h:48)
- Argument buffers can reduce CPU binding work. Indirect resources need residency declarations. Scope barriers, fences or framework hazard tracking to the actual producer/consumer dependency. A threadgroup barrier cannot order all threadgroups in a grid. [Argument buffers](https://developer.apple.com/documentation/metal/managing-groups-of-resources-with-argument-buffers) · [Apple residency](https://developer.apple.com/documentation/metal/tracking-the-resource-residency-of-argument-buffers) · [Resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization)

### Inferences

- Try a fixed-grid swizzle that enumerates nearby output blocks per expert, then its alternative that enumerates expert blocks within an output band. Physical group execution order and cache hits are not guaranteed. Keep logical route IDs, K traversal, type casts and deterministic combine sequence.
- Evaluate one, two, and four SIMD groups per threadgroup while preserving four output channels per SIMD group. Update the output stride and dispatch dimensions together. A change to thread count alone can produce overlapping writes. Branch or guard tail channels and benchmark each packed format.
- Stage only shared input activation fragments or route descriptors when data show repeated use. Different output channels usually need different weight rows. Each explicit copy, synchronization and additional live range must recover its cost.
- A one-time reversible weight repack needs corresponding scale and group metadata transforms, bound-buffer lifetime, peak memory and initialization-time checks. Prefer an index-only traversal first. The current same-buffer short-view optimization must survive any repack.
- Reserve native argument tables for a trace showing CPU encoder overhead. They do not reduce expert weight traffic. Reserve GPU indirect dispatch for a substantial measured empty-grid cost; compare against a fixed-grid compact descriptor path. A CPU readback for the exact count forces a synchronization per layer. A fixed oversized grid still schedules its inactive groups.

### Gaps

- No binding overhead, cache hit ratio, inactive-group time, or candidate occupancy has been measured here. Generic dense GEMM benchmarks and Metal features do not establish a sparse verification speedup.

## How should the Mac measure verification cost?

### Takeaway

Capture a warmed short replay for diagnosis. Keep capture and per-stage synchronization out of the timed trial.

### Cited Findings

- MLX exports mx.metal.start_capture and stop_capture. Its guide specifies MTL_CAPTURE_ENABLED=1 before process launch and a new capture path. Warm and evaluate before capture, then evaluate the exact computation inside the capture. A debug MLX build can improve kernel source and labels. [MLX GPU capture](https://ml-explore.github.io/mlx/build/html/dev/metal_debugger.html) · [Installed capture interface](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx/core/metal.pyi:27)
- xctrace lists the Metal System Trace template on this Mac. The public Metal device API advertised only a timestamp counter set, with stage-boundary counter sampling and no dispatch-boundary counter sampling. Xcode replay and Instruments offer separate facilities; actual counter visibility depends on the capture. [Apple family 9 profiling](https://developer.apple.com/videos/play/tech-talks/111374/) · [GPU timeline](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline)
- The existing council compared isolated projections and entire verification logits/features on matched prefixes. It used paired timings and held release settings fixed. [Verified kernel evidence](/Users/shriramsunder/Projects/Research/inkling-bench/baselines/council_expert_tile.json)

### Inferences

- Separate CPU encoding gaps and command-buffer boundaries from busy GPU execution. Split elapsed time across route selection, gate/up/down projections, activation and combine. Record any observable cache, limiter and occupancy counters separately. System GPU percent cannot identify these costs.
- For a timing verdict, rerun identical routes with warm pipelines and synchronized outer timing. Check kernel parity, layer output, whole verification and genuine decode. Record prepack and cold compilation costs separately.

### Gaps

- No candidate kernel, instrumentation capture, inference or GPU benchmark ran in this research. Per-kernel bottlenecks, working-set costs and the attainable TPS change remain open.

