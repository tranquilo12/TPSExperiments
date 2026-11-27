# Inkling Metal interface contract

**Draft 0.1 for review · Proposed Python API 1.0 · Proposed native ABI 1.0**

Python chooses the operation and the scheduling policy. Rust validates the request and describes the dispatch. A C++/Objective-C++ adapter executes it on the MLX stream. The first operation is one routed expert layer of the Inkling verifier. All interface names below are proposals.

## Scope and ownership

| Owner | Responsibilities |
| --- | --- |
| Python, proposed module `inkling_metal` | Load the model, choose a layer and width, request a schedule, select the existing implementation when eligible, and run quality and timing checks. Python owns sampling, draft acceptance, cache commit and rollback. |
| Rust, proposed crate `inkling_metal_core` | Own the kernel registry, format and shape validation, checked size calculations, schedule selection, and versioned dispatch descriptions. Keep this logic testable without a GPU. |
| C++/Objective-C++, proposed extension `_inkling_metal_mlx` | Bind Python MLX arrays, resolve the device and stream, query Metal, create pipelines, and register the MLX primitive. Own allocation, encoding, synchronization, resource residency, and completion errors. |
| Metal kernels | Build route descriptors and write expert outputs. Preserve the reference selection, dot-product order, scale operations, intermediate rounding, and final sum order. |

The trusted components are the installed native extension, the approved kernel registry, and the model loader. Validate caller metadata even within this process. Python receives no device addresses, command queues, or encoders. The public API accepts no shader source, file paths for plugins, or unrestricted Metal resource flags.

## Python API

```python
# Proposed signatures. Stream and arrays belong to the existing MLX model.
open_context(device: mx.Device, *, api_major: int = 1, min_minor: int = 0) -> Context
Context.capabilities() -> Capabilities
Context.prepare(layer: LayerSpec, weights: LayerWeights, *, rows: int,
                schedule: Schedule) -> Plan
Plan.forward(x: mx.array, router_logits: mx.array, *, stream: mx.Stream) -> mx.array
Plan.close() -> None
Context.close() -> None
```

- `Capabilities` reports the negotiated version, GPU family, and available schedules. Report hardware support and adapter support separately. An unavailable schedule includes a reason.
- `LayerSpec` identifies the model revision, layer, activation, routing scale, and packing of each projection. `LayerWeights` holds the gate, up, and down projections and the routing bias. The loader supplies canonical model arrays.
- `Schedule` selects `reference_grid`, `compact_fixed`, or optional `compact_indirect`. Only `compact_fixed` takes `route_slots`, a positive integer at most `8 × rows`. A request receives that schedule or a typed error. `Plan.info` exposes the resolved schedule, kernel build, packing, and geometry for each dispatch.
- `prepare` performs admission checks and resolves pipeline-specific limits before returning an immutable, reusable plan. `forward` adds a lazy MLX operation and returns a fresh MLX array. The caller controls evaluation and synchronization.

```python
# Prepare once for this layer and width. The caller owns fallback.
try:
    plan = ctx.prepare(layer, weights, rows=8,
                       schedule=Schedule.compact_fixed(route_slots=32))
except UnsupportedError:
    output = existing_expert_layer(x, router_logits)
else:
    output = plan.forward(x, router_logits, stream=stream)
    mx.eval(output)  # Explicit completion boundary for this example.
```

## Tensor and dispatch contracts

The initial profile supports batch size one, `M = 1…8` verification rows, `E = 128` experts, and eight selections per row. Let `R = 8M`. Each projection has input width `K` and output width `N`.

| Data | Shape and type | Rule |
| --- | --- | --- |
| Layer input and result | `x` and result `[M, H]`, BF16 | The adapter removes or restores the model's batch axis outside the primitive. Each call gets separate output storage. |
| Router inputs | Logits `[M, E]` FP32, correction bias `[E]` FP32, routing scale FP32 scalar | Python supplies logits from the reference row-wise calculation. The bias and scale belong to the prepared layer. |
| Each packed projection | Weights `[E, N, K × bits / 32]` UINT32, scales `[E, N, K / group_size]` UINT8 | Every division must be exact. Gate and up map `H → I`. Down maps `I → H`. This profile requires `N % 8 == 0` and `K % 32 == 0`. |
| Scale factors | NVFP4 uses groups of 16 and effective FP32 factors `[E]`. MXFP8 uses groups of 32 and no global factor in this profile. | The loader supplies the reference effective factors. Native code must not apply a second conversion. |
| Internal routes | Sorted expert ID, source row, and original route position are INT32 `[R]`. Routing weights are FP32 `[R]` in original route order. | The router creates these arrays on the GPU. Each original route position occurs exactly once. Python cannot supply route indices. |
| Compact worklist | Proposed UINT32 `[R, 3]` entries `(expert_id, first, length)`, and one UINT32 active count `U` | Only entries `[0, U)` are valid. Runs partition the sorted routes. All counts and writes stay within `R`. |

Accept row-contiguous tensors with verified bounds and alignment. Reject incompatible dtype, shape, stride, device, or a writable output alias. A compact weight view needs proof of the full backing allocation, byte offset, and retained owner. An eight-element view alone is insufficient. The adapter must not silently copy, unpack, cast, or requantize weights.

**Grid units are explicit.** Rust describes Metal **threadgroup counts** and **threads per threadgroup** separately, each as three UINT32 values. The reference projection uses `(1, N/8, R)` groups of `(32, 2, 1)` threads. MLX's fixed-grid API takes total threads, so its adapter uses `(32, N/4, R)`. For `compact_fixed`, replace the group count on the third axis with `P = route_slots`. Group `z` handles active runs `z, z+P, …` below `U`. The plan never reads `U` back to the host. The router's own dispatch is separate from the projection grid. [Reference implementation](/Users/shriramsunder/.local/share/inkling-mlx/venv/lib/python3.13/site-packages/mlx_dspark/inkling_kernels.py:317)

## Native interface and lifetimes

1. The adapter queries the selected device and pipeline. It supplies Rust with value records for capabilities, model layout, and requested schedule.
2. Rust returns a validated dispatch description. The adapter independently checks buffer extents, device identity, pipeline limits, and threadgroup memory before encoding.
3. The primitive declares all input, output, and scratch dependencies to MLX. The encoder orders router writes before projection reads, and projection writes before the final combine.
4. MLX graph nodes retain weights and plan state until evaluation. Encoded work retains resources through GPU completion. Temporary descriptors belong to one invocation. Plans may serve concurrent requests on compatible streams of the same device.
5. Closing a plan rejects future calls. Closing its context rejects new plans and submissions through existing plans. Both operations are idempotent. Already-created lazy outputs remain evaluable. Calls racing with close either acquire a complete retained submission or fail with `CLOSED`.

The Rust/C++ seam uses a C ABI. Proposed entry points are `imc_abi_version` and `imc_make_plan_v1(caps, layer, request, out_plan, out_error)`. The latter returns a fixed-width status code. Records use `repr(C)`, fixed-width integers, explicit enum values, and caller-owned storage. Every extensible record starts with `struct_size`. Rust borrows these records only for the call. No Python, MLX, C++ or Metal object crosses this ABI. Catch Rust panics and C++ exceptions inside their respective boundaries.

The proposed fixed-dispatch record below shows the field order on the Rust side. The C header must declare the same layout. `struct_size` counts bytes, including padding. Schedule codes are 1 for reference, 2 for compact fixed, and 3 for compact indirect. An indirect plan uses a separate argument-buffer description.

```rust
#[repr(C)]
pub struct ImcFixedDispatchV1 {
    pub struct_size: u32,
    pub schedule: u32,
    pub threadgroup_count: [u32; 3],
    pub threads_per_threadgroup: [u32; 3],
}
```

For a projection with `N=1152`, eight rows, and 32 compact slots, the expected group count is `[1, 144, 32]`. The expected local dimensions are `[32, 2, 1]`. This example is a binding test for the group-count units.

**Optional native features.** Indirect dispatch requires a GPU-produced argument buffer and an encoder integrated with MLX dependency tracking. Argument buffers also require declarations for indirectly referenced resources. Advertise either feature only when hardware, adapter, and conformance tests support it. The pinned MLX Python interface exposes fixed dispatch. The installed backend keeps its raw encoder accessor private. A separate command queue cannot assume ordering with MLX. [Local capability evidence](<../research_notes/Inkling Metal verification kernels/environment.md>)

## Errors and compatibility

| Status | Python result and caller action |
| --- | --- |
| `UNSUPPORTED` | `UnsupportedError` at admission. Includes unsupported model, packing, schedule, or backend capability. Python may choose the reference path before submission. |
| `INVALID_ARGUMENT`, `CLOSED` | `ValidationError` or `ClosedError`. Identify the offending field or handle. Correct the input or create a new plan. |
| `VERSION_MISMATCH` | `VersionError` at context creation. Report required and provided versions. Disable the extension for this process if negotiation fails. |
| `RESOURCE_EXHAUSTED`, `DEVICE_ERROR`, `INTERNAL` | Typed native failure. An encoding or GPU fault can surface when MLX evaluates or synchronizes the output. Discard the failed result. Never retry a possibly submitted operation inside the bridge. |

Native status values are `OK=0`, `UNSUPPORTED=1`, `INVALID_ARGUMENT=2`, `CLOSED=3`, `VERSION_MISMATCH=4`, `RESOURCE_EXHAUSTED=5`, `DEVICE_ERROR=6`, and `INTERNAL=7`. A valid model width outside this profile is unsupported. A tensor that contradicts an admitted plan is invalid. Failed plan construction produces no usable plan.

Each error carries a stable code, phase, operation, and diagnostic message. Include the plan or invocation ID when known. Keep tensor contents and native addresses out of messages. The bridge must surface asynchronous failures at the MLX completion boundary. A backend that cannot do this cannot advertise the operation.

Negotiate each interface independently. Require equal major versions and a supported minor at least as high as the caller's minimum. Minor releases may append optional fields with defined defaults. Unknown required flags, enum values, or undersized required prefixes fail admission. Changes to grid units, packing, rounding, or error semantics require a new major version or a separately named operation. Invalidate compiled plans on changes to device, runtime, kernel build, model revision, layer layout, or scheduling parameters. A plan is process-local.

## Review and acceptance

| Acceptance check | Required evidence |
| --- | --- |
| API and ABI | Rust/C++ size, alignment, offset, and enum fixtures agree. Test unsupported versions, malformed shapes, size overflow, unavailable features, incompatible devices, and repeated close. |
| Lifetime and errors | Evaluate an output after plan and context close. Run two streams concurrently. Inject failures before encoding and at completion. Verify correct error phase, retained storage, and no implicit retry. |
| Numerical parity | Compare logical route IDs, weights, three projections, ordered combine, and next-token logits bit for bit on identical inputs. Cover ties, one shared expert across rows, distinct routes, and both packing formats. |
| Serving behavior | Exercise accepted and rejected drafts and cache restore at 2,047, 2,048, and 2,049 tokens. Compare the next committed state. Use the existing quality and speed protocol before enabling a live schedule. [Protocol](../inkling-bench/baselines/council_protocol.json) |

**Review decision requested.** Approve the operation-level Python API, the value-only Rust ABI, and fixed-grid dispatch as the first implementation. Keep indirect dispatch optional until the adapter demonstrates stream integration and completion-error propagation. The reference configuration is the M3 Max, MLX 0.32.5, mlx-dspark 0.21.3, and target revision `c9d02830…`. [Version manifest](../inkling-bench/baselines/council_manifest.json)
