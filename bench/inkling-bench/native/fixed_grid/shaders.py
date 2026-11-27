"""Generate the allowlisted Metal library from the pinned upstream arithmetic."""

import sys
from hashlib import sha256
from pathlib import Path

from mlx_dspark import inkling_kernels as K

if (
    sha256(Path(K.__file__).read_bytes()).hexdigest()
    != "ee977c2bb9fd2bf4aa94295b51dfefa2a16ff8a3cc95d9f66b7a1d923842128b"
):
    raise RuntimeError("Unsupported mlx-dspark expert source")

source = ["#include <metal_stdlib>\nusing namespace metal;\nusing float16_t = half;\n", K._HEADER]
for rows in range(1, 9):
    for compact in (0, 1):
        name = f"imc_route_{rows}_{compact}"
        body = K._route_source(128, 8, rows, 8.0)
        extra = ""
        if compact:
            # All threads complete the shared-memory writes before the leader scans them.
            body = body.replace(
                "threadgroup int tg_expert[R];", "threadgroup int tg_expert[R], sorted[R];"
            )
            body = body.replace("eids[pos] = mine;", "sorted[pos] = mine; eids[pos] = mine;")
            body += """
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                uint u = 0;
                for (uint first = 0; first < R; ) {
                    uint end = first + 1;
                    while (end < R && sorted[end] == sorted[first]) ++end;
                    runs[3*u] = uint(sorted[first]); runs[3*u+1] = first;
                    runs[3*u+2] = end-first; ++u; first=end;
                }
                count[0] = u;
            }"""
            extra = "device uint* runs [[buffer(6)]], device uint* count [[buffer(7)]],"
        source.append(f"""kernel void {name}(
            device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
            device int* eids [[buffer(2)]], device int* src [[buffer(3)]],
            device int* order [[buffer(4)]], device float* wts [[buffer(5)]], {extra}
            uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
            {body} }}""")

for bits, gs in ((4, 16), (8, 32)):
    for ki, n in ((2304, 1152), (1152, 2304)):
        for compact in (0, 1):
            name = f"imc_proj_{bits}_{n}_{compact}"
            # Keep the installed per-route accumulation, scale and rounding code verbatim.
            body = K._SOURCE_RUN
            body = body.replace("const int R = int(eids_shape[0]);", "")
            body = body.replace("const int K = x_shape[x_ndim - 1];", "")
            extra = ""
            if compact:
                lo = body.index("const int expert")
                hi = body.index("const int out_row", lo)
                body = (
                    body[:lo]
                    + """for (uint u = first; u < count[0]; u += groups.z) {
                    const int expert = int(runs[3*u]);
                    const int first = int(runs[3*u+1]);
                    const int end = first + int(runs[3*u+2]);
                """
                    + body[hi:]
                    + "\n}"
                )
                extra = (
                    "device const uint* runs [[buffer(7)]], device const uint* count [[buffer(8)]],"
                )
            out_idx = 9 if compact else 7
            source.append(f"""kernel void {name}(
                device const bfloat* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                device const uchar* s [[buffer(2)]], device const float* g [[buffer(3)]],
                device const int* eids [[buffer(4)]], device const int* src [[buffer(5)]],
                device const int* dst [[buffer(6)]], {extra}
                device bfloat* out [[buffer({out_idx})]],
                constant int& R [[buffer({out_idx + 1})]], uint3 groups [[threadgroups_per_grid]],
                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
                using T=bfloat; constexpr int K={ki}, OUT_N={n}, BITS={bits}, GS={gs};
                constexpr bool FAST={str(K.fast_variant(bits, ki)).lower()};
                constexpr bool HAS_GS={str(bits == 4).lower()};
                {body} }}""")
text = "\n".join(source)
Path(sys.argv[1]).write_text(
    'constexpr char shader_key[] = "imc_'
    + sha256(text.encode()).hexdigest()
    + '";\n'
    + 'constexpr char shader_source[] = R"IMC('
    + text
    + ')IMC";\n'
)
