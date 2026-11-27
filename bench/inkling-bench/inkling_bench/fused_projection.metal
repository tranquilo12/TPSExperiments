// The pinned MLX quantization header supplies Dequantize and dequantize_scale.
// Each accumulator follows the installed single-projection reduction order.
template<int B, int GS, int V, int VP>
inline void update_projection(const device uchar* w, const device uchar* s,
                              int weight_stride, int scale_stride,
                              thread float (&inputs)[V][VP], thread float (&sums)[V][4]) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float scale = dequantize_scale<float, GS>(s[r * scale_stride]);
        const device uchar* row = w + r * weight_stride;
        float decoded[VP];
        if constexpr (B == 4) {
            const device ushort* packed = (const device ushort*)row;
            #pragma unroll
            for (int i = 0; i < VP / 4; ++i) {
                uint q = packed[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    decoded[4*i+j] = Dequantize<4>{}(uchar(q >> (4*j)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VP; ++i) decoded[i] = Dequantize<8>{}(row[i]);
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            float partial = 0;
            if constexpr (B == 4) {
                #pragma unroll
                for (int i = 0; i < VP; i += 4)
                    partial += (inputs[v][i] * decoded[i] + inputs[v][i+1] * decoded[i+1]
                              + inputs[v][i+2] * decoded[i+2] + inputs[v][i+3] * decoded[i+3]);
            } else {
                #pragma unroll
                for (int i = 0; i < VP; ++i) partial += inputs[v][i] * decoded[i];
            }
            float product = scale * partial;
            sums[v][r] = sums[v][r] + product;
        }
    }
}

template<typename T, int B, int GS, bool FAST, bool HAS_SCALE, int N, int V, bool SPLIT>
inline void pair_tile(const device T* x,
                      const device uint* up_w, const device uchar* up_s, float up_factor,
                      const device uint* gate_w, const device uchar* gate_s, float gate_factor,
                      const device int* src, int begin, int expert, int k_size, uint lane,
                      uint sg, int row, threadgroup T* scratch, device T* out) {
    constexpr int VP = (32/B) * (FAST ? 2 : 1);
    constexpr int block = VP * 32;
    const int kw = k_size * B / 8, ks = k_size / GS;
    const size_t base = size_t(expert) * N + row;
    const bool gate_group = SPLIT && sg >= 2;
    const device uchar* w0 = (const device uchar*)(gate_group ? gate_w : up_w) + base*kw + lane*VP*B/8;
    const device uchar* s0 = (gate_group ? gate_s : up_s) + base*ks + lane/(GS/VP);
    const device uchar* w1 = (const device uchar*)gate_w + base*kw + lane*VP*B/8;
    const device uchar* s1 = gate_s + base*ks + lane/(GS/VP);
    float sum0[V][4] = {}, sum1[V][4] = {};
    const device T* xp[V];
    #pragma unroll
    for (int v = 0; v < V; ++v) xp[v] = x + size_t(src[begin+v])*k_size + lane*VP;

    for (int k = 0; k < k_size; k += block) {
        if (k_size - k - int(lane)*VP <= 0) break;
        float values[V][VP];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            #pragma unroll
            for (int i = 0; i < VP; ++i) values[v][i] = float(xp[v][k+i]);
        }
        update_projection<B,GS,V,VP>(w0,s0,kw,ks,values,sum0);
        if constexpr (!SPLIT) update_projection<B,GS,V,VP>(w1,s1,kw,ks,values,sum1);
        w0 += block*B/8; s0 += block/GS;
        w1 += block*B/8; s1 += block/GS;
    }
    T first[V][4], second[V][4];
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = simd_sum(sum0[v][r]);
            first[v][r] = T(HAS_SCALE ? a*(gate_group ? gate_factor : up_factor) : a);
            if constexpr (SPLIT) {
                if (gate_group && lane == 0) scratch[v*8 + (sg%2)*4 + r] = first[v][r];
            } else {
                float b = simd_sum(sum1[v][r]);
                second[v][r] = T(HAS_SCALE ? b*gate_factor : b);
            }
        }
    }
    if constexpr (SPLIT) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && !gate_group) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float u = float(first[v][r]);
                float g = SPLIT ? float(scratch[v*8 + (sg%2)*4 + r]) : float(second[v][r]);
                float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
                float sigmoid = g < 0 ? y : 1.0f - y;
                out[size_t(begin+v)*N + row+r] = T(metal::precise::tanh(g/4.0f)*4.0f*sigmoid
                                                   * metal::precise::tanh(u/25.0f)*25.0f);
            }
        }
    }
    if constexpr (SPLIT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
