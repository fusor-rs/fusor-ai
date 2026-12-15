#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline bfloat bits_to_bf16(ushort bits) {
    return as_type<bfloat>(bits);
}

inline ushort f32_to_bf16(float val) {
    uint bits = as_type<uint>(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    uint lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16u);
}

// Shifting E2M1 nibbles into FP16 subnormal/low-exponent bits and scaling by 2^14 (`16384.0h`)
// maps all 16 E2M1 bit patterns (including +/-0 and subnormal 0.5) without branches or LUTs.
inline void unpack_nvfp4x8_raw(uint packed, thread half4 &lo, thread half4 &hi) {
    uint s = packed;
    uint lo0 = ((s & 0x0008u) << 12u) | ((s & 0x0007u) << 9u)
        | ((s & 0x0080u) << 24u) | ((s & 0x0070u) << 21u);
    s >>= 8u;
    uint lo1 = ((s & 0x0008u) << 12u) | ((s & 0x0007u) << 9u)
        | ((s & 0x0080u) << 24u) | ((s & 0x0070u) << 21u);
    s >>= 8u;
    uint hi0 = ((s & 0x0008u) << 12u) | ((s & 0x0007u) << 9u)
        | ((s & 0x0080u) << 24u) | ((s & 0x0070u) << 21u);
    s >>= 8u;
    uint hi1 = ((s & 0x0008u) << 12u) | ((s & 0x0007u) << 9u)
        | ((s & 0x0080u) << 24u) | ((s & 0x0070u) << 21u);
    lo = as_type<half4>(uint2(lo0, lo1));
    hi = as_type<half4>(uint2(hi0, hi1));
}

inline void unpack_nvfp4x8(uint packed, thread half4 &lo, thread half4 &hi) {
    unpack_nvfp4x8_raw(packed, lo, hi);
    lo *= half(16384.0h);
    hi *= half(16384.0h);
}

// Shifting E4M3FN exponent+mantissa left by 7 and scaling by 2^8 (`256.0h`) corrects the
// bias difference (FP16 bias 15 - E4M3 bias 7 = 8) across both normal and subnormal values.
inline half4 unpack_fp8_e4m3x4(uint packed) {
    uint4 bytes = uint4(packed, packed >> 8u, packed >> 16u, packed >> 24u) & 0xFFu;
    ushort4 bits = ushort4(((bytes & 0x80u) << 8u) | ((bytes & 0x7Fu) << 7u));
    return as_type<half4>(bits) * half(256.0h);
}

inline float fp8_e4m3_to_f32_fast(uchar bits) {
    ushort h = ((ushort(bits) & 0x80u) << 8u) | ((ushort(bits) & 0x7Fu) << 7u);
    return float(as_type<half>(h)) * 256.0f;
}

inline float fp8_e4m3_to_f32_nvfp4(uchar bits) {
    ushort h = ((ushort(bits) & 0x80u) << 8u) | ((ushort(bits) & 0x7Fu) << 7u);
    return float(as_type<half>(h)) * 4194304.0f;
}

inline float e8m0_to_f32(uchar bits) {
    if (bits == 255u) {
        return NAN;
    }
    if (bits == 0u) {
        return 5.877471754111438e-39f;
    }
    return as_type<float>(uint(bits) << 23u);
}

inline float softcap_f32(float val, float cap) {
    if (cap <= 0.0f) {
        return val;
    }
    return precise::tanh(val / cap) * cap;
}

inline float softcapped_swiglu_f32(float up, float gate, float gate_cap, float up_cap) {
    float g = precise::tanh(gate / gate_cap) * gate_cap * (1.0f / (1.0f + precise::exp(-gate)));
    float u = precise::tanh(up / up_cap) * up_cap;
    return g * u;
}

inline float gumbel_noise(ulong seed, uint pos, uint vocab_idx) {
    ulong z = seed ^ (ulong(pos) * 0x9E3779B97F4A7C15ul) ^ (ulong(vocab_idx) * 0xBF58476D1CE4E5B9ul);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    float u = (float(z >> 41u) + 0.5f) * (1.0f / 8388608.0f);
    return -log(-log(u));
}

inline uint float_to_ordered_uint(float val) {
    uint bits = as_type<uint>(val);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline float ordered_uint_to_float(uint ord) {
    uint bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return as_type<float>(bits);
}

inline float dot8_bf16_half(uint4 x_quad, half4 w_lo, half4 w_hi) {
    float4 x0 = float4(as_type<bfloat4>(x_quad.xy));
    float4 x1 = float4(as_type<bfloat4>(x_quad.zw));
    return dot(x0, float4(w_lo)) + dot(x1, float4(w_hi));
}

kernel void bitwise_decode_parity_probe(
    device float *fp4_out [[buffer(0)]],
    device float *fp8_out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        uint lo_word = 0x76543210u;
        uint hi_word = 0xFEDCBA98u;
        half4 a, b, c, d;
        unpack_nvfp4x8(lo_word, a, b);
        unpack_nvfp4x8(hi_word, c, d);
        half4 groups[4] = {a, b, c, d};
        for (uint g = 0u; g < 4u; ++g) {
            fp4_out[g * 4u + 0u] = float(groups[g].x);
            fp4_out[g * 4u + 1u] = float(groups[g].y);
            fp4_out[g * 4u + 2u] = float(groups[g].z);
            fp4_out[g * 4u + 3u] = float(groups[g].w);
        }
    }
    if (tid < 64u) {
        uint base = tid * 4u;
        uchar b0 = ((base + 0u) & 0x7Fu) == 0x7Fu ? 0u : uchar(base + 0u);
        uchar b1 = ((base + 1u) & 0x7Fu) == 0x7Fu ? 0u : uchar(base + 1u);
        uchar b2 = ((base + 2u) & 0x7Fu) == 0x7Fu ? 0u : uchar(base + 2u);
        uchar b3 = ((base + 3u) & 0x7Fu) == 0x7Fu ? 0u : uchar(base + 3u);
        uint packed = uint(b0) | (uint(b1) << 8u) | (uint(b2) << 16u) | (uint(b3) << 24u);
        half4 vals = unpack_fp8_e4m3x4(packed);
        fp8_out[base + 0u] = float(vals.x);
        fp8_out[base + 1u] = float(vals.y);
        fp8_out[base + 2u] = float(vals.z);
        fp8_out[base + 3u] = float(vals.w);
    }
}

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint out_f32;
};

kernel void bf16_gemv_rows(
    device const ushort *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float x_tile[8][256];
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint row = tg_id * 8u + simd_id * 4u + sub_row;
    uint m_count = min(p.m, 8u);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    device const ushort *w_row = (row < p.n) ? (w + ulong(row) * ulong(p.k)) : w;

    for (uint k_base = 0u; k_base < p.k; k_base += 256u) {
        uint tile_len = min(256u, p.k - k_base);
        for (uint mi = 0u; mi < m_count; ++mi) {
            device const ushort *xm = x + ulong(mi) * ulong(p.k) + k_base;
            for (uint idx = tid; idx < tile_len; idx += 64u) {
                x_tile[mi][idx] = bf16_to_f32(xm[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row < p.n) {
            uint vecs = tile_len >> 3u;
            device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row + k_base);
            for (uint v = k_lane; v < vecs; v += 8u) {
                uint4 wp = w4[v];
                float4 wf0 = float4(as_type<bfloat4>(wp.xy));
                float4 wf1 = float4(as_type<bfloat4>(wp.zw));
                uint xb = v * 8u;
                for (uint mi = 0u; mi < m_count; ++mi) {
                    acc[mi] += x_tile[mi][xb + 0u] * wf0.x + x_tile[mi][xb + 1u] * wf0.y
                             + x_tile[mi][xb + 2u] * wf0.z + x_tile[mi][xb + 3u] * wf0.w
                             + x_tile[mi][xb + 4u] * wf1.x + x_tile[mi][xb + 5u] * wf1.y
                             + x_tile[mi][xb + 6u] * wf1.z + x_tile[mi][xb + 7u] * wf1.w;
                }
            }
            uint tail_start = (tile_len & ~7u) + k_lane;
            for (uint tk = tail_start; tk < tile_len; tk += 8u) {
                float wv = bf16_to_f32(w_row[k_base + tk]);
                for (uint mi = 0u; mi < m_count; ++mi) {
                    acc[mi] += x_tile[mi][tk] * wv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= p.n) {
        return;
    }
    for (uint mi = 0u; mi < m_count; ++mi) {
        float sum = acc[mi];
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 4u);
        if (k_lane == 0u) {
            ulong out_idx = ulong(mi) * ulong(p.n) + ulong(row);
            if (p.out_f32 != 0u) {
                out_f32[out_idx] = sum;
            } else {
                out_bf16[out_idx] = f32_to_bf16(sum);
            }
        }
    }
}

kernel void bf16_gemm_tiled(
    device const ushort *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32u;
    constexpr uint TN = 32u;
    constexpr uint TK = 32u;
    constexpr uint STRIDE = 36u;

    threadgroup bfloat As[TM][STRIDE];
    threadgroup bfloat Bs[TN][STRIDE];
    threadgroup float Cs[TM * TN];

    uint m_base = tg_pos.y * TM;
    uint n_base = tg_pos.x * TN;
    uint sg_m = (simd_id >> 1u) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_slot = tid >> 2u;
    uint col_base = (tid & 3u) * 8u;

    for (uint k_base = 0u; k_base < p.k; k_base += TK) {
        uint gm = m_base + row_slot;
        uint gn = n_base + row_slot;
        uint gk = k_base + col_base;

        if (gm < p.m && gk + 8u <= p.k) {
            uint4 xp = *reinterpret_cast<device const uint4 *>(x + ulong(gm) * ulong(p.k) + gk);
            bfloat4 x0 = as_type<bfloat4>(xp.xy);
            bfloat4 x1 = as_type<bfloat4>(xp.zw);
            As[row_slot][col_base + 0u] = x0.x; As[row_slot][col_base + 1u] = x0.y;
            As[row_slot][col_base + 2u] = x0.z; As[row_slot][col_base + 3u] = x0.w;
            As[row_slot][col_base + 4u] = x1.x; As[row_slot][col_base + 5u] = x1.y;
            As[row_slot][col_base + 6u] = x1.z; As[row_slot][col_base + 7u] = x1.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                uint kk = gk + c;
                As[row_slot][col_base + c] = (gm < p.m && kk < p.k)
                    ? bits_to_bf16(x[ulong(gm) * ulong(p.k) + kk])
                    : bfloat(0.0f);
            }
        }

        if (gn < p.n && gk + 8u <= p.k) {
            uint4 wp = *reinterpret_cast<device const uint4 *>(w + ulong(gn) * ulong(p.k) + gk);
            bfloat4 w0 = as_type<bfloat4>(wp.xy);
            bfloat4 w1 = as_type<bfloat4>(wp.zw);
            Bs[row_slot][col_base + 0u] = w0.x; Bs[row_slot][col_base + 1u] = w0.y;
            Bs[row_slot][col_base + 2u] = w0.z; Bs[row_slot][col_base + 3u] = w0.w;
            Bs[row_slot][col_base + 4u] = w1.x; Bs[row_slot][col_base + 5u] = w1.y;
            Bs[row_slot][col_base + 6u] = w1.z; Bs[row_slot][col_base + 7u] = w1.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                uint kk = gk + c;
                Bs[row_slot][col_base + c] = (gn < p.n && kk < p.k)
                    ? bits_to_bf16(w[ulong(gn) * ulong(p.k) + kk])
                    : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < TK; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0u][kk], STRIDE);
            simdgroup_load(a1, &As[sg_m + 8u][kk], STRIDE);
            simdgroup_load(b0, &Bs[sg_n + 0u][kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8u][kk], STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, Cs + (sg_m + 0u) * TN + (sg_n + 0u), TN);
    simdgroup_store(acc01, Cs + (sg_m + 0u) * TN + (sg_n + 8u), TN);
    simdgroup_store(acc10, Cs + (sg_m + 8u) * TN + (sg_n + 0u), TN);
    simdgroup_store(acc11, Cs + (sg_m + 8u) * TN + (sg_n + 8u), TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < TM * TN; i += 128u) {
        uint lm = i / TN;
        uint ln = i % TN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.m && gn < p.n) {
            ulong out_idx = ulong(gm) * ulong(p.n) + ulong(gn);
            if (p.out_f32 != 0u) {
                out_f32[out_idx] = Cs[i];
            } else {
                out_bf16[out_idx] = f32_to_bf16(Cs[i]);
            }
        }
    }
}

struct DFloat11Params {
    ulong top7_packed;
    uint m;
    uint n;
    uint k;
    uint k_blocks;
    uint quad_stride;
    uint out_f32;
    uint split0;
    uint split1;
    uint split2;
    uint in_split_row;
};

inline void write_df11_output(
    float val,
    uint gm,
    uint gn,
    device ushort *out0,
    device ushort *out1,
    device ushort *out2,
    device ushort *out3,
    device float *out_f32,
    constant DFloat11Params &p
) {
    if (p.out_f32 != 0u) {
        out_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = val;
        return;
    }
    ushort bf = f32_to_bf16(val);
    if (p.split0 == 0u) {
        out0[ulong(gm) * ulong(p.n) + ulong(gn)] = bf;
    } else if (gn < p.split0) {
        out0[ulong(gm) * ulong(p.split0) + ulong(gn)] = bf;
    } else if (gn < p.split1) {
        uint dim1 = p.split1 - p.split0;
        out1[ulong(gm) * ulong(dim1) + ulong(gn - p.split0)] = bf;
    } else if (gn < p.split2) {
        uint dim2 = p.split2 - p.split1;
        out2[ulong(gm) * ulong(dim2) + ulong(gn - p.split1)] = bf;
    } else {
        uint dim3 = p.n - p.split2;
        out3[ulong(gm) * ulong(dim3) + ulong(gn - p.split2)] = bf;
    }
}

kernel void bf16_split_gemv_rows(
    device const ushort *x0 [[buffer(0)]],
    device const ushort *x1 [[buffer(1)]],
    device const ushort *w [[buffer(2)]],
    device ushort *out0 [[buffer(3)]],
    device ushort *out1 [[buffer(4)]],
    device ushort *out2 [[buffer(5)]],
    device ushort *out3 [[buffer(6)]],
    device float *out_f32 [[buffer(7)]],
    constant DFloat11Params &p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint row = tg_id * 8u + simd_id * 4u + sub_row;
    if (row >= p.n) {
        return;
    }
    device const ushort *x_src = (p.in_split_row > 0u && row >= p.in_split_row) ? x1 : x0;
    device const ushort *w_row = w + ulong(row) * ulong(p.k);
    bool aligned_k = (p.k & 7u) == 0u;
    uint k8 = p.k >> 3u;

    if (p.m == 1u) {
        float acc0 = 0.0f;
        if (aligned_k) {
            device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
            device const uint4 *x4_0 = reinterpret_cast<device const uint4 *>(x_src);
            for (uint v = k_lane; v < k8; v += 8u) {
                uint4 wp = w4[v];
                uint4 xp0 = x4_0[v];
                acc0 += dot(float4(as_type<bfloat4>(xp0.xy)), float4(as_type<bfloat4>(wp.xy)))
                    + dot(float4(as_type<bfloat4>(xp0.zw)), float4(as_type<bfloat4>(wp.zw)));
            }
        } else {
            for (uint col = k_lane; col < p.k; col += 8u) {
                acc0 += bf16_to_f32(x_src[col]) * bf16_to_f32(w_row[col]);
            }
        }
        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc0 += simd_shuffle_xor(acc0, 4u);
        if (k_lane == 0u) {
            write_df11_output(acc0, 0u, row, out0, out1, out2, out3, out_f32, p);
        }
        return;
    }

    if (aligned_k && p.m <= 4u) {
        device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
        device const uint4 *x4 = reinterpret_cast<device const uint4 *>(x_src);
        uint r1 = min(1u, p.m - 1u) * k8;
        uint r2 = min(2u, p.m - 1u) * k8;
        uint r3 = min(3u, p.m - 1u) * k8;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint v = k_lane; v < k8; v += 8u) {
            uint4 wp = w4[v];
            float4 wf0 = float4(as_type<bfloat4>(wp.xy));
            float4 wf1 = float4(as_type<bfloat4>(wp.zw));
            uint4 xp = x4[v];
            a0 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r1 + v];
            a1 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r2 + v];
            a2 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r3 + v];
            a3 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
        }
        float vals[4] = {a0, a1, a2, a3};
        for (uint ci = 0u; ci < p.m; ++ci) {
            float total = vals[ci];
            total += simd_shuffle_xor(total, 1u);
            total += simd_shuffle_xor(total, 2u);
            total += simd_shuffle_xor(total, 4u);
            if (k_lane == 0u) {
                write_df11_output(total, ci, row, out0, out1, out2, out3, out_f32, p);
            }
        }
        return;
    }

    if (aligned_k && p.m <= 8u) {
        device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
        device const uint4 *x4 = reinterpret_cast<device const uint4 *>(x_src);
        uint r1 = min(1u, p.m - 1u) * k8;
        uint r2 = min(2u, p.m - 1u) * k8;
        uint r3 = min(3u, p.m - 1u) * k8;
        uint r4 = min(4u, p.m - 1u) * k8;
        uint r5 = min(5u, p.m - 1u) * k8;
        uint r6 = min(6u, p.m - 1u) * k8;
        uint r7 = min(7u, p.m - 1u) * k8;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint v = k_lane; v < k8; v += 8u) {
            uint4 wp = w4[v];
            float4 wf0 = float4(as_type<bfloat4>(wp.xy));
            float4 wf1 = float4(as_type<bfloat4>(wp.zw));
            uint4 xp = x4[v];
            a0 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r1 + v];
            a1 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r2 + v];
            a2 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r3 + v];
            a3 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r4 + v];
            a4 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r5 + v];
            a5 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r6 + v];
            a6 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
            xp = x4[r7 + v];
            a7 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
        }
        float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (uint ci = 0u; ci < p.m; ++ci) {
            float total = vals[ci];
            total += simd_shuffle_xor(total, 1u);
            total += simd_shuffle_xor(total, 2u);
            total += simd_shuffle_xor(total, 4u);
            if (k_lane == 0u) {
                write_df11_output(total, ci, row, out0, out1, out2, out3, out_f32, p);
            }
        }
        return;
    }

    for (uint m_base = 0u; m_base < p.m; m_base += 8u) {
        uint m_tile = min(8u, p.m - m_base);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (aligned_k) {
            device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
            device const uint4 *x4 = reinterpret_cast<device const uint4 *>(x_src + ulong(m_base) * ulong(p.k));
            for (uint v = k_lane; v < k8; v += 8u) {
                uint4 wp = w4[v];
                float4 wf0 = float4(as_type<bfloat4>(wp.xy));
                float4 wf1 = float4(as_type<bfloat4>(wp.zw));
                for (uint ci = 0u; ci < m_tile; ++ci) {
                    uint4 xp = x4[ulong(ci) * ulong(k8) + v];
                    acc[ci] += dot(float4(as_type<bfloat4>(xp.xy)), wf0)
                        + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                }
            }
        } else {
            for (uint col = k_lane; col < p.k; col += 8u) {
                float wv = bf16_to_f32(w_row[col]);
                for (uint ci = 0u; ci < m_tile; ++ci) {
                    acc[ci] += bf16_to_f32(x_src[ulong(m_base + ci) * ulong(p.k) + col]) * wv;
                }
            }
        }
        for (uint ci = 0u; ci < m_tile; ++ci) {
            float total = acc[ci];
            total += simd_shuffle_xor(total, 1u);
            total += simd_shuffle_xor(total, 2u);
            total += simd_shuffle_xor(total, 4u);
            if (k_lane == 0u) {
                write_df11_output(total, m_base + ci, row, out0, out1, out2, out3, out_f32, p);
            }
        }
    }
}

inline void load_bf16_ab_tile(
    device const ushort *x_src,
    device const ushort *w,
    threadgroup bfloat *As_stage,
    threadgroup bfloat *Bs_stage,
    uint m_base,
    uint n_base,
    uint m_tile,
    uint k_base,
    uint row_slot,
    uint col_base,
    bool aligned_k,
    constant DFloat11Params &p
) {
    constexpr uint STRIDE = 68u;
    uint gk = k_base + col_base;
    if (row_slot < m_tile) {
        uint gm = m_base + row_slot;
        threadgroup bfloat *a_dst = As_stage + row_slot * STRIDE + col_base;
        if (aligned_k && gk + 8u <= p.k) {
            uint4 xp = *reinterpret_cast<device const uint4 *>(
                x_src + ulong(gm) * ulong(p.k) + gk
            );
            threadgroup bfloat4 *a_dst4 = reinterpret_cast<threadgroup bfloat4 *>(a_dst);
            a_dst4[0] = as_type<bfloat4>(xp.xy);
            a_dst4[1] = as_type<bfloat4>(xp.zw);
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                uint kk = gk + c;
                a_dst[c] = kk < p.k ? bits_to_bf16(x_src[ulong(gm) * ulong(p.k) + kk])
                                    : bfloat(0.0f);
            }
        }
    }
    for (uint rb = 0u; rb < 2u; ++rb) {
        uint lr = rb * 16u + row_slot;
        uint gn = n_base + lr;
        threadgroup bfloat *b_dst = Bs_stage + lr * STRIDE + col_base;
        if (gn < p.n && aligned_k && gk + 8u <= p.k) {
            uint4 wp = *reinterpret_cast<device const uint4 *>(
                w + ulong(gn) * ulong(p.k) + gk
            );
            threadgroup bfloat4 *b_dst4 = reinterpret_cast<threadgroup bfloat4 *>(b_dst);
            b_dst4[0] = as_type<bfloat4>(wp.xy);
            b_dst4[1] = as_type<bfloat4>(wp.zw);
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                uint kk = gk + c;
                b_dst[c] = (gn < p.n && kk < p.k)
                    ? bits_to_bf16(w[ulong(gn) * ulong(p.k) + kk])
                    : bfloat(0.0f);
            }
        }
    }
}

kernel void bf16_split_gemm_tiled(
    device const ushort *x0 [[buffer(0)]],
    device const ushort *x1 [[buffer(1)]],
    device const ushort *w [[buffer(2)]],
    device ushort *out0 [[buffer(3)]],
    device ushort *out1 [[buffer(4)]],
    device ushort *out2 [[buffer(5)]],
    device ushort *out3 [[buffer(6)]],
    device float *out_f32 [[buffer(7)]],
    constant DFloat11Params &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 16u;
    constexpr uint TN = 32u;
    constexpr uint TK = 64u;
    constexpr uint STRIDE = 68u;
    constexpr uint STAGE_ELEMS = (TM + TN) * STRIDE;

    alignas(16) threadgroup uint shared_mem[STAGE_ELEMS];
    threadgroup bfloat *stage0 = reinterpret_cast<threadgroup bfloat *>(shared_mem);
    threadgroup bfloat *stage1 = stage0 + STAGE_ELEMS;

    uint m_base = tg_pos.y * TM;
    uint n_base = tg_pos.x * TN;
    if (m_base >= p.m || n_base >= p.n) {
        return;
    }
    uint m_tile = min(TM, p.m - m_base);
    bool has_a1 = m_tile > 8u;
    bool aligned_k = (p.k & 7u) == 0u;
    uint sg_n = simd_id * 8u;
    device const ushort *x_src = (p.in_split_row > 0u && n_base >= p.in_split_row) ? x1 : x0;

    uint row_slot = tid >> 3u;
    uint col_base = (tid & 7u) * 8u;
    if (row_slot >= m_tile) {
        threadgroup bfloat4 *z0 =
            reinterpret_cast<threadgroup bfloat4 *>(stage0 + row_slot * STRIDE + col_base);
        threadgroup bfloat4 *z1 =
            reinterpret_cast<threadgroup bfloat4 *>(stage1 + row_slot * STRIDE + col_base);
        z0[0] = bfloat4(bfloat(0.0f));
        z0[1] = bfloat4(bfloat(0.0f));
        z1[0] = bfloat4(bfloat(0.0f));
        z1[1] = bfloat4(bfloat(0.0f));
    }

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    load_bf16_ab_tile(
        x_src, w, stage0, stage0 + TM * STRIDE,
        m_base, n_base, m_tile, 0u, row_slot, col_base, aligned_k, p
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cur_stage = 0u;
    for (uint k_base = 0u; k_base < p.k; k_base += TK) {
        uint nxt_stage = cur_stage ^ 1u;
        threadgroup bfloat *cur_base = (cur_stage == 0u) ? stage0 : stage1;
        threadgroup bfloat *nxt_base = (nxt_stage == 0u) ? stage0 : stage1;
        if (k_base + TK < p.k) {
            load_bf16_ab_tile(
                x_src, w, nxt_base, nxt_base + TM * STRIDE,
                m_base, n_base, m_tile, k_base + TK, row_slot, col_base, aligned_k, p
            );
        }
        threadgroup bfloat *As_cur = cur_base;
        threadgroup bfloat *Bs_cur = cur_base + TM * STRIDE + sg_n * STRIDE;
        for (uint kk = 0u; kk < TK; kk += 8u) {
            simdgroup_bfloat8x8 a0, b0;
            simdgroup_load(a0, As_cur + kk, STRIDE);
            simdgroup_load(b0, Bs_cur + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            if (has_a1) {
                simdgroup_bfloat8x8 a1;
                simdgroup_load(a1, As_cur + 8u * STRIDE + kk, STRIDE);
                simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
            }
        }
        if (k_base + TK < p.k) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cur_stage = nxt_stage;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(shared_mem);
    simdgroup_store(acc0, Cs + sg_n, TN);
    if (has_a1) {
        simdgroup_store(acc1, Cs + 8u * TN + sg_n, TN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < m_tile * TN; i += 128u) {
        uint lm = i >> 5u;
        uint ln = i & 31u;
        uint gn = n_base + ln;
        if (gn < p.n) {
            write_df11_output(Cs[i], m_base + lm, gn, out0, out1, out2, out3, out_f32, p);
        }
    }
}

kernel void dfloat11_gemv_rows(
    device const ushort *x0 [[buffer(0)]],
    device const ushort *x1 [[buffer(1)]],
    device const uchar *sm_bytes [[buffer(2)]],
    device const uint *exp_planes [[buffer(3)]],
    device const uint *quad_exc_base [[buffer(4)]],
    device const uchar *exc_bytes [[buffer(5)]],
    device ushort *out0 [[buffer(6)]],
    device ushort *out1 [[buffer(7)]],
    device ushort *out2 [[buffer(8)]],
    device ushort *out3 [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    constant DFloat11Params &p [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub_row = lane >> 4u;
    uint k_lane = lane & 15u;
    uint row = tg_id * 4u + simd_id * 2u + sub_row;
    device const ushort *x_src = (p.in_split_row > 0u && row >= p.in_split_row) ? x1 : x0;
    bool aligned_k = (p.k & 7u) == 0u;

    for (uint m_base = 0u; m_base < p.m; m_base += 2u) {
        bool has_m1 = (m_base + 1u) < p.m;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint q_idx = 0u; q_idx < p.quad_stride; ++q_idx) {
            uint blk = q_idx * 4u + (k_lane >> 2u);
            uint sub = k_lane & 3u;
            bool valid = (row < p.n) && (blk < p.k_blocks);
            uint p0 = 0u, p1 = 0u, p2 = 0u;
            if (valid) {
                ulong pl_off = (ulong(row) * ulong(p.k_blocks) + ulong(blk)) * 3ul;
                p0 = exp_planes[pl_off + 0u];
                p1 = exp_planes[pl_off + 1u];
                p2 = exp_planes[pl_off + 2u];
            }
            uint shift = sub * 8u;
            uint b0 = (p0 >> shift) & 0xFFu;
            uint b1 = (p1 >> shift) & 0xFFu;
            uint b2 = (p2 >> shift) & 0xFFu;
            uint sub_esc = b0 & b1 & b2;
            uint my_cnt = uint(popcount(sub_esc));

            uint inc = my_cnt;
            uint t1 = simd_shuffle_up(inc, 1u);
            if (k_lane >= 1u) inc += t1;
            uint t2 = simd_shuffle_up(inc, 2u);
            if (k_lane >= 2u) inc += t2;
            uint t4 = simd_shuffle_up(inc, 4u);
            if (k_lane >= 4u) inc += t4;
            uint t8 = simd_shuffle_up(inc, 8u);
            if (k_lane >= 8u) inc += t8;

            if (valid) {
                ulong sm_off =
                    (ulong(row) * ulong(p.k_blocks) + ulong(blk)) * 32ul + ulong(sub) * 8ul;
                uint2 sm_pair = *reinterpret_cast<device const uint2 *>(sm_bytes + sm_off);
                ushort wb[8];
                if (sub_esc == 0u) {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint c0 = ((b0 >> j) & 1u)
                                | (((b1 >> j) & 1u) << 1u)
                                | (((b2 >> j) & 1u) << 2u);
                        ushort e0 = ushort((p.top7_packed >> (c0 * 8u)) & 0xFFul);
                        ushort s0 = ushort((sm_pair.x >> (j * 8u)) & 0xFFu);
                        wb[j] = ((s0 & 0x80u) << 8u) | (e0 << 7u) | (s0 & 0x7Fu);

                        uint j1 = j + 4u;
                        uint c1 = ((b0 >> j1) & 1u)
                                | (((b1 >> j1) & 1u) << 1u)
                                | (((b2 >> j1) & 1u) << 2u);
                        ushort e1 = ushort((p.top7_packed >> (c1 * 8u)) & 0xFFul);
                        ushort s1 = ushort((sm_pair.y >> (j * 8u)) & 0xFFu);
                        wb[j1] = ((s1 & 0x80u) << 8u) | (e1 << 7u) | (s1 & 0x7Fu);
                    }
                } else {
                    ulong q_off = ulong(row) * ulong(p.quad_stride) + q_idx;
                    uint exc_cursor = quad_exc_base[q_off] + (inc - my_cnt);
                    uint sm_words[2] = {sm_pair.x, sm_pair.y};
                    for (uint j = 0u; j < 8u; ++j) {
                        uint code = ((b0 >> j) & 1u)
                                  | (((b1 >> j) & 1u) << 1u)
                                  | (((b2 >> j) & 1u) << 2u);
                        ushort exp_v = (code == 7u)
                            ? ushort(exc_bytes[exc_cursor++])
                            : ushort((p.top7_packed >> (code * 8u)) & 0xFFul);
                        ushort sm = ushort((sm_words[j >> 2u] >> ((j & 3u) * 8u)) & 0xFFu);
                        wb[j] = ((sm & 0x80u) << 8u) | (exp_v << 7u) | (sm & 0x7Fu);
                    }
                }
                float4 wf0 = float4(as_type<bfloat4>(ushort4(wb[0], wb[1], wb[2], wb[3])));
                float4 wf1 = float4(as_type<bfloat4>(ushort4(wb[4], wb[5], wb[6], wb[7])));
                uint gk = q_idx * 128u + k_lane * 8u;
                if (aligned_k && gk + 8u <= p.k) {
                    uint4 xp0 = *reinterpret_cast<device const uint4 *>(
                        x_src + ulong(m_base) * ulong(p.k) + gk
                    );
                    acc0 += dot(float4(as_type<bfloat4>(xp0.xy)), wf0)
                          + dot(float4(as_type<bfloat4>(xp0.zw)), wf1);
                    if (has_m1) {
                        uint4 xp1 = *reinterpret_cast<device const uint4 *>(
                            x_src + ulong(m_base + 1u) * ulong(p.k) + gk
                        );
                        acc1 += dot(float4(as_type<bfloat4>(xp1.xy)), wf0)
                              + dot(float4(as_type<bfloat4>(xp1.zw)), wf1);
                    }
                } else if (gk < p.k) {
                    for (uint c = 0u; c < 8u && gk + c < p.k; ++c) {
                        float w_val = (c < 4u) ? wf0[c] : wf1[c - 4u];
                        acc0 += bf16_to_f32(x_src[ulong(m_base) * ulong(p.k) + gk + c]) * w_val;
                        if (has_m1) {
                            ulong x1_idx = ulong(m_base + 1u) * ulong(p.k) + gk + c;
                            acc1 += bf16_to_f32(x_src[x1_idx]) * w_val;
                        }
                    }
                }
            }
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc0 += simd_shuffle_xor(acc0, 4u);
        acc0 += simd_shuffle_xor(acc0, 8u);
        if (has_m1) {
            acc1 += simd_shuffle_xor(acc1, 1u);
            acc1 += simd_shuffle_xor(acc1, 2u);
            acc1 += simd_shuffle_xor(acc1, 4u);
            acc1 += simd_shuffle_xor(acc1, 8u);
        }
        if (row < p.n && k_lane == 0u) {
            write_df11_output(acc0, m_base, row, out0, out1, out2, out3, out_f32, p);
            if (has_m1) {
                write_df11_output(acc1, m_base + 1u, row, out0, out1, out2, out3, out_f32, p);
            }
        }
    }
}

kernel void dfloat11_gemm_tiled(
    device const ushort *x0 [[buffer(0)]],
    device const ushort *x1 [[buffer(1)]],
    device const uchar *sm_bytes [[buffer(2)]],
    device const uint *exp_planes [[buffer(3)]],
    device const uint *quad_exc_base [[buffer(4)]],
    device const uchar *exc_bytes [[buffer(5)]],
    device ushort *out0 [[buffer(6)]],
    device ushort *out1 [[buffer(7)]],
    device ushort *out2 [[buffer(8)]],
    device ushort *out3 [[buffer(9)]],
    device float *out_f32 [[buffer(10)]],
    constant DFloat11Params &p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32u;
    constexpr uint TN = 32u;
    constexpr uint TK = 32u;
    constexpr uint STRIDE = 36u;

    alignas(16) threadgroup uint shared_mem[1152];
    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(shared_mem);
    threadgroup bfloat *Bs = As + (TM * STRIDE);

    uint m_base = tg_pos.y * TM;
    uint n_base = tg_pos.x * TN;
    uint sg_m = (simd_id >> 1u) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;
    bool active_sg = (m_base + sg_m) < p.m;
    bool has_a1 = (m_base + sg_m + 8u) < p.m;
    bool aligned_k = (p.k & 7u) == 0u;
    device const ushort *x_src = (p.in_split_row > 0u && n_base >= p.in_split_row) ? x1 : x0;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_slot = tid >> 2u;
    uint sub = tid & 3u;
    uint col_base = sub * 8u;
    uint pre_mask = (col_base == 0u) ? 0u : ((1u << col_base) - 1u);
    uint gn_thread = n_base + row_slot;
    uint running_exc = 0u;

    for (uint blk = 0u; blk < p.k_blocks; ++blk) {
        uint k_base = blk * TK;
        uint gm = m_base + row_slot;
        uint gk = k_base + col_base;
        threadgroup bfloat *a_dst = As + row_slot * STRIDE + col_base;
        if (gm < p.m && aligned_k && gk + 8u <= p.k) {
            uint4 xp = *reinterpret_cast<device const uint4 *>(x_src + ulong(gm) * ulong(p.k) + gk);
            bfloat4 a_lo = as_type<bfloat4>(xp.xy);
            bfloat4 a_hi = as_type<bfloat4>(xp.zw);
            a_dst[0] = a_lo.x; a_dst[1] = a_lo.y; a_dst[2] = a_lo.z; a_dst[3] = a_lo.w;
            a_dst[4] = a_hi.x; a_dst[5] = a_hi.y; a_dst[6] = a_hi.z; a_dst[7] = a_hi.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                uint kk = gk + c;
                a_dst[c] = (gm < p.m && kk < p.k)
                    ? bits_to_bf16(x_src[ulong(gm) * ulong(p.k) + kk])
                    : bfloat(0.0f);
            }
        }

        threadgroup bfloat *b_dst = Bs + row_slot * STRIDE + col_base;
        if (gn_thread < p.n) {
            if ((blk & 3u) == 0u) {
                running_exc = quad_exc_base[ulong(gn_thread) * ulong(p.quad_stride) + (blk >> 2u)];
            }
            ulong row_blk = ulong(gn_thread) * ulong(p.k_blocks) + ulong(blk);
            uint p0 = exp_planes[row_blk * 3ul + 0u];
            uint p1 = exp_planes[row_blk * 3ul + 1u];
            uint p2 = exp_planes[row_blk * 3ul + 2u];
            uint esc_mask = p0 & p1 & p2;
            uint exc_off = running_exc + uint(popcount(esc_mask & pre_mask));
            running_exc += uint(popcount(esc_mask));

            uint b0 = (p0 >> col_base) & 0xFFu;
            uint b1 = (p1 >> col_base) & 0xFFu;
            uint b2 = (p2 >> col_base) & 0xFFu;
            uint2 sm_pair = *reinterpret_cast<device const uint2 *>(
                sm_bytes + row_blk * 32ul + col_base
            );
            if ((b0 & b1 & b2) == 0u && k_base + col_base + 8u <= p.k) {
                for (uint c = 0u; c < 4u; ++c) {
                    uint c0 = ((b0 >> c) & 1u)
                            | (((b1 >> c) & 1u) << 1u)
                            | (((b2 >> c) & 1u) << 2u);
                    ushort e0 = ushort((p.top7_packed >> (c0 * 8u)) & 0xFFul);
                    ushort s0 = ushort((sm_pair.x >> (c * 8u)) & 0xFFu);
                    b_dst[c] = bits_to_bf16(((s0 & 0x80u) << 8u) | (e0 << 7u) | (s0 & 0x7Fu));

                    uint j1 = c + 4u;
                    uint c1 = ((b0 >> j1) & 1u)
                            | (((b1 >> j1) & 1u) << 1u)
                            | (((b2 >> j1) & 1u) << 2u);
                    ushort e1 = ushort((p.top7_packed >> (c1 * 8u)) & 0xFFul);
                    ushort s1 = ushort((sm_pair.y >> (c * 8u)) & 0xFFu);
                    b_dst[j1] = bits_to_bf16(((s1 & 0x80u) << 8u) | (e1 << 7u) | (s1 & 0x7Fu));
                }
            } else {
                uint sm_words[2] = {sm_pair.x, sm_pair.y};
                for (uint c = 0u; c < 8u; ++c) {
                    uint kk = k_base + col_base + c;
                    if (kk < p.k) {
                        uint code = ((b0 >> c) & 1u)
                                  | (((b1 >> c) & 1u) << 1u)
                                  | (((b2 >> c) & 1u) << 2u);
                        ushort exp_v = (code == 7u)
                            ? ushort(exc_bytes[exc_off++])
                            : ushort((p.top7_packed >> (code * 8u)) & 0xFFul);
                        ushort sm = ushort((sm_words[c >> 2u] >> ((c & 3u) * 8u)) & 0xFFu);
                        ushort bits = ((sm & 0x80u) << 8u) | (exp_v << 7u) | (sm & 0x7Fu);
                        b_dst[c] = bits_to_bf16(bits);
                    } else {
                        b_dst[c] = bfloat(0.0f);
                    }
                }
            }
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                b_dst[c] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint kk = 0u; kk < TK; kk += 8u) {
                simdgroup_bfloat8x8 a0, b0, b1;
                simdgroup_load(a0, As + (sg_m + 0u) * STRIDE + kk, STRIDE);
                simdgroup_load(b0, Bs + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Bs + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                if (has_a1) {
                    simdgroup_bfloat8x8 a1;
                    simdgroup_load(a1, As + (sg_m + 8u) * STRIDE + kk, STRIDE);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(shared_mem);
    if (active_sg) {
        simdgroup_store(acc00, Cs + (sg_m + 0u) * TN + (sg_n + 0u), TN);
        simdgroup_store(acc01, Cs + (sg_m + 0u) * TN + (sg_n + 8u), TN);
        if (has_a1) {
            simdgroup_store(acc10, Cs + (sg_m + 8u) * TN + (sg_n + 0u), TN);
            simdgroup_store(acc11, Cs + (sg_m + 8u) * TN + (sg_n + 8u), TN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < TM * TN; i += 128u) {
        uint lm = i >> 5u;
        uint ln = i & 31u;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < p.m && gn < p.n) {
            write_df11_output(Cs[i], gm, gn, out0, out1, out2, out3, out_f32, p);
        }
    }
}

struct LmHeadBatchParams {
    ulong seed;
    uint rows;
    uint vocab_size;
    uint hidden_size;
    uint num_tgs;
    uint max_candidates;
    float softcap;
    float temperature;
    float bound_slack;
};

inline float lm_head_eff_slack(constant LmHeadBatchParams &p) {
    return p.temperature > 0.0f ? (p.bound_slack / p.temperature) : p.bound_slack;
}

inline float lm_head_prune_lower(float val, constant LmHeadBatchParams &p) {
    float floor_val = val - lm_head_eff_slack(p);
    if (p.temperature <= 0.0f && p.softcap > 0.0f) {
        return min(floor_val, 8.5f * p.softcap);
    }
    return floor_val;
}

inline float eval_exact_vocab_row_warp(
    device const ushort *h_row,
    device const ushort *w_row,
    uint hidden_size,
    uint pos,
    uint vocab_idx,
    constant LmHeadBatchParams &p,
    uint lane
) {
    device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
    device const uint4 *h4 = reinterpret_cast<device const uint4 *>(h_row);
    uint k8 = hidden_size >> 3u;
    float acc = 0.0f;
    for (uint i = lane; i < k8; i += 32u) {
        uint4 wp = w4[i];
        uint4 hp = h4[i];
        acc += dot(float4(as_type<bfloat4>(wp.xy)), float4(as_type<bfloat4>(hp.xy)))
            + dot(float4(as_type<bfloat4>(wp.zw)), float4(as_type<bfloat4>(hp.zw)));
    }
    for (uint d = (k8 << 3u) + lane; d < hidden_size; d += 32u) {
        acc += bf16_to_f32(w_row[d]) * bf16_to_f32(h_row[d]);
    }
    float raw = simd_sum(acc);
    if (p.temperature > 0.0f) {
        return softcap_f32(raw, p.softcap) / p.temperature + gumbel_noise(p.seed, pos, vocab_idx);
    }
    return raw;
}

kernel void lm_head_prep_and_seed(
    device const ushort *h_bf16 [[buffer(0)]],
    device const ushort *w_bf16 [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device const uint *draft_ids [[buffer(3)]],
    device float *h_norms [[buffer(4)]],
    device uint *best_lower_ord [[buffer(5)]],
    device uint *seed_tok [[buffer(6)]],
    device float *seed_score [[buffer(7)]],
    device uint *counts [[buffer(8)]],
    constant LmHeadBatchParams &p [[buffer(9)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.rows) {
        return;
    }
    if (mi == 0u && tid < 2u) {
        counts[tid] = 0u;
    }
    threadgroup float partial[8];
    device const ushort *h_row = h_bf16 + ulong(mi) * ulong(p.hidden_size);

    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = bf16_to_f32(h_row[d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        partial[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            total += partial[w];
        }
        h_norms[mi] = sqrt(total) * 1.00002f + 1e-6f;
    }

    threadgroup float cand_s[8];
    threadgroup uint cand_v[8];
    uint pos = positions[mi];
    uint probe_v = 0u;
    if (simd_id == 0u) {
        uint dv = draft_ids[mi];
        probe_v = (dv < p.vocab_size) ? dv : 0u;
    } else if (simd_id == 1u) {
        probe_v = 0u;
    } else {
        uint other = (mi + simd_id - 1u) % p.rows;
        uint dv = draft_ids[other];
        uint fallback_tok = (simd_id * 11u) % p.vocab_size;
        probe_v = (dv < p.vocab_size) ? dv : fallback_tok;
    }
    float my_s = eval_exact_vocab_row_warp(
        h_row,
        w_bf16 + ulong(probe_v) * ulong(p.hidden_size),
        p.hidden_size,
        pos,
        probe_v,
        p,
        lane
    );
    if (lane == 0u) {
        cand_s[simd_id] = my_s;
        cand_v[simd_id] = probe_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint best_v = cand_v[0];
        float best_s = cand_s[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (cand_s[w] > best_s || (cand_s[w] == best_s && cand_v[w] < best_v)) {
                best_s = cand_s[w];
                best_v = cand_v[w];
            }
        }
        seed_tok[mi] = best_v;
        seed_score[mi] = best_s;
        best_lower_ord[mi] = float_to_ordered_uint(lm_head_prune_lower(best_s, p));
    }
}

inline void lm_head_score_and_prune_warp0(
    uint mi,
    uint tg_id,
    uint lane,
    float z_hat,
    float h_norm,
    uint pos,
    device const float *row_eps,
    device atomic_uint *best_lower_ord,
    device float *tg_best_upper_val,
    device uint *tg_best_upper_idx,
    device uint *tentative_cands,
    device float *tentative_uppers,
    device atomic_uint *counts,
    constant LmHeadBatchParams &p
) {
    uint v = tg_id * 32u + lane;
    float my_lower = -INFINITY;
    float my_upper = -INFINITY;
    if (v < p.vocab_size) {
        float margin = h_norm * row_eps[v];
        if (p.temperature > 0.0f) {
            float u_logit = softcap_f32(z_hat + margin, p.softcap);
            float l_logit = softcap_f32(z_hat - margin, p.softcap);
            float g = gumbel_noise(p.seed, pos, v);
            my_upper = u_logit / p.temperature + g;
            my_lower = l_logit / p.temperature + g;
        } else {
            my_upper = z_hat + margin;
            my_lower = z_hat - margin;
        }
    }

    float tg_l = simd_max(my_lower);
    float tg_u = simd_max(my_upper);
    uint tg_u_v = simd_min((my_upper == tg_u && v < p.vocab_size) ? v : 0xFFFFFFFFu);

    uint cur_ord = 0u;
    if (lane == 0u) {
        ulong slot_idx = ulong(mi) * ulong(p.num_tgs) + ulong(tg_id);
        tg_best_upper_val[slot_idx] = tg_u;
        tg_best_upper_idx[slot_idx] = (tg_u_v == 0xFFFFFFFFu) ? 0u : tg_u_v;
        uint my_ord = float_to_ordered_uint(lm_head_prune_lower(tg_l, p));
        uint prev = atomic_fetch_max_explicit(&best_lower_ord[mi], my_ord, memory_order_relaxed);
        cur_ord = max(prev, my_ord);
    }
    cur_ord = simd_broadcast_first(cur_ord);
    float thresh = ordered_uint_to_float(cur_ord);

    if (v < p.vocab_size && my_upper >= thresh) {
        uint c_slot = atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);
        if (c_slot < p.max_candidates) {
            tentative_cands[c_slot] = (mi << 24u) | v;
            tentative_uppers[c_slot] = my_upper;
        }
    }
}

// Maps four 4-bit nibbles `(q0..q3)` in `pack16` to `{32 + 2*q0, ..., 32 + 2*q3}` via BF16
// exponent `0x4200` (`32.0`), avoiding integer-to-float casts and local-array stack spills.
inline float4 unpack_q4x4_32plus2q(uint pack16) {
    uint lo = ((pack16 << 3u) & 0x0078u) | ((pack16 << 15u) & 0x00780000u) | 0x42004200u;
    uint hi = ((pack16 >> 5u) & 0x0078u) | ((pack16 << 7u) & 0x00780000u) | 0x42004200u;
    return float4(as_type<bfloat4>(uint2(lo, hi)));
}

kernel void q4_lm_head_scan_gemv(
    device const ushort *h_bf16 [[buffer(0)]],
    device const uchar *q4_weights [[buffer(1)]],
    device const ushort *q4_scales [[buffer(2)]],
    device const float *row_eps [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const float *h_norms [[buffer(5)]],
    device atomic_uint *best_lower_ord [[buffer(6)]],
    device float *tg_best_upper_val [[buffer(7)]],
    device uint *tg_best_upper_idx [[buffer(8)]],
    device uint *tentative_cands [[buffer(9)]],
    device float *tentative_uppers [[buffer(10)]],
    device atomic_uint *counts [[buffer(11)]],
    constant LmHeadBatchParams &p [[buffer(12)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float z_shared[32];

    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint lv = simd_id * 4u + sub_row;
    uint v = tg_id * 32u + lv;
    uint groups = p.hidden_size / 32u;
    bool valid_v = v < p.vocab_size;

    device const uint4 *h4 = reinterpret_cast<device const uint4 *>(h_bf16);
    float acc = 0.0f;
    if (valid_v) {
        device const uint4 *qw4 = reinterpret_cast<device const uint4 *>(
            q4_weights + ulong(v) * ulong(p.hidden_size / 2u)
        );
        device const ushort *qs = q4_scales + ulong(v) * ulong(groups);
        for (uint g = k_lane; g < groups; g += 8u) {
            float sc = bf16_to_f32(qs[g]);
            uint4 pack = qw4[g];
            uint4 hp0 = h4[g * 4u + 0u];
            uint4 hp1 = h4[g * 4u + 1u];
            uint4 hp2 = h4[g * 4u + 2u];
            uint4 hp3 = h4[g * 4u + 3u];
            float4 hv0 = float4(as_type<bfloat4>(hp0.xy));
            float4 hv1 = float4(as_type<bfloat4>(hp0.zw));
            float4 hv2 = float4(as_type<bfloat4>(hp1.xy));
            float4 hv3 = float4(as_type<bfloat4>(hp1.zw));
            float4 hv4 = float4(as_type<bfloat4>(hp2.xy));
            float4 hv5 = float4(as_type<bfloat4>(hp2.zw));
            float4 hv6 = float4(as_type<bfloat4>(hp3.xy));
            float4 hv7 = float4(as_type<bfloat4>(hp3.zw));
            float gsum = dot(hv0 + hv1 + hv2 + hv3 + hv4 + hv5 + hv6 + hv7, float4(1.0f));
            float gdot32 = dot(hv0, unpack_q4x4_32plus2q(pack.x))
                + dot(hv1, unpack_q4x4_32plus2q(pack.x >> 16u))
                + dot(hv2, unpack_q4x4_32plus2q(pack.y))
                + dot(hv3, unpack_q4x4_32plus2q(pack.y >> 16u))
                + dot(hv4, unpack_q4x4_32plus2q(pack.z))
                + dot(hv5, unpack_q4x4_32plus2q(pack.z >> 16u))
                + dot(hv6, unpack_q4x4_32plus2q(pack.w))
                + dot(hv7, unpack_q4x4_32plus2q(pack.w >> 16u));
            acc += sc * fma(-47.0f, gsum, gdot32);
        }
    }

    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    if (k_lane == 0u) {
        z_shared[lv] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        lm_head_score_and_prune_warp0(
            0u,
            tg_id,
            lane,
            z_shared[lane],
            h_norms[0],
            positions[0],
            row_eps,
            best_lower_ord,
            tg_best_upper_val,
            tg_best_upper_idx,
            tentative_cands,
            tentative_uppers,
            counts,
            p
        );
    }
}

kernel void q4_lm_head_scan_tiled(
    device const ushort *h_bf16 [[buffer(0)]],
    device const uchar *q4_weights [[buffer(1)]],
    device const ushort *q4_scales [[buffer(2)]],
    device const float *row_eps [[buffer(3)]],
    device const uint *positions [[buffer(4)]],
    device const float *h_norms [[buffer(5)]],
    device atomic_uint *best_lower_ord [[buffer(6)]],
    device float *tg_best_upper_val [[buffer(7)]],
    device uint *tg_best_upper_idx [[buffer(8)]],
    device uint *tentative_cands [[buffer(9)]],
    device float *tentative_uppers [[buffer(10)]],
    device atomic_uint *counts [[buffer(11)]],
    constant LmHeadBatchParams &p [[buffer(12)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint CHUNK = 8u;
    alignas(16) threadgroup uint4 hs4[CHUNK][32];
    threadgroup float hsum[CHUNK][8];
    threadgroup float z_shared[CHUNK * 32u];

    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint lv = simd_id * 4u + sub_row;
    uint v = tg_id * 32u + lv;
    uint groups = p.hidden_size / 32u;
    uint k8 = p.hidden_size >> 3u;
    bool valid_v = v < p.vocab_size;
    device const uint4 *h4 = reinterpret_cast<device const uint4 *>(h_bf16);
    device const uint4 *qw4 = valid_v
        ? reinterpret_cast<device const uint4 *>(q4_weights + ulong(v) * ulong(p.hidden_size / 2u))
        : nullptr;
    device const ushort *qs = valid_v ? (q4_scales + ulong(v) * ulong(groups)) : nullptr;

    uint row_ld = simd_id;
    uint dg_ld = lane >> 2u;
    uint hs_wr = (lane & 3u) * 8u + dg_ld;

    for (uint m_base = 0u; m_base < p.rows; m_base += CHUNK) {
        uint m_tile = min(CHUNK, p.rows - m_base);
        if (m_tile <= 4u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint g_base = 0u; g_base < groups; g_base += 8u) {
                uint g_ld = g_base + dg_ld;
                uint4 hp = (row_ld < m_tile && g_ld < groups)
                    ? h4[ulong(m_base + row_ld) * ulong(k8) + ulong(g_base * 4u + lane)]
                    : uint4(0u);
                if (row_ld < 4u) {
                    hs4[row_ld][hs_wr] = hp;
                }
                float s4 = dot(
                    float4(as_type<bfloat4>(hp.xy)) + float4(as_type<bfloat4>(hp.zw)),
                    float4(1.0f)
                );
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                if (row_ld < 4u && (lane & 3u) == 0u) {
                    hsum[row_ld][dg_ld] = s4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint g = g_base + k_lane;
                if (valid_v && g < groups) {
                    float sc = bf16_to_f32(qs[g]);
                    uint4 pack = qw4[g];
                    float s0 = -47.0f * hsum[0][k_lane];
                    float s1 = -47.0f * hsum[1][k_lane];
                    float s2 = -47.0f * hsum[2][k_lane];
                    float s3 = -47.0f * hsum[3][k_lane];

                    float4 w0 = unpack_q4x4_32plus2q(pack.x);
                    float4 w1 = unpack_q4x4_32plus2q(pack.x >> 16u);
                    uint4 xp = hs4[0][k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.y);
                    w1 = unpack_q4x4_32plus2q(pack.y >> 16u);
                    xp = hs4[0][8u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][8u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][8u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][8u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.z);
                    w1 = unpack_q4x4_32plus2q(pack.z >> 16u);
                    xp = hs4[0][16u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][16u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][16u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][16u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.w);
                    w1 = unpack_q4x4_32plus2q(pack.w >> 16u);
                    xp = hs4[0][24u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][24u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][24u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][24u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    a0 = fma(s0, sc, a0);
                    a1 = fma(s1, sc, a1);
                    a2 = fma(s2, sc, a2);
                    a3 = fma(s3, sc, a3);
                }
                if (g_base + 8u < groups) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            float vals[4] = {a0, a1, a2, a3};
            for (uint ci = 0u; ci < m_tile; ++ci) {
                float sum = vals[ci];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (k_lane == 0u) {
                    z_shared[ci * 32u + lv] = sum;
                }
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint g_base = 0u; g_base < groups; g_base += 8u) {
                uint g_ld = g_base + dg_ld;
                uint4 hp = (row_ld < m_tile && g_ld < groups)
                    ? h4[ulong(m_base + row_ld) * ulong(k8) + ulong(g_base * 4u + lane)]
                    : uint4(0u);
                hs4[row_ld][hs_wr] = hp;
                float s4 = dot(
                    float4(as_type<bfloat4>(hp.xy)) + float4(as_type<bfloat4>(hp.zw)),
                    float4(1.0f)
                );
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                if ((lane & 3u) == 0u) {
                    hsum[row_ld][dg_ld] = s4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint g = g_base + k_lane;
                if (valid_v && g < groups) {
                    float sc = bf16_to_f32(qs[g]);
                    uint4 pack = qw4[g];
                    float s0 = -47.0f * hsum[0][k_lane];
                    float s1 = -47.0f * hsum[1][k_lane];
                    float s2 = -47.0f * hsum[2][k_lane];
                    float s3 = -47.0f * hsum[3][k_lane];
                    float s4v = -47.0f * hsum[4][k_lane];
                    float s5 = -47.0f * hsum[5][k_lane];
                    float s6 = -47.0f * hsum[6][k_lane];
                    float s7 = -47.0f * hsum[7][k_lane];

                    float4 w0 = unpack_q4x4_32plus2q(pack.x);
                    float4 w1 = unpack_q4x4_32plus2q(pack.x >> 16u);
                    uint4 xp = hs4[0][k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[4][k_lane]; s4v += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[5][k_lane]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[6][k_lane]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[7][k_lane]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.y);
                    w1 = unpack_q4x4_32plus2q(pack.y >> 16u);
                    xp = hs4[0][8u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][8u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][8u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][8u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[4][8u + k_lane]; s4v += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[5][8u + k_lane]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[6][8u + k_lane]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[7][8u + k_lane]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.z);
                    w1 = unpack_q4x4_32plus2q(pack.z >> 16u);
                    xp = hs4[0][16u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][16u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][16u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][16u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[4][16u + k_lane]; s4v += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[5][16u + k_lane]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[6][16u + k_lane]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[7][16u + k_lane]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    w0 = unpack_q4x4_32plus2q(pack.w);
                    w1 = unpack_q4x4_32plus2q(pack.w >> 16u);
                    xp = hs4[0][24u + k_lane]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[1][24u + k_lane]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[2][24u + k_lane]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[3][24u + k_lane]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[4][24u + k_lane]; s4v += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[5][24u + k_lane]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[6][24u + k_lane]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
                    xp = hs4[7][24u + k_lane]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

                    a0 = fma(s0, sc, a0);
                    a1 = fma(s1, sc, a1);
                    a2 = fma(s2, sc, a2);
                    a3 = fma(s3, sc, a3);
                    a4 = fma(s4v, sc, a4);
                    a5 = fma(s5, sc, a5);
                    a6 = fma(s6, sc, a6);
                    a7 = fma(s7, sc, a7);
                }
                if (g_base + 8u < groups) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (uint ci = 0u; ci < m_tile; ++ci) {
                float sum = vals[ci];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (k_lane == 0u) {
                    z_shared[ci * 32u + lv] = sum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < m_tile) {
            uint mi = m_base + simd_id;
            lm_head_score_and_prune_warp0(
                mi,
                tg_id,
                lane,
                z_shared[simd_id * 32u + lane],
                h_norms[mi],
                positions[mi],
                row_eps,
                best_lower_ord,
                tg_best_upper_val,
                tg_best_upper_idx,
                tentative_cands,
                tentative_uppers,
                counts,
                p
            );
        }
        if (m_base + CHUNK < p.rows) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void lm_head_tighten_seed(
    device const ushort *h_bf16 [[buffer(0)]],
    device const ushort *w_bf16 [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device const float *tg_best_upper_val [[buffer(3)]],
    device const uint *tg_best_upper_idx [[buffer(4)]],
    device atomic_uint *best_lower_ord [[buffer(5)]],
    device uint *seed_tok [[buffer(6)]],
    device float *seed_score [[buffer(7)]],
    constant LmHeadBatchParams &p [[buffer(8)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.rows) {
        return;
    }
    threadgroup float s_val[8];
    threadgroup uint s_idx[8];

    ulong base = ulong(mi) * ulong(p.num_tgs);
    float best_u = -INFINITY;
    uint best_v = 0xFFFFFFFFu;
    for (uint t = tid; t < p.num_tgs; t += 256u) {
        float uv = tg_best_upper_val[base + t];
        uint iv = tg_best_upper_idx[base + t];
        if (uv > best_u || (uv == best_u && iv < best_v)) {
            best_u = uv;
            best_v = iv;
        }
    }
    float warp_u = simd_max(best_u);
    uint warp_v = simd_min((best_u == warp_u) ? best_v : 0xFFFFFFFFu);
    if (lane == 0u) {
        s_val[simd_id] = warp_u;
        s_idx[simd_id] = (warp_v == 0xFFFFFFFFu) ? 0u : warp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gu = s_val[0];
        uint gv = s_idx[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (s_val[w] > gu || (s_val[w] == gu && s_idx[w] < gv)) {
                gu = s_val[w];
                gv = s_idx[w];
            }
        }
        s_idx[0] = gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        uint top_v = s_idx[0];
        device const ushort *h_row = h_bf16 + ulong(mi) * ulong(p.hidden_size);
        device const ushort *w_row = w_bf16 + ulong(top_v) * ulong(p.hidden_size);
        float exact_s =
            eval_exact_vocab_row_warp(h_row, w_row, p.hidden_size, positions[mi], top_v, p, lane);
        if (lane == 0u) {
            float prev_s = seed_score[mi];
            uint prev_v = seed_tok[mi];
            if (exact_s > prev_s || (exact_s == prev_s && top_v < prev_v)) {
                seed_score[mi] = exact_s;
                seed_tok[mi] = top_v;
            }
            atomic_fetch_max_explicit(
                &best_lower_ord[mi],
                float_to_ordered_uint(lm_head_prune_lower(exact_s, p)),
                memory_order_relaxed
            );
        }
    }
}

kernel void lm_head_filter_tentative(
    device const uint *tentative_cands [[buffer(0)]],
    device const float *tentative_uppers [[buffer(1)]],
    device const uint *best_lower_ord [[buffer(2)]],
    device atomic_uint *counts [[buffer(3)]],
    device uint *final_cands [[buffer(4)]],
    constant LmHeadBatchParams &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint tent = min(atomic_load_explicit(&counts[0], memory_order_relaxed), p.max_candidates);
    if (gid >= tent) {
        return;
    }
    uint packed = tentative_cands[gid];
    uint mi = packed >> 24u;
    float thresh = ordered_uint_to_float(best_lower_ord[mi]);
    if (tentative_uppers[gid] >= thresh) {
        uint slot = atomic_fetch_add_explicit(&counts[1], 1u, memory_order_relaxed);
        if (slot < p.max_candidates) {
            final_cands[slot] = packed;
        }
    }
}

kernel void lm_head_prep_indirect(
    device const uint *counts [[buffer(0)]],
    device uint *indirect_args [[buffer(1)]],
    constant LmHeadBatchParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid > 0u) {
        return;
    }
    uint cands = min(counts[1], p.max_candidates);
    indirect_args[0] = (cands + 3u) / 4u;
    indirect_args[1] = 1u;
    indirect_args[2] = 1u;
}

kernel void bf16_lm_head_rescore(
    device const ushort *h_bf16 [[buffer(0)]],
    device const ushort *w_bf16 [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device const uint *final_cands [[buffer(3)]],
    device const uint *counts [[buffer(4)]],
    device float *cand_scores [[buffer(5)]],
    constant LmHeadBatchParams &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint cands = min(counts[1], p.max_candidates);
    uint c_idx = tg_id * 4u + simd_id;
    if (c_idx >= cands) {
        return;
    }
    uint packed = final_cands[c_idx];
    uint mi = packed >> 24u;
    uint v = packed & 0x00FFFFFFu;
    float score = eval_exact_vocab_row_warp(
        h_bf16 + ulong(mi) * ulong(p.hidden_size),
        w_bf16 + ulong(v) * ulong(p.hidden_size),
        p.hidden_size,
        positions[mi],
        v,
        p,
        lane
    );
    if (lane == 0u) {
        cand_scores[c_idx] = score;
    }
}

kernel void bf16_lm_head_full_block(
    device const ushort *h_bf16 [[buffer(0)]],
    device const ushort *w_bf16 [[buffer(1)]],
    device const uint *positions [[buffer(2)]],
    device float *tg_best_upper_val [[buffer(3)]],
    device uint *tg_best_upper_idx [[buffer(4)]],
    device uint *seed_tok [[buffer(5)]],
    device float *seed_score [[buffer(6)]],
    constant LmHeadBatchParams &p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tg_id = tg_pos.x;
    uint mi = tg_pos.y;
    if (tg_id >= p.num_tgs || mi >= p.rows) {
        return;
    }
    if (tg_id == 0u && tid == 0u) {
        seed_tok[mi] = 0xFFFFFFFFu;
        seed_score[mi] = -INFINITY;
    }
    threadgroup float s_val[4];
    threadgroup uint s_tok[4];

    device const ushort *h_row = h_bf16 + ulong(mi) * ulong(p.hidden_size);
    uint pos = positions[mi];
    float best_s = -INFINITY;
    uint best_v = 0xFFFFFFFFu;
    for (uint s = 0u; s < 8u; ++s) {
        uint v = tg_id * 32u + s * 4u + simd_id;
        if (v < p.vocab_size) {
            float sc = eval_exact_vocab_row_warp(
                h_row,
                w_bf16 + ulong(v) * ulong(p.hidden_size),
                p.hidden_size,
                pos,
                v,
                p,
                lane
            );
            if (sc > best_s || (sc == best_s && v < best_v)) {
                best_s = sc;
                best_v = v;
            }
        }
    }
    if (lane == 0u) {
        s_val[simd_id] = best_s;
        s_tok[simd_id] = best_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gs = s_val[0];
        uint gv = s_tok[0];
        for (uint w = 1u; w < 4u; ++w) {
            if (s_val[w] > gs || (s_val[w] == gs && s_tok[w] < gv)) {
                gs = s_val[w];
                gv = s_tok[w];
            }
        }
        ulong slot = ulong(mi) * ulong(p.num_tgs) + ulong(tg_id);
        tg_best_upper_val[slot] = gs;
        tg_best_upper_idx[slot] = (gv == 0xFFFFFFFFu) ? 0u : gv;
    }
}

kernel void lm_head_finalize_argmax(
    device const uint *seed_tok [[buffer(0)]],
    device const float *seed_score [[buffer(1)]],
    device const uint *final_cands [[buffer(2)]],
    device const float *cand_scores [[buffer(3)]],
    device const uint *counts [[buffer(4)]],
    device uint *out_tokens [[buffer(5)]],
    device float *out_scores [[buffer(6)]],
    constant LmHeadBatchParams &p [[buffer(7)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.rows) {
        return;
    }
    threadgroup float s_val[8];
    threadgroup uint s_tok[8];

    float best_s = (tid == 0u) ? seed_score[mi] : -INFINITY;
    uint best_v = (tid == 0u) ? seed_tok[mi] : 0xFFFFFFFFu;
    uint cands = min(counts[1], p.max_candidates);

    for (uint idx = tid; idx < cands; idx += 256u) {
        uint packed = final_cands[idx];
        if ((packed >> 24u) == mi) {
            uint v = packed & 0x00FFFFFFu;
            float sc = cand_scores[idx];
            if (sc > best_s || (sc == best_s && v < best_v)) {
                best_s = sc;
                best_v = v;
            }
        }
    }
    float warp_s = simd_max(best_s);
    uint warp_v = simd_min((best_s == warp_s) ? best_v : 0xFFFFFFFFu);
    if (lane == 0u) {
        s_val[simd_id] = warp_s;
        s_tok[simd_id] = warp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gs = s_val[0];
        uint gv = s_tok[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (s_val[w] > gs || (s_val[w] == gs && s_tok[w] < gv)) {
                gs = s_val[w];
                gv = s_tok[w];
            }
        }
        out_tokens[mi] = gv;
        out_scores[mi] = (p.temperature <= 0.0f) ? softcap_f32(gs, p.softcap) : gs;
    }
}

struct AttnResParams {
    uint m;
    uint hidden_size;
    uint num_blocks;
    uint num_queries;
    uint normalize_values;
    float eps;
};

kernel void fused_attention_residual(
    device const float *blocks [[buffer(0)]],
    device const float *partial_in [[buffer(1)]],
    device const float *queries [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnResParams &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint qi = tg_pos.y;
    if (mi >= p.m || qi >= p.num_queries) {
        return;
    }

    threadgroup float inv_norms[16];
    threadgroup float scores[16];
    threadgroup float partial_sq[16][8];
    threadgroup float partial_dot[16][8];

    uint num_sources = p.num_blocks + 1u;
    float inv_sqrt_d = 1.0f / sqrt(float(p.hidden_size));
    device const float *q_ptr = queries + ulong(qi) * ulong(p.hidden_size);
    bool vec4 = (p.hidden_size & 3u) == 0u;
    uint d4_len = p.hidden_size >> 2u;

    for (uint s = 0u; s < num_sources; ++s) {
        device const float *src = (s < p.num_blocks)
            ? (blocks + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size))
            : (partial_in + ulong(mi) * ulong(p.hidden_size));
        float sq = 0.0f;
        float rdot = 0.0f;
        if (vec4) {
            device const float4 *src4 = reinterpret_cast<device const float4 *>(src);
            device const float4 *q4 = reinterpret_cast<device const float4 *>(q_ptr);
            for (uint d = tid; d < d4_len; d += 256u) {
                float4 v = src4[d];
                sq += dot(v, v);
                rdot += dot(v, q4[d]);
            }
        } else {
            for (uint d = tid; d < p.hidden_size; d += 256u) {
                float v = src[d];
                sq += v * v;
                rdot += v * q_ptr[d];
            }
        }
        sq = simd_sum(sq);
        rdot = simd_sum(rdot);
        if (lane == 0u) {
            partial_sq[s][simd_id] = sq;
            partial_dot[s][simd_id] = rdot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_s = -INFINITY;
        for (uint s = 0u; s < num_sources; ++s) {
            float t_sq = 0.0f;
            float t_dot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                t_sq += partial_sq[s][w];
                t_dot += partial_dot[s][w];
            }
            float inv_n = 1.0f / sqrt(t_sq / float(p.hidden_size) + p.eps);
            inv_norms[s] = inv_n;
            float sc = (t_dot * inv_n) * inv_sqrt_d;
            scores[s] = sc;
            max_s = max(max_s, sc);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < num_sources; ++s) {
            float e = exp(scores[s] - max_s);
            scores[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (uint s = 0u; s < num_sources; ++s) {
            float w_s = scores[s] * inv_e;
            scores[s] = p.normalize_values != 0u ? (w_s * inv_norms[s]) : w_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = out + (ulong(qi) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    if (vec4) {
        device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
        for (uint d = tid; d < d4_len; d += 256u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < num_sources; ++s) {
                device const float4 *src4 = reinterpret_cast<device const float4 *>(
                    (s < p.num_blocks)
                        ? (blocks + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size))
                        : (partial_in + ulong(mi) * ulong(p.hidden_size))
                );
                acc += scores[s] * src4[d];
            }
            dst4[d] = acc;
        }
    } else {
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < num_sources; ++s) {
                device const float *src = (s < p.num_blocks)
                    ? (blocks + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size))
                    : (partial_in + ulong(mi) * ulong(p.hidden_size));
                acc += scores[s] * src[d];
            }
            dst[d] = acc;
        }
    }
}

struct LoopBoundaryParams {
    uint m;
    uint hidden_size;
    uint num_blocks;
    uint prelude_blocks;
    uint is_first_pass;
    float eps;
};

kernel void loop_boundary_transition(
    device float *cur_f32 [[buffer(0)]],
    device ushort *cur_bf16 [[buffer(1)]],
    device float *blocks_f32 [[buffer(2)]],
    device float *prelude_f32 [[buffer(3)]],
    device float *prelude_blocks_f32 [[buffer(4)]],
    device float *bank_f32 [[buffer(5)]],
    constant LoopBoundaryParams &p [[buffer(6)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.m) {
        return;
    }
    ulong row_off = ulong(mi) * ulong(p.hidden_size);
    if (p.is_first_pass != 0u) {
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            prelude_f32[row_off + d] = cur_f32[row_off + d];
        }
        for (uint blk = 0u; blk < p.num_blocks; ++blk) {
            ulong b_off = (ulong(blk) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
            for (uint d = tid; d < p.hidden_size; d += 256u) {
                prelude_blocks_f32[b_off + d] = blocks_f32[b_off + d];
            }
        }
        return;
    }

    threadgroup float partial[8];
    threadgroup float inv_s;

    uint start_blk = p.prelude_blocks + 1u;
    uint core_blks = p.num_blocks > start_blk ? (p.num_blocks - start_blk) : 0u;
    uint bank_len = core_blks + 1u;

    for (uint s = 0u; s < bank_len; ++s) {
        ulong blk_off = (ulong(start_blk + s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
        device const float *src = (s < core_blks) ? (blocks_f32 + blk_off) : (cur_f32 + row_off);
        float sq = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float v = src[d];
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) partial[simd_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) total += partial[w];
            inv_s = 1.0f / sqrt(total / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_s;
        device float *dst = bank_f32 + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            dst[d] = src[d] * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float pv = prelude_f32[row_off + d];
        cur_f32[row_off + d] = pv;
        cur_bf16[row_off + d] = f32_to_bf16(pv);
    }
    for (uint blk = 0u; blk < p.prelude_blocks; ++blk) {
        ulong b_off = (ulong(blk) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            blocks_f32[b_off + d] = prelude_blocks_f32[b_off + d];
        }
    }
}

kernel void copy_f32_to_bf16(
    device const float *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = f32_to_bf16(src[gid]);
    }
}

kernel void copy_bf16(
    device const ushort *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}

struct RmsNormParams {
    uint m;
    uint hidden_size;
    float eps;
    uint in_f32;
};

kernel void fused_rmsnorm(
    device const ushort *x_bf16 [[buffer(0)]],
    device const float *x_f32 [[buffer(1)]],
    device const ushort *gamma [[buffer(2)]],
    device ushort *out_bf16 [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.m) {
        return;
    }
    threadgroup float partial[8];

    ulong base = ulong(mi) * ulong(p.hidden_size);
    uint d4 = p.hidden_size >> 2u;
    if ((p.hidden_size & 3u) == 0u && d4 <= 768u) {
        ulong base4 = ulong(mi) * ulong(d4);
        device const float4 *xf4 = reinterpret_cast<device const float4 *>(x_f32) + base4;
        device const uint2 *xb2 = reinterpret_cast<device const uint2 *>(x_bf16) + base4;
        uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
        float4 v0 = (i0 < d4) ? (p.in_f32 != 0u ? xf4[i0] : float4(as_type<bfloat4>(xb2[i0]))) : float4(0.0f);
        float4 v1 = (i1 < d4) ? (p.in_f32 != 0u ? xf4[i1] : float4(as_type<bfloat4>(xb2[i1]))) : float4(0.0f);
        float4 v2 = (i2 < d4) ? (p.in_f32 != 0u ? xf4[i2] : float4(as_type<bfloat4>(xb2[i2]))) : float4(0.0f);
        float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        if (lane == 0u) {
            partial[simd_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                total += partial[w];
            }
            partial[0] = 1.0f / sqrt(total / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv = partial[0];
        device const uint2 *g2 = reinterpret_cast<device const uint2 *>(gamma);
        device ushort4 *out4 = reinterpret_cast<device ushort4 *>(out_bf16) + base4;
        if (i0 < d4) {
            float4 o = v0 * inv * float4(as_type<bfloat4>(g2[i0]));
            out4[i0] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        if (i1 < d4) {
            float4 o = v1 * inv * float4(as_type<bfloat4>(g2[i1]));
            out4[i1] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        if (i2 < d4) {
            float4 o = v2 * inv * float4(as_type<bfloat4>(g2[i2]));
            out4[i2] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = p.in_f32 != 0u ? x_f32[base + d] : bf16_to_f32(x_bf16[base + d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        partial[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            total += partial[w];
        }
        partial[0] = 1.0f / sqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = partial[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = p.in_f32 != 0u ? x_f32[base + d] : bf16_to_f32(x_bf16[base + d]);
        float g = bf16_to_f32(gamma[d]);
        out_bf16[base + d] = f32_to_bf16(v * inv * g);
    }
}

struct MessageCtrlParams {
    uint m;
    uint hidden_size;
    uint rank;
    float eps;
    uint streams;
    uint x_stride_streams;
};

kernel void ctrl_norm_pair(
    device const float *x_in [[buffer(0)]],
    device const float *msg_in [[buffer(1)]],
    device ushort *out_pair_bf16 [[buffer(2)]],
    constant MessageCtrlParams &p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint st = tg_pos.y;
    if (mi >= p.m || st >= p.streams) {
        return;
    }
    threadgroup float partial_x[8];
    threadgroup float partial_m[8];

    ulong x_base = (ulong(st * p.x_stride_streams) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    ulong m_base = (ulong(st) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    uint d4 = p.hidden_size >> 2u;
    if ((p.hidden_size & 3u) == 0u && d4 <= 768u) {
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x_in + x_base);
        device const float4 *m4 = reinterpret_cast<device const float4 *>(msg_in + m_base);
        uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
        float4 vx0 = (i0 < d4) ? x4[i0] : float4(0.0f);
        float4 vx1 = (i1 < d4) ? x4[i1] : float4(0.0f);
        float4 vx2 = (i2 < d4) ? x4[i2] : float4(0.0f);
        float4 vm0 = (i0 < d4) ? m4[i0] : float4(0.0f);
        float4 vm1 = (i1 < d4) ? m4[i1] : float4(0.0f);
        float4 vm2 = (i2 < d4) ? m4[i2] : float4(0.0f);
        float sq_x = simd_sum(dot(vx0, vx0) + dot(vx1, vx1) + dot(vx2, vx2));
        float sq_m = simd_sum(dot(vm0, vm0) + dot(vm1, vm1) + dot(vm2, vm2));
        if (lane == 0u) {
            partial_x[simd_id] = sq_x;
            partial_m[simd_id] = sq_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tx = 0.0f, tm = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                tx += partial_x[w];
                tm += partial_m[w];
            }
            partial_x[0] = 1.0f / sqrt(tx / float(p.hidden_size) + p.eps);
            partial_m[0] = 1.0f / sqrt(tm / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_x = partial_x[0];
        float inv_m = partial_m[0];
        ulong dst_base = (ulong(st) * ulong(p.m) + ulong(mi)) * ulong(2u * p.hidden_size);
        device ushort4 *dst_x = reinterpret_cast<device ushort4 *>(out_pair_bf16 + dst_base);
        device ushort4 *dst_m = reinterpret_cast<device ushort4 *>(out_pair_bf16 + dst_base + p.hidden_size);
        if (i0 < d4) {
            float4 ox = vx0 * inv_x;
            float4 om = vm0 * inv_m;
            dst_x[i0] = ushort4(f32_to_bf16(ox.x), f32_to_bf16(ox.y), f32_to_bf16(ox.z), f32_to_bf16(ox.w));
            dst_m[i0] = ushort4(f32_to_bf16(om.x), f32_to_bf16(om.y), f32_to_bf16(om.z), f32_to_bf16(om.w));
        }
        if (i1 < d4) {
            float4 ox = vx1 * inv_x;
            float4 om = vm1 * inv_m;
            dst_x[i1] = ushort4(f32_to_bf16(ox.x), f32_to_bf16(ox.y), f32_to_bf16(ox.z), f32_to_bf16(ox.w));
            dst_m[i1] = ushort4(f32_to_bf16(om.x), f32_to_bf16(om.y), f32_to_bf16(om.z), f32_to_bf16(om.w));
        }
        if (i2 < d4) {
            float4 ox = vx2 * inv_x;
            float4 om = vm2 * inv_m;
            dst_x[i2] = ushort4(f32_to_bf16(ox.x), f32_to_bf16(ox.y), f32_to_bf16(ox.z), f32_to_bf16(ox.w));
            dst_m[i2] = ushort4(f32_to_bf16(om.x), f32_to_bf16(om.y), f32_to_bf16(om.z), f32_to_bf16(om.w));
        }
        return;
    }

    float sq_x = 0.0f;
    float sq_m = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float vx = x_in[x_base + d];
        float vm = msg_in[m_base + d];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    sq_x = simd_sum(sq_x);
    sq_m = simd_sum(sq_m);
    if (lane == 0u) {
        partial_x[simd_id] = sq_x;
        partial_m[simd_id] = sq_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tx = 0.0f;
        float tm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            tx += partial_x[w];
            tm += partial_m[w];
        }
        partial_x[0] = 1.0f / sqrt(tx / float(p.hidden_size) + p.eps);
        partial_m[0] = 1.0f / sqrt(tm / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = partial_x[0];
    float inv_m = partial_m[0];
    ulong dst_base = (ulong(st) * ulong(p.m) + ulong(mi)) * ulong(2u * p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        out_pair_bf16[dst_base + d] = f32_to_bf16(x_in[x_base + d] * inv_x);
        out_pair_bf16[dst_base + p.hidden_size + d] = f32_to_bf16(msg_in[m_base + d] * inv_m);
    }
}

kernel void ctrl_down_proj(
    device const ushort *in_pair_bf16 [[buffer(0)]],
    device const ushort *down_w [[buffer(1)]],
    device float *hidden_out [[buffer(2)]],
    constant MessageCtrlParams &p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg_pos.x * 2u + simd_id;
    uint st = tg_pos.y;
    if (r >= p.rank || st >= p.streams) {
        return;
    }
    uint two_d = 2u * p.hidden_size;
    bool aligned8 = (two_d & 7u) == 0u;
    uint k8 = two_d >> 3u;
    device const ushort *w_row = down_w + (ulong(st) * ulong(p.rank) + ulong(r)) * ulong(two_d);
    device const ushort *in_st = in_pair_bf16 + ulong(st) * ulong(p.m) * ulong(two_d);
    device float *out_st = hidden_out + ulong(st) * ulong(p.m) * ulong(p.rank);

    for (uint m_base = 0u; m_base < p.m; m_base += 8u) {
        uint m_tile = min(8u, p.m - m_base);
        if (aligned8) {
            device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
            device const uint4 *x4 = reinterpret_cast<device const uint4 *>(
                in_st + ulong(m_base) * ulong(two_d)
            );
            ulong k8l = ulong(k8);
            if (m_tile == 1u) {
                float a0 = 0.0f;
                for (uint v = lane; v < k8; v += 32u) {
                    uint4 wp = w4[v];
                    uint4 xp = x4[v];
                    a0 += dot(float4(as_type<bfloat4>(xp.xy)), float4(as_type<bfloat4>(wp.xy)))
                        + dot(float4(as_type<bfloat4>(xp.zw)), float4(as_type<bfloat4>(wp.zw)));
                }
                float sum = simd_sum(a0);
                if (lane == 0u) {
                    out_st[ulong(m_base) * ulong(p.rank) + r] = sum;
                }
            } else if (m_tile <= 4u) {
                uint r1 = min(1u, m_tile - 1u) * k8;
                uint r2 = min(2u, m_tile - 1u) * k8;
                uint r3 = min(3u, m_tile - 1u) * k8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint v = lane; v < k8; v += 32u) {
                    uint4 wp = w4[v];
                    float4 wf0 = float4(as_type<bfloat4>(wp.xy));
                    float4 wf1 = float4(as_type<bfloat4>(wp.zw));
                    uint4 xp = x4[v];
                    a0 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r1 + v];
                    a1 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r2 + v];
                    a2 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r3 + v];
                    a3 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                }
                float vals[4] = {a0, a1, a2, a3};
                for (uint ci = 0u; ci < m_tile; ++ci) {
                    float sum = simd_sum(vals[ci]);
                    if (lane == 0u) {
                        out_st[ulong(m_base + ci) * ulong(p.rank) + r] = sum;
                    }
                }
            } else {
                uint r1 = min(1u, m_tile - 1u) * k8;
                uint r2 = min(2u, m_tile - 1u) * k8;
                uint r3 = min(3u, m_tile - 1u) * k8;
                uint r4 = min(4u, m_tile - 1u) * k8;
                uint r5 = min(5u, m_tile - 1u) * k8;
                uint r6 = min(6u, m_tile - 1u) * k8;
                uint r7 = min(7u, m_tile - 1u) * k8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (uint v = lane; v < k8; v += 32u) {
                    uint4 wp = w4[v];
                    float4 wf0 = float4(as_type<bfloat4>(wp.xy));
                    float4 wf1 = float4(as_type<bfloat4>(wp.zw));
                    uint4 xp = x4[v];
                    a0 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r1 + v];
                    a1 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r2 + v];
                    a2 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r3 + v];
                    a3 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r4 + v];
                    a4 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r5 + v];
                    a5 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r6 + v];
                    a6 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                    xp = x4[r7 + v];
                    a7 += dot(float4(as_type<bfloat4>(xp.xy)), wf0) + dot(float4(as_type<bfloat4>(xp.zw)), wf1);
                }
                float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
                for (uint ci = 0u; ci < m_tile; ++ci) {
                    float sum = simd_sum(vals[ci]);
                    if (lane == 0u) {
                        out_st[ulong(m_base + ci) * ulong(p.rank) + r] = sum;
                    }
                }
            }
        } else {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint col = lane; col < two_d; col += 32u) {
                float wv = bf16_to_f32(w_row[col]);
                for (uint ci = 0u; ci < m_tile; ++ci) {
                    acc[ci] += bf16_to_f32(in_st[ulong(m_base + ci) * ulong(two_d) + col]) * wv;
                }
            }
            for (uint ci = 0u; ci < m_tile; ++ci) {
                float sum = simd_sum(acc[ci]);
                if (lane == 0u) {
                    out_st[ulong(m_base + ci) * ulong(p.rank) + r] = sum;
                }
            }
        }
    }
}

kernel void ctrl_up_blend(
    device const float *x_in [[buffer(0)]],
    device const float *msg_in [[buffer(1)]],
    device const float *hidden_f32 [[buffer(2)]],
    device const ushort *forget_w [[buffer(3)]],
    device const ushort *gain_w [[buffer(4)]],
    device float *blend_out [[buffer(5)]],
    constant MessageCtrlParams &p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint st = tg_pos.y;
    if (st >= p.streams) {
        return;
    }
    threadgroup float hidden_s[8][128];
    threadgroup float2 red_f[8][4][16];
    threadgroup float2 red_g[8][4][16];

    uint d_lane = lane & 15u;
    uint r_sub = lane >> 4u;
    uint r_slot = simd_id * 2u + r_sub;
    uint d2 = p.hidden_size >> 1u;
    uint d2_idx = tg_pos.x * 16u + d_lane;
    bool valid_d = d2_idx < d2;

    ulong w_st_off = ulong(st) * ulong(p.rank) * ulong(d2);
    device const uint *fw1 = reinterpret_cast<device const uint *>(forget_w) + w_st_off;
    device const uint *gw1 = reinterpret_cast<device const uint *>(gain_w) + w_st_off;
    device const float2 *x2 = reinterpret_cast<device const float2 *>(x_in)
        + ulong(st * p.x_stride_streams) * ulong(p.m) * ulong(d2);
    device const float2 *m2 = reinterpret_cast<device const float2 *>(msg_in)
        + ulong(st) * ulong(p.m) * ulong(d2);
    device float2 *out2 = reinterpret_cast<device float2 *>(blend_out)
        + ulong(st) * ulong(p.m) * ulong(d2);
    device const float *hid_st = hidden_f32 + ulong(st) * ulong(p.m) * ulong(p.rank);

    for (uint m_base = 0u; m_base < p.m; m_base += 8u) {
        uint m_tile = min(8u, p.m - m_base);
        uint load_rows = (m_tile <= 1u) ? 1u : ((m_tile <= 4u) ? 4u : 8u);
        for (uint i = tid; i < load_rows * p.rank; i += 128u) {
            uint ci = i / p.rank;
            uint rr = i - ci * p.rank;
            hidden_s[ci][rr] = (ci < m_tile) ? hid_st[ulong(m_base + ci) * ulong(p.rank) + rr] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_tile == 1u) {
            float2 f0 = float2(0.0f), g0 = float2(0.0f);
            if (valid_d) {
                for (uint r = r_slot; r < p.rank; r += 8u) {
                    ulong w_idx = ulong(r) * ulong(d2) + ulong(d2_idx);
                    float hv = hidden_s[0][r];
                    f0 += hv * float2(as_type<bfloat2>(fw1[w_idx]));
                    g0 += hv * float2(as_type<bfloat2>(gw1[w_idx]));
                }
            }
            f0 = float2(f0.x + simd_shuffle_xor(f0.x, 16u), f0.y + simd_shuffle_xor(f0.y, 16u));
            g0 = float2(g0.x + simd_shuffle_xor(g0.x, 16u), g0.y + simd_shuffle_xor(g0.y, 16u));
            if (r_sub == 0u) {
                red_f[0][simd_id][d_lane] = f0;
                red_g[0][simd_id][d_lane] = g0;
            }
        } else if (m_tile <= 4u) {
            float2 f0 = float2(0.0f), f1 = float2(0.0f), f2 = float2(0.0f), f3 = float2(0.0f);
            float2 g0 = float2(0.0f), g1 = float2(0.0f), g2 = float2(0.0f), g3 = float2(0.0f);
            if (valid_d) {
                for (uint r = r_slot; r < p.rank; r += 8u) {
                    ulong w_idx = ulong(r) * ulong(d2) + ulong(d2_idx);
                    float2 fwf = float2(as_type<bfloat2>(fw1[w_idx]));
                    float2 gwf = float2(as_type<bfloat2>(gw1[w_idx]));
                    float h0 = hidden_s[0][r], h1 = hidden_s[1][r], h2 = hidden_s[2][r], h3 = hidden_s[3][r];
                    f0 += h0 * fwf; g0 += h0 * gwf;
                    f1 += h1 * fwf; g1 += h1 * gwf;
                    f2 += h2 * fwf; g2 += h2 * gwf;
                    f3 += h3 * fwf; g3 += h3 * gwf;
                }
            }
            float2 fa_arr[4] = {f0, f1, f2, f3};
            float2 ga_arr[4] = {g0, g1, g2, g3};
            for (uint ci = 0u; ci < m_tile; ++ci) {
                float2 fa = fa_arr[ci], ga = ga_arr[ci];
                fa = float2(fa.x + simd_shuffle_xor(fa.x, 16u), fa.y + simd_shuffle_xor(fa.y, 16u));
                ga = float2(ga.x + simd_shuffle_xor(ga.x, 16u), ga.y + simd_shuffle_xor(ga.y, 16u));
                if (r_sub == 0u) {
                    red_f[ci][simd_id][d_lane] = fa;
                    red_g[ci][simd_id][d_lane] = ga;
                }
            }
        } else {
            float2 f0 = float2(0.0f), f1 = float2(0.0f), f2 = float2(0.0f), f3 = float2(0.0f);
            float2 f4 = float2(0.0f), f5 = float2(0.0f), f6 = float2(0.0f), f7 = float2(0.0f);
            float2 g0 = float2(0.0f), g1 = float2(0.0f), g2 = float2(0.0f), g3 = float2(0.0f);
            float2 g4 = float2(0.0f), g5 = float2(0.0f), g6 = float2(0.0f), g7 = float2(0.0f);
            if (valid_d) {
                for (uint r = r_slot; r < p.rank; r += 8u) {
                    ulong w_idx = ulong(r) * ulong(d2) + ulong(d2_idx);
                    float2 fwf = float2(as_type<bfloat2>(fw1[w_idx]));
                    float2 gwf = float2(as_type<bfloat2>(gw1[w_idx]));
                    float h = hidden_s[0][r]; f0 += h * fwf; g0 += h * gwf;
                    h = hidden_s[1][r]; f1 += h * fwf; g1 += h * gwf;
                    h = hidden_s[2][r]; f2 += h * fwf; g2 += h * gwf;
                    h = hidden_s[3][r]; f3 += h * fwf; g3 += h * gwf;
                    h = hidden_s[4][r]; f4 += h * fwf; g4 += h * gwf;
                    h = hidden_s[5][r]; f5 += h * fwf; g5 += h * gwf;
                    h = hidden_s[6][r]; f6 += h * fwf; g6 += h * gwf;
                    h = hidden_s[7][r]; f7 += h * fwf; g7 += h * gwf;
                }
            }
            float2 fa_arr[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
            float2 ga_arr[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
            for (uint ci = 0u; ci < m_tile; ++ci) {
                float2 fa = fa_arr[ci], ga = ga_arr[ci];
                fa = float2(fa.x + simd_shuffle_xor(fa.x, 16u), fa.y + simd_shuffle_xor(fa.y, 16u));
                ga = float2(ga.x + simd_shuffle_xor(ga.x, 16u), ga.y + simd_shuffle_xor(ga.y, 16u));
                if (r_sub == 0u) {
                    red_f[ci][simd_id][d_lane] = fa;
                    red_g[ci][simd_id][d_lane] = ga;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_sub == 0u && valid_d) {
            for (uint ci = simd_id; ci < m_tile; ci += 4u) {
                float2 ft = red_f[ci][0][d_lane] + red_f[ci][1][d_lane]
                    + red_f[ci][2][d_lane] + red_f[ci][3][d_lane];
                float2 gt = red_g[ci][0][d_lane] + red_g[ci][1][d_lane]
                    + red_g[ci][2][d_lane] + red_g[ci][3][d_lane];
                ulong off = ulong(m_base + ci) * ulong(d2) + ulong(d2_idx);
                out2[off] = (float2(1.0f) - tanh(ft)) * x2[off] + tanh(gt) * m2[off];
            }
        }
        if (m_base + 8u < p.m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ctrl_rmsnorm_out(
    device const float *blend_f32 [[buffer(0)]],
    device const ushort *gamma [[buffer(1)]],
    device ushort *out0 [[buffer(2)]],
    device ushort *out1 [[buffer(3)]],
    device ushort *out2 [[buffer(4)]],
    constant MessageCtrlParams &p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint st = tg_pos.y;
    if (mi >= p.m || st >= p.streams) {
        return;
    }
    threadgroup float partial[8];

    ulong src_base = (ulong(st) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    uint d4 = p.hidden_size >> 2u;
    if ((p.hidden_size & 3u) == 0u && d4 <= 768u) {
        device const float4 *src4 = reinterpret_cast<device const float4 *>(blend_f32 + src_base);
        uint i0 = tid, i1 = tid + 256u, i2 = tid + 512u;
        float4 v0 = (i0 < d4) ? src4[i0] : float4(0.0f);
        float4 v1 = (i1 < d4) ? src4[i1] : float4(0.0f);
        float4 v2 = (i2 < d4) ? src4[i2] : float4(0.0f);
        float sq = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        if (lane == 0u) {
            partial[simd_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                total += partial[w];
            }
            partial[0] = 1.0f / sqrt(total / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv = partial[0];
        device const uint2 *g2 = reinterpret_cast<device const uint2 *>(
            gamma + ulong(st) * ulong(p.hidden_size)
        );
        device ushort *dst = (st == 0u) ? out0 : ((st == 1u) ? out1 : out2);
        device ushort4 *dst4 = reinterpret_cast<device ushort4 *>(dst + ulong(mi) * ulong(p.hidden_size));
        if (i0 < d4) {
            float4 o = v0 * inv * float4(as_type<bfloat4>(g2[i0]));
            dst4[i0] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        if (i1 < d4) {
            float4 o = v1 * inv * float4(as_type<bfloat4>(g2[i1]));
            dst4[i1] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        if (i2 < d4) {
            float4 o = v2 * inv * float4(as_type<bfloat4>(g2[i2]));
            dst4[i2] = ushort4(f32_to_bf16(o.x), f32_to_bf16(o.y), f32_to_bf16(o.z), f32_to_bf16(o.w));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = blend_f32[src_base + d];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        partial[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            total += partial[w];
        }
        partial[0] = 1.0f / sqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = partial[0];
    device const ushort *g_ptr = gamma + ulong(st) * ulong(p.hidden_size);
    device ushort *dst = (st == 0u) ? out0 : ((st == 1u) ? out1 : out2);
    ulong dst_base = ulong(mi) * ulong(p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        dst[dst_base + d] = f32_to_bf16(blend_f32[src_base + d] * inv * bf16_to_f32(g_ptr[d]));
    }
}

struct ShortConvParams {
    uint m;
    uint channels;
    uint kernel_size;
    uint use_tree;
    uint add_residual;
    uint record_hist;
    uint stage_boundary;
    uint boundary_block_idx;
    uint round_out_bf16;
};

kernel void fused_short_conv(
    device const ushort *x_bf16 [[buffer(0)]],
    device const ushort *weight_bf16 [[buffer(1)]],
    device float *state_f32 [[buffer(2)]],
    device float *state_hist [[buffer(3)]],
    device const int *tree_parents [[buffer(4)]],
    device const float *residual_in [[buffer(5)]],
    device ushort *out_bf16 [[buffer(6)]],
    device float *out_f32 [[buffer(7)]],
    device float *blocks_out [[buffer(8)]],
    constant ShortConvParams &p [[buffer(9)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) {
        return;
    }
    uint w = p.kernel_size;
    float inv_div = 1.0f / sqrt(float(w + 1u));
    float wt[4];
    for (uint j = 0u; j < w; ++j) {
        wt[j] = bf16_to_f32(weight_bf16[ulong(c) * ulong(w) + j]);
    }
    float st[3];
    for (uint s = 0u; s < w - 1u; ++s) {
        st[s] = state_f32[ulong(s) * ulong(p.channels) + c];
    }

    for (uint t = 0u; t < p.m; ++t) {
        float taps[4];
        if (p.use_tree == 0u) {
            taps[0] = st[0];
            taps[1] = st[1];
            taps[2] = st[2];
            taps[3] = bf16_to_f32(x_bf16[ulong(t) * ulong(p.channels) + c]);
            st[0] = taps[1];
            st[1] = taps[2];
            st[2] = taps[3];
        } else {
            int p3 = int(t);
            int p2 = tree_parents[p3];
            int p1 = p2 >= 0 ? tree_parents[p2] : -1;
            int p0 = p1 >= 0 ? tree_parents[p1] : -2;
            taps[3] = bf16_to_f32(x_bf16[ulong(p3) * ulong(p.channels) + c]);
            taps[2] = p2 >= 0 ? bf16_to_f32(x_bf16[ulong(p2) * ulong(p.channels) + c]) : st[2];
            taps[1] = p1 >= 0 ? bf16_to_f32(x_bf16[ulong(p1) * ulong(p.channels) + c])
                              : (p2 >= 0 ? st[2] : st[1]);
            if (p0 >= 0) {
                taps[0] = bf16_to_f32(x_bf16[ulong(p0) * ulong(p.channels) + c]);
            } else {
                uint back = (p2 >= 0 ? 1u : 0u) + (p1 >= 0 ? 1u : 0u);
                taps[0] = st[back];
            }
        }
        float val = taps[0] * wt[0] + taps[1] * wt[1] + taps[2] * wt[2] + taps[3] * wt[3];
        float res = (val + taps[3]) * inv_div;
        ushort res_bf16 = f32_to_bf16(res);
        ulong idx = ulong(t) * ulong(p.channels) + c;
        out_bf16[idx] = res_bf16;
        if (p.stage_boundary != 0u) {
            ulong blk_row = ulong(p.boundary_block_idx) * ulong(p.m) + ulong(t);
            ulong blk_idx = blk_row * ulong(p.channels) + c;
            blocks_out[blk_idx] = residual_in[idx];
            out_f32[idx] = bf16_to_f32(res_bf16);
        } else if (p.add_residual != 0u) {
            float sum = bf16_to_f32(res_bf16) + residual_in[idx];
            out_f32[idx] = p.round_out_bf16 != 0u ? bf16_to_f32(f32_to_bf16(sum)) : sum;
        }
        if (p.record_hist != 0u) {
            ulong hbase = (ulong(t) * ulong(w - 1u)) * ulong(p.channels) + c;
            state_hist[hbase] = taps[1];
            state_hist[hbase + p.channels] = taps[2];
            state_hist[hbase + 2u * p.channels] = taps[3];
        }
    }

    if (p.use_tree == 0u) {
        for (uint s = 0u; s < w - 1u; ++s) {
            state_f32[ulong(s) * ulong(p.channels) + c] = st[s];
        }
    }
}

struct DynShortConvParams {
    uint m;
    uint channels;
    uint num_heads;
    uint head_dim;
    uint kernel_size;
    uint use_tree;
    uint record_hist;
};

kernel void fused_dynamic_short_conv(
    device const ushort *x_bf16 [[buffer(0)]],
    device const ushort *static_w [[buffer(1)]],
    device const ushort *dyn_w [[buffer(2)]],
    device float *state_f32 [[buffer(3)]],
    device float *state_hist [[buffer(4)]],
    device const int *tree_parents [[buffer(5)]],
    device ushort *out_bf16 [[buffer(6)]],
    constant DynShortConvParams &p [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) {
        return;
    }
    uint k = p.kernel_size;
    uint head = c / p.head_dim;
    float inv_div = 1.0f / sqrt(float(2u * k + 1u));
    float sw[4];
    for (uint lag = 0u; lag < k; ++lag) {
        sw[lag] = bf16_to_f32(static_w[ulong(lag) * ulong(p.channels) + c]);
    }
    float st[3];
    for (uint s = 0u; s < k - 1u; ++s) {
        st[s] = state_f32[ulong(s) * ulong(p.channels) + c];
    }

    for (uint t = 0u; t < p.m; ++t) {
        float x0, x1, x2, x3;
        if (p.use_tree == 0u) {
            x3 = st[0];
            x2 = st[1];
            x1 = st[2];
            x0 = bf16_to_f32(x_bf16[ulong(t) * ulong(p.channels) + c]);
            st[0] = x2;
            st[1] = x1;
            st[2] = x0;
        } else {
            int p0 = int(t);
            int p1 = tree_parents[p0];
            int p2 = p1 >= 0 ? tree_parents[p1] : -1;
            int p3 = p2 >= 0 ? tree_parents[p2] : -2;
            x0 = bf16_to_f32(x_bf16[ulong(p0) * ulong(p.channels) + c]);
            x1 = p1 >= 0 ? bf16_to_f32(x_bf16[ulong(p1) * ulong(p.channels) + c]) : st[2];
            x2 = p2 >= 0 ? bf16_to_f32(x_bf16[ulong(p2) * ulong(p.channels) + c])
                         : (p1 >= 0 ? st[2] : st[1]);
            if (p3 >= 0) {
                x3 = bf16_to_f32(x_bf16[ulong(p3) * ulong(p.channels) + c]);
            } else {
                uint back = (p1 >= 0 ? 1u : 0u) + (p2 >= 0 ? 1u : 0u);
                x3 = st[back];
            }
        }
        ulong dbase = (ulong(t) * ulong(p.num_heads) + ulong(head)) * ulong(k);
        float w0 = sw[0] + bf16_to_f32(dyn_w[dbase + 0u]);
        float w1 = sw[1] + bf16_to_f32(dyn_w[dbase + 1u]);
        float w2 = sw[2] + bf16_to_f32(dyn_w[dbase + 2u]);
        float w3 = sw[3] + bf16_to_f32(dyn_w[dbase + 3u]);
        float val = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        out_bf16[ulong(t) * ulong(p.channels) + c] = f32_to_bf16((val + x0) * inv_div);

        if (p.record_hist != 0u) {
            ulong hbase = (ulong(t) * ulong(k - 1u)) * ulong(p.channels) + c;
            state_hist[hbase] = x2;
            state_hist[hbase + p.channels] = x1;
            state_hist[hbase + 2u * p.channels] = x0;
        }
    }
    if (p.use_tree == 0u) {
        for (uint s = 0u; s < k - 1u; ++s) {
            state_f32[ulong(s) * ulong(p.channels) + c] = st[s];
        }
    }
}

struct QkvrPrepParams {
    uint m;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint d_rel;
    uint base_pos;
    uint ring_size;
    uint is_sliding;
    uint has_pos_buf;
    float qk_clip;
    float rel_clip;
    float log_floor;
    float log_alpha;
    float rms_eps;
};

kernel void fused_qkvr_prep_kv_write(
    device ushort *q_buf [[buffer(0)]],
    device const ushort *k_in [[buffer(1)]],
    device const ushort *v_in [[buffer(2)]],
    device ushort *r_buf [[buffer(3)]],
    device const ushort *q_scale [[buffer(4)]],
    device const ushort *r_scale [[buffer(5)]],
    device ushort *k_cache [[buffer(6)]],
    device ushort *v_cache [[buffer(7)]],
    device const uint *token_positions [[buffer(8)]],
    constant QkvrPrepParams &p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint h = tg_pos.y;
    if (mi >= p.m || h >= p.n_heads) {
        return;
    }

    uint pos = p.has_pos_buf != 0u ? token_positions[mi] : (p.base_pos + mi);
    float tau = 1.0f;
    if (p.is_sliding == 0u && p.log_floor > 0.0f) {
        float ratio = float(pos + 1u) / p.log_floor;
        if (ratio > 1.0f) {
            tau = 1.0f + p.log_alpha * log(ratio);
        }
    }

    ulong q_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    ulong qs_off = ulong(h) * ulong(p.head_dim);
    float q_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(q_buf[q_off + d]) * bf16_to_f32(q_scale[qs_off + d]);
        q_sq += v * v;
    }
    float q_norm = sqrt(simd_sum(q_sq));
    float q_mult = min(p.qk_clip / (q_norm + 1e-6f), 1.0f) * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(q_buf[q_off + d]) * bf16_to_f32(q_scale[qs_off + d]);
        float clipped = bf16_to_f32(f32_to_bf16(v * min(p.qk_clip / (q_norm + 1e-6f), 1.0f)));
        q_buf[q_off + d] = f32_to_bf16(p.is_sliding == 0u ? clipped * tau : v * q_mult);
    }

    ulong r_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.d_rel);
    ulong rs_off = ulong(h) * ulong(p.d_rel);
    float r_sq = 0.0f;
    if (lane < p.d_rel) {
        float rv = bf16_to_f32(r_buf[r_off + lane]) * bf16_to_f32(r_scale[rs_off + lane]);
        r_sq = rv * rv;
    }
    float r_norm = sqrt(simd_sum(r_sq));
    float r_clip_mult = min(p.rel_clip / (r_norm + 1e-6f), 1.0f);
    if (lane < p.d_rel) {
        float rv = bf16_to_f32(r_buf[r_off + lane]) * bf16_to_f32(r_scale[rs_off + lane]);
        float clipped = bf16_to_f32(f32_to_bf16(rv * r_clip_mult));
        r_buf[r_off + lane] = f32_to_bf16(p.is_sliding == 0u ? clipped * tau : clipped);
    }

    if (h < p.n_kv) {
        uint kv_slot = p.ring_size > 0u ? ((p.base_pos + mi) % p.ring_size) : (p.base_pos + mi);
        ulong src_off = (ulong(mi) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);
        ulong dst_off = (ulong(kv_slot) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);

        float k_sq = 0.0f;
        float v_sq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float kv = bf16_to_f32(k_in[src_off + d]);
            float vv = bf16_to_f32(v_in[src_off + d]);
            k_sq += kv * kv;
            v_sq += vv * vv;
        }
        float k_mult = min(p.qk_clip / (sqrt(simd_sum(k_sq)) + 1e-6f), 1.0f);
        float v_inv = 1.0f / sqrt(simd_sum(v_sq) / float(p.head_dim) + p.rms_eps);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            k_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(k_in[src_off + d]) * k_mult);
            v_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(v_in[src_off + d]) * v_inv);
        }
    }
}

struct FlashAttnSplitParams {
    uint m;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint sliding_win;
    uint ring_size;
    uint prefix_len;
    uint use_tree;
    uint apply_gate;
    uint has_pos_buf;
    uint num_splits;
    uint kv_capacity;
    uint split_keys;
};

constant uint FLASH_ROWS = 8u;
constant uint FLASH_TILE_KEYS = 8u;
constant uint FLASH_WARPS = 4u;
constant uint FLASH_MAX_DIM_TILES = 4u;
constant uint FLASH_MAX_REL_PER_WARP = 8u;
constant uint FLASH_Q_STRIDE = 136u;
constant uint FLASH_STAGE_STRIDE = 40u;
constant uint FLASH_STAGE_ELEMS = FLASH_TILE_KEYS * FLASH_STAGE_STRIDE;
constant uint FLASH_PART_FLOATS = 2u * FLASH_WARPS * 64u;
constant uint FLASH_SMEM_FLOATS = FLASH_PART_FLOATS + FLASH_WARPS * FLASH_STAGE_ELEMS;
constant uint FLASH_MASKED = 0xFFFFFFFFu;

inline uint flash_query_pos(
    uint tok,
    device const uint *token_positions,
    constant FlashAttnSplitParams &p
) {
    return p.has_pos_buf != 0u ? token_positions[tok] : (p.prefix_len + tok);
}

// Keys outside `[first, end)` are masked for every row in the launch.
inline uint2 flash_key_span(
    uint lane,
    device const uint *token_positions,
    constant FlashAttnSplitParams &p
) {
    uint first = 0xFFFFFFFFu;
    uint end = 0u;
    for (uint tok = lane; tok < p.m; tok += 32u) {
        uint q_pos = flash_query_pos(tok, token_positions, p);
        uint total = p.use_tree != 0u ? (p.prefix_len + p.m) : (q_pos + 1u);
        uint start = (p.sliding_win > 0u && q_pos + 1u > p.sliding_win)
            ? (q_pos + 1u - p.sliding_win)
            : 0u;
        first = min(first, start);
        end = max(end, total);
    }
    return uint2(simd_min(first), simd_max(end));
}

// Final non-ring tile shifts back into `[0, kv_capacity)`; keys `< kt` are masked out.
inline uint flash_tile_base(uint kt, constant FlashAttnSplitParams &p) {
    return p.ring_size == 0u ? min(kt, p.kv_capacity - FLASH_TILE_KEYS) : kt;
}

inline uint flash_tile_slot(uint base, constant FlashAttnSplitParams &p) {
    return p.ring_size > 0u ? base % p.ring_size : base;
}

struct FlashQueryRow {
    uint q_pos;
    ulong tree_mask;
    bool valid;
};

inline uint flash_key_pos(
    uint key,
    uint2 tile_range,
    FlashQueryRow row,
    device const uint *token_positions,
    constant FlashAttnSplitParams &p
) {
    if (!row.valid || key < tile_range.x || key >= tile_range.y) {
        return FLASH_MASKED;
    }
    uint k_pos = key;
    if (p.use_tree != 0u && key >= p.prefix_len) {
        uint rel_node = key - p.prefix_len;
        if (((row.tree_mask >> rel_node) & 1ul) == 0ul) {
            return FLASH_MASKED;
        }
        k_pos = token_positions[rel_node];
    }
    if (k_pos > row.q_pos || (p.sliding_win > 0u && row.q_pos - k_pos >= p.sliding_win)) {
        return FLASH_MASKED;
    }
    return k_pos;
}

inline float flash_rel_part(
    uint k_pos,
    uint q_pos,
    thread const float *r_part,
    uint2 rel_slice,
    device const ushort *rel_proj_t,
    constant FlashAttnSplitParams &p
) {
    uint dist = q_pos - k_pos;
    if (k_pos == FLASH_MASKED || dist >= p.rel_extent) {
        return 0.0f;
    }
    device const ushort *rp = rel_proj_t + ulong(dist) * ulong(p.d_rel) + rel_slice.x;
    float sum = 0.0f;
    for (uint e = 0u; e < FLASH_MAX_REL_PER_WARP; ++e) {
        if (e < rel_slice.y) {
            sum += r_part[e] * bf16_to_f32(rp[e]);
        }
    }
    return sum;
}

// Aligned `[s * split_keys, (s + 1) * split_keys)` splits and 8-key tiles keep per-row reduction
// order independent of batch size `m`. Each SIMD-group owns one quarter of `head_dim` and stages
// K/V one tile ahead via 16-byte loads. Masked keys get probability 0, relying on zero-initialized
// finite KV cache slots past the written prefix.
kernel void gqa_flash_attn_split(
    device const ushort *q_buf [[buffer(0)]],
    device const ushort *r_buf [[buffer(1)]],
    device const ushort *rel_proj_t [[buffer(2)]],
    device const ushort *k_cache [[buffer(3)]],
    device const ushort *v_cache [[buffer(4)]],
    device const uint *token_positions [[buffer(5)]],
    device const ulong *tree_masks [[buffer(6)]],
    device float *partial_out [[buffer(7)]],
    constant FlashAttnSplitParams &p [[buffer(8)]],
    device const ushort *sinks [[buffer(9)]],
    device const ushort *gate_buf [[buffer(10)]],
    device ushort *out_bf16 [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float smem[FLASH_SMEM_FLOATS];
    uint gqa = p.n_heads / p.n_kv;
    uint total_rows = p.m * gqa;
    uint row_base = tg_pos.x * FLASH_ROWS;
    uint kv_h = tg_pos.y;
    uint split_id = tg_pos.z;

    uint2 span = flash_key_span(lane, token_positions, p);
    uint split_abs = span.x / p.split_keys + split_id;
    uint s_begin = max(split_abs * p.split_keys, span.x & ~(FLASH_TILE_KEYS - 1u));
    uint s_end = min(span.y, (split_abs + 1u) * p.split_keys);

    uint row_i = lane >> 2u;
    uint c0 = (lane & 3u) * 2u;
    uint row = row_base + row_i;
    FlashQueryRow query;
    query.valid = row < total_rows;
    uint tok = query.valid ? row / gqa : 0u;
    uint head = kv_h * gqa + (query.valid ? row % gqa : 0u);
    query.q_pos = flash_query_pos(tok, token_positions, p);
    query.tree_mask = p.use_tree != 0u ? tree_masks[tok] : 0ul;
    ulong head_row = ulong(tok) * ulong(p.n_heads) + ulong(head);
    ulong dst = (head_row * ulong(p.num_splits) + ulong(split_id)) * ulong(p.head_dim + 2u);

    if (s_begin >= s_end) {
        if (simd_id == 0u && (lane & 3u) == 0u && query.valid) {
            partial_out[dst] = -INFINITY;
            partial_out[dst + 1u] = 0.0f;
        }
        return;
    }

    threadgroup ushort *q_stage =
        reinterpret_cast<threadgroup ushort *>(smem + FLASH_PART_FLOATS);
    uint vecs_per_row = p.head_dim / 8u;
    for (uint idx = tid; idx < FLASH_ROWS * vecs_per_row; idx += FLASH_WARPS * 32u) {
        uint stage_row = idx / vecs_per_row;
        uint vec = idx % vecs_per_row;
        uint src_row = row_base + stage_row;
        uint4 vals = uint4(0u);
        if (src_row < total_rows) {
            ulong src_head = ulong(src_row / gqa) * ulong(p.n_heads)
                + ulong(kv_h * gqa + src_row % gqa);
            vals = *reinterpret_cast<device const uint4 *>(
                q_buf + src_head * ulong(p.head_dim) + ulong(vec * 8u)
            );
        }
        *reinterpret_cast<threadgroup uint4 *>(
            q_stage + stage_row * FLASH_Q_STRIDE + vec * 8u
        ) = vals;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dim_tiles = p.head_dim / (FLASH_WARPS * 8u);
    uint dim_base = simd_id * dim_tiles * 8u;
    simdgroup_bfloat8x8 q_tiles[FLASH_MAX_DIM_TILES];
    simdgroup_float8x8 acc[FLASH_MAX_DIM_TILES];
    for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
        acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (dt < dim_tiles) {
            simdgroup_load(
                q_tiles[dt],
                reinterpret_cast<threadgroup const bfloat *>(q_stage) + dim_base + dt * 8u,
                FLASH_Q_STRIDE
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rel_per_warp = (p.d_rel + FLASH_WARPS - 1u) / FLASH_WARPS;
    uint rel_first = min(simd_id * rel_per_warp, p.d_rel);
    uint2 rel_slice = uint2(rel_first, min(rel_per_warp, p.d_rel - rel_first));
    float r_part[FLASH_MAX_REL_PER_WARP];
    for (uint e = 0u; e < FLASH_MAX_REL_PER_WARP; ++e) {
        r_part[e] = (query.valid && e < rel_slice.y)
            ? bf16_to_f32(r_buf[head_row * ulong(p.d_rel) + rel_slice.x + e])
            : 0.0f;
    }

    threadgroup ushort *k_stage =
        reinterpret_cast<threadgroup ushort *>(smem + FLASH_PART_FLOATS)
        + simd_id * 2u * FLASH_STAGE_ELEMS;
    threadgroup ushort *v_stage = k_stage + FLASH_STAGE_ELEMS;
    threadgroup float *scratch = reinterpret_cast<threadgroup float *>(k_stage);
    uint lane_vecs = dim_tiles;
    bool lane_loads = lane < FLASH_TILE_KEYS * lane_vecs;
    uint lane_key = lane / lane_vecs;
    uint lane_stage = lane_key * FLASH_STAGE_STRIDE + (lane % lane_vecs) * 8u;
    ulong kv_stride = ulong(p.n_kv) * ulong(p.head_dim);
    ulong lane_off = ulong(lane_key) * kv_stride + ulong(kv_h * p.head_dim + dim_base)
        + ulong((lane % lane_vecs) * 8u);
    float scale = 1.0f / sqrt(float(p.head_dim));
    float m_run = -INFINITY;
    float l_run = 0.0f;
    uint buf = 0u;

    uint base = flash_tile_base(s_begin, p);
    uint4 k_reg = uint4(0u);
    uint4 v_reg = uint4(0u);
    if (lane_loads) {
        ulong off = ulong(flash_tile_slot(base, p)) * kv_stride + lane_off;
        k_reg = *reinterpret_cast<device const uint4 *>(k_cache + off);
        v_reg = *reinterpret_cast<device const uint4 *>(v_cache + off);
    }

    for (uint kt = s_begin; kt < s_end; kt += FLASH_TILE_KEYS) {
        if (lane_loads) {
            *reinterpret_cast<threadgroup uint4 *>(k_stage + lane_stage) = k_reg;
            *reinterpret_cast<threadgroup uint4 *>(v_stage + lane_stage) = v_reg;
        }
        uint next_kt = kt + FLASH_TILE_KEYS;
        uint next_base = flash_tile_base(next_kt < s_end ? next_kt : kt, p);
        if (lane_loads) {
            ulong off = ulong(flash_tile_slot(next_base, p)) * kv_stride + lane_off;
            k_reg = *reinterpret_cast<device const uint4 *>(k_cache + off);
            v_reg = *reinterpret_cast<device const uint4 *>(v_cache + off);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 score = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
            if (dt < dim_tiles) {
                simdgroup_bfloat8x8 k_mat;
                simdgroup_load(
                    k_mat,
                    reinterpret_cast<threadgroup const bfloat *>(k_stage) + dt * 8u,
                    FLASH_STAGE_STRIDE,
                    ulong2(0, 0),
                    true
                );
                simdgroup_multiply_accumulate(score, q_tiles[dt], k_mat, score);
            }
        }
        threadgroup float *part = smem + buf * (FLASH_WARPS * 64u);
        simdgroup_store(score, part + simd_id * 64u, 8u);

        uint2 tile_range = uint2(kt, s_end);
        uint k_pos0 = flash_key_pos(base + c0, tile_range, query, token_positions, p);
        uint k_pos1 = flash_key_pos(base + c0 + 1u, tile_range, query, token_positions, p);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float2 *mine = reinterpret_cast<threadgroup float2 *>(
            part + simd_id * 64u + row_i * 8u + c0
        );
        float2 raw = *mine;
        raw.x = raw.x * scale
            + flash_rel_part(k_pos0, query.q_pos, r_part, rel_slice, rel_proj_t, p);
        raw.y = raw.y * scale
            + flash_rel_part(k_pos1, query.q_pos, r_part, rel_slice, rel_proj_t, p);
        *mine = raw;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 total = float2(0.0f);
        for (uint w = 0u; w < FLASH_WARPS; ++w) {
            total += *reinterpret_cast<threadgroup const float2 *>(
                part + w * 64u + row_i * 8u + c0
            );
        }
        float s0 = k_pos0 == FLASH_MASKED ? -INFINITY : total.x;
        float s1 = k_pos1 == FLASH_MASKED ? -INFINITY : total.y;
        float tile_max = max(s0, s1);
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1u));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2u));
        float m_new = max(m_run, tile_max);
        float alpha = m_new == m_run ? 1.0f : exp(m_run - m_new);
        float p0 = k_pos0 == FLASH_MASKED ? 0.0f : exp(s0 - m_new);
        float p1 = k_pos1 == FLASH_MASKED ? 0.0f : exp(s1 - m_new);
        float p_sum = p0 + p1;
        p_sum += simd_shuffle_xor(p_sum, 1u);
        p_sum += simd_shuffle_xor(p_sum, 2u);
        l_run = l_run * alpha + p_sum;
        m_run = m_new;

        if (simd_any(alpha != 1.0f)) {
            scratch[row_i * 8u + c0] = c0 == row_i ? alpha : 0.0f;
            scratch[row_i * 8u + c0 + 1u] = c0 + 1u == row_i ? alpha : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 diag;
            simdgroup_load(diag, scratch, 8u);
            for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
                if (dt < dim_tiles) {
                    simdgroup_multiply(acc[dt], diag, acc[dt]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        scratch[row_i * 8u + c0] = p0;
        scratch[row_i * 8u + c0 + 1u] = p1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 probs;
        simdgroup_load(probs, scratch, 8u);
        for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
            if (dt < dim_tiles) {
                simdgroup_bfloat8x8 v_mat;
                simdgroup_load(
                    v_mat,
                    reinterpret_cast<threadgroup const bfloat *>(v_stage) + dt * 8u,
                    FLASH_STAGE_STRIDE
                );
                simdgroup_float8x8 v_f32;
                v_f32.thread_elements()[0] = float(v_mat.thread_elements()[0]);
                v_f32.thread_elements()[1] = float(v_mat.thread_elements()[1]);
                simdgroup_multiply_accumulate(acc[dt], probs, v_f32, acc[dt]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        base = next_base;
        buf ^= 1u;
    }

    if (p.num_splits == 1u) {
        float sink = query.valid ? bf16_to_f32(sinks[head_row]) : 0.0f;
        float m_max = (l_run > 0.0f) ? max(sink, m_run) : sink;
        float w_s = (l_run > 0.0f) ? exp(m_run - m_max) : 0.0f;
        float inv_l = 1.0f / (exp(sink - m_max) + l_run * w_s);
        ulong q_off = head_row * ulong(p.head_dim);
        for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
            if (dt < dim_tiles) {
                simdgroup_store(acc[dt], scratch, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (query.valid) {
                    float2 vals = *reinterpret_cast<threadgroup const float2 *>(
                        scratch + row_i * 8u + c0
                    );
                    uint col0 = dim_base + dt * 8u + c0;
                    float ox = bf16_to_f32(f32_to_bf16((vals.x * w_s) * inv_l));
                    float oy = bf16_to_f32(f32_to_bf16((vals.y * w_s) * inv_l));
                    if (p.apply_gate != 0u) {
                        ox *= 1.0f / (1.0f + exp(-bf16_to_f32(gate_buf[q_off + col0])));
                        oy *= 1.0f / (1.0f + exp(-bf16_to_f32(gate_buf[q_off + col0 + 1u])));
                    }
                    out_bf16[q_off + col0] = f32_to_bf16(ox);
                    out_bf16[q_off + col0 + 1u] = f32_to_bf16(oy);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    if (simd_id == 0u && (lane & 3u) == 0u && query.valid) {
        partial_out[dst] = m_run;
        partial_out[dst + 1u] = l_run;
    }
    for (uint dt = 0u; dt < FLASH_MAX_DIM_TILES; ++dt) {
        if (dt < dim_tiles) {
            simdgroup_store(acc[dt], scratch, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (query.valid) {
                float2 vals = *reinterpret_cast<threadgroup const float2 *>(
                    scratch + row_i * 8u + c0
                );
                ulong out_idx = dst + 2u + ulong(dim_base + dt * 8u + c0);
                partial_out[out_idx] = vals.x;
                partial_out[out_idx + 1u] = vals.y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

constant uint FLASH_MERGE_UNROLL = 4u;

// Modular `(32 - first_split % 32 + lane) % 32` assignment keeps each split on the same SIMD lane
// regardless of `first_split`; attention sink enters once here as a zero-value key.
kernel void flash_attn_relbias_sink_merge(
    device const float *partial_out [[buffer(0)]],
    device const ushort *sinks [[buffer(1)]],
    device const ushort *gate_buf [[buffer(2)]],
    device const uint *token_positions [[buffer(3)]],
    device ushort *out_bf16 [[buffer(4)]],
    constant FlashAttnSplitParams &p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint h = tg_pos.y;
    if (mi >= p.m || h >= p.n_heads) {
        return;
    }
    uint elems = p.head_dim / 32u;
    ulong stride = ulong(p.head_dim + 2u);
    ulong head_row = ulong(mi) * ulong(p.n_heads) + ulong(h);
    device const float *splits = partial_out + head_row * ulong(p.num_splits) * stride;
    float sink = bf16_to_f32(sinks[head_row]);
    uint first_split = flash_key_span(lane, token_positions, p).x / p.split_keys;
    uint lane_split = (32u - first_split % 32u + lane) % 32u;

    float m_lane = -INFINITY;
    for (uint s = lane_split; s < p.num_splits; s += 32u) {
        if (splits[ulong(s) * stride + 1u] > 0.0f) {
            m_lane = max(m_lane, splits[ulong(s) * stride]);
        }
    }
    float m_max = max(sink, simd_max(m_lane));

    float l_lane = 0.0f;
    for (uint s = lane_split; s < p.num_splits; s += 32u) {
        float ls = splits[ulong(s) * stride + 1u];
        if (ls > 0.0f) {
            l_lane += ls * exp(splits[ulong(s) * stride] - m_max);
        }
    }
    float l_sum = exp(sink - m_max) + simd_sum(l_lane);

    float av[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s_base = 0u; s_base < p.num_splits; s_base += FLASH_MERGE_UNROLL) {
        bool live[FLASH_MERGE_UNROLL];
        float weight[FLASH_MERGE_UNROLL];
        float vals[FLASH_MERGE_UNROLL][4];
        for (uint u = 0u; u < FLASH_MERGE_UNROLL; ++u) {
            uint s = s_base + u;
            device const float *split = splits + ulong(min(s, p.num_splits - 1u)) * stride;
            live[u] = s < p.num_splits && split[1] > 0.0f;
            weight[u] = live[u] ? exp(split[0] - m_max) : 0.0f;
            for (uint e = 0u; e < 4u; ++e) {
                vals[u][e] = (live[u] && e < elems) ? split[2u + lane * elems + e] : 0.0f;
            }
        }
        for (uint u = 0u; u < FLASH_MERGE_UNROLL; ++u) {
            if (live[u]) {
                for (uint e = 0u; e < 4u; ++e) {
                    av[e] += vals[u][e] * weight[u];
                }
            }
        }
    }

    float inv_l = 1.0f / l_sum;
    ulong q_off = head_row * ulong(p.head_dim);
    for (uint e = 0u; e < 4u; ++e) {
        if (e < elems) {
            float o = bf16_to_f32(f32_to_bf16(av[e] * inv_l));
            if (p.apply_gate != 0u) {
                float g = 1.0f / (1.0f + exp(-bf16_to_f32(gate_buf[q_off + lane * elems + e])));
                o *= g;
            }
            out_bf16[q_off + lane * elems + e] = f32_to_bf16(o);
        }
    }
}

struct RouterParams {
    uint m;
    uint hidden_size;
    uint num_experts;
    uint top_k;
    float route_scale;
    uint w13_tgs;
    uint down_tgs;
    uint hot_min_tokens;
};

kernel void moe_router_logits(
    device const ushort *x_bf16 [[buffer(0)]],
    device const float *gate_w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out_scores [[buffer(3)]],
    device float *out_biased [[buffer(4)]],
    constant RouterParams &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint e = tg_id * 2u + simd_id;
    if (e >= p.num_experts) {
        return;
    }
    uint d4 = p.hidden_size >> 2u;
    ulong d4l = ulong(d4);
    device const float4 *gw4 = reinterpret_cast<device const float4 *>(
        gate_w + ulong(e) * ulong(p.hidden_size)
    );
    float b_val = bias[e];

    for (uint m_base = 0u; m_base < p.m; m_base += 8u) {
        uint m_cnt = min(8u, p.m - m_base);
        device const uint2 *x2 = reinterpret_cast<device const uint2 *>(
            x_bf16 + ulong(m_base) * ulong(p.hidden_size)
        );
        if (m_cnt == 1u) {
            float a0 = 0.0f;
            for (uint idx = lane; idx < d4; idx += 32u) {
                a0 += dot(float4(as_type<bfloat4>(x2[idx])), gw4[idx]);
            }
            float logit = simd_sum(a0);
            if (lane == 0u) {
                float sc = 1.0f / (1.0f + precise::exp(-logit));
                ulong dst = ulong(m_base) * ulong(p.num_experts) + e;
                out_scores[dst] = sc;
                out_biased[dst] = sc + b_val;
            }
        } else if (m_cnt <= 4u) {
            ulong r1 = ulong(min(1u, m_cnt - 1u)) * d4l;
            ulong r2 = ulong(min(2u, m_cnt - 1u)) * d4l;
            ulong r3 = ulong(min(3u, m_cnt - 1u)) * d4l;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint idx = lane; idx < d4; idx += 32u) {
                float4 gw = gw4[idx];
                a0 += dot(float4(as_type<bfloat4>(x2[idx])), gw);
                a1 += dot(float4(as_type<bfloat4>(x2[r1 + idx])), gw);
                a2 += dot(float4(as_type<bfloat4>(x2[r2 + idx])), gw);
                a3 += dot(float4(as_type<bfloat4>(x2[r3 + idx])), gw);
            }
            float vals[4] = {a0, a1, a2, a3};
            for (uint ci = 0u; ci < m_cnt; ++ci) {
                float logit = simd_sum(vals[ci]);
                if (lane == 0u) {
                    float sc = 1.0f / (1.0f + precise::exp(-logit));
                    ulong dst = ulong(m_base + ci) * ulong(p.num_experts) + e;
                    out_scores[dst] = sc;
                    out_biased[dst] = sc + b_val;
                }
            }
        } else {
            ulong r1 = ulong(min(1u, m_cnt - 1u)) * d4l;
            ulong r2 = ulong(min(2u, m_cnt - 1u)) * d4l;
            ulong r3 = ulong(min(3u, m_cnt - 1u)) * d4l;
            ulong r4 = ulong(min(4u, m_cnt - 1u)) * d4l;
            ulong r5 = ulong(min(5u, m_cnt - 1u)) * d4l;
            ulong r6 = ulong(min(6u, m_cnt - 1u)) * d4l;
            ulong r7 = ulong(min(7u, m_cnt - 1u)) * d4l;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint idx = lane; idx < d4; idx += 32u) {
                float4 gw = gw4[idx];
                a0 += dot(float4(as_type<bfloat4>(x2[idx])), gw);
                a1 += dot(float4(as_type<bfloat4>(x2[r1 + idx])), gw);
                a2 += dot(float4(as_type<bfloat4>(x2[r2 + idx])), gw);
                a3 += dot(float4(as_type<bfloat4>(x2[r3 + idx])), gw);
                a4 += dot(float4(as_type<bfloat4>(x2[r4 + idx])), gw);
                a5 += dot(float4(as_type<bfloat4>(x2[r5 + idx])), gw);
                a6 += dot(float4(as_type<bfloat4>(x2[r6 + idx])), gw);
                a7 += dot(float4(as_type<bfloat4>(x2[r7 + idx])), gw);
            }
            float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (uint ci = 0u; ci < m_cnt; ++ci) {
                float logit = simd_sum(vals[ci]);
                if (lane == 0u) {
                    float sc = 1.0f / (1.0f + precise::exp(-logit));
                    ulong dst = ulong(m_base + ci) * ulong(p.num_experts) + e;
                    out_scores[dst] = sc;
                    out_biased[dst] = sc + b_val;
                }
            }
        }
    }
}

kernel void moe_router_topk_csr(
    device const float *scores [[buffer(0)]],
    device const float *biased [[buffer(1)]],
    device uint *out_indices [[buffer(2)]],
    device float *out_weights [[buffer(3)]],
    device uint *active_experts [[buffer(4)]],
    device uint *expert_offsets [[buffer(5)]],
    device uint *sorted_tokens [[buffer(6)]],
    device uint *sorted_routes [[buffer(7)]],
    device uint *indirect_args [[buffer(8)]],
    device uint *hot_active_experts [[buffer(9)]],
    device uint *hot_expert_offsets [[buffer(10)]],
    constant RouterParams &p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float biased_s[8][256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint write_cur[256];
    threadgroup uint routes_cache[512];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint mi = simd_id; mi < p.m; mi += 8u) {
        ulong row_base = ulong(mi) * ulong(p.num_experts);
        for (uint e = lane; e < p.num_experts; e += 32u) {
            biased_s[simd_id][e] = biased[row_base + e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint picked[16];
        float picked_sc[16];
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float local_v = -INFINITY;
            uint local_e = 0xFFFFFFFFu;
            for (uint e = lane; e < p.num_experts; e += 32u) {
                float val = biased_s[simd_id][e];
                if (val > local_v) {
                    local_v = val;
                    local_e = e;
                }
            }
            float max_v = simd_max(local_v);
            uint win_e = simd_min((local_v == max_v) ? local_e : 0xFFFFFFFFu);
            picked[k] = win_e;
            float sc = scores[row_base + win_e];
            picked_sc[k] = sc;
            sum_w += sc;
            if (lane == 0u) {
                biased_s[simd_id][win_e] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float inv_sum = p.route_scale / (sum_w + 1e-20f);
            for (uint k = 0u; k < p.top_k; ++k) {
                uint r_idx = mi * p.top_k + k;
                uint exp_id = picked[k];
                out_indices[r_idx] = exp_id;
                out_weights[r_idx] = picked_sc[k] * inv_sum;
                if (r_idx < 512u) {
                    routes_cache[r_idx] = exp_id;
                }
                atomic_fetch_add_explicit(&counts[exp_id], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_cnt = (tid < p.num_experts)
        ? atomic_load_explicit(&counts[tid], memory_order_relaxed)
        : 0u;
    bool is_hot = my_cnt >= p.hot_min_tokens;
    bool is_cold = my_cnt > 0u && !is_hot;
    uint cold_cnt = is_cold ? my_cnt : 0u;
    uint hot_cnt = is_hot ? my_cnt : 0u;
    uint cold_act = is_cold ? 1u : 0u;
    uint hot_act = is_hot ? 1u : 0u;

    uint w_cold_off = simd_prefix_exclusive_sum(cold_cnt);
    uint w_cold_act = simd_prefix_exclusive_sum(cold_act);
    uint w_hot_off = simd_prefix_exclusive_sum(hot_cnt);
    uint w_hot_act = simd_prefix_exclusive_sum(hot_act);
    uint s_cold_off = simd_sum(cold_cnt);
    uint s_cold_act = simd_sum(cold_act);
    uint s_hot_off = simd_sum(hot_cnt);
    uint s_hot_act = simd_sum(hot_act);

    threadgroup uint base_cold_off[8];
    threadgroup uint base_cold_act[8];
    threadgroup uint base_hot_off[8];
    threadgroup uint base_hot_act[8];
    if (lane == 0u) {
        base_cold_off[simd_id] = s_cold_off;
        base_cold_act[simd_id] = s_cold_act;
        base_hot_off[simd_id] = s_hot_off;
        base_hot_act[simd_id] = s_hot_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run_co = 0u, run_ca = 0u, run_ho = 0u, run_ha = 0u;
        for (uint w = 0u; w < 8u; ++w) {
            uint tco = base_cold_off[w];
            uint tca = base_cold_act[w];
            uint tho = base_hot_off[w];
            uint tha = base_hot_act[w];
            base_cold_off[w] = run_co;
            base_cold_act[w] = run_ca;
            base_hot_off[w] = run_ho;
            base_hot_act[w] = run_ha;
            run_co += tco;
            run_ca += tca;
            run_ho += tho;
            run_ha += tha;
        }
        for (uint w = 0u; w < 8u; ++w) {
            base_hot_off[w] += run_co;
        }
        expert_offsets[run_ca] = run_co;
        hot_expert_offsets[run_ha] = run_co + run_ho;
        indirect_args[0] = p.w13_tgs * 2u;
        indirect_args[1] = run_ca;
        indirect_args[2] = 1u;
        indirect_args[3] = p.down_tgs * 2u;
        indirect_args[4] = run_ca;
        indirect_args[5] = 1u;
        indirect_args[6] = p.w13_tgs;
        indirect_args[7] = run_ha;
        indirect_args[8] = 1u;
        indirect_args[9] = p.down_tgs;
        indirect_args[10] = run_ha;
        indirect_args[11] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_cold) {
        uint off = base_cold_off[simd_id] + w_cold_off;
        uint act_idx = base_cold_act[simd_id] + w_cold_act;
        active_experts[act_idx] = tid;
        expert_offsets[act_idx] = off;
        atomic_store_explicit(&write_cur[tid], off, memory_order_relaxed);
    } else if (is_hot) {
        uint off = base_hot_off[simd_id] + w_hot_off;
        uint act_idx = base_hot_act[simd_id] + w_hot_act;
        hot_active_experts[act_idx] = tid;
        hot_expert_offsets[act_idx] = off;
        atomic_store_explicit(&write_cur[tid], off, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_routes = p.m * p.top_k;
    for (uint r = tid; r < total_routes; r += 256u) {
        uint exp_id = (r < 512u) ? routes_cache[r] : out_indices[r];
        uint slot = atomic_fetch_add_explicit(&write_cur[exp_id], 1u, memory_order_relaxed);
        sorted_tokens[slot] = r / p.top_k;
        sorted_routes[slot] = r;
    }
}

struct GroupedMoeParams {
    uint num_active_experts;
    uint hidden_size;
    uint intermediate_size;
    uint use_indirect_count;
    float gate_cap;
    float up_cap;
};

inline void unpack_nvfp4_to_bf16_tile(
    uint lo_w,
    uint hi_w,
    half sc,
    threadgroup bfloat *dst
) {
    half4 v0, v1, v2, v3;
    unpack_nvfp4x8(lo_w, v0, v1);
    unpack_nvfp4x8(hi_w, v2, v3);
    threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
    dst4[0] = bfloat4(v0 * sc);
    dst4[1] = bfloat4(v1 * sc);
    dst4[2] = bfloat4(v2 * sc);
    dst4[3] = bfloat4(v3 * sc);
}

inline void unpack_mxfp8_to_bf16_tile(
    uint lo_w,
    uint hi_w,
    float sc,
    threadgroup bfloat *dst
) {
    threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
    dst4[0] = bfloat4(float4(unpack_fp8_e4m3x4(lo_w)) * sc);
    dst4[1] = bfloat4(float4(unpack_fp8_e4m3x4(hi_w)) * sc);
}

inline void store_nvfp4_swiglu_lane0(
    float gv,
    float uv,
    float outer_g,
    float outer_u,
    uint route_idx,
    uint out_row,
    uint k_lane,
    device ushort *act_out,
    constant GroupedMoeParams &p
) {
    gv += simd_shuffle_xor(gv, 1u);
    gv += simd_shuffle_xor(gv, 2u);
    gv += simd_shuffle_xor(gv, 4u);
    uv += simd_shuffle_xor(uv, 1u);
    uv += simd_shuffle_xor(uv, 2u);
    uv += simd_shuffle_xor(uv, 4u);
    if (k_lane == 0u) {
        float g_bf = bf16_to_f32(f32_to_bf16(gv * outer_g));
        float u_bf = bf16_to_f32(f32_to_bf16(uv * outer_u));
        act_out[ulong(route_idx) * ulong(p.intermediate_size) + out_row] =
            f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
    }
}

kernel void moe_nvfp4_w13_swiglu(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *w_gate_up [[buffer(1)]],
    device const uchar *s_gate_up [[buffer(2)]],
    device const float *gs_gate [[buffer(3)]],
    device const float *gs_up [[buffer(4)]],
    device const uint *active_experts [[buffer(5)]],
    device const uint *expert_offsets [[buffer(6)]],
    device const uint *sorted_tokens [[buffer(7)]],
    device const uint *sorted_routes [[buffer(8)]],
    device ushort *act_out [[buffer(9)]],
    constant GroupedMoeParams &p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint out_row = tg_pos.x * 8u + simd_id * 4u + sub_row;
    if ((p.use_indirect_count == 0u && active_idx >= p.num_active_experts)
        || out_row >= p.intermediate_size) {
        return;
    }

    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.hidden_size >> 4u;
    float outer_g = gs_gate[expert];
    float outer_u = gs_up[expert];

    ulong row_idx = ulong(expert) * ulong(p.intermediate_size) + ulong(out_row);
    device const uint4 *wgu4 = reinterpret_cast<device const uint4 *>(
        w_gate_up + row_idx * ulong(groups) * 16ul
    );
    device const ushort *sgu2 = reinterpret_cast<device const ushort *>(
        s_gate_up + row_idx * ulong(groups) * 2ul
    );
    ulong x_stride4 = ulong(p.hidden_size >> 3u);
    device const uint4 *x_base4 = reinterpret_cast<device const uint4 *>(x_bf16);

    uint count = r_end - r_start;
    if (count == 1u) {
        ulong x0_off = ulong(sorted_tokens[r_start]) * x_stride4;
        float gv = 0.0f;
        float uv = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint4 w_pack = wgu4[g];
            ushort s_pack = sgu2[g];
            float sc_g = fp8_e4m3_to_f32_nvfp4(uchar(s_pack & 0xFFu));
            float sc_u = fp8_e4m3_to_f32_nvfp4(uchar(s_pack >> 8u));
            half4 g0, g1, g2, g3, u0, u1, u2, u3;
            unpack_nvfp4x8_raw(w_pack.x, g0, g1);
            unpack_nvfp4x8_raw(w_pack.y, g2, g3);
            unpack_nvfp4x8_raw(w_pack.z, u0, u1);
            unpack_nvfp4x8_raw(w_pack.w, u2, u3);
            uint4 x_lo = x_base4[x0_off + g * 2u];
            uint4 x_hi = x_base4[x0_off + g * 2u + 1u];
            float4 x0 = float4(as_type<bfloat4>(x_lo.xy));
            float4 x1 = float4(as_type<bfloat4>(x_lo.zw));
            float4 x2 = float4(as_type<bfloat4>(x_hi.xy));
            float4 x3 = float4(as_type<bfloat4>(x_hi.zw));
            gv += (dot(x0, float4(g0)) + dot(x1, float4(g1))) * sc_g;
            uv += (dot(x0, float4(u0)) + dot(x1, float4(u1))) * sc_u;
            gv += (dot(x2, float4(g2)) + dot(x3, float4(g3))) * sc_g;
            uv += (dot(x2, float4(u2)) + dot(x3, float4(u3))) * sc_u;
        }
        store_nvfp4_swiglu_lane0(
            gv, uv, outer_g, outer_u, sorted_routes[r_start], out_row, k_lane, act_out, p
        );
        return;
    }

    if (count == 2u) {
        ulong x0_off = ulong(sorted_tokens[r_start]) * x_stride4;
        ulong x1_off = ulong(sorted_tokens[r_start + 1u]) * x_stride4;
        float gv0 = 0.0f, gv1 = 0.0f, uv0 = 0.0f, uv1 = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint4 w_pack = wgu4[g];
            ushort s_pack = sgu2[g];
            float sc_g = fp8_e4m3_to_f32_nvfp4(uchar(s_pack & 0xFFu));
            float sc_u = fp8_e4m3_to_f32_nvfp4(uchar(s_pack >> 8u));
            half4 g0, g1, u0, u1;
            unpack_nvfp4x8_raw(w_pack.x, g0, g1);
            unpack_nvfp4x8_raw(w_pack.z, u0, u1);
            uint4 a_lo = x_base4[x0_off + g * 2u];
            uint4 b_lo = x_base4[x1_off + g * 2u];
            float4 ax0 = float4(as_type<bfloat4>(a_lo.xy));
            float4 ax1 = float4(as_type<bfloat4>(a_lo.zw));
            float4 bx0 = float4(as_type<bfloat4>(b_lo.xy));
            float4 bx1 = float4(as_type<bfloat4>(b_lo.zw));
            gv0 += (dot(ax0, float4(g0)) + dot(ax1, float4(g1))) * sc_g;
            uv0 += (dot(ax0, float4(u0)) + dot(ax1, float4(u1))) * sc_u;
            gv1 += (dot(bx0, float4(g0)) + dot(bx1, float4(g1))) * sc_g;
            uv1 += (dot(bx0, float4(u0)) + dot(bx1, float4(u1))) * sc_u;

            unpack_nvfp4x8_raw(w_pack.y, g0, g1);
            unpack_nvfp4x8_raw(w_pack.w, u0, u1);
            uint4 a_hi = x_base4[x0_off + g * 2u + 1u];
            uint4 b_hi = x_base4[x1_off + g * 2u + 1u];
            ax0 = float4(as_type<bfloat4>(a_hi.xy));
            ax1 = float4(as_type<bfloat4>(a_hi.zw));
            bx0 = float4(as_type<bfloat4>(b_hi.xy));
            bx1 = float4(as_type<bfloat4>(b_hi.zw));
            gv0 += (dot(ax0, float4(g0)) + dot(ax1, float4(g1))) * sc_g;
            uv0 += (dot(ax0, float4(u0)) + dot(ax1, float4(u1))) * sc_u;
            gv1 += (dot(bx0, float4(g0)) + dot(bx1, float4(g1))) * sc_g;
            uv1 += (dot(bx0, float4(u0)) + dot(bx1, float4(u1))) * sc_u;
        }
        store_nvfp4_swiglu_lane0(
            gv0, uv0, outer_g, outer_u, sorted_routes[r_start], out_row, k_lane, act_out, p
        );
        store_nvfp4_swiglu_lane0(
            gv1, uv1, outer_g, outer_u, sorted_routes[r_start + 1u], out_row, k_lane, act_out, p
        );
        return;
    }

    if (count >= 5u && count <= 8u) {
        uint x_s = uint(x_stride4);
        uint o0 = sorted_tokens[r_start] * x_s;
        uint o1 = sorted_tokens[r_start + 1u] * x_s;
        uint o2 = sorted_tokens[r_start + 2u] * x_s;
        uint o3 = sorted_tokens[r_start + 3u] * x_s;
        uint o4 = sorted_tokens[r_start + 4u] * x_s;
        uint o5 = sorted_tokens[r_start + min(5u, count - 1u)] * x_s;
        uint o6 = sorted_tokens[r_start + min(6u, count - 1u)] * x_s;
        uint o7 = sorted_tokens[r_start + min(7u, count - 1u)] * x_s;
        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
        float gv4 = 0.0f, gv5 = 0.0f, gv6 = 0.0f, gv7 = 0.0f;
        float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
        float uv4 = 0.0f, uv5 = 0.0f, uv6 = 0.0f, uv7 = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint4 w_pack = wgu4[g];
            ushort s_pack = sgu2[g];
            float sc_g = fp8_e4m3_to_f32_nvfp4(uchar(s_pack & 0xFFu));
            float sc_u = fp8_e4m3_to_f32_nvfp4(uchar(s_pack >> 8u));
            half4 h0, h1, hu0, hu1;
            unpack_nvfp4x8_raw(w_pack.x, h0, h1);
            unpack_nvfp4x8_raw(w_pack.z, hu0, hu1);
            float4 g0 = float4(h0), g1 = float4(h1), u0 = float4(hu0), u1 = float4(hu1);
            uint gl = g * 2u;
            uint4 xp = x_base4[o0 + gl]; float4 x0 = float4(as_type<bfloat4>(xp.xy)), x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv0 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o1 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv1 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o2 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv2 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o3 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv3 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o4 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv4 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv4 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o5 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv5 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv5 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o6 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv6 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv6 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o7 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv7 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv7 += (dot(x0, u0) + dot(x1, u1)) * sc_u;

            unpack_nvfp4x8_raw(w_pack.y, h0, h1);
            unpack_nvfp4x8_raw(w_pack.w, hu0, hu1);
            g0 = float4(h0); g1 = float4(h1); u0 = float4(hu0); u1 = float4(hu1);
            uint gh = gl + 1u;
            xp = x_base4[o0 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv0 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o1 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv1 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o2 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv2 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o3 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv3 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o4 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv4 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv4 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o5 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv5 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv5 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o6 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv6 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv6 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o7 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv7 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv7 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
        }
        float g_arr[8] = {gv0, gv1, gv2, gv3, gv4, gv5, gv6, gv7};
        float u_arr[8] = {uv0, uv1, uv2, uv3, uv4, uv5, uv6, uv7};
        for (uint ci = 0u; ci < count; ++ci) {
            store_nvfp4_swiglu_lane0(
                g_arr[ci], u_arr[ci], outer_g, outer_u,
                sorted_routes[r_start + ci], out_row, k_lane, act_out, p
            );
        }
        return;
    }

    for (uint base = r_start; base < r_end; base += 4u) {
        uint chunk = min(4u, r_end - base);
        uint x_s = uint(x_stride4);
        uint o0 = sorted_tokens[base] * x_s;
        uint o1 = sorted_tokens[base + min(1u, chunk - 1u)] * x_s;
        uint o2 = sorted_tokens[base + min(2u, chunk - 1u)] * x_s;
        uint o3 = sorted_tokens[base + min(3u, chunk - 1u)] * x_s;
        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
        float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint4 w_pack = wgu4[g];
            ushort s_pack = sgu2[g];
            float sc_g = fp8_e4m3_to_f32_nvfp4(uchar(s_pack & 0xFFu));
            float sc_u = fp8_e4m3_to_f32_nvfp4(uchar(s_pack >> 8u));
            half4 h0, h1, hu0, hu1;
            unpack_nvfp4x8_raw(w_pack.x, h0, h1);
            unpack_nvfp4x8_raw(w_pack.z, hu0, hu1);
            float4 g0 = float4(h0), g1 = float4(h1), u0 = float4(hu0), u1 = float4(hu1);
            uint gl = g * 2u;
            uint4 xp = x_base4[o0 + gl]; float4 x0 = float4(as_type<bfloat4>(xp.xy)), x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv0 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o1 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv1 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o2 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv2 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o3 + gl]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv3 += (dot(x0, u0) + dot(x1, u1)) * sc_u;

            unpack_nvfp4x8_raw(w_pack.y, h0, h1);
            unpack_nvfp4x8_raw(w_pack.w, hu0, hu1);
            g0 = float4(h0); g1 = float4(h1); u0 = float4(hu0); u1 = float4(hu1);
            uint gh = gl + 1u;
            xp = x_base4[o0 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv0 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o1 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv1 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o2 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv2 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
            xp = x_base4[o3 + gh]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, g0) + dot(x1, g1)) * sc_g; uv3 += (dot(x0, u0) + dot(x1, u1)) * sc_u;
        }
        float g_arr[4] = {gv0, gv1, gv2, gv3};
        float u_arr[4] = {uv0, uv1, uv2, uv3};
        for (uint ci = 0u; ci < chunk; ++ci) {
            store_nvfp4_swiglu_lane0(
                g_arr[ci], u_arr[ci], outer_g, outer_u,
                sorted_routes[base + ci], out_row, k_lane, act_out, p
            );
        }
    }
}

kernel void moe_nvfp4_w13_tc(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *w_gate_up [[buffer(1)]],
    device const uchar *s_gate_up [[buffer(2)]],
    device const float *gs_gate [[buffer(3)]],
    device const float *gs_up [[buffer(4)]],
    device const uint *active_experts [[buffer(5)]],
    device const uint *expert_offsets [[buffer(6)]],
    device const uint *sorted_tokens [[buffer(7)]],
    device const uint *sorted_routes [[buffer(8)]],
    device ushort *act_out [[buffer(9)]],
    constant GroupedMoeParams &p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIDE = 68u;
    alignas(16) threadgroup uint smem_raw[3 * 16 * 34];
    threadgroup uint tok_ids[16];
    threadgroup uint route_ids[16];
    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(smem_raw);
    threadgroup bfloat *Bg = As + 16u * STRIDE;
    threadgroup bfloat *Bu = Bg + 16u * STRIDE;

    uint active_idx = tg_pos.y;
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.hidden_size >> 4u;
    float outer_g = gs_gate[expert];
    float outer_u = gs_up[expert];

    uint r_local = tid >> 2u;
    uint g_local = tid & 3u;
    uint row_id = tg_pos.x * 16u + r_local;
    bool valid_row = row_id < p.intermediate_size;
    ulong w_row_idx = ulong(expert) * ulong(p.intermediate_size)
        + ulong(min(row_id, p.intermediate_size - 1u));
    device const uint4 *wgu4_r = reinterpret_cast<device const uint4 *>(
        w_gate_up + w_row_idx * ulong(groups) * 16ul
    );
    device const ushort *sgu2_r = reinterpret_cast<device const ushort *>(
        s_gate_up + w_row_idx * ulong(groups) * 2ul
    );
    threadgroup const bfloat *b_base = (simd_id == 0u) ? Bg : Bu;

    for (uint base = r_start; base < r_end; base += 16u) {
        uint m_cnt = min(16u, r_end - base);
        bool has_a1 = m_cnt > 8u;
        if (tid < m_cnt) {
            tok_ids[tid] = sorted_tokens[base + tid];
            route_ids[tid] = sorted_routes[base + tid];
        }
        if (r_local >= m_cnt) {
            threadgroup bfloat4 *az = reinterpret_cast<threadgroup bfloat4 *>(
                As + r_local * STRIDE + g_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                az[q] = bfloat4(bfloat(0.0f));
            }
        }
        if (!valid_row) {
            threadgroup bfloat4 *gz = reinterpret_cast<threadgroup bfloat4 *>(
                Bg + r_local * STRIDE + g_local * 16u
            );
            threadgroup bfloat4 *uz = reinterpret_cast<threadgroup bfloat4 *>(
                Bu + r_local * STRIDE + g_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                gz[q] = bfloat4(bfloat(0.0f));
                uz[q] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uint4 *x_row = (r_local < m_cnt)
            ? reinterpret_cast<device const uint4 *>(
                x_bf16 + ulong(tok_ids[r_local]) * ulong(p.hidden_size)
            )
            : nullptr;

        for (uint g_base = 0u; g_base < groups; g_base += 4u) {
            uint g_col = g_base + g_local;
            if (r_local < m_cnt) {
                uint4 x_lo = x_row[g_col * 2u];
                uint4 x_hi = x_row[g_col * 2u + 1u];
                threadgroup bfloat4 *a_dst = reinterpret_cast<threadgroup bfloat4 *>(
                    As + r_local * STRIDE + g_local * 16u
                );
                a_dst[0] = as_type<bfloat4>(x_lo.xy);
                a_dst[1] = as_type<bfloat4>(x_lo.zw);
                a_dst[2] = as_type<bfloat4>(x_hi.xy);
                a_dst[3] = as_type<bfloat4>(x_hi.zw);
            }
            if (valid_row) {
                uint4 w_pack = wgu4_r[g_col];
                ushort s_pack = sgu2_r[g_col];
                half sc_g = half(fp8_e4m3_to_f32_fast(uchar(s_pack & 0xFFu)));
                half sc_u = half(fp8_e4m3_to_f32_fast(uchar(s_pack >> 8u)));
                unpack_nvfp4_to_bf16_tile(
                    w_pack.x, w_pack.y, sc_g, Bg + r_local * STRIDE + g_local * 16u
                );
                unpack_nvfp4_to_bf16_tile(
                    w_pack.z, w_pack.w, sc_u, Bu + r_local * STRIDE + g_local * 16u
                );
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 a0, b0, b1;
                simdgroup_load(a0, As + kk, STRIDE);
                simdgroup_load(b0, b_base + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, b_base + 8u * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                if (has_a1) {
                    simdgroup_bfloat8x8 a1;
                    simdgroup_load(a1, As + 8u * STRIDE + kk, STRIDE);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *Cg = reinterpret_cast<threadgroup float *>(smem_raw);
        threadgroup float *Cu = Cg + 256u;
        threadgroup float *c_dst = (simd_id == 0u) ? Cg : Cu;
        simdgroup_store(acc00, c_dst, 16u);
        simdgroup_store(acc01, c_dst + 8u, 16u);
        if (has_a1) {
            simdgroup_store(acc10, c_dst + 8u * 16u, 16u);
            simdgroup_store(acc11, c_dst + 8u * 16u + 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < m_cnt * 16u; i += 64u) {
            uint lm = i >> 4u;
            uint ln = i & 15u;
            uint out_c = tg_pos.x * 16u + ln;
            if (out_c < p.intermediate_size) {
                float g_bf = bf16_to_f32(f32_to_bf16(Cg[i] * outer_g));
                float u_bf = bf16_to_f32(f32_to_bf16(Cu[i] * outer_u));
                act_out[ulong(route_ids[lm]) * ulong(p.intermediate_size) + out_c] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
        }
        if (base + 16u < r_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void store_down_lane0(
    float dv,
    float outer_d,
    uint route_idx,
    uint out_row,
    uint k_lane,
    device ushort *route_out,
    constant GroupedMoeParams &p
) {
    dv += simd_shuffle_xor(dv, 1u);
    dv += simd_shuffle_xor(dv, 2u);
    dv += simd_shuffle_xor(dv, 4u);
    if (k_lane == 0u) {
        route_out[ulong(route_idx) * ulong(p.hidden_size) + out_row] = f32_to_bf16(dv * outer_d);
    }
}

kernel void moe_nvfp4_down(
    device const ushort *act_bf16 [[buffer(0)]],
    device const uchar *w_down [[buffer(1)]],
    device const uchar *s_down [[buffer(2)]],
    device const float *gs_down [[buffer(3)]],
    device const uint *active_experts [[buffer(4)]],
    device const uint *expert_offsets [[buffer(5)]],
    device const uint *sorted_routes [[buffer(6)]],
    device ushort *route_out [[buffer(7)]],
    constant GroupedMoeParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint out_row = tg_pos.x * 8u + simd_id * 4u + sub_row;
    if ((p.use_indirect_count == 0u && active_idx >= p.num_active_experts)
        || out_row >= p.hidden_size) {
        return;
    }

    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.intermediate_size >> 4u;
    float outer_d = gs_down[expert];

    ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(out_row);
    device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(
        w_down + row_idx * ulong(p.intermediate_size >> 1u)
    );
    device const uchar *sd = s_down + row_idx * ulong(groups);
    ulong a_stride4 = ulong(p.intermediate_size >> 3u);
    device const uint4 *a_base4 = reinterpret_cast<device const uint4 *>(act_bf16);

    uint count = r_end - r_start;
    if (count == 1u) {
        uint r0 = sorted_routes[r_start];
        ulong o0 = ulong(r0) * a_stride4;
        float dv = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint2 pd = wd2[g];
            float sc = fp8_e4m3_to_f32_nvfp4(sd[g]);
            half4 d0, d1, d2, d3;
            unpack_nvfp4x8_raw(pd.x, d0, d1);
            unpack_nvfp4x8_raw(pd.y, d2, d3);
            dv += dot8_bf16_half(a_base4[o0 + g * 2u], d0, d1) * sc;
            dv += dot8_bf16_half(a_base4[o0 + g * 2u + 1u], d2, d3) * sc;
        }
        store_down_lane0(dv, outer_d, r0, out_row, k_lane, route_out, p);
        return;
    }

    if (count == 2u) {
        uint r0 = sorted_routes[r_start];
        uint r1 = sorted_routes[r_start + 1u];
        ulong o0 = ulong(r0) * a_stride4;
        ulong o1 = ulong(r1) * a_stride4;
        float d0_acc = 0.0f, d1_acc = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint2 pd = wd2[g];
            float sc = fp8_e4m3_to_f32_nvfp4(sd[g]);
            half4 w0, w1, w2, w3;
            unpack_nvfp4x8_raw(pd.x, w0, w1);
            unpack_nvfp4x8_raw(pd.y, w2, w3);
            uint gl = g * 2u;
            d0_acc += dot8_bf16_half(a_base4[o0 + gl], w0, w1) * sc;
            d0_acc += dot8_bf16_half(a_base4[o0 + gl + 1u], w2, w3) * sc;
            d1_acc += dot8_bf16_half(a_base4[o1 + gl], w0, w1) * sc;
            d1_acc += dot8_bf16_half(a_base4[o1 + gl + 1u], w2, w3) * sc;
        }
        store_down_lane0(d0_acc, outer_d, r0, out_row, k_lane, route_out, p);
        store_down_lane0(d1_acc, outer_d, r1, out_row, k_lane, route_out, p);
        return;
    }

    if (count >= 5u && count <= 8u) {
        uint a_s = uint(a_stride4);
        uint o0 = sorted_routes[r_start] * a_s;
        uint o1 = sorted_routes[r_start + 1u] * a_s;
        uint o2 = sorted_routes[r_start + 2u] * a_s;
        uint o3 = sorted_routes[r_start + 3u] * a_s;
        uint o4 = sorted_routes[r_start + 4u] * a_s;
        uint o5 = sorted_routes[r_start + min(5u, count - 1u)] * a_s;
        uint o6 = sorted_routes[r_start + min(6u, count - 1u)] * a_s;
        uint o7 = sorted_routes[r_start + min(7u, count - 1u)] * a_s;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
        float dv4 = 0.0f, dv5 = 0.0f, dv6 = 0.0f, dv7 = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint2 pd = wd2[g];
            float sc = fp8_e4m3_to_f32_nvfp4(sd[g]);
            half4 w0, w1;
            unpack_nvfp4x8_raw(pd.x, w0, w1);
            uint gl = g * 2u;
            dv0 += dot8_bf16_half(a_base4[o0 + gl], w0, w1) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + gl], w0, w1) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + gl], w0, w1) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + gl], w0, w1) * sc;
            dv4 += dot8_bf16_half(a_base4[o4 + gl], w0, w1) * sc;
            dv5 += dot8_bf16_half(a_base4[o5 + gl], w0, w1) * sc;
            dv6 += dot8_bf16_half(a_base4[o6 + gl], w0, w1) * sc;
            dv7 += dot8_bf16_half(a_base4[o7 + gl], w0, w1) * sc;

            unpack_nvfp4x8_raw(pd.y, w0, w1);
            uint gh = gl + 1u;
            dv0 += dot8_bf16_half(a_base4[o0 + gh], w0, w1) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + gh], w0, w1) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + gh], w0, w1) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + gh], w0, w1) * sc;
            dv4 += dot8_bf16_half(a_base4[o4 + gh], w0, w1) * sc;
            dv5 += dot8_bf16_half(a_base4[o5 + gh], w0, w1) * sc;
            dv6 += dot8_bf16_half(a_base4[o6 + gh], w0, w1) * sc;
            dv7 += dot8_bf16_half(a_base4[o7 + gh], w0, w1) * sc;
        }
        float d_arr[8] = {dv0, dv1, dv2, dv3, dv4, dv5, dv6, dv7};
        for (uint ci = 0u; ci < count; ++ci) {
            store_down_lane0(d_arr[ci], outer_d, sorted_routes[r_start + ci], out_row, k_lane, route_out, p);
        }
        return;
    }

    for (uint base = r_start; base < r_end; base += 4u) {
        uint chunk = min(4u, r_end - base);
        uint a_s = uint(a_stride4);
        uint o0 = sorted_routes[base] * a_s;
        uint o1 = sorted_routes[base + min(1u, chunk - 1u)] * a_s;
        uint o2 = sorted_routes[base + min(2u, chunk - 1u)] * a_s;
        uint o3 = sorted_routes[base + min(3u, chunk - 1u)] * a_s;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
        for (uint g = k_lane; g < groups; g += 8u) {
            uint2 pd = wd2[g];
            float sc = fp8_e4m3_to_f32_nvfp4(sd[g]);
            half4 w0, w1;
            unpack_nvfp4x8_raw(pd.x, w0, w1);
            uint gl = g * 2u;
            dv0 += dot8_bf16_half(a_base4[o0 + gl], w0, w1) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + gl], w0, w1) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + gl], w0, w1) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + gl], w0, w1) * sc;

            unpack_nvfp4x8_raw(pd.y, w0, w1);
            uint gh = gl + 1u;
            dv0 += dot8_bf16_half(a_base4[o0 + gh], w0, w1) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + gh], w0, w1) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + gh], w0, w1) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + gh], w0, w1) * sc;
        }
        float d_arr[4] = {dv0, dv1, dv2, dv3};
        for (uint ci = 0u; ci < chunk; ++ci) {
            store_down_lane0(d_arr[ci], outer_d, sorted_routes[base + ci], out_row, k_lane, route_out, p);
        }
    }
}

kernel void moe_nvfp4_down_tc(
    device const ushort *act_bf16 [[buffer(0)]],
    device const uchar *w_down [[buffer(1)]],
    device const uchar *s_down [[buffer(2)]],
    device const float *gs_down [[buffer(3)]],
    device const uint *active_experts [[buffer(4)]],
    device const uint *expert_offsets [[buffer(5)]],
    device const uint *sorted_routes [[buffer(6)]],
    device ushort *route_out [[buffer(7)]],
    constant GroupedMoeParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIDE = 68u;
    alignas(16) threadgroup uint smem_raw[2 * 16 * 34];
    threadgroup uint route_ids[16];
    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(smem_raw);
    threadgroup bfloat *Bd = As + 16u * STRIDE;

    uint active_idx = tg_pos.y;
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.intermediate_size >> 4u;
    float outer_d = gs_down[expert];

    uint r_local = tid >> 2u;
    uint g_local = tid & 3u;
    uint row_id = tg_pos.x * 16u + r_local;
    bool valid_row = row_id < p.hidden_size;
    ulong w_row_idx = ulong(expert) * ulong(p.hidden_size)
        + ulong(min(row_id, p.hidden_size - 1u));
    device const uint2 *wd2_r = reinterpret_cast<device const uint2 *>(
        w_down + w_row_idx * ulong(p.intermediate_size >> 1u)
    );
    device const uchar *sd_r = s_down + w_row_idx * ulong(groups);
    uint row_tile = simd_id * 8u;
    threadgroup const bfloat *b_src = Bd + row_tile * STRIDE;

    for (uint base = r_start; base < r_end; base += 16u) {
        uint m_cnt = min(16u, r_end - base);
        bool has_a1 = m_cnt > 8u;
        if (tid < m_cnt) {
            route_ids[tid] = sorted_routes[base + tid];
        }
        if (r_local >= m_cnt) {
            threadgroup bfloat4 *az = reinterpret_cast<threadgroup bfloat4 *>(
                As + r_local * STRIDE + g_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                az[q] = bfloat4(bfloat(0.0f));
            }
        }
        if (!valid_row) {
            threadgroup bfloat4 *bz = reinterpret_cast<threadgroup bfloat4 *>(
                Bd + r_local * STRIDE + g_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                bz[q] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uint4 *a_row = (r_local < m_cnt)
            ? reinterpret_cast<device const uint4 *>(
                act_bf16 + ulong(route_ids[r_local]) * ulong(p.intermediate_size)
            )
            : nullptr;

        for (uint g_base = 0u; g_base < groups; g_base += 4u) {
            uint g_col = g_base + g_local;
            if (r_local < m_cnt) {
                uint4 x_lo = a_row[g_col * 2u];
                uint4 x_hi = a_row[g_col * 2u + 1u];
                threadgroup bfloat4 *a_dst = reinterpret_cast<threadgroup bfloat4 *>(
                    As + r_local * STRIDE + g_local * 16u
                );
                a_dst[0] = as_type<bfloat4>(x_lo.xy);
                a_dst[1] = as_type<bfloat4>(x_lo.zw);
                a_dst[2] = as_type<bfloat4>(x_hi.xy);
                a_dst[3] = as_type<bfloat4>(x_hi.zw);
            }
            if (valid_row) {
                uint2 pd = wd2_r[g_col];
                half sc = half(fp8_e4m3_to_f32_fast(sd_r[g_col]));
                unpack_nvfp4_to_bf16_tile(
                    pd.x, pd.y, sc, Bd + r_local * STRIDE + g_local * 16u
                );
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 a0, b0;
                simdgroup_load(a0, As + kk, STRIDE);
                simdgroup_load(b0, b_src + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
                if (has_a1) {
                    simdgroup_bfloat8x8 a1;
                    simdgroup_load(a1, As + 8u * STRIDE + kk, STRIDE);
                    simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *C0 = reinterpret_cast<threadgroup float *>(smem_raw);
        simdgroup_store(acc0, C0 + row_tile, 16u);
        if (has_a1) {
            simdgroup_store(acc1, C0 + 8u * 16u + row_tile, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < m_cnt * 16u; i += 64u) {
            uint lm = i >> 4u;
            uint ln = i & 15u;
            uint out_c = tg_pos.x * 16u + ln;
            if (out_c < p.hidden_size) {
                route_out[ulong(route_ids[lm]) * ulong(p.hidden_size) + out_c] =
                    f32_to_bf16(C0[i] * outer_d);
            }
        }
        if (base + 16u < r_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_mxfp8_w13_swiglu(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *w_gate_up [[buffer(1)]],
    device const uchar *s_gate_up [[buffer(2)]],
    device const uint *active_experts [[buffer(3)]],
    device const uint *expert_offsets [[buffer(4)]],
    device const uint *sorted_tokens [[buffer(5)]],
    device const uint *sorted_routes [[buffer(6)]],
    device ushort *act_out [[buffer(7)]],
    constant GroupedMoeParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint out_row = tg_pos.x * 8u + simd_id * 4u + sub_row;
    if ((p.use_indirect_count == 0u && active_idx >= p.num_active_experts)
        || out_row >= p.intermediate_size) {
        return;
    }

    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint chunks8 = p.hidden_size >> 3u;
    uint groups32 = p.hidden_size >> 5u;

    ulong row_idx = ulong(expert) * ulong(p.intermediate_size) + ulong(out_row);
    device const uint4 *wgu4 = reinterpret_cast<device const uint4 *>(
        w_gate_up + row_idx * ulong(chunks8) * 16ul
    );
    device const ushort *sgu2 = reinterpret_cast<device const ushort *>(
        s_gate_up + row_idx * ulong(groups32) * 2ul
    );
    ulong x_stride4 = ulong(chunks8);
    device const uint4 *x_base4 = reinterpret_cast<device const uint4 *>(x_bf16);

    uint count = r_end - r_start;
    if (count == 1u) {
        ulong o0 = ulong(sorted_tokens[r_start]) * x_stride4;
        float gv = 0.0f;
        float uv = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint4 w_pack = wgu4[c];
            ushort s_pack = sgu2[c >> 2u];
            float sc_g = e8m0_to_f32(uchar(s_pack & 0xFFu));
            float sc_u = e8m0_to_f32(uchar(s_pack >> 8u));
            uint4 x_quad = x_base4[o0 + c];
            float4 x0 = float4(as_type<bfloat4>(x_quad.xy));
            float4 x1 = float4(as_type<bfloat4>(x_quad.zw));
            gv += (dot(x0, float4(unpack_fp8_e4m3x4(w_pack.x)))
                + dot(x1, float4(unpack_fp8_e4m3x4(w_pack.y)))) * sc_g;
            uv += (dot(x0, float4(unpack_fp8_e4m3x4(w_pack.z)))
                + dot(x1, float4(unpack_fp8_e4m3x4(w_pack.w)))) * sc_u;
        }
        store_nvfp4_swiglu_lane0(
            gv, uv, 1.0f, 1.0f, sorted_routes[r_start], out_row, k_lane, act_out, p
        );
        return;
    }

    if (count == 2u) {
        ulong o0 = ulong(sorted_tokens[r_start]) * x_stride4;
        ulong o1 = ulong(sorted_tokens[r_start + 1u]) * x_stride4;
        float gv0 = 0.0f, gv1 = 0.0f, uv0 = 0.0f, uv1 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint4 w_pack = wgu4[c];
            ushort s_pack = sgu2[c >> 2u];
            float sc_g = e8m0_to_f32(uchar(s_pack & 0xFFu));
            float sc_u = e8m0_to_f32(uchar(s_pack >> 8u));
            half4 g_lo = unpack_fp8_e4m3x4(w_pack.x);
            half4 g_hi = unpack_fp8_e4m3x4(w_pack.y);
            half4 u_lo = unpack_fp8_e4m3x4(w_pack.z);
            half4 u_hi = unpack_fp8_e4m3x4(w_pack.w);
            uint4 p0 = x_base4[o0 + c];
            uint4 p1 = x_base4[o1 + c];
            gv0 += (dot(float4(as_type<bfloat4>(p0.xy)), float4(g_lo))
                + dot(float4(as_type<bfloat4>(p0.zw)), float4(g_hi))) * sc_g;
            uv0 += (dot(float4(as_type<bfloat4>(p0.xy)), float4(u_lo))
                + dot(float4(as_type<bfloat4>(p0.zw)), float4(u_hi))) * sc_u;
            gv1 += (dot(float4(as_type<bfloat4>(p1.xy)), float4(g_lo))
                + dot(float4(as_type<bfloat4>(p1.zw)), float4(g_hi))) * sc_g;
            uv1 += (dot(float4(as_type<bfloat4>(p1.xy)), float4(u_lo))
                + dot(float4(as_type<bfloat4>(p1.zw)), float4(u_hi))) * sc_u;
        }
        store_nvfp4_swiglu_lane0(
            gv0, uv0, 1.0f, 1.0f, sorted_routes[r_start], out_row, k_lane, act_out, p
        );
        store_nvfp4_swiglu_lane0(
            gv1, uv1, 1.0f, 1.0f, sorted_routes[r_start + 1u], out_row, k_lane, act_out, p
        );
        return;
    }

    if (count >= 5u && count <= 8u) {
        uint x_s = uint(x_stride4);
        uint o0 = sorted_tokens[r_start] * x_s;
        uint o1 = sorted_tokens[r_start + 1u] * x_s;
        uint o2 = sorted_tokens[r_start + 2u] * x_s;
        uint o3 = sorted_tokens[r_start + 3u] * x_s;
        uint o4 = sorted_tokens[r_start + 4u] * x_s;
        uint o5 = sorted_tokens[r_start + min(5u, count - 1u)] * x_s;
        uint o6 = sorted_tokens[r_start + min(6u, count - 1u)] * x_s;
        uint o7 = sorted_tokens[r_start + min(7u, count - 1u)] * x_s;
        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
        float gv4 = 0.0f, gv5 = 0.0f, gv6 = 0.0f, gv7 = 0.0f;
        float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
        float uv4 = 0.0f, uv5 = 0.0f, uv6 = 0.0f, uv7 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint4 w_pack = wgu4[c];
            ushort s_pack = sgu2[c >> 2u];
            float sc_g = e8m0_to_f32(uchar(s_pack & 0xFFu));
            float sc_u = e8m0_to_f32(uchar(s_pack >> 8u));
            half4 g_lo = unpack_fp8_e4m3x4(w_pack.x);
            half4 g_hi = unpack_fp8_e4m3x4(w_pack.y);
            half4 u_lo = unpack_fp8_e4m3x4(w_pack.z);
            half4 u_hi = unpack_fp8_e4m3x4(w_pack.w);
            uint4 xp = x_base4[o0 + c];
            float4 x0 = float4(as_type<bfloat4>(xp.xy)), x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv0 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o1 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv1 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o2 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv2 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o3 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv3 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o4 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv4 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv4 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o5 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv5 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv5 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o6 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv6 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv6 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o7 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv7 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv7 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
        }
        float g_arr[8] = {gv0, gv1, gv2, gv3, gv4, gv5, gv6, gv7};
        float u_arr[8] = {uv0, uv1, uv2, uv3, uv4, uv5, uv6, uv7};
        for (uint ci = 0u; ci < count; ++ci) {
            store_nvfp4_swiglu_lane0(
                g_arr[ci], u_arr[ci], 1.0f, 1.0f,
                sorted_routes[r_start + ci], out_row, k_lane, act_out, p
            );
        }
        return;
    }

    for (uint base = r_start; base < r_end; base += 4u) {
        uint chunk = min(4u, r_end - base);
        uint x_s = uint(x_stride4);
        uint o0 = sorted_tokens[base] * x_s;
        uint o1 = sorted_tokens[base + min(1u, chunk - 1u)] * x_s;
        uint o2 = sorted_tokens[base + min(2u, chunk - 1u)] * x_s;
        uint o3 = sorted_tokens[base + min(3u, chunk - 1u)] * x_s;
        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
        float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint4 w_pack = wgu4[c];
            ushort s_pack = sgu2[c >> 2u];
            float sc_g = e8m0_to_f32(uchar(s_pack & 0xFFu));
            float sc_u = e8m0_to_f32(uchar(s_pack >> 8u));
            half4 g_lo = unpack_fp8_e4m3x4(w_pack.x);
            half4 g_hi = unpack_fp8_e4m3x4(w_pack.y);
            half4 u_lo = unpack_fp8_e4m3x4(w_pack.z);
            half4 u_hi = unpack_fp8_e4m3x4(w_pack.w);
            uint4 xp = x_base4[o0 + c];
            float4 x0 = float4(as_type<bfloat4>(xp.xy)), x1 = float4(as_type<bfloat4>(xp.zw));
            gv0 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv0 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o1 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv1 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv1 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o2 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv2 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv2 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
            xp = x_base4[o3 + c]; x0 = float4(as_type<bfloat4>(xp.xy)); x1 = float4(as_type<bfloat4>(xp.zw));
            gv3 += (dot(x0, float4(g_lo)) + dot(x1, float4(g_hi))) * sc_g;
            uv3 += (dot(x0, float4(u_lo)) + dot(x1, float4(u_hi))) * sc_u;
        }
        float g_arr[4] = {gv0, gv1, gv2, gv3};
        float u_arr[4] = {uv0, uv1, uv2, uv3};
        for (uint ci = 0u; ci < chunk; ++ci) {
            store_nvfp4_swiglu_lane0(
                g_arr[ci], u_arr[ci], 1.0f, 1.0f,
                sorted_routes[base + ci], out_row, k_lane, act_out, p
            );
        }
    }
}

kernel void moe_mxfp8_w13_tc(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *w_gate_up [[buffer(1)]],
    device const uchar *s_gate_up [[buffer(2)]],
    device const uint *active_experts [[buffer(3)]],
    device const uint *expert_offsets [[buffer(4)]],
    device const uint *sorted_tokens [[buffer(5)]],
    device const uint *sorted_routes [[buffer(6)]],
    device ushort *act_out [[buffer(7)]],
    constant GroupedMoeParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIDE = 68u;
    alignas(16) threadgroup uint smem_raw[3 * 16 * 34];
    threadgroup uint tok_ids[16];
    threadgroup uint route_ids[16];
    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(smem_raw);
    threadgroup bfloat *Bg = As + 16u * STRIDE;
    threadgroup bfloat *Bu = Bg + 16u * STRIDE;

    uint active_idx = tg_pos.y;
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint chunks8 = p.hidden_size >> 3u;
    uint groups32 = p.hidden_size >> 5u;

    uint r_local = tid >> 2u;
    uint q_local = tid & 3u;
    uint row_id = tg_pos.x * 16u + r_local;
    bool valid_row = row_id < p.intermediate_size;
    ulong w_row_idx = ulong(expert) * ulong(p.intermediate_size)
        + ulong(min(row_id, p.intermediate_size - 1u));
    device const uint4 *wgu4_r = reinterpret_cast<device const uint4 *>(
        w_gate_up + w_row_idx * ulong(chunks8) * 16ul
    );
    device const ushort *sgu2_r = reinterpret_cast<device const ushort *>(
        s_gate_up + w_row_idx * ulong(groups32) * 2ul
    );
    threadgroup const bfloat *b_base = (simd_id == 0u) ? Bg : Bu;

    for (uint base = r_start; base < r_end; base += 16u) {
        uint m_cnt = min(16u, r_end - base);
        bool has_a1 = m_cnt > 8u;
        if (tid < m_cnt) {
            tok_ids[tid] = sorted_tokens[base + tid];
            route_ids[tid] = sorted_routes[base + tid];
        }
        if (r_local >= m_cnt) {
            threadgroup bfloat4 *az = reinterpret_cast<threadgroup bfloat4 *>(
                As + r_local * STRIDE + q_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                az[q] = bfloat4(bfloat(0.0f));
            }
        }
        if (!valid_row) {
            threadgroup bfloat4 *gz = reinterpret_cast<threadgroup bfloat4 *>(
                Bg + r_local * STRIDE + q_local * 16u
            );
            threadgroup bfloat4 *uz = reinterpret_cast<threadgroup bfloat4 *>(
                Bu + r_local * STRIDE + q_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                gz[q] = bfloat4(bfloat(0.0f));
                uz[q] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uint4 *x_row = (r_local < m_cnt)
            ? reinterpret_cast<device const uint4 *>(
                x_bf16 + ulong(tok_ids[r_local]) * ulong(p.hidden_size)
            )
            : nullptr;

        for (uint c_base = 0u; c_base < chunks8; c_base += 8u) {
            uint c0 = c_base + q_local * 2u;
            if (r_local < m_cnt) {
                uint4 x_lo = x_row[c0];
                uint4 x_hi = x_row[c0 + 1u];
                threadgroup bfloat4 *a_dst = reinterpret_cast<threadgroup bfloat4 *>(
                    As + r_local * STRIDE + q_local * 16u
                );
                a_dst[0] = as_type<bfloat4>(x_lo.xy);
                a_dst[1] = as_type<bfloat4>(x_lo.zw);
                a_dst[2] = as_type<bfloat4>(x_hi.xy);
                a_dst[3] = as_type<bfloat4>(x_hi.zw);
            }
            if (valid_row) {
                ushort s_pack = sgu2_r[c0 >> 2u];
                float sc_g = e8m0_to_f32(uchar(s_pack & 0xFFu));
                float sc_u = e8m0_to_f32(uchar(s_pack >> 8u));
                uint4 w0 = wgu4_r[c0];
                uint4 w1 = wgu4_r[c0 + 1u];
                uint off = r_local * STRIDE + q_local * 16u;
                unpack_mxfp8_to_bf16_tile(w0.x, w0.y, sc_g, Bg + off);
                unpack_mxfp8_to_bf16_tile(w1.x, w1.y, sc_g, Bg + off + 8u);
                unpack_mxfp8_to_bf16_tile(w0.z, w0.w, sc_u, Bu + off);
                unpack_mxfp8_to_bf16_tile(w1.z, w1.w, sc_u, Bu + off + 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 a0, b0, b1;
                simdgroup_load(a0, As + kk, STRIDE);
                simdgroup_load(b0, b_base + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, b_base + 8u * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                if (has_a1) {
                    simdgroup_bfloat8x8 a1;
                    simdgroup_load(a1, As + 8u * STRIDE + kk, STRIDE);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *Cg = reinterpret_cast<threadgroup float *>(smem_raw);
        threadgroup float *Cu = Cg + 256u;
        threadgroup float *c_dst = (simd_id == 0u) ? Cg : Cu;
        simdgroup_store(acc00, c_dst, 16u);
        simdgroup_store(acc01, c_dst + 8u, 16u);
        if (has_a1) {
            simdgroup_store(acc10, c_dst + 8u * 16u, 16u);
            simdgroup_store(acc11, c_dst + 8u * 16u + 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < m_cnt * 16u; i += 64u) {
            uint lm = i >> 4u;
            uint ln = i & 15u;
            uint out_c = tg_pos.x * 16u + ln;
            if (out_c < p.intermediate_size) {
                float g_bf = bf16_to_f32(f32_to_bf16(Cg[i]));
                float u_bf = bf16_to_f32(f32_to_bf16(Cu[i]));
                act_out[ulong(route_ids[lm]) * ulong(p.intermediate_size) + out_c] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
        }
        if (base + 16u < r_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void moe_mxfp8_down(
    device const ushort *act_bf16 [[buffer(0)]],
    device const uchar *w_down [[buffer(1)]],
    device const uchar *s_down [[buffer(2)]],
    device const uint *active_experts [[buffer(3)]],
    device const uint *expert_offsets [[buffer(4)]],
    device const uint *sorted_routes [[buffer(5)]],
    device ushort *route_out [[buffer(6)]],
    constant GroupedMoeParams &p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint out_row = tg_pos.x * 8u + simd_id * 4u + sub_row;
    if ((p.use_indirect_count == 0u && active_idx >= p.num_active_experts)
        || out_row >= p.hidden_size) {
        return;
    }

    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint chunks8 = p.intermediate_size >> 3u;
    uint groups32 = p.intermediate_size >> 5u;

    ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(out_row);
    device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(
        w_down + row_idx * ulong(p.intermediate_size)
    );
    device const uchar *sd = s_down + row_idx * ulong(groups32);
    ulong a_stride4 = ulong(chunks8);
    device const uint4 *a_base4 = reinterpret_cast<device const uint4 *>(act_bf16);

    uint count = r_end - r_start;
    if (count == 1u) {
        uint r0 = sorted_routes[r_start];
        ulong o0 = ulong(r0) * a_stride4;
        float dv = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint2 pd = wd2[c];
            float sc = e8m0_to_f32(sd[c >> 2u]);
            dv += dot8_bf16_half(a_base4[o0 + c], unpack_fp8_e4m3x4(pd.x), unpack_fp8_e4m3x4(pd.y)) * sc;
        }
        store_down_lane0(dv, 1.0f, r0, out_row, k_lane, route_out, p);
        return;
    }

    if (count == 2u) {
        uint r0 = sorted_routes[r_start];
        uint r1 = sorted_routes[r_start + 1u];
        ulong o0 = ulong(r0) * a_stride4;
        ulong o1 = ulong(r1) * a_stride4;
        float dv0 = 0.0f, dv1 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint2 pd = wd2[c];
            float sc = e8m0_to_f32(sd[c >> 2u]);
            half4 d_lo = unpack_fp8_e4m3x4(pd.x);
            half4 d_hi = unpack_fp8_e4m3x4(pd.y);
            dv0 += dot8_bf16_half(a_base4[o0 + c], d_lo, d_hi) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + c], d_lo, d_hi) * sc;
        }
        store_down_lane0(dv0, 1.0f, r0, out_row, k_lane, route_out, p);
        store_down_lane0(dv1, 1.0f, r1, out_row, k_lane, route_out, p);
        return;
    }

    if (count >= 5u && count <= 8u) {
        uint a_s = uint(a_stride4);
        uint o0 = sorted_routes[r_start] * a_s;
        uint o1 = sorted_routes[r_start + 1u] * a_s;
        uint o2 = sorted_routes[r_start + 2u] * a_s;
        uint o3 = sorted_routes[r_start + 3u] * a_s;
        uint o4 = sorted_routes[r_start + 4u] * a_s;
        uint o5 = sorted_routes[r_start + min(5u, count - 1u)] * a_s;
        uint o6 = sorted_routes[r_start + min(6u, count - 1u)] * a_s;
        uint o7 = sorted_routes[r_start + min(7u, count - 1u)] * a_s;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
        float dv4 = 0.0f, dv5 = 0.0f, dv6 = 0.0f, dv7 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint2 pd = wd2[c];
            float sc = e8m0_to_f32(sd[c >> 2u]);
            half4 d_lo = unpack_fp8_e4m3x4(pd.x);
            half4 d_hi = unpack_fp8_e4m3x4(pd.y);
            dv0 += dot8_bf16_half(a_base4[o0 + c], d_lo, d_hi) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + c], d_lo, d_hi) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + c], d_lo, d_hi) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + c], d_lo, d_hi) * sc;
            dv4 += dot8_bf16_half(a_base4[o4 + c], d_lo, d_hi) * sc;
            dv5 += dot8_bf16_half(a_base4[o5 + c], d_lo, d_hi) * sc;
            dv6 += dot8_bf16_half(a_base4[o6 + c], d_lo, d_hi) * sc;
            dv7 += dot8_bf16_half(a_base4[o7 + c], d_lo, d_hi) * sc;
        }
        float d_arr[8] = {dv0, dv1, dv2, dv3, dv4, dv5, dv6, dv7};
        for (uint ci = 0u; ci < count; ++ci) {
            store_down_lane0(d_arr[ci], 1.0f, sorted_routes[r_start + ci], out_row, k_lane, route_out, p);
        }
        return;
    }

    for (uint base = r_start; base < r_end; base += 4u) {
        uint chunk = min(4u, r_end - base);
        uint a_s = uint(a_stride4);
        uint o0 = sorted_routes[base] * a_s;
        uint o1 = sorted_routes[base + min(1u, chunk - 1u)] * a_s;
        uint o2 = sorted_routes[base + min(2u, chunk - 1u)] * a_s;
        uint o3 = sorted_routes[base + min(3u, chunk - 1u)] * a_s;
        float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
        for (uint c = k_lane; c < chunks8; c += 8u) {
            uint2 pd = wd2[c];
            float sc = e8m0_to_f32(sd[c >> 2u]);
            half4 d_lo = unpack_fp8_e4m3x4(pd.x);
            half4 d_hi = unpack_fp8_e4m3x4(pd.y);
            dv0 += dot8_bf16_half(a_base4[o0 + c], d_lo, d_hi) * sc;
            dv1 += dot8_bf16_half(a_base4[o1 + c], d_lo, d_hi) * sc;
            dv2 += dot8_bf16_half(a_base4[o2 + c], d_lo, d_hi) * sc;
            dv3 += dot8_bf16_half(a_base4[o3 + c], d_lo, d_hi) * sc;
        }
        float d_arr[4] = {dv0, dv1, dv2, dv3};
        for (uint ci = 0u; ci < chunk; ++ci) {
            store_down_lane0(d_arr[ci], 1.0f, sorted_routes[base + ci], out_row, k_lane, route_out, p);
        }
    }
}

kernel void moe_mxfp8_down_tc(
    device const ushort *act_bf16 [[buffer(0)]],
    device const uchar *w_down [[buffer(1)]],
    device const uchar *s_down [[buffer(2)]],
    device const uint *active_experts [[buffer(3)]],
    device const uint *expert_offsets [[buffer(4)]],
    device const uint *sorted_routes [[buffer(5)]],
    device ushort *route_out [[buffer(6)]],
    constant GroupedMoeParams &p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint STRIDE = 68u;
    alignas(16) threadgroup uint smem_raw[2 * 16 * 34];
    threadgroup uint route_ids[16];
    threadgroup bfloat *As = reinterpret_cast<threadgroup bfloat *>(smem_raw);
    threadgroup bfloat *Bd = As + 16u * STRIDE;

    uint active_idx = tg_pos.y;
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint chunks8 = p.intermediate_size >> 3u;
    uint groups32 = p.intermediate_size >> 5u;

    uint r_local = tid >> 2u;
    uint q_local = tid & 3u;
    uint row_id = tg_pos.x * 16u + r_local;
    bool valid_row = row_id < p.hidden_size;
    ulong w_row_idx = ulong(expert) * ulong(p.hidden_size)
        + ulong(min(row_id, p.hidden_size - 1u));
    device const uint2 *wd2_r = reinterpret_cast<device const uint2 *>(
        w_down + w_row_idx * ulong(p.intermediate_size)
    );
    device const uchar *sd_r = s_down + w_row_idx * ulong(groups32);
    uint row_tile = simd_id * 8u;
    threadgroup const bfloat *b_src = Bd + row_tile * STRIDE;

    for (uint base = r_start; base < r_end; base += 16u) {
        uint m_cnt = min(16u, r_end - base);
        bool has_a1 = m_cnt > 8u;
        if (tid < m_cnt) {
            route_ids[tid] = sorted_routes[base + tid];
        }
        if (r_local >= m_cnt) {
            threadgroup bfloat4 *az = reinterpret_cast<threadgroup bfloat4 *>(
                As + r_local * STRIDE + q_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                az[q] = bfloat4(bfloat(0.0f));
            }
        }
        if (!valid_row) {
            threadgroup bfloat4 *bz = reinterpret_cast<threadgroup bfloat4 *>(
                Bd + r_local * STRIDE + q_local * 16u
            );
            for (uint q = 0u; q < 4u; ++q) {
                bz[q] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const uint4 *a_row = (r_local < m_cnt)
            ? reinterpret_cast<device const uint4 *>(
                act_bf16 + ulong(route_ids[r_local]) * ulong(p.intermediate_size)
            )
            : nullptr;

        for (uint c_base = 0u; c_base < chunks8; c_base += 8u) {
            uint c0 = c_base + q_local * 2u;
            if (r_local < m_cnt) {
                uint4 x_lo = a_row[c0];
                uint4 x_hi = a_row[c0 + 1u];
                threadgroup bfloat4 *a_dst = reinterpret_cast<threadgroup bfloat4 *>(
                    As + r_local * STRIDE + q_local * 16u
                );
                a_dst[0] = as_type<bfloat4>(x_lo.xy);
                a_dst[1] = as_type<bfloat4>(x_lo.zw);
                a_dst[2] = as_type<bfloat4>(x_hi.xy);
                a_dst[3] = as_type<bfloat4>(x_hi.zw);
            }
            if (valid_row) {
                float sc = e8m0_to_f32(sd_r[c0 >> 2u]);
                uint2 p0 = wd2_r[c0];
                uint2 p1 = wd2_r[c0 + 1u];
                uint off = r_local * STRIDE + q_local * 16u;
                unpack_mxfp8_to_bf16_tile(p0.x, p0.y, sc, Bd + off);
                unpack_mxfp8_to_bf16_tile(p1.x, p1.y, sc, Bd + off + 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_bfloat8x8 a0, b0;
                simdgroup_load(a0, As + kk, STRIDE);
                simdgroup_load(b0, b_src + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
                if (has_a1) {
                    simdgroup_bfloat8x8 a1;
                    simdgroup_load(a1, As + 8u * STRIDE + kk, STRIDE);
                    simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *C0 = reinterpret_cast<threadgroup float *>(smem_raw);
        simdgroup_store(acc0, C0 + row_tile, 16u);
        if (has_a1) {
            simdgroup_store(acc1, C0 + 8u * 16u + row_tile, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < m_cnt * 16u; i += 64u) {
            uint lm = i >> 4u;
            uint ln = i & 15u;
            uint out_c = tg_pos.x * 16u + ln;
            if (out_c < p.hidden_size) {
                route_out[ulong(route_ids[lm]) * ulong(p.hidden_size) + out_c] = f32_to_bf16(C0[i]);
            }
        }
        if (base + 16u < r_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct CombineRoutesParams {
    uint m;
    uint hidden_size;
    uint top_k;
};

kernel void moe_combine_routes(
    device const ushort *route_out [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    constant CombineRoutesParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d_base = gid.x * 4u;
    uint mi = gid.y;
    if (d_base >= p.hidden_size || mi >= p.m) {
        return;
    }
    if (d_base + 4u <= p.hidden_size) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            uint r_idx = mi * p.top_k + k;
            uint2 rp = *reinterpret_cast<device const uint2 *>(
                route_out + ulong(r_idx) * ulong(p.hidden_size) + d_base
            );
            acc += float4(as_type<bfloat4>(rp)) * weights[r_idx];
        }
        ulong dst = ulong(mi) * ulong(p.hidden_size) + d_base;
        out_bf16[dst + 0u] = f32_to_bf16(acc.x);
        out_bf16[dst + 1u] = f32_to_bf16(acc.y);
        out_bf16[dst + 2u] = f32_to_bf16(acc.z);
        out_bf16[dst + 3u] = f32_to_bf16(acc.w);
    } else {
        for (uint d = d_base; d < p.hidden_size; ++d) {
            float acc = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                uint r_idx = mi * p.top_k + k;
                ushort rv = route_out[ulong(r_idx) * ulong(p.hidden_size) + d];
                acc += bf16_to_f32(rv) * weights[r_idx];
            }
            out_bf16[ulong(mi) * ulong(p.hidden_size) + d] = f32_to_bf16(acc);
        }
    }
}

struct EmbedParams {
    uint m;
    uint hidden_size;
    float eps;
    uint write_f32;
};

kernel void fused_embed_rmsnorm(
    device const uint *token_ids [[buffer(0)]],
    device const ushort *embed_table [[buffer(1)]],
    device const ushort *norm_gamma [[buffer(2)]],
    device ushort *out_bf16 [[buffer(3)]],
    device float *out_f32 [[buffer(4)]],
    constant EmbedParams &p [[buffer(5)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.m) {
        return;
    }
    threadgroup float partial[8];
    threadgroup float inv_s;

    uint tok = token_ids[mi];
    device const ushort *row = embed_table + ulong(tok) * ulong(p.hidden_size);
    float sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = bf16_to_f32(row[d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        partial[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) total += partial[w];
        inv_s = rsqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = inv_s;
    ulong out_base = ulong(mi) * ulong(p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = bf16_to_f32(row[d]) * inv * bf16_to_f32(norm_gamma[d]);
        ushort b = f32_to_bf16(v);
        out_bf16[out_base + d] = b;
        if (p.write_f32 != 0u) {
            out_f32[out_base + d] = bf16_to_f32(b);
        }
    }
}

struct Q4GemvParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

kernel void q4_gemv_rows(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *q4_weights [[buffer(1)]],
    device const half *q4_scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *out_f32 [[buffer(4)]],
    constant Q4GemvParams &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= p.n) {
        return;
    }
    uint m_count = min(p.m, 8u);
    uint groups = p.k / 32u;
    device const uchar *qw_row = q4_weights + ulong(row) * ulong(p.k / 2u);
    device const half *qs_row = q4_scales + ulong(row) * ulong(groups);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = lane; g < groups; g += 32u) {
        float scale = float(qs_row[g]);
        uint base_k = g * 32u;
        device const uchar *gp = qw_row + g * 16u;
        for (uint mi = 0u; mi < m_count; ++mi) {
            device const ushort *xr = x_bf16 + ulong(mi) * ulong(p.k) + base_k;
            float gsum = 0.0f;
            for (uint b = 0u; b < 16u; ++b) {
                uchar packed = gp[b];
                float q0 = float(int(packed & 0xFu) - 8);
                float q1 = float(int(packed >> 4u) - 8);
                gsum += q0 * bf16_to_f32(xr[b * 2u]) + q1 * bf16_to_f32(xr[b * 2u + 1u]);
            }
            acc[mi] += gsum * scale;
        }
    }
    float b_val = p.has_bias != 0u ? bias[row] : 0.0f;
    for (uint mi = 0u; mi < m_count; ++mi) {
        float sum = simd_sum(acc[mi]) + b_val;
        if (lane == 0u) {
            out_f32[ulong(mi) * ulong(p.n) + ulong(row)] = sum;
        }
    }
}

struct CrossPassParams {
    uint m;
    uint hidden_size;
    uint bank_len;
    uint bank_pre_normed;
    float eps;
};

kernel void fused_cross_pass_messages(
    device const float *bank_in [[buffer(0)]],
    device const float *queries [[buffer(1)]],
    device float *out_msgs [[buffer(2)]],
    constant CrossPassParams &p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint qi = tg_pos.y;
    if (mi >= p.m || qi >= 4u) {
        return;
    }
    threadgroup float inv_norms[8];
    threadgroup float scores[8];
    threadgroup float partial_sq[8][8];
    threadgroup float partial_dot[8][8];

    float inv_sqrt_d = 1.0f / sqrt(float(p.hidden_size));
    device const float *q_ptr = queries + ulong(qi) * ulong(p.hidden_size);
    bool vec4 = (p.hidden_size & 3u) == 0u;
    uint d4_len = p.hidden_size >> 2u;

    for (uint s = 0u; s < p.bank_len; ++s) {
        device const float *src = bank_in + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
        if (p.bank_pre_normed != 0u) {
            float dot_val = 0.0f;
            if (vec4) {
                device const float4 *src4 = reinterpret_cast<device const float4 *>(src);
                device const float4 *q4 = reinterpret_cast<device const float4 *>(q_ptr);
                for (uint d = tid; d < d4_len; d += 256u) {
                    dot_val += dot(q4[d], src4[d]);
                }
            } else {
                for (uint d = tid; d < p.hidden_size; d += 256u) {
                    dot_val += q_ptr[d] * src[d];
                }
            }
            dot_val = simd_sum(dot_val);
            if (lane == 0u) partial_dot[s][simd_id] = dot_val;
        } else {
            float sq = 0.0f;
            float rdot = 0.0f;
            if (vec4) {
                device const float4 *src4 = reinterpret_cast<device const float4 *>(src);
                device const float4 *q4 = reinterpret_cast<device const float4 *>(q_ptr);
                for (uint d = tid; d < d4_len; d += 256u) {
                    float4 v = src4[d];
                    sq += dot(v, v);
                    rdot += dot(q4[d], v);
                }
            } else {
                for (uint d = tid; d < p.hidden_size; d += 256u) {
                    float v = src[d];
                    sq += v * v;
                    rdot += q_ptr[d] * v;
                }
            }
            sq = simd_sum(sq);
            rdot = simd_sum(rdot);
            if (lane == 0u) {
                partial_sq[s][simd_id] = sq;
                partial_dot[s][simd_id] = rdot;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint s = 0u; s < p.bank_len; ++s) {
            float t_dot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) t_dot += partial_dot[s][w];
            float inv_n = 1.0f;
            if (p.bank_pre_normed == 0u) {
                float t_sq = 0.0f;
                for (uint w = 0u; w < 8u; ++w) t_sq += partial_sq[s][w];
                inv_n = 1.0f / sqrt(t_sq / float(p.hidden_size) + p.eps);
            }
            inv_norms[s] = inv_n;
            float sc = (t_dot * inv_n) * inv_sqrt_d;
            scores[s] = sc;
            mx = max(mx, sc);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < p.bank_len; ++s) {
            scores[s] = exp(scores[s] - mx);
            sum_e += scores[s];
        }
        float inv_e = 1.0f / sum_e;
        for (uint s = 0u; s < p.bank_len; ++s) {
            scores[s] = (scores[s] * inv_e) * inv_norms[s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = out_msgs + (ulong(qi) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    if (vec4) {
        device float4 *dst4 = reinterpret_cast<device float4 *>(dst);
        for (uint d = tid; d < d4_len; d += 256u) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < p.bank_len; ++s) {
                device const float4 *src4 = reinterpret_cast<device const float4 *>(
                    bank_in + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size)
                );
                acc += scores[s] * src4[d];
            }
            dst4[d] = acc;
        }
    } else {
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.bank_len; ++s) {
                device const float *src = bank_in + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
                acc += scores[s] * src[d];
            }
            dst[d] = acc;
        }
    }
}
