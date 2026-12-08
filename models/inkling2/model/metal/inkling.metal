#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------
// Exact numeric conversion & lookup tables (BF16, NVFP4 E2M1, FP8 E4M3FN, E8M0)
// ---------------------------------------------------------------------------

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float val) {
    uint bits = as_type<uint>(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((bits >> 16) | 0x0040u);
    }
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

constant float FP4_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fp8_e4m3_to_f32(uchar bits) {
    uint sign = (bits >> 7) & 1u;
    uint exp = (bits >> 3) & 0xFu;
    uint mant = bits & 0x7u;
    float mag;
    if (exp == 0u) {
        mag = float(mant) * (1.0f / 512.0f);
    } else if (exp == 15u && mant == 7u) {
        return NAN;
    } else {
        uint f32_exp = (exp + 120u) << 23;
        uint f32_mant = mant << 20;
        mag = as_type<float>(f32_exp | f32_mant);
    }
    return sign ? -mag : mag;
}

inline float e8m0_to_f32(uchar bits) {
    if (bits == 255u) {
        return NAN;
    }
    if (bits == 0u) {
        return 5.877471754111438e-39f; // 2^-127
    }
    return as_type<float>(uint(bits) << 23);
}

inline float softcap_f32(float val, float cap) {
    if (cap <= 0.0f) {
        return val;
    }
    return tanh(val / cap) * cap;
}

inline float softcapped_swiglu_f32(float up, float gate, float gate_cap, float up_cap) {
    float g = tanh(gate / gate_cap) * gate_cap * (1.0f / (1.0f + exp(-gate)));
    float u = tanh(up / up_cap) * up_cap;
    return g * u;
}

// Stateless SplitMix64 -> uniform (0, 1) -> standard Gumbel(-ln(-ln(u))).
inline float gumbel_noise(ulong seed, uint pos, uint vocab_idx) {
    ulong z = seed ^ (ulong(pos) * 0x9E3779B97F4A7C15ul) ^ (ulong(vocab_idx) * 0xBF58476D1CE4E5B9ul);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    // Map upper 24 bits strictly inside (0, 1) to avoid log(0).
    float u = (float(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -log(-log(u));
}

// ---------------------------------------------------------------------------
// 1. BF16 Matrix Multiplication (Decode GEMV + Tiled SIMD-Matrix Prefill GEMM)
// ---------------------------------------------------------------------------

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint out_f32;
};

// Multi-row GEMV optimized for decode and speculative verify blocks (M <= 8).
// Uses 128-bit uint4 (8 BF16) coalesced loads per lane and processes 2 output
// rows per SIMD-group (8 rows per threadgroup) to halve `x` reads and double MLP.
kernel void bf16_gemv_rows(
    device const ushort *x [[buffer(0)]],
    device const ushort *w [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    device float *out_f32 [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= p.n) {
        return;
    }
    uint m_count = min(p.m, 8u);
    device const ushort *w_row = w + ulong(row) * ulong(p.k);
    uint k8 = p.k / 8u;

    if (m_count == 1u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        device const uint4 *w4 = reinterpret_cast<device const uint4 *>(w_row);
        device const uint4 *x4 = reinterpret_cast<device const uint4 *>(x);
        for (uint idx = lane; idx < k8; idx += 32u) {
            uint4 wp = w4[idx];
            uint4 xp = x4[idx];
            acc0 += bf16_to_f32(ushort(xp.x)) * bf16_to_f32(ushort(wp.x))
                  + bf16_to_f32(ushort(xp.x >> 16u)) * bf16_to_f32(ushort(wp.x >> 16u))
                  + bf16_to_f32(ushort(xp.y)) * bf16_to_f32(ushort(wp.y))
                  + bf16_to_f32(ushort(xp.y >> 16u)) * bf16_to_f32(ushort(wp.y >> 16u));
            acc1 += bf16_to_f32(ushort(xp.z)) * bf16_to_f32(ushort(wp.z))
                  + bf16_to_f32(ushort(xp.z >> 16u)) * bf16_to_f32(ushort(wp.z >> 16u))
                  + bf16_to_f32(ushort(xp.w)) * bf16_to_f32(ushort(wp.w))
                  + bf16_to_f32(ushort(xp.w >> 16u)) * bf16_to_f32(ushort(wp.w >> 16u));
        }
        uint k_tail = k8 * 8u + lane;
        if (k_tail < p.k) {
            acc0 += bf16_to_f32(x[k_tail]) * bf16_to_f32(w_row[k_tail]);
        }
        float sum = simd_sum(acc0 + acc1);
        if (lane == 0u) {
            if (p.out_f32 != 0u) {
                out_f32[row] = sum;
            } else {
                out_bf16[row] = f32_to_bf16(sum);
            }
        }
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint idx = lane; idx < k8; idx += 32u) {
        uint k_base = idx * 8u;
        uint4 w_pack = *reinterpret_cast<device const uint4 *>(w_row + k_base);
        float w0 = bf16_to_f32(ushort(w_pack.x));
        float w1 = bf16_to_f32(ushort(w_pack.x >> 16u));
        float w2 = bf16_to_f32(ushort(w_pack.y));
        float w3 = bf16_to_f32(ushort(w_pack.y >> 16u));
        float w4 = bf16_to_f32(ushort(w_pack.z));
        float w5 = bf16_to_f32(ushort(w_pack.z >> 16u));
        float w6 = bf16_to_f32(ushort(w_pack.w));
        float w7 = bf16_to_f32(ushort(w_pack.w >> 16u));
        for (uint mi = 0u; mi < m_count; ++mi) {
            uint4 x_pack = *reinterpret_cast<device const uint4 *>(x + ulong(mi) * ulong(p.k) + k_base);
            acc[mi] += bf16_to_f32(ushort(x_pack.x)) * w0
                     + bf16_to_f32(ushort(x_pack.x >> 16u)) * w1
                     + bf16_to_f32(ushort(x_pack.y)) * w2
                     + bf16_to_f32(ushort(x_pack.y >> 16u)) * w3
                     + bf16_to_f32(ushort(x_pack.z)) * w4
                     + bf16_to_f32(ushort(x_pack.z >> 16u)) * w5
                     + bf16_to_f32(ushort(x_pack.w)) * w6
                     + bf16_to_f32(ushort(x_pack.w >> 16u)) * w7;
        }
    }
    uint k_tail = k8 * 8u + lane;
    if (k_tail < p.k) {
        float wv = bf16_to_f32(w_row[k_tail]);
        for (uint mi = 0u; mi < m_count; ++mi) {
            acc[mi] += bf16_to_f32(x[ulong(mi) * ulong(p.k) + k_tail]) * wv;
        }
    }

    for (uint mi = 0u; mi < m_count; ++mi) {
        float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            ulong out_idx = ulong(mi) * ulong(p.n) + ulong(row);
            if (p.out_f32 != 0u) {
                out_f32[out_idx] = sum;
            } else {
                out_bf16[out_idx] = f32_to_bf16(sum);
            }
        }
    }
}

// Tiled prefill GEMM using hardware 8x8 simdgroup matrix multiply-accumulate.
// Computes 32x32 output tile per threadgroup (4 SIMD-groups, each 16x16 = 4x 8x8 tiles).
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

    threadgroup float As[TM * TK];
    threadgroup float Bs[TK * TN];
    threadgroup float Cs[TM * TN];

    uint m_base = tg_pos.y * TM;
    uint n_base = tg_pos.x * TN;

    uint sg_m = (simd_id >> 1u) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.k; k_base += TK) {
        // 128 threads load 32x32 = 1024 floats (8 elements per thread).
        for (uint i = tid; i < TM * TK; i += 128u) {
            uint lm = i / TK;
            uint lk = i % TK;
            uint gm = m_base + lm;
            uint gk = k_base + lk;
            As[i] = (gm < p.m && gk < p.k) ? bf16_to_f32(x[ulong(gm) * ulong(p.k) + gk]) : 0.0f;
        }
        for (uint i = tid; i < TK * TN; i += 128u) {
            uint lk = i / TN;
            uint ln = i % TN;
            uint gn = n_base + ln;
            uint gk = k_base + lk;
            Bs[i] = (gn < p.n && gk < p.k) ? bf16_to_f32(w[ulong(gn) * ulong(p.k) + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < TK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * TK + kk, TK);
            simdgroup_load(a1, As + (sg_m + 8u) * TK + kk, TK);
            simdgroup_load(b0, Bs + kk * TN + (sg_n + 0u), TN);
            simdgroup_load(b1, Bs + kk * TN + (sg_n + 8u), TN);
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

// ---------------------------------------------------------------------------
// 2. DFloat11 Lossless BF16 Exponent-Compressed Matmul (Bit-Exact BF16!)
// ---------------------------------------------------------------------------
// Each row has 32 parallel lane substreams (one per SIMD lane).
// `sm_bytes` stores sign+mantissa bytes interleaved by step: [row][step][lane]
// so all 32 lanes perform coalesced 32-byte reads.
// `exp_lut[256]` maps 8-bit prefix -> (exp << 8) | code_len; code_len == 0
// signals the 8-bit escape code 0xFF followed by a verbatim 8-bit exponent.

struct DFloat11Params {
    uint m;
    uint n;
    uint k;
    uint k_steps;   // ceil(k / 32)
    uint out_f32;
};

inline uint read_bits_16(device const uchar *stream, uint bit_pos) {
    uint byte_idx = bit_pos >> 3u;
    uint bit_off = bit_pos & 7u;
    uint word = (uint(stream[byte_idx]) << 16u)
              | (uint(stream[byte_idx + 1u]) << 8u)
              | uint(stream[byte_idx + 2u]);
    return (word >> (8u - bit_off)) & 0xFFFFu;
}

kernel void dfloat11_gemv_rows(
    device const ushort *x [[buffer(0)]],
    device const uchar *sm_bytes [[buffer(1)]],
    device const uchar *exp_bits [[buffer(2)]],
    device const uint *lane_bit_offsets [[buffer(3)]],
    device const ushort *exp_lut_global [[buffer(4)]],
    device ushort *out_bf16 [[buffer(5)]],
    device float *out_f32 [[buffer(6)]],
    constant DFloat11Params &p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup ushort exp_lut[256];
    for (uint i = tid; i < 256u; i += 128u) {
        exp_lut[i] = exp_lut_global[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id * 4u + simd_id;
    if (row >= p.n) {
        return;
    }
    uint m_count = min(p.m, 8u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint bit_pos = lane_bit_offsets[ulong(row) * 32ul + lane];
    ulong sm_row_base = ulong(row) * ulong(p.k_steps) * 32ul;

    for (uint step = 0u; step < p.k_steps; ++step) {
        uint k_idx = step * 32u + lane;
        uint bits16 = read_bits_16(exp_bits, bit_pos);
        uint peek8 = bits16 >> 8u;
        ushort entry = exp_lut[peek8];
        uint code_len = entry & 0xFu;
        uint exp_val;
        if (code_len != 0u) {
            exp_val = entry >> 8u;
            bit_pos += code_len;
        } else {
            exp_val = bits16 & 0xFFu;
            bit_pos += 16u;
        }
        uchar sm = sm_bytes[sm_row_base + ulong(step) * 32ul + lane];
        ushort bf16 = (ushort(sm & 0x80u) << 8u) | (ushort(exp_val) << 7u) | ushort(sm & 0x7Fu);
        float w = bf16_to_f32(bf16);

        if (k_idx < p.k) {
            for (uint mi = 0u; mi < m_count; ++mi) {
                acc[mi] += bf16_to_f32(x[ulong(mi) * ulong(p.k) + k_idx]) * w;
            }
        }
    }

    for (uint mi = 0u; mi < m_count; ++mi) {
        float sum = simd_sum(acc[mi]);
        if (lane == 0u) {
            ulong out_idx = ulong(mi) * ulong(p.n) + ulong(row);
            if (p.out_f32 != 0u) {
                out_f32[out_idx] = sum;
            } else {
                out_bf16[out_idx] = f32_to_bf16(sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Exact Cauchy-Schwarz Branch-and-Bound lm_head (Q4_0 Scan + BF16 Rescore)
// ---------------------------------------------------------------------------

struct LmHeadScanParams {
    uint vocab_size;
    uint hidden_size;
    float softcap;
    float temperature;
    float h_norm;
    ulong seed;
    uint position;
    uint max_candidates;
};

// Pass 1: Scan 4.5-bit Q4_0 shadow lm_head, compute guaranteed Cauchy-Schwarz
// upper and lower score bounds, plus per-threadgroup max lower bound and
// argmax upper bound.
kernel void q4_lm_head_scan(
    device const ushort *h_bf16 [[buffer(0)]],
    device const uchar *q4_weights [[buffer(1)]],
    device const half *q4_scales [[buffer(2)]],
    device const float *row_eps [[buffer(3)]],
    device float *out_upper [[buffer(4)]],
    device float *tg_max_lower [[buffer(5)]],
    device uint *tg_best_upper_idx [[buffer(6)]],
    device float *tg_best_upper_val [[buffer(7)]],
    constant LmHeadScanParams &p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_lower[4];
    threadgroup float s_upper[4];
    threadgroup uint s_upper_idx[4];

    uint v = tg_id * 4u + simd_id;
    float my_lower = -INFINITY;
    float my_upper = -INFINITY;

    if (v < p.vocab_size) {
        uint groups = p.hidden_size / 32u;
        device const uint4 *qw_row = reinterpret_cast<device const uint4 *>(
            q4_weights + ulong(v) * ulong(p.hidden_size / 2u)
        );
        device const half *qs_row = q4_scales + ulong(v) * ulong(groups);
        device const uint4 *h4 = reinterpret_cast<device const uint4 *>(h_bf16);

        float dot_acc = 0.0f;
        for (uint g = lane; g < groups; g += 32u) {
            float scale = float(qs_row[g]);
            uint4 pack = qw_row[g];
            uint words[4] = {pack.x, pack.y, pack.z, pack.w};
            float gsum = 0.0f;
            for (uint w = 0u; w < 4u; ++w) {
                uint word = words[w];
                uint4 hp = h4[g * 4u + w];
                gsum += float(int((word >> 0u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.x))
                      + float(int((word >> 4u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.x >> 16u))
                      + float(int((word >> 8u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.y))
                      + float(int((word >> 12u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.y >> 16u))
                      + float(int((word >> 16u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.z))
                      + float(int((word >> 20u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.z >> 16u))
                      + float(int((word >> 24u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.w))
                      + float(int((word >> 28u) & 0xFu) - 8) * bf16_to_f32(ushort(hp.w >> 16u));
            }
            dot_acc += gsum * scale;
        }
        float z_hat = simd_sum(dot_acc);
        if (lane == 0u) {
            float margin = p.h_norm * row_eps[v];
            float u_logit = softcap_f32(z_hat + margin, p.softcap);
            float l_logit = softcap_f32(z_hat - margin, p.softcap);
            if (p.temperature > 0.0f) {
                float g = gumbel_noise(p.seed, p.position, v);
                my_upper = u_logit / p.temperature + g;
                my_lower = l_logit / p.temperature + g;
            } else {
                my_upper = u_logit;
                my_lower = l_logit;
            }
            out_upper[v] = my_upper;
        }
    }

    if (lane == 0u) {
        s_lower[simd_id] = my_lower;
        s_upper[simd_id] = my_upper;
        s_upper_idx[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        float best_l = s_lower[0];
        float best_u = s_upper[0];
        uint best_u_idx = s_upper_idx[0];
        for (uint i = 1u; i < 4u; ++i) {
            if (s_lower[i] > best_l) {
                best_l = s_lower[i];
            }
            if (s_upper[i] > best_u) {
                best_u = s_upper[i];
                best_u_idx = s_upper_idx[i];
            }
        }
        tg_max_lower[tg_id] = best_l;
        tg_best_upper_val[tg_id] = best_u;
        tg_best_upper_idx[tg_id] = best_u_idx;
    }
}

struct LmHeadFilterParams {
    uint vocab_size;
    float threshold;
    uint max_candidates;
};

// Pass 2: Collect only vocab indices whose guaranteed upper bound >= exact threshold.
kernel void q4_lm_head_filter(
    device const float *out_upper [[buffer(0)]],
    device uint *candidates [[buffer(1)]],
    device atomic_uint *cand_count [[buffer(2)]],
    constant LmHeadFilterParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.vocab_size) {
        return;
    }
    if (out_upper[gid] >= p.threshold) {
        uint slot = atomic_fetch_add_explicit(cand_count, 1u, memory_order_relaxed);
        if (slot < p.max_candidates) {
            candidates[slot] = gid;
        }
    }
}

struct LmHeadRescoreParams {
    uint cand_count;
    uint hidden_size;
    float softcap;
    float temperature;
    ulong seed;
    uint position;
};

// Pass 3: Exact BF16 -> FP32 dot product + softcap (+ Gumbel) on candidates only.
kernel void bf16_lm_head_rescore(
    device const ushort *h_bf16 [[buffer(0)]],
    device const ushort *w_bf16 [[buffer(1)]],
    device const uint *candidates [[buffer(2)]],
    device float *cand_scores [[buffer(3)]],
    constant LmHeadRescoreParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint c_idx = tg_id * 4u + simd_id;
    if (c_idx >= p.cand_count) {
        return;
    }
    uint v = candidates[c_idx];
    device const ushort *w_row = w_bf16 + ulong(v) * ulong(p.hidden_size);
    float acc = 0.0f;
    uint k4 = p.hidden_size / 4u;
    for (uint i = lane; i < k4; i += 32u) {
        uint kb = i * 4u;
        ushort4 wv = *reinterpret_cast<device const ushort4 *>(w_row + kb);
        ushort4 hv = *reinterpret_cast<device const ushort4 *>(h_bf16 + kb);
        acc += bf16_to_f32(wv.x) * bf16_to_f32(hv.x)
             + bf16_to_f32(wv.y) * bf16_to_f32(hv.y)
             + bf16_to_f32(wv.z) * bf16_to_f32(hv.z)
             + bf16_to_f32(wv.w) * bf16_to_f32(hv.w);
    }
    uint kt = k4 * 4u + lane;
    if (kt < p.hidden_size) {
        acc += bf16_to_f32(w_row[kt]) * bf16_to_f32(h_bf16[kt]);
    }
    float z = simd_sum(acc);
    if (lane == 0u) {
        float score = softcap_f32(z, p.softcap);
        if (p.temperature > 0.0f) {
            score = score / p.temperature + gumbel_noise(p.seed, p.position, v);
        }
        cand_scores[c_idx] = score;
    }
}

// ---------------------------------------------------------------------------
// 4. Fused AttentionResidual, Cross-Pass Message Bank, MessageController, RMSNorm
// ---------------------------------------------------------------------------

struct AttnResParams {
    uint m;
    uint hidden_size;
    uint num_sources;      // number of stacked blocks + partial (<= 16)
    uint num_queries;      // 1 or 3
    uint normalize_values; // 1 = keys, 0 = raw states
    float eps;
};

// `sources` is laid out as [num_sources, m, hidden_size] in FP32.
// Eliminates Python/MLX mx.stack allocations and fuses RMSNorm + QK + Softmax + V.
kernel void fused_attention_residual(
    device const float *sources [[buffer(0)]],
    device const float *queries [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant AttnResParams &p [[buffer(3)]],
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
    threadgroup float partial_sums[8];
    float inv_sqrt_d = rsqrt(float(p.hidden_size));
    device const float *q_ptr = queries + ulong(qi) * ulong(p.hidden_size);

    for (uint s = 0u; s < p.num_sources; ++s) {
        device const float *src = sources + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
        float sq = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float v = src[d];
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            partial_sums[simd_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                total += partial_sums[w];
            }
            inv_norms[s] = rsqrt(total / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_n = inv_norms[s];
        float dot = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            dot += (src[d] * inv_n) * q_ptr[d];
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            partial_sums[simd_id] = dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                total += partial_sums[w];
            }
            scores[s] = total * inv_sqrt_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_s = scores[0];
        for (uint s = 1u; s < p.num_sources; ++s) {
            max_s = max(max_s, scores[s]);
        }
        float sum_e = 0.0f;
        for (uint s = 0u; s < p.num_sources; ++s) {
            float e = exp(scores[s] - max_s);
            scores[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (uint s = 0u; s < p.num_sources; ++s) {
            scores[s] *= inv_e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = out + (ulong(qi) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_sources; ++s) {
            device const float *src = sources + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
            float val = p.normalize_values != 0u ? (src[d] * inv_norms[s]) : src[d];
            acc += scores[s] * val;
        }
        dst[d] = acc;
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
    threadgroup float scale_shared;

    ulong base = ulong(mi) * ulong(p.hidden_size);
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
        scale_shared = rsqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = scale_shared;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = p.in_f32 != 0u ? x_f32[base + d] : bf16_to_f32(x_bf16[base + d]);
        float g = bf16_to_f32(gamma[d]);
        out_bf16[base + d] = f32_to_bf16(v * inv * g);
    }
}

struct MessageCtrlParams {
    uint m;
    uint hidden_size;
    uint rank; // 64
    float eps;
};

// Fuses MessageController + RMSNorm in a single pass:
//   pair = concat(rms_norm(x), rms_norm(msg))
//   hidden = bf16(pair) @ down_weight.T  (rank=64, stored in threadgroup memory!)
//   out_raw = (1 - tanh(hidden @ forget.T)) * x + tanh(hidden @ gain.T) * msg
//   out = rms_norm(out_raw, gamma) -> bf16
kernel void fused_message_controller_rmsnorm(
    device const float *x_in [[buffer(0)]],
    device const float *msg_in [[buffer(1)]],
    device const ushort *down_w [[buffer(2)]],   // [rank, 2*D] BF16
    device const ushort *forget_w [[buffer(3)]], // [D, rank] BF16
    device const ushort *gain_w [[buffer(4)]],   // [D, rank] BF16
    device const ushort *gamma [[buffer(5)]],    // [D] BF16
    device ushort *out_bf16 [[buffer(6)]],
    constant MessageCtrlParams &p [[buffer(7)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.m) {
        return;
    }
    threadgroup float partial[8];
    threadgroup float inv_x_s;
    threadgroup float inv_m_s;
    threadgroup float inv_o_s;
    threadgroup float hidden_s[128];

    ulong base = ulong(mi) * ulong(p.hidden_size);
    float sq_x = 0.0f;
    float sq_m = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float vx = x_in[base + d];
        float vm = msg_in[base + d];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    sq_x = simd_sum(sq_x);
    sq_m = simd_sum(sq_m);
    if (lane == 0u) {
        partial[simd_id] = sq_x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tx = 0.0f;
        for (uint w = 0u; w < 8u; ++w) tx += partial[w];
        inv_x_s = rsqrt(tx / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        partial[simd_id] = sq_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tm = 0.0f;
        for (uint w = 0u; w < 8u; ++w) tm += partial[w];
        inv_m_s = rsqrt(tm / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = inv_x_s;
    float inv_m = inv_m_s;
    uint two_d = 2u * p.hidden_size;

    // 8 SIMD-groups cooperatively compute all `rank` (64) hidden values.
    for (uint r = simd_id; r < p.rank; r += 8u) {
        device const ushort *dw = down_w + ulong(r) * ulong(two_d);
        float acc = 0.0f;
        for (uint d = lane; d < p.hidden_size; d += 32u) {
            float nx = bf16_to_f32(f32_to_bf16(x_in[base + d] * inv_x));
            float nm = bf16_to_f32(f32_to_bf16(msg_in[base + d] * inv_m));
            acc += nx * bf16_to_f32(dw[d]) + nm * bf16_to_f32(dw[p.hidden_size + d]);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) {
            hidden_s[r] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute blended output and its squared norm in one pass.
    float sq_o = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        device const ushort *fw = forget_w + ulong(d) * ulong(p.rank);
        device const ushort *gw = gain_w + ulong(d) * ulong(p.rank);
        float f_dot = 0.0f;
        float g_dot = 0.0f;
        for (uint r = 0u; r < p.rank; ++r) {
            float hv = hidden_s[r];
            f_dot += hv * bf16_to_f32(fw[r]);
            g_dot += hv * bf16_to_f32(gw[r]);
        }
        float blended = (1.0f - tanh(f_dot)) * x_in[base + d] + tanh(g_dot) * msg_in[base + d];
        sq_o += blended * blended;
    }
    sq_o = simd_sum(sq_o);
    if (lane == 0u) {
        partial[simd_id] = sq_o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float to = 0.0f;
        for (uint w = 0u; w < 8u; ++w) to += partial[w];
        inv_o_s = rsqrt(to / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_o = inv_o_s;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        device const ushort *fw = forget_w + ulong(d) * ulong(p.rank);
        device const ushort *gw = gain_w + ulong(d) * ulong(p.rank);
        float f_dot = 0.0f;
        float g_dot = 0.0f;
        for (uint r = 0u; r < p.rank; ++r) {
            float hv = hidden_s[r];
            f_dot += hv * bf16_to_f32(fw[r]);
            g_dot += hv * bf16_to_f32(gw[r]);
        }
        float blended = (1.0f - tanh(f_dot)) * x_in[base + d] + tanh(g_dot) * msg_in[base + d];
        out_bf16[base + d] = f32_to_bf16(blended * inv_o * bf16_to_f32(gamma[d]));
    }
}

// ---------------------------------------------------------------------------
// 5. Fused ShortConvolution (Static & Dynamic) + QKVR Prep + Circular KV Write
// ---------------------------------------------------------------------------

struct ShortConvParams {
    uint m;
    uint channels;
    uint kernel_size;  // 4
    uint use_tree;     // 0 = linear sequence, 1 = tree parent indices
    uint add_residual; // 1 = add residual_in[m, C] to f32 output
    uint record_hist;  // 1 = write per-step state_hist for speculative rollback
};

// Matches Inkling2 ShortConvolution:
//   conv[t] = sum_{j=0..W-1} x[t + j - W + 1] * weight[c, j]
//   out[t] = (conv[t] + x[t]) / sqrt(W + 1)
// Also updates conv_state [W-1, C] (FP32) and saves per-step states when
// speculating so rollback is O(1).
kernel void fused_short_conv(
    device const ushort *x_bf16 [[buffer(0)]],
    device const ushort *weight_bf16 [[buffer(1)]], // [C, W] BF16
    device float *state_f32 [[buffer(2)]],          // [W-1, C] FP32 (in-place updated for linear)
    device float *state_hist [[buffer(3)]],         // [M, W-1, C] FP32 (optional speculative history)
    device const int *tree_parents [[buffer(4)]],   // [M] parent index (< 0 -> from state)
    device const float *residual_in [[buffer(5)]],
    device ushort *out_bf16 [[buffer(6)]],
    device float *out_f32 [[buffer(7)]],
    constant ShortConvParams &p [[buffer(8)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.channels) {
        return;
    }
    uint w = p.kernel_size;
    float inv_div = rsqrt(float(w + 1u));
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
            // Walk up to 3 parent links in the speculative tree.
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
        out_bf16[ulong(t) * ulong(p.channels) + c] = res_bf16;
        if (p.add_residual != 0u) {
            out_f32[ulong(t) * ulong(p.channels) + c] = bf16_to_f32(res_bf16) + residual_in[ulong(t) * ulong(p.channels) + c];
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
    uint kernel_size; // 4
    uint use_tree;
    uint record_hist;
};

// Matches Inkling2 DynamicShortConvolution (global attention K/V):
//   weights = static_weight.T + dynamic_proj(dynamic_input) [M, num_heads, 1, K]
//   out = (sum_{lag=0..K-1} x[t - lag] * weights[..., lag] + x[t]) / sqrt(2*K + 1)
kernel void fused_dynamic_short_conv(
    device const ushort *x_bf16 [[buffer(0)]],
    device const ushort *static_w [[buffer(1)]],   // [K, C] BF16
    device const ushort *dyn_w [[buffer(2)]],      // [M, num_heads * K] BF16 (already projected)
    device float *state_f32 [[buffer(3)]],         // [K-1, C] FP32
    device float *state_hist [[buffer(4)]],        // [M, K-1, C] FP32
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
    float inv_div = rsqrt(float(2u * k + 1u));
    float sw[4];
    for (uint lag = 0u; lag < k; ++lag) {
        sw[lag] = bf16_to_f32(static_w[ulong(lag) * ulong(p.channels) + c]);
    }
    float st[3];
    for (uint s = 0u; s < k - 1u; ++s) {
        st[s] = state_f32[ulong(s) * ulong(p.channels) + c];
    }

    for (uint t = 0u; t < p.m; ++t) {
        float x0, x1, x2, x3; // lag 0 (newest) .. lag 3 (oldest)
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
    uint ring_size; // 0 for global linear KV, >0 for sliding circular ring KV
    uint is_sliding;
    uint has_pos_buf;
    float qk_clip;
    float rel_clip;
    float log_floor;
    float log_alpha;
    float rms_eps;
};

// Fuses L2-clip(Q with scale), L2-clip(K), Value RMSNorm(no gamma),
// L2-clip(R with scale), global log-scaling tau(pos), and in-place KV cache write!
kernel void fused_qkvr_prep_kv_write(
    device ushort *q_buf [[buffer(0)]],        // [M, n_heads, head_dim] in-place
    device const ushort *k_in [[buffer(1)]],   // [M, n_kv, head_dim]
    device const ushort *v_in [[buffer(2)]],   // [M, n_kv, head_dim]
    device ushort *r_buf [[buffer(3)]],        // [M, n_heads, d_rel] in-place
    device const ushort *q_scale [[buffer(4)]],// [n_heads, head_dim]
    device const ushort *r_scale [[buffer(5)]],// [n_heads, d_rel]
    device ushort *k_cache [[buffer(6)]],      // [cap, n_kv, head_dim]
    device ushort *v_cache [[buffer(7)]],      // [cap, n_kv, head_dim]
    device const uint *token_positions [[buffer(8)]], // [M] logical positions
    constant QkvrPrepParams &p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // One SIMD-group per (token mi, head h).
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

    // 1. Q: scale -> L2 clip -> tau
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
        // Match language.py: l2_clip rounds to BF16, then tau scales in FP32 -> BF16.
        float clipped = bf16_to_f32(f32_to_bf16(v * min(p.qk_clip / (q_norm + 1e-6f), 1.0f)));
        q_buf[q_off + d] = f32_to_bf16(p.is_sliding == 0u ? clipped * tau : v * q_mult);
    }

    // 2. R: scale -> L2 clip -> tau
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

    // 3. K & V (only for h < n_kv): write directly to linear or circular KV slot.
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
        float v_inv = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.rms_eps);
        for (uint d = lane; d < p.head_dim; d += 32u) {
            k_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(k_in[src_off + d]) * k_mult);
            v_cache[dst_off + d] = f32_to_bf16(bf16_to_f32(v_in[src_off + d]) * v_inv);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. On-the-Fly RelBias + Native Sink FlashAttention (Zero Mask Allocation!)
// ---------------------------------------------------------------------------

struct FlashAttnParams {
    uint m;
    uint n_heads;
    uint n_kv;
    uint head_dim;      // 32, 64, 96, or 128
    uint d_rel;         // 16
    uint rel_extent;    // 1024
    uint sliding_win;   // 0 = global, 1024 = sliding
    uint ring_size;     // 0 = linear, 1024 = circular
    uint prefix_len;    // cached tokens before this block
    uint use_tree;      // 1 = tree_ancestor_mask selects active block keys
    uint apply_gate;    // 1 = fuse out * sigmoid(gate)
    uint has_pos_buf;   // 1 = read logical positions from token_positions
};

// Computes exact Inkling 2 attention with:
//   - On-the-fly relative bias `dot(R[q], rel_proj[:, dist])` (no mask buffer!)
//   - Native query-dependent attention sink `(m = sink, l = 1.0, acc = 0.0)`
//   - In-place circular sliding window indexing (no mx.roll!)
//   - Optional speculative tree mask & fused sigmoid output gate!
kernel void flash_attn_relbias_sink(
    device const ushort *q_buf [[buffer(0)]],      // [M, n_heads, head_dim]
    device const ushort *r_buf [[buffer(1)]],      // [M, n_heads, d_rel]
    device const ushort *sinks [[buffer(2)]],      // [M, n_heads]
    device const ushort *gate_buf [[buffer(3)]],   // [M, n_heads * head_dim]
    device const ushort *rel_proj [[buffer(4)]],   // [d_rel, rel_extent] BF16
    device const ushort *k_cache [[buffer(5)]],    // [cap, n_kv, head_dim]
    device const ushort *v_cache [[buffer(6)]],    // [cap, n_kv, head_dim]
    device const uint *token_positions [[buffer(7)]],
    device const ulong *tree_masks [[buffer(8)]],  // [M] bit j = attends to prefix_len + j
    device ushort *out_bf16 [[buffer(9)]],         // [M, n_heads * head_dim]
    constant FlashAttnParams &p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 1 SIMD-group (32 lanes) per (token mi, head h).
    // Supports any head_dim multiple of 32 up to 128 (4 elements/lane max).
    uint mi = tg_pos.x;
    uint h = tg_pos.y;
    if (mi >= p.m || h >= p.n_heads) {
        return;
    }

    uint elems = p.head_dim / 32u;
    uint kv_h = h / (p.n_heads / p.n_kv);
    uint q_pos = p.has_pos_buf != 0u ? token_positions[mi] : (p.prefix_len + mi);
    float scale = rsqrt(float(p.head_dim));

    ulong q_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint e = 0u; e < elems; ++e) {
        qv[e] = bf16_to_f32(q_buf[q_off + lane * elems + e]) * scale;
    }

    // Load R[mi, h, 0..d_rel] into lanes 0..d_rel-1.
    ulong r_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.d_rel);
    float r_lane = (lane < p.d_rel) ? bf16_to_f32(r_buf[r_off + lane]) : 0.0f;

    // Exact query-dependent sink initialization (zero K, zero V, logit = sink).
    float m_max = bf16_to_f32(sinks[ulong(mi) * ulong(p.n_heads) + ulong(h)]);
    float l_sum = 1.0f;
    float av[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint total_keys = p.use_tree != 0u ? (p.prefix_len + p.m) : (q_pos + 1u);
    uint k_start = 0u;
    if (p.sliding_win > 0u && q_pos + 1u > p.sliding_win) {
        k_start = q_pos + 1u - p.sliding_win;
    }
    ulong tmask = p.use_tree != 0u ? tree_masks[mi] : 0ul;

    for (uint k_idx = k_start; k_idx < total_keys; ++k_idx) {
        uint k_pos = k_idx;
        if (p.use_tree != 0u && k_idx >= p.prefix_len) {
            uint rel_node = k_idx - p.prefix_len;
            if (((tmask >> rel_node) & 1ul) == 0ul) {
                continue;
            }
            k_pos = token_positions[rel_node];
            if (p.sliding_win > 0u && (q_pos < k_pos || q_pos - k_pos >= p.sliding_win)) {
                continue;
            }
        } else if (k_pos > q_pos) {
            continue;
        }

        uint phys_k = p.ring_size > 0u ? (k_idx % p.ring_size) : k_idx;
        ulong kv_off = (ulong(phys_k) * ulong(p.n_kv) + ulong(kv_h)) * ulong(p.head_dim);

        float qk = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            qk += qv[e] * bf16_to_f32(k_cache[kv_off + lane * elems + e]);
        }
        float score = simd_sum(qk);

        uint dist = q_pos - k_pos;
        if (dist < p.rel_extent) {
            float rp = (lane < p.d_rel) ? bf16_to_f32(rel_proj[ulong(lane) * ulong(p.rel_extent) + dist]) : 0.0f;
            score += simd_sum(r_lane * rp);
        }

        float new_max = max(m_max, score);
        float exp_old = exp(m_max - new_max);
        float exp_new = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_new;
        for (uint e = 0u; e < elems; ++e) {
            av[e] = av[e] * exp_old + exp_new * bf16_to_f32(v_cache[kv_off + lane * elems + e]);
        }
        m_max = new_max;
    }

    float inv_l = 1.0f / l_sum;
    for (uint e = 0u; e < elems; ++e) {
        float o = bf16_to_f32(f32_to_bf16(av[e] * inv_l));
        if (p.apply_gate != 0u) {
            float g = 1.0f / (1.0f + exp(-bf16_to_f32(gate_buf[q_off + lane * elems + e])));
            o *= g;
        }
        out_bf16[q_off + lane * elems + e] = f32_to_bf16(o);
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
};

// Split-K FlashDecoding Stage 1: launches `num_splits` (16) SIMD-groups per
// (token, head) so all Apple Silicon GPU cores run at 100% occupancy on long KV caches!
kernel void flash_attn_relbias_sink_split(
    device const ushort *q_buf [[buffer(0)]],
    device const ushort *r_buf [[buffer(1)]],
    device const ushort *sinks [[buffer(2)]],
    device const ushort *rel_proj [[buffer(3)]],
    device const ushort *k_cache [[buffer(4)]],
    device const ushort *v_cache [[buffer(5)]],
    device const uint *token_positions [[buffer(6)]],
    device const ulong *tree_masks [[buffer(7)]],
    device float *partial_out [[buffer(8)]], // [M, n_heads, num_splits, head_dim + 2]
    constant FlashAttnSplitParams &p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint h = tg_pos.y;
    uint split_id = tg_pos.z;
    if (mi >= p.m || h >= p.n_heads || split_id >= p.num_splits) {
        return;
    }

    uint elems = p.head_dim / 32u;
    uint kv_h = h / (p.n_heads / p.n_kv);
    uint q_pos = p.has_pos_buf != 0u ? token_positions[mi] : (p.prefix_len + mi);
    float scale = rsqrt(float(p.head_dim));

    ulong q_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint e = 0u; e < elems; ++e) {
        qv[e] = bf16_to_f32(q_buf[q_off + lane * elems + e]) * scale;
    }
    ulong r_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.d_rel);
    float r_lane = (lane < p.d_rel) ? bf16_to_f32(r_buf[r_off + lane]) : 0.0f;

    float m_max = (split_id == 0u) ? bf16_to_f32(sinks[ulong(mi) * ulong(p.n_heads) + ulong(h)]) : -INFINITY;
    float l_sum = (split_id == 0u) ? 1.0f : 0.0f;
    float av[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint total_keys = p.use_tree != 0u ? (p.prefix_len + p.m) : (q_pos + 1u);
    uint k_start = 0u;
    if (p.sliding_win > 0u && q_pos + 1u > p.sliding_win) {
        k_start = q_pos + 1u - p.sliding_win;
    }
    uint span = total_keys > k_start ? (total_keys - k_start) : 0u;
    uint chunk = (span + p.num_splits - 1u) / p.num_splits;
    uint s_begin = k_start + split_id * chunk;
    uint s_end = min(total_keys, s_begin + chunk);
    ulong tmask = p.use_tree != 0u ? tree_masks[mi] : 0ul;

    for (uint k_idx = s_begin; k_idx < s_end; ++k_idx) {
        uint k_pos = k_idx;
        if (p.use_tree != 0u && k_idx >= p.prefix_len) {
            uint rel_node = k_idx - p.prefix_len;
            if (((tmask >> rel_node) & 1ul) == 0ul) {
                continue;
            }
            k_pos = token_positions[rel_node];
            if (p.sliding_win > 0u && (q_pos < k_pos || q_pos - k_pos >= p.sliding_win)) {
                continue;
            }
        } else if (k_pos > q_pos) {
            continue;
        }

        uint phys_k = p.ring_size > 0u ? (k_idx % p.ring_size) : k_idx;
        ulong kv_off = (ulong(phys_k) * ulong(p.n_kv) + ulong(kv_h)) * ulong(p.head_dim);

        float qk = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            qk += qv[e] * bf16_to_f32(k_cache[kv_off + lane * elems + e]);
        }
        float score = simd_sum(qk);

        uint dist = q_pos - k_pos;
        if (dist < p.rel_extent) {
            float rp = (lane < p.d_rel) ? bf16_to_f32(rel_proj[ulong(lane) * ulong(p.rel_extent) + dist]) : 0.0f;
            score += simd_sum(r_lane * rp);
        }

        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_new = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_new;
        for (uint e = 0u; e < elems; ++e) {
            av[e] = av[e] * exp_old + exp_new * bf16_to_f32(v_cache[kv_off + lane * elems + e]);
        }
        m_max = new_max;
    }

    uint stride = p.head_dim + 2u;
    ulong dst_base = ((ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.num_splits) + ulong(split_id)) * ulong(stride);
    if (lane == 0u) {
        partial_out[dst_base + 0u] = m_max;
        partial_out[dst_base + 1u] = l_sum;
    }
    for (uint e = 0u; e < elems; ++e) {
        partial_out[dst_base + 2u + lane * elems + e] = av[e];
    }
}

// Split-K FlashDecoding Stage 2: exact online-softmax reduction across splits + fused sigmoid gate.
kernel void flash_attn_relbias_sink_merge(
    device const float *partial_out [[buffer(0)]],
    device const ushort *gate_buf [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    constant FlashAttnSplitParams &p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mi = tg_pos.x;
    uint h = tg_pos.y;
    if (mi >= p.m || h >= p.n_heads) {
        return;
    }
    uint elems = p.head_dim / 32u;
    uint stride = p.head_dim + 2u;
    ulong head_base = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.num_splits) * ulong(stride);

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float ms = partial_out[head_base + ulong(s) * ulong(stride) + 0u];
        m_max = max(m_max, ms);
    }
    float l_sum = 0.0f;
    float av[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong base = head_base + ulong(s) * ulong(stride);
        float ls = partial_out[base + 1u];
        if (ls <= 0.0f) {
            continue;
        }
        float ms = partial_out[base + 0u];
        float w = exp(ms - m_max);
        l_sum += ls * w;
        for (uint e = 0u; e < elems; ++e) {
            av[e] += partial_out[base + 2u + lane * elems + e] * w;
        }
    }

    float inv_l = 1.0f / l_sum;
    ulong q_off = (ulong(mi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    for (uint e = 0u; e < elems; ++e) {
        float o = bf16_to_f32(f32_to_bf16(av[e] * inv_l));
        if (p.apply_gate != 0u) {
            float g = 1.0f / (1.0f + exp(-bf16_to_f32(gate_buf[q_off + lane * elems + e])));
            o *= g;
        }
        out_bf16[q_off + lane * elems + e] = f32_to_bf16(o);
    }
}

// ---------------------------------------------------------------------------
// 7. Fused MoE Router & Expert-Grouped NVFP4 / MXFP8 MoE Kernels
// ---------------------------------------------------------------------------

struct RouterParams {
    uint m;
    uint hidden_size;
    uint num_experts; // 128
    uint top_k;       // 8
    float route_scale;
};

// Computes FP32 router logits, sigmoid, bias-guided top-8 selection, and
// normalized route_scale weights in a single threadgroup per token.
kernel void fused_moe_router(
    device const ushort *x_bf16 [[buffer(0)]],
    device const float *gate_w [[buffer(1)]],   // [E, D] FP32
    device const float *bias [[buffer(2)]],     // [E] FP32
    device uint *out_indices [[buffer(3)]],     // [M, top_k]
    device float *out_weights [[buffer(4)]],    // [M, top_k]
    constant RouterParams &p [[buffer(5)]],
    uint mi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (mi >= p.m) {
        return;
    }
    threadgroup float scores[256];
    threadgroup float biased[256];

    device const ushort *x_row = x_bf16 + ulong(mi) * ulong(p.hidden_size);
    for (uint e = simd_id; e < p.num_experts; e += 8u) {
        device const float *gw = gate_w + ulong(e) * ulong(p.hidden_size);
        float acc = 0.0f;
        for (uint d = lane; d < p.hidden_size; d += 32u) {
            acc += bf16_to_f32(x_row[d]) * gw[d];
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            float sc = 1.0f / (1.0f + exp(-logit));
            scores[e] = sc;
            biased[e] = sc + bias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint picked[16];
        float picked_scores[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_val = -INFINITY;
            uint best_e = 0u;
            for (uint e = 0u; e < p.num_experts; ++e) {
                float val = biased[e];
                if (val > best_val) {
                    best_val = val;
                    best_e = e;
                }
            }
            picked[k] = best_e;
            picked_scores[k] = scores[best_e];
            biased[best_e] = -INFINITY;
        }
        float sum_w = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            sum_w += picked_scores[k];
        }
        float inv_sum = p.route_scale / (sum_w + 1e-20f);
        for (uint k = 0u; k < p.top_k; ++k) {
            out_indices[ulong(mi) * ulong(p.top_k) + k] = picked[k];
            out_weights[ulong(mi) * ulong(p.top_k) + k] = picked_scores[k] * inv_sum;
        }
    }
}

struct GroupedMoeParams {
    uint num_active_experts;
    uint hidden_size;       // 2304
    uint intermediate_size; // 1152
    float gate_cap;         // 4.0
    float up_cap;           // 25.0
};

// Expert-grouped NVFP4 fused gate_proj + up_proj + SoftcappedSwiGLU.
// Reads each unique active expert's packed NVFP4 weights ONCE across all tokens
// routed to that expert (up to 8 tokens per chunk inside the inner loop).
kernel void moe_nvfp4_w13_swiglu(
    device const ushort *x_bf16 [[buffer(0)]],        // [M, D]
    device const uchar *w_gate [[buffer(1)]],         // [E, I, D/2] NVFP4
    device const uchar *s_gate [[buffer(2)]],         // [E, I, D/16] FP8 E4M3
    device const float *gs_gate [[buffer(3)]],        // [E] FP32 weight_scale_2
    device const uchar *w_up [[buffer(4)]],           // [E, I, D/2] NVFP4
    device const uchar *s_up [[buffer(5)]],           // [E, I, D/16] FP8 E4M3
    device const float *gs_up [[buffer(6)]],          // [E] FP32 weight_scale_2
    device const uint *active_experts [[buffer(7)]],  // [num_active]
    device const uint *expert_offsets [[buffer(8)]],  // [num_active + 1]
    device const uint *sorted_tokens [[buffer(9)]],   // [total_routes]
    device const uint *sorted_routes [[buffer(10)]],  // [total_routes] original flat route idx
    device ushort *act_out [[buffer(11)]],            // [total_routes, I] BF16
    constant GroupedMoeParams &p [[buffer(12)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint out_row = tg_pos.x * 4u + simd_id;
    if (active_idx >= p.num_active_experts || out_row >= p.intermediate_size) {
        return;
    }
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.hidden_size / 16u;

    ulong row_w_off = (ulong(expert) * ulong(p.intermediate_size) + ulong(out_row)) * ulong(p.hidden_size / 2u);
    ulong row_s_off = (ulong(expert) * ulong(p.intermediate_size) + ulong(out_row)) * ulong(groups);
    device const uchar *wg = w_gate + row_w_off;
    device const uchar *sg = s_gate + row_s_off;
    device const uchar *wu = w_up + row_w_off;
    device const uchar *su = s_up + row_s_off;
    float outer_g = gs_gate[expert];
    float outer_u = gs_up[expert];

    for (uint base = r_start; base < r_end; base += 8u) {
        uint chunk = min(8u, r_end - base);
        if (chunk == 1u) {
            device const uint4 *x4 = reinterpret_cast<device const uint4 *>(
                x_bf16 + ulong(sorted_tokens[base]) * ulong(p.hidden_size)
            );
            device const uint2 *wg2 = reinterpret_cast<device const uint2 *>(wg);
            device const uint2 *wu2 = reinterpret_cast<device const uint2 *>(wu);
            float ag = 0.0f;
            float au = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float scale_g = fp8_e4m3_to_f32(sg[g]);
                float scale_u = fp8_e4m3_to_f32(su[g]);
                uint2 pg = wg2[g];
                uint2 pu = wu2[g];
                uint4 x0 = x4[g * 2u + 0u];
                uint4 x1 = x4[g * 2u + 1u];
                float dg = 0.0f;
                float du = 0.0f;
                float v0 = bf16_to_f32(ushort(x0.x)); float v1 = bf16_to_f32(ushort(x0.x >> 16u));
                float v2 = bf16_to_f32(ushort(x0.y)); float v3 = bf16_to_f32(ushort(x0.y >> 16u));
                float v4 = bf16_to_f32(ushort(x0.z)); float v5 = bf16_to_f32(ushort(x0.z >> 16u));
                float v6 = bf16_to_f32(ushort(x0.w)); float v7 = bf16_to_f32(ushort(x0.w >> 16u));
                dg += v0*FP4_E2M1[(pg.x>>0u)&0xFu] + v1*FP4_E2M1[(pg.x>>4u)&0xFu]
                    + v2*FP4_E2M1[(pg.x>>8u)&0xFu] + v3*FP4_E2M1[(pg.x>>12u)&0xFu]
                    + v4*FP4_E2M1[(pg.x>>16u)&0xFu] + v5*FP4_E2M1[(pg.x>>20u)&0xFu]
                    + v6*FP4_E2M1[(pg.x>>24u)&0xFu] + v7*FP4_E2M1[(pg.x>>28u)&0xFu];
                du += v0*FP4_E2M1[(pu.x>>0u)&0xFu] + v1*FP4_E2M1[(pu.x>>4u)&0xFu]
                    + v2*FP4_E2M1[(pu.x>>8u)&0xFu] + v3*FP4_E2M1[(pu.x>>12u)&0xFu]
                    + v4*FP4_E2M1[(pu.x>>16u)&0xFu] + v5*FP4_E2M1[(pu.x>>20u)&0xFu]
                    + v6*FP4_E2M1[(pu.x>>24u)&0xFu] + v7*FP4_E2M1[(pu.x>>28u)&0xFu];
                v0 = bf16_to_f32(ushort(x1.x)); v1 = bf16_to_f32(ushort(x1.x >> 16u));
                v2 = bf16_to_f32(ushort(x1.y)); v3 = bf16_to_f32(ushort(x1.y >> 16u));
                v4 = bf16_to_f32(ushort(x1.z)); v5 = bf16_to_f32(ushort(x1.z >> 16u));
                v6 = bf16_to_f32(ushort(x1.w)); v7 = bf16_to_f32(ushort(x1.w >> 16u));
                dg += v0*FP4_E2M1[(pg.y>>0u)&0xFu] + v1*FP4_E2M1[(pg.y>>4u)&0xFu]
                    + v2*FP4_E2M1[(pg.y>>8u)&0xFu] + v3*FP4_E2M1[(pg.y>>12u)&0xFu]
                    + v4*FP4_E2M1[(pg.y>>16u)&0xFu] + v5*FP4_E2M1[(pg.y>>20u)&0xFu]
                    + v6*FP4_E2M1[(pg.y>>24u)&0xFu] + v7*FP4_E2M1[(pg.y>>28u)&0xFu];
                du += v0*FP4_E2M1[(pu.y>>0u)&0xFu] + v1*FP4_E2M1[(pu.y>>4u)&0xFu]
                    + v2*FP4_E2M1[(pu.y>>8u)&0xFu] + v3*FP4_E2M1[(pu.y>>12u)&0xFu]
                    + v4*FP4_E2M1[(pu.y>>16u)&0xFu] + v5*FP4_E2M1[(pu.y>>20u)&0xFu]
                    + v6*FP4_E2M1[(pu.y>>24u)&0xFu] + v7*FP4_E2M1[(pu.y>>28u)&0xFu];
                ag += dg * scale_g;
                au += du * scale_u;
            }
            float gval = simd_sum(ag) * outer_g;
            float uval = simd_sum(au) * outer_u;
            if (lane == 0u) {
                uint route_idx = sorted_routes[base];
                float g_bf = bf16_to_f32(f32_to_bf16(gval));
                float u_bf = bf16_to_f32(f32_to_bf16(uval));
                act_out[ulong(route_idx) * ulong(p.intermediate_size) + out_row] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
            continue;
        }
        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint toks[8];
        for (uint ci = 0u; ci < chunk; ++ci) {
            toks[ci] = sorted_tokens[base + ci];
        }
        device const uint2 *wg2 = reinterpret_cast<device const uint2 *>(wg);
        device const uint2 *wu2 = reinterpret_cast<device const uint2 *>(wu);
        for (uint g = lane; g < groups; g += 32u) {
            float scale_g = fp8_e4m3_to_f32(sg[g]);
            float scale_u = fp8_e4m3_to_f32(su[g]);
            uint kb = g * 16u;
            uint2 pg = wg2[g];
            uint2 pu = wu2[g];
            for (uint ci = 0u; ci < chunk; ++ci) {
                device const uint4 *xr = reinterpret_cast<device const uint4 *>(
                    x_bf16 + ulong(toks[ci]) * ulong(p.hidden_size) + kb
                );
                uint4 x0 = xr[0];
                uint4 x1 = xr[1];
                float dg = 0.0f;
                float du = 0.0f;
                float v0 = bf16_to_f32(ushort(x0.x)); float v1 = bf16_to_f32(ushort(x0.x >> 16u));
                float v2 = bf16_to_f32(ushort(x0.y)); float v3 = bf16_to_f32(ushort(x0.y >> 16u));
                float v4 = bf16_to_f32(ushort(x0.z)); float v5 = bf16_to_f32(ushort(x0.z >> 16u));
                float v6 = bf16_to_f32(ushort(x0.w)); float v7 = bf16_to_f32(ushort(x0.w >> 16u));
                dg += v0*FP4_E2M1[(pg.x>>0u)&0xFu] + v1*FP4_E2M1[(pg.x>>4u)&0xFu]
                    + v2*FP4_E2M1[(pg.x>>8u)&0xFu] + v3*FP4_E2M1[(pg.x>>12u)&0xFu]
                    + v4*FP4_E2M1[(pg.x>>16u)&0xFu] + v5*FP4_E2M1[(pg.x>>20u)&0xFu]
                    + v6*FP4_E2M1[(pg.x>>24u)&0xFu] + v7*FP4_E2M1[(pg.x>>28u)&0xFu];
                du += v0*FP4_E2M1[(pu.x>>0u)&0xFu] + v1*FP4_E2M1[(pu.x>>4u)&0xFu]
                    + v2*FP4_E2M1[(pu.x>>8u)&0xFu] + v3*FP4_E2M1[(pu.x>>12u)&0xFu]
                    + v4*FP4_E2M1[(pu.x>>16u)&0xFu] + v5*FP4_E2M1[(pu.x>>20u)&0xFu]
                    + v6*FP4_E2M1[(pu.x>>24u)&0xFu] + v7*FP4_E2M1[(pu.x>>28u)&0xFu];
                v0 = bf16_to_f32(ushort(x1.x)); v1 = bf16_to_f32(ushort(x1.x >> 16u));
                v2 = bf16_to_f32(ushort(x1.y)); v3 = bf16_to_f32(ushort(x1.y >> 16u));
                v4 = bf16_to_f32(ushort(x1.z)); v5 = bf16_to_f32(ushort(x1.z >> 16u));
                v6 = bf16_to_f32(ushort(x1.w)); v7 = bf16_to_f32(ushort(x1.w >> 16u));
                dg += v0*FP4_E2M1[(pg.y>>0u)&0xFu] + v1*FP4_E2M1[(pg.y>>4u)&0xFu]
                    + v2*FP4_E2M1[(pg.y>>8u)&0xFu] + v3*FP4_E2M1[(pg.y>>12u)&0xFu]
                    + v4*FP4_E2M1[(pg.y>>16u)&0xFu] + v5*FP4_E2M1[(pg.y>>20u)&0xFu]
                    + v6*FP4_E2M1[(pg.y>>24u)&0xFu] + v7*FP4_E2M1[(pg.y>>28u)&0xFu];
                du += v0*FP4_E2M1[(pu.y>>0u)&0xFu] + v1*FP4_E2M1[(pu.y>>4u)&0xFu]
                    + v2*FP4_E2M1[(pu.y>>8u)&0xFu] + v3*FP4_E2M1[(pu.y>>12u)&0xFu]
                    + v4*FP4_E2M1[(pu.y>>16u)&0xFu] + v5*FP4_E2M1[(pu.y>>20u)&0xFu]
                    + v6*FP4_E2M1[(pu.y>>24u)&0xFu] + v7*FP4_E2M1[(pu.y>>28u)&0xFu];
                acc_g[ci] += dg * scale_g;
                acc_u[ci] += du * scale_u;
            }
        }
        for (uint ci = 0u; ci < chunk; ++ci) {
            float gval = simd_sum(acc_g[ci]) * outer_g;
            float uval = simd_sum(acc_u[ci]) * outer_u;
            if (lane == 0u) {
                uint route_idx = sorted_routes[base + ci];
                float g_bf = bf16_to_f32(f32_to_bf16(gval));
                float u_bf = bf16_to_f32(f32_to_bf16(uval));
                act_out[ulong(route_idx) * ulong(p.intermediate_size) + out_row] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
        }
    }
}

// Expert-grouped NVFP4 down_proj.
kernel void moe_nvfp4_down(
    device const ushort *act_bf16 [[buffer(0)]],      // [total_routes, I]
    device const uchar *w_down [[buffer(1)]],         // [E, D, I/2] NVFP4
    device const uchar *s_down [[buffer(2)]],         // [E, D, I/16] FP8 E4M3
    device const float *gs_down [[buffer(3)]],        // [E] FP32 weight_scale_2
    device const uint *active_experts [[buffer(4)]],
    device const uint *expert_offsets [[buffer(5)]],
    device const uint *sorted_routes [[buffer(6)]],
    device ushort *route_out [[buffer(7)]],           // [total_routes, D] BF16
    constant GroupedMoeParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint active_idx = tg_pos.y;
    uint out_row = tg_pos.x * 4u + simd_id;
    if (active_idx >= p.num_active_experts || out_row >= p.hidden_size) {
        return;
    }
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.intermediate_size / 16u;

    ulong row_w_off = (ulong(expert) * ulong(p.hidden_size) + ulong(out_row)) * ulong(p.intermediate_size / 2u);
    ulong row_s_off = (ulong(expert) * ulong(p.hidden_size) + ulong(out_row)) * ulong(groups);
    device const uchar *wd = w_down + row_w_off;
    device const uchar *sd = s_down + row_s_off;
    float outer_d = gs_down[expert];

    for (uint base = r_start; base < r_end; base += 8u) {
        uint chunk = min(8u, r_end - base);
        if (chunk == 1u) {
            device const uint4 *a4 = reinterpret_cast<device const uint4 *>(
                act_bf16 + ulong(sorted_routes[base]) * ulong(p.intermediate_size)
            );
            device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(wd);
            float ad = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float scale = fp8_e4m3_to_f32(sd[g]);
                uint2 pd = wd2[g];
                uint4 a0 = a4[g * 2u + 0u];
                uint4 a1 = a4[g * 2u + 1u];
                float dsum = bf16_to_f32(ushort(a0.x)) * FP4_E2M1[(pd.x>>0u)&0xFu]
                           + bf16_to_f32(ushort(a0.x >> 16u)) * FP4_E2M1[(pd.x>>4u)&0xFu]
                           + bf16_to_f32(ushort(a0.y)) * FP4_E2M1[(pd.x>>8u)&0xFu]
                           + bf16_to_f32(ushort(a0.y >> 16u)) * FP4_E2M1[(pd.x>>12u)&0xFu]
                           + bf16_to_f32(ushort(a0.z)) * FP4_E2M1[(pd.x>>16u)&0xFu]
                           + bf16_to_f32(ushort(a0.z >> 16u)) * FP4_E2M1[(pd.x>>20u)&0xFu]
                           + bf16_to_f32(ushort(a0.w)) * FP4_E2M1[(pd.x>>24u)&0xFu]
                           + bf16_to_f32(ushort(a0.w >> 16u)) * FP4_E2M1[(pd.x>>28u)&0xFu]
                           + bf16_to_f32(ushort(a1.x)) * FP4_E2M1[(pd.y>>0u)&0xFu]
                           + bf16_to_f32(ushort(a1.x >> 16u)) * FP4_E2M1[(pd.y>>4u)&0xFu]
                           + bf16_to_f32(ushort(a1.y)) * FP4_E2M1[(pd.y>>8u)&0xFu]
                           + bf16_to_f32(ushort(a1.y >> 16u)) * FP4_E2M1[(pd.y>>12u)&0xFu]
                           + bf16_to_f32(ushort(a1.z)) * FP4_E2M1[(pd.y>>16u)&0xFu]
                           + bf16_to_f32(ushort(a1.z >> 16u)) * FP4_E2M1[(pd.y>>20u)&0xFu]
                           + bf16_to_f32(ushort(a1.w)) * FP4_E2M1[(pd.y>>24u)&0xFu]
                           + bf16_to_f32(ushort(a1.w >> 16u)) * FP4_E2M1[(pd.y>>28u)&0xFu];
                ad += dsum * scale;
            }
            float val = simd_sum(ad) * outer_d;
            if (lane == 0u) {
                route_out[ulong(sorted_routes[base]) * ulong(p.hidden_size) + out_row] = f32_to_bf16(val);
            }
            continue;
        }
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint routes[8];
        for (uint ci = 0u; ci < chunk; ++ci) {
            routes[ci] = sorted_routes[base + ci];
        }
        device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(wd);
        for (uint g = lane; g < groups; g += 32u) {
            float scale = fp8_e4m3_to_f32(sd[g]);
            uint kb = g * 16u;
            uint2 pd = wd2[g];
            for (uint ci = 0u; ci < chunk; ++ci) {
                device const uint4 *ar = reinterpret_cast<device const uint4 *>(
                    act_bf16 + ulong(routes[ci]) * ulong(p.intermediate_size) + kb
                );
                uint4 a0 = ar[0];
                uint4 a1 = ar[1];
                float dsum = bf16_to_f32(ushort(a0.x)) * FP4_E2M1[(pd.x>>0u)&0xFu]
                           + bf16_to_f32(ushort(a0.x >> 16u)) * FP4_E2M1[(pd.x>>4u)&0xFu]
                           + bf16_to_f32(ushort(a0.y)) * FP4_E2M1[(pd.x>>8u)&0xFu]
                           + bf16_to_f32(ushort(a0.y >> 16u)) * FP4_E2M1[(pd.x>>12u)&0xFu]
                           + bf16_to_f32(ushort(a0.z)) * FP4_E2M1[(pd.x>>16u)&0xFu]
                           + bf16_to_f32(ushort(a0.z >> 16u)) * FP4_E2M1[(pd.x>>20u)&0xFu]
                           + bf16_to_f32(ushort(a0.w)) * FP4_E2M1[(pd.x>>24u)&0xFu]
                           + bf16_to_f32(ushort(a0.w >> 16u)) * FP4_E2M1[(pd.x>>28u)&0xFu]
                           + bf16_to_f32(ushort(a1.x)) * FP4_E2M1[(pd.y>>0u)&0xFu]
                           + bf16_to_f32(ushort(a1.x >> 16u)) * FP4_E2M1[(pd.y>>4u)&0xFu]
                           + bf16_to_f32(ushort(a1.y)) * FP4_E2M1[(pd.y>>8u)&0xFu]
                           + bf16_to_f32(ushort(a1.y >> 16u)) * FP4_E2M1[(pd.y>>12u)&0xFu]
                           + bf16_to_f32(ushort(a1.z)) * FP4_E2M1[(pd.y>>16u)&0xFu]
                           + bf16_to_f32(ushort(a1.z >> 16u)) * FP4_E2M1[(pd.y>>20u)&0xFu]
                           + bf16_to_f32(ushort(a1.w)) * FP4_E2M1[(pd.y>>24u)&0xFu]
                           + bf16_to_f32(ushort(a1.w >> 16u)) * FP4_E2M1[(pd.y>>28u)&0xFu];
                acc[ci] += dsum * scale;
            }
        }
        for (uint ci = 0u; ci < chunk; ++ci) {
            float val = simd_sum(acc[ci]) * outer_d;
            if (lane == 0u) {
                route_out[ulong(routes[ci]) * ulong(p.hidden_size) + out_row] = f32_to_bf16(val);
            }
        }
    }
}

// Expert-grouped MXFP8 (group_size=32, FP8 E4M3 weights + E8M0 scales) w13 + SoftcappedSwiGLU.
kernel void moe_mxfp8_w13_swiglu(
    device const ushort *x_bf16 [[buffer(0)]],
    device const uchar *w_gate [[buffer(1)]],         // [E, I, D] FP8 E4M3
    device const uchar *s_gate [[buffer(2)]],         // [E, I, D/32] E8M0
    device const uchar *w_up [[buffer(3)]],           // [E, I, D] FP8 E4M3
    device const uchar *s_up [[buffer(4)]],           // [E, I, D/32] E8M0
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
    uint out_row = tg_pos.x * 4u + simd_id;
    if (active_idx >= p.num_active_experts || out_row >= p.intermediate_size) {
        return;
    }
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.hidden_size / 32u;

    ulong row_w_off = (ulong(expert) * ulong(p.intermediate_size) + ulong(out_row)) * ulong(p.hidden_size);
    ulong row_s_off = (ulong(expert) * ulong(p.intermediate_size) + ulong(out_row)) * ulong(groups);
    device const uchar *wg = w_gate + row_w_off;
    device const uchar *sg = s_gate + row_s_off;
    device const uchar *wu = w_up + row_w_off;
    device const uchar *su = s_up + row_s_off;

    for (uint base = r_start; base < r_end; base += 8u) {
        uint chunk = min(8u, r_end - base);
        if (chunk == 1u) {
            device const uint4 *x4 = reinterpret_cast<device const uint4 *>(
                x_bf16 + ulong(sorted_tokens[base]) * ulong(p.hidden_size)
            );
            device const uint2 *wg2 = reinterpret_cast<device const uint2 *>(wg);
            device const uint2 *wu2 = reinterpret_cast<device const uint2 *>(wu);
            float ag = 0.0f;
            float au = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float scale_g = e8m0_to_f32(sg[g]);
                float scale_u = e8m0_to_f32(su[g]);
                float dg = 0.0f;
                float du = 0.0f;
                for (uint q = 0u; q < 4u; ++q) {
                    uint2 pg = wg2[g * 4u + q];
                    uint2 pu = wu2[g * 4u + q];
                    uint4 xp = x4[g * 4u + q];
                    float x0 = bf16_to_f32(ushort(xp.x)); float x1 = bf16_to_f32(ushort(xp.x >> 16u));
                    float x2 = bf16_to_f32(ushort(xp.y)); float x3 = bf16_to_f32(ushort(xp.y >> 16u));
                    float x4v = bf16_to_f32(ushort(xp.z)); float x5 = bf16_to_f32(ushort(xp.z >> 16u));
                    float x6 = bf16_to_f32(ushort(xp.w)); float x7 = bf16_to_f32(ushort(xp.w >> 16u));
                    dg += x0*fp8_e4m3_to_f32(uchar(pg.x>>0u)) + x1*fp8_e4m3_to_f32(uchar(pg.x>>8u))
                        + x2*fp8_e4m3_to_f32(uchar(pg.x>>16u)) + x3*fp8_e4m3_to_f32(uchar(pg.x>>24u))
                        + x4v*fp8_e4m3_to_f32(uchar(pg.y>>0u)) + x5*fp8_e4m3_to_f32(uchar(pg.y>>8u))
                        + x6*fp8_e4m3_to_f32(uchar(pg.y>>16u)) + x7*fp8_e4m3_to_f32(uchar(pg.y>>24u));
                    du += x0*fp8_e4m3_to_f32(uchar(pu.x>>0u)) + x1*fp8_e4m3_to_f32(uchar(pu.x>>8u))
                        + x2*fp8_e4m3_to_f32(uchar(pu.x>>16u)) + x3*fp8_e4m3_to_f32(uchar(pu.x>>24u))
                        + x4v*fp8_e4m3_to_f32(uchar(pu.y>>0u)) + x5*fp8_e4m3_to_f32(uchar(pu.y>>8u))
                        + x6*fp8_e4m3_to_f32(uchar(pu.y>>16u)) + x7*fp8_e4m3_to_f32(uchar(pu.y>>24u));
                }
                ag += dg * scale_g;
                au += du * scale_u;
            }
            float gval = simd_sum(ag);
            float uval = simd_sum(au);
            if (lane == 0u) {
                uint route_idx = sorted_routes[base];
                float g_bf = bf16_to_f32(f32_to_bf16(gval));
                float u_bf = bf16_to_f32(f32_to_bf16(uval));
                act_out[ulong(route_idx) * ulong(p.intermediate_size) + out_row] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
            continue;
        }
        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint toks[8];
        for (uint ci = 0u; ci < chunk; ++ci) {
            toks[ci] = sorted_tokens[base + ci];
        }
        device const uint2 *wg2 = reinterpret_cast<device const uint2 *>(wg);
        device const uint2 *wu2 = reinterpret_cast<device const uint2 *>(wu);
        for (uint g = lane; g < groups; g += 32u) {
            float scale_g = e8m0_to_f32(sg[g]);
            float scale_u = e8m0_to_f32(su[g]);
            for (uint q = 0u; q < 4u; ++q) {
                uint2 pg = wg2[g * 4u + q];
                uint2 pu = wu2[g * 4u + q];
                float g0 = fp8_e4m3_to_f32(uchar(pg.x>>0u)) * scale_g;
                float g1 = fp8_e4m3_to_f32(uchar(pg.x>>8u)) * scale_g;
                float g2 = fp8_e4m3_to_f32(uchar(pg.x>>16u)) * scale_g;
                float g3 = fp8_e4m3_to_f32(uchar(pg.x>>24u)) * scale_g;
                float g4 = fp8_e4m3_to_f32(uchar(pg.y>>0u)) * scale_g;
                float g5 = fp8_e4m3_to_f32(uchar(pg.y>>8u)) * scale_g;
                float g6 = fp8_e4m3_to_f32(uchar(pg.y>>16u)) * scale_g;
                float g7 = fp8_e4m3_to_f32(uchar(pg.y>>24u)) * scale_g;
                float u0 = fp8_e4m3_to_f32(uchar(pu.x>>0u)) * scale_u;
                float u1 = fp8_e4m3_to_f32(uchar(pu.x>>8u)) * scale_u;
                float u2 = fp8_e4m3_to_f32(uchar(pu.x>>16u)) * scale_u;
                float u3 = fp8_e4m3_to_f32(uchar(pu.x>>24u)) * scale_u;
                float u4 = fp8_e4m3_to_f32(uchar(pu.y>>0u)) * scale_u;
                float u5 = fp8_e4m3_to_f32(uchar(pu.y>>8u)) * scale_u;
                float u6 = fp8_e4m3_to_f32(uchar(pu.y>>16u)) * scale_u;
                float u7 = fp8_e4m3_to_f32(uchar(pu.y>>24u)) * scale_u;
                uint kb = g * 32u + q * 8u;
                for (uint ci = 0u; ci < chunk; ++ci) {
                    uint4 xp = *reinterpret_cast<device const uint4 *>(
                        x_bf16 + ulong(toks[ci]) * ulong(p.hidden_size) + kb
                    );
                    float x0 = bf16_to_f32(ushort(xp.x)); float x1 = bf16_to_f32(ushort(xp.x >> 16u));
                    float x2 = bf16_to_f32(ushort(xp.y)); float x3 = bf16_to_f32(ushort(xp.y >> 16u));
                    float x4v = bf16_to_f32(ushort(xp.z)); float x5 = bf16_to_f32(ushort(xp.z >> 16u));
                    float x6 = bf16_to_f32(ushort(xp.w)); float x7 = bf16_to_f32(ushort(xp.w >> 16u));
                    acc_g[ci] += x0*g0 + x1*g1 + x2*g2 + x3*g3 + x4v*g4 + x5*g5 + x6*g6 + x7*g7;
                    acc_u[ci] += x0*u0 + x1*u1 + x2*u2 + x3*u3 + x4v*u4 + x5*u5 + x6*u6 + x7*u7;
                }
            }
        }
        for (uint ci = 0u; ci < chunk; ++ci) {
            float gval = simd_sum(acc_g[ci]);
            float uval = simd_sum(acc_u[ci]);
            if (lane == 0u) {
                uint route_idx = sorted_routes[base + ci];
                float g_bf = bf16_to_f32(f32_to_bf16(gval));
                float u_bf = bf16_to_f32(f32_to_bf16(uval));
                act_out[ulong(route_idx) * ulong(p.intermediate_size) + out_row] =
                    f32_to_bf16(softcapped_swiglu_f32(u_bf, g_bf, p.gate_cap, p.up_cap));
            }
        }
    }
}

// Expert-grouped MXFP8 down_proj.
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
    uint out_row = tg_pos.x * 4u + simd_id;
    if (active_idx >= p.num_active_experts || out_row >= p.hidden_size) {
        return;
    }
    uint expert = active_experts[active_idx];
    uint r_start = expert_offsets[active_idx];
    uint r_end = expert_offsets[active_idx + 1u];
    uint groups = p.intermediate_size / 32u;

    ulong row_w_off = (ulong(expert) * ulong(p.hidden_size) + ulong(out_row)) * ulong(p.intermediate_size);
    ulong row_s_off = (ulong(expert) * ulong(p.hidden_size) + ulong(out_row)) * ulong(groups);
    device const uchar *wd = w_down + row_w_off;
    device const uchar *sd = s_down + row_s_off;

    for (uint base = r_start; base < r_end; base += 8u) {
        uint chunk = min(8u, r_end - base);
        if (chunk == 1u) {
            device const uint4 *a4 = reinterpret_cast<device const uint4 *>(
                act_bf16 + ulong(sorted_routes[base]) * ulong(p.intermediate_size)
            );
            device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(wd);
            float ad = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float scale = e8m0_to_f32(sd[g]);
                float dsum = 0.0f;
                for (uint q = 0u; q < 4u; ++q) {
                    uint2 pd = wd2[g * 4u + q];
                    uint4 ap = a4[g * 4u + q];
                    dsum += bf16_to_f32(ushort(ap.x)) * fp8_e4m3_to_f32(uchar(pd.x>>0u))
                          + bf16_to_f32(ushort(ap.x >> 16u)) * fp8_e4m3_to_f32(uchar(pd.x>>8u))
                          + bf16_to_f32(ushort(ap.y)) * fp8_e4m3_to_f32(uchar(pd.x>>16u))
                          + bf16_to_f32(ushort(ap.y >> 16u)) * fp8_e4m3_to_f32(uchar(pd.x>>24u))
                          + bf16_to_f32(ushort(ap.z)) * fp8_e4m3_to_f32(uchar(pd.y>>0u))
                          + bf16_to_f32(ushort(ap.z >> 16u)) * fp8_e4m3_to_f32(uchar(pd.y>>8u))
                          + bf16_to_f32(ushort(ap.w)) * fp8_e4m3_to_f32(uchar(pd.y>>16u))
                          + bf16_to_f32(ushort(ap.w >> 16u)) * fp8_e4m3_to_f32(uchar(pd.y>>24u));
                }
                ad += dsum * scale;
            }
            float val = simd_sum(ad);
            if (lane == 0u) {
                route_out[ulong(sorted_routes[base]) * ulong(p.hidden_size) + out_row] = f32_to_bf16(val);
            }
            continue;
        }
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint routes[8];
        for (uint ci = 0u; ci < chunk; ++ci) {
            routes[ci] = sorted_routes[base + ci];
        }
        device const uint2 *wd2 = reinterpret_cast<device const uint2 *>(wd);
        for (uint g = lane; g < groups; g += 32u) {
            float scale = e8m0_to_f32(sd[g]);
            for (uint q = 0u; q < 4u; ++q) {
                uint2 pd = wd2[g * 4u + q];
                float w0 = fp8_e4m3_to_f32(uchar(pd.x>>0u)) * scale;
                float w1 = fp8_e4m3_to_f32(uchar(pd.x>>8u)) * scale;
                float w2 = fp8_e4m3_to_f32(uchar(pd.x>>16u)) * scale;
                float w3 = fp8_e4m3_to_f32(uchar(pd.x>>24u)) * scale;
                float w4 = fp8_e4m3_to_f32(uchar(pd.y>>0u)) * scale;
                float w5 = fp8_e4m3_to_f32(uchar(pd.y>>8u)) * scale;
                float w6 = fp8_e4m3_to_f32(uchar(pd.y>>16u)) * scale;
                float w7 = fp8_e4m3_to_f32(uchar(pd.y>>24u)) * scale;
                uint kb = g * 32u + q * 8u;
                for (uint ci = 0u; ci < chunk; ++ci) {
                    uint4 ap = *reinterpret_cast<device const uint4 *>(
                        act_bf16 + ulong(routes[ci]) * ulong(p.intermediate_size) + kb
                    );
                    acc[ci] += bf16_to_f32(ushort(ap.x)) * w0
                             + bf16_to_f32(ushort(ap.x >> 16u)) * w1
                             + bf16_to_f32(ushort(ap.y)) * w2
                             + bf16_to_f32(ushort(ap.y >> 16u)) * w3
                             + bf16_to_f32(ushort(ap.z)) * w4
                             + bf16_to_f32(ushort(ap.z >> 16u)) * w5
                             + bf16_to_f32(ushort(ap.w)) * w6
                             + bf16_to_f32(ushort(ap.w >> 16u)) * w7;
                }
            }
        }
        for (uint ci = 0u; ci < chunk; ++ci) {
            float val = simd_sum(acc[ci]);
            if (lane == 0u) {
                route_out[ulong(routes[ci]) * ulong(p.hidden_size) + out_row] = f32_to_bf16(val);
            }
        }
    }
}

struct CombineRoutesParams {
    uint m;
    uint hidden_size;
    uint top_k;
};

// Deterministic FP32 weighted route combination: sum_{k=0..top_k-1} route_out[m, k, d] * weights[m, k].
kernel void moe_combine_routes(
    device const ushort *route_out [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device ushort *out_bf16 [[buffer(2)]],
    constant CombineRoutesParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint mi = gid.y;
    if (d >= p.hidden_size || mi >= p.m) {
        return;
    }
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint r_idx = mi * p.top_k + k;
        acc += bf16_to_f32(route_out[ulong(r_idx) * ulong(p.hidden_size) + d]) * weights[r_idx];
    }
    out_bf16[ulong(mi) * ulong(p.hidden_size) + d] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------
// 8. Embedding lookup + RMSNorm and Residual Add Utility
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 9. Fast Q4_0 GEMV (for quantized DSpark draft head & MarkovHead)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 10. Cross-Pass Message Bank Attention (for looped passes 2 and 3)
// ---------------------------------------------------------------------------

struct CrossPassParams {
    uint m;
    uint hidden_size;
    uint bank_len; // completed core blocks + last partial (<= 8)
    float eps;
};

// Computes normalized bank + 4 messages (attn, k, v, mlp) for one core layer.
// `bank_in` is [bank_len, m, D] FP32 (raw states); `queries` is [4, D] FP32;
// `out_msgs` is [4, m, D] FP32.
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
    uint qi = tg_pos.y; // 0..3
    if (mi >= p.m || qi >= 4u) {
        return;
    }
    threadgroup float inv_norms[8];
    threadgroup float scores[8];
    threadgroup float partial[8];
    float inv_sqrt_d = rsqrt(float(p.hidden_size));
    device const float *q_ptr = queries + ulong(qi) * ulong(p.hidden_size);

    for (uint s = 0u; s < p.bank_len; ++s) {
        device const float *src = bank_in + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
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
            inv_norms[s] = rsqrt(total / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_n = inv_norms[s];
        float dot = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            dot += q_ptr[d] * (src[d] * inv_n);
        }
        dot = simd_sum(dot);
        if (lane == 0u) partial[simd_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) total += partial[w];
            scores[s] = total * inv_sqrt_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float mx = scores[0];
        for (uint s = 1u; s < p.bank_len; ++s) mx = max(mx, scores[s]);
        float sum_e = 0.0f;
        for (uint s = 0u; s < p.bank_len; ++s) {
            scores[s] = exp(scores[s] - mx);
            sum_e += scores[s];
        }
        float inv_e = 1.0f / sum_e;
        for (uint s = 0u; s < p.bank_len; ++s) scores[s] *= inv_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = out_msgs + (ulong(qi) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.bank_len; ++s) {
            device const float *src = bank_in + (ulong(s) * ulong(p.m) + ulong(mi)) * ulong(p.hidden_size);
            acc += scores[s] * (src[d] * inv_norms[s]);
        }
        dst[d] = acc;
    }
}
