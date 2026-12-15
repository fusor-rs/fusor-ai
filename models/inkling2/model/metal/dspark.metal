#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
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

inline float round_bf16_f32(float val) {
    return bf16_to_f32(f32_to_bf16(val));
}

inline float softcap_f32(float val, float cap) {
    if (cap <= 0.0f) {
        return val;
    }
    return precise::tanh(val / cap) * cap;
}

inline float gumbel_noise(ulong seed, uint pos, uint vocab_idx) {
    ulong state = seed
        ^ (ulong(pos) * 0x9E3779B97F4A7C15ul)
        ^ (ulong(vocab_idx) * 0xBF58476D1CE4E5B9ul);
    state = (state ^ (state >> 30u)) * 0xBF58476D1CE4E5B9ul;
    state = (state ^ (state >> 27u)) * 0x94D049BB133111EBul;
    state ^= state >> 31u;
    float uniform = (float(state >> 41u) + 0.5f) * (1.0f / 8388608.0f);
    return -log(-log(uniform));
}

inline bool is_better_candidate(uint tok_a, float score_a, uint tok_b, float score_b) {
    return (score_a > score_b) || (score_a == score_b && tok_a < tok_b);
}

inline void insert_top4_with_logit(
    thread uint (&toks)[4],
    thread float (&scores)[4],
    thread float (&logits)[4],
    uint tok,
    float score,
    float logit
) {
    if (!is_better_candidate(tok, score, toks[3], scores[3])) {
        return;
    }
    toks[3] = tok;
    scores[3] = score;
    logits[3] = logit;
    for (int idx = 3; idx > 0; --idx) {
        if (is_better_candidate(toks[idx], scores[idx], toks[idx - 1], scores[idx - 1])) {
            uint tmp_tok = toks[idx - 1];
            float tmp_score = scores[idx - 1];
            float tmp_logit = logits[idx - 1];
            toks[idx - 1] = toks[idx];
            scores[idx - 1] = scores[idx];
            logits[idx - 1] = logits[idx];
            toks[idx] = tmp_tok;
            scores[idx] = tmp_score;
            logits[idx] = tmp_logit;
        }
    }
}

struct QuantizeQ4Params {
    uint rows;
    uint cols;
};

inline half4 unpack_q4x4_sym_half(uint pack16) {
    uint lo = (pack16 & 0x000Fu) | ((pack16 & 0x00F0u) << 12u) | 0x64006400u;
    uint hi = ((pack16 >> 8u) & 0x000Fu) | ((pack16 & 0xF000u) << 4u) | 0x64006400u;
    return as_type<half4>(uint2(lo, hi)) - half4(1032.0h);
}

kernel void dspark_quantize_bf16_to_q4(
    device const ushort* src [[buffer(0)]],
    device char* dst_w [[buffer(1)]],
    device half* dst_s [[buffer(2)]],
    constant QuantizeQ4Params& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint groups = p.cols / 32u;
    uint row = gid.y;
    uint group = gid.x * 4u + simd_id;
    if (row >= p.rows || group >= groups) {
        return;
    }
    float val = bf16_to_f32(src[row * p.cols + group * 32u + lane]);
    float max_abs = simd_max(fabs(val));
    half scale_h = half(max_abs / 127.0f);
    float scale = float(scale_h);
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int q = clamp(int(rint(val * inv)), -127, 127);
    dst_w[row * p.cols + group * 32u + lane] = char(q);
    if (lane == 0u) {
        dst_s[row * groups + group] = scale_h;
    }
}

kernel void dspark_quantize_bf16_to_q4_nibble(
    device const ushort* src [[buffer(0)]],
    device uchar* dst_w [[buffer(1)]],
    device half* dst_s [[buffer(2)]],
    constant QuantizeQ4Params& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint groups = p.cols / 32u;
    uint row = gid.y;
    uint group = gid.x * 4u + simd_id;
    if (row >= p.rows || group >= groups) {
        return;
    }
    float val = bf16_to_f32(src[row * p.cols + group * 32u + lane]);
    float max_abs = simd_max(fabs(val));
    half scale_h = half(max_abs / 7.0f);
    float scale = float(scale_h);
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint q = uint(clamp(int(rint(val * inv)), -7, 7) + 8);
    uint q_hi = simd_shuffle_down(q, 1u);
    if ((lane & 1u) == 0u) {
        dst_w[ulong(row) * ulong(p.cols >> 1u) + ulong(group) * 16ul + ulong(lane >> 1u)] =
            uchar((q & 0xFu) | ((q_hi & 0xFu) << 4u));
    }
    if (lane == 0u) {
        dst_s[ulong(row) * ulong(groups) + ulong(group)] = scale_h;
    }
}

struct FoldHiddenParams {
    uint vocab_size;
    uint hidden_size;
    uint rank;
};

kernel void dspark_fold_hidden_out_q4(
    device const ushort* lm_head [[buffer(0)]],
    device const float* proj_w [[buffer(1)]],
    device const float* proj_b [[buffer(2)]],
    device uchar* fold_q4_w [[buffer(3)]],
    device half* fold_q4_s [[buffer(4)]],
    device float* fold_bias [[buffer(5)]],
    constant FoldHiddenParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = gid;
    if (row >= p.vocab_size) {
        return;
    }
    threadgroup float lm_tile[256];
    threadgroup float bias_partials[8];

    float acc = 0.0f;
    float bias_acc = 0.0f;
    for (uint d_base = 0u; d_base < p.hidden_size; d_base += 256u) {
        uint d_idx = d_base + tid;
        float lm_val = (d_idx < p.hidden_size)
            ? bf16_to_f32(lm_head[row * p.hidden_size + d_idx])
            : 0.0f;
        lm_tile[tid] = lm_val;
        if (d_idx < p.hidden_size) {
            bias_acc += lm_val * proj_b[d_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tile_len = min(256u, p.hidden_size - d_base);
        if (tid < p.rank) {
            for (uint k = 0u; k < tile_len; ++k) {
                acc += lm_tile[k] * proj_w[(d_base + k) * p.rank + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float simd_b = simd_sum(bias_acc);
    if (lane == 0u) {
        bias_partials[simd_id] = simd_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total_b = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            total_b += bias_partials[s];
        }
        fold_bias[row] = total_b;
    }

    if (tid < p.rank) {
        float max_abs = simd_max(fabs(acc));
        half scale_h = half(max_abs / 7.0f);
        float scale = float(scale_h);
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        uint q = uint(clamp(int(rint(acc * inv)), -7, 7) + 8);
        uint q_hi = simd_shuffle_down(q, 1u);
        if ((lane & 1u) == 0u) {
            fold_q4_w[ulong(row) * ulong(p.rank >> 1u) + ulong(simd_id) * 16ul + ulong(lane >> 1u)] =
                uchar((q & 0xFu) | ((q_hi & 0xFu) << 4u));
        }
        if (lane == 0u) {
            fold_q4_s[ulong(row) * ulong(p.rank / 32u) + ulong(simd_id)] = scale_h;
        }
    }
}

struct DflareMixParams {
    uint num_tokens;
    uint num_taps;
    uint hidden;
    uint src_token_offset;
    float eps;
    float alpha[8];
};

kernel void dspark_dflare_mix(
    device const ushort* taps_bf16 [[buffer(0)]],
    device const ushort* norm_w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant DflareMixParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tok = gid;
    if (tok >= p.num_tokens) {
        return;
    }
    threadgroup float sq_partials[8];
    uint src_tok = p.src_token_offset + tok;
    float sq_acc = 0.0f;
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float mixed = 0.0f;
        for (uint tap = 0u; tap < p.num_taps; ++tap) {
            mixed += bf16_to_f32(taps_bf16[(src_tok * p.num_taps + tap) * p.hidden + d_idx])
                * p.alpha[tap];
        }
        sq_acc += mixed * mixed;
    }
    float simd_sq = simd_sum(sq_acc);
    if (lane == 0u) {
        sq_partials[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total_sq += sq_partials[s];
    }
    float inv_rms = rsqrt(total_sq / float(p.hidden) + p.eps);
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float mixed = 0.0f;
        for (uint tap = 0u; tap < p.num_taps; ++tap) {
            mixed += bf16_to_f32(taps_bf16[(src_tok * p.num_taps + tap) * p.hidden + d_idx])
                * p.alpha[tap];
        }
        float val = mixed * inv_rms * bf16_to_f32(norm_w[d_idx]);
        out_bf16[tok * p.hidden + d_idx] = f32_to_bf16(val);
    }
}

struct EmbedAnchorParams {
    uint anchor_token;
    uint block_size;
    uint hidden;
    float eps;
};

kernel void dspark_embed_anchor_and_masks(
    device const ushort* embed_tokens [[buffer(0)]],
    device const ushort* embed_norm [[buffer(1)]],
    device const ushort* mask_embed [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant EmbedAnchorParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = gid;
    if (row >= p.block_size) {
        return;
    }
    if (row > 0u) {
        for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
            out_bf16[row * p.hidden + d_idx] = mask_embed[d_idx];
        }
        return;
    }
    threadgroup float sq_partials[8];
    uint emb_base = p.anchor_token * p.hidden;
    float sq_acc = 0.0f;
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float val = bf16_to_f32(embed_tokens[emb_base + d_idx]);
        sq_acc += val * val;
    }
    float simd_sq = simd_sum(sq_acc);
    if (lane == 0u) {
        sq_partials[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total_sq += sq_partials[s];
    }
    float inv_rms = rsqrt(total_sq / float(p.hidden) + p.eps);
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float val = bf16_to_f32(embed_tokens[emb_base + d_idx])
            * inv_rms
            * bf16_to_f32(embed_norm[d_idx]);
        out_bf16[d_idx] = f32_to_bf16(val);
    }
}

struct AddRmsNormParams {
    uint rows;
    uint hidden;
    uint has_residual;
    float eps;
};

kernel void dspark_add_rmsnorm(
    device const ushort* x_in [[buffer(0)]],
    device const ushort* res_in [[buffer(1)]],
    device const ushort* gamma [[buffer(2)]],
    device ushort* res_out [[buffer(3)]],
    device ushort* normed_out [[buffer(4)]],
    constant AddRmsNormParams& p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = gid;
    if (row >= p.rows) {
        return;
    }
    threadgroup float sq_partials[8];
    uint base = row * p.hidden;
    float sq_acc = 0.0f;
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float summed = bf16_to_f32(x_in[base + d_idx]);
        if (p.has_residual != 0u) {
            summed += bf16_to_f32(res_in[base + d_idx]);
        }
        sq_acc += summed * summed;
    }
    float simd_sq = simd_sum(sq_acc);
    if (lane == 0u) {
        sq_partials[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total_sq += sq_partials[s];
    }
    float inv_rms = rsqrt(total_sq / float(p.hidden) + p.eps);
    for (uint d_idx = tid; d_idx < p.hidden; d_idx += 256u) {
        float summed = bf16_to_f32(x_in[base + d_idx]);
        if (p.has_residual != 0u) {
            summed += bf16_to_f32(res_in[base + d_idx]);
        }
        res_out[base + d_idx] = f32_to_bf16(summed);
        normed_out[base + d_idx] = f32_to_bf16(summed * inv_rms * bf16_to_f32(gamma[d_idx]));
    }
}

struct Q4GemmParams {
    uint rows;
    uint cols;
    uint inner;
    uint out_f32;
    uint x_row_offset;
};

kernel void dspark_q4_gemm_m8(
    device const ushort* x_in [[buffer(0)]],
    device const char* w_q4 [[buffer(1)]],
    device const half* w_scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32_buf [[buffer(4)]],
    constant Q4GemmParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m_base = gid.y * 8u;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint col = gid.x * 16u + simd_id * 4u + sub_row;
    if (m_base >= p.rows || col >= p.cols) {
        return;
    }
    uint m_count = min(8u, p.rows - m_base);
    uint groups = p.inner / 32u;
    uint k8 = p.inner >> 3u;

    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(
        w_q4 + ulong(col) * ulong(p.inner)
    );
    device const half* s_row = w_scales + ulong(col) * ulong(groups);
    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(
        x_in + ulong(p.x_row_offset + m_base) * ulong(p.inner)
    );

    uint c_max = m_count - 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = k_lane; g < groups; g += 8u) {
        float sc = float(s_row[g]);
        uint4 w_lo = w_u4[g * 2u];
        uint4 w_hi = w_u4[g * 2u + 1u];
        device const uint4* xb = x_u4 + g * 4u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

        float4 w0 = float4(as_type<char4>(w_lo.x));
        float4 w1 = float4(as_type<char4>(w_lo.y));
        uint4 xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(as_type<char4>(w_lo.z));
        w1 = float4(as_type<char4>(w_lo.w));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(as_type<char4>(w_hi.x));
        w1 = float4(as_type<char4>(w_hi.y));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(as_type<char4>(w_hi.z));
        w1 = float4(as_type<char4>(w_hi.w));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        a0 = fma(s0, sc, a0);
        a1 = fma(s1, sc, a1);
        a2 = fma(s2, sc, a2);
        a3 = fma(s3, sc, a3);
        a4 = fma(s4, sc, a4);
        a5 = fma(s5, sc, a5);
        a6 = fma(s6, sc, a6);
        a7 = fma(s7, sc, a7);
    }

    float acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (uint r = 0u; r < m_count; ++r) {
        float total = acc[r];
        total += simd_shuffle_xor(total, 1u);
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 4u);
        if (k_lane == 0u) {
            ulong out_idx = ulong(m_base + r) * ulong(p.cols) + col;
            if (p.out_f32 != 0u) {
                out_f32_buf[out_idx] = total;
            } else {
                out_bf16[out_idx] = f32_to_bf16(total);
            }
        }
    }
}

kernel void dspark_q4_nibble_gemm_m8(
    device const ushort* x_in [[buffer(0)]],
    device const uchar* w_q4 [[buffer(1)]],
    device const half* w_scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32_buf [[buffer(4)]],
    constant Q4GemmParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m_base = gid.y * 8u;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint col = gid.x * 16u + simd_id * 4u + sub_row;
    if (m_base >= p.rows || col >= p.cols) {
        return;
    }
    uint m_count = min(8u, p.rows - m_base);
    uint groups = p.inner / 32u;
    uint k8 = p.inner >> 3u;

    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(
        w_q4 + ulong(col) * ulong(p.inner >> 1u)
    );
    device const half* s_row = w_scales + ulong(col) * ulong(groups);
    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(
        x_in + ulong(p.x_row_offset + m_base) * ulong(p.inner)
    );

    uint c_max = m_count - 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = k_lane; g < groups; g += 8u) {
        float sc = float(s_row[g]);
        uint4 pack = w_u4[g];
        device const uint4* xb = x_u4 + g * 4u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

        float4 w0 = float4(unpack_q4x4_sym_half(pack.x));
        float4 w1 = float4(unpack_q4x4_sym_half(pack.x >> 16u));
        uint4 xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(unpack_q4x4_sym_half(pack.y));
        w1 = float4(unpack_q4x4_sym_half(pack.y >> 16u));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(unpack_q4x4_sym_half(pack.z));
        w1 = float4(unpack_q4x4_sym_half(pack.z >> 16u));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        w0 = float4(unpack_q4x4_sym_half(pack.w));
        w1 = float4(unpack_q4x4_sym_half(pack.w >> 16u));
        xb += 1u;
        xp = xb[0]; s0 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(1u, c_max) * k8]; s1 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(2u, c_max) * k8]; s2 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(3u, c_max) * k8]; s3 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(4u, c_max) * k8]; s4 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(5u, c_max) * k8]; s5 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(6u, c_max) * k8]; s6 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);
        xp = xb[min(7u, c_max) * k8]; s7 += dot(float4(as_type<bfloat4>(xp.xy)), w0) + dot(float4(as_type<bfloat4>(xp.zw)), w1);

        a0 = fma(s0, sc, a0);
        a1 = fma(s1, sc, a1);
        a2 = fma(s2, sc, a2);
        a3 = fma(s3, sc, a3);
        a4 = fma(s4, sc, a4);
        a5 = fma(s5, sc, a5);
        a6 = fma(s6, sc, a6);
        a7 = fma(s7, sc, a7);
    }

    float acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (uint r = 0u; r < m_count; ++r) {
        float total = acc[r];
        total += simd_shuffle_xor(total, 1u);
        total += simd_shuffle_xor(total, 2u);
        total += simd_shuffle_xor(total, 4u);
        if (k_lane == 0u) {
            ulong out_idx = ulong(m_base + r) * ulong(p.cols) + col;
            if (p.out_f32 != 0u) {
                out_f32_buf[out_idx] = total;
            } else {
                out_bf16[out_idx] = f32_to_bf16(total);
            }
        }
    }
}

struct QkNormRopeParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint pos_offset;
    uint cache_cap;
    uint write_kv_cache;
    float eps;
    float log_rope_theta;
};

kernel void dspark_qk_norm_rope_kv_write(
    device ushort* qk_buf [[buffer(0)]],
    device const ushort* v_in [[buffer(1)]],
    device const ushort* norm_w [[buffer(2)]],
    device ushort* k_cache [[buffer(3)]],
    device ushort* v_cache [[buffer(4)]],
    constant QkNormRopeParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = gid.x;
    uint tok = gid.y;
    if (head >= p.num_heads || tok >= p.num_tokens) {
        return;
    }
    uint half_dim = p.head_dim / 2u;
    threadgroup float sq_partials[2];

    uint in_base = (tok * p.num_heads + head) * p.head_dim;
    float x0 = 0.0f;
    float x1 = 0.0f;
    if (tid < half_dim) {
        x0 = bf16_to_f32(qk_buf[in_base + tid]);
        x1 = bf16_to_f32(qk_buf[in_base + tid + half_dim]);
    }
    float simd_sq = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) {
        sq_partials[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = sq_partials[0] + sq_partials[1];
    float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);

    if (tid >= half_dim) {
        return;
    }
    float n0 = x0 * inv_rms * bf16_to_f32(norm_w[tid]);
    float n1 = x1 * inv_rms * bf16_to_f32(norm_w[tid + half_dim]);
    float inv_freq = exp(-2.0f * float(tid) / float(p.head_dim) * p.log_rope_theta);
    float angle = float(p.pos_offset + tok) * inv_freq;
    float c_val = cos(angle);
    float s_val = sin(angle);
    ushort out0 = f32_to_bf16(n0 * c_val - n1 * s_val);
    ushort out1 = f32_to_bf16(n1 * c_val + n0 * s_val);

    if (p.write_kv_cache != 0u) {
        uint slot = (p.pos_offset + tok) % p.cache_cap;
        uint cache_base = (slot * p.num_heads + head) * p.head_dim;
        k_cache[cache_base + tid] = out0;
        k_cache[cache_base + tid + half_dim] = out1;
        v_cache[cache_base + tid] = v_in[in_base + tid];
        v_cache[cache_base + tid + half_dim] = v_in[in_base + tid + half_dim];
    } else {
        qk_buf[in_base + tid] = out0;
        qk_buf[in_base + tid + half_dim] = out1;
    }
}

struct BidirAttnParams {
    uint block_size;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint ctx_start;
    uint ctx_count;
    uint cache_cap;
    float scale;
};

kernel void dspark_bidir_attn(
    device const ushort* q_blk [[buffer(0)]],
    device const ushort* k_blk [[buffer(1)]],
    device const ushort* v_blk [[buffer(2)]],
    device const ushort* k_cache [[buffer(3)]],
    device const ushort* v_cache [[buffer(4)]],
    device ushort* attn_out [[buffer(5)]],
    constant BidirAttnParams& p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = gid.x;
    uint blk_q = gid.y;
    if (head >= p.num_heads || blk_q >= p.block_size) {
        return;
    }
    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    uint q_base = (blk_q * p.num_heads + head) * p.head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint u = 0u; u < 4u; ++u) {
        uint d_idx = u * 32u + lane;
        if (d_idx < p.head_dim) {
            q_reg[u] = bf16_to_f32(q_blk[q_base + d_idx]);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    uint total_keys = p.ctx_count + p.block_size;
    for (uint k_idx = simd_id; k_idx < total_keys; k_idx += 4u) {
        device const ushort* k_row;
        device const ushort* v_row;
        if (k_idx < p.ctx_count) {
            uint slot = (p.ctx_start + k_idx) % p.cache_cap;
            uint c_base = (slot * p.num_kv_heads + kv_head) * p.head_dim;
            k_row = k_cache + c_base;
            v_row = v_cache + c_base;
        } else {
            uint b_k = k_idx - p.ctx_count;
            uint b_base = (b_k * p.num_kv_heads + kv_head) * p.head_dim;
            k_row = k_blk + b_base;
            v_row = v_blk + b_base;
        }

        float dot_part = 0.0f;
        for (uint u = 0u; u < 4u; ++u) {
            uint d_idx = u * 32u + lane;
            if (d_idx < p.head_dim) {
                dot_part += q_reg[u] * bf16_to_f32(k_row[d_idx]);
            }
        }
        float score = simd_sum(dot_part) * p.scale;
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float weight = exp(score - m_new);
        l_i = l_i * alpha + weight;
        for (uint u = 0u; u < 4u; ++u) {
            uint d_idx = u * 32u + lane;
            if (d_idx < p.head_dim) {
                o_reg[u] = o_reg[u] * alpha + weight * bf16_to_f32(v_row[d_idx]);
            }
        }
        m_i = m_new;
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_out[4 * 128];
    if (lane == 0u) {
        tg_m[simd_id] = m_i;
        tg_l[simd_id] = l_i;
    }
    for (uint u = 0u; u < 4u; ++u) {
        uint d_idx = u * 32u + lane;
        if (d_idx < p.head_dim) {
            tg_out[simd_id * 128u + d_idx] = o_reg[u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float m_global = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float l_global = 0.0f;
        float acc_d = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_m[s] != -INFINITY) {
                float w_s = exp(tg_m[s] - m_global);
                l_global += w_s * tg_l[s];
                acc_d += w_s * tg_out[s * 128u + tid];
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        attn_out[q_base + tid] = f32_to_bf16(acc_d * inv_l);
    }
}

kernel void dspark_swiglu(
    device const ushort* gate [[buffer(0)]],
    device const ushort* up [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= count) {
        return;
    }
    float g_val = bf16_to_f32(gate[idx]);
    float u_val = bf16_to_f32(up[idx]);
    float silu_g = g_val / (1.0f + exp(-g_val));
    out[idx] = f32_to_bf16(silu_g * u_val);
}

struct MarkovContextParams {
    uint count;
    uint hidden;
    uint rank;
};

kernel void dspark_markov_context(
    device const ushort* block_normed [[buffer(0)]],
    device const ushort* f_rnn [[buffer(1)]],
    device const ushort* rnn_w [[buffer(2)]],
    device const ushort* rnn_b [[buffer(3)]],
    device float* ctx_out [[buffer(4)]],
    constant MarkovContextParams& p [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint out_dim = 3u * p.rank;
    uint col = gid.x * 4u + simd_id;
    uint step = gid.y;
    if (col >= out_dim || step >= p.count) {
        return;
    }
    uint rnn_cols = 2u * p.rank + 2u * p.hidden;
    uint w_base = col * rnn_cols + 2u * p.rank;
    uint x_base = (step + 1u) * p.hidden;
    float acc = 0.0f;
    for (uint d_idx = lane; d_idx < p.hidden; d_idx += 32u) {
        acc += bf16_to_f32(block_normed[x_base + d_idx]) * bf16_to_f32(rnn_w[w_base + d_idx]);
        acc += bf16_to_f32(f_rnn[d_idx]) * bf16_to_f32(rnn_w[w_base + p.hidden + d_idx]);
    }
    float total = simd_sum(acc) + bf16_to_f32(rnn_b[col]);
    if (lane == 0u) {
        ctx_out[step * out_dim + col] = total;
    }
}

struct MarkovStepParams {
    uint step_idx;
    uint hidden;
    uint rank;
    uint block_size;
};

kernel void dspark_markov_rnn_step(
    device const uint* step_tokens [[buffer(0)]],
    device const ushort* markov_w1 [[buffer(1)]],
    device const ushort* rnn_w [[buffer(2)]],
    device const float* ctx_f32 [[buffer(3)]],
    device ushort* state_bf16 [[buffer(4)]],
    device ushort* latent_bf16 [[buffer(5)]],
    constant MarkovStepParams& p [[buffer(6)]],
    uint beam [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint meta = p.block_size + 1u;
    uint b1_active = step_tokens[meta];
    uint b2_active = step_tokens[meta + 3u];
    if ((beam == 1u && b1_active == 0u) || (beam == 2u && b2_active == 0u)) {
        return;
    }
    threadgroup float tg_in[512];
    uint prev_tok = (beam == 0u)
        ? step_tokens[p.step_idx]
        : ((beam == 1u) ? step_tokens[meta + 2u] : step_tokens[meta + 5u]);
    ulong st_off = ulong(beam) * ulong(p.rank);
    if (tid < p.rank) {
        float prev_s = (p.step_idx == 0u) ? 0.0f : bf16_to_f32(state_bf16[st_off + tid]);
        tg_in[tid] = prev_s;
        tg_in[p.rank + tid] = bf16_to_f32(markov_w1[prev_tok * p.rank + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= p.rank) {
        return;
    }
    uint rnn_cols = 2u * p.rank + 2u * p.hidden;
    uint in_len = 2u * p.rank;
    uint out_dim = 3u * p.rank;
    float raw[3] = {0.0f, 0.0f, 0.0f};
    uint in4 = in_len >> 2u;
    threadgroup float4* tg_in4 = reinterpret_cast<threadgroup float4*>(tg_in);
    for (uint part = 0u; part < 3u; ++part) {
        uint row = part * p.rank + tid;
        device const uint2* w2 = reinterpret_cast<device const uint2*>(rnn_w + ulong(row) * ulong(rnn_cols));
        float acc = ctx_f32[p.step_idx * out_dim + row];
        for (uint k4 = 0u; k4 < in4; ++k4) {
            acc += dot(tg_in4[k4], float4(as_type<bfloat4>(w2[k4])));
        }
        raw[part] = round_bf16_f32(acc);
    }
    float gate = round_bf16_f32(1.0f / (1.0f + exp(-raw[0])));
    float cand = round_bf16_f32(precise::tanh(raw[1]));
    float next_state = round_bf16_f32(gate * tg_in[tid] + (1.0f - gate) * cand);
    float latent = precise::tanh(raw[2]);
    ushort next_bf16 = f32_to_bf16(next_state);
    state_bf16[st_off + tid] = next_bf16;
    latent_bf16[st_off + tid] = f32_to_bf16(latent);
    if (beam == 0u) {
        if (b1_active == 0u) {
            state_bf16[ulong(p.rank) + tid] = next_bf16;
        }
        if (b2_active == 0u) {
            state_bf16[ulong(2u * p.rank) + tid] = next_bf16;
        }
    }
}

struct MarkovLogitsParams {
    uint vocab_size;
    uint rank;
    uint step_idx;
    uint sampling_pos;
    float softcap;
    float temperature;
    uint seed_lo;
    uint seed_hi;
    uint num_tgs;
    uint block_size;
};

inline void update_lse_guarded(thread float& m_acc, thread float& l_acc, float val) {
    if (val > m_acc - 12.0f) {
        float nm = max(m_acc, val);
        l_acc = ((m_acc == -INFINITY) ? 0.0f : l_acc * exp(m_acc - nm)) + exp(val - nm);
        m_acc = nm;
    }
}

inline float inv_softcap(float target, float cap) {
    if (!isfinite(target)) {
        return -INFINITY;
    }
    if (cap <= 0.0f) {
        return target;
    }
    float u = target / cap;
    if (u <= -0.9999f) {
        return -INFINITY;
    }
    if (u >= 0.9999f) {
        return cap * 5.0f;
    }
    return cap * 0.5f * log((1.0f + u) / (1.0f - u));
}

inline void score_beam0_reg(
    uint vocab,
    float raw_val,
    float softcap,
    float temperature,
    float gumbel,
    thread uint (&toks)[4],
    thread float (&scores)[4],
    thread float (&logits)[4],
    thread float& m_acc,
    thread float& l_acc,
    thread float& raw_gate
) {
    if (temperature <= 0.0f) {
        if (raw_val < raw_gate) {
            return;
        }
        float capped = softcap_f32(raw_val, softcap);
        float cal = capped * 0.82f;
        float prev_m = m_acc;
        float prev_s3 = scores[3];
        insert_top4_with_logit(toks, scores, logits, vocab, capped, cal);
        update_lse_guarded(m_acc, l_acc, cal);
        if (isfinite(scores[3]) && (m_acc != prev_m || scores[3] != prev_s3)) {
            raw_gate = inv_softcap(min((m_acc - 12.0f) * (1.0f / 0.82f), scores[3]), softcap);
        }
        return;
    }
    float capped = softcap_f32(raw_val, softcap);
    float scaled = capped / temperature;
    float cal = scaled * 0.72f;
    insert_top4_with_logit(toks, scores, logits, vocab, scaled + gumbel, cal);
    update_lse_guarded(m_acc, l_acc, cal);
}

inline void score_beam_top1_reg(
    uint vocab,
    float raw_val,
    float softcap,
    float temperature,
    float gumbel,
    thread uint& best_tok,
    thread float& best_sc,
    thread float& best_lg,
    thread float& m_acc,
    thread float& l_acc,
    thread float& raw_gate
) {
    if (temperature <= 0.0f) {
        if (raw_val < raw_gate) {
            return;
        }
        float capped = softcap_f32(raw_val, softcap);
        float cal = capped * 0.82f;
        if (is_better_candidate(vocab, capped, best_tok, best_sc)) {
            best_tok = vocab;
            best_sc = capped;
            best_lg = cal;
        }
        float prev_m = m_acc;
        update_lse_guarded(m_acc, l_acc, cal);
        if (m_acc != prev_m) {
            raw_gate = inv_softcap((m_acc - 12.0f) * (1.0f / 0.82f), softcap);
        }
        return;
    }
    float capped = softcap_f32(raw_val, softcap);
    float scaled = capped / temperature;
    float cal = scaled * 0.72f;
    float sc = scaled + gumbel;
    if (is_better_candidate(vocab, sc, best_tok, best_sc)) {
        best_tok = vocab;
        best_sc = sc;
        best_lg = cal;
    }
    update_lse_guarded(m_acc, l_acc, cal);
}

kernel void dspark_markov_logits_top4(
    device const ushort* base_logits [[buffer(0)]],
    device const ushort* latent_bf16 [[buffer(1)]],
    device const uchar* fold_q4_w [[buffer(2)]],
    device const half* fold_q4_s [[buffer(3)]],
    device const float* fold_bias [[buffer(4)]],
    device uint* tg_top_tok [[buffer(5)]],
    device float* tg_top_score [[buffer(6)]],
    device const uint* step_tokens [[buffer(7)]],
    device float* tg_top_logit [[buffer(8)]],
    device float* tg_lse [[buffer(9)]],
    constant MarkovLogitsParams& p [[buffer(10)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint meta = p.block_size + 1u;
    bool b1_active = step_tokens[meta] != 0u;
    bool b2_active = step_tokens[meta + 3u] != 0u;
    alignas(16) threadgroup half4 lat_tile0[64];
    alignas(16) threadgroup half4 lat_tile1[64];
    alignas(16) threadgroup half4 lat_tile2[64];
    uint rank4 = p.rank >> 2u;
    if (tid < rank4) {
        uint g_i = tid >> 3u;
        uint p_i = tid & 7u;
        uint dst_i = p_i * 8u + g_i;
        device const uint2* lat2 = reinterpret_cast<device const uint2*>(latent_bf16);
        lat_tile0[dst_i] = half4(as_type<bfloat4>(lat2[tid]));
        if (b1_active) {
            lat_tile1[dst_i] = half4(as_type<bfloat4>(lat2[rank4 + tid]));
        }
        if (b2_active) {
            lat_tile2[dst_i] = half4(as_type<bfloat4>(lat2[2u * rank4 + tid]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32ul);
    uint groups = p.rank / 32u;
    uint sub_row = lane >> 3u;
    uint k_lane = lane & 7u;
    uint row_in_tg = simd_id * 4u + sub_row;
    bool active_group = k_lane < groups;

    device const uint4* fold_u4 = reinterpret_cast<device const uint4*>(fold_q4_w);
    ulong base_off = ulong(p.step_idx) * ulong(p.vocab_size);

    uint best_toks0[4] = {0u, 0u, 0u, 0u};
    float best_scores0[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float best_logits0[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float m0 = -INFINITY, e0 = 0.0f, gate0 = -INFINITY;

    uint tok1 = 0u, tok2 = 0u;
    float sc1 = -INFINITY, lg1 = -INFINITY, m1 = -INFINITY, e1 = 0.0f, gate1 = -INFINITY;
    float sc2 = -INFINITY, lg2 = -INFINITY, m2 = -INFINITY, e2 = 0.0f, gate2 = -INFINITY;

    uint v_start = gid * 256u;
    for (uint iter = 0u; iter < 16u; ++iter) {
        uint vocab = v_start + iter * 16u + row_in_tg;
        if (vocab >= p.vocab_size) {
            break;
        }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        if (active_group) {
            ulong g_idx = ulong(vocab) * ulong(groups) + k_lane;
            float sc = float(fold_q4_s[g_idx]);
            uint4 pack = fold_u4[g_idx];
            half raw0 = 0.0h, raw1 = 0.0h, raw2 = 0.0h;

            half4 q0 = unpack_q4x4_sym_half(pack.x);
            half4 q1 = unpack_q4x4_sym_half(pack.x >> 16u);
            raw0 += dot(lat_tile0[k_lane], q0) + dot(lat_tile0[8u + k_lane], q1);
            if (b1_active) raw1 += dot(lat_tile1[k_lane], q0) + dot(lat_tile1[8u + k_lane], q1);
            if (b2_active) raw2 += dot(lat_tile2[k_lane], q0) + dot(lat_tile2[8u + k_lane], q1);

            q0 = unpack_q4x4_sym_half(pack.y);
            q1 = unpack_q4x4_sym_half(pack.y >> 16u);
            raw0 += dot(lat_tile0[16u + k_lane], q0) + dot(lat_tile0[24u + k_lane], q1);
            if (b1_active) raw1 += dot(lat_tile1[16u + k_lane], q0) + dot(lat_tile1[24u + k_lane], q1);
            if (b2_active) raw2 += dot(lat_tile2[16u + k_lane], q0) + dot(lat_tile2[24u + k_lane], q1);

            q0 = unpack_q4x4_sym_half(pack.z);
            q1 = unpack_q4x4_sym_half(pack.z >> 16u);
            raw0 += dot(lat_tile0[32u + k_lane], q0) + dot(lat_tile0[40u + k_lane], q1);
            if (b1_active) raw1 += dot(lat_tile1[32u + k_lane], q0) + dot(lat_tile1[40u + k_lane], q1);
            if (b2_active) raw2 += dot(lat_tile2[32u + k_lane], q0) + dot(lat_tile2[40u + k_lane], q1);

            q0 = unpack_q4x4_sym_half(pack.w);
            q1 = unpack_q4x4_sym_half(pack.w >> 16u);
            raw0 += dot(lat_tile0[48u + k_lane], q0) + dot(lat_tile0[56u + k_lane], q1);
            if (b1_active) raw1 += dot(lat_tile1[48u + k_lane], q0) + dot(lat_tile1[56u + k_lane], q1);
            if (b2_active) raw2 += dot(lat_tile2[48u + k_lane], q0) + dot(lat_tile2[56u + k_lane], q1);

            acc0 = float(raw0) * sc;
            if (b1_active) acc1 = float(raw1) * sc;
            if (b2_active) acc2 = float(raw2) * sc;
        }
        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc0 += simd_shuffle_xor(acc0, 4u);
        if (b1_active) {
            acc1 += simd_shuffle_xor(acc1, 1u);
            acc1 += simd_shuffle_xor(acc1, 2u);
            acc1 += simd_shuffle_xor(acc1, 4u);
        }
        if (b2_active) {
            acc2 += simd_shuffle_xor(acc2, 1u);
            acc2 += simd_shuffle_xor(acc2, 2u);
            acc2 += simd_shuffle_xor(acc2, 4u);
        }
        if (k_lane == 0u) {
            float fb = fold_bias[vocab];
            float bl = bf16_to_f32(base_logits[base_off + vocab]);
            float gumbel = (p.temperature > 0.0f) ? gumbel_noise(seed, p.sampling_pos, vocab) : 0.0f;

            score_beam0_reg(
                vocab, bl + round_bf16_f32(acc0 + fb), p.softcap, p.temperature, gumbel,
                best_toks0, best_scores0, best_logits0, m0, e0, gate0
            );
            if (b1_active) {
                score_beam_top1_reg(
                    vocab, bl + round_bf16_f32(acc1 + fb), p.softcap, p.temperature, gumbel,
                    tok1, sc1, lg1, m1, e1, gate1
                );
            }
            if (b2_active) {
                score_beam_top1_reg(
                    vocab, bl + round_bf16_f32(acc2 + fb), p.softcap, p.temperature, gumbel,
                    tok2, sc2, lg2, m2, e2, gate2
                );
            }
        }
    }

    threadgroup uint b0_toks[64];
    threadgroup float b0_scores[64];
    threadgroup float b0_logits[64];
    threadgroup uint b12_toks[32];
    threadgroup float b12_scores[32];
    threadgroup float b12_logits[32];
    threadgroup float shared_m[48];
    threadgroup float shared_e[48];
    if (k_lane == 0u) {
        shared_m[row_in_tg] = m0;
        shared_e[row_in_tg] = e0;
        for (uint k = 0u; k < 4u; ++k) {
            b0_toks[row_in_tg * 4u + k] = best_toks0[k];
            b0_scores[row_in_tg * 4u + k] = best_scores0[k];
            b0_logits[row_in_tg * 4u + k] = best_logits0[k];
        }
        if (b1_active) {
            shared_m[16u + row_in_tg] = m1;
            shared_e[16u + row_in_tg] = e1;
            b12_toks[row_in_tg] = tok1;
            b12_scores[row_in_tg] = sc1;
            b12_logits[row_in_tg] = lg1;
        }
        if (b2_active) {
            shared_m[32u + row_in_tg] = m2;
            shared_e[32u + row_in_tg] = e2;
            b12_toks[16u + row_in_tg] = tok2;
            b12_scores[16u + row_in_tg] = sc2;
            b12_logits[16u + row_in_tg] = lg2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u || (b1_active && tid == 1u) || (b2_active && tid == 2u)) {
        uint beam = tid;
        uint dst_base = (beam * p.num_tgs + gid) * 4u;
        if (beam == 0u) {
            uint out_toks[4] = {0u, 0u, 0u, 0u};
            float out_scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float out_logits[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (uint idx = 0u; idx < 64u; ++idx) {
                if (isfinite(b0_scores[idx])) {
                    insert_top4_with_logit(
                        out_toks, out_scores, out_logits,
                        b0_toks[idx], b0_scores[idx], b0_logits[idx]
                    );
                }
            }
            for (uint k = 0u; k < 4u; ++k) {
                tg_top_tok[dst_base + k] = out_toks[k];
                tg_top_score[dst_base + k] = out_scores[k];
                tg_top_logit[dst_base + k] = out_logits[k];
            }
        } else {
            uint b_off = (beam - 1u) * 16u;
            uint best_t = 0u;
            float best_s = -INFINITY;
            float best_l = -INFINITY;
            for (uint r = 0u; r < 16u; ++r) {
                float sc = b12_scores[b_off + r];
                if (isfinite(sc) && is_better_candidate(b12_toks[b_off + r], sc, best_t, best_s)) {
                    best_t = b12_toks[b_off + r];
                    best_s = sc;
                    best_l = b12_logits[b_off + r];
                }
            }
            tg_top_tok[dst_base] = best_t;
            tg_top_score[dst_base] = best_s;
            tg_top_logit[dst_base] = best_l;
            for (uint k = 1u; k < 4u; ++k) {
                tg_top_tok[dst_base + k] = 0u;
                tg_top_score[dst_base + k] = -INFINITY;
                tg_top_logit[dst_base + k] = -INFINITY;
            }
        }
        float gm = -INFINITY;
        float ge = 0.0f;
        uint m_base = beam * 16u;
        for (uint r = 0u; r < 16u; ++r) {
            float rm = shared_m[m_base + r];
            float re = shared_e[m_base + r];
            if (re > 0.0f) {
                float nm = max(gm, rm);
                ge = ((gm == -INFINITY) ? 0.0f : ge * exp(gm - nm)) + re * exp(rm - nm);
                gm = nm;
            }
        }
        uint lse_idx = (beam * p.num_tgs + gid) * 2u;
        tg_lse[lse_idx] = gm;
        tg_lse[lse_idx + 1u] = ge;
    }
}

struct MarkovReduceParams {
    uint num_items;
    uint step_idx;
    uint block_size;
    uint count;
};

struct DSparkChoice {
    uint best_tok;
    uint alt1_tok;
    uint alt2_tok;
    uint beam1_tok;
    uint beam2_tok;
    uint beam1_fork_step;
    uint beam2_fork_step;
    uint beam2_fork_is_alt2;
    float best_prob;
    float alt1_prob;
    float alt2_prob;
    float beam1_prob;
    float beam2_prob;
    uint alt3_tok;
    float alt3_prob;
    uint _pad2;
};

inline void reduce_beam_top4_lse(
    device const uint* tg_top_tok,
    device const float* tg_top_score,
    device const float* tg_top_logit,
    device const float* tg_lse,
    uint beam,
    uint num_items,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup uint* shared_toks,
    threadgroup float* shared_scores,
    threadgroup float* shared_logits,
    threadgroup float* lse_m,
    threadgroup float* lse_e,
    thread uint (&top_toks)[4],
    thread float (&top_scores)[4],
    thread float (&top_logits)[4],
    thread float& log_z
) {
    uint base_item = beam * num_items;
    uint num_tgs = num_items >> 2u;
    uint local_toks[4] = {0u, 0u, 0u, 0u};
    float local_scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float local_logits[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint idx = tid; idx < num_items; idx += 128u) {
        float sc = tg_top_score[base_item + idx];
        if (isfinite(sc)) {
            insert_top4_with_logit(
                local_toks, local_scores, local_logits,
                tg_top_tok[base_item + idx], sc, tg_top_logit[base_item + idx]
            );
        }
    }
    for (uint k = 0u; k < 4u; ++k) {
        shared_toks[tid * 4u + k] = local_toks[k];
        shared_scores[tid * 4u + k] = local_scores[k];
        shared_logits[tid * 4u + k] = local_logits[k];
    }

    float my_m = -INFINITY;
    float my_e = 0.0f;
    for (uint g = tid; g < num_tgs; g += 128u) {
        uint off = (beam * num_tgs + g) * 2u;
        float gm = tg_lse[off];
        float ge = tg_lse[off + 1u];
        if (ge > 0.0f) {
            float nm = max(my_m, gm);
            my_e = ((my_m == -INFINITY) ? 0.0f : my_e * exp(my_m - nm)) + ge * exp(gm - nm);
            my_m = nm;
        }
    }
    float wm = simd_max(my_m);
    float we = simd_sum((my_e > 0.0f && wm != -INFINITY) ? (my_e * exp(my_m - wm)) : 0.0f);
    if (lane == 0u) {
        lse_m[simd_id] = wm;
        lse_e[simd_id] = we;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        uint sub_toks[4] = {0u, 0u, 0u, 0u};
        float sub_scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float sub_logits[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint base = tid * 32u;
        for (uint idx = base; idx < base + 32u; ++idx) {
            if (isfinite(shared_scores[idx])) {
                insert_top4_with_logit(
                    sub_toks, sub_scores, sub_logits,
                    shared_toks[idx], shared_scores[idx], shared_logits[idx]
                );
            }
        }
        for (uint k = 0u; k < 4u; ++k) {
            shared_toks[tid * 4u + k] = sub_toks[k];
            shared_scores[tid * 4u + k] = sub_scores[k];
            shared_logits[tid * 4u + k] = sub_logits[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint k = 0u; k < 4u; ++k) {
            top_toks[k] = 0u;
            top_scores[k] = -INFINITY;
            top_logits[k] = -INFINITY;
        }
        for (uint idx = 0u; idx < 64u; ++idx) {
            if (isfinite(shared_scores[idx])) {
                insert_top4_with_logit(
                    top_toks, top_scores, top_logits,
                    shared_toks[idx], shared_scores[idx], shared_logits[idx]
                );
            }
        }
        float gm = max(max(lse_m[0], lse_m[1]), max(lse_m[2], lse_m[3]));
        float ge = 0.0f;
        for (uint w = 0u; w < 4u; ++w) {
            if (lse_e[w] > 0.0f) {
                ge += lse_e[w] * exp(lse_m[w] - gm);
            }
        }
        log_z = (ge > 0.0f) ? (gm + log(ge)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float prob_from_logz(float logit, float log_z) {
    if (!isfinite(logit)) {
        return 0.0f;
    }
    return clamp(exp(clamp(logit - log_z, -30.0f, 0.0f)), 0.0f, 0.995f);
}

kernel void dspark_markov_reduce_top2(
    device const uint* tg_top_tok [[buffer(0)]],
    device const float* tg_top_score [[buffer(1)]],
    device uint* step_tokens [[buffer(2)]],
    device DSparkChoice* choices_out [[buffer(3)]],
    device const float* tg_top_logit [[buffer(4)]],
    device const float* tg_lse [[buffer(5)]],
    constant MarkovReduceParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint shared_toks[128 * 4];
    threadgroup float shared_scores[128 * 4];
    threadgroup float shared_logits[128 * 4];
    threadgroup float lse_m[4];
    threadgroup float lse_e[4];
    uint meta = p.block_size + 1u;
    bool b1_active = step_tokens[meta] != 0u;
    bool b2_active = step_tokens[meta + 3u] != 0u;

    uint top0_toks[4];
    float top0_scores[4];
    float top0_logits[4];
    float log_z0 = 0.0f;
    reduce_beam_top4_lse(
        tg_top_tok, tg_top_score, tg_top_logit, tg_lse, 0u, p.num_items,
        tid, simd_id, lane, shared_toks, shared_scores, shared_logits, lse_m, lse_e,
        top0_toks, top0_scores, top0_logits, log_z0
    );

    uint top1_toks[4] = {0u, 0u, 0u, 0u};
    float top1_scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float top1_logits[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float log_z1 = 0.0f;
    if (b1_active) {
        reduce_beam_top4_lse(
            tg_top_tok, tg_top_score, tg_top_logit, tg_lse, 1u, p.num_items,
            tid, simd_id, lane, shared_toks, shared_scores, shared_logits, lse_m, lse_e,
            top1_toks, top1_scores, top1_logits, log_z1
        );
    }

    uint top2_toks[4] = {0u, 0u, 0u, 0u};
    float top2_scores[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float top2_logits[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float log_z2 = 0.0f;
    if (b2_active) {
        reduce_beam_top4_lse(
            tg_top_tok, tg_top_score, tg_top_logit, tg_lse, 2u, p.num_items,
            tid, simd_id, lane, shared_toks, shared_scores, shared_logits, lse_m, lse_e,
            top2_toks, top2_scores, top2_logits, log_z2
        );
    }

    if (tid == 0u) {
        float best_p = prob_from_logz(top0_logits[0], log_z0);
        float alt1_p = prob_from_logz(top0_logits[1], log_z0);
        float alt2_p = prob_from_logz(top0_logits[2], log_z0);

        DSparkChoice choice;
        choice.best_tok = top0_toks[0];
        choice.alt1_tok = top0_toks[1];
        choice.alt2_tok = top0_toks[2];
        choice.beam1_tok = 0u;
        choice.beam2_tok = 0u;
        choice.beam1_fork_step = 0xFFFFFFFFu;
        choice.beam2_fork_step = 0xFFFFFFFFu;
        choice.beam2_fork_is_alt2 = 0u;
        choice.best_prob = best_p;
        choice.alt1_prob = alt1_p;
        choice.alt2_prob = alt2_p;
        choice.beam1_prob = 0.0f;
        choice.beam2_prob = 0.0f;
        choice.alt3_tok = top0_toks[3];
        choice.alt3_prob = prob_from_logz(top0_logits[3], log_z0);
        choice._pad2 = 0u;
        step_tokens[p.step_idx + 1u] = top0_toks[0];

        bool can_fork = (p.step_idx + 1u) < p.count;
        if (b1_active) {
            choice.beam1_tok = top1_toks[0];
            choice.beam1_prob = prob_from_logz(top1_logits[0], log_z1);
            choice.beam1_fork_step = step_tokens[meta + 1u];
            step_tokens[meta + 2u] = top1_toks[0];
        } else if (can_fork && top0_toks[1] != top0_toks[0] && alt1_p >= 0.08f) {
            step_tokens[meta] = 1u;
            step_tokens[meta + 1u] = p.step_idx;
            step_tokens[meta + 2u] = top0_toks[1];
            if (!b2_active && top0_toks[2] != top0_toks[0] && top0_toks[2] != top0_toks[1] && alt2_p >= 0.08f) {
                step_tokens[meta + 3u] = 1u;
                step_tokens[meta + 4u] = p.step_idx;
                step_tokens[meta + 5u] = top0_toks[2];
                step_tokens[meta + 6u] = 1u;
            }
        }
        if (b2_active) {
            choice.beam2_tok = top2_toks[0];
            choice.beam2_prob = prob_from_logz(top2_logits[0], log_z2);
            choice.beam2_fork_step = step_tokens[meta + 4u];
            choice.beam2_fork_is_alt2 = step_tokens[meta + 6u];
            step_tokens[meta + 5u] = top2_toks[0];
        } else if (b1_active && can_fork && top0_toks[1] != top0_toks[0] && alt1_p >= 0.08f) {
            step_tokens[meta + 3u] = 1u;
            step_tokens[meta + 4u] = p.step_idx;
            step_tokens[meta + 5u] = top0_toks[1];
            step_tokens[meta + 6u] = 0u;
        }
        choices_out[p.step_idx] = choice;
    }
}
