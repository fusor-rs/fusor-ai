//! Independent CPU FP32 reference implementation of Inkling 2 Mini's exact
//! forward pass (`language.py`), used to verify GPU kernel & engine parity.

use crate::config::TextConfig;
use crate::float16::{bf16_to_f32, f32_to_bf16};
use crate::weights::{HostExperts, HostLayer, HostModel};

const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn bf(bits: u16) -> f32 {
    bf16_to_f32(bits)
}

fn round_bf16(val: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(val))
}

fn fp8_e4m3(bits: u8) -> f32 {
    let sign = if (bits >> 7) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0xF) as i32;
    let mant = (bits & 0x7) as f32;
    if exp == 0 {
        return sign * (mant / 512.0);
    }
    if exp == 15 && (bits & 0x7) == 7 {
        return f32::NAN;
    }
    sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
}

fn e8m0(bits: u8) -> f32 {
    if bits == 255 {
        return f32::NAN;
    }
    2.0f32.powi(i32::from(bits) - 127)
}

pub struct CpuVisitCache {
    pub keys: Vec<Vec<f32>>,
    pub vals: Vec<Vec<f32>>,
    pub conv: [Vec<Vec<f32>>; 4],
}

impl CpuVisitCache {
    fn new(config: &TextConfig) -> Self {
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let conv_len = config.sconv_kernel_size - 1;
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            conv: [
                vec![vec![0.0; kv_dim]; conv_len],
                vec![vec![0.0; kv_dim]; conv_len],
                vec![vec![0.0; config.hidden_size]; conv_len],
                vec![vec![0.0; config.hidden_size]; conv_len],
            ],
        }
    }
}

pub struct CpuReferenceState {
    pub visits: Vec<CpuVisitCache>,
}

impl CpuReferenceState {
    pub fn new(config: &TextConfig) -> Self {
        let visits = config
            .layer_visits()
            .into_iter()
            .map(|_| CpuVisitCache::new(config))
            .collect();
        Self { visits }
    }
}

/// Runs one token through the full looped Inkling 2 Mini model on CPU in FP32,
/// returning `(normalized_final_hidden, softcapped_logits)`.
pub fn forward_token_cpu(
    model: &HostModel,
    state: &mut CpuReferenceState,
    token: u32,
) -> (Vec<f32>, Vec<f32>) {
    let text = &model.config.text_config;
    let visits = text.layer_visits();
    let mut cur = embed_token(model, token);
    let mut blocks: Vec<Vec<f32>> = Vec::new();
    let mut prelude = Vec::new();
    let mut prelude_blocks: Vec<Vec<f32>> = Vec::new();
    let mut bank: Option<Vec<Vec<f32>>> = None;

    for (visit_idx, &layer_idx) in visits.iter().enumerate() {
        if let Some(looped) = &text.loop_config
            && layer_idx == looped.core_start
        {
            if visit_idx == layer_idx {
                prelude = cur.clone();
                prelude_blocks = blocks.clone();
            } else {
                bank = Some(build_normed_bank(
                    &blocks,
                    &prelude_blocks,
                    &cur,
                    text.rms_norm_eps,
                ));
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
        }
        let messages = compute_cross_pass_messages(model, bank.as_deref(), layer_idx);
        cur = forward_layer(
            (text, &model.layers[layer_idx]),
            &cur,
            &mut blocks,
            &mut state.visits[visit_idx],
            messages.as_ref().map(|msgs| msgs.as_slice()),
        );
    }
    compute_final_logits(model, &blocks, &cur)
}

fn build_normed_bank(
    blocks: &[Vec<f32>],
    prelude_blocks: &[Vec<f32>],
    cur: &[f32],
    eps: f32,
) -> Vec<Vec<f32>> {
    let mut raw: Vec<Vec<f32>> = blocks[prelude_blocks.len() + 1..].to_vec();
    raw.push(cur.to_vec());
    raw.iter().map(|vec| rms_norm_no_gamma(vec, eps)).collect()
}

fn compute_final_logits(
    model: &HostModel,
    blocks: &[Vec<f32>],
    cur: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let text = &model.config.text_config;
    let hidden = text.hidden_size;
    let final_h = attention_residual(
        blocks,
        cur,
        &model.final_input_query,
        text.attn_res_normalize_values,
        text.rms_norm_eps,
    );
    let normed: Vec<f32> = rms_norm_bf16(&final_h, &model.final_norm, text.rms_norm_eps);
    let unpadded = text.unpadded_vocab();
    let cap = text.final_logit_softcapping;
    let logits = (0..unpadded)
        .map(|vocab_idx| {
            let row = &model.lm_head[vocab_idx * hidden..(vocab_idx + 1) * hidden];
            let dot: f32 = row.iter().zip(&normed).map(|(&wb, &hv)| bf(wb) * hv).sum();
            if cap > 0.0 {
                (dot / cap).tanh() * cap
            } else {
                dot
            }
        })
        .collect();
    (normed, logits)
}

fn embed_token(model: &HostModel, token: u32) -> Vec<f32> {
    let text = &model.config.text_config;
    let start = token as usize * text.hidden_size;
    let raw: Vec<f32> = model.embed_tokens[start..start + text.hidden_size]
        .iter()
        .map(|&bits| bf(bits))
        .collect();
    rms_norm_bf16(&raw, &model.embed_norm, text.rms_norm_eps)
}

fn compute_cross_pass_messages(
    model: &HostModel,
    bank: Option<&[Vec<f32>]>,
    layer_idx: usize,
) -> Option<[Vec<f32>; 4]> {
    let bank = bank?;
    let looped = model.config.text_config.loop_config.as_ref()?;
    if layer_idx >= looped.core_end {
        return None;
    }
    let width = model.config.text_config.hidden_size;
    let queries = model.message_queries.as_ref()?;
    let base = (layer_idx - looped.core_start) * 4 * width;
    let inv_sqrt = (width as f32).sqrt().recip();
    let mut out = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (qi, slot) in out.iter_mut().enumerate() {
        let query = &queries[base + qi * width..base + (qi + 1) * width];
        let scores: Vec<f32> = bank
            .iter()
            .map(|vec| dot_f32(query, vec) * inv_sqrt)
            .collect();
        let weights = softmax(&scores);
        let mut msg = vec![0.0f32; width];
        for (weight, vec) in weights.iter().zip(bank) {
            for (dst, &val) in msg.iter_mut().zip(vec) {
                *dst += weight * val;
            }
        }
        *slot = msg;
    }
    Some(out)
}

fn forward_layer(
    model: (&TextConfig, &HostLayer),
    input: &[f32],
    blocks: &mut Vec<Vec<f32>>,
    cache: &mut CpuVisitCache,
    messages: Option<&[Vec<f32>]>,
) -> Vec<f32> {
    let (text, layer) = model;
    let width = text.hidden_size;
    let mixed = match &layer.attn_res_query {
        None => vec![input.to_vec()],
        Some(queries) => {
            let num_q = queries.len() / width;
            (0..num_q)
                .map(|qi| {
                    attention_residual(
                        blocks,
                        input,
                        &queries[qi * width..(qi + 1) * width],
                        text.attn_res_normalize_values,
                        text.rms_norm_eps,
                    )
                })
                .collect()
        }
    };
    let mut parts = [
        mixed[0].clone(),
        mixed[1.min(mixed.len() - 1)].clone(),
        mixed[2.min(mixed.len() - 1)].clone(),
    ];
    if let (Some(ctrls), Some(msgs)) = (&layer.controllers, messages) {
        for idx in 0..3 {
            parts[idx] = apply_controller(&parts[idx], &msgs[idx], &ctrls[idx], text.rms_norm_eps);
        }
    }
    let q_in = rms_norm_bf16(&parts[0], &layer.q_norm, text.rms_norm_eps);
    let k_in = rms_norm_bf16(&parts[1], &layer.k_norm, text.rms_norm_eps);
    let v_in = rms_norm_bf16(&parts[2], &layer.v_norm, text.rms_norm_eps);

    let attn = forward_attention(text, layer, (&q_in, &k_in, &v_in), cache);
    let mut residual = apply_short_conv(&attn, &layer.attn_sconv, &mut cache.conv[2]);
    if layer.is_block_boundary {
        blocks.push(input.to_vec());
    } else {
        for (dst, &src) in residual.iter_mut().zip(input) {
            *dst += src;
        }
    }
    let mut hidden = attention_residual(
        blocks,
        &residual,
        &layer.mlp_res_query,
        text.attn_res_normalize_values,
        text.rms_norm_eps,
    );
    if let (Some(ctrls), Some(msgs)) = (&layer.controllers, messages) {
        hidden = apply_controller(&hidden, &msgs[3], &ctrls[3], text.rms_norm_eps);
    }
    let mlp_in = rms_norm_bf16(&hidden, &layer.post_attn_norm, text.rms_norm_eps);
    let mlp = forward_moe(text, layer, &mlp_in);
    let mlp_conv = apply_short_conv(&mlp, &layer.mlp_sconv, &mut cache.conv[3]);
    residual
        .iter()
        .zip(&mlp_conv)
        .map(|(&res, &add)| round_bf16(res + add))
        .collect()
}

fn forward_attention(
    text: &TextConfig,
    layer: &HostLayer,
    inputs: (&[f32], &[f32], &[f32]),
    cache: &mut CpuVisitCache,
) -> Vec<f32> {
    let (q_in, k_in, v_in) = inputs;
    let q_dim = text.num_attention_heads * text.head_dim;
    let kv_dim = text.num_key_value_heads * text.head_dim;
    let r_dim = text.num_attention_heads * text.d_rel;
    let pos = cache.keys.len();

    let mut q_vec = linear_bf16(q_in, &layer.q_proj, q_dim);
    let k_raw = linear_bf16(k_in, &layer.k_proj, kv_dim);
    let v_raw = linear_bf16(v_in, &layer.v_proj, kv_dim);
    let mut r_vec = linear_bf16(q_in, &layer.r_proj, r_dim);
    let gate = linear_bf16(q_in, &layer.gate_proj, q_dim);
    let sinks = linear_bf16(q_in, &layer.sink_proj, text.num_attention_heads);

    let (mut k_vec, mut v_vec) = apply_kv_convs(text, layer, (&k_raw, &v_raw, k_in, v_in), cache);
    prepare_qkvr(
        text,
        layer,
        pos,
        (&mut q_vec, &mut r_vec, &mut k_vec, &mut v_vec),
    );
    cache.keys.push(k_vec);
    cache.vals.push(v_vec);

    let attn_out = attend_with_relbias_sink(text, layer, (&q_vec, &r_vec, &sinks, &gate), cache);
    linear_bf16(&attn_out, &layer.o_proj, text.hidden_size)
}

fn apply_kv_convs(
    text: &TextConfig,
    layer: &HostLayer,
    inputs: (&[f32], &[f32], &[f32], &[f32]),
    cache: &mut CpuVisitCache,
) -> (Vec<f32>, Vec<f32>) {
    let (k_raw, v_raw, k_in, v_in) = inputs;
    if layer.is_sliding {
        return (
            apply_short_conv(k_raw, &layer.k_sconv_static, &mut cache.conv[0]),
            apply_short_conv(v_raw, &layer.v_sconv_static, &mut cache.conv[1]),
        );
    }
    let k_proj = layer.k_sconv_proj.as_deref().expect("global k_sconv proj");
    let v_proj = layer.v_sconv_proj.as_deref().expect("global v_sconv proj");
    (
        apply_dyn_conv(
            (k_raw, k_in),
            (&layer.k_sconv_static, k_proj),
            text,
            &mut cache.conv[0],
        ),
        apply_dyn_conv(
            (v_raw, v_in),
            (&layer.v_sconv_static, v_proj),
            text,
            &mut cache.conv[1],
        ),
    )
}

fn prepare_qkvr(
    text: &TextConfig,
    layer: &HostLayer,
    pos: usize,
    vecs: (&mut [f32], &mut [f32], &mut [f32], &mut [f32]),
) {
    let (q_vec, r_vec, k_vec, v_vec) = vecs;
    let tau = if layer.is_sliding {
        1.0
    } else {
        text.log_scaling_n_floor.map_or(1.0, |floor| {
            let ratio = ((pos + 1) as f32 / floor).max(1.0);
            1.0 + text.log_scaling_alpha * ratio.ln()
        })
    };
    for head in 0..text.num_attention_heads {
        let qs = head * text.head_dim..(head + 1) * text.head_dim;
        l2_clip_inplace(
            &mut q_vec[qs.clone()],
            Some(&layer.q_scale[qs.clone()]),
            text.qk_l2_clip_threshold,
        );
        let rs = head * text.d_rel..(head + 1) * text.d_rel;
        l2_clip_inplace(
            &mut r_vec[rs.clone()],
            Some(&layer.rel_scale[rs.clone()]),
            text.rel_l2_clip_threshold,
        );
        if !layer.is_sliding {
            q_vec[qs]
                .iter_mut()
                .for_each(|val| *val = round_bf16(*val * tau));
            r_vec[rs]
                .iter_mut()
                .for_each(|val| *val = round_bf16(*val * tau));
        }
    }
    for head in 0..text.num_key_value_heads {
        let ks = head * text.head_dim..(head + 1) * text.head_dim;
        l2_clip_inplace(&mut k_vec[ks.clone()], None, text.qk_l2_clip_threshold);
        if text.use_value_norm_no_gamma {
            let normed = rms_norm_no_gamma(&v_vec[ks.clone()], text.rms_norm_eps);
            for (dst, val) in v_vec[ks].iter_mut().zip(normed) {
                *dst = round_bf16(val);
            }
        }
    }
}

fn attend_with_relbias_sink(
    text: &TextConfig,
    layer: &HostLayer,
    inputs: (&[f32], &[f32], &[f32], &[f32]),
    cache: &CpuVisitCache,
) -> Vec<f32> {
    let (q_vec, r_vec, sinks, gate) = inputs;
    let seq_len = cache.keys.len();
    let pos = seq_len - 1;
    let k_start = if layer.is_sliding {
        seq_len.saturating_sub(text.sliding_window_size)
    } else {
        0
    };
    let scale = (text.head_dim as f32).sqrt().recip();
    let ratio = text.num_attention_heads / text.num_key_value_heads;
    let mut out = vec![0.0f32; text.num_attention_heads * text.head_dim];

    for head in 0..text.num_attention_heads {
        let kv_h = head / ratio;
        let q_head = &q_vec[head * text.head_dim..(head + 1) * text.head_dim];
        let r_head = &r_vec[head * text.d_rel..(head + 1) * text.d_rel];
        let mut scores = Vec::with_capacity(seq_len - k_start + 1);
        for (k_pos, key_row) in cache.keys.iter().enumerate().take(seq_len).skip(k_start) {
            let k_head = &key_row[kv_h * text.head_dim..(kv_h + 1) * text.head_dim];
            let mut score = dot_f32(q_head, k_head) * scale;
            let dist = pos - k_pos;
            if dist < text.rel_extent {
                let rel: f32 = r_head
                    .iter()
                    .enumerate()
                    .map(|(dim, &rv)| rv * bf(layer.rel_proj[dim * text.rel_extent + dist]))
                    .sum();
                score += rel;
            }
            scores.push(score);
        }
        scores.push(sinks[head]);
        let probs = softmax(&scores);
        let mut acc = vec![0.0f32; text.head_dim];
        for (idx, k_pos) in (k_start..seq_len).enumerate() {
            let v_head = &cache.vals[k_pos][kv_h * text.head_dim..(kv_h + 1) * text.head_dim];
            for (dst, &val) in acc.iter_mut().zip(v_head) {
                *dst += probs[idx] * val;
            }
        }
        for (dim, &acc_val) in acc.iter().enumerate() {
            let flat = head * text.head_dim + dim;
            out[flat] = round_bf16(round_bf16(acc_val) * sigmoid(gate[flat]));
        }
    }
    out
}

fn forward_moe(text: &TextConfig, layer: &HostLayer, input: &[f32]) -> Vec<f32> {
    let hidden = text.hidden_size;
    let inter = text.intermediate_size;
    let mut scores = vec![0.0f32; text.n_routed_experts];
    let mut biased = vec![(0.0f32, 0usize); text.n_routed_experts];
    for expert in 0..text.n_routed_experts {
        let row = &layer.router_weight[expert * hidden..(expert + 1) * hidden];
        let sc = sigmoid(dot_f32(input, row));
        scores[expert] = sc;
        biased[expert] = (sc + layer.router_bias[expert], expert);
    }
    biased.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
    let top = &biased[..text.num_experts_per_tok];
    let sum_w: f32 = top.iter().map(|&(_, expert)| scores[expert]).sum();
    let inv = text.route_scale / (sum_w + 1e-20);

    let mut out = vec![0.0f32; hidden];
    for &(_, expert) in top {
        let weight = scores[expert] * inv;
        let expert_out = eval_expert(text, &layer.experts, expert, input, inter);
        for (dst, &val) in out.iter_mut().zip(&expert_out) {
            *dst += val * weight;
        }
    }
    out.into_iter().map(round_bf16).collect()
}

fn eval_expert(
    text: &TextConfig,
    experts: &HostExperts,
    expert: usize,
    input: &[f32],
    inter: usize,
) -> Vec<f32> {
    match experts {
        HostExperts::Nvfp4 { .. } => eval_nvfp4_expert(text, experts, expert, input, inter),
        HostExperts::Mxfp8 { .. } => eval_mxfp8_expert(text, experts, expert, input, inter),
    }
}

fn eval_nvfp4_expert(
    text: &TextConfig,
    experts: &HostExperts,
    expert: usize,
    input: &[f32],
    inter: usize,
) -> Vec<f32> {
    let HostExperts::Nvfp4 {
        w_gate,
        s_gate,
        gs_gate,
        w_up,
        s_up,
        gs_up,
        w_down,
        s_down,
        gs_down,
    } = experts
    else {
        return Vec::new();
    };
    let hidden = text.hidden_size;
    let activated: Vec<f32> = (0..inter)
        .map(|row| {
            let g_val = round_bf16(
                nvfp4_dot(input, w_gate, s_gate, expert * inter + row, hidden) * gs_gate[expert],
            );
            let u_val = round_bf16(
                nvfp4_dot(input, w_up, s_up, expert * inter + row, hidden) * gs_up[expert],
            );
            round_bf16(softcapped_swiglu(
                u_val,
                g_val,
                text.mlp_gate_softcap,
                text.mlp_up_softcap,
            ))
        })
        .collect();
    (0..hidden)
        .map(|row| {
            round_bf16(
                nvfp4_dot(&activated, w_down, s_down, expert * hidden + row, inter)
                    * gs_down[expert],
            )
        })
        .collect()
}

fn eval_mxfp8_expert(
    text: &TextConfig,
    experts: &HostExperts,
    expert: usize,
    input: &[f32],
    inter: usize,
) -> Vec<f32> {
    let HostExperts::Mxfp8 {
        w_gate,
        s_gate,
        w_up,
        s_up,
        w_down,
        s_down,
    } = experts
    else {
        return Vec::new();
    };
    let hidden = text.hidden_size;
    let activated: Vec<f32> = (0..inter)
        .map(|row| {
            let g_val = round_bf16(mxfp8_dot(
                input,
                w_gate,
                s_gate,
                expert * inter + row,
                hidden,
            ));
            let u_val = round_bf16(mxfp8_dot(input, w_up, s_up, expert * inter + row, hidden));
            round_bf16(softcapped_swiglu(
                u_val,
                g_val,
                text.mlp_gate_softcap,
                text.mlp_up_softcap,
            ))
        })
        .collect();
    (0..hidden)
        .map(|row| {
            round_bf16(mxfp8_dot(
                &activated,
                w_down,
                s_down,
                expert * hidden + row,
                inter,
            ))
        })
        .collect()
}

fn nvfp4_dot(input: &[f32], weights: &[u8], scales: &[u8], row: usize, cols: usize) -> f32 {
    let groups = cols / 16;
    let w_row = &weights[row * (cols / 2)..(row + 1) * (cols / 2)];
    let s_row = &scales[row * groups..(row + 1) * groups];
    let mut acc = 0.0f32;
    for group in 0..groups {
        let sc = fp8_e4m3(s_row[group]);
        for byte_idx in 0..8 {
            let packed = w_row[group * 8 + byte_idx];
            let k0 = group * 16 + byte_idx * 2;
            acc += input[k0] * (FP4_E2M1[(packed & 0xF) as usize] * sc);
            acc += input[k0 + 1] * (FP4_E2M1[(packed >> 4) as usize] * sc);
        }
    }
    acc
}

fn mxfp8_dot(input: &[f32], weights: &[u8], scales: &[u8], row: usize, cols: usize) -> f32 {
    let groups = cols / 32;
    let w_row = &weights[row * cols..(row + 1) * cols];
    let s_row = &scales[row * groups..(row + 1) * groups];
    let mut acc = 0.0f32;
    for group in 0..groups {
        let sc = e8m0(s_row[group]);
        let mut gsum = 0.0f32;
        for offset in 0..32 {
            gsum += input[group * 32 + offset] * fp8_e4m3(w_row[group * 32 + offset]);
        }
        acc += gsum * sc;
    }
    acc
}

fn softcapped_swiglu(up: f32, gate: f32, gate_cap: f32, up_cap: f32) -> f32 {
    (gate / gate_cap).tanh() * gate_cap * sigmoid(gate) * (up / up_cap).tanh() * up_cap
}

fn apply_controller(
    x_in: &[f32],
    msg: &[f32],
    ctrl: &(Vec<u16>, Vec<u16>, Vec<u16>),
    eps: f32,
) -> Vec<f32> {
    let width = x_in.len();
    let rank = ctrl.0.len() / (2 * width);
    let nx: Vec<f32> = rms_norm_no_gamma(x_in, eps)
        .into_iter()
        .map(round_bf16)
        .collect();
    let nm: Vec<f32> = rms_norm_no_gamma(msg, eps)
        .into_iter()
        .map(round_bf16)
        .collect();
    let mut hidden = vec![0.0f32; rank];
    for (r_idx, slot) in hidden.iter_mut().enumerate() {
        let row = &ctrl.0[r_idx * 2 * width..(r_idx + 1) * 2 * width];
        let mut acc = 0.0f32;
        for col in 0..width {
            acc += nx[col] * bf(row[col]) + nm[col] * bf(row[width + col]);
        }
        *slot = acc;
    }
    let mut out = vec![0.0f32; width];
    for col in 0..width {
        let f_row = &ctrl.1[col * rank..(col + 1) * rank];
        let g_row = &ctrl.2[col * rank..(col + 1) * rank];
        let f_dot: f32 = hidden.iter().zip(f_row).map(|(&hv, &wv)| hv * bf(wv)).sum();
        let g_dot: f32 = hidden.iter().zip(g_row).map(|(&hv, &wv)| hv * bf(wv)).sum();
        out[col] = (1.0 - f_dot.tanh()) * x_in[col] + g_dot.tanh() * msg[col];
    }
    out
}

fn apply_short_conv(input: &[f32], weight: &[u16], state: &mut [Vec<f32>]) -> Vec<f32> {
    let channels = input.len();
    let kernel = state.len() + 1;
    let inv_div = ((kernel + 1) as f32).sqrt().recip();
    let mut out = vec![0.0f32; channels];
    for ch in 0..channels {
        let mut acc = 0.0f32;
        for (tap, st_row) in state.iter().enumerate() {
            acc += st_row[ch] * bf(weight[ch * kernel + tap]);
        }
        acc += input[ch] * bf(weight[ch * kernel + kernel - 1]);
        out[ch] = round_bf16((acc + input[ch]) * inv_div);
    }
    state.rotate_left(1);
    state[kernel - 2].copy_from_slice(input);
    out
}

fn apply_dyn_conv(
    inputs: (&[f32], &[f32]),
    weights: (&[u16], &[u16]),
    text: &TextConfig,
    state: &mut [Vec<f32>],
) -> Vec<f32> {
    let (input, dyn_in) = inputs;
    let (static_w, proj_w) = weights;
    let channels = input.len();
    let kernel = text.sconv_kernel_size;
    let dyn_out = linear_bf16(dyn_in, proj_w, text.num_key_value_heads * kernel);
    let inv_div = ((2 * kernel + 1) as f32).sqrt().recip();
    let mut out = vec![0.0f32; channels];
    for ch in 0..channels {
        let head = ch / text.head_dim;
        let taps = [input[ch], state[2][ch], state[1][ch], state[0][ch]];
        let mut acc = 0.0f32;
        for lag in 0..kernel {
            let wt = bf(static_w[lag * channels + ch]) + dyn_out[head * kernel + lag];
            acc += taps[lag] * wt;
        }
        out[ch] = round_bf16((acc + input[ch]) * inv_div);
    }
    state.rotate_left(1);
    state[kernel - 2].copy_from_slice(input);
    out
}

fn attention_residual(
    blocks: &[Vec<f32>],
    partial: &[f32],
    query: &[f32],
    normalize_values: bool,
    eps: f32,
) -> Vec<f32> {
    let width = partial.len();
    let inv_sqrt = (width as f32).sqrt().recip();
    let mut states: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
    states.push(partial);
    let keys: Vec<Vec<f32>> = states
        .iter()
        .map(|vec| rms_norm_no_gamma(vec, eps))
        .collect();
    let scores: Vec<f32> = keys
        .iter()
        .map(|key| dot_f32(key, query) * inv_sqrt)
        .collect();
    let weights = softmax(&scores);
    let mut out = vec![0.0f32; width];
    for (idx, &weight) in weights.iter().enumerate() {
        let values = if normalize_values {
            keys[idx].as_slice()
        } else {
            states[idx]
        };
        for (dst, &val) in out.iter_mut().zip(values) {
            *dst += weight * val;
        }
    }
    out
}

fn linear_bf16(input: &[f32], weight: &[u16], out_dim: usize) -> Vec<f32> {
    let in_dim = input.len();
    let mut out = vec![0.0f32; out_dim];
    for (row, slot) in out.iter_mut().enumerate() {
        let w_row = &weight[row * in_dim..(row + 1) * in_dim];
        let sum: f32 = input.iter().zip(w_row).map(|(&x, &w)| x * bf(w)).sum();
        *slot = round_bf16(sum);
    }
    out
}

fn l2_clip_inplace(vec: &mut [f32], scale: Option<&[u16]>, threshold: f32) {
    if let Some(scales) = scale {
        for (val, &sc) in vec.iter_mut().zip(scales) {
            *val *= bf(sc);
        }
    }
    let norm = vec.iter().map(|val| val * val).sum::<f32>().sqrt();
    let mult = (threshold / (norm + 1e-6)).min(1.0);
    for val in vec.iter_mut() {
        *val = round_bf16(*val * mult);
    }
}

fn rms_norm_no_gamma(input: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = input.iter().map(|val| val * val).sum::<f32>() / input.len() as f32;
    let inv = (mean_sq + eps).sqrt().recip();
    input.iter().map(|val| val * inv).collect()
}

fn rms_norm_bf16(input: &[f32], gamma: &[u16], eps: f32) -> Vec<f32> {
    let mean_sq = input.iter().map(|val| val * val).sum::<f32>() / input.len() as f32;
    let inv = (mean_sq + eps).sqrt().recip();
    input
        .iter()
        .zip(gamma)
        .map(|(&val, &gv)| round_bf16(val * inv * bf(gv)))
        .collect()
}

fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(lhs, rhs)| lhs * rhs).sum()
}

fn sigmoid(val: f32) -> f32 {
    1.0 / (1.0 + (-val).exp())
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max_val = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&val| (val - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|val| val / sum).collect()
}
