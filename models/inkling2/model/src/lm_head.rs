//! Zero-sync batched draft-seeded Exact Cauchy-Schwarz Branch-and-Bound `lm_head`.
//!
//! Uses a 4.5-bit symmetric (`{-15, -13, ..., +13, +15}` x 4-significant-bit `BF16`
//! group-32 scale) shadow matrix (`~259 MB` for `V=200058, D=2304`) with per-row L2
//! residual bounds `eps_v = ||w_v - w_hat_v||_2`, in-place atomic pruning, indirect
//! BF16 rescoring, and position-seeded Gumbel-max sampling in one `CommandBatch`.

use crate::Error;
use crate::float16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::gpu::params::LmHeadBatchParams;
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};

const Q4_GROUP: usize = 32;
pub(crate) const MAX_LM_BATCH: usize = 32;
const MAX_CANDIDATES: usize = 1_048_576;
const BOUND_SLACK: f32 = 5e-6;
const FP32_DOT_GAMMA: f64 = 64.0 * (1.0 / 16_777_216.0);
const NO_DRAFT_TOKEN: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct SampleOutcome {
    pub token: u32,
    pub score: f32,
    pub candidates_rescored: usize,
    pub fell_back_to_full: bool,
    pub gpu_seconds: f64,
}

#[derive(Clone, Copy)]
pub struct BatchSampleInput<'buf> {
    pub hidden_bf16: &'buf MetalBuffer,
    pub draft_ids: Option<&'buf [u32]>,
    pub positions: &'buf [u32],
}

struct SubbatchOutcome {
    pairs: Vec<(u32, f32)>,
    gpu_seconds: f64,
    rescored: usize,
    fell_back: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SamplingSpec {
    pub softcap: f32,
    pub temperature: f32,
    pub seed: u64,
    pub position: u32,
}

pub struct ExactLmHead {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub w_bf16: MetalBuffer,
    pub q4_weights: MetalBuffer,
    pub q4_scales: MetalBuffer,
    pub row_eps: MetalBuffer,
    pos_buf: MetalBuffer,
    draft_buf: MetalBuffer,
    h_norms: MetalBuffer,
    best_lower_ord: MetalBuffer,
    seed_tok: MetalBuffer,
    seed_score: MetalBuffer,
    tg_best_upper_val: MetalBuffer,
    tg_best_upper_idx: MetalBuffer,
    tentative_cands: MetalBuffer,
    tentative_uppers: MetalBuffer,
    counts_buf: MetalBuffer,
    final_cands: MetalBuffer,
    indirect_args: MetalBuffer,
    cand_scores: MetalBuffer,
    out_tokens: MetalBuffer,
    out_scores: MetalBuffer,
    last_rescored: usize,
    last_fell_back: bool,
}

/// CPU-quantized 4.5-bit Q4_0 matrix retained for DSpark folded Markov head.
pub struct QuantizedShadow {
    pub q4_weights: Vec<u8>,
    pub q4_scales: Vec<u16>,
    pub row_eps: Vec<f32>,
}

struct Q4SymShadow {
    weights: Vec<u8>,
    scales: Vec<u16>,
    row_eps: Vec<f32>,
}

impl QuantizedShadow {
    pub fn quantize_bf16(bf16_weights: &[u16], vocab_size: usize, hidden_size: usize) -> Self {
        assert_eq!(bf16_weights.len(), vocab_size * hidden_size);
        assert!(hidden_size.is_multiple_of(Q4_GROUP));
        let groups = hidden_size / Q4_GROUP;
        let mut q4_weights = vec![0u8; vocab_size * (hidden_size / 2)];
        let mut q4_scales = vec![0u16; vocab_size * groups];
        let mut row_eps = vec![0.0f32; vocab_size];

        for row in 0..vocab_size {
            let src = &bf16_weights[row * hidden_size..(row + 1) * hidden_size];
            let dst_w = &mut q4_weights[row * (hidden_size / 2)..(row + 1) * (hidden_size / 2)];
            let dst_s = &mut q4_scales[row * groups..(row + 1) * groups];
            row_eps[row] = quantize_q4_row(src, dst_w, dst_s);
        }
        Self {
            q4_weights,
            q4_scales,
            row_eps,
        }
    }
}

fn quantize_q4_row(src: &[u16], dst_w: &mut [u8], dst_s: &mut [u16]) -> f32 {
    let groups = src.len() / Q4_GROUP;
    let mut sq_err = 0.0f64;
    for group in 0..groups {
        let base = group * Q4_GROUP;
        let mut max_abs = 0.0f32;
        for off in 0..Q4_GROUP {
            max_abs = max_abs.max(bf16_to_f32(src[base + off]).abs());
        }
        let scale_bits = f32_to_f16(max_abs / 7.0);
        let scale = f16_to_f32(scale_bits);
        dst_s[group] = scale_bits;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for byte_idx in 0..(Q4_GROUP / 2) {
            let v0 = bf16_to_f32(src[base + byte_idx * 2]);
            let v1 = bf16_to_f32(src[base + byte_idx * 2 + 1]);
            let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i32;
            let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i32;
            dst_w[group * 16 + byte_idx] = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
            let e0 = f64::from(v0) - f64::from(q0 as f32 * scale);
            let e1 = f64::from(v1) - f64::from(q1 as f32 * scale);
            sq_err += e0 * e0 + e1 * e1;
        }
    }
    (sq_err.sqrt() as f32).next_up()
}

impl Q4SymShadow {
    fn quantize_bf16(bf16_weights: &[u16], vocab_size: usize, hidden_size: usize) -> Self {
        assert_eq!(bf16_weights.len(), vocab_size * hidden_size);
        assert!(hidden_size.is_multiple_of(Q4_GROUP));
        let groups = hidden_size / Q4_GROUP;
        let mut weights = vec![0u8; vocab_size * (hidden_size / 2)];
        let mut scales = vec![0u16; vocab_size * groups];
        let mut row_eps = vec![0.0f32; vocab_size];

        for row in 0..vocab_size {
            let src = &bf16_weights[row * hidden_size..(row + 1) * hidden_size];
            let dst_w = &mut weights[row * (hidden_size / 2)..(row + 1) * (hidden_size / 2)];
            let dst_s = &mut scales[row * groups..(row + 1) * groups];
            row_eps[row] = quantize_q4_sym_row(src, dst_w, dst_s);
        }
        Self {
            weights,
            scales,
            row_eps,
        }
    }
}

fn quantize_q4_sym_row(src: &[u16], dst_w: &mut [u8], dst_s: &mut [u16]) -> f32 {
    let groups = src.len() / Q4_GROUP;
    let mut sq_err = 0.0f64;
    let mut w_norm_sq = 0.0f64;
    let mut what_norm_sq = 0.0f64;
    for group in 0..groups {
        let base = group * Q4_GROUP;
        let mut vals = [0.0f32; Q4_GROUP];
        let mut sum_sq = 0.0f32;
        let mut max_abs = 0.0f32;
        for off in 0..Q4_GROUP {
            let val = bf16_to_f32(src[base + off]);
            vals[off] = val;
            sum_sq += val * val;
            max_abs = max_abs.max(val.abs());
        }
        let rms = (sum_sq / Q4_GROUP as f32).sqrt();
        let (scale_bits, scale) = pick_best_q4_sym_scale(&vals, rms, max_abs);
        dst_s[group] = scale_bits;
        let inv_two_s = if scale > 0.0 { 0.5 / scale } else { 0.0 };

        for byte_idx in 0..(Q4_GROUP / 2) {
            let mut packed = 0u8;
            for sub in 0..2 {
                let val = vals[byte_idx * 2 + sub];
                let code = (val * inv_two_s + 7.5).round().clamp(0.0, 15.0) as u8;
                packed |= code << (sub * 4);
                let recon = (2 * i32::from(code) - 15) as f32 * scale;
                let val_d = f64::from(val);
                let recon_d = f64::from(recon);
                let diff = val_d - recon_d;
                sq_err += diff * diff;
                w_norm_sq += val_d * val_d;
                what_norm_sq += recon_d * recon_d;
            }
            dst_w[group * 16 + byte_idx] = packed;
        }
    }
    let dot_err = FP32_DOT_GAMMA * (w_norm_sq.sqrt() + what_norm_sq.sqrt());
    ((sq_err.sqrt() + dot_err) as f32).next_up()
}

fn pick_best_q4_sym_scale(vals: &[f32; Q4_GROUP], rms: f32, max_abs: f32) -> (u16, f32) {
    let candidates = [0.185 * rms, 0.22 * rms, max_abs / 15.0, max_abs / 13.5];
    let mut best_bits = 0u16;
    let mut best_scale = 0.0f32;
    let mut best_err = f32::INFINITY;
    for target in candidates {
        let (bits, scale) = quant_scale_bf16_4bit(target);
        let inv = if scale > 0.0 { 0.5 / scale } else { 0.0 };
        let mut err = 0.0f32;
        for &val in vals {
            let code = (val * inv + 7.5).round().clamp(0.0, 15.0) as i32;
            let diff = val - ((2 * code - 15) as f32 * scale);
            err += diff * diff;
        }
        if err < best_err {
            best_err = err;
            best_bits = bits;
            best_scale = scale;
        }
    }
    (best_bits, best_scale)
}

// Clears low 4 BF16 mantissa bits (`1` hidden + `3` mantissa = 4 significant bits) so every
// product `(2 * q - 15) * scale` (`15 * 15 = 225 < 256`) is exact in both BF16 and FP32.
fn quant_scale_bf16_4bit(scale: f32) -> (u16, f32) {
    if scale <= 0.0 {
        return (0, 0.0);
    }
    let bits = scale.to_bits();
    let rounded = if (bits & 0x7F80_0000) < 0x7F80_0000 {
        bits.wrapping_add(0x0008_0000) & 0xFFF0_0000
    } else {
        bits & 0xFFF0_0000
    };
    ((rounded >> 16) as u16, f32::from_bits(rounded))
}

impl ExactLmHead {
    pub fn from_bf16(
        ctx: &MetalContext,
        bf16_weights: &[u16],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self, Error> {
        let shadow = Q4SymShadow::quantize_bf16(bf16_weights, vocab_size, hidden_size);
        let num_tgs = vocab_size.div_ceil(32);
        Ok(Self {
            vocab_size,
            hidden_size,
            w_bf16: ctx.upload_slice(bf16_weights)?,
            q4_weights: ctx.upload_slice(&shadow.weights)?,
            q4_scales: ctx.upload_slice(&shadow.scales)?,
            row_eps: ctx.upload_slice(&shadow.row_eps)?,
            pos_buf: ctx.alloc_typed::<u32>(MAX_LM_BATCH)?,
            draft_buf: ctx.alloc_typed::<u32>(MAX_LM_BATCH)?,
            h_norms: ctx.alloc_typed::<f32>(MAX_LM_BATCH)?,
            best_lower_ord: ctx.alloc_typed::<u32>(MAX_LM_BATCH)?,
            seed_tok: ctx.alloc_typed::<u32>(MAX_LM_BATCH)?,
            seed_score: ctx.alloc_typed::<f32>(MAX_LM_BATCH)?,
            tg_best_upper_val: ctx.alloc_typed::<f32>(MAX_LM_BATCH * num_tgs)?,
            tg_best_upper_idx: ctx.alloc_typed::<u32>(MAX_LM_BATCH * num_tgs)?,
            tentative_cands: ctx.alloc_typed::<u32>(MAX_CANDIDATES)?,
            tentative_uppers: ctx.alloc_typed::<f32>(MAX_CANDIDATES)?,
            counts_buf: ctx.alloc_typed::<u32>(2)?,
            final_cands: ctx.alloc_typed::<u32>(MAX_CANDIDATES)?,
            indirect_args: ctx.alloc_typed::<u32>(3)?,
            cand_scores: ctx.alloc_typed::<f32>(MAX_CANDIDATES)?,
            out_tokens: ctx.alloc_typed::<u32>(MAX_LM_BATCH)?,
            out_scores: ctx.alloc_typed::<f32>(MAX_LM_BATCH)?,
            last_rescored: 0,
            last_fell_back: false,
        })
    }

    pub fn sample_exact(
        &mut self,
        ctx: &MetalContext,
        h_bf16: &MetalBuffer,
        h_offset_bytes: usize,
        spec: SamplingSpec,
    ) -> Result<SampleOutcome, Error> {
        let positions = [spec.position];
        let input = BatchSampleInput {
            hidden_bf16: h_bf16,
            draft_ids: None,
            positions: &positions,
        };
        let out = self.run_subbatch_exact(ctx, (input, h_offset_bytes), spec)?;
        let (token, score) = out.pairs[0];
        Ok(SampleOutcome {
            token,
            score,
            candidates_rescored: out.rescored,
            fell_back_to_full: out.fell_back,
            gpu_seconds: out.gpu_seconds,
        })
    }

    pub fn last_batch_stats(&self) -> (usize, bool) {
        (self.last_rescored, self.last_fell_back)
    }

    /// Samples `M = input.positions.len()` tokens simultaneously in a single
    /// zero-sync GPU pass using per-row positions and optional draft-token seeds.
    pub fn sample_batch_exact(
        &mut self,
        ctx: &MetalContext,
        input: BatchSampleInput<'_>,
        spec: SamplingSpec,
    ) -> Result<(Vec<(u32, f32)>, f64), Error> {
        if input.positions.is_empty() {
            self.last_rescored = 0;
            self.last_fell_back = false;
            return Ok((Vec::new(), 0.0));
        }
        let mut all_out = Vec::with_capacity(input.positions.len());
        let mut total_gpu = 0.0f64;
        let mut total_rescored = 0usize;
        let mut any_fallback = false;
        let row_bytes = self.hidden_size * size_of::<u16>();

        for (chunk_idx, pos_chunk) in input.positions.chunks(MAX_LM_BATCH).enumerate() {
            let base = chunk_idx * MAX_LM_BATCH;
            let draft_chunk = input.draft_ids.and_then(|ids| {
                (base < ids.len()).then(|| &ids[base..ids.len().min(base + pos_chunk.len())])
            });
            let sub_in = BatchSampleInput {
                hidden_bf16: input.hidden_bf16,
                draft_ids: draft_chunk,
                positions: pos_chunk,
            };
            let out = self.run_subbatch_exact(ctx, (sub_in, base * row_bytes), spec)?;
            all_out.extend_from_slice(&out.pairs);
            total_gpu += out.gpu_seconds;
            total_rescored += out.rescored;
            any_fallback |= out.fell_back;
        }
        self.last_rescored = total_rescored;
        self.last_fell_back = any_fallback;
        Ok((all_out, total_gpu))
    }

    fn run_subbatch_exact(
        &mut self,
        ctx: &MetalContext,
        slice: (BatchSampleInput<'_>, usize),
        spec: SamplingSpec,
    ) -> Result<SubbatchOutcome, Error> {
        let (input, h_off) = slice;
        let m_rows = input.positions.len();
        self.upload_batch_meta(input.draft_ids, input.positions);

        let num_tgs = self.vocab_size.div_ceil(32) as u32;
        let params = LmHeadBatchParams {
            seed: spec.seed,
            rows: m_rows as u32,
            vocab_size: self.vocab_size as u32,
            hidden_size: self.hidden_size as u32,
            num_tgs,
            max_candidates: MAX_CANDIDATES as u32,
            softcap: spec.softcap,
            temperature: spec.temperature,
            bound_slack: BOUND_SLACK,
        };
        let mut batch = ctx.begin_batch()?;
        self.encode_batch_pipeline(ctx, &mut batch, (input.hidden_bf16, h_off), &params);
        let mut gpu_s = batch.commit_and_wait()?;

        let counts = self.counts_buf.as_slice::<u32>();
        let tent = counts[0] as usize;
        let final_cnt = counts[1] as usize;
        let rescored = final_cnt.max(1);
        if tent > MAX_CANDIDATES || final_cnt > MAX_CANDIDATES {
            let (fb, fb_s) = self.gpu_full_fallback(ctx, (input.hidden_bf16, h_off), &params)?;
            gpu_s += fb_s;
            return Ok(SubbatchOutcome {
                pairs: fb,
                gpu_seconds: gpu_s,
                rescored: self.vocab_size * m_rows,
                fell_back: true,
            });
        }
        let toks = &self.out_tokens.as_slice::<u32>()[..m_rows];
        let scores = &self.out_scores.as_slice::<f32>()[..m_rows];
        let pairs = toks.iter().copied().zip(scores.iter().copied()).collect();
        Ok(SubbatchOutcome {
            pairs,
            gpu_seconds: gpu_s,
            rescored,
            fell_back: false,
        })
    }

    pub(crate) fn prepare_fused_batch(
        &mut self,
        draft_ids: Option<&[u32]>,
        positions: &[u32],
        spec: SamplingSpec,
    ) -> LmHeadBatchParams {
        assert!(positions.len() <= MAX_LM_BATCH);
        self.upload_batch_meta(draft_ids, positions);
        LmHeadBatchParams {
            seed: spec.seed,
            rows: positions.len() as u32,
            vocab_size: self.vocab_size as u32,
            hidden_size: self.hidden_size as u32,
            num_tgs: self.vocab_size.div_ceil(32) as u32,
            max_candidates: MAX_CANDIDATES as u32,
            softcap: spec.softcap,
            temperature: spec.temperature,
            bound_slack: BOUND_SLACK,
        }
    }

    pub(crate) fn finish_fused_batch(
        &mut self,
        ctx: &MetalContext,
        hidden: (&MetalBuffer, usize),
        params: &LmHeadBatchParams,
    ) -> Result<(Vec<(u32, f32)>, f64), Error> {
        let m_rows = params.rows as usize;
        let counts = self.counts_buf.as_slice::<u32>();
        let tent = counts[0] as usize;
        let final_cnt = counts[1] as usize;
        if tent > MAX_CANDIDATES || final_cnt > MAX_CANDIDATES {
            let (fb, fb_s) = self.gpu_full_fallback(ctx, hidden, params)?;
            self.last_rescored = self.vocab_size * m_rows;
            self.last_fell_back = true;
            return Ok((fb, fb_s));
        }
        self.last_rescored = final_cnt.max(1);
        self.last_fell_back = false;
        let toks = &self.out_tokens.as_slice::<u32>()[..m_rows];
        let scores = &self.out_scores.as_slice::<f32>()[..m_rows];
        Ok((
            toks.iter().copied().zip(scores.iter().copied()).collect(),
            0.0,
        ))
    }

    fn upload_batch_meta(&mut self, draft_ids: Option<&[u32]>, positions: &[u32]) {
        let m_rows = positions.len();
        self.pos_buf.as_slice_mut::<u32>()[..m_rows].copy_from_slice(positions);
        let drafts = &mut self.draft_buf.as_slice_mut::<u32>()[..m_rows];
        for (idx, slot) in drafts.iter_mut().enumerate() {
            let cand = match draft_ids
                .and_then(|ids| ids.get(idx).copied())
                .filter(|&tok| (tok as usize) < self.vocab_size)
            {
                Some(tok) => tok,
                None => NO_DRAFT_TOKEN,
            };
            *slot = cand;
        }
    }

    pub(crate) fn encode_batch_pipeline(
        &self,
        ctx: &MetalContext,
        batch: &mut CommandBatch<'_>,
        hidden: (&MetalBuffer, usize),
        params: &LmHeadBatchParams,
    ) {
        let (h_buf, h_off) = hidden;
        let pipes = ctx.pipelines();

        batch.set_pipeline(&pipes.lm_head_prep_and_seed);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.pos_buf, 0);
        batch.set_buffer(3, &self.draft_buf, 0);
        batch.set_buffer(4, &self.h_norms, 0);
        batch.set_buffer(5, &self.best_lower_ord, 0);
        batch.set_buffer(6, &self.seed_tok, 0);
        batch.set_buffer(7, &self.seed_score, 0);
        batch.set_buffer(8, &self.counts_buf, 0);
        batch.set_bytes(9, params);
        batch.dispatch([params.rows, 1, 1], [256, 1, 1]);

        let scan_pipe = if params.rows >= 2 {
            &pipes.q4_lm_head_scan_tiled
        } else {
            &pipes.q4_lm_head_scan_gemv
        };
        batch.set_pipeline(scan_pipe);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.q4_weights, 0);
        batch.set_buffer(2, &self.q4_scales, 0);
        batch.set_buffer(3, &self.row_eps, 0);
        batch.set_buffer(4, &self.pos_buf, 0);
        batch.set_buffer(5, &self.h_norms, 0);
        batch.set_buffer(6, &self.best_lower_ord, 0);
        batch.set_buffer(7, &self.tg_best_upper_val, 0);
        batch.set_buffer(8, &self.tg_best_upper_idx, 0);
        batch.set_buffer(9, &self.tentative_cands, 0);
        batch.set_buffer(10, &self.tentative_uppers, 0);
        batch.set_buffer(11, &self.counts_buf, 0);
        batch.set_bytes(12, params);
        batch.dispatch([params.num_tgs, 1, 1], [256, 1, 1]);

        self.encode_filter_and_rescore(ctx, batch, (h_buf, h_off), params);
    }

    fn encode_filter_and_rescore(
        &self,
        ctx: &MetalContext,
        batch: &mut CommandBatch<'_>,
        hidden: (&MetalBuffer, usize),
        params: &LmHeadBatchParams,
    ) {
        let (h_buf, h_off) = hidden;
        let pipes = ctx.pipelines();

        batch.set_pipeline(&pipes.lm_head_tighten_seed);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.pos_buf, 0);
        batch.set_buffer(3, &self.tg_best_upper_val, 0);
        batch.set_buffer(4, &self.tg_best_upper_idx, 0);
        batch.set_buffer(5, &self.best_lower_ord, 0);
        batch.set_buffer(6, &self.seed_tok, 0);
        batch.set_buffer(7, &self.seed_score, 0);
        batch.set_bytes(8, params);
        batch.dispatch([params.rows, 1, 1], [256, 1, 1]);

        batch.set_pipeline(&pipes.lm_head_filter_tentative);
        batch.set_buffer(0, &self.tentative_cands, 0);
        batch.set_buffer(1, &self.tentative_uppers, 0);
        batch.set_buffer(2, &self.best_lower_ord, 0);
        batch.set_buffer(3, &self.counts_buf, 0);
        batch.set_buffer(4, &self.final_cands, 0);
        batch.set_bytes(5, params);
        batch.dispatch([(MAX_CANDIDATES as u32).div_ceil(256), 1, 1], [256, 1, 1]);

        batch.set_pipeline(&pipes.lm_head_prep_indirect);
        batch.set_buffer(0, &self.counts_buf, 0);
        batch.set_buffer(1, &self.indirect_args, 0);
        batch.set_bytes(2, params);
        batch.dispatch([1, 1, 1], [1, 1, 1]);
        batch.memory_barrier();

        batch.set_pipeline(&pipes.bf16_lm_head_rescore);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.pos_buf, 0);
        batch.set_buffer(3, &self.final_cands, 0);
        batch.set_buffer(4, &self.counts_buf, 0);
        batch.set_buffer(5, &self.cand_scores, 0);
        batch.set_bytes(6, params);
        batch.dispatch_indirect(&self.indirect_args, 0, [128, 1, 1]);

        batch.set_pipeline(&pipes.lm_head_finalize_argmax);
        batch.set_buffer(0, &self.seed_tok, 0);
        batch.set_buffer(1, &self.seed_score, 0);
        batch.set_buffer(2, &self.final_cands, 0);
        batch.set_buffer(3, &self.cand_scores, 0);
        batch.set_buffer(4, &self.counts_buf, 0);
        batch.set_buffer(5, &self.out_tokens, 0);
        batch.set_buffer(6, &self.out_scores, 0);
        batch.set_bytes(7, params);
        batch.dispatch([params.rows, 1, 1], [256, 1, 1]);
    }

    fn gpu_full_fallback(
        &self,
        ctx: &MetalContext,
        hidden: (&MetalBuffer, usize),
        params: &LmHeadBatchParams,
    ) -> Result<(Vec<(u32, f32)>, f64), Error> {
        let (h_buf, h_off) = hidden;
        let m_rows = params.rows as usize;
        let pipes = ctx.pipelines();
        let mut batch = ctx.begin_batch()?;

        batch.set_pipeline(&pipes.bf16_lm_head_full_block);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.pos_buf, 0);
        batch.set_buffer(3, &self.tg_best_upper_val, 0);
        batch.set_buffer(4, &self.tg_best_upper_idx, 0);
        batch.set_buffer(5, &self.seed_tok, 0);
        batch.set_buffer(6, &self.seed_score, 0);
        batch.set_bytes(7, params);
        batch.dispatch([params.num_tgs, params.rows, 1], [128, 1, 1]);

        batch.set_pipeline(&pipes.lm_head_tighten_seed);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.pos_buf, 0);
        batch.set_buffer(3, &self.tg_best_upper_val, 0);
        batch.set_buffer(4, &self.tg_best_upper_idx, 0);
        batch.set_buffer(5, &self.best_lower_ord, 0);
        batch.set_buffer(6, &self.seed_tok, 0);
        batch.set_buffer(7, &self.seed_score, 0);
        batch.set_bytes(8, params);
        batch.dispatch([params.rows, 1, 1], [256, 1, 1]);

        let gpu_s = batch.commit_and_wait()?;
        let toks = &self.seed_tok.as_slice::<u32>()[..m_rows];
        let scores = &self.seed_score.as_slice::<f32>()[..m_rows];
        let out = toks
            .iter()
            .copied()
            .zip(scores.iter().map(|&sc| {
                if params.temperature <= 0.0 {
                    softcap_f32(sc, params.softcap)
                } else {
                    sc
                }
            }))
            .collect();
        Ok((out, gpu_s))
    }

    pub fn exact_row_score_cpu(&self, h_bf16: &[u16], vocab_idx: u32, spec: SamplingSpec) -> f32 {
        let start = vocab_idx as usize * self.hidden_size;
        let row = &self.w_bf16.as_slice::<u16>()[start..start + self.hidden_size];
        let mut acc = 0.0f32;
        for (&weight_bits, &hidden_bits) in row.iter().zip(h_bf16) {
            acc += bf16_to_f32(weight_bits) * bf16_to_f32(hidden_bits);
        }
        let capped = softcap_f32(acc, spec.softcap);
        if spec.temperature > 0.0 {
            capped / spec.temperature + gumbel_noise(spec.seed, spec.position, vocab_idx)
        } else {
            capped
        }
    }
}

pub fn exact_l2_norm_up(values_bf16: &[u16]) -> f32 {
    let sq: f64 = values_bf16
        .iter()
        .map(|&bits| {
            let val = f64::from(bf16_to_f32(bits));
            val * val
        })
        .sum();
    (sq.sqrt() as f32).next_up()
}

pub fn softcap_f32(val: f32, cap: f32) -> f32 {
    if cap <= 0.0 {
        return val;
    }
    (val / cap).tanh() * cap
}

/// Exact CPU mirror of `gumbel_noise` in `metal/inkling.metal`.
pub fn gumbel_noise(seed: u64, pos: u32, vocab_idx: u32) -> f32 {
    let mut state = seed
        ^ (u64::from(pos).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(vocab_idx).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^= state >> 31;
    let uniform = ((state >> 41) as f32 + 0.5) * (1.0 / 8_388_608.0);
    -(-uniform.ln()).ln()
}

#[cfg(test)]
mod tests {
    use super::{BatchSampleInput, ExactLmHead, SamplingSpec};
    use crate::float16::{bf16_to_f32, f32_to_bf16};
    use crate::gpu::{MetalBuffer, MetalContext};

    fn make_peaked_lm_head(vocab: usize, hidden: usize, targets: &[usize]) -> (Vec<u16>, Vec<u16>) {
        let mut state = 12345u64;
        let mut next_f = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 0.1
        };
        let mut weights: Vec<u16> = (0..vocab * hidden).map(|_| f32_to_bf16(next_f())).collect();
        let mut hidden_all = Vec::with_capacity(targets.len() * hidden);
        for (mi, &target_row) in targets.iter().enumerate() {
            let row_h: Vec<u16> = (0..hidden)
                .map(|idx| {
                    let sign = if (idx + mi) % 2 == 0 { 0.35 } else { -0.25 };
                    f32_to_bf16(sign)
                })
                .collect();
            for col in 0..hidden {
                let val = bf16_to_f32(row_h[col]) * 0.45;
                weights[target_row * hidden + col] = f32_to_bf16(val);
            }
            hidden_all.extend_from_slice(&row_h);
        }
        (weights, hidden_all)
    }

    fn cpu_argmax_row(head: &ExactLmHead, h_row: &[u16], spec: SamplingSpec) -> (u32, f32) {
        let mut ref_tok = 0u32;
        let mut ref_score = f32::NEG_INFINITY;
        for tok in 0..head.vocab_size as u32 {
            let sc = head.exact_row_score_cpu(h_row, tok, spec);
            if sc > ref_score {
                ref_score = sc;
                ref_tok = tok;
            }
        }
        (ref_tok, ref_score)
    }

    fn assert_batch_parity(
        ctx: &MetalContext,
        head: &mut ExactLmHead,
        fixture: (&MetalBuffer, &[u16], &[usize]),
        m_rows: usize,
        temp: f32,
    ) {
        let (h_buf, hidden_all, targets) = fixture;
        let vocab = head.vocab_size;
        let hidden = head.hidden_size;
        let positions: Vec<u32> = (0..m_rows).map(|idx| 17 + idx as u32).collect();
        let drafts: Vec<u32> = (0..m_rows)
            .map(|idx| (targets[idx] as u32 + (idx as u32 & 1) * 7) % vocab as u32)
            .collect();
        let (batched, _) = head
            .sample_batch_exact(
                ctx,
                BatchSampleInput {
                    hidden_bf16: h_buf,
                    draft_ids: Some(&drafts),
                    positions: &positions,
                },
                SamplingSpec {
                    softcap: 30.0,
                    temperature: temp,
                    seed: 29,
                    position: 17,
                },
            )
            .unwrap();
        for (mi, &(got_tok, got_score)) in batched.iter().enumerate() {
            let h_row = &hidden_all[mi * hidden..(mi + 1) * hidden];
            let (ref_tok, ref_score) = cpu_argmax_row(
                head,
                h_row,
                SamplingSpec {
                    softcap: 30.0,
                    temperature: temp,
                    seed: 29,
                    position: positions[mi],
                },
            );
            assert_eq!(got_tok, ref_tok, "m={m_rows} row={mi} temp={temp}");
            assert!((got_score - ref_score).abs() < 1e-3);
        }
    }

    #[test]
    fn batched_zero_sync_exact_lm_head_greedy_and_gumbel_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 8192;
        let hidden = 512;
        let targets = [
            4242usize, 17, 8190, 511, 2048, 3333, 7001, 99, 1234, 5678, 321, 7777,
        ];
        let (weights, hidden_all) = make_peaked_lm_head(vocab, hidden, &targets);
        let mut head = ExactLmHead::from_bf16(&ctx, &weights, vocab, hidden).unwrap();
        let h_buf = ctx.upload_slice(&hidden_all).unwrap();

        for temp in [0.0f32, 0.05f32, 1.0f32] {
            let single = head
                .sample_exact(
                    &ctx,
                    &h_buf,
                    0,
                    SamplingSpec {
                        softcap: 30.0,
                        temperature: temp,
                        seed: 29,
                        position: 17,
                    },
                )
                .unwrap();
            assert!(!single.fell_back_to_full);
            assert!(single.candidates_rescored < vocab / 10);
            for m_rows in [1usize, 2, 4, 8, 12] {
                assert_batch_parity(
                    &ctx,
                    &mut head,
                    (&h_buf, &hidden_all, &targets),
                    m_rows,
                    temp,
                );
            }
        }
        assert_seed_tie_and_fallback_bit_exact(&ctx, &mut head, &h_buf);
    }

    fn assert_seed_tie_and_fallback_bit_exact(
        ctx: &MetalContext,
        head: &mut ExactLmHead,
        h_buf: &MetalBuffer,
    ) {
        let positions = [17u32, 18, 19, 20];
        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 0.05,
            seed: 29,
            position: 17,
        };
        let (unseeded, _) = head
            .sample_batch_exact(
                ctx,
                BatchSampleInput {
                    hidden_bf16: h_buf,
                    draft_ids: None,
                    positions: &positions,
                },
                spec,
            )
            .unwrap();
        let winning_drafts: Vec<u32> = unseeded.iter().map(|&(tok, _)| tok).collect();
        let (seeded, _) = head
            .sample_batch_exact(
                ctx,
                BatchSampleInput {
                    hidden_bf16: h_buf,
                    draft_ids: Some(&winning_drafts),
                    positions: &positions,
                },
                spec,
            )
            .unwrap();
        let fb_params = super::LmHeadBatchParams {
            seed: spec.seed,
            rows: positions.len() as u32,
            vocab_size: head.vocab_size as u32,
            hidden_size: head.hidden_size as u32,
            num_tgs: head.vocab_size.div_ceil(32) as u32,
            max_candidates: super::MAX_CANDIDATES as u32,
            softcap: spec.softcap,
            temperature: spec.temperature,
            bound_slack: super::BOUND_SLACK,
        };
        let (fallback, _) = head.gpu_full_fallback(ctx, (h_buf, 0), &fb_params).unwrap();

        for row in 0..positions.len() {
            assert_eq!(unseeded[row].0, seeded[row].0);
            assert_eq!(unseeded[row].1.to_bits(), seeded[row].1.to_bits());
            assert_eq!(unseeded[row].0, fallback[row].0);
            assert_eq!(unseeded[row].1.to_bits(), fallback[row].1.to_bits());
        }
    }

    #[test]
    fn q4_sym_prunes_realistic_unit_norm_vocab_under_softcap() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 8192usize;
        let hidden = 512usize;
        let mut state = 98765u64;
        let mut next_norm = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let u1 = ((state >> 40) as f32 + 0.5) / 16_777_216.0;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let u2 = ((state >> 40) as f32 + 0.5) / 16_777_216.0;
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        let mut weights = vec![0u16; vocab * hidden];
        for row in 0..vocab {
            let raw: Vec<f32> = (0..hidden).map(|_| next_norm()).collect();
            let norm = raw.iter().map(|val| val * val).sum::<f32>().sqrt();
            for (col, &val) in raw.iter().enumerate() {
                weights[row * hidden + col] = f32_to_bf16(val / norm);
            }
        }
        let target = 3333usize;
        let h_raw: Vec<f32> = (0..hidden)
            .map(|col| bf16_to_f32(weights[target * hidden + col]) * 0.25 + next_norm() / 22.6)
            .collect();
        let h_rms = (h_raw.iter().map(|val| val * val).sum::<f32>() / hidden as f32).sqrt();
        let h_bf16: Vec<u16> = h_raw
            .iter()
            .map(|&val| f32_to_bf16((val / h_rms) * 5.59))
            .collect();

        let mut head = ExactLmHead::from_bf16(&ctx, &weights, vocab, hidden).unwrap();
        let h_buf = ctx.upload_slice(&h_bf16).unwrap();
        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 0.0,
            seed: 0,
            position: 0,
        };
        let out = head.sample_exact(&ctx, &h_buf, 0, spec).unwrap();
        let (ref_tok, _) = cpu_argmax_row(&head, &h_bf16, spec);
        assert_eq!(out.token, ref_tok);
        assert!(!out.fell_back_to_full);
        assert!(
            out.candidates_rescored <= 16,
            "expected tight Q4Sym pruning on unit-norm rows, got {}",
            out.candidates_rescored
        );
    }

    #[test]
    fn gumbel_noise_stays_finite_on_all_ones_upper_mantissa_bits() {
        let val = super::gumbel_noise(42, 85, 139_945);
        assert!(val.is_finite(), "expected finite gumbel draw, got {val}");
        assert!(val > 16.0 && val < 17.0, "unexpected gumbel tail {val}");
    }
}
