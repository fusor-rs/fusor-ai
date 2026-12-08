//! Exact Cauchy-Schwarz Branch-and-Bound `lm_head`.
//!
//! Stores a 4.5-bit Q4_0 shadow of the BF16 unembedding matrix `[V, D]` beside
//! the exact per-row L2 residual norms `eps_v = ||w_v - w_hat_v||_2`.
//!
//! Because `|h . w_v - h . w_hat_v| <= ||h||_2 * eps_v` and
//! `softcap(z) = c * tanh(z / c)` is strictly monotonic increasing, pruning any
//! token whose upper bound falls below an achieved exact score is 100%
//! mathematically exact for both greedy decoding and position-seeded Gumbel-max
//! sampling.

use crate::Error;
use crate::float16::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::gpu::params::{LmHeadFilterParams, LmHeadRescoreParams, LmHeadScanParams};
use crate::gpu::{MetalBuffer, MetalContext};

const Q4_GROUP: usize = 32;
const MAX_CANDIDATES: usize = 16_384;
// Tiny FP32 margin so rounding in the GPU reduction never drops an exact tie.
const BOUND_SLACK: f32 = 1e-4;

#[derive(Clone, Copy, Debug)]
pub struct SampleOutcome {
    pub token: u32,
    pub score: f32,
    pub candidates_rescored: usize,
    pub fell_back_to_full: bool,
    pub gpu_seconds: f64,
}

#[derive(Clone, Copy)]
struct HiddenSlice<'buf> {
    buffer: &'buf MetalBuffer,
    offset_bytes: usize,
    norm: f32,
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
    // Reusable scratch buffers (allocated once at model load).
    out_upper: MetalBuffer,
    tg_max_lower: MetalBuffer,
    tg_best_upper_idx: MetalBuffer,
    tg_best_upper_val: MetalBuffer,
    candidates: MetalBuffer,
    cand_count: MetalBuffer,
    cand_scores: MetalBuffer,
}

/// CPU-quantized Q4_0 matrix + exact per-row L2 residual norm.
pub struct QuantizedShadow {
    pub q4_weights: Vec<u8>,
    pub q4_scales: Vec<u16>,
    pub row_eps: Vec<f32>,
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
            let mut sq_err = 0.0f64;

            for group in 0..groups {
                let base = group * Q4_GROUP;
                let mut max_abs = 0.0f32;
                for offset in 0..Q4_GROUP {
                    max_abs = max_abs.max(bf16_to_f32(src[base + offset]).abs());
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
            // Round up by one ULP so the Cauchy-Schwarz envelope is unconditional.
            let eps = (sq_err.sqrt() as f32).next_up();
            row_eps[row] = eps;
        }

        Self {
            q4_weights,
            q4_scales,
            row_eps,
        }
    }
}

impl ExactLmHead {
    pub fn from_bf16(
        ctx: &MetalContext,
        bf16_weights: &[u16],
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self, Error> {
        let shadow = QuantizedShadow::quantize_bf16(bf16_weights, vocab_size, hidden_size);
        let num_tgs = vocab_size.div_ceil(4);
        Ok(Self {
            vocab_size,
            hidden_size,
            w_bf16: ctx.upload_slice(bf16_weights)?,
            q4_weights: ctx.upload_slice(&shadow.q4_weights)?,
            q4_scales: ctx.upload_slice(&shadow.q4_scales)?,
            row_eps: ctx.upload_slice(&shadow.row_eps)?,
            out_upper: ctx.alloc_typed::<f32>(vocab_size)?,
            tg_max_lower: ctx.alloc_typed::<f32>(num_tgs)?,
            tg_best_upper_idx: ctx.alloc_typed::<u32>(num_tgs)?,
            tg_best_upper_val: ctx.alloc_typed::<f32>(num_tgs)?,
            candidates: ctx.alloc_typed::<u32>(MAX_CANDIDATES)?,
            cand_count: ctx.alloc_typed::<u32>(1)?,
            cand_scores: ctx.alloc_typed::<f32>(MAX_CANDIDATES)?,
        })
    }

    /// Samples one token from `h_bf16` (length `hidden_size`) using exact
    /// Cauchy-Schwarz branch-and-bound: 4.5-bit scan + exact BF16->FP32 rescore
    /// of surviving candidates only.
    pub fn sample_exact(
        &mut self,
        ctx: &MetalContext,
        h_bf16: &MetalBuffer,
        h_offset_bytes: usize,
        spec: SamplingSpec,
    ) -> Result<SampleOutcome, Error> {
        let h_start = h_offset_bytes / 2;
        let h_slice = &h_bf16.as_slice::<u16>()[h_start..h_start + self.hidden_size];
        let h_norm = exact_l2_norm_up(h_slice);
        let hidden = HiddenSlice {
            buffer: h_bf16,
            offset_bytes: h_offset_bytes,
            norm: h_norm,
        };
        let num_tgs = self.vocab_size.div_ceil(4);
        let scan_gpu_s = self.run_q4_scan(ctx, hidden, spec)?;

        let (best_lower, top_upper_idx) = self.scan_extrema(num_tgs);
        let seed_exact = self.exact_row_score_cpu(h_slice, top_upper_idx, spec);
        let threshold = best_lower.max(seed_exact) - BOUND_SLACK;
        let (found, filter_gpu_s) = self.collect_candidates(ctx, threshold)?;

        if found == 0 {
            return Ok(SampleOutcome {
                token: top_upper_idx,
                score: seed_exact,
                candidates_rescored: 1,
                fell_back_to_full: false,
                gpu_seconds: scan_gpu_s + filter_gpu_s,
            });
        }
        if found > MAX_CANDIDATES {
            let (token, score, fallback_s) = self.full_exact_fallback(h_slice, spec);
            return Ok(SampleOutcome {
                token,
                score,
                candidates_rescored: self.vocab_size,
                fell_back_to_full: true,
                gpu_seconds: scan_gpu_s + filter_gpu_s + fallback_s,
            });
        }
        let (best_token, best_score, rescore_gpu_s) =
            self.rescore_candidates(ctx, hidden, (found, top_upper_idx, seed_exact), spec)?;
        Ok(SampleOutcome {
            token: best_token,
            score: best_score,
            candidates_rescored: found,
            fell_back_to_full: false,
            gpu_seconds: scan_gpu_s + filter_gpu_s + rescore_gpu_s,
        })
    }

    fn run_q4_scan(
        &self,
        ctx: &MetalContext,
        hidden: HiddenSlice<'_>,
        spec: SamplingSpec,
    ) -> Result<f64, Error> {
        let num_tgs = self.vocab_size.div_ceil(4) as u32;
        let scan_params = LmHeadScanParams {
            vocab_size: self.vocab_size as u32,
            hidden_size: self.hidden_size as u32,
            softcap: spec.softcap,
            temperature: spec.temperature,
            h_norm: hidden.norm,
            seed: spec.seed,
            position: spec.position,
            max_candidates: MAX_CANDIDATES as u32,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().q4_lm_head_scan);
        batch.set_buffer(0, hidden.buffer, hidden.offset_bytes);
        batch.set_buffer(1, &self.q4_weights, 0);
        batch.set_buffer(2, &self.q4_scales, 0);
        batch.set_buffer(3, &self.row_eps, 0);
        batch.set_buffer(4, &self.out_upper, 0);
        batch.set_buffer(5, &self.tg_max_lower, 0);
        batch.set_buffer(6, &self.tg_best_upper_idx, 0);
        batch.set_buffer(7, &self.tg_best_upper_val, 0);
        batch.set_bytes(8, &scan_params);
        batch.dispatch([num_tgs, 1, 1], [128, 1, 1]);
        Ok(batch.commit_and_wait()?)
    }

    fn collect_candidates(
        &mut self,
        ctx: &MetalContext,
        threshold: f32,
    ) -> Result<(usize, f64), Error> {
        self.cand_count.as_slice_mut::<u32>()[0] = 0;
        let filter_params = LmHeadFilterParams {
            vocab_size: self.vocab_size as u32,
            threshold,
            max_candidates: MAX_CANDIDATES as u32,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().q4_lm_head_filter);
        batch.set_buffer(0, &self.out_upper, 0);
        batch.set_buffer(1, &self.candidates, 0);
        batch.set_buffer(2, &self.cand_count, 0);
        batch.set_bytes(3, &filter_params);
        batch.dispatch([(self.vocab_size as u32).div_ceil(256), 1, 1], [256, 1, 1]);
        let gpu_s = batch.commit_and_wait()?;
        Ok((self.cand_count.as_slice::<u32>()[0] as usize, gpu_s))
    }

    fn rescore_candidates(
        &self,
        ctx: &MetalContext,
        hidden: HiddenSlice<'_>,
        seed_state: (usize, u32, f32),
        spec: SamplingSpec,
    ) -> Result<(u32, f32, f64), Error> {
        let (found, mut best_token, mut best_score) = seed_state;
        let rescore_params = LmHeadRescoreParams {
            cand_count: found as u32,
            hidden_size: self.hidden_size as u32,
            softcap: spec.softcap,
            temperature: spec.temperature,
            seed: spec.seed,
            position: spec.position,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().bf16_lm_head_rescore);
        batch.set_buffer(0, hidden.buffer, hidden.offset_bytes);
        batch.set_buffer(1, &self.w_bf16, 0);
        batch.set_buffer(2, &self.candidates, 0);
        batch.set_buffer(3, &self.cand_scores, 0);
        batch.set_bytes(4, &rescore_params);
        batch.dispatch([(found as u32).div_ceil(4), 1, 1], [128, 1, 1]);
        let gpu_s = batch.commit_and_wait()?;

        let cand_ids = &self.candidates.as_slice::<u32>()[..found];
        let scores = &self.cand_scores.as_slice::<f32>()[..found];
        for (&token, &score) in cand_ids.iter().zip(scores) {
            if score > best_score || (score == best_score && token < best_token) {
                best_score = score;
                best_token = token;
            }
        }
        Ok((best_token, best_score, gpu_s))
    }

    fn scan_extrema(&self, num_tgs: usize) -> (f32, u32) {
        let lowers = &self.tg_max_lower.as_slice::<f32>()[..num_tgs];
        let upper_vals = &self.tg_best_upper_val.as_slice::<f32>()[..num_tgs];
        let upper_idxs = &self.tg_best_upper_idx.as_slice::<u32>()[..num_tgs];

        let mut best_lower = f32::NEG_INFINITY;
        let mut best_upper = f32::NEG_INFINITY;
        let mut best_idx = 0u32;
        for idx in 0..num_tgs {
            if lowers[idx] > best_lower {
                best_lower = lowers[idx];
            }
            if upper_vals[idx] > best_upper {
                best_upper = upper_vals[idx];
                best_idx = upper_idxs[idx];
            }
        }
        (best_lower, best_idx)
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

    fn full_exact_fallback(&self, h_bf16: &[u16], spec: SamplingSpec) -> (u32, f32, f64) {
        let mut best_token = 0u32;
        let mut best_score = f32::NEG_INFINITY;
        for vocab_idx in 0..self.vocab_size as u32 {
            let score = self.exact_row_score_cpu(h_bf16, vocab_idx, spec);
            if score > best_score {
                best_score = score;
                best_token = vocab_idx;
            }
        }
        (best_token, best_score, 0.0)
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
    let uniform = ((state >> 40) as f32 + 0.5) * (1.0 / 16_777_216.0);
    -(-uniform.ln()).ln()
}

#[cfg(test)]
mod tests {
    use super::{ExactLmHead, SamplingSpec};
    use crate::float16::{bf16_to_f32, f32_to_bf16};
    use crate::gpu::MetalContext;

    fn make_peaked_lm_head(vocab: usize, hidden: usize, target_row: usize) -> (Vec<u16>, Vec<u16>) {
        let mut state = 12345u64;
        let mut next_f = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 0.1
        };
        let mut weights: Vec<u16> = (0..vocab * hidden).map(|_| f32_to_bf16(next_f())).collect();
        let hidden_vec: Vec<u16> = (0..hidden)
            .map(|idx| f32_to_bf16(if idx % 2 == 0 { 0.35 } else { -0.25 }))
            .collect();
        // Make `target_row` align strongly with `hidden_vec` (like a real peaked LLM output).
        for col in 0..hidden {
            let val = bf16_to_f32(hidden_vec[col]) * 0.45;
            weights[target_row * hidden + col] = f32_to_bf16(val);
        }
        (weights, hidden_vec)
    }

    #[test]
    fn exact_cauchy_schwarz_lm_head_matches_brute_force_greedy_and_gumbel() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 8192;
        let hidden = 512;
        let (weights, hidden_vec) = make_peaked_lm_head(vocab, hidden, 4242);
        let mut head = ExactLmHead::from_bf16(&ctx, &weights, vocab, hidden).unwrap();
        let h_buf = ctx.upload_slice(&hidden_vec).unwrap();

        for spec in [
            SamplingSpec {
                softcap: 30.0,
                temperature: 0.0,
                seed: 0,
                position: 0,
            },
            SamplingSpec {
                softcap: 30.0,
                temperature: 1.0,
                seed: 29,
                position: 17,
            },
        ] {
            let outcome = head.sample_exact(&ctx, &h_buf, 0, spec).unwrap();
            let mut ref_best_tok = 0u32;
            let mut ref_best_score = f32::NEG_INFINITY;
            for tok in 0..vocab as u32 {
                let score = head.exact_row_score_cpu(&hidden_vec, tok, spec);
                if score > ref_best_score {
                    ref_best_score = score;
                    ref_best_tok = tok;
                }
            }
            assert_eq!(outcome.token, ref_best_tok);
            assert!(!outcome.fell_back_to_full);
            assert!(
                outcome.candidates_rescored < vocab / 10,
                "expected >90% vocab pruned, rescored {} / {}",
                outcome.candidates_rescored,
                vocab
            );
        }
    }
}
