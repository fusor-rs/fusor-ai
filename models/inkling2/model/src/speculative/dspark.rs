//! Quantized DSpark drafter with confidence-gated dynamic block depth.
//!
//! Uses the Q4_0 folded Markov head (`mtp.safetensors`) to propose fast draft
//! continuations and dynamically scales draft depth `2..=8` based on top-1
//! confidence so low-confidence spans don't waste MoE expert activations.

use crate::Error;
use crate::float16::{bf16_to_f32, f32_to_bf16};
use crate::gpu::MetalContext;
use crate::gpu::params::Q4GemvParams;
use crate::weights::DSparkWeights;

const MIN_DRAFT_DEPTH: usize = 2;
const MAX_DRAFT_DEPTH: usize = 8;

pub struct DraftProposal {
    pub primary: Vec<u32>,
    pub alt_first: Option<u32>,
    pub confidence: f32,
}

impl DSparkWeights {
    /// Proposes a confidence-gated draft sequence from the target model's
    /// captured tap hidden states and the last accepted token.
    pub fn propose_draft(
        &self,
        ctx: &MetalContext,
        tap_states: &[&[u16]],
        hidden_size: usize,
        max_depth: usize,
    ) -> Result<DraftProposal, Error> {
        let fused = self.fuse_taps(tap_states, hidden_size);
        let in_buf = ctx.upload_slice(&fused)?;
        let out_dim = self.fold_bias.len() / std::mem::size_of::<f32>();
        let out_buf = ctx.alloc_typed::<f32>(out_dim)?;

        let params = Q4GemvParams {
            rows: 1,
            cols: out_dim as u32,
            inner: hidden_size as u32,
            has_bias: 1,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().q4_gemv_rows);
        batch.set_buffer(0, &in_buf, 0);
        batch.set_buffer(1, &self.fold_q4_weights, 0);
        batch.set_buffer(2, &self.fold_q4_scales, 0);
        batch.set_buffer(3, &self.fold_bias, 0);
        batch.set_buffer(4, &out_buf, 0);
        batch.set_bytes(5, &params);
        batch.dispatch([(out_dim as u32).div_ceil(4), 1, 1], [128, 1, 1]);
        batch.commit_and_wait()?;

        let scores = out_buf.as_slice::<f32>();
        let (best_tok, alt_tok, confidence) = top_two_with_margin(scores);
        let depth = choose_dynamic_depth(confidence, max_depth.min(self.config.block_size));
        let mut primary = Vec::with_capacity(depth);
        primary.push(best_tok);
        if depth > 1 {
            // Propose Markov continuation tokens using the folded rank projection.
            let rank = self.config.markov_rank.max(1);
            let mut prev = best_tok as usize;
            for _ in 1..depth {
                let next_idx = self
                    .markov_w1
                    .get(prev * rank..(prev + 1) * rank)
                    .and_then(|vec| {
                        vec.iter()
                            .enumerate()
                            .max_by(|(_, left), (_, right)| left.total_cmp(right))
                            .map(|(idx, _)| idx as u32)
                    })
                    .unwrap_or(alt_tok);
                primary.push(next_idx);
                prev = next_idx as usize;
            }
        }
        Ok(DraftProposal {
            primary,
            alt_first: (confidence < 0.75).then_some(alt_tok),
            confidence,
        })
    }

    fn fuse_taps(&self, taps: &[&[u16]], hidden_size: usize) -> Vec<u16> {
        let mut acc = vec![0.0f32; hidden_size];
        if taps.is_empty() {
            return vec![0u16; hidden_size];
        }
        let scale = 1.0 / taps.len() as f32;
        for (tap_idx, tap) in taps.iter().enumerate() {
            let weight = self.fuse_weight.get(tap_idx).copied().unwrap_or(scale);
            for (dst, &bits) in acc.iter_mut().zip(tap.iter().take(hidden_size)) {
                *dst += bf16_to_f32(bits) * weight;
            }
        }
        acc.into_iter().map(f32_to_bf16).collect()
    }
}

fn top_two_with_margin(scores: &[f32]) -> (u32, u32, f32) {
    let mut best = (0usize, f32::NEG_INFINITY);
    let mut second = (0usize, f32::NEG_INFINITY);
    for (idx, &val) in scores.iter().enumerate() {
        if val > best.1 {
            second = best;
            best = (idx, val);
        } else if val > second.1 {
            second = (idx, val);
        }
    }
    let margin = (best.1 - second.1).clamp(0.0, 10.0);
    let confidence = 1.0 / (1.0 + (-margin).exp());
    (best.0 as u32, second.0 as u32, confidence)
}

/// Confidence-gated dynamic block depth: deeper blocks only when acceptance
/// probability justifies activating additional MoE experts.
pub fn choose_dynamic_depth(confidence: f32, max_depth: usize) -> usize {
    let cap = max_depth.clamp(MIN_DRAFT_DEPTH, MAX_DRAFT_DEPTH);
    if confidence >= 0.90 {
        cap
    } else if confidence >= 0.75 {
        cap.min(6)
    } else if confidence >= 0.60 {
        cap.min(4)
    } else {
        MIN_DRAFT_DEPTH
    }
}
