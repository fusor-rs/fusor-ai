//! Quantized DSpark Markov-head drafter with Coupled Gumbel-Max sampling and
//! calibrated survival probabilities for EVICT MoE-optimal tree construction.

use crate::Error;
use crate::float16::f32_to_bf16;
use crate::gpu::params::Q4GemvParams;
use crate::gpu::{MetalBuffer, MetalContext};
use crate::lm_head::{SamplingSpec, gumbel_noise, softcap_f32};
use crate::speculative::tree::CandidateNode;
use crate::weights::DSparkWeights;

const MIN_DRAFT_DEPTH: usize = 2;
const MAX_DRAFT_DEPTH: usize = 8;
const MAX_CALIBRATED_PROB: f32 = 0.95;
const BIMODAL_ALT_MIN: f32 = 0.20;
const MIN_SURVIVAL_TO_CONTINUE: f32 = 0.12;
const TOP_K_CALIB: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct DraftRequest {
    pub last_token: u32,
    pub max_depth: usize,
    pub sampling: SamplingSpec,
}

#[derive(Clone, Debug)]
pub struct DraftProposal {
    pub primary: Vec<u32>,
    pub alt_first: Option<u32>,
    pub confidence: f32,
    pub candidates: Vec<CandidateNode>,
}

#[derive(Clone, Copy)]
struct CoupledChoice {
    best_tok: u32,
    alt_tok: u32,
    best_prob: f32,
    alt_prob: f32,
}

impl DSparkWeights {
    /// Proposes a Coupled Gumbel-Max draft sequence and EVICT candidate tree
    /// using the folded low-rank Markov head `folded_w @ markov_w1[prev] + bias`.
    pub fn propose_draft(
        &self,
        ctx: &MetalContext,
        req: DraftRequest,
    ) -> Result<DraftProposal, Error> {
        let rank = self.config.markov_rank;
        let vocab = self.fold_bias.len() / std::mem::size_of::<f32>();
        if rank == 0 || !rank.is_multiple_of(32) || vocab == 0 {
            return Err(Error::Config(format!(
                "invalid DSpark Markov dimensions: vocab={vocab}, rank={rank}"
            )));
        }
        let max_depth = req
            .max_depth
            .min(self.config.block_size)
            .min(MAX_DRAFT_DEPTH);
        if max_depth == 0 {
            return Ok(empty_proposal());
        }

        let mut in_buf = ctx.alloc_typed::<u16>(rank)?;
        let out_buf = ctx.alloc_typed::<f32>(vocab)?;
        let first = self.step_markov(ctx, (&mut in_buf, &out_buf), req.last_token, req.sampling)?;
        let depth = choose_dynamic_depth(first.best_prob, max_depth);

        let mut primary = Vec::with_capacity(depth);
        let mut candidates = Vec::with_capacity(depth + 3);
        primary.push(first.best_tok);
        candidates.push(CandidateNode {
            token: first.best_tok,
            parent_cand: None,
            survival_prob: first.best_prob,
        });

        let alt_first = (first.alt_tok != first.best_tok && first.alt_prob >= BIMODAL_ALT_MIN)
            .then_some(first.alt_tok);
        let alt_idx = alt_first.map(|alt| {
            let idx = candidates.len();
            candidates.push(CandidateNode {
                token: alt,
                parent_cand: None,
                survival_prob: first.alt_prob,
            });
            idx
        });

        self.extend_primary_spine(
            ctx,
            (&mut in_buf, &out_buf),
            (req, depth, first.best_prob),
            (&mut primary, &mut candidates),
        )?;
        if let Some(alt_node) = alt_idx
            && depth >= 2
        {
            self.append_alt_continuation(
                ctx,
                (&mut in_buf, &out_buf),
                (req, alt_node, first.alt_prob),
                &mut candidates,
            )?;
        }

        Ok(DraftProposal {
            primary,
            alt_first,
            confidence: first.best_prob,
            candidates,
        })
    }

    fn append_alt_continuation(
        &self,
        ctx: &MetalContext,
        bufs: (&mut MetalBuffer, &MetalBuffer),
        cfg: (DraftRequest, usize, f32),
        candidates: &mut Vec<CandidateNode>,
    ) -> Result<(), Error> {
        let (in_buf, out_buf) = bufs;
        let (req, alt_node, alt_prob) = cfg;
        let mut next_spec = req.sampling;
        next_spec.position = req.sampling.position.saturating_add(1);
        let alt_tok = candidates[alt_node].token;
        let follow = self.step_markov(ctx, (in_buf, out_buf), alt_tok, next_spec)?;
        let surv = alt_prob * follow.best_prob;
        if surv >= MIN_SURVIVAL_TO_CONTINUE {
            candidates.push(CandidateNode {
                token: follow.best_tok,
                parent_cand: Some(alt_node),
                survival_prob: surv,
            });
        }
        Ok(())
    }

    fn extend_primary_spine(
        &self,
        ctx: &MetalContext,
        bufs: (&mut MetalBuffer, &MetalBuffer),
        cfg: (DraftRequest, usize, f32),
        out: (&mut Vec<u32>, &mut Vec<CandidateNode>),
    ) -> Result<(), Error> {
        let (in_buf, out_buf) = bufs;
        let (req, depth, init_survival) = cfg;
        let (primary, candidates) = out;
        let mut parent_cand = 0usize;
        let mut survival = init_survival;

        for step in 1..depth {
            if survival < MIN_SURVIVAL_TO_CONTINUE {
                break;
            }
            let prev_tok = *primary.last().expect("primary seeded with first token");
            let mut step_spec = req.sampling;
            step_spec.position = req.sampling.position.saturating_add(step as u32);
            let choice = self.step_markov(ctx, (in_buf, out_buf), prev_tok, step_spec)?;
            let next_survival = survival * choice.best_prob;
            let node_idx = candidates.len();
            candidates.push(CandidateNode {
                token: choice.best_tok,
                parent_cand: Some(parent_cand),
                survival_prob: next_survival,
            });
            let alt_surv = survival * choice.alt_prob;
            if choice.alt_tok != choice.best_tok
                && choice.alt_prob >= BIMODAL_ALT_MIN
                && alt_surv >= MIN_SURVIVAL_TO_CONTINUE
            {
                candidates.push(CandidateNode {
                    token: choice.alt_tok,
                    parent_cand: Some(parent_cand),
                    survival_prob: alt_surv,
                });
            }
            primary.push(choice.best_tok);
            parent_cand = node_idx;
            survival = next_survival;
        }
        Ok(())
    }

    fn step_markov(
        &self,
        ctx: &MetalContext,
        bufs: (&mut MetalBuffer, &MetalBuffer),
        prev_token: u32,
        spec: SamplingSpec,
    ) -> Result<CoupledChoice, Error> {
        let (in_buf, out_buf) = bufs;
        let rank = self.config.markov_rank;
        let vocab = self.fold_bias.len() / std::mem::size_of::<f32>();
        let start = (prev_token as usize).saturating_mul(rank);
        let row = self
            .markov_w1
            .get(start..start + rank)
            .ok_or_else(|| Error::Request(format!("markov_w1 token {prev_token} out of range")))?;

        let dst = in_buf.as_slice_mut::<u16>();
        for (slot, &val) in dst.iter_mut().zip(row) {
            *slot = f32_to_bf16(val);
        }

        let params = Q4GemvParams {
            rows: 1,
            cols: vocab as u32,
            inner: rank as u32,
            has_bias: 1,
        };
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().q4_gemv_rows);
        batch.set_buffer(0, in_buf, 0);
        batch.set_buffer(1, &self.fold_q4_weights, 0);
        batch.set_buffer(2, &self.fold_q4_scales, 0);
        batch.set_buffer(3, &self.fold_bias, 0);
        batch.set_buffer(4, out_buf, 0);
        batch.set_bytes(5, &params);
        batch.dispatch([(vocab as u32).div_ceil(4), 1, 1], [128, 1, 1]);
        batch.commit_and_wait()?;

        Ok(select_coupled_top_two(out_buf.as_slice::<f32>(), spec))
    }
}

/// Selects the top-2 tokens under the exact same softcap + Coupled Gumbel-Max
/// objective used by target `ExactLmHead` verification.
fn select_coupled_top_two(raw_logits: &[f32], spec: SamplingSpec) -> CoupledChoice {
    let mut top = [(0u32, f32::NEG_INFINITY); TOP_K_CALIB];
    for (idx, &raw) in raw_logits.iter().enumerate() {
        let tok = idx as u32;
        let capped = softcap_f32(raw, spec.softcap);
        let score = if spec.temperature > 0.0 {
            capped / spec.temperature + gumbel_noise(spec.seed, spec.position, tok)
        } else {
            capped
        };
        insert_top_k(&mut top, tok, score);
    }

    let max_score = top[0].1;
    let mut exps = [0.0f32; TOP_K_CALIB];
    let mut sum_exp = 0.0f32;
    for (slot, &(_, score)) in exps.iter_mut().zip(&top) {
        if score.is_finite() {
            let val = (score - max_score).clamp(-20.0, 0.0).exp();
            *slot = val;
            sum_exp += val;
        }
    }
    let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    CoupledChoice {
        best_tok: top[0].0,
        alt_tok: top[1].0,
        best_prob: (exps[0] * inv).min(MAX_CALIBRATED_PROB),
        alt_prob: (exps[1] * inv).min(MAX_CALIBRATED_PROB),
    }
}

fn insert_top_k(top: &mut [(u32, f32); TOP_K_CALIB], tok: u32, score: f32) {
    let last = TOP_K_CALIB - 1;
    if score < top[last].1 || (score == top[last].1 && tok >= top[last].0) {
        return;
    }
    let mut pos = last;
    while pos > 0 {
        let prev = top[pos - 1];
        if score > prev.1 || (score == prev.1 && tok < prev.0) {
            top[pos] = prev;
            pos -= 1;
        } else {
            break;
        }
    }
    top[pos] = (tok, score);
}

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

fn empty_proposal() -> DraftProposal {
    DraftProposal {
        primary: Vec::new(),
        alt_first: None,
        confidence: 0.0,
        candidates: Vec::new(),
    }
}
