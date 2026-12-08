//! Fused Metal GPU execution engine for Inkling 2 Mini.
//!
//! Supports:
//! - Single-token & speculative-block decode (DFloat11 lossless dense weights,
//!   on-the-fly RelBias+Sink FlashAttention, expert-grouped NVFP4/MXFP8 MoE,
//!   and exact Cauchy-Schwarz branch-and-bound `lm_head`).
//! - Arbitrary speculative tree verification (parent-chain ShortConv + tree
//!   attention bitmask).
//! - Wavefront Looped-Core Prefill in `wavefront.rs`.

pub mod arena;
mod ops;
mod wavefront;

use crate::Error;
use crate::cache::ModelCache;
use crate::config::TextConfig;
use crate::float16::{bf16_to_f32, f32_to_bf16};
use crate::gpu::MetalContext;
use crate::lm_head::{SampleOutcome, SamplingSpec};
use crate::weights::ModelWeights;
use arena::{Arena, build_expert_csr};
use ops::{DenseMode, LayerRunArgs, SequenceMode};
use std::collections::HashMap;

pub struct ForwardRequest<'req> {
    pub tokens: &'req [u32],
    /// Optional logical positions per token (defaults to `prefix_len + idx`).
    pub positions: Option<&'req [u32]>,
    /// Speculative tree parent indices (`< 0` reads from conv cache state).
    pub tree_parents: Option<&'req [i32]>,
    /// Speculative tree attention masks (bit `j` = attends to `prefix_len + j`).
    pub tree_masks: Option<&'req [u64]>,
    pub record_spec_hist: bool,
    pub capture_visits: &'req [usize],
}

pub struct ForwardOutput {
    pub num_tokens: usize,
    /// Captured hidden states `[num_tokens, D]` BF16 keyed by visit index.
    pub captures: HashMap<usize, Vec<u16>>,
    pub gpu_seconds: f64,
}

pub struct Engine {
    pub ctx: MetalContext,
    pub weights: ModelWeights,
    pub arena: Arena,
}

impl Engine {
    pub fn new(ctx: MetalContext, weights: ModelWeights, max_batch: usize) -> Result<Self, Error> {
        let arena = Arena::new(&ctx, &weights.config.text_config, max_batch)?;
        Ok(Self {
            ctx,
            weights,
            arena,
        })
    }

    pub fn text_config(&self) -> &TextConfig {
        &self.weights.config.text_config
    }

    /// Runs a block of `tokens` (`1..=max_batch`) through all layer visits on
    /// Metal GPU, leaving final normalized hidden states in `self.arena.final_normed`.
    pub fn forward_block(
        &mut self,
        req: &ForwardRequest<'_>,
        cache: &mut ModelCache,
    ) -> Result<ForwardOutput, Error> {
        let m_rows = req.tokens.len();
        if m_rows == 0 || m_rows > self.arena.max_batch {
            return Err(Error::Request(format!(
                "batch size {m_rows} outside 1..={}",
                self.arena.max_batch
            )));
        }
        self.upload_request_inputs(req, cache.seq_len);

        let text = self.weights.config.text_config.clone();
        let visits = text.layer_visits();
        let mode = match (req.tree_parents.is_some(), req.record_spec_hist) {
            (true, _) => SequenceMode::Tree,
            (false, true) => SequenceMode::LinearSpeculative,
            (false, false) => SequenceMode::Linear,
        };
        let mut gpu_s = self.run_embed(m_rows)?;
        let mut state = LoopWalkState::default();
        let mut captures = HashMap::new();

        for (visit_idx, &layer_idx) in visits.iter().enumerate() {
            let has_messages =
                self.prepare_visit(&text, (visit_idx, layer_idx, m_rows), &mut state);
            if req.capture_visits.contains(&visit_idx) {
                captures.insert(visit_idx, self.read_cur_bf16(m_rows));
            }
            if has_messages {
                gpu_s += self.run_cross_pass_messages(layer_idx, m_rows, state.bank_len)?;
            }
            gpu_s += self.run_layer_visit(
                &LayerRunArgs {
                    visit_idx,
                    layer_idx,
                    m_rows,
                    num_blocks: state.num_blocks,
                    has_messages,
                    prefix_len: cache.seq_len,
                    mode,
                    has_pos_buf: req.positions.is_some(),
                },
                cache,
            )?;
            state.num_blocks += usize::from(self.weights.layers[layer_idx].is_block_boundary);
        }

        gpu_s += self.run_final_head_norm(m_rows, state.num_blocks)?;
        if req.capture_visits.contains(&visits.len()) {
            captures.insert(visits.len(), self.read_final_normed(m_rows));
        }
        if !req.record_spec_hist {
            cache.seq_len += m_rows;
        }
        Ok(ForwardOutput {
            num_tokens: m_rows,
            captures,
            gpu_seconds: gpu_s,
        })
    }

    /// Samples token at `row_idx` from the final normalized hidden state in
    /// `arena.final_normed` using Exact Cauchy-Schwarz Branch-and-Bound `lm_head`.
    pub fn sample_row_exact(
        &mut self,
        row_idx: usize,
        spec: SamplingSpec,
    ) -> Result<SampleOutcome, Error> {
        let offset_bytes = row_idx * self.arena.hidden * 2;
        self.weights
            .lm_head
            .sample_exact(&self.ctx, &self.arena.final_normed, offset_bytes, spec)
    }

    pub fn read_final_normed_f32(&self, row_idx: usize) -> Vec<f32> {
        let start = row_idx * self.arena.hidden;
        self.arena.final_normed.as_slice::<u16>()[start..start + self.arena.hidden]
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect()
    }

    pub(super) fn prefill_sequential(
        &mut self,
        tokens: &[u32],
        cache: &mut ModelCache,
        chunk_size: usize,
        capture_visits: &[usize],
    ) -> Result<ForwardOutput, Error> {
        let mut total_gpu = 0.0f64;
        let mut last = ForwardOutput {
            num_tokens: 0,
            captures: HashMap::new(),
            gpu_seconds: 0.0,
        };
        for chunk in tokens.chunks(chunk_size.max(1)) {
            let out = self.forward_block(
                &ForwardRequest {
                    tokens: chunk,
                    positions: None,
                    tree_parents: None,
                    tree_masks: None,
                    record_spec_hist: false,
                    capture_visits,
                },
                cache,
            )?;
            total_gpu += out.gpu_seconds;
            last = out;
        }
        last.gpu_seconds = total_gpu;
        Ok(last)
    }

    pub(super) fn upload_request_inputs(&mut self, req: &ForwardRequest<'_>, prefix_len: usize) {
        let m_rows = req.tokens.len();
        self.arena.token_ids.as_slice_mut::<u32>()[..m_rows].copy_from_slice(req.tokens);
        if let Some(positions) = req.positions {
            self.arena.positions.as_slice_mut::<u32>()[..m_rows].copy_from_slice(positions);
        } else {
            let pos_slice = &mut self.arena.positions.as_slice_mut::<u32>()[..m_rows];
            for (idx, slot) in pos_slice.iter_mut().enumerate() {
                *slot = (prefix_len + idx) as u32;
            }
        }
        if let Some(parents) = req.tree_parents {
            self.arena.tree_parents.as_slice_mut::<i32>()[..m_rows].copy_from_slice(parents);
        }
        if let Some(masks) = req.tree_masks {
            self.arena.tree_masks.as_slice_mut::<u64>()[..m_rows].copy_from_slice(masks);
        }
    }

    fn prepare_visit(
        &mut self,
        text: &TextConfig,
        dims: (usize, usize, usize),
        state: &mut LoopWalkState,
    ) -> bool {
        let (visit_idx, layer_idx, m_rows) = dims;
        let Some(looped) = &text.loop_config else {
            return false;
        };
        if layer_idx == looped.core_start {
            self.handle_loop_boundary(
                visit_idx,
                layer_idx,
                m_rows,
                (
                    &mut state.num_blocks,
                    &mut state.prelude_blocks,
                    &mut state.bank_len,
                ),
            );
        }
        state.bank_len > 0 && layer_idx < looped.core_end
    }

    fn handle_loop_boundary(
        &mut self,
        visit_idx: usize,
        layer_idx: usize,
        m_rows: usize,
        counts: (&mut usize, &mut usize, &mut usize),
    ) {
        let (num_blocks, prelude_blocks, bank_len) = counts;
        let row_elems = m_rows * self.arena.hidden;
        if visit_idx == layer_idx {
            let cur = self.arena.cur_f32.as_slice::<f32>()[..row_elems].to_vec();
            self.arena.prelude_f32.as_slice_mut::<f32>()[..row_elems].copy_from_slice(&cur);
            let blocks_len = *num_blocks * row_elems;
            let blocks = self.arena.blocks_f32.as_slice::<f32>()[..blocks_len].to_vec();
            self.arena.prelude_blocks_f32.as_slice_mut::<f32>()[..blocks_len]
                .copy_from_slice(&blocks);
            *prelude_blocks = *num_blocks;
            return;
        }
        let start_block = *prelude_blocks + 1;
        let core_blocks = num_blocks.saturating_sub(start_block);
        let mut bank_host = Vec::with_capacity((core_blocks + 1) * row_elems);
        {
            let blocks_all = self.arena.blocks_f32.as_slice::<f32>();
            for blk in start_block..*num_blocks {
                bank_host.extend_from_slice(&blocks_all[blk * row_elems..(blk + 1) * row_elems]);
            }
            bank_host.extend_from_slice(&self.arena.cur_f32.as_slice::<f32>()[..row_elems]);
        }
        self.arena.bank_f32.as_slice_mut::<f32>()[..bank_host.len()].copy_from_slice(&bank_host);
        *bank_len = core_blocks + 1;

        let prelude = self.arena.prelude_f32.as_slice::<f32>()[..row_elems].to_vec();
        self.arena.cur_f32.as_slice_mut::<f32>()[..row_elems].copy_from_slice(&prelude);
        let cur_bf16 = self.arena.cur_bf16.as_slice_mut::<u16>();
        for (idx, &val) in prelude.iter().enumerate() {
            cur_bf16[idx] = f32_to_bf16(val);
        }
        let p_len = *prelude_blocks * row_elems;
        let p_blocks = self.arena.prelude_blocks_f32.as_slice::<f32>()[..p_len].to_vec();
        self.arena.blocks_f32.as_slice_mut::<f32>()[..p_len].copy_from_slice(&p_blocks);
        *num_blocks = *prelude_blocks;
    }

    pub(super) fn run_embed(&mut self, m_rows: usize) -> Result<f64, Error> {
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_embed(&self.ctx, &mut batch, &self.weights, &self.arena, m_rows);
        Ok(batch.commit_and_wait()?)
    }

    pub(super) fn run_cross_pass_messages(
        &mut self,
        layer_idx: usize,
        m_rows: usize,
        bank_len: usize,
    ) -> Result<f64, Error> {
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_cross_pass(
            &self.ctx,
            &mut batch,
            &self.weights,
            &self.arena,
            (layer_idx, m_rows, bank_len),
        );
        Ok(batch.commit_and_wait()?)
    }

    pub(super) fn stage_cur_into_blocks(&mut self, m_rows: usize, num_blocks: usize) {
        let row_elems = m_rows * self.arena.hidden;
        let cur_copy = self.arena.cur_f32.as_slice::<f32>()[..row_elems].to_vec();
        self.arena.blocks_f32.as_slice_mut::<f32>()
            [num_blocks * row_elems..(num_blocks + 1) * row_elems]
            .copy_from_slice(&cur_copy);
    }

    pub(super) fn run_layer_visit(
        &mut self,
        args: &LayerRunArgs,
        cache: &mut ModelCache,
    ) -> Result<f64, Error> {
        self.stage_cur_into_blocks(args.m_rows, args.num_blocks);

        let dense_mode = if args.m_rows <= 8 {
            DenseMode::Bf16Gemv
        } else {
            DenseMode::Bf16Tiled
        };
        let is_boundary = self.weights.layers[args.layer_idx].is_block_boundary;

        let mut batch1 = self.ctx.begin_batch()?;
        ops::encode_attention_and_router(
            &self.ctx,
            &mut batch1,
            (
                &self.weights.config.text_config,
                &self.weights.layers[args.layer_idx],
            ),
            (&self.arena, &cache.visits[args.visit_idx]),
            (args, dense_mode),
        );
        let gpu1 = batch1.commit_and_wait()?;

        let next_blocks = self.stage_post_attn_residual(args.m_rows, args.num_blocks, is_boundary);

        let mut batch2 = self.ctx.begin_batch()?;
        ops::encode_mlp_prep_and_router(
            &self.ctx,
            &mut batch2,
            (
                &self.weights.config.text_config,
                &self.weights.layers[args.layer_idx],
            ),
            &self.arena,
            (args, next_blocks),
        );
        let gpu2 = batch2.commit_and_wait()?;

        let active_experts = build_expert_csr(
            &mut self.arena,
            args.m_rows,
            self.weights.config.text_config.n_routed_experts,
        );
        let mut batch3 = self.ctx.begin_batch()?;
        ops::encode_grouped_moe_and_sconv(
            &self.ctx,
            &mut batch3,
            (
                &self.weights.config.text_config,
                &self.weights.layers[args.layer_idx],
            ),
            (&self.arena, &cache.visits[args.visit_idx]),
            (args, active_experts),
        );
        let gpu3 = batch3.commit_and_wait()?;
        Ok(gpu1 + gpu2 + gpu3)
    }

    fn stage_post_attn_residual(
        &mut self,
        m_rows: usize,
        num_blocks: usize,
        is_boundary: bool,
    ) -> usize {
        let row_elems = m_rows * self.arena.hidden;
        let next_blocks = num_blocks + usize::from(is_boundary);
        let res_copy: Vec<f32> = if is_boundary {
            let values: Vec<f32> = self.arena.attn_conv_bf16.as_slice::<u16>()[..row_elems]
                .iter()
                .map(|&bits| bf16_to_f32(bits))
                .collect();
            self.arena.residual_f32.as_slice_mut::<f32>()[..row_elems].copy_from_slice(&values);
            values
        } else {
            self.arena.residual_f32.as_slice::<f32>()[..row_elems].to_vec()
        };
        self.arena.blocks_f32.as_slice_mut::<f32>()
            [next_blocks * row_elems..(next_blocks + 1) * row_elems]
            .copy_from_slice(&res_copy);
        next_blocks
    }

    pub(super) fn run_final_head_norm(
        &mut self,
        m_rows: usize,
        num_blocks: usize,
    ) -> Result<f64, Error> {
        self.stage_cur_into_blocks(m_rows, num_blocks);
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_final_norm(
            &self.ctx,
            &mut batch,
            &self.weights,
            &self.arena,
            (m_rows, num_blocks),
        );
        Ok(batch.commit_and_wait()?)
    }

    pub(super) fn copy_blocks_out(&self, m_rows: usize, num_blocks: usize) -> Vec<Vec<f32>> {
        let row_elems = m_rows * self.arena.hidden;
        let all = self.arena.blocks_f32.as_slice::<f32>();
        (0..num_blocks)
            .map(|blk| all[blk * row_elems..(blk + 1) * row_elems].to_vec())
            .collect()
    }

    pub(super) fn load_blocks_into_arena(&mut self, blocks: &[Vec<f32>], m_rows: usize) {
        let row_elems = m_rows * self.arena.hidden;
        let dst = self.arena.blocks_f32.as_slice_mut::<f32>();
        for (blk, data) in blocks.iter().enumerate() {
            dst[blk * row_elems..(blk + 1) * row_elems].copy_from_slice(data);
        }
    }

    fn read_cur_bf16(&self, m_rows: usize) -> Vec<u16> {
        let elems = m_rows * self.arena.hidden;
        self.arena.cur_f32.as_slice::<f32>()[..elems]
            .iter()
            .map(|&val| f32_to_bf16(val))
            .collect()
    }

    pub(super) fn read_final_normed(&self, m_rows: usize) -> Vec<u16> {
        self.arena.final_normed.as_slice::<u16>()[..m_rows * self.arena.hidden].to_vec()
    }
}

#[derive(Default)]
struct LoopWalkState {
    num_blocks: usize,
    prelude_blocks: usize,
    bank_len: usize,
}

#[cfg(test)]
mod tests {
    use super::{Engine, ForwardRequest};
    use crate::cache::ModelCache;
    use crate::config::{LoopConfig, ModelConfig, TextConfig};
    use crate::gpu::MetalContext;
    use crate::lm_head::SamplingSpec;
    use crate::reference::{CpuReferenceState, forward_token_cpu};
    use crate::weights::{ModelWeights, build_synthetic_host_model};

    fn tiny_looped_config() -> ModelConfig {
        ModelConfig {
            model_type: "inkling2_loop".to_owned(),
            eos_token_id: 500,
            text_config: TextConfig {
                hidden_size: 64,
                num_hidden_layers: 6,
                vocab_size: 512,
                unpadded_vocab_size: Some(504),
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 32,
                d_rel: 16,
                rel_extent: 32,
                log_scaling_n_floor: Some(8.0),
                log_scaling_alpha: 0.1,
                rms_norm_eps: 1e-6,
                use_value_norm_no_gamma: true,
                qk_l2_clip_threshold: 22.627_417,
                rel_l2_clip_threshold: 8.0,
                local_layer_ids: vec![0, 2, 4],
                sconv_kernel_size: 4,
                final_logit_softcapping: 30.0,
                sliding_window_size: 16,
                n_layers_per_attn_res_block: 2,
                attn_res_normalize_values: true,
                n_routed_experts: 16,
                num_experts_per_tok: 4,
                intermediate_size: 64,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 4.0,
                loop_config: Some(LoopConfig {
                    core_start: 2,
                    core_end: 4,
                    num_passes: 3,
                    gate_rank: 16,
                    is_varloop: false,
                }),
                model_max_length: 128,
            },
            mtp_config: None,
        }
    }

    #[test]
    fn gpu_engine_matches_independent_cpu_reference_on_looped_inkling2() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let config = tiny_looped_config();
        let host = build_synthetic_host_model(config.clone(), 777);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();
        let mut gpu_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        let mut cpu_state = CpuReferenceState::new(&config.text_config);

        let prompt = [7u32, 42, 13, 99, 5, 18];
        for (step, &token) in prompt.iter().enumerate() {
            let (cpu_norm, cpu_logits) = forward_token_cpu(&host, &mut cpu_state, token);
            engine
                .forward_block(
                    &ForwardRequest {
                        tokens: &[token],
                        positions: None,
                        tree_parents: None,
                        tree_masks: None,
                        record_spec_hist: false,
                        capture_visits: &[1, 5, 10],
                    },
                    &mut gpu_cache,
                )
                .unwrap();
            let gpu_norm = engine.read_final_normed_f32(0);
            let max_diff = cpu_norm
                .iter()
                .zip(&gpu_norm)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "step {step}: GPU vs CPU final hidden diverged by {max_diff}"
            );

            let cpu_best = cpu_logits
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(idx, _)| idx as u32)
                .unwrap();
            let gpu_sample = engine
                .sample_row_exact(
                    0,
                    SamplingSpec {
                        softcap: config.text_config.final_logit_softcapping,
                        temperature: 0.0,
                        seed: 0,
                        position: step as u32,
                    },
                )
                .unwrap();
            assert_eq!(
                gpu_sample.token, cpu_best,
                "step {step}: greedy token mismatch GPU {} vs CPU {}",
                gpu_sample.token, cpu_best
            );
        }
    }

    #[test]
    fn wavefront_looped_prefill_matches_sequential_prefill() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let config = tiny_looped_config();
        let host = build_synthetic_host_model(config.clone(), 999);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();

        let prompt: Vec<u32> = (1..=15).map(|n| (n * 17) % 500).collect();

        let mut seq_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        for &tok in &prompt {
            engine
                .forward_block(
                    &ForwardRequest {
                        tokens: &[tok],
                        positions: None,
                        tree_parents: None,
                        tree_masks: None,
                        record_spec_hist: false,
                        capture_visits: &[],
                    },
                    &mut seq_cache,
                )
                .unwrap();
        }
        let seq_last = engine.read_final_normed_f32(0);

        let mut wave_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        let out = engine
            .prefill_wavefront(&prompt, &mut wave_cache, 3, &[])
            .unwrap();
        let wave_last = engine.read_final_normed_f32(out.num_tokens - 1);

        let max_diff = seq_last
            .iter()
            .zip(&wave_last)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "wavefront prefill diverged from sequential prefill by {max_diff}"
        );
        assert_eq!(wave_cache.seq_len, seq_cache.seq_len);
    }
}
