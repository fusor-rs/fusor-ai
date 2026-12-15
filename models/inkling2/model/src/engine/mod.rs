pub mod arena;
mod ops;
mod wavefront;

use crate::Error;
use crate::cache::ModelCache;
use crate::config::TextConfig;
use crate::float16::bf16_to_f32;
use crate::gpu::params::LoopBoundaryParams;
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use crate::lm_head::{BatchSampleInput, SampleOutcome, SamplingSpec};
use crate::weights::ModelWeights;
use arena::{Arena, MAX_CAPTURES};
use ops::{BankNorm, LayerRunArgs, SequenceMode};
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

#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardPhaseProfile {
    pub norms_ctrl_ms: f64,
    pub dense_ms: f64,
    pub conv_attn_ms: f64,
    pub router_csr_ms: f64,
    pub moe_nvfp4_ms: f64,
    pub moe_mxfp8_ms: f64,
    pub moe_combine_ms: f64,
    pub nvfp4_unique_sum: usize,
    pub mxfp8_unique_sum: usize,
}

impl Engine {
    /// Profiles GPU time per phase across all 48 visits on `tokens` (without
    /// advancing `cache.seq_len`, using separate phase batches for GPU timers).
    pub fn profile_forward_phases(
        &mut self,
        tokens: &[u32],
        cache: &mut ModelCache,
    ) -> Result<ForwardPhaseProfile, Error> {
        let m_rows = tokens.len();
        self.upload_request_inputs(
            &ForwardRequest {
                tokens,
                positions: None,
                tree_parents: None,
                tree_masks: None,
                record_spec_hist: true,
                capture_visits: &[],
            },
            cache.seq_len,
        );
        let visits = self.weights.config.text_config.layer_visits();
        let mut prof = ForwardPhaseProfile::default();
        let mut state = LoopWalkState::default();
        prof.norms_ctrl_ms += self.run_embed(m_rows)? * 1000.0;
        for (visit_idx, &layer_idx) in visits.iter().enumerate() {
            self.profile_one_visit((visit_idx, layer_idx, m_rows), cache, &mut state, &mut prof)?;
        }
        prof.norms_ctrl_ms += self.run_final_head_norm(m_rows, state.num_blocks)? * 1000.0;
        Ok(prof)
    }

    fn profile_one_visit(
        &mut self,
        dims: (usize, usize, usize),
        cache: &ModelCache,
        state: &mut LoopWalkState,
        prof: &mut ForwardPhaseProfile,
    ) -> Result<(), Error> {
        let (visit_idx, layer_idx, m_rows) = dims;
        let text = &self.weights.config.text_config;
        let layer = &self.weights.layers[layer_idx];
        let mut batch = self.ctx.begin_batch()?;
        let has_messages = self.encode_visit_loop_state(&mut batch, dims, state);
        if has_messages {
            ops::encode_cross_pass(
                &self.ctx,
                &mut batch,
                &self.weights,
                &self.arena,
                (layer_idx, m_rows, state.bank_len, BankNorm::PreNormed),
            );
        }
        ops::encode_attn_input_norm(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            (m_rows, state.num_blocks, has_messages),
        );
        prof.norms_ctrl_ms += batch.commit_and_wait()? * 1000.0;

        let shared = layer.is_sliding && !has_messages;
        let args = LayerRunArgs {
            visit_idx,
            layer_idx,
            m_rows,
            num_blocks: state.num_blocks,
            has_messages,
            prefix_len: cache.seq_len,
            mode: SequenceMode::LinearSpeculative,
            has_pos_buf: false,
        };
        self.profile_visit_attn_and_mlp(&args, cache, shared, prof)?;
        state.num_blocks += usize::from(layer.is_block_boundary);
        Ok(())
    }

    fn profile_visit_attn_and_mlp(
        &self,
        args: &LayerRunArgs,
        cache: &ModelCache,
        shared_qkv: bool,
        prof: &mut ForwardPhaseProfile,
    ) -> Result<(), Error> {
        let text = &self.weights.config.text_config;
        let layer = &self.weights.layers[args.layer_idx];
        let visit = &cache.visits[args.visit_idx];

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_qkvrsg_projections(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            (args.m_rows, shared_qkv),
        );
        ops::encode_dyn_conv_projections(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            args.m_rows,
        );
        prof.dense_ms += batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_conv_kv_and_flash_attn(
            &self.ctx,
            &mut batch,
            (text, layer),
            (&self.arena, visit),
            args,
        );
        prof.conv_attn_ms += batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_dense(
            &self.ctx,
            &mut batch,
            &layer.attn.o_proj,
            (
                &self.arena.attn_out,
                &self.arena.o_out,
                &self.arena.dummy_f32,
            ),
            args.m_rows,
        );
        prof.dense_ms += batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_attn_post_conv(&self.ctx, &mut batch, layer, (&self.arena, visit), args);
        prof.conv_attn_ms += batch.commit_and_wait()? * 1000.0;

        let next_blocks = args.num_blocks + usize::from(layer.is_block_boundary);
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_mlp_norm_only(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            (args, next_blocks),
        );
        prof.norms_ctrl_ms += batch.commit_and_wait()? * 1000.0;

        self.profile_visit_moe(args, visit, prof)
    }

    fn profile_visit_moe(
        &self,
        args: &LayerRunArgs,
        visit: &crate::cache::VisitCache,
        prof: &mut ForwardPhaseProfile,
    ) -> Result<(), Error> {
        let text = &self.weights.config.text_config;
        let layer = &self.weights.layers[args.layer_idx];

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_router(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            args.m_rows,
        );
        ops::encode_moe_csr(&self.ctx, &mut batch, text, &self.arena, args.m_rows);
        prof.router_csr_ms += batch.commit_and_wait()? * 1000.0;
        let indirect = self.arena.router.indirect_args.as_slice::<u32>();
        let unique = (indirect[1] + indirect[7]) as usize;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_moe_experts_only(
            &self.ctx,
            &mut batch,
            (text, layer),
            &self.arena,
            args.m_rows,
        );
        let moe_ms = batch.commit_and_wait()? * 1000.0;
        match layer.moe.experts {
            crate::weights::ExpertWeights::Nvfp4 { .. } => {
                prof.moe_nvfp4_ms += moe_ms;
                prof.nvfp4_unique_sum += unique;
            }
            crate::weights::ExpertWeights::Mxfp8 { .. } => {
                prof.moe_mxfp8_ms += moe_ms;
                prof.mxfp8_unique_sum += unique;
            }
        }

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_moe_combine_only(&self.ctx, &mut batch, text, &self.arena, args.m_rows);
        prof.moe_combine_ms += batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_mlp_post_conv(&self.ctx, &mut batch, layer, (&self.arena, visit), args);
        prof.conv_attn_ms += batch.commit_and_wait()? * 1000.0;
        Ok(())
    }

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

    /// Contiguous `[capture_visits.len(), m_rows, hidden_size]` BF16 buffer populated
    /// in `req.capture_visits` order (including `visit == total_visits` = `final_normed`)
    /// inside the single forward `CommandBatch`.
    pub fn captured_taps_bf16_buffer(&self) -> &MetalBuffer {
        &self.arena.capture_bf16
    }

    pub fn captured_tap_offset_bytes(&self, tap_slot: usize, m_rows: usize) -> usize {
        tap_slot * m_rows * self.arena.hidden * size_of::<u16>()
    }

    pub fn final_normed_bf16_buffer(&self) -> &MetalBuffer {
        &self.arena.final_normed
    }

    pub fn embed_tokens_bf16_buffer(&self) -> &MetalBuffer {
        &self.weights.embed_tokens
    }

    pub fn embed_norm_bf16_buffer(&self) -> &MetalBuffer {
        &self.weights.embed_norm
    }

    pub fn lm_head_bf16_buffer(&self) -> &MetalBuffer {
        &self.weights.lm_head.w_bf16
    }

    pub fn lm_head_vocab_size(&self) -> usize {
        self.weights.lm_head.vocab_size
    }

    pub fn last_lm_head_stats(&self) -> (usize, bool) {
        self.weights.lm_head.last_batch_stats()
    }

    /// Runs `req` through all 48 visits AND Exact Cauchy-Schwarz `lm_head` in a
    /// single zero-sync `CommandBatch` (when `m_rows <= MAX_LM_BATCH`).
    pub fn forward_and_sample_batch_exact(
        &mut self,
        req: &ForwardRequest<'_>,
        cache: &mut ModelCache,
        sample: (Option<&[u32]>, &[u32], SamplingSpec),
    ) -> Result<(Vec<(u32, f32)>, f64), Error> {
        let (draft_ids, positions, spec) = sample;
        let m_rows = req.tokens.len();
        if m_rows == 0 || m_rows > self.arena.max_batch || positions.len() != m_rows {
            return Err(Error::Request(format!(
                "invalid fused forward+sample batch size {m_rows}"
            )));
        }
        if m_rows > crate::lm_head::MAX_LM_BATCH {
            let fwd_s = self.forward_block_gpu_only(req, cache)?;
            let (rows, lm_s) = self.sample_batch_exact(draft_ids, positions, spec)?;
            return Ok((rows, fwd_s + lm_s));
        }
        self.upload_request_inputs(req, cache.seq_len);
        let lm_params = self
            .weights
            .lm_head
            .prepare_fused_batch(draft_ids, positions, spec);
        let visits = self.weights.config.text_config.layer_visits();
        let mode = match (req.tree_parents.is_some(), req.record_spec_hist) {
            (true, _) => SequenceMode::Tree,
            (false, true) => SequenceMode::LinearSpeculative,
            (false, false) => SequenceMode::Linear,
        };
        let mut batch = self.ctx.begin_batch()?;
        self.encode_full_forward(&mut batch, req, cache, (&visits, m_rows, mode));
        self.weights.lm_head.encode_batch_pipeline(
            &self.ctx,
            &mut batch,
            (&self.arena.final_normed, 0),
            &lm_params,
        );
        let mut gpu_s = batch.commit_and_wait()?;
        if !req.record_spec_hist {
            cache.seq_len += m_rows;
        }
        let (rows, fb_s) = self.weights.lm_head.finish_fused_batch(
            &self.ctx,
            (&self.arena.final_normed, 0),
            &lm_params,
        )?;
        gpu_s += fb_s;
        Ok((rows, gpu_s))
    }

    /// Runs `tokens` (`1..=max_batch`) through all 48 layer visits on Metal GPU
    /// inside a single zero-sync `CommandBatch`, leaving final normalized hidden
    /// states in `self.arena.final_normed` and any `req.capture_visits` taps in
    /// `self.captured_taps_bf16_buffer()` without copying captures to CPU.
    pub fn forward_block_gpu_only(
        &mut self,
        req: &ForwardRequest<'_>,
        cache: &mut ModelCache,
    ) -> Result<f64, Error> {
        let (_, gpu_s) = self.run_forward_batch(req, cache)?;
        Ok(gpu_s)
    }

    /// Runs `tokens` (`1..=max_batch`) through all 48 layer visits on Metal GPU
    /// inside a single zero-sync `CommandBatch`, leaving final normalized hidden
    /// states in `self.arena.final_normed`.
    pub fn forward_block(
        &mut self,
        req: &ForwardRequest<'_>,
        cache: &mut ModelCache,
    ) -> Result<ForwardOutput, Error> {
        let m_rows = req.tokens.len();
        let (captured_slots, gpu_s) = self.run_forward_batch(req, cache)?;
        let captures = self.collect_captures(&captured_slots, m_rows);
        Ok(ForwardOutput {
            num_tokens: m_rows,
            captures,
            gpu_seconds: gpu_s,
        })
    }

    fn run_forward_batch(
        &mut self,
        req: &ForwardRequest<'_>,
        cache: &mut ModelCache,
    ) -> Result<(Vec<(usize, usize)>, f64), Error> {
        let m_rows = req.tokens.len();
        if m_rows == 0 || m_rows > self.arena.max_batch {
            return Err(Error::Request(format!(
                "batch size {m_rows} outside 1..={}",
                self.arena.max_batch
            )));
        }
        self.upload_request_inputs(req, cache.seq_len);

        let visits = self.weights.config.text_config.layer_visits();
        let mode = match (req.tree_parents.is_some(), req.record_spec_hist) {
            (true, _) => SequenceMode::Tree,
            (false, true) => SequenceMode::LinearSpeculative,
            (false, false) => SequenceMode::Linear,
        };

        let mut batch = self.ctx.begin_batch()?;
        let captured_slots =
            self.encode_full_forward(&mut batch, req, cache, (&visits, m_rows, mode));
        let gpu_s = batch.commit_and_wait()?;
        if !req.record_spec_hist {
            cache.seq_len += m_rows;
        }
        Ok((captured_slots, gpu_s))
    }

    /// Samples token at `row_idx` from `arena.final_normed` using Exact
    /// Cauchy-Schwarz Branch-and-Bound `lm_head`.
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

    /// Samples `positions.len()` rows from `arena.final_normed` in a single
    /// zero-sync batched Exact Cauchy-Schwarz GPU pass.
    pub fn sample_batch_exact(
        &mut self,
        draft_ids: Option<&[u32]>,
        positions: &[u32],
        spec: SamplingSpec,
    ) -> Result<(Vec<(u32, f32)>, f64), Error> {
        self.weights.lm_head.sample_batch_exact(
            &self.ctx,
            BatchSampleInput {
                hidden_bf16: &self.arena.final_normed,
                draft_ids,
                positions,
            },
            spec,
        )
    }

    pub fn read_final_normed_f32(&self, row_idx: usize) -> Vec<f32> {
        let start = row_idx * self.arena.hidden;
        self.arena.final_normed.as_slice::<u16>()[start..start + self.arena.hidden]
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect()
    }

    fn encode_full_forward(
        &self,
        batch: &mut CommandBatch<'_>,
        req: &ForwardRequest<'_>,
        cache: &ModelCache,
        plan: (&[usize], usize, SequenceMode),
    ) -> Vec<(usize, usize)> {
        let (visits, m_rows, mode) = plan;
        let text = &self.weights.config.text_config;
        let elems = m_rows * self.arena.hidden;

        ops::encode_embed(&self.ctx, batch, &self.weights, &self.arena, m_rows);

        let mut state = LoopWalkState::default();
        let mut captured_slots = Vec::new();

        for (visit_idx, &layer_idx) in visits.iter().enumerate() {
            let has_messages =
                self.encode_visit_loop_state(batch, (visit_idx, layer_idx, m_rows), &mut state);
            self.maybe_capture_visit(
                batch,
                req.capture_visits,
                (visit_idx, elems),
                &mut captured_slots,
            );
            if has_messages {
                ops::encode_cross_pass(
                    &self.ctx,
                    batch,
                    &self.weights,
                    &self.arena,
                    (layer_idx, m_rows, state.bank_len, BankNorm::PreNormed),
                );
            }
            ops::encode_layer_visit(
                &self.ctx,
                batch,
                (text, &self.weights.layers[layer_idx]),
                (&self.arena, &cache.visits[visit_idx]),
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
            );
            state.num_blocks += usize::from(self.weights.layers[layer_idx].is_block_boundary);
        }

        ops::encode_final_norm(
            &self.ctx,
            batch,
            &self.weights,
            &self.arena,
            (m_rows, state.num_blocks),
        );
        self.maybe_capture_final(
            batch,
            req.capture_visits,
            (visits.len(), elems),
            &mut captured_slots,
        );
        captured_slots
    }

    fn maybe_capture_visit(
        &self,
        batch: &mut CommandBatch<'_>,
        requested: &[usize],
        target: (usize, usize),
        captured_slots: &mut Vec<(usize, usize)>,
    ) {
        let (visit_idx, elems) = target;
        if let Some(slot) = requested
            .iter()
            .take(MAX_CAPTURES)
            .position(|&id| id == visit_idx)
        {
            ops::encode_capture_cur_bf16(&self.ctx, batch, &self.arena, slot, elems);
            captured_slots.push((visit_idx, slot));
        }
    }

    fn maybe_capture_final(
        &self,
        batch: &mut CommandBatch<'_>,
        requested: &[usize],
        target: (usize, usize),
        captured_slots: &mut Vec<(usize, usize)>,
    ) {
        let (final_visit, elems) = target;
        if let Some(slot) = requested
            .iter()
            .take(MAX_CAPTURES)
            .position(|&id| id == final_visit)
        {
            ops::encode_capture_final_bf16(&self.ctx, batch, &self.arena, slot, elems);
            captured_slots.push((final_visit, slot));
        }
    }

    fn encode_visit_loop_state(
        &self,
        batch: &mut CommandBatch<'_>,
        dims: (usize, usize, usize),
        state: &mut LoopWalkState,
    ) -> bool {
        let (visit_idx, layer_idx, m_rows) = dims;
        let text = &self.weights.config.text_config;
        let Some(looped) = &text.loop_config else {
            return false;
        };
        if layer_idx == looped.core_start {
            let first_pass = visit_idx == layer_idx;
            ops::encode_loop_boundary(
                &self.ctx,
                batch,
                &self.arena,
                LoopBoundaryParams {
                    rows: m_rows as u32,
                    hidden_size: text.hidden_size as u32,
                    num_blocks: state.num_blocks as u32,
                    prelude_blocks: state.prelude_blocks as u32,
                    is_first_pass: u32::from(first_pass),
                    eps: text.rms_norm_eps,
                },
            );
            if first_pass {
                state.prelude_blocks = state.num_blocks;
            } else {
                let start_block = state.prelude_blocks + 1;
                state.bank_len = state.num_blocks.saturating_sub(start_block) + 1;
                state.num_blocks = state.prelude_blocks;
            }
        }
        state.bank_len > 0 && layer_idx < looped.core_end
    }

    fn collect_captures(
        &self,
        slots: &[(usize, usize)],
        m_rows: usize,
    ) -> HashMap<usize, Vec<u16>> {
        let mut captures = HashMap::new();
        let elems = m_rows * self.arena.hidden;
        let buf = self.arena.capture_bf16.as_slice::<u16>();
        for &(visit_idx, slot) in slots {
            captures.insert(visit_idx, buf[slot * elems..(slot + 1) * elems].to_vec());
        }
        captures
    }

    pub(super) fn prefill_sequential(
        &mut self,
        tokens: &[u32],
        cache: &mut ModelCache,
        chunk_size: usize,
        capture_visits: &[usize],
    ) -> Result<ForwardOutput, Error> {
        let mut total_gpu = 0.0f64;
        let mut last_tokens = 0usize;
        let mut all_captures: HashMap<usize, Vec<u16>> = HashMap::new();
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
            last_tokens = out.num_tokens;
            for (visit_id, data) in out.captures {
                all_captures
                    .entry(visit_id)
                    .or_insert_with(|| Vec::with_capacity(tokens.len() * self.arena.hidden))
                    .extend_from_slice(&data);
            }
        }
        Ok(ForwardOutput {
            num_tokens: last_tokens,
            captures: all_captures,
            gpu_seconds: total_gpu,
        })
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
            (layer_idx, m_rows, bank_len, BankNorm::Raw),
        );
        Ok(batch.commit_and_wait()?)
    }

    pub(super) fn run_layer_visit(
        &mut self,
        args: &LayerRunArgs,
        cache: &mut ModelCache,
    ) -> Result<f64, Error> {
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_layer_visit(
            &self.ctx,
            &mut batch,
            (
                &self.weights.config.text_config,
                &self.weights.layers[args.layer_idx],
            ),
            (&self.arena, &cache.visits[args.visit_idx]),
            args,
        );
        Ok(batch.commit_and_wait()?)
    }

    pub(super) fn run_final_head_norm(
        &mut self,
        m_rows: usize,
        num_blocks: usize,
    ) -> Result<f64, Error> {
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
    fn fp4_fp8_bitwise_half_exhaustively_matches_reference() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let fp4_buf = ctx.alloc_typed::<f32>(16).unwrap();
        let fp8_buf = ctx.alloc_typed::<f32>(256).unwrap();
        let mut batch = ctx.begin_batch().unwrap();
        batch.set_pipeline(&ctx.pipelines().bitwise_decode_parity_probe);
        batch.set_buffer(0, &fp4_buf, 0);
        batch.set_buffer(1, &fp8_buf, 0);
        batch.dispatch([1, 1, 1], [64, 1, 1]);
        batch.commit_and_wait().unwrap();

        let ref_fp4: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (nib, (&got, &exp)) in fp4_buf.as_slice::<f32>().iter().zip(&ref_fp4).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "NVFP4 nibble {nib} bit mismatch"
            );
        }

        let got_fp8 = fp8_buf.as_slice::<f32>();
        for byte in 0u8..=255u8 {
            if (byte & 0x7F) == 0x7F {
                continue;
            }
            let sign = if (byte >> 7) != 0 { -1.0f32 } else { 1.0f32 };
            let exp_bits = ((byte >> 3) & 0xF) as i32;
            let mant = (byte & 0x7) as f32;
            let expected = if exp_bits == 0 {
                sign * (mant / 512.0)
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp_bits - 7)
            };
            assert_eq!(
                got_fp8[byte as usize].to_bits(),
                expected.to_bits(),
                "FP8 E4M3FN byte 0x{byte:02X} bit mismatch"
            );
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

        let prompt: Vec<u32> = (0..20).map(|idx| (idx * 23 + 7) % 500).collect();
        for (step, &token) in prompt.iter().enumerate() {
            let (cpu_norm, cpu_logits) = forward_token_cpu(&host, &mut cpu_state, token);
            let out = engine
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
            assert_eq!(out.captures.len(), 3);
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

    fn run_sequential_gumbel_tail(
        engine: &mut Engine,
        cache: &mut ModelCache,
        tokens: &[u32],
        start_step: usize,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        for (step, &tok) in tokens.iter().enumerate() {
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
                    cache,
                )
                .unwrap();
            if step >= start_step {
                let samp = engine
                    .sample_row_exact(
                        0,
                        SamplingSpec {
                            softcap: 30.0,
                            temperature: 0.8,
                            seed: 99,
                            position: step as u32,
                        },
                    )
                    .unwrap();
                out.push(samp.token);
            }
        }
        out
    }

    #[test]
    fn single_cmdbuf_batched_block_matches_sequential_across_sliding_wraparound() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let mut config = tiny_looped_config();
        config.text_config.hidden_size = 128;
        config.text_config.intermediate_size = 128;
        config.text_config.n_routed_experts = 8;
        let host = build_synthetic_host_model(config.clone(), 31415);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();

        let tokens: Vec<u32> = (0..22).map(|idx| (idx * 31 + 11) % 500).collect();
        let mut seq_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        let seq_tokens = run_sequential_gumbel_tail(&mut engine, &mut seq_cache, &tokens, 14);

        let mut blk_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        for slice in [&tokens[..14], &tokens[14..22]] {
            engine
                .forward_block(
                    &ForwardRequest {
                        tokens: slice,
                        positions: None,
                        tree_parents: None,
                        tree_masks: None,
                        record_spec_hist: false,
                        capture_visits: &[],
                    },
                    &mut blk_cache,
                )
                .unwrap();
        }
        let positions: Vec<u32> = (14u32..22u32).collect();
        let (batched, _) = engine
            .sample_batch_exact(
                Some(&seq_tokens),
                &positions,
                SamplingSpec {
                    softcap: 30.0,
                    temperature: 0.8,
                    seed: 99,
                    position: 14,
                },
            )
            .unwrap();
        let got_tokens: Vec<u32> = batched.into_iter().map(|(tok, _)| tok).collect();
        assert_eq!(got_tokens, seq_tokens);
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

        let prompt: Vec<u32> = (1..=15).map(|num| (num * 17) % 500).collect();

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

    struct FlashInvarianceFixture {
        q_buf: crate::gpu::MetalBuffer,
        r_buf: crate::gpu::MetalBuffer,
        sinks: crate::gpu::MetalBuffer,
        gate: crate::gpu::MetalBuffer,
        rel_proj_t: crate::gpu::MetalBuffer,
        k_cache: crate::gpu::MetalBuffer,
        v_cache: crate::gpu::MetalBuffer,
        positions: crate::gpu::MetalBuffer,
        masks: crate::gpu::MetalBuffer,
        partials: crate::gpu::MetalBuffer,
    }

    fn build_flash_invariance_fixture(ctx: &MetalContext) -> FlashInvarianceFixture {
        use crate::float16::f32_to_bf16;
        let mut state = 777u64;
        let mut gen_bf16 = |cnt: usize| -> Vec<u16> {
            (0..cnt)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let val = (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 0.6;
                    f32_to_bf16(val)
                })
                .collect()
        };
        let kv_cap = 320usize;
        FlashInvarianceFixture {
            q_buf: ctx.upload_slice(&gen_bf16(8 * 24 * 128)).unwrap(),
            r_buf: ctx.upload_slice(&gen_bf16(8 * 24 * 16)).unwrap(),
            sinks: ctx.upload_slice(&gen_bf16(8 * 24)).unwrap(),
            gate: ctx.upload_slice(&gen_bf16(8 * 24 * 128)).unwrap(),
            rel_proj_t: ctx.upload_slice(&gen_bf16(512 * 16)).unwrap(),
            k_cache: ctx.upload_slice(&gen_bf16(kv_cap * 8 * 128)).unwrap(),
            v_cache: ctx.upload_slice(&gen_bf16(kv_cap * 8 * 128)).unwrap(),
            positions: ctx
                .upload_slice(&(300u32..308u32).collect::<Vec<_>>())
                .unwrap(),
            masks: ctx.upload_slice(&[0xFFu64; 8]).unwrap(),
            partials: ctx
                .alloc_typed::<f32>(8 * 24 * super::arena::FLASH_SPLITS * 130)
                .unwrap(),
        }
    }

    fn run_flash_subbatch(
        ctx: &MetalContext,
        fix: &FlashInvarianceFixture,
        mode: (u32, u32, u32),
        slice: (usize, usize),
    ) -> Vec<u16> {
        use super::arena::{flash_split_count, flash_split_keys};
        let (sliding_win, ring_size, kv_cap) = mode;
        let (start_tok, m_rows) = slice;
        let split_keys = flash_split_keys(kv_cap as usize);
        let prefix = (300 + start_tok) as u32;
        let total = (prefix as usize) + m_rows;
        let span = if sliding_win > 0 {
            total.min(sliding_win as usize + m_rows)
        } else {
            total
        };
        let params = crate::gpu::params::FlashAttnSplitParams {
            rows: m_rows as u32,
            n_heads: 24,
            n_kv: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 512,
            sliding_win,
            ring_size,
            prefix_len: prefix,
            use_tree: 0,
            apply_gate: 1,
            has_pos_buf: 1,
            num_splits: flash_split_count(span, split_keys),
            kv_capacity: kv_cap,
            split_keys: split_keys as u32,
        };
        let out_buf = ctx.alloc_typed::<u16>(m_rows * 24 * 128).unwrap();
        dispatch_flash_subbatch(ctx, fix, &out_buf, start_tok, &params);
        out_buf.as_slice::<u16>().to_vec()
    }

    fn dispatch_flash_subbatch(
        ctx: &MetalContext,
        fix: &FlashInvarianceFixture,
        out_buf: &crate::gpu::MetalBuffer,
        start_tok: usize,
        params: &crate::gpu::params::FlashAttnSplitParams,
    ) {
        use super::arena::{FLASH_ROWS, FLASH_THREADS};
        let q_off = start_tok * 24 * 128 * 2;
        let row_blocks = (params.rows * 3).div_ceil(FLASH_ROWS as u32);
        let mut batch = ctx.begin_batch().unwrap();
        batch.set_pipeline(&ctx.pipelines().gqa_flash_attn_split);
        batch.set_buffer(0, &fix.q_buf, q_off);
        batch.set_buffer(1, &fix.r_buf, start_tok * 24 * 16 * 2);
        batch.set_buffer(2, &fix.rel_proj_t, 0);
        batch.set_buffer(3, &fix.k_cache, 0);
        batch.set_buffer(4, &fix.v_cache, 0);
        batch.set_buffer(5, &fix.positions, start_tok * 4);
        batch.set_buffer(6, &fix.masks, start_tok * 8);
        batch.set_buffer(7, &fix.partials, 0);
        batch.set_bytes(8, params);
        batch.set_buffer(9, &fix.sinks, start_tok * 24 * 2);
        batch.set_buffer(10, &fix.gate, q_off);
        batch.set_buffer(11, out_buf, 0);
        batch.dispatch([row_blocks, 8, params.num_splits], [FLASH_THREADS, 1, 1]);
        if params.num_splits > 1 {
            batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_merge);
            batch.set_buffer(0, &fix.partials, 0);
            batch.set_buffer(1, &fix.sinks, start_tok * 24 * 2);
            batch.set_buffer(2, &fix.gate, q_off);
            batch.set_buffer(3, &fix.positions, start_tok * 4);
            batch.set_buffer(4, out_buf, 0);
            batch.set_bytes(5, params);
            batch.dispatch([params.rows, 24, 1], [32, 1, 1]);
        }
        batch.commit_and_wait().unwrap();
    }

    #[test]
    fn gqa_flash_attn_is_bit_exact_across_batch_sizes_and_sliding_wraparound() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let fix = build_flash_invariance_fixture(&ctx);
        for mode in [(64u32, 128u32, 128u32), (0u32, 0u32, 320u32)] {
            let full_m8 = run_flash_subbatch(&ctx, &fix, mode, (0, 8));
            let mut from_m1 = Vec::with_capacity(full_m8.len());
            for tok in 0..8 {
                from_m1.extend_from_slice(&run_flash_subbatch(&ctx, &fix, mode, (tok, 1)));
            }
            let mut from_m4 = Vec::with_capacity(full_m8.len());
            for base in [0usize, 4] {
                from_m4.extend_from_slice(&run_flash_subbatch(&ctx, &fix, mode, (base, 4)));
            }
            assert_eq!(
                full_m8, from_m1,
                "M=8 vs 8xM=1 bit mismatch for mode={mode:?}"
            );
            assert_eq!(
                full_m8, from_m4,
                "M=8 vs 2xM=4 bit mismatch for mode={mode:?}"
            );
        }
    }
}
