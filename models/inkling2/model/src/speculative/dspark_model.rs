//! 3-layer mixed Q8_0/Q4_0 GPU DFlash/DSpark speculative drafter for Inkling 2 Mini.
//!
//! Loads `mtp.safetensors` directly via mmap, quantizes the 3 transformer layers to
//! Q8_0 and the target `lm_head` / folded `hidden_out` readouts to packed Q4_0 on
//! Metal GPU at startup, and executes full-block bidirectional drafting plus the
//! 3-beam GPU-resident Markov RNN inside a single `CommandBatch`.

use crate::Error;
use crate::config::MtpConfig;
use crate::engine::Engine;
use crate::float16::{bf16_to_f32, f32_to_bf16};
use crate::speculative::dspark::{DraftProposal, DraftRequest};
use crate::speculative::dspark_ops::{
    AddRmsNormParams, BidirAttnParams, DSPARK_METAL_SOURCE, DSparkChoice, DSparkPipelines,
    DflareMixParams, EmbedAnchorParams, MARKOV_VOCAB_TILE, MarkovContextParams, MarkovLogitsParams,
    MarkovScratch, MarkovStepParams, Q4Matrix, QkNormRopeParams, encode_add_rmsnorm,
    encode_bidir_attn, encode_dflare_mix, encode_embed_anchor, encode_markov_context,
    encode_markov_logits_and_reduce, encode_markov_rnn_step, encode_q4_gemm_bf16,
    encode_q4_gemm_bf16_offset, encode_qk_norm_rope, encode_swiglu, fold_hidden_out_gpu,
    quantize_gpu_bf16, quantize_gpu_bf16_q4,
};
use crate::speculative::tree::CandidateNode;
use crate::weights::MappedSafetensors;
use metal::{CommandBatch, MetalBuffer, MetalContext};
use std::collections::HashMap;
use std::path::Path;

const MAX_CTX_CHUNK: usize = 256;
const MAX_PENDING_TAPS: usize = 64;
const MAX_TAPS: usize = 8;
const ALT_FORK_MIN_PROB: f32 = 0.06;
const BEAM_STEP_DISCOUNT: f32 = 1.0;
const BEAM_MAX_STEPS: usize = 4;

struct DraftLayerWeights {
    window: Option<usize>,
    dflare_norm: MetalBuffer,
    input_norm: MetalBuffer,
    post_attn_norm: MetalBuffer,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    k_norm_ctx: MetalBuffer,
    q_proj: Q4Matrix,
    k_proj: Q4Matrix,
    v_proj: Q4Matrix,
    k_proj_ctx: Q4Matrix,
    v_proj_ctx: Q4Matrix,
    o_proj: Q4Matrix,
    gate_proj: Q4Matrix,
    up_proj: Q4Matrix,
    down_proj: Q4Matrix,
}

struct MarkovHeadWeights {
    dflare_norm: MetalBuffer,
    markov_w1: MetalBuffer,
    rnn_w: MetalBuffer,
    rnn_b: MetalBuffer,
    fold_w: Q4Matrix,
    fold_b: MetalBuffer,
}

pub struct DSparkModel {
    ctx: MetalContext,
    pipes: DSparkPipelines,
    config: MtpConfig,
    vocab_size: usize,
    eos_token_id: u32,
    target_layer_ids: Vec<usize>,
    alpha_rows: Vec<[f32; MAX_TAPS]>,
    mask_embed: MetalBuffer,
    final_norm: MetalBuffer,
    layers: Vec<DraftLayerWeights>,
    markov: MarkovHeadWeights,
    draft_lm_head: Q4Matrix,
}

struct LayerKvCache {
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    cap: usize,
    window: Option<usize>,
}

struct DSparkWorkspace {
    ctx_taps_bf16: MetalBuffer,
    ctx_mixed: MetalBuffer,
    ctx_k: MetalBuffer,
    ctx_v: MetalBuffer,
    block_x: MetalBuffer,
    block_res: MetalBuffer,
    block_normed: MetalBuffer,
    blk_q: MetalBuffer,
    blk_k: MetalBuffer,
    blk_v: MetalBuffer,
    blk_attn: MetalBuffer,
    blk_gate: MetalBuffer,
    blk_up: MetalBuffer,
    blk_act: MetalBuffer,
    base_logits: MetalBuffer,
    f_rnn: MetalBuffer,
    markov_ctx: MetalBuffer,
    markov_state: MetalBuffer,
    markov_latent: MetalBuffer,
    step_tokens: MetalBuffer,
    tg_top_tok: MetalBuffer,
    tg_top_score: MetalBuffer,
    tg_top_logit: MetalBuffer,
    tg_lse: MetalBuffer,
    choices_out: MetalBuffer,
}

pub struct DSparkCache {
    layers: Vec<LayerKvCache>,
    work: DSparkWorkspace,
    pending_taps: MetalBuffer,
    last_tap: MetalBuffer,
    pub offset: usize,
    valid_start: usize,
    pending_count: usize,
    has_last_tap: bool,
    kv_dim: usize,
    hidden: usize,
    num_taps: usize,
}

#[derive(Clone)]
struct LayerKvSnapshot {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    stored_slots: usize,
    is_sliding: bool,
}

#[derive(Clone)]
pub struct DSparkCacheSnapshot {
    pub tokens: Vec<u32>,
    pub offset: usize,
    valid_start: usize,
    has_last_tap: bool,
    last_tap_bytes: Vec<u8>,
    layers: Vec<LayerKvSnapshot>,
}

pub struct DSparkPrefixCache {
    max_entries: usize,
    by_tenant: HashMap<String, Vec<DSparkCacheSnapshot>>,
}

impl DSparkPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            by_tenant: HashMap::new(),
        }
    }

    pub fn restore_exact(
        &self,
        tenant: &str,
        prefix_tokens: &[u32],
        cache: &mut DSparkCache,
    ) -> bool {
        let Some(entries) = self.by_tenant.get(tenant) else {
            return false;
        };
        for snap in entries.iter().rev() {
            if snap.tokens.as_slice() == prefix_tokens && cache.restore(snap) {
                return true;
            }
        }
        false
    }

    pub fn insert(&mut self, tenant: &str, snap: DSparkCacheSnapshot) {
        let list = self.by_tenant.entry(tenant.to_owned()).or_default();
        list.retain(|item| item.tokens != snap.tokens);
        list.push(snap);
        while list.len() > self.max_entries {
            list.remove(0);
        }
    }
}

pub struct HostDraftLayer {
    pub dflare_norm: Vec<u16>,
    pub input_norm: Vec<u16>,
    pub post_attn_norm: Vec<u16>,
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    pub k_norm_ctx: Vec<u16>,
    pub q_proj: Vec<u16>,
    pub k_proj: Vec<u16>,
    pub v_proj: Vec<u16>,
    pub k_proj_ctx: Vec<u16>,
    pub v_proj_ctx: Vec<u16>,
    pub o_proj: Vec<u16>,
    pub gate_proj: Vec<u16>,
    pub up_proj: Vec<u16>,
    pub down_proj: Vec<u16>,
}

pub struct HostDSpark {
    pub fuse_weight: Vec<f32>,
    pub mask_embed: Vec<u16>,
    pub final_norm: Vec<u16>,
    pub layers: Vec<HostDraftLayer>,
    pub markov_dflare_norm: Vec<u16>,
    pub markov_w1: Vec<u16>,
    pub rnn_w: Vec<u16>,
    pub rnn_b: Vec<u16>,
    pub hidden_out_w: Vec<f32>,
    pub hidden_out_b: Vec<f32>,
}

impl DSparkModel {
    /// Loads the 3-layer DSpark drafter from `<folder>/mtp.safetensors` when present.
    pub fn try_load(folder: &Path, engine: &Engine) -> Result<Option<Self>, Error> {
        let Some(mtp) = engine.weights.config.mtp_config.clone() else {
            return Ok(None);
        };
        let mtp_path = folder.join("mtp.safetensors");
        if !mtp_path.is_file() {
            return Ok(None);
        }
        let mapped = MappedSafetensors::open(&mtp_path)?;
        Self::from_safetensors(&mtp, &mapped, engine).map(Some)
    }

    pub fn from_safetensors(
        config: &MtpConfig,
        mapped: &MappedSafetensors,
        engine: &Engine,
    ) -> Result<Self, Error> {
        validate_mtp_config(config)?;
        let ctx = MetalContext::with_source(DSPARK_METAL_SOURCE)?;
        let pipes = DSparkPipelines::load(&ctx)?;
        let target_layer_ids = resolve_target_layers(config, engine);
        let num_taps = target_layer_ids.len();

        let fuse_f32 = read_f32_tensor(mapped, "fuse_weight")?;
        let alpha_rows = compute_alpha_rows(&fuse_f32, config.num_hidden_layers + 1, num_taps)?;
        let mask_embed = ctx.upload_slice(&read_bf16_tensor(mapped, "mask_embed")?)?;
        let final_norm = ctx.upload_slice(&read_bf16_tensor(mapped, "norm.weight")?)?;

        let max_proj_elems = max_projection_elements(config);
        let mut stage = ctx.alloc_typed::<u16>(max_proj_elems)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(load_layer_from_st(
                (&ctx, &pipes),
                config,
                mapped,
                &mut stage,
                layer_idx,
            )?);
        }
        let markov = load_markov_from_st((&ctx, &pipes), config, mapped, engine)?;
        let vocab_size = engine.lm_head_vocab_size();
        let draft_lm_head = quantize_gpu_bf16_q4(
            &ctx,
            &pipes,
            engine.lm_head_bf16_buffer(),
            vocab_size,
            config.hidden_size,
        )?;
        Ok(Self {
            ctx,
            pipes,
            config: config.clone(),
            vocab_size,
            eos_token_id: engine.weights.config.eos_token_id,
            target_layer_ids,
            alpha_rows,
            mask_embed,
            final_norm,
            layers,
            markov,
            draft_lm_head,
        })
    }

    pub fn from_host(
        config: &MtpConfig,
        host: &HostDSpark,
        engine: &Engine,
    ) -> Result<Self, Error> {
        validate_mtp_config(config)?;
        let ctx = MetalContext::with_source(DSPARK_METAL_SOURCE)?;
        let pipes = DSparkPipelines::load(&ctx)?;
        let target_layer_ids = resolve_target_layers(config, engine);
        let num_taps = target_layer_ids.len();
        let alpha_rows =
            compute_alpha_rows(&host.fuse_weight, config.num_hidden_layers + 1, num_taps)?;
        let mask_embed = ctx.upload_slice(&host.mask_embed)?;
        let final_norm = ctx.upload_slice(&host.final_norm)?;

        let mut stage = ctx.alloc_typed::<u16>(max_projection_elements(config))?;
        let mut layers = Vec::with_capacity(host.layers.len());
        for (layer_idx, host_layer) in host.layers.iter().enumerate() {
            layers.push(load_layer_from_host(
                (&ctx, &pipes),
                config,
                host_layer,
                &mut stage,
                layer_idx,
            )?);
        }
        let markov = load_markov_from_host((&ctx, &pipes), config, host, engine)?;
        let vocab_size = engine.lm_head_vocab_size();
        let draft_lm_head = quantize_gpu_bf16_q4(
            &ctx,
            &pipes,
            engine.lm_head_bf16_buffer(),
            vocab_size,
            config.hidden_size,
        )?;
        Ok(Self {
            ctx,
            pipes,
            config: config.clone(),
            vocab_size,
            eos_token_id: engine.weights.config.eos_token_id,
            target_layer_ids,
            alpha_rows,
            mask_embed,
            final_norm,
            layers,
            markov,
            draft_lm_head,
        })
    }

    pub fn config(&self) -> &MtpConfig {
        &self.config
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn new_cache(&self, max_kv_size: usize) -> Result<DSparkCache, Error> {
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        let hidden = self.config.hidden_size;
        let num_taps = self.target_layer_ids.len();
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let cap = layer
                .window
                .unwrap_or_else(|| max_kv_size.max(self.config.block_size * 4));
            layers.push(LayerKvCache {
                k_buf: self.ctx.alloc_typed::<u16>(cap * kv_dim)?,
                v_buf: self.ctx.alloc_typed::<u16>(cap * kv_dim)?,
                cap,
                window: layer.window,
            });
        }
        let work = alloc_workspace(&self.ctx, &self.config, self.vocab_size, num_taps)?;
        Ok(DSparkCache {
            layers,
            work,
            pending_taps: self
                .ctx
                .alloc_typed::<u16>(MAX_PENDING_TAPS * num_taps * hidden)?,
            last_tap: self.ctx.alloc_typed::<u16>(num_taps * hidden)?,
            offset: 0,
            valid_start: 0,
            pending_count: 0,
            has_last_tap: false,
            kv_dim,
            hidden,
            num_taps,
        })
    }

    /// Ingests host-resident prompt taps (one slice per `target_layer_ids` entry)
    /// produced by `Engine::prefill_wavefront` into the 3-layer draft KV cache.
    pub fn ingest_host_taps(
        &self,
        cache: &mut DSparkCache,
        taps_by_visit: &[&[u16]],
        num_tokens: usize,
    ) -> Result<f64, Error> {
        if num_tokens == 0 {
            return Ok(0.0);
        }
        if taps_by_visit.len() != cache.num_taps {
            return Err(Error::Request(format!(
                "expected {} tap visits, got {}",
                cache.num_taps,
                taps_by_visit.len()
            )));
        }
        let mut total_gpu = 0.0f64;
        let mut start = 0usize;
        while start < num_tokens {
            let chunk = (num_tokens - start).min(MAX_CTX_CHUNK);
            pack_host_taps_chunk(
                &mut cache.work.ctx_taps_bf16,
                taps_by_visit,
                start,
                chunk,
                cache.hidden,
            );
            let mut batch = self.ctx.begin_batch()?;
            for layer_idx in 0..self.layers.len() {
                self.encode_ctx_ingest(
                    &mut batch,
                    (
                        &cache.work.ctx_taps_bf16,
                        &cache.work,
                        &cache.layers[layer_idx],
                    ),
                    layer_idx,
                    (cache.offset, chunk),
                );
            }
            total_gpu += batch.commit_and_wait()?;
            if start + chunk == num_tokens {
                copy_last_tap_from_host(
                    &mut cache.last_tap,
                    taps_by_visit,
                    num_tokens - 1,
                    cache.hidden,
                );
                cache.has_last_tap = true;
            }
            cache.offset += chunk;
            start += chunk;
        }
        Ok(total_gpu)
    }

    /// Gathers accepted target taps directly in unified memory without a GPU round-trip.
    pub fn stage_accepted_taps(
        &self,
        cache: &mut DSparkCache,
        engine: &Engine,
        m_rows: usize,
        accepted_nodes: &[usize],
    ) -> Result<f64, Error> {
        if accepted_nodes.is_empty() {
            return Ok(0.0);
        }
        if accepted_nodes.len() > MAX_PENDING_TAPS {
            return Err(Error::Request(format!(
                "accepted_nodes {} exceeds MAX_PENDING_TAPS {MAX_PENDING_TAPS}",
                accepted_nodes.len()
            )));
        }
        let mut gpu_s = 0.0f64;
        if cache.pending_count > 0 {
            gpu_s += self.flush_pending_taps(cache)?;
        }
        let src = engine.captured_taps_bf16_buffer().as_slice::<u16>();
        let dst = cache.pending_taps.as_slice_mut::<u16>();
        let hidden = cache.hidden;
        let num_taps = cache.num_taps;
        for (out_r, &src_r) in accepted_nodes.iter().enumerate() {
            for tap in 0..num_taps {
                let src_off = (tap * m_rows + src_r) * hidden;
                let dst_off = (out_r * num_taps + tap) * hidden;
                dst[dst_off..dst_off + hidden].copy_from_slice(&src[src_off..src_off + hidden]);
            }
        }
        cache.pending_count = accepted_nodes.len();
        cache.has_last_tap = true;
        Ok(gpu_s)
    }

    /// Flushes staged target taps into the draft KV cache without generating a draft block
    /// (used when a zero-cost SAM hit skips neural drafting for a step).
    pub fn flush_pending_taps(&self, cache: &mut DSparkCache) -> Result<f64, Error> {
        if cache.pending_count == 0 {
            return Ok(0.0);
        }
        let pending = cache.pending_count;
        let mut batch = self.ctx.begin_batch()?;
        for layer_idx in 0..self.layers.len() {
            self.encode_ctx_ingest(
                &mut batch,
                (&cache.pending_taps, &cache.work, &cache.layers[layer_idx]),
                layer_idx,
                (cache.offset, pending),
            );
        }
        let gpu_s = batch.commit_and_wait()?;
        let tap_elems = cache.num_taps * cache.hidden;
        let src_start = (pending - 1) * tap_elems;
        let last_slice = &cache.pending_taps.as_slice::<u16>()[src_start..src_start + tap_elems];
        cache.last_tap.as_slice_mut::<u16>()[..tap_elems].copy_from_slice(last_slice);
        cache.offset += pending;
        cache.pending_count = 0;
        cache.has_last_tap = true;
        Ok(gpu_s)
    }

    /// Runs the full 3-layer DFlash/DSpark block + GPU Markov RNN in ONE `CommandBatch`.
    pub fn draft_block(
        &self,
        cache: &mut DSparkCache,
        engine: &Engine,
        req: DraftRequest,
    ) -> Result<(DraftProposal, f64), Error> {
        let count = req.max_depth.min(self.config.block_size.saturating_sub(1));
        if count == 0 || !cache.has_last_tap {
            return Ok((empty_proposal(), 0.0));
        }

        let pending = cache.pending_count;
        let block_offset = cache.offset + pending;
        let step_slice = cache.work.step_tokens.as_slice_mut::<u32>();
        step_slice[0] = req.last_token;
        step_slice[self.config.block_size + 1] = 0;
        step_slice[self.config.block_size + 4] = 0;

        let mut batch = self.ctx.begin_batch()?;
        encode_embed_anchor(
            &self.pipes,
            &mut batch,
            (
                engine.embed_tokens_bf16_buffer(),
                engine.embed_norm_bf16_buffer(),
                &self.mask_embed,
                &cache.work.block_x,
            ),
            EmbedAnchorParams {
                anchor_token: req.last_token,
                block_size: self.config.block_size as u32,
                hidden: self.config.hidden_size as u32,
                eps: engine.text_config().rms_norm_eps,
            },
        );
        for layer_idx in 0..self.layers.len() {
            self.encode_draft_layer(
                &mut batch,
                cache,
                layer_idx,
                (cache.offset, pending, block_offset),
            );
        }
        self.encode_head_and_markov(&mut batch, cache, count, req);
        let gpu_s = batch.commit_and_wait()?;

        if pending > 0 {
            let tap_elems = cache.num_taps * cache.hidden;
            let src_start = (pending - 1) * tap_elems;
            let last_slice =
                &cache.pending_taps.as_slice::<u16>()[src_start..src_start + tap_elems];
            cache.last_tap.as_slice_mut::<u16>()[..tap_elems].copy_from_slice(last_slice);
            cache.offset = block_offset;
            cache.pending_count = 0;
        }
        let choices = &cache.work.choices_out.as_slice::<DSparkChoice>()[..count];
        Ok((
            build_proposal_from_choices(choices, self.eos_token_id),
            gpu_s,
        ))
    }

    /// Profiles the 3-layer DSpark drafter broken into transformer layers,
    /// draft `lm_head` projection, and sequential Markov RNN steps (in ms).
    pub fn profile_draft_phases(
        &self,
        cache: &mut DSparkCache,
        engine: &Engine,
        req: DraftRequest,
    ) -> Result<(f64, f64, f64), Error> {
        let count = req.max_depth.min(self.config.block_size.saturating_sub(1));
        if count == 0 || !cache.has_last_tap {
            return Ok((0.0, 0.0, 0.0));
        }
        let block_offset = cache.offset;
        let step_slice = cache.work.step_tokens.as_slice_mut::<u32>();
        step_slice[0] = req.last_token;
        step_slice[self.config.block_size + 1] = 0;
        step_slice[self.config.block_size + 4] = 0;
        let mut batch = self.ctx.begin_batch()?;
        encode_embed_anchor(
            &self.pipes,
            &mut batch,
            (
                engine.embed_tokens_bf16_buffer(),
                engine.embed_norm_bf16_buffer(),
                &self.mask_embed,
                &cache.work.block_x,
            ),
            EmbedAnchorParams {
                anchor_token: req.last_token,
                block_size: self.config.block_size as u32,
                hidden: self.config.hidden_size as u32,
                eps: engine.text_config().rms_norm_eps,
            },
        );
        for layer_idx in 0..self.layers.len() {
            self.encode_draft_layer(
                &mut batch,
                cache,
                layer_idx,
                (cache.offset, 0, block_offset),
            );
        }
        let layers_ms = batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        self.encode_head_base_and_ctx(&mut batch, cache, count);
        let head_ms = batch.commit_and_wait()? * 1000.0;

        let mut batch = self.ctx.begin_batch()?;
        self.encode_markov_steps(&mut batch, &cache.work, count, req);
        let markov_ms = batch.commit_and_wait()? * 1000.0;
        Ok((layers_ms, head_ms, markov_ms))
    }

    fn encode_ctx_ingest(
        &self,
        batch: &mut CommandBatch<'_>,
        bufs: (&MetalBuffer, &DSparkWorkspace, &LayerKvCache),
        layer_idx: usize,
        span: (usize, usize),
    ) {
        let (taps_buf, work, kv) = bufs;
        let (base_offset, count) = span;
        if count == 0 {
            return;
        }
        let layer = &self.layers[layer_idx];
        let skip = layer.window.map_or(0, |win| count.saturating_sub(win));
        let eff_len = count - skip;
        let write_offset = base_offset + skip;

        encode_dflare_mix(
            &self.pipes,
            batch,
            (taps_buf, &layer.dflare_norm, &work.ctx_mixed),
            DflareMixParams {
                num_tokens: eff_len as u32,
                num_taps: self.target_layer_ids.len() as u32,
                hidden: self.config.hidden_size as u32,
                src_token_offset: skip as u32,
                eps: self.config.rms_norm_eps,
                alpha: self.alpha_rows[layer_idx],
            },
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.ctx_mixed, &layer.k_proj_ctx, &work.ctx_k),
            eff_len,
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.ctx_mixed, &layer.v_proj_ctx, &work.ctx_v),
            eff_len,
        );
        encode_qk_norm_rope(
            &self.pipes,
            batch,
            (&work.ctx_k, &work.ctx_v, &layer.k_norm_ctx),
            (&kv.k_buf, &kv.v_buf),
            QkNormRopeParams {
                num_tokens: eff_len as u32,
                num_heads: self.config.num_key_value_heads as u32,
                head_dim: self.config.head_dim as u32,
                pos_offset: write_offset as u32,
                cache_cap: kv.cap as u32,
                write_kv_cache: 1,
                eps: self.config.rms_norm_eps,
                log_rope_theta: self.config.rope_theta.ln(),
            },
        );
    }

    fn encode_draft_layer(
        &self,
        batch: &mut CommandBatch<'_>,
        cache: &DSparkCache,
        layer_idx: usize,
        offsets: (usize, usize, usize),
    ) {
        let (base_offset, pending, block_offset) = offsets;
        let layer = &self.layers[layer_idx];
        let kv = &cache.layers[layer_idx];
        let work = &cache.work;
        let blk = self.config.block_size;

        encode_add_rmsnorm(
            &self.pipes,
            batch,
            (&work.block_x, &work.block_res, &layer.input_norm),
            (&work.block_res, &work.block_normed),
            AddRmsNormParams {
                rows: blk as u32,
                hidden: self.config.hidden_size as u32,
                has_residual: u32::from(layer_idx > 0),
                eps: self.config.rms_norm_eps,
            },
        );
        if pending > 0 {
            self.encode_ctx_ingest(
                batch,
                (&cache.pending_taps, work, kv),
                layer_idx,
                (base_offset, pending),
            );
        }
        self.encode_layer_attn(batch, (layer, kv, work), (block_offset, cache.valid_start));
        self.encode_layer_mlp(batch, layer, work);
    }

    fn encode_layer_attn(
        &self,
        batch: &mut CommandBatch<'_>,
        ctx: (&DraftLayerWeights, &LayerKvCache, &DSparkWorkspace),
        pos_bounds: (usize, usize),
    ) {
        let (layer, kv, work) = ctx;
        let (block_offset, valid_start) = pos_bounds;
        let blk = self.config.block_size;
        self.encode_layer_qkv_rope(batch, (layer, kv, work), block_offset);
        let ctx_start = kv
            .window
            .map_or(0, |win| block_offset.saturating_sub(win))
            .max(valid_start)
            .min(block_offset);
        encode_bidir_attn(
            &self.pipes,
            batch,
            (&work.blk_q, &work.blk_k, &work.blk_v),
            (&kv.k_buf, &kv.v_buf, &work.blk_attn),
            BidirAttnParams {
                block_size: blk as u32,
                num_heads: self.config.num_attention_heads as u32,
                num_kv_heads: self.config.num_key_value_heads as u32,
                head_dim: self.config.head_dim as u32,
                ctx_start: ctx_start as u32,
                ctx_count: (block_offset - ctx_start) as u32,
                cache_cap: kv.cap as u32,
                scale: 1.0 / (self.config.head_dim as f32).sqrt(),
            },
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.blk_attn, &layer.o_proj, &work.block_x),
            blk,
        );
    }

    fn encode_layer_qkv_rope(
        &self,
        batch: &mut CommandBatch<'_>,
        ctx: (&DraftLayerWeights, &LayerKvCache, &DSparkWorkspace),
        block_offset: usize,
    ) {
        let (layer, kv, work) = ctx;
        let blk = self.config.block_size;
        let rope_base = QkNormRopeParams {
            num_tokens: blk as u32,
            num_heads: self.config.num_attention_heads as u32,
            head_dim: self.config.head_dim as u32,
            pos_offset: block_offset as u32,
            cache_cap: kv.cap as u32,
            write_kv_cache: 0,
            eps: self.config.rms_norm_eps,
            log_rope_theta: self.config.rope_theta.ln(),
        };
        for (proj, dst) in [
            (&layer.q_proj, &work.blk_q),
            (&layer.k_proj, &work.blk_k),
            (&layer.v_proj, &work.blk_v),
        ] {
            encode_q4_gemm_bf16(&self.pipes, batch, (&work.block_normed, proj, dst), blk);
        }
        encode_qk_norm_rope(
            &self.pipes,
            batch,
            (&work.blk_q, &work.blk_v, &layer.q_norm),
            (&kv.k_buf, &kv.v_buf),
            rope_base,
        );
        encode_qk_norm_rope(
            &self.pipes,
            batch,
            (&work.blk_k, &work.blk_v, &layer.k_norm),
            (&kv.k_buf, &kv.v_buf),
            QkNormRopeParams {
                num_heads: self.config.num_key_value_heads as u32,
                ..rope_base
            },
        );
    }

    fn encode_layer_mlp(
        &self,
        batch: &mut CommandBatch<'_>,
        layer: &DraftLayerWeights,
        work: &DSparkWorkspace,
    ) {
        let blk = self.config.block_size;
        encode_add_rmsnorm(
            &self.pipes,
            batch,
            (&work.block_x, &work.block_res, &layer.post_attn_norm),
            (&work.block_res, &work.block_normed),
            AddRmsNormParams {
                rows: blk as u32,
                hidden: self.config.hidden_size as u32,
                has_residual: 1,
                eps: self.config.rms_norm_eps,
            },
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.block_normed, &layer.gate_proj, &work.blk_gate),
            blk,
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.block_normed, &layer.up_proj, &work.blk_up),
            blk,
        );
        encode_swiglu(
            &self.pipes,
            batch,
            (&work.blk_gate, &work.blk_up, &work.blk_act),
            blk * self.config.intermediate_size,
        );
        encode_q4_gemm_bf16(
            &self.pipes,
            batch,
            (&work.blk_act, &layer.down_proj, &work.block_x),
            blk,
        );
    }

    fn encode_head_and_markov(
        &self,
        batch: &mut CommandBatch<'_>,
        cache: &DSparkCache,
        count: usize,
        req: DraftRequest,
    ) {
        self.encode_head_base_and_ctx(batch, cache, count);
        self.encode_markov_steps(batch, &cache.work, count, req);
    }

    fn encode_head_base_and_ctx(
        &self,
        batch: &mut CommandBatch<'_>,
        cache: &DSparkCache,
        count: usize,
    ) {
        let work = &cache.work;
        let hidden = self.config.hidden_size;
        encode_add_rmsnorm(
            &self.pipes,
            batch,
            (&work.block_x, &work.block_res, &self.final_norm),
            (&work.block_res, &work.block_normed),
            AddRmsNormParams {
                rows: self.config.block_size as u32,
                hidden: hidden as u32,
                has_residual: 1,
                eps: self.config.rms_norm_eps,
            },
        );
        encode_q4_gemm_bf16_offset(
            &self.pipes,
            batch,
            (&work.block_normed, &self.draft_lm_head, &work.base_logits),
            (1, count),
        );
        let (f_tap_buf, f_tap_offset) = if cache.pending_count > 0 {
            (&cache.pending_taps, cache.pending_count - 1)
        } else {
            (&cache.last_tap, 0)
        };
        encode_dflare_mix(
            &self.pipes,
            batch,
            (f_tap_buf, &self.markov.dflare_norm, &work.f_rnn),
            DflareMixParams {
                num_tokens: 1,
                num_taps: self.target_layer_ids.len() as u32,
                hidden: hidden as u32,
                src_token_offset: f_tap_offset as u32,
                eps: self.config.rms_norm_eps,
                alpha: self.alpha_rows[self.layers.len()],
            },
        );
        encode_markov_context(
            &self.pipes,
            batch,
            (
                &work.block_normed,
                &work.f_rnn,
                &self.markov.rnn_w,
                &self.markov.rnn_b,
            ),
            &work.markov_ctx,
            MarkovContextParams {
                count: count as u32,
                hidden: hidden as u32,
                rank: self.config.markov_rank as u32,
            },
        );
    }

    fn encode_markov_steps(
        &self,
        batch: &mut CommandBatch<'_>,
        work: &DSparkWorkspace,
        count: usize,
        req: DraftRequest,
    ) {
        let hidden = self.config.hidden_size as u32;
        let rank = self.config.markov_rank as u32;
        let block_size = self.config.block_size as u32;
        let seed_lo = req.sampling.seed as u32;
        let seed_hi = (req.sampling.seed >> 32) as u32;
        let scratch = MarkovScratch {
            tg_top_tok: &work.tg_top_tok,
            tg_top_score: &work.tg_top_score,
            tg_top_logit: &work.tg_top_logit,
            tg_lse: &work.tg_lse,
            step_tokens: &work.step_tokens,
            choices_out: &work.choices_out,
        };
        for step_idx in 0..count {
            encode_markov_rnn_step(
                &self.pipes,
                batch,
                (
                    &work.step_tokens,
                    &self.markov.markov_w1,
                    &self.markov.rnn_w,
                    &work.markov_ctx,
                ),
                (&work.markov_state, &work.markov_latent),
                MarkovStepParams {
                    step_idx: step_idx as u32,
                    hidden,
                    rank,
                    block_size,
                },
            );
            encode_markov_logits_and_reduce(
                &self.pipes,
                batch,
                (
                    &self.markov.fold_w,
                    &self.markov.fold_b,
                    &work.base_logits,
                    &work.markov_latent,
                ),
                &scratch,
                (
                    MarkovLogitsParams {
                        vocab_size: self.vocab_size as u32,
                        rank,
                        step_idx: step_idx as u32,
                        sampling_pos: req.sampling.position.saturating_add(step_idx as u32),
                        softcap: req.sampling.softcap,
                        temperature: req.sampling.temperature,
                        seed_lo,
                        seed_hi,
                        num_tgs: 0,
                        block_size,
                    },
                    count as u32,
                ),
            );
        }
    }
}

impl DSparkCache {
    pub fn reset(&mut self) {
        self.reset_at(0);
    }

    pub fn reset_at(&mut self, offset: usize) {
        self.offset = offset;
        self.valid_start = offset;
        self.pending_count = 0;
        self.has_last_tap = false;
    }

    pub fn has_context(&self) -> bool {
        self.has_last_tap
    }

    pub fn snapshot(&self, tokens: &[u32]) -> DSparkCacheSnapshot {
        let mut layers = Vec::with_capacity(self.layers.len());
        let row_bytes = self.kv_dim * size_of::<u16>();
        for kv in &self.layers {
            let stored_slots = self.offset.min(kv.cap);
            let copy_bytes = stored_slots * row_bytes;
            layers.push(LayerKvSnapshot {
                k_bytes: kv.k_buf.as_bytes()[..copy_bytes].to_vec(),
                v_bytes: kv.v_buf.as_bytes()[..copy_bytes].to_vec(),
                stored_slots,
                is_sliding: kv.window.is_some(),
            });
        }
        DSparkCacheSnapshot {
            tokens: tokens.to_vec(),
            offset: self.offset,
            valid_start: self.valid_start,
            has_last_tap: self.has_last_tap,
            last_tap_bytes: self.last_tap.as_bytes().to_vec(),
            layers,
        }
    }

    pub fn restore(&mut self, snap: &DSparkCacheSnapshot) -> bool {
        if snap.layers.len() != self.layers.len() {
            return false;
        }
        let row_bytes = self.kv_dim * size_of::<u16>();
        for (dst, src) in self.layers.iter_mut().zip(&snap.layers) {
            if src.stored_slots > dst.cap || src.is_sliding != dst.window.is_some() {
                return false;
            }
            let copy_bytes = src.stored_slots * row_bytes;
            dst.k_buf.as_bytes_mut()[..copy_bytes].copy_from_slice(&src.k_bytes);
            dst.v_buf.as_bytes_mut()[..copy_bytes].copy_from_slice(&src.v_bytes);
        }
        self.last_tap
            .as_bytes_mut()
            .copy_from_slice(&snap.last_tap_bytes);
        self.offset = snap.offset;
        self.valid_start = snap.valid_start;
        self.pending_count = 0;
        self.has_last_tap = snap.has_last_tap;
        true
    }
}

fn validate_mtp_config(config: &MtpConfig) -> Result<(), Error> {
    if config.num_hidden_layers == 0 || config.block_size < 2 {
        return Err(Error::Config(format!(
            "invalid mtp_config layers={} block_size={}",
            config.num_hidden_layers, config.block_size
        )));
    }
    if config.head_dim == 0 || config.head_dim > 128 || !config.head_dim.is_multiple_of(32) {
        return Err(Error::Config(format!(
            "invalid mtp head_dim {}",
            config.head_dim
        )));
    }
    if config.markov_rank == 0 || config.markov_rank > 256 || !config.markov_rank.is_multiple_of(32)
    {
        return Err(Error::Config(format!(
            "invalid mtp markov_rank {}",
            config.markov_rank
        )));
    }
    Ok(())
}

fn resolve_target_layers(config: &MtpConfig, engine: &Engine) -> Vec<usize> {
    if !config.target_layer_ids.is_empty() {
        return config.target_layer_ids.clone();
    }
    let total = engine.text_config().layer_visits().len();
    vec![5.min(total), 23.min(total), 41.min(total), total]
}

fn compute_alpha_rows(
    fuse_weight: &[f32],
    rows: usize,
    num_taps: usize,
) -> Result<Vec<[f32; MAX_TAPS]>, Error> {
    if num_taps == 0 || num_taps > MAX_TAPS || fuse_weight.len() < rows * num_taps {
        return Err(Error::Config(format!(
            "invalid fuse_weight len {} for {rows}x{num_taps}",
            fuse_weight.len()
        )));
    }
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let slice = &fuse_weight[row * num_taps..(row + 1) * num_taps];
        let max_val = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; MAX_TAPS];
        let mut sum_exp = 0.0f32;
        for (slot, &val) in exps.iter_mut().zip(slice) {
            let exp_val = (val - max_val).exp();
            *slot = exp_val;
            sum_exp += exp_val;
        }
        let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut row_alpha = [0.0f32; MAX_TAPS];
        for idx in 0..num_taps {
            row_alpha[idx] = bf16_to_f32(f32_to_bf16(exps[idx] * inv));
        }
        out.push(row_alpha);
    }
    Ok(out)
}

fn max_projection_elements(config: &MtpConfig) -> usize {
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    (q_dim * hidden).max(kv_dim * hidden).max(inter * hidden)
}

fn alloc_workspace(
    ctx: &MetalContext,
    config: &MtpConfig,
    vocab_size: usize,
    num_taps: usize,
) -> Result<DSparkWorkspace, Error> {
    let blk = config.block_size;
    let hidden = config.hidden_size;
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let inter = config.intermediate_size;
    let rank = config.markov_rank;
    let max_count = blk - 1;
    let num_tgs = vocab_size.div_ceil(MARKOV_VOCAB_TILE);

    Ok(DSparkWorkspace {
        ctx_taps_bf16: ctx.alloc_typed::<u16>(MAX_CTX_CHUNK * num_taps * hidden)?,
        ctx_mixed: ctx.alloc_typed::<u16>(MAX_CTX_CHUNK * hidden)?,
        ctx_k: ctx.alloc_typed::<u16>(MAX_CTX_CHUNK * kv_dim)?,
        ctx_v: ctx.alloc_typed::<u16>(MAX_CTX_CHUNK * kv_dim)?,
        block_x: ctx.alloc_typed::<u16>(blk * hidden)?,
        block_res: ctx.alloc_typed::<u16>(blk * hidden)?,
        block_normed: ctx.alloc_typed::<u16>(blk * hidden)?,
        blk_q: ctx.alloc_typed::<u16>(blk * q_dim)?,
        blk_k: ctx.alloc_typed::<u16>(blk * kv_dim)?,
        blk_v: ctx.alloc_typed::<u16>(blk * kv_dim)?,
        blk_attn: ctx.alloc_typed::<u16>(blk * q_dim)?,
        blk_gate: ctx.alloc_typed::<u16>(blk * inter)?,
        blk_up: ctx.alloc_typed::<u16>(blk * inter)?,
        blk_act: ctx.alloc_typed::<u16>(blk * inter)?,
        base_logits: ctx.alloc_typed::<u16>(max_count * vocab_size)?,
        f_rnn: ctx.alloc_typed::<u16>(hidden)?,
        markov_ctx: ctx.alloc_typed::<f32>(max_count * 3 * rank)?,
        markov_state: ctx.alloc_typed::<u16>(3 * rank)?,
        markov_latent: ctx.alloc_typed::<u16>(3 * rank)?,
        step_tokens: ctx.alloc_typed::<u32>(blk + 10)?,
        tg_top_tok: ctx.alloc_typed::<u32>(3 * num_tgs * 4)?,
        tg_top_score: ctx.alloc_typed::<f32>(3 * num_tgs * 4)?,
        tg_top_logit: ctx.alloc_typed::<f32>(3 * num_tgs * 4)?,
        tg_lse: ctx.alloc_typed::<f32>(3 * num_tgs * 2)?,
        choices_out: ctx.alloc_typed::<DSparkChoice>(max_count)?,
    })
}

fn load_layer_from_st(
    gpu: (&MetalContext, &DSparkPipelines),
    config: &MtpConfig,
    mapped: &MappedSafetensors,
    stage: &mut MetalBuffer,
    layer_idx: usize,
) -> Result<DraftLayerWeights, Error> {
    let (ctx, _) = gpu;
    let pfx = format!("layers.{layer_idx}");
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let is_local = config.local_layer_ids.contains(&layer_idx);
    let norm = |name: &str| -> Result<MetalBuffer, Error> {
        Ok(ctx.upload_slice(&read_bf16_tensor(mapped, &format!("{pfx}.{name}"))?)?)
    };
    let mut proj = |name: &str, shape: (usize, usize)| {
        quantize_st_proj(gpu, mapped, stage, &format!("{pfx}.{name}"), shape)
    };

    Ok(DraftLayerWeights {
        window: is_local.then_some(config.sliding_window_size),
        dflare_norm: norm("dflare_norm.weight")?,
        input_norm: norm("input_layernorm.weight")?,
        post_attn_norm: norm("post_attention_layernorm.weight")?,
        q_norm: norm("self_attn.q_norm.weight")?,
        k_norm: norm("self_attn.k_norm.weight")?,
        k_norm_ctx: norm("self_attn.k_norm_ctx.weight")?,
        q_proj: proj("self_attn.q_proj.weight", (q_dim, hidden))?,
        k_proj: proj("self_attn.k_proj.weight", (kv_dim, hidden))?,
        v_proj: proj("self_attn.v_proj.weight", (kv_dim, hidden))?,
        k_proj_ctx: proj("self_attn.k_proj_ctx.weight", (kv_dim, hidden))?,
        v_proj_ctx: proj("self_attn.v_proj_ctx.weight", (kv_dim, hidden))?,
        o_proj: proj("self_attn.o_proj.weight", (hidden, q_dim))?,
        gate_proj: proj("mlp.gate_proj.weight", (inter, hidden))?,
        up_proj: proj("mlp.up_proj.weight", (inter, hidden))?,
        down_proj: proj("mlp.down_proj.weight", (hidden, inter))?,
    })
}

fn load_layer_from_host(
    gpu: (&MetalContext, &DSparkPipelines),
    config: &MtpConfig,
    host: &HostDraftLayer,
    stage: &mut MetalBuffer,
    layer_idx: usize,
) -> Result<DraftLayerWeights, Error> {
    let (ctx, _) = gpu;
    let q_dim = config.num_attention_heads * config.head_dim;
    let kv_dim = config.num_key_value_heads * config.head_dim;
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let is_local = config.local_layer_ids.contains(&layer_idx);

    Ok(DraftLayerWeights {
        window: is_local.then_some(config.sliding_window_size),
        dflare_norm: ctx.upload_slice(&host.dflare_norm)?,
        input_norm: ctx.upload_slice(&host.input_norm)?,
        post_attn_norm: ctx.upload_slice(&host.post_attn_norm)?,
        q_norm: ctx.upload_slice(&host.q_norm)?,
        k_norm: ctx.upload_slice(&host.k_norm)?,
        k_norm_ctx: ctx.upload_slice(&host.k_norm_ctx)?,
        q_proj: quantize_slice_proj(gpu, stage, &host.q_proj, q_dim, hidden)?,
        k_proj: quantize_slice_proj(gpu, stage, &host.k_proj, kv_dim, hidden)?,
        v_proj: quantize_slice_proj(gpu, stage, &host.v_proj, kv_dim, hidden)?,
        k_proj_ctx: quantize_slice_proj(gpu, stage, &host.k_proj_ctx, kv_dim, hidden)?,
        v_proj_ctx: quantize_slice_proj(gpu, stage, &host.v_proj_ctx, kv_dim, hidden)?,
        o_proj: quantize_slice_proj(gpu, stage, &host.o_proj, hidden, q_dim)?,
        gate_proj: quantize_slice_proj(gpu, stage, &host.gate_proj, inter, hidden)?,
        up_proj: quantize_slice_proj(gpu, stage, &host.up_proj, inter, hidden)?,
        down_proj: quantize_slice_proj(gpu, stage, &host.down_proj, hidden, inter)?,
    })
}

fn load_markov_from_host(
    gpu: (&MetalContext, &DSparkPipelines),
    config: &MtpConfig,
    host: &HostDSpark,
    engine: &Engine,
) -> Result<MarkovHeadWeights, Error> {
    let (ctx, pipes) = gpu;
    let proj_w = ctx.upload_slice(&host.hidden_out_w)?;
    let proj_b = ctx.upload_slice(&host.hidden_out_b)?;
    let (fold_w, fold_b) = fold_hidden_out_gpu(
        ctx,
        pipes,
        engine.lm_head_bf16_buffer(),
        (&proj_w, &proj_b),
        (
            engine.lm_head_vocab_size(),
            config.hidden_size,
            config.markov_rank,
        ),
    )?;
    Ok(MarkovHeadWeights {
        dflare_norm: ctx.upload_slice(&host.markov_dflare_norm)?,
        markov_w1: ctx.upload_slice(&host.markov_w1)?,
        rnn_w: ctx.upload_slice(&host.rnn_w)?,
        rnn_b: ctx.upload_slice(&host.rnn_b)?,
        fold_w,
        fold_b,
    })
}

fn load_markov_from_st(
    gpu: (&MetalContext, &DSparkPipelines),
    config: &MtpConfig,
    mapped: &MappedSafetensors,
    engine: &Engine,
) -> Result<MarkovHeadWeights, Error> {
    let (ctx, pipes) = gpu;
    let proj_w = ctx.upload_slice(&read_f32_tensor(mapped, "markov_head.hidden_out.weight")?)?;
    let proj_b = ctx.upload_slice(&read_f32_tensor(mapped, "markov_head.hidden_out.bias")?)?;
    let (fold_w, fold_b) = fold_hidden_out_gpu(
        ctx,
        pipes,
        engine.lm_head_bf16_buffer(),
        (&proj_w, &proj_b),
        (
            engine.lm_head_vocab_size(),
            config.hidden_size,
            config.markov_rank,
        ),
    )?;
    Ok(MarkovHeadWeights {
        dflare_norm: ctx
            .upload_slice(&read_bf16_tensor(mapped, "markov_head.dflare_norm.weight")?)?,
        markov_w1: ctx.upload_slice(&read_bf16_tensor(mapped, "markov_head.markov_w1.weight")?)?,
        rnn_w: ctx.upload_slice(&read_bf16_tensor(mapped, "markov_head.rnn_proj.weight")?)?,
        rnn_b: ctx.upload_slice(&read_bf16_tensor(mapped, "markov_head.rnn_proj.bias")?)?,
        fold_w,
        fold_b,
    })
}

fn quantize_st_proj(
    gpu: (&MetalContext, &DSparkPipelines),
    mapped: &MappedSafetensors,
    stage: &mut MetalBuffer,
    name: &str,
    dims: (usize, usize),
) -> Result<Q4Matrix, Error> {
    let vals = read_bf16_tensor(mapped, name)?;
    quantize_slice_proj(gpu, stage, &vals, dims.0, dims.1)
}

fn quantize_slice_proj(
    gpu: (&MetalContext, &DSparkPipelines),
    stage: &mut MetalBuffer,
    vals: &[u16],
    rows: usize,
    cols: usize,
) -> Result<Q4Matrix, Error> {
    let (ctx, pipes) = gpu;
    let elems = rows * cols;
    if vals.len() != elems {
        return Err(Error::Safetensors(format!(
            "projection len {} != {rows}*{cols}",
            vals.len()
        )));
    }
    stage.as_slice_mut::<u16>()[..elems].copy_from_slice(vals);
    quantize_gpu_bf16(ctx, pipes, stage, rows, cols)
}

fn lookup_tensor<'st>(
    mapped: &'st MappedSafetensors,
    name: &str,
) -> Result<(&'st crate::weights::TensorMeta, &'st [u8]), Error> {
    if let Some(found) = mapped.get_bytes(name) {
        return Ok(found);
    }
    for prefix in ["mtp.", "model.mtp."] {
        let prefixed = format!("{prefix}{name}");
        if let Some(found) = mapped.get_bytes(&prefixed) {
            return Ok(found);
        }
    }
    Err(Error::Safetensors(format!("missing mtp tensor {name}")))
}

fn read_bf16_tensor(mapped: &MappedSafetensors, name: &str) -> Result<Vec<u16>, Error> {
    let (meta, bytes) = lookup_tensor(mapped, name)?;
    match meta.dtype.as_str() {
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| u16::from_le_bytes(chunk))
            .collect()),
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32_to_bf16(f32::from_le_bytes(chunk)))
            .collect()),
        other => Err(Error::Safetensors(format!(
            "{name}: unsupported dtype {other}"
        ))),
    }
}

fn read_f32_tensor(mapped: &MappedSafetensors, name: &str) -> Result<Vec<f32>, Error> {
    let (meta, bytes) = lookup_tensor(mapped, name)?;
    match meta.dtype.as_str() {
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect()),
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| bf16_to_f32(u16::from_le_bytes(chunk)))
            .collect()),
        other => Err(Error::Safetensors(format!(
            "{name}: unsupported dtype {other}"
        ))),
    }
}

fn pack_host_taps_chunk(
    dst_buf: &mut MetalBuffer,
    taps_by_visit: &[&[u16]],
    start: usize,
    chunk: usize,
    hidden: usize,
) {
    let num_taps = taps_by_visit.len();
    let dst = dst_buf.as_slice_mut::<u16>();
    for tok in 0..chunk {
        let src_off = (start + tok) * hidden;
        for (tap, visit_data) in taps_by_visit.iter().enumerate() {
            let dst_off = (tok * num_taps + tap) * hidden;
            dst[dst_off..dst_off + hidden].copy_from_slice(&visit_data[src_off..src_off + hidden]);
        }
    }
}

fn copy_last_tap_from_host(
    dst_buf: &mut MetalBuffer,
    taps_by_visit: &[&[u16]],
    token_idx: usize,
    hidden: usize,
) {
    let dst = dst_buf.as_slice_mut::<u16>();
    let src_off = token_idx * hidden;
    for (tap, visit_data) in taps_by_visit.iter().enumerate() {
        let dst_off = tap * hidden;
        dst[dst_off..dst_off + hidden].copy_from_slice(&visit_data[src_off..src_off + hidden]);
    }
}

#[derive(Clone, Copy)]
struct ForkNode {
    idx: usize,
    surv: f32,
    token: u32,
}

fn push_alt_fork(
    token: u32,
    prob: f32,
    parent: (Option<usize>, f32),
    candidates: &mut Vec<CandidateNode>,
) -> Option<ForkNode> {
    if prob < ALT_FORK_MIN_PROB {
        return None;
    }
    let (parent_cand, survival) = parent;
    let surv = survival * prob;
    let idx = candidates.len();
    candidates.push(CandidateNode {
        token,
        parent_cand,
        survival_prob: surv,
    });
    Some(ForkNode { idx, surv, token })
}

fn push_step_alts(
    choice: &DSparkChoice,
    parent: (Option<usize>, f32),
    candidates: &mut Vec<CandidateNode>,
) -> (Option<ForkNode>, Option<ForkNode>) {
    let mut alt1 = None;
    let mut alt2 = None;
    if choice.alt1_tok != choice.best_tok {
        alt1 = push_alt_fork(choice.alt1_tok, choice.alt1_prob, parent, candidates);
    }
    if choice.alt2_tok != choice.best_tok && choice.alt2_tok != choice.alt1_tok {
        alt2 = push_alt_fork(choice.alt2_tok, choice.alt2_prob, parent, candidates);
    }
    if choice.alt3_tok != choice.best_tok
        && choice.alt3_tok != choice.alt1_tok
        && choice.alt3_tok != choice.alt2_tok
    {
        push_alt_fork(choice.alt3_tok, choice.alt3_prob, parent, candidates);
    }
    (alt1, alt2)
}

fn build_proposal_from_choices(choices: &[DSparkChoice], eos_token_id: u32) -> DraftProposal {
    if choices.is_empty() {
        return empty_proposal();
    }
    let mut primary = Vec::with_capacity(choices.len());
    let mut candidates = Vec::with_capacity(choices.len() * 5);
    let mut parent_cand: Option<usize> = None;
    let mut survival = 1.0f32;
    let mut alt_first = None;
    let mut alt1_nodes: Vec<Option<ForkNode>> = vec![None; choices.len()];
    let mut alt2_nodes: Vec<Option<ForkNode>> = vec![None; choices.len()];

    for (step, choice) in choices.iter().enumerate() {
        let next_surv = survival * choice.best_prob;
        let node_idx = candidates.len();
        candidates.push(CandidateNode {
            token: choice.best_tok,
            parent_cand,
            survival_prob: next_surv,
        });
        let (a1, a2) = push_step_alts(choice, (parent_cand, survival), &mut candidates);
        alt1_nodes[step] = a1;
        alt2_nodes[step] = a2;
        if step == 0 && a1.is_some() {
            alt_first = Some(choice.alt1_tok);
        }
        primary.push(choice.best_tok);
        if choice.best_tok == eos_token_id {
            break;
        }
        parent_cand = Some(node_idx);
        survival = next_surv;
    }
    append_beam_continuations(
        choices,
        (&alt1_nodes, &alt2_nodes),
        eos_token_id,
        &mut candidates,
    );

    DraftProposal {
        primary,
        alt_first,
        confidence: choices[0].best_prob,
        candidates,
    }
}

fn extend_beam_step(
    state: &mut Option<(usize, f32, usize)>,
    fork_origin: Option<ForkNode>,
    step_tok: (u32, f32, u32),
    candidates: &mut Vec<CandidateNode>,
) {
    let (token, prob, eos_token_id) = step_tok;
    if state.is_none()
        && let Some(origin) = fork_origin
        && origin.token != eos_token_id
    {
        *state = Some((origin.idx, origin.surv, 0));
    }
    if let Some((parent, surv, len)) = *state
        && len < BEAM_MAX_STEPS
    {
        let next_surv = surv * prob * BEAM_STEP_DISCOUNT;
        let idx = candidates.len();
        candidates.push(CandidateNode {
            token,
            parent_cand: Some(parent),
            survival_prob: next_surv,
        });
        *state = (token != eos_token_id).then_some((idx, next_surv, len + 1));
    }
}

fn append_beam_continuations(
    choices: &[DSparkChoice],
    alt_nodes: (&[Option<ForkNode>], &[Option<ForkNode>]),
    eos_token_id: u32,
    candidates: &mut Vec<CandidateNode>,
) {
    let (alt1_nodes, alt2_nodes) = alt_nodes;
    let mut b1: Option<(usize, f32, usize)> = None;
    let mut b2: Option<(usize, f32, usize)> = None;
    for (step, choice) in choices.iter().enumerate() {
        let fork1 = choice.beam1_fork_step as usize;
        if fork1 < step && choice.beam1_prob > 0.0 {
            extend_beam_step(
                &mut b1,
                alt1_nodes[fork1],
                (choice.beam1_tok, choice.beam1_prob, eos_token_id),
                candidates,
            );
        }
        let fork2 = choice.beam2_fork_step as usize;
        if fork2 < step && choice.beam2_prob > 0.0 {
            let origin = if choice.beam2_fork_is_alt2 != 0 {
                alt2_nodes[fork2]
            } else {
                alt1_nodes[fork2]
            };
            extend_beam_step(
                &mut b2,
                origin,
                (choice.beam2_tok, choice.beam2_prob, eos_token_id),
                candidates,
            );
        }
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

#[cfg(test)]
mod tests {
    use super::{DSparkModel, DSparkPrefixCache, HostDSpark, HostDraftLayer};
    use crate::cache::ModelCache;
    use crate::config::{LoopConfig, ModelConfig, MtpConfig, TextConfig};
    use crate::engine::{Engine, ForwardRequest};
    use crate::float16::{bf16_to_f32, f32_to_bf16};
    use crate::gpu::MetalContext;
    use crate::lm_head::{SamplingSpec, gumbel_noise, softcap_f32};
    use crate::speculative::dspark::DraftRequest;
    use crate::speculative::suffix::SuffixDrafter;
    use crate::speculative::{DSparkSession, DecodeSampling, step_hybrid_speculative_with_dspark};
    use crate::weights::{ModelWeights, build_synthetic_host_model};

    fn mini_mtp_model_config() -> (ModelConfig, MtpConfig) {
        let mtp = MtpConfig {
            hidden_size: 64,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            local_layer_ids: vec![0, 2],
            sliding_window_size: 8,
            block_size: 8,
            markov_rank: 32,
            target_layer_ids: vec![1, 3, 5, 6],
        };
        let config = ModelConfig {
            model_type: "inkling2_loop".to_owned(),
            eos_token_id: 500,
            text_config: TextConfig {
                hidden_size: 64,
                num_hidden_layers: 4,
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
                local_layer_ids: vec![0, 2],
                sconv_kernel_size: 4,
                final_logit_softcapping: 30.0,
                sliding_window_size: 8,
                n_layers_per_attn_res_block: 2,
                attn_res_normalize_values: true,
                n_routed_experts: 8,
                num_experts_per_tok: 2,
                intermediate_size: 64,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 4.0,
                loop_config: Some(LoopConfig {
                    core_start: 1,
                    core_end: 3,
                    num_passes: 2,
                    gate_rank: 16,
                    is_varloop: false,
                }),
                model_max_length: 256,
            },
            mtp_config: Some(mtp.clone()),
        };
        (config, mtp)
    }

    fn det_bf16_vec(seed: u64, len: usize, scale: f32) -> Vec<u16> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let val = (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale;
                f32_to_bf16(val)
            })
            .collect()
    }

    fn ones_bf16(len: usize) -> Vec<u16> {
        vec![f32_to_bf16(1.0); len]
    }

    fn synthetic_host_dspark(mtp: &MtpConfig, vocab: usize, seed: u64) -> HostDSpark {
        let hidden = mtp.hidden_size;
        let q_dim = mtp.num_attention_heads * mtp.head_dim;
        let kv_dim = mtp.num_key_value_heads * mtp.head_dim;
        let inter = mtp.intermediate_size;
        let rank = mtp.markov_rank;
        let mut layers = Vec::with_capacity(mtp.num_hidden_layers);
        for idx in 0..mtp.num_hidden_layers {
            let base = seed + (idx as u64 + 1) * 97;
            layers.push(HostDraftLayer {
                dflare_norm: ones_bf16(hidden),
                input_norm: ones_bf16(hidden),
                post_attn_norm: ones_bf16(hidden),
                q_norm: ones_bf16(mtp.head_dim),
                k_norm: ones_bf16(mtp.head_dim),
                k_norm_ctx: ones_bf16(mtp.head_dim),
                q_proj: det_bf16_vec(base + 1, q_dim * hidden, 0.12),
                k_proj: det_bf16_vec(base + 2, kv_dim * hidden, 0.12),
                v_proj: det_bf16_vec(base + 3, kv_dim * hidden, 0.12),
                k_proj_ctx: det_bf16_vec(base + 4, kv_dim * hidden, 0.12),
                v_proj_ctx: det_bf16_vec(base + 5, kv_dim * hidden, 0.12),
                o_proj: det_bf16_vec(base + 6, hidden * q_dim, 0.12),
                gate_proj: det_bf16_vec(base + 7, inter * hidden, 0.10),
                up_proj: det_bf16_vec(base + 8, inter * hidden, 0.10),
                down_proj: det_bf16_vec(base + 9, hidden * inter, 0.10),
            });
        }
        let rnn_cols = 2 * rank + 2 * hidden;
        HostDSpark {
            fuse_weight: [0.1, 0.2, 0.3, 0.4].repeat(mtp.num_hidden_layers + 1),
            mask_embed: det_bf16_vec(seed + 500, hidden, 0.2),
            final_norm: ones_bf16(hidden),
            layers,
            markov_dflare_norm: ones_bf16(hidden),
            markov_w1: det_bf16_vec(seed + 501, vocab * rank, 0.2),
            rnn_w: det_bf16_vec(seed + 502, 3 * rank * rnn_cols, 0.08),
            rnn_b: det_bf16_vec(seed + 503, 3 * rank, 0.05),
            hidden_out_w: det_bf16_vec(seed + 504, hidden * rank, 0.15)
                .into_iter()
                .map(bf16_to_f32)
                .collect(),
            hidden_out_b: det_bf16_vec(seed + 505, hidden, 0.05)
                .into_iter()
                .map(bf16_to_f32)
                .collect(),
        }
    }

    fn run_plain_m1_tokens(
        engine: &mut Engine,
        prompt: &[u32],
        steps: usize,
        sampling: DecodeSampling,
    ) -> Vec<u32> {
        let mut cache = ModelCache::new(&engine.ctx, engine.text_config(), 128).unwrap();
        engine
            .prefill_wavefront(&prompt[..prompt.len() - 1], &mut cache, 4, &[])
            .unwrap();
        let mut last = *prompt.last().unwrap();
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let pos = cache.seq_len as u32;
            engine
                .forward_block_gpu_only(
                    &ForwardRequest {
                        tokens: &[last],
                        positions: None,
                        tree_parents: None,
                        tree_masks: None,
                        record_spec_hist: false,
                        capture_visits: &[],
                    },
                    &mut cache,
                )
                .unwrap();
            let sampled = engine
                .sample_row_exact(
                    0,
                    SamplingSpec {
                        softcap: engine.text_config().final_logit_softcapping,
                        temperature: sampling.temperature,
                        seed: sampling.seed,
                        position: pos,
                    },
                )
                .unwrap();
            out.push(sampled.token);
            last = sampled.token;
        }
        out
    }

    fn run_dspark_spec_tokens(
        engine: &mut Engine,
        dspark: &DSparkModel,
        prompt: &[u32],
        steps: usize,
        sampling: DecodeSampling,
    ) -> Vec<u32> {
        let mut cache = ModelCache::new(&engine.ctx, engine.text_config(), 128).unwrap();
        let mut dspark_cache = dspark.new_cache(128).unwrap();
        let prefill_out = engine
            .prefill_wavefront(
                &prompt[..prompt.len() - 1],
                &mut cache,
                4,
                dspark.target_layer_ids(),
            )
            .unwrap();
        let tap_slices: Vec<&[u16]> = dspark
            .target_layer_ids()
            .iter()
            .map(|visit| prefill_out.captures[visit].as_slice())
            .collect();
        dspark
            .ingest_host_taps(&mut dspark_cache, &tap_slices, prompt.len() - 1)
            .unwrap();
        assert_eq!(dspark_cache.offset, prompt.len() - 1);

        let mut prefix_cache = DSparkPrefixCache::new(4);
        let snap = dspark_cache.snapshot(&prompt[..prompt.len() - 1]);
        prefix_cache.insert("tenant-a", snap);
        dspark_cache.reset();
        assert!(prefix_cache.restore_exact(
            "tenant-a",
            &prompt[..prompt.len() - 1],
            &mut dspark_cache
        ));

        let mut drafter = SuffixDrafter::from_prompt(prompt);
        let mut last = *prompt.last().unwrap();
        let mut spec_out = Vec::with_capacity(steps);
        while spec_out.len() < steps {
            let mut session = DSparkSession {
                model: dspark,
                cache: &mut dspark_cache,
            };
            let step = step_hybrid_speculative_with_dspark(
                engine,
                &mut cache,
                &mut drafter,
                Some(&mut session),
                (last, sampling),
            )
            .unwrap();
            let take = (steps - spec_out.len()).min(step.emitted.len());
            spec_out.extend_from_slice(&step.emitted[..take]);
            last = *spec_out.last().unwrap();
        }
        spec_out
    }

    #[test]
    fn dspark_3layer_gpu_matches_autoregressive_decode_exact_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let (config, mtp) = mini_mtp_model_config();
        let host = build_synthetic_host_model(config.clone(), 4242);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();
        let host_dspark = synthetic_host_dspark(&mtp, config.text_config.vocab_size, 9001);
        let dspark = DSparkModel::from_host(&mtp, &host_dspark, &engine).unwrap();
        let prompt = [3u32, 11, 27, 45, 62, 19, 88, 12, 5, 31];
        let steps = 16usize;

        for (temperature, seed) in [(0.0f32, 0u64), (0.7f32, 777u64)] {
            let sampling = DecodeSampling {
                temperature,
                seed,
                max_spec_depth: 7,
            };
            let plain = run_plain_m1_tokens(&mut engine, &prompt, steps, sampling);
            let spec_out = run_dspark_spec_tokens(&mut engine, &dspark, &prompt, steps, sampling);
            assert_eq!(
                spec_out, plain,
                "3-layer DSpark diverged from M=1 at T={temperature}"
            );
        }
    }

    fn build_peaked_dspark_fixture(
        ctx: &MetalContext,
        winners: (usize, usize),
    ) -> (Engine, DSparkModel) {
        let (winner_a, winner_b) = winners;
        let (mut config, mtp) = mini_mtp_model_config();
        config.text_config.unpadded_vocab_size = Some(504);
        let mut host = build_synthetic_host_model(config.clone(), 1234);
        host.lm_head.fill(0);
        host.lm_head[winner_a * 64] = f32_to_bf16(4.0);
        host.lm_head[winner_b * 64 + 1] = f32_to_bf16(4.0);

        let weights = ModelWeights::from_host(ctx, &host).unwrap();
        let engine = Engine::new(MetalContext::new().unwrap(), weights, 16).unwrap();
        let mut host_dspark = synthetic_host_dspark(&mtp, config.text_config.vocab_size, 55);
        for layer in &mut host_dspark.layers {
            layer.o_proj.fill(0);
            layer.down_proj.fill(0);
        }
        host_dspark.mask_embed.fill(0);
        host_dspark.hidden_out_w.fill(0.0);
        host_dspark.hidden_out_b.fill(0.0);
        host_dspark.hidden_out_b[0] = 3.0;
        host_dspark.hidden_out_b[1] = 1.5;
        let dspark = DSparkModel::from_host(&mtp, &host_dspark, &engine).unwrap();
        (engine, dspark)
    }

    fn expected_coupled_winner(winners: (usize, usize), spec: SamplingSpec) -> u32 {
        let (winner_a, winner_b) = winners;
        (0..504u32)
            .max_by(|&left, &right| {
                let raw_of = |tok: u32| match tok as usize {
                    val if val == winner_a => 12.0f32,
                    val if val == winner_b => 6.0f32,
                    _ => 0.0f32,
                };
                let score_of = |tok: u32| {
                    softcap_f32(raw_of(tok), spec.softcap) / spec.temperature
                        + gumbel_noise(spec.seed, spec.position, tok)
                };
                score_of(left).total_cmp(&score_of(right))
            })
            .unwrap()
    }

    #[test]
    fn dspark_3layer_gpu_peaked_markov_matches_exact_coupled_target() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let winners = (120usize, 240usize);
        let (engine, dspark) = build_peaked_dspark_fixture(&ctx, winners);
        let mut dspark_cache = dspark.new_cache(64).unwrap();
        let dummy_taps = vec![0u16; 2 * 64];
        dspark
            .ingest_host_taps(
                &mut dspark_cache,
                &[&dummy_taps, &dummy_taps, &dummy_taps, &dummy_taps],
                2,
            )
            .unwrap();

        let greedy = dspark
            .draft_block(
                &mut dspark_cache,
                &engine,
                DraftRequest {
                    last_token: 7,
                    max_depth: 7,
                    sampling: SamplingSpec {
                        softcap: 30.0,
                        temperature: 0.0,
                        seed: 0,
                        position: 2,
                    },
                },
            )
            .unwrap()
            .0;
        assert_eq!(greedy.primary.len(), 7);
        assert_eq!(greedy.primary[0], winners.0 as u32);
        assert_eq!(greedy.alt_first, None);

        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 1.0,
            seed: 99,
            position: 2,
        };
        let coupled = dspark
            .draft_block(
                &mut dspark_cache,
                &engine,
                DraftRequest {
                    last_token: 7,
                    max_depth: 1,
                    sampling: spec,
                },
            )
            .unwrap()
            .0;
        assert_eq!(coupled.primary[0], expected_coupled_winner(winners, spec));
    }

    fn cpu_rmsnorm(values: &[f32], gamma: &[u16], eps: f32) -> Vec<f32> {
        let sq: f32 = values.iter().map(|val| val * val).sum();
        let inv = 1.0 / (sq / values.len() as f32 + eps).sqrt();
        values
            .iter()
            .zip(gamma)
            .map(|(&val, &g_bits)| bf16_to_f32(f32_to_bf16(val * inv * bf16_to_f32(g_bits))))
            .collect()
    }

    fn cpu_q4_linear(x_rows: &[Vec<f32>], w_bf16: &[u16], out_dim: usize) -> Vec<Vec<f32>> {
        let in_dim = x_rows[0].len();
        let mut w_deq = vec![0.0f32; out_dim * in_dim];
        for row in 0..out_dim {
            for group in 0..(in_dim / 32) {
                let base = row * in_dim + group * 32;
                let max_abs = (0..32)
                    .map(|idx| bf16_to_f32(w_bf16[base + idx]).abs())
                    .fold(0.0f32, f32::max);
                let scale = crate::float16::f16_to_f32(crate::float16::f32_to_f16(max_abs / 7.0));
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for idx in 0..32 {
                    let quant = (bf16_to_f32(w_bf16[base + idx]) * inv)
                        .round()
                        .clamp(-8.0, 7.0);
                    w_deq[base + idx] = quant * scale;
                }
            }
        }
        x_rows
            .iter()
            .map(|row_x| {
                (0..out_dim)
                    .map(|out_idx| {
                        let dot: f32 = (0..in_dim)
                            .map(|col| row_x[col] * w_deq[out_idx * in_dim + col])
                            .sum();
                        bf16_to_f32(f32_to_bf16(dot))
                    })
                    .collect()
            })
            .collect()
    }

    fn cpu_qk_norm_rope(
        rows: &[Vec<f32>],
        norm_w: &[u16],
        heads: usize,
        pos_offset: usize,
        cfg: &MtpConfig,
    ) -> Vec<Vec<f32>> {
        let hdim = cfg.head_dim;
        let half = hdim / 2;
        let log_theta = cfg.rope_theta.ln();
        rows.iter()
            .enumerate()
            .map(|(tok, row)| {
                let mut out = vec![0.0f32; heads * hdim];
                for head in 0..heads {
                    let base = head * hdim;
                    let normed = cpu_rmsnorm(&row[base..base + hdim], norm_w, cfg.rms_norm_eps);
                    for pair in 0..half {
                        let inv_freq = (-2.0 * pair as f32 / hdim as f32 * log_theta).exp();
                        let angle = (pos_offset + tok) as f32 * inv_freq;
                        let (s_val, c_val) = angle.sin_cos();
                        let n0 = normed[pair];
                        let n1 = normed[pair + half];
                        out[base + pair] = bf16_to_f32(f32_to_bf16(n0 * c_val - n1 * s_val));
                        out[base + pair + half] = bf16_to_f32(f32_to_bf16(n1 * c_val + n0 * s_val));
                    }
                }
                out
            })
            .collect()
    }

    fn cpu_bidir_attn(
        cfg: &MtpConfig,
        q_blk: &[Vec<f32>],
        all_k: &[&Vec<f32>],
        all_v: &[&Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut attn_rows = vec![vec![0.0f32; q_dim]; q_blk.len()];
        for (q_idx, q_row) in q_blk.iter().enumerate() {
            for head in 0..cfg.num_attention_heads {
                let kv_h = head / (cfg.num_attention_heads / cfg.num_key_value_heads);
                let q_sl = &q_row[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let scores: Vec<f32> = all_k
                    .iter()
                    .map(|k_row| {
                        let k_sl = &k_row[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim];
                        q_sl.iter()
                            .zip(k_sl)
                            .map(|(lhs, rhs)| lhs * rhs)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|&sc| (sc - max_s).exp()).collect();
                let sum_w: f32 = weights.iter().sum();
                for dim in 0..cfg.head_dim {
                    let acc: f32 = weights
                        .iter()
                        .zip(all_v)
                        .map(|(&wt, v_row)| wt * v_row[kv_h * cfg.head_dim + dim])
                        .sum();
                    attn_rows[q_idx][head * cfg.head_dim + dim] =
                        bf16_to_f32(f32_to_bf16(acc / sum_w));
                }
            }
        }
        attn_rows
    }

    fn cpu_dflare_mix(
        tok_taps: &[Vec<f32>],
        alpha: &[f32; super::MAX_TAPS],
        norm_w: &[u16],
        eps: f32,
    ) -> Vec<f32> {
        let mut mixed = vec![0.0f32; norm_w.len()];
        for (tap, vals) in tok_taps.iter().enumerate() {
            for (dst, &val) in mixed.iter_mut().zip(vals) {
                *dst += val * alpha[tap];
            }
        }
        cpu_rmsnorm(&mixed, norm_w, eps)
    }

    fn cpu_draft_layer(
        cfg: &MtpConfig,
        layer: &HostDraftLayer,
        alpha: &[f32; super::MAX_TAPS],
        taps: &[Vec<Vec<f32>>],
        state: (&[Vec<f32>], Option<&[Vec<f32>]>),
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let (x_rows, residual) = state;
        let summed: Vec<Vec<f32>> = match residual {
            None => x_rows.to_vec(),
            Some(res) => x_rows
                .iter()
                .zip(res)
                .map(|(lhs, rhs)| lhs.iter().zip(rhs).map(|(lv, rv)| lv + rv).collect())
                .collect(),
        };
        let res_bf16: Vec<Vec<f32>> = summed
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&val| bf16_to_f32(f32_to_bf16(val)))
                    .collect()
            })
            .collect();
        let x_norm: Vec<Vec<f32>> = summed
            .iter()
            .map(|row| cpu_rmsnorm(row, &layer.input_norm, cfg.rms_norm_eps))
            .collect();
        let ctx_mix: Vec<Vec<f32>> = taps
            .iter()
            .map(|tok| cpu_dflare_mix(tok, alpha, &layer.dflare_norm, cfg.rms_norm_eps))
            .collect();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let k_ctx = cpu_qk_norm_rope(
            &cpu_q4_linear(&ctx_mix, &layer.k_proj_ctx, kv_dim),
            &layer.k_norm_ctx,
            cfg.num_key_value_heads,
            0,
            cfg,
        );
        let v_ctx = cpu_q4_linear(&ctx_mix, &layer.v_proj_ctx, kv_dim);
        let q_blk = cpu_qk_norm_rope(
            &cpu_q4_linear(&x_norm, &layer.q_proj, q_dim),
            &layer.q_norm,
            cfg.num_attention_heads,
            taps.len(),
            cfg,
        );
        let k_blk = cpu_qk_norm_rope(
            &cpu_q4_linear(&x_norm, &layer.k_proj, kv_dim),
            &layer.k_norm,
            cfg.num_key_value_heads,
            taps.len(),
            cfg,
        );
        let v_blk = cpu_q4_linear(&x_norm, &layer.v_proj, kv_dim);
        let all_k: Vec<&Vec<f32>> = k_ctx.iter().chain(k_blk.iter()).collect();
        let all_v: Vec<&Vec<f32>> = v_ctx.iter().chain(v_blk.iter()).collect();
        let attn_rows = cpu_bidir_attn(cfg, &q_blk, &all_k, &all_v);
        cpu_draft_mlp(cfg, layer, &attn_rows, &res_bf16)
    }

    fn cpu_draft_mlp(
        cfg: &MtpConfig,
        layer: &HostDraftLayer,
        attn_rows: &[Vec<f32>],
        res_bf16: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let o_out = cpu_q4_linear(attn_rows, &layer.o_proj, cfg.hidden_size);
        let post_sum: Vec<Vec<f32>> = o_out
            .iter()
            .zip(res_bf16)
            .map(|(lhs, rhs)| lhs.iter().zip(rhs).map(|(lv, rv)| lv + rv).collect())
            .collect();
        let m_in: Vec<Vec<f32>> = post_sum
            .iter()
            .map(|row| cpu_rmsnorm(row, &layer.post_attn_norm, cfg.rms_norm_eps))
            .collect();
        let gate = cpu_q4_linear(&m_in, &layer.gate_proj, cfg.intermediate_size);
        let up = cpu_q4_linear(&m_in, &layer.up_proj, cfg.intermediate_size);
        let act: Vec<Vec<f32>> = gate
            .iter()
            .zip(&up)
            .map(|(g_row, u_row)| {
                g_row
                    .iter()
                    .zip(u_row)
                    .map(|(&gv, &uv)| bf16_to_f32(f32_to_bf16((gv / (1.0 + (-gv).exp())) * uv)))
                    .collect()
            })
            .collect();
        let next_x = cpu_q4_linear(&act, &layer.down_proj, cfg.hidden_size);
        let next_res = post_sum
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&val| bf16_to_f32(f32_to_bf16(val)))
                    .collect()
            })
            .collect();
        (next_x, next_res)
    }

    fn cpu_markov_decode(
        cfg: &MtpConfig,
        host_model: &crate::weights::HostModel,
        host_dspark: &HostDSpark,
        inputs: (&[Vec<f32>], &[f32], &[Vec<f32>]),
        anchor: u32,
    ) -> Vec<u32> {
        let (normed, f_rnn, base_logits) = inputs;
        let hidden = cfg.hidden_size;
        let rank = cfg.markov_rank;
        let rnn_cols = 2 * rank + 2 * hidden;
        let unpadded = host_model.config.text_config.unpadded_vocab();
        let mut state = vec![0.0f32; rank];
        let mut prev = anchor;
        let mut out_tokens = Vec::with_capacity(cfg.block_size - 1);

        for step in 0..(cfg.block_size - 1) {
            let mut full_in = Vec::with_capacity(rnn_cols);
            full_in.extend_from_slice(&state);
            for col in 0..rank {
                full_in.push(bf16_to_f32(
                    host_dspark.markov_w1[prev as usize * rank + col],
                ));
            }
            full_in.extend_from_slice(&normed[1 + step]);
            full_in.extend_from_slice(f_rnn);

            let mut raw = vec![0.0f32; 3 * rank];
            for (row, dst) in raw.iter_mut().enumerate() {
                let dot: f32 = (0..rnn_cols)
                    .map(|col| full_in[col] * bf16_to_f32(host_dspark.rnn_w[row * rnn_cols + col]))
                    .sum();
                *dst = bf16_to_f32(f32_to_bf16(dot + bf16_to_f32(host_dspark.rnn_b[row])));
            }
            let mut latent = vec![0.0f32; rank];
            for idx in 0..rank {
                let g_val = bf16_to_f32(f32_to_bf16(1.0 / (1.0 + (-raw[idx]).exp())));
                let c_val = bf16_to_f32(f32_to_bf16(raw[rank + idx].tanh()));
                state[idx] = bf16_to_f32(f32_to_bf16(g_val * state[idx] + (1.0 - g_val) * c_val));
                latent[idx] = bf16_to_f32(f32_to_bf16(raw[2 * rank + idx].tanh()));
            }
            let mut h_delta = host_dspark.hidden_out_b.clone();
            for (dim, dst) in h_delta.iter_mut().enumerate() {
                for (r_idx, &lat_val) in latent.iter().enumerate() {
                    *dst += host_dspark.hidden_out_w[dim * rank + r_idx] * lat_val;
                }
            }
            let mut best_tok = 0u32;
            let mut best_score = f32::NEG_INFINITY;
            for (vocab, &base_val) in base_logits[step].iter().enumerate().take(unpadded) {
                let bias: f32 = (0..hidden)
                    .map(|dim| bf16_to_f32(host_model.lm_head[vocab * hidden + dim]) * h_delta[dim])
                    .sum();
                let sc = softcap_f32(base_val + bf16_to_f32(f32_to_bf16(bias)), 30.0);
                if sc > best_score {
                    best_score = sc;
                    best_tok = vocab as u32;
                }
            }
            out_tokens.push(best_tok);
            prev = best_tok;
        }
        out_tokens
    }

    fn cpu_embed_anchor_and_masks(
        cfg: &MtpConfig,
        host_model: &crate::weights::HostModel,
        host_dspark: &HostDSpark,
        anchor: u32,
    ) -> Vec<Vec<f32>> {
        let hidden = cfg.hidden_size;
        let emb_row: Vec<f32> = host_model.embed_tokens
            [anchor as usize * hidden..(anchor as usize + 1) * hidden]
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect();
        let mut x_rows = vec![cpu_rmsnorm(
            &emb_row,
            &host_model.embed_norm,
            host_model.config.text_config.rms_norm_eps,
        )];
        let mask_row: Vec<f32> = host_dspark
            .mask_embed
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect();
        x_rows.resize(cfg.block_size, mask_row);
        x_rows
    }

    fn cpu_dspark_draft_tokens(
        cfg: &MtpConfig,
        host_model: &crate::weights::HostModel,
        host_dspark: &HostDSpark,
        taps: &[Vec<Vec<f32>>],
        anchor: u32,
    ) -> Vec<u32> {
        let hidden = cfg.hidden_size;
        let blk = cfg.block_size;
        let alphas = super::compute_alpha_rows(
            &host_dspark.fuse_weight,
            cfg.num_hidden_layers + 1,
            cfg.target_layer_ids.len(),
        )
        .unwrap();
        let mut x_rows = cpu_embed_anchor_and_masks(cfg, host_model, host_dspark, anchor);
        let mut residual: Option<Vec<Vec<f32>>> = None;
        for (layer_idx, layer) in host_dspark.layers.iter().enumerate() {
            let (next_x, next_res) = cpu_draft_layer(
                cfg,
                layer,
                &alphas[layer_idx],
                taps,
                (&x_rows, residual.as_deref()),
            );
            x_rows = next_x;
            residual = Some(next_res);
        }
        let res = residual.unwrap();
        let normed: Vec<Vec<f32>> = x_rows
            .iter()
            .zip(&res)
            .map(|(lhs, rhs)| {
                let sum: Vec<f32> = lhs.iter().zip(rhs).map(|(lv, rv)| lv + rv).collect();
                cpu_rmsnorm(&sum, &host_dspark.final_norm, cfg.rms_norm_eps)
            })
            .collect();
        let unpadded = host_model.config.text_config.unpadded_vocab();
        let base_logits = cpu_q4_linear(
            &normed[1..blk],
            &host_model.lm_head[..unpadded * hidden],
            unpadded,
        );
        let f_rnn = cpu_dflare_mix(
            taps.last().unwrap(),
            &alphas[cfg.num_hidden_layers],
            &host_dspark.markov_dflare_norm,
            cfg.rms_norm_eps,
        );
        cpu_markov_decode(
            cfg,
            host_model,
            host_dspark,
            (&normed, &f_rnn, &base_logits),
            anchor,
        )
    }

    #[test]
    fn dspark_3layer_gpu_transformer_and_rnn_matches_cpu_reference() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let (config, mtp) = mini_mtp_model_config();
        let host_model = build_synthetic_host_model(config.clone(), 5555);
        let weights = ModelWeights::from_host(&ctx, &host_model).unwrap();
        let engine = Engine::new(ctx, weights, 16).unwrap();
        let host_dspark = synthetic_host_dspark(&mtp, config.text_config.vocab_size, 7777);
        let dspark = DSparkModel::from_host(&mtp, &host_dspark, &engine).unwrap();
        let mut dspark_cache = dspark.new_cache(64).unwrap();

        let num_ctx = 4usize;
        let hidden = mtp.hidden_size;
        let mut host_visits = Vec::new();
        for tap in 0..4 {
            host_visits.push(det_bf16_vec(100 + tap as u64, num_ctx * hidden, 0.4));
        }
        let tap_slices: Vec<&[u16]> = host_visits.iter().map(Vec::as_slice).collect();
        dspark
            .ingest_host_taps(&mut dspark_cache, &tap_slices, num_ctx)
            .unwrap();

        let gpu_out = dspark
            .draft_block(
                &mut dspark_cache,
                &engine,
                DraftRequest {
                    last_token: 17,
                    max_depth: 7,
                    sampling: SamplingSpec {
                        softcap: 30.0,
                        temperature: 0.0,
                        seed: 0,
                        position: num_ctx as u32,
                    },
                },
            )
            .unwrap()
            .0;

        let cpu_taps: Vec<Vec<Vec<f32>>> = (0..num_ctx)
            .map(|tok| {
                (0..4)
                    .map(|tap| {
                        host_visits[tap][tok * hidden..(tok + 1) * hidden]
                            .iter()
                            .map(|&bits| bf16_to_f32(bits))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let cpu_out = cpu_dspark_draft_tokens(&mtp, &host_model, &host_dspark, &cpu_taps, 17);
        assert_eq!(
            gpu_out.primary, cpu_out,
            "3-layer GPU DSpark tokens diverged from independent CPU reference"
        );
    }
}
