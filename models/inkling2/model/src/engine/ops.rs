use crate::cache::VisitCache;
use crate::config::TextConfig;
use crate::dfloat11::{GemvTarget, SplitTarget};
use crate::engine::arena::{Arena, FLASH_ROWS, FLASH_THREADS, flash_split_count, flash_split_keys};
use crate::gpu::params::{
    AttnResParams, CombineRoutesParams, CrossPassParams, DynShortConvParams, EmbedParams,
    FlashAttnSplitParams, GemmParams, GroupedMoeParams, LoopBoundaryParams, MessageCtrlParams,
    QkvrPrepParams, RmsNormParams, RouterParams, ShortConvParams,
};
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use crate::weights::{
    ConvWeights, DenseProjection, ExpertWeights, LayerNorms, LayerWeights,
    MessageControllerWeights, ModelWeights,
};

#[derive(Clone, Copy)]
pub(crate) enum SequenceMode {
    Linear,
    Tree,
    LinearSpeculative,
}

#[derive(Clone, Copy)]
pub(crate) enum BankNorm {
    PreNormed,
    Raw,
}

impl SequenceMode {
    pub(crate) fn is_tree(self) -> bool {
        matches!(self, Self::Tree)
    }

    pub(crate) fn records_hist(self) -> bool {
        matches!(self, Self::Tree | Self::LinearSpeculative)
    }
}

pub(crate) struct LayerRunArgs {
    pub visit_idx: usize,
    pub layer_idx: usize,
    pub m_rows: usize,
    pub num_blocks: usize,
    pub has_messages: bool,
    pub prefix_len: usize,
    pub mode: SequenceMode,
    pub has_pos_buf: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum ConvResidual {
    None,
    AddFp32,
    AddBf16,
    StageBoundary(u32),
}

pub(crate) struct ConvDispatch<'buf> {
    pub input: &'buf MetalBuffer,
    pub weight: &'buf MetalBuffer,
    pub visit: &'buf VisitCache,
    pub slot: usize,
    pub residual: &'buf MetalBuffer,
    pub out_bf16: &'buf MetalBuffer,
    pub out_f32: &'buf MetalBuffer,
    pub m_rows: usize,
    pub channels: usize,
    pub use_tree: bool,
    pub record_hist: bool,
    pub residual_op: ConvResidual,
}

pub(crate) fn encode_embed(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    weights: &ModelWeights,
    arena: &Arena,
    m_rows: usize,
) {
    let text = &weights.config.text_config;
    let params = EmbedParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        eps: text.rms_norm_eps,
        write_f32: 1,
    };
    batch.set_pipeline(&ctx.pipelines().fused_embed_rmsnorm);
    batch.set_buffer(0, &arena.token_ids, 0);
    batch.set_buffer(1, &weights.embed_tokens, 0);
    batch.set_buffer(2, &weights.embed_norm, 0);
    batch.set_buffer(3, &arena.cur_bf16, 0);
    batch.set_buffer(4, &arena.cur_f32, 0);
    batch.set_bytes(5, &params);
    batch.dispatch([m_rows as u32, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_loop_boundary(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    arena: &Arena,
    params: LoopBoundaryParams,
) {
    batch.set_pipeline(&ctx.pipelines().loop_boundary_transition);
    batch.set_buffer(0, &arena.cur_f32, 0);
    batch.set_buffer(1, &arena.cur_bf16, 0);
    batch.set_buffer(2, &arena.blocks_f32, 0);
    batch.set_buffer(3, &arena.prelude_f32, 0);
    batch.set_buffer(4, &arena.prelude_blocks_f32, 0);
    batch.set_buffer(5, &arena.bank_f32, 0);
    batch.set_bytes(6, &params);
    batch.dispatch([params.rows, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_capture_cur_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    arena: &Arena,
    slot: usize,
    elems: usize,
) {
    let count = elems as u32;
    let dst_off = slot * elems * size_of::<u16>();
    batch.set_pipeline(&ctx.pipelines().copy_f32_to_bf16);
    batch.set_buffer(0, &arena.cur_f32, 0);
    batch.set_buffer(1, &arena.capture_bf16, dst_off);
    batch.set_bytes(2, &count);
    batch.dispatch([count.div_ceil(256), 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_capture_final_bf16(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    arena: &Arena,
    slot: usize,
    elems: usize,
) {
    let count = elems as u32;
    let dst_off = slot * elems * size_of::<u16>();
    batch.set_pipeline(&ctx.pipelines().copy_bf16);
    batch.set_buffer(0, &arena.final_normed, 0);
    batch.set_buffer(1, &arena.capture_bf16, dst_off);
    batch.set_bytes(2, &count);
    batch.dispatch([count.div_ceil(256), 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_cross_pass(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    weights: &ModelWeights,
    arena: &Arena,
    dims: (usize, usize, usize, BankNorm),
) {
    let (layer_idx, m_rows, bank_len, bank_norm) = dims;
    let text = &weights.config.text_config;
    let Some(looped) = &text.loop_config else {
        return;
    };
    let Some(queries) = &weights.message_queries else {
        return;
    };
    let core_off = layer_idx - looped.core_start;
    let query_bytes = core_off * 4 * text.hidden_size * size_of::<f32>();
    let params = CrossPassParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        bank_len: bank_len as u32,
        bank_pre_normed: u32::from(matches!(bank_norm, BankNorm::PreNormed)),
        eps: text.rms_norm_eps,
    };
    batch.set_pipeline(&ctx.pipelines().fused_cross_pass_messages);
    batch.set_buffer(0, &arena.bank_f32, 0);
    batch.set_buffer(1, queries, query_bytes);
    batch.set_buffer(2, &arena.msgs_f32, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([m_rows as u32, 4, 1], [256, 1, 1]);
}

pub(crate) fn encode_layer_visit(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    encode_layer_attn_half(ctx, batch, model, state, args);
    encode_layer_mlp_half(ctx, batch, model, state, args);
}

fn encode_layer_attn_half(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let shared_qkv_norm = layer.is_sliding && !args.has_messages;

    encode_attn_input_norm(
        ctx,
        batch,
        (text, layer),
        arena,
        (args.m_rows, args.num_blocks, args.has_messages),
    );
    encode_qkvrsg_projections(
        ctx,
        batch,
        (text, layer),
        arena,
        (args.m_rows, shared_qkv_norm),
    );
    encode_dyn_conv_projections(ctx, batch, (text, layer), arena, args.m_rows);
    encode_conv_kv_and_flash_attn(ctx, batch, (text, layer), (arena, visit), args);
    encode_dense(
        ctx,
        batch,
        &layer.attn.o_proj,
        (&arena.attn_out, &arena.o_out, &arena.dummy_f32),
        args.m_rows,
    );
    encode_attn_post_conv(ctx, batch, layer, (arena, visit), args);
}

pub(crate) fn encode_attn_post_conv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    layer: &LayerWeights,
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    let (arena, visit) = state;
    encode_short_conv(
        ctx,
        batch,
        &ConvDispatch {
            input: &arena.o_out,
            weight: &layer.attn_sconv,
            visit,
            slot: 2,
            residual: &arena.cur_f32,
            out_bf16: &arena.attn_conv_bf16,
            out_f32: &arena.residual_f32,
            m_rows: args.m_rows,
            channels: arena.hidden,
            use_tree: args.mode.is_tree(),
            record_hist: args.mode.records_hist(),
            residual_op: if layer.is_block_boundary {
                ConvResidual::StageBoundary(args.num_blocks as u32)
            } else {
                ConvResidual::AddFp32
            },
        },
        arena,
    );
}

fn encode_layer_mlp_half(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let next_blocks = args.num_blocks + usize::from(layer.is_block_boundary);
    encode_mlp_norm_only(ctx, batch, (text, layer), arena, (args, next_blocks));
    encode_router(ctx, batch, (text, layer), arena, args.m_rows);
    encode_grouped_moe_indirect(ctx, batch, (text, layer), arena, args.m_rows);
    encode_mlp_post_conv(ctx, batch, layer, (arena, visit), args);
}

pub(crate) fn encode_mlp_post_conv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    layer: &LayerWeights,
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    let (arena, visit) = state;
    encode_short_conv(
        ctx,
        batch,
        &ConvDispatch {
            input: &arena.moe_out,
            weight: &layer.mlp_sconv,
            visit,
            slot: 3,
            residual: &arena.residual_f32,
            out_bf16: &arena.attn_conv_bf16,
            out_f32: &arena.cur_f32,
            m_rows: args.m_rows,
            channels: arena.hidden,
            use_tree: args.mode.is_tree(),
            record_hist: args.mode.records_hist(),
            residual_op: ConvResidual::AddBf16,
        },
        arena,
    );
}

fn rms_norm_params(text: &TextConfig, m_rows: usize) -> RmsNormParams {
    RmsNormParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        eps: text.rms_norm_eps,
        in_f32: 1,
    }
}

fn ctrl_params(
    text: &TextConfig,
    m_rows: usize,
    streams: u32,
    x_stride_streams: u32,
) -> MessageCtrlParams {
    let rank = text
        .loop_config
        .as_ref()
        .map_or(0, |looped| looped.gate_rank);
    MessageCtrlParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        rank: rank as u32,
        eps: text.rms_norm_eps,
        streams,
        x_stride_streams,
    }
}

pub(crate) fn encode_attn_input_norm(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    dims: (usize, usize, bool),
) {
    let (text, layer) = model;
    let (m_rows, num_blocks, has_messages) = dims;
    let row_bytes_f32 = m_rows * text.hidden_size * size_of::<f32>();
    let (q_src, q_off, k_src, k_off, v_src, v_off) = select_attn_sources(
        ctx,
        batch,
        (text, layer),
        arena,
        (m_rows, num_blocks, row_bytes_f32),
    );
    let norm_p = rms_norm_params(text, m_rows);

    if let LayerNorms::Sliding { input, .. } = &layer.norms
        && !has_messages
    {
        encode_rmsnorm_f32(ctx, batch, (q_src, q_off, input, &arena.q_normed), norm_p);
        return;
    }

    if let Some(controllers) = has_messages.then_some(layer.controllers.as_ref()).flatten() {
        let params = ctrl_params(text, m_rows, 3, u32::from(!layer.is_sliding));
        let outs = [&arena.q_normed, &arena.k_normed, &arena.v_normed];
        encode_ctrl_batched(
            (ctx, arena),
            batch,
            (q_src, q_off, &arena.msgs_f32, 0),
            (&controllers.qkv, &controllers.qkv_gamma, outs),
            params,
        );
        return;
    }

    let (q_gamma, k_gamma, v_gamma) = match &layer.norms {
        LayerNorms::Sliding { input, .. } => (input, input, input),
        LayerNorms::Global {
            q_input,
            k_input,
            v_input,
            ..
        } => (q_input, k_input, v_input),
    };
    let streams = [
        (q_src, q_off, q_gamma, &arena.q_normed),
        (k_src, k_off, k_gamma, &arena.k_normed),
        (v_src, v_off, v_gamma, &arena.v_normed),
    ];
    for stream in streams {
        encode_rmsnorm_f32(ctx, batch, stream, norm_p);
    }
}

type AttnSources<'buf> = (
    &'buf MetalBuffer,
    usize,
    &'buf MetalBuffer,
    usize,
    &'buf MetalBuffer,
    usize,
);

fn select_attn_sources<'buf>(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &'buf Arena,
    dims: (usize, usize, usize),
) -> AttnSources<'buf> {
    let (text, layer) = model;
    let (m_rows, num_blocks, row_bytes_f32) = dims;
    let Some(queries) = &layer.attn_res_query else {
        return (&arena.cur_f32, 0, &arena.cur_f32, 0, &arena.cur_f32, 0);
    };
    encode_attn_res(
        ctx,
        batch,
        (
            &arena.blocks_f32,
            &arena.cur_f32,
            queries,
            &arena.attn_mixed_f32,
        ),
        AttnResParams {
            rows: m_rows as u32,
            hidden_size: text.hidden_size as u32,
            num_blocks: num_blocks as u32,
            num_queries: if layer.is_sliding { 1 } else { 3 },
            normalize_values: u32::from(text.attn_res_normalize_values),
            eps: text.rms_norm_eps,
        },
    );
    if layer.is_sliding {
        (
            &arena.attn_mixed_f32,
            0,
            &arena.attn_mixed_f32,
            0,
            &arena.attn_mixed_f32,
            0,
        )
    } else {
        (
            &arena.attn_mixed_f32,
            0,
            &arena.attn_mixed_f32,
            row_bytes_f32,
            &arena.attn_mixed_f32,
            2 * row_bytes_f32,
        )
    }
}

pub(crate) fn encode_qkvrsg_projections(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    run: (usize, bool),
) {
    let (_text, layer) = model;
    let (m_rows, shared_qkv_norm) = run;
    let q_dim = arena.q_dim as u32;
    let r_dim = arena.r_dim as u32;
    let kv_dim = arena.kv_dim as u32;

    layer.attn.qrgs_proj.encode_split(
        ctx,
        batch,
        &SplitTarget {
            in0: &arena.q_normed,
            in1: &arena.q_normed,
            outs: [&arena.q_buf, &arena.gate_buf, &arena.r_buf, &arena.sinks],
            dummy_f32: &arena.dummy_f32,
            rows: m_rows,
            splits: [q_dim, 2 * q_dim, 2 * q_dim + r_dim],
            in_split_row: 0,
            write_f32: false,
        },
    );

    let (k_in, v_in, in_split) = if shared_qkv_norm {
        (&arena.q_normed, &arena.q_normed, 0)
    } else {
        (&arena.k_normed, &arena.v_normed, kv_dim)
    };
    layer.attn.kv_proj.encode_split(
        ctx,
        batch,
        &SplitTarget {
            in0: k_in,
            in1: v_in,
            outs: [&arena.k_raw, &arena.v_raw, &arena.v_raw, &arena.v_raw],
            dummy_f32: &arena.dummy_f32,
            rows: m_rows,
            splits: [kv_dim, 2 * kv_dim, 2 * kv_dim],
            in_split_row: in_split,
            write_f32: false,
        },
    );
}

pub(crate) fn encode_dyn_conv_projections(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    m_rows: usize,
) {
    let (text, layer) = model;
    let dyn_dim = text.num_key_value_heads * text.sconv_kernel_size;
    if let ConvWeights::Dynamic { weight_proj, .. } = &layer.attn.k_sconv {
        encode_bf16_linear(
            ctx,
            batch,
            (
                &arena.k_normed,
                weight_proj,
                &arena.dyn_k_w,
                &arena.dummy_f32,
            ),
            (m_rows, dyn_dim, text.hidden_size),
        );
    }
    if let ConvWeights::Dynamic { weight_proj, .. } = &layer.attn.v_sconv {
        encode_bf16_linear(
            ctx,
            batch,
            (
                &arena.v_normed,
                weight_proj,
                &arena.dyn_v_w,
                &arena.dummy_f32,
            ),
            (m_rows, dyn_dim, text.hidden_size),
        );
    }
}

pub(crate) fn encode_conv_kv_and_flash_attn(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    args: &LayerRunArgs,
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    encode_kv_conv(
        ctx,
        batch,
        (
            &layer.attn.k_sconv,
            &arena.k_raw,
            &arena.dyn_k_w,
            &arena.k_conv,
        ),
        (arena, visit, 0),
        (text, args),
    );
    encode_kv_conv(
        ctx,
        batch,
        (
            &layer.attn.v_sconv,
            &arena.v_raw,
            &arena.dyn_v_w,
            &arena.v_conv,
        ),
        (arena, visit, 1),
        (text, args),
    );
    let ring_size = if layer.is_sliding {
        visit.capacity as u32
    } else {
        0
    };
    encode_qkvr_prep(ctx, batch, (text, layer), (arena, visit), (args, ring_size));
    encode_flash_attn(ctx, batch, (text, layer), (arena, visit), (args, ring_size));
}

fn encode_qkvr_prep(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    run: (&LayerRunArgs, u32),
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let (args, ring_size) = run;
    let qkvr = QkvrPrepParams {
        rows: args.m_rows as u32,
        n_heads: text.num_attention_heads as u32,
        n_kv: text.num_key_value_heads as u32,
        head_dim: text.head_dim as u32,
        d_rel: text.d_rel as u32,
        base_pos: args.prefix_len as u32,
        ring_size,
        is_sliding: u32::from(layer.is_sliding),
        has_pos_buf: u32::from(args.has_pos_buf),
        qk_clip: text.qk_l2_clip_threshold,
        rel_clip: text.rel_l2_clip_threshold,
        log_floor: text.log_scaling_n_floor.unwrap_or(0.0),
        log_alpha: text.log_scaling_alpha,
        rms_eps: text.rms_norm_eps,
    };
    batch.set_pipeline(&ctx.pipelines().fused_qkvr_prep_kv_write);
    batch.set_buffer(0, &arena.q_buf, 0);
    batch.set_buffer(1, &arena.k_conv, 0);
    batch.set_buffer(2, &arena.v_conv, 0);
    batch.set_buffer(3, &arena.r_buf, 0);
    batch.set_buffer(4, &layer.attn.q_scale, 0);
    batch.set_buffer(5, &layer.attn.rel_scale, 0);
    batch.set_buffer(6, &visit.k_cache, 0);
    batch.set_buffer(7, &visit.v_cache, 0);
    batch.set_buffer(8, &arena.positions, 0);
    batch.set_bytes(9, &qkvr);
    batch.dispatch(
        [args.m_rows as u32, text.num_attention_heads as u32, 1],
        [32, 1, 1],
    );
}

fn encode_flash_attn(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    run: (&LayerRunArgs, u32),
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let (args, ring_size) = run;
    let sliding_win = if layer.is_sliding {
        text.sliding_window_size as u32
    } else {
        0
    };
    let total_est = args.prefix_len + args.m_rows;
    let span_keys = if layer.is_sliding {
        total_est.min(text.sliding_window_size + args.m_rows)
    } else {
        total_est
    };
    let gqa = text.num_attention_heads / text.num_key_value_heads;
    let row_blocks = (args.m_rows * gqa).div_ceil(FLASH_ROWS);
    let split_keys = flash_split_keys(visit.capacity);
    let num_splits = if total_est <= split_keys {
        1
    } else {
        flash_split_count(span_keys, split_keys)
    };
    assert!(
        text.head_dim % 32 == 0
            && text.head_dim <= 128
            && text.d_rel <= 32
            && visit.capacity % 8 == 0,
        "flash attention needs head_dim in 32..=128 step 32, d_rel <= 32 and a KV capacity \
         divisible by 8"
    );

    let split_p = FlashAttnSplitParams {
        rows: args.m_rows as u32,
        n_heads: text.num_attention_heads as u32,
        n_kv: text.num_key_value_heads as u32,
        head_dim: text.head_dim as u32,
        d_rel: text.d_rel as u32,
        rel_extent: text.rel_extent as u32,
        sliding_win,
        ring_size,
        prefix_len: args.prefix_len as u32,
        use_tree: u32::from(args.mode.is_tree()),
        apply_gate: 1,
        has_pos_buf: u32::from(args.has_pos_buf),
        num_splits,
        kv_capacity: visit.capacity as u32,
        split_keys: split_keys as u32,
    };
    encode_flash_split_stage(
        ctx,
        batch,
        (layer, arena, visit),
        &split_p,
        row_blocks as u32,
    );
    if num_splits > 1 {
        encode_flash_merge_stage(ctx, batch, arena, &split_p);
    }
}

fn encode_flash_split_stage(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    bufs: (&LayerWeights, &Arena, &VisitCache),
    split_p: &FlashAttnSplitParams,
    row_blocks: u32,
) {
    let (layer, arena, visit) = bufs;
    batch.set_pipeline(&ctx.pipelines().gqa_flash_attn_split);
    batch.set_buffer(0, &arena.q_buf, 0);
    batch.set_buffer(1, &arena.r_buf, 0);
    batch.set_buffer(2, &layer.attn.rel_proj, 0);
    batch.set_buffer(3, &visit.k_cache, 0);
    batch.set_buffer(4, &visit.v_cache, 0);
    batch.set_buffer(5, &arena.positions, 0);
    batch.set_buffer(6, &arena.tree_masks, 0);
    batch.set_buffer(7, &arena.flash_partials, 0);
    batch.set_bytes(8, split_p);
    batch.set_buffer(9, &arena.sinks, 0);
    batch.set_buffer(10, &arena.gate_buf, 0);
    batch.set_buffer(11, &arena.attn_out, 0);
    batch.dispatch(
        [row_blocks, split_p.n_kv, split_p.num_splits],
        [FLASH_THREADS, 1, 1],
    );
}

fn encode_flash_merge_stage(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    arena: &Arena,
    split_p: &FlashAttnSplitParams,
) {
    batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_merge);
    batch.set_buffer(0, &arena.flash_partials, 0);
    batch.set_buffer(1, &arena.sinks, 0);
    batch.set_buffer(2, &arena.gate_buf, 0);
    batch.set_buffer(3, &arena.positions, 0);
    batch.set_buffer(4, &arena.attn_out, 0);
    batch.set_bytes(5, split_p);
    batch.dispatch([split_p.rows, split_p.n_heads, 1], [32, 1, 1]);
}

pub(crate) fn encode_mlp_norm_only(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    run: (&LayerRunArgs, usize),
) {
    let (text, layer) = model;
    let (args, next_blocks) = run;
    encode_attn_res(
        ctx,
        batch,
        (
            &arena.blocks_f32,
            &arena.residual_f32,
            &layer.mlp_res_query,
            &arena.mlp_mixed_f32,
        ),
        AttnResParams {
            rows: args.m_rows as u32,
            hidden_size: text.hidden_size as u32,
            num_blocks: next_blocks as u32,
            num_queries: 1,
            normalize_values: u32::from(text.attn_res_normalize_values),
            eps: text.rms_norm_eps,
        },
    );

    let post_gamma = match &layer.norms {
        LayerNorms::Sliding { post_attn, .. } | LayerNorms::Global { post_attn, .. } => post_attn,
    };
    let ctrls = args
        .has_messages
        .then_some(layer.controllers.as_ref())
        .flatten();
    if let Some(controllers) = ctrls {
        let row_bytes_f32 = args.m_rows * text.hidden_size * size_of::<f32>();
        let outs = [&arena.mlp_normed, &arena.mlp_normed, &arena.mlp_normed];
        encode_ctrl_batched(
            (ctx, arena),
            batch,
            (&arena.mlp_mixed_f32, 0, &arena.msgs_f32, 3 * row_bytes_f32),
            (&controllers.mlp, post_gamma, outs),
            ctrl_params(text, args.m_rows, 1, 0),
        );
    } else {
        encode_rmsnorm_f32(
            ctx,
            batch,
            (&arena.mlp_mixed_f32, 0, post_gamma, &arena.mlp_normed),
            rms_norm_params(text, args.m_rows),
        );
    }
}

fn has_hot_tc(text: &TextConfig, m_rows: usize) -> bool {
    m_rows >= 9 && text.hidden_size.is_multiple_of(64) && text.intermediate_size.is_multiple_of(64)
}

fn router_params(text: &TextConfig, m_rows: usize) -> RouterParams {
    RouterParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        num_experts: text.n_routed_experts as u32,
        top_k: text.num_experts_per_tok as u32,
        route_scale: text.route_scale,
        w13_tgs: (text.intermediate_size as u32).div_ceil(16),
        down_tgs: (text.hidden_size as u32).div_ceil(16),
        hot_min_tokens: if has_hot_tc(text, m_rows) {
            9
        } else {
            u32::MAX
        },
    }
}

pub(crate) fn encode_router(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    m_rows: usize,
) {
    let (text, layer) = model;
    let params = router_params(text, m_rows);
    batch.set_pipeline(&ctx.pipelines().moe_router_logits);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, &layer.moe.gate_weight, 0);
    batch.set_buffer(2, &layer.moe.e_score_correction_bias, 0);
    batch.set_buffer(3, &arena.router.scores, 0);
    batch.set_buffer(4, &arena.router.biased, 0);
    batch.set_bytes(5, &params);
    batch.dispatch(
        [(text.n_routed_experts as u32).div_ceil(2), 1, 1],
        [64, 1, 1],
    );
}

pub(crate) fn encode_grouped_moe_indirect(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    m_rows: usize,
) {
    let (text, layer) = model;
    encode_moe_csr(ctx, batch, text, arena, m_rows);
    batch.memory_barrier();
    encode_moe_experts_only(ctx, batch, (text, layer), arena, m_rows);
    encode_moe_combine_only(ctx, batch, text, arena, m_rows);
}

pub(crate) fn encode_moe_csr(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    text: &TextConfig,
    arena: &Arena,
    m_rows: usize,
) {
    let params = router_params(text, m_rows);
    batch.set_pipeline(&ctx.pipelines().moe_router_topk_csr);
    batch.set_buffer(0, &arena.router.scores, 0);
    batch.set_buffer(1, &arena.router.biased, 0);
    batch.set_buffer(2, &arena.router.indices, 0);
    batch.set_buffer(3, &arena.router.weights, 0);
    batch.set_buffer(4, &arena.router.active_experts, 0);
    batch.set_buffer(5, &arena.router.expert_offsets, 0);
    batch.set_buffer(6, &arena.router.sorted_tokens, 0);
    batch.set_buffer(7, &arena.router.sorted_routes, 0);
    batch.set_buffer(8, &arena.router.indirect_args, 0);
    batch.set_buffer(9, &arena.router.hot_active_experts, 0);
    batch.set_buffer(10, &arena.router.hot_expert_offsets, 0);
    batch.set_bytes(11, &params);
    batch.dispatch([1, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_moe_experts_only(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    m_rows: usize,
) {
    let (text, layer) = model;
    let dispatch_hot = has_hot_tc(text, m_rows);
    let params = GroupedMoeParams {
        num_active_experts: 0,
        hidden_size: text.hidden_size as u32,
        intermediate_size: text.intermediate_size as u32,
        use_indirect_count: 1,
        gate_cap: text.mlp_gate_softcap,
        up_cap: text.mlp_up_softcap,
    };
    match &layer.moe.experts {
        ExpertWeights::Nvfp4 { .. } => {
            encode_moe_nvfp4_indirect(
                ctx,
                batch,
                &layer.moe.experts,
                arena,
                (params, dispatch_hot),
            );
        }
        ExpertWeights::Mxfp8 { .. } => {
            encode_moe_mxfp8_indirect(
                ctx,
                batch,
                &layer.moe.experts,
                arena,
                (params, dispatch_hot),
            );
        }
    }
}

pub(crate) fn encode_moe_combine_only(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    text: &TextConfig,
    arena: &Arena,
    m_rows: usize,
) {
    let combine = CombineRoutesParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        top_k: text.num_experts_per_tok as u32,
    };
    batch.set_pipeline(&ctx.pipelines().moe_combine_routes);
    batch.set_buffer(0, &arena.route_out, 0);
    batch.set_buffer(1, &arena.router.weights, 0);
    batch.set_buffer(2, &arena.moe_out, 0);
    batch.set_bytes(3, &combine);
    batch.dispatch(
        [
            (text.hidden_size as u32).div_ceil(64),
            (m_rows as u32).div_ceil(16),
            1,
        ],
        [16, 16, 1],
    );
}

fn moe_route_slots(arena: &Arena, base_ind_off: usize) -> [(&MetalBuffer, &MetalBuffer, usize); 2] {
    let router = &arena.router;
    [
        (&router.active_experts, &router.expert_offsets, base_ind_off),
        (
            &router.hot_active_experts,
            &router.hot_expert_offsets,
            base_ind_off + 24,
        ),
    ]
}

fn encode_moe_nvfp4_indirect(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    experts: &ExpertWeights,
    arena: &Arena,
    cfg: (GroupedMoeParams, bool),
) {
    let (params, dispatch_hot) = cfg;
    let ExpertWeights::Nvfp4 {
        w_gate_up,
        s_gate_up,
        gs_gate,
        gs_up,
        w_down,
        s_down,
        gs_down,
    } = experts
    else {
        return;
    };
    let pipes = ctx.pipelines();
    let pass_count = if dispatch_hot { 2 } else { 1 };
    let w13_pipes = [&pipes.moe_nvfp4_w13_swiglu, &pipes.moe_nvfp4_w13_tc];
    for (pipe, (act_exp, exp_off, ind_off)) in w13_pipes
        .into_iter()
        .zip(moe_route_slots(arena, 0))
        .take(pass_count)
    {
        encode_nvfp4_w13_pass(
            batch,
            pipe,
            (w_gate_up, s_gate_up, gs_gate, gs_up),
            (arena, act_exp, exp_off, ind_off),
            &params,
        );
    }
    let down_pipes = [&pipes.moe_nvfp4_down, &pipes.moe_nvfp4_down_tc];
    for (pipe, (act_exp, exp_off, ind_off)) in down_pipes
        .into_iter()
        .zip(moe_route_slots(arena, 12))
        .take(pass_count)
    {
        encode_nvfp4_down_pass(
            batch,
            pipe,
            (w_down, s_down, gs_down),
            (arena, act_exp, exp_off, ind_off),
            &params,
        );
    }
}

fn encode_nvfp4_w13_pass(
    batch: &mut CommandBatch<'_>,
    pipe: &metal::Pipeline,
    weights: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    dispatch: (&Arena, &MetalBuffer, &MetalBuffer, usize),
    params: &GroupedMoeParams,
) {
    let (w_gate_up, s_gate_up, gs_gate, gs_up) = weights;
    let (arena, act_exp, exp_off, ind_off) = dispatch;
    batch.set_pipeline(pipe);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, w_gate_up, 0);
    batch.set_buffer(2, s_gate_up, 0);
    batch.set_buffer(3, gs_gate, 0);
    batch.set_buffer(4, gs_up, 0);
    batch.set_buffer(5, act_exp, 0);
    batch.set_buffer(6, exp_off, 0);
    batch.set_buffer(7, &arena.router.sorted_tokens, 0);
    batch.set_buffer(8, &arena.router.sorted_routes, 0);
    batch.set_buffer(9, &arena.act_buf, 0);
    batch.set_bytes(10, params);
    batch.dispatch_indirect(&arena.router.indirect_args, ind_off, [64, 1, 1]);
}

fn encode_nvfp4_down_pass(
    batch: &mut CommandBatch<'_>,
    pipe: &metal::Pipeline,
    weights: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    dispatch: (&Arena, &MetalBuffer, &MetalBuffer, usize),
    params: &GroupedMoeParams,
) {
    let (w_down, s_down, gs_down) = weights;
    let (arena, act_exp, exp_off, ind_off) = dispatch;
    batch.set_pipeline(pipe);
    batch.set_buffer(0, &arena.act_buf, 0);
    batch.set_buffer(1, w_down, 0);
    batch.set_buffer(2, s_down, 0);
    batch.set_buffer(3, gs_down, 0);
    batch.set_buffer(4, act_exp, 0);
    batch.set_buffer(5, exp_off, 0);
    batch.set_buffer(6, &arena.router.sorted_routes, 0);
    batch.set_buffer(7, &arena.route_out, 0);
    batch.set_bytes(8, params);
    batch.dispatch_indirect(&arena.router.indirect_args, ind_off, [64, 1, 1]);
}

fn encode_moe_mxfp8_indirect(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    experts: &ExpertWeights,
    arena: &Arena,
    cfg: (GroupedMoeParams, bool),
) {
    let (params, dispatch_hot) = cfg;
    let ExpertWeights::Mxfp8 {
        w_gate_up,
        s_gate_up,
        w_down,
        s_down,
    } = experts
    else {
        return;
    };
    let pipes = ctx.pipelines();
    let pass_count = if dispatch_hot { 2 } else { 1 };
    let w13_pipes = [&pipes.moe_mxfp8_w13_swiglu, &pipes.moe_mxfp8_w13_tc];
    for (pipe, (act_exp, exp_off, ind_off)) in w13_pipes
        .into_iter()
        .zip(moe_route_slots(arena, 0))
        .take(pass_count)
    {
        encode_mxfp8_w13_pass(
            batch,
            pipe,
            (w_gate_up, s_gate_up),
            (arena, act_exp, exp_off, ind_off),
            &params,
        );
    }
    let down_pipes = [&pipes.moe_mxfp8_down, &pipes.moe_mxfp8_down_tc];
    for (pipe, (act_exp, exp_off, ind_off)) in down_pipes
        .into_iter()
        .zip(moe_route_slots(arena, 12))
        .take(pass_count)
    {
        encode_mxfp8_down_pass(
            batch,
            pipe,
            (w_down, s_down),
            (arena, act_exp, exp_off, ind_off),
            &params,
        );
    }
}

fn encode_mxfp8_w13_pass(
    batch: &mut CommandBatch<'_>,
    pipe: &metal::Pipeline,
    weights: (&MetalBuffer, &MetalBuffer),
    dispatch: (&Arena, &MetalBuffer, &MetalBuffer, usize),
    params: &GroupedMoeParams,
) {
    let (w_gate_up, s_gate_up) = weights;
    let (arena, act_exp, exp_off, ind_off) = dispatch;
    batch.set_pipeline(pipe);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, w_gate_up, 0);
    batch.set_buffer(2, s_gate_up, 0);
    batch.set_buffer(3, act_exp, 0);
    batch.set_buffer(4, exp_off, 0);
    batch.set_buffer(5, &arena.router.sorted_tokens, 0);
    batch.set_buffer(6, &arena.router.sorted_routes, 0);
    batch.set_buffer(7, &arena.act_buf, 0);
    batch.set_bytes(8, params);
    batch.dispatch_indirect(&arena.router.indirect_args, ind_off, [64, 1, 1]);
}

fn encode_mxfp8_down_pass(
    batch: &mut CommandBatch<'_>,
    pipe: &metal::Pipeline,
    weights: (&MetalBuffer, &MetalBuffer),
    dispatch: (&Arena, &MetalBuffer, &MetalBuffer, usize),
    params: &GroupedMoeParams,
) {
    let (w_down, s_down) = weights;
    let (arena, act_exp, exp_off, ind_off) = dispatch;
    batch.set_pipeline(pipe);
    batch.set_buffer(0, &arena.act_buf, 0);
    batch.set_buffer(1, w_down, 0);
    batch.set_buffer(2, s_down, 0);
    batch.set_buffer(3, act_exp, 0);
    batch.set_buffer(4, exp_off, 0);
    batch.set_buffer(5, &arena.router.sorted_routes, 0);
    batch.set_buffer(6, &arena.route_out, 0);
    batch.set_bytes(7, params);
    batch.dispatch_indirect(&arena.router.indirect_args, ind_off, [64, 1, 1]);
}

pub(crate) fn encode_final_norm(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    weights: &ModelWeights,
    arena: &Arena,
    dims: (usize, usize),
) {
    let (m_rows, num_blocks) = dims;
    let text = &weights.config.text_config;
    encode_attn_res(
        ctx,
        batch,
        (
            &arena.blocks_f32,
            &arena.cur_f32,
            &weights.final_input_query,
            &arena.final_mixed_f32,
        ),
        AttnResParams {
            rows: m_rows as u32,
            hidden_size: text.hidden_size as u32,
            num_blocks: num_blocks as u32,
            num_queries: 1,
            normalize_values: u32::from(text.attn_res_normalize_values),
            eps: text.rms_norm_eps,
        },
    );
    encode_rmsnorm_f32(
        ctx,
        batch,
        (
            &arena.final_mixed_f32,
            0,
            &weights.final_norm,
            &arena.final_normed,
        ),
        RmsNormParams {
            rows: m_rows as u32,
            hidden_size: text.hidden_size as u32,
            eps: text.rms_norm_eps,
            in_f32: 1,
        },
    );
}

pub(crate) fn encode_dense(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    proj: &DenseProjection,
    buffers: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    m_rows: usize,
) {
    let (input, out_bf16, out_f32) = buffers;
    proj.encode_gemv(
        ctx,
        batch,
        &GemvTarget {
            input_bf16: input,
            out_bf16,
            out_f32,
            rows: m_rows,
            write_f32: false,
        },
    );
}

pub(crate) fn encode_short_conv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    dispatch: &ConvDispatch<'_>,
    arena: &Arena,
) {
    let (add_residual, stage_boundary, boundary_block_idx, round_out_bf16) =
        match dispatch.residual_op {
            ConvResidual::None => (0u32, 0u32, 0u32, 0u32),
            ConvResidual::AddFp32 => (1u32, 0u32, 0u32, 0u32),
            ConvResidual::AddBf16 => (1u32, 0u32, 0u32, 1u32),
            ConvResidual::StageBoundary(idx) => (0u32, 1u32, idx, 0u32),
        };
    let params = ShortConvParams {
        rows: dispatch.m_rows as u32,
        channels: dispatch.channels as u32,
        kernel_size: dispatch.visit.kernel_size as u32,
        use_tree: u32::from(dispatch.use_tree),
        add_residual,
        record_hist: u32::from(dispatch.record_hist),
        stage_boundary,
        boundary_block_idx,
        round_out_bf16,
    };
    batch.set_pipeline(&ctx.pipelines().fused_short_conv);
    batch.set_buffer(0, dispatch.input, 0);
    batch.set_buffer(1, dispatch.weight, 0);
    batch.set_buffer(2, &dispatch.visit.conv_states[dispatch.slot], 0);
    batch.set_buffer(3, &dispatch.visit.conv_hist[dispatch.slot], 0);
    batch.set_buffer(4, &arena.tree_parents, 0);
    batch.set_buffer(5, dispatch.residual, 0);
    batch.set_buffer(6, dispatch.out_bf16, 0);
    batch.set_buffer(7, dispatch.out_f32, 0);
    batch.set_buffer(8, &arena.blocks_f32, 0);
    batch.set_bytes(9, &params);
    batch.dispatch(
        [(dispatch.channels as u32).div_ceil(128), 1, 1],
        [128, 1, 1],
    );
}

fn encode_kv_conv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    io: (&ConvWeights, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    state: (&Arena, &VisitCache, usize),
    cfg: (&TextConfig, &LayerRunArgs),
) {
    let (conv, raw_in, dyn_buf, conv_out) = io;
    let (arena, visit, slot) = state;
    let (text, args) = cfg;
    match conv {
        ConvWeights::Static { weight } => encode_short_conv(
            ctx,
            batch,
            &ConvDispatch {
                input: raw_in,
                weight,
                visit,
                slot,
                residual: &arena.dummy_f32,
                out_bf16: conv_out,
                out_f32: &arena.dummy_f32,
                m_rows: args.m_rows,
                channels: arena.kv_dim,
                use_tree: args.mode.is_tree(),
                record_hist: args.mode.records_hist(),
                residual_op: ConvResidual::None,
            },
            arena,
        ),
        ConvWeights::Dynamic { static_weight, .. } => {
            let params = DynShortConvParams {
                rows: args.m_rows as u32,
                channels: arena.kv_dim as u32,
                num_heads: text.num_key_value_heads as u32,
                head_dim: text.head_dim as u32,
                kernel_size: text.sconv_kernel_size as u32,
                use_tree: u32::from(args.mode.is_tree()),
                record_hist: u32::from(args.mode.records_hist()),
            };
            batch.set_pipeline(&ctx.pipelines().fused_dynamic_short_conv);
            batch.set_buffer(0, raw_in, 0);
            batch.set_buffer(1, static_weight, 0);
            batch.set_buffer(2, dyn_buf, 0);
            batch.set_buffer(3, &visit.conv_states[slot], 0);
            batch.set_buffer(4, &visit.conv_hist[slot], 0);
            batch.set_buffer(5, &arena.tree_parents, 0);
            batch.set_buffer(6, conv_out, 0);
            batch.set_bytes(7, &params);
            batch.dispatch([(arena.kv_dim as u32).div_ceil(128), 1, 1], [128, 1, 1]);
        }
    }
}

fn encode_bf16_linear(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    buffers: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    dims: (usize, usize, usize),
) {
    let (input, weight, out_bf16, out_f32) = buffers;
    let (m_rows, n_cols, k_inner) = dims;
    let params = GemmParams {
        rows: m_rows as u32,
        cols: n_cols as u32,
        inner: k_inner as u32,
        out_f32: 0,
    };
    if m_rows <= 8 {
        batch.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
        batch.set_buffer(0, input, 0);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, out_bf16, 0);
        batch.set_buffer(3, out_f32, 0);
        batch.set_bytes(4, &params);
        batch.dispatch([(n_cols as u32).div_ceil(8), 1, 1], [64, 1, 1]);
    } else {
        batch.set_pipeline(&ctx.pipelines().bf16_gemm_tiled);
        batch.set_buffer(0, input, 0);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, out_bf16, 0);
        batch.set_buffer(3, out_f32, 0);
        batch.set_bytes(4, &params);
        batch.dispatch(
            [
                (n_cols as u32).div_ceil(32),
                (m_rows as u32).div_ceil(32),
                1,
            ],
            [128, 1, 1],
        );
    }
}

fn encode_attn_res(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    buffers: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    params: AttnResParams,
) {
    let (blocks, partial_in, queries, out) = buffers;
    batch.set_pipeline(&ctx.pipelines().fused_attention_residual);
    batch.set_buffer(0, blocks, 0);
    batch.set_buffer(1, partial_in, 0);
    batch.set_buffer(2, queries, 0);
    batch.set_buffer(3, out, 0);
    batch.set_bytes(4, &params);
    batch.dispatch([params.rows, params.num_queries, 1], [256, 1, 1]);
}

fn encode_rmsnorm_f32(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    buffers: (&MetalBuffer, usize, &MetalBuffer, &MetalBuffer),
    params: RmsNormParams,
) {
    let (x_f32, x_off, gamma, out_bf16) = buffers;
    batch.set_pipeline(&ctx.pipelines().fused_rmsnorm);
    batch.set_buffer(0, out_bf16, 0);
    batch.set_buffer(1, x_f32, x_off);
    batch.set_buffer(2, gamma, 0);
    batch.set_buffer(3, out_bf16, 0);
    batch.set_bytes(4, &params);
    batch.dispatch([params.rows, 1, 1], [256, 1, 1]);
}

fn encode_ctrl_batched(
    gpu: (&MetalContext, &Arena),
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, usize, &MetalBuffer, usize),
    weights: (&MessageControllerWeights, &MetalBuffer, [&MetalBuffer; 3]),
    params: MessageCtrlParams,
) {
    let (ctx, arena) = gpu;
    let (x_in, x_off, msg_in, msg_off) = inputs;
    let (ctrl, gamma, outs) = weights;
    let pipes = ctx.pipelines();

    batch.set_pipeline(&pipes.ctrl_norm_pair);
    batch.set_buffer(0, x_in, x_off);
    batch.set_buffer(1, msg_in, msg_off);
    batch.set_buffer(2, &arena.ctrl.in_bf16, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([params.rows, params.streams, 1], [256, 1, 1]);

    batch.set_pipeline(&pipes.ctrl_down_proj);
    batch.set_buffer(0, &arena.ctrl.in_bf16, 0);
    batch.set_buffer(1, &ctrl.down_weight, 0);
    batch.set_buffer(2, &arena.ctrl.hidden_f32, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([params.rank.div_ceil(2), params.streams, 1], [64, 1, 1]);

    batch.set_pipeline(&pipes.ctrl_up_blend);
    batch.set_buffer(0, x_in, x_off);
    batch.set_buffer(1, msg_in, msg_off);
    batch.set_buffer(2, &arena.ctrl.hidden_f32, 0);
    batch.set_buffer(3, &ctrl.forget_weight, 0);
    batch.set_buffer(4, &ctrl.gain_weight, 0);
    batch.set_buffer(5, &arena.ctrl.blend_f32, 0);
    batch.set_bytes(6, &params);
    batch.dispatch(
        [params.hidden_size.div_ceil(32), params.streams, 1],
        [128, 1, 1],
    );

    batch.set_pipeline(&pipes.ctrl_rmsnorm_out);
    batch.set_buffer(0, &arena.ctrl.blend_f32, 0);
    batch.set_buffer(1, gamma, 0);
    batch.set_buffer(2, outs[0], 0);
    batch.set_buffer(3, outs[1], 0);
    batch.set_buffer(4, outs[2], 0);
    batch.set_bytes(5, &params);
    batch.dispatch([params.rows, params.streams, 1], [256, 1, 1]);
}
