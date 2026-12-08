use crate::cache::VisitCache;
use crate::config::TextConfig;
use crate::engine::arena::{Arena, FLASH_SPLITS};
use crate::gpu::params::{
    AttnResParams, CombineRoutesParams, CrossPassParams, DynShortConvParams, EmbedParams,
    FlashAttnParams, FlashAttnSplitParams, GemmParams, GroupedMoeParams, MessageCtrlParams,
    QkvrPrepParams, RmsNormParams, RouterParams, ShortConvParams,
};
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use crate::weights::{
    ConvWeights, DenseProjection, ExpertWeights, LayerNorms, LayerWeights,
    MessageControllerWeights, ModelWeights,
};

#[derive(Clone, Copy)]
pub(crate) enum DenseMode {
    Bf16Gemv,
    Bf16Tiled,
}

#[derive(Clone, Copy)]
pub(crate) enum SequenceMode {
    Linear,
    Tree,
    LinearSpeculative,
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
    pub add_residual: bool,
    pub record_hist: bool,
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

pub(crate) fn encode_cross_pass(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    weights: &ModelWeights,
    arena: &Arena,
    dims: (usize, usize, usize),
) {
    let (layer_idx, m_rows, bank_len) = dims;
    let text = &weights.config.text_config;
    let Some(looped) = &text.loop_config else {
        return;
    };
    let Some(queries) = &weights.message_queries else {
        return;
    };
    let core_off = layer_idx - looped.core_start;
    let query_bytes = core_off * 4 * text.hidden_size * std::mem::size_of::<f32>();
    let params = CrossPassParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        bank_len: bank_len as u32,
        eps: text.rms_norm_eps,
    };
    batch.set_pipeline(&ctx.pipelines().fused_cross_pass_messages);
    batch.set_buffer(0, &arena.bank_f32, 0);
    batch.set_buffer(1, queries, query_bytes);
    batch.set_buffer(2, &arena.msgs_f32, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([m_rows as u32, 4, 1], [256, 1, 1]);
}

pub(crate) fn encode_attention_and_router(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    run: (&LayerRunArgs, DenseMode),
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let (args, dense_mode) = run;
    encode_attn_input_norm(
        ctx,
        batch,
        (text, layer),
        arena,
        (args.m_rows, args.num_blocks, args.has_messages),
    );
    encode_qkvrsg_projections(ctx, batch, (text, layer), arena, (args.m_rows, dense_mode));
    encode_conv_kv_and_flash_attn(ctx, batch, (text, layer), (arena, visit), args);
    encode_dense(
        ctx,
        batch,
        &layer.attn.o_proj,
        (&arena.attn_out, &arena.o_out, &arena.dummy_f32),
        (args.m_rows, dense_mode),
    );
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
            add_residual: !layer.is_block_boundary,
            record_hist: args.mode.records_hist(),
        },
        arena,
    );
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
    let hidden = text.hidden_size;
    let row_bytes_f32 = m_rows * hidden * std::mem::size_of::<f32>();
    let (q_src, q_off, k_src, k_off, v_src, v_off) = select_attn_sources(
        ctx,
        batch,
        (text, layer),
        arena,
        (m_rows, num_blocks, row_bytes_f32),
    );

    let (q_gamma, k_gamma, v_gamma) = match &layer.norms {
        LayerNorms::Sliding { input, .. } => (input, input, input),
        LayerNorms::Global {
            q_input,
            k_input,
            v_input,
            ..
        } => (q_input, k_input, v_input),
    };
    let ctrls = has_messages.then_some(layer.controllers.as_ref()).flatten();
    let rank = text
        .loop_config
        .as_ref()
        .map_or(0, |looped| looped.gate_rank);
    let streams = [
        (q_src, q_off, 0usize, q_gamma, &arena.q_normed),
        (k_src, k_off, 1usize, k_gamma, &arena.k_normed),
        (v_src, v_off, 2usize, v_gamma, &arena.v_normed),
    ];
    for (src, src_off, slot, gamma, dst) in streams {
        encode_stream_norm(
            ctx,
            batch,
            (src, src_off, &arena.msgs_f32, slot * row_bytes_f32),
            (ctrls.map(|list| &list[slot]), gamma, dst),
            (m_rows, hidden, rank, text.rms_norm_eps),
        );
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
        (&arena.blocks_f32, queries, &arena.attn_mixed_f32),
        AttnResParams {
            rows: m_rows as u32,
            hidden_size: text.hidden_size as u32,
            num_sources: (num_blocks + 1) as u32,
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

fn encode_stream_norm(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, usize, &MetalBuffer, usize),
    weights: (
        Option<&MessageControllerWeights>,
        &MetalBuffer,
        &MetalBuffer,
    ),
    dims: (usize, usize, usize, f32),
) {
    let (src, src_off, msgs, msg_off) = inputs;
    let (ctrl, gamma, dst) = weights;
    let (m_rows, hidden, rank, eps) = dims;
    if let Some(controller) = ctrl {
        encode_ctrl_rmsnorm(
            ctx,
            batch,
            (src, src_off, msgs, msg_off),
            (controller, gamma, dst),
            MessageCtrlParams {
                rows: m_rows as u32,
                hidden_size: hidden as u32,
                rank: rank as u32,
                eps,
            },
        );
    } else {
        encode_rmsnorm_f32(
            ctx,
            batch,
            (src, src_off, gamma, dst),
            RmsNormParams {
                rows: m_rows as u32,
                hidden_size: hidden as u32,
                eps,
                in_f32: 1,
            },
        );
    }
}

pub(crate) fn encode_qkvrsg_projections(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    run: (usize, DenseMode),
) {
    let (text, layer) = model;
    let (m_rows, mode) = run;
    let attn = &layer.attn;
    encode_dense(
        ctx,
        batch,
        &attn.q_proj,
        (&arena.q_normed, &arena.q_buf, &arena.dummy_f32),
        (m_rows, mode),
    );
    encode_dense(
        ctx,
        batch,
        &attn.k_proj,
        (&arena.k_normed, &arena.k_raw, &arena.dummy_f32),
        (m_rows, mode),
    );
    encode_dense(
        ctx,
        batch,
        &attn.v_proj,
        (&arena.v_normed, &arena.v_raw, &arena.dummy_f32),
        (m_rows, mode),
    );
    encode_dense(
        ctx,
        batch,
        &attn.r_proj,
        (&arena.q_normed, &arena.r_buf, &arena.dummy_f32),
        (m_rows, mode),
    );
    encode_dense(
        ctx,
        batch,
        &attn.gate_proj,
        (&arena.q_normed, &arena.gate_buf, &arena.dummy_f32),
        (m_rows, mode),
    );
    encode_bf16_linear(
        ctx,
        batch,
        (
            &arena.q_normed,
            &attn.sink_proj,
            &arena.sinks,
            &arena.dummy_f32,
        ),
        (m_rows, text.num_attention_heads, text.hidden_size),
    );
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
            &arena.k_normed,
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
            &arena.v_normed,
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
    if args.prefix_len + args.m_rows >= 64 {
        encode_flash_attn_split(
            ctx,
            batch,
            (text, layer),
            (arena, visit),
            (args, ring_size, sliding_win),
        );
        return;
    }
    let flash = FlashAttnParams {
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
    };
    batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink);
    batch.set_buffer(0, &arena.q_buf, 0);
    batch.set_buffer(1, &arena.r_buf, 0);
    batch.set_buffer(2, &arena.sinks, 0);
    batch.set_buffer(3, &arena.gate_buf, 0);
    batch.set_buffer(4, &layer.attn.rel_proj, 0);
    batch.set_buffer(5, &visit.k_cache, 0);
    batch.set_buffer(6, &visit.v_cache, 0);
    batch.set_buffer(7, &arena.positions, 0);
    batch.set_buffer(8, &arena.tree_masks, 0);
    batch.set_buffer(9, &arena.attn_out, 0);
    batch.set_bytes(10, &flash);
    batch.dispatch(
        [args.m_rows as u32, text.num_attention_heads as u32, 1],
        [32, 1, 1],
    );
}

fn encode_flash_attn_split(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    run: (&LayerRunArgs, u32, u32),
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let (args, ring_size, sliding_win) = run;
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
        num_splits: FLASH_SPLITS as u32,
    };
    batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_split);
    batch.set_buffer(0, &arena.q_buf, 0);
    batch.set_buffer(1, &arena.r_buf, 0);
    batch.set_buffer(2, &arena.sinks, 0);
    batch.set_buffer(3, &layer.attn.rel_proj, 0);
    batch.set_buffer(4, &visit.k_cache, 0);
    batch.set_buffer(5, &visit.v_cache, 0);
    batch.set_buffer(6, &arena.positions, 0);
    batch.set_buffer(7, &arena.tree_masks, 0);
    batch.set_buffer(8, &arena.flash_partials, 0);
    batch.set_bytes(9, &split_p);
    batch.dispatch(
        [
            args.m_rows as u32,
            text.num_attention_heads as u32,
            FLASH_SPLITS as u32,
        ],
        [32, 1, 1],
    );

    batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_merge);
    batch.set_buffer(0, &arena.flash_partials, 0);
    batch.set_buffer(1, &arena.gate_buf, 0);
    batch.set_buffer(2, &arena.attn_out, 0);
    batch.set_bytes(3, &split_p);
    batch.dispatch(
        [args.m_rows as u32, text.num_attention_heads as u32, 1],
        [32, 1, 1],
    );
}

pub(crate) fn encode_mlp_prep_and_router(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    run: (&LayerRunArgs, usize),
) {
    let (args, next_blocks) = run;
    encode_mlp_norm_only(ctx, batch, model, arena, (args, next_blocks));
    encode_router(ctx, batch, model, arena, args.m_rows);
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
    let hidden = text.hidden_size;
    encode_attn_res(
        ctx,
        batch,
        (
            &arena.blocks_f32,
            &layer.mlp_res_query,
            &arena.mlp_mixed_f32,
        ),
        AttnResParams {
            rows: args.m_rows as u32,
            hidden_size: hidden as u32,
            num_sources: (next_blocks + 1) as u32,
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
        let row_bytes_f32 = args.m_rows * hidden * std::mem::size_of::<f32>();
        let rank = text
            .loop_config
            .as_ref()
            .map_or(0, |looped| looped.gate_rank);
        encode_ctrl_rmsnorm(
            ctx,
            batch,
            (&arena.mlp_mixed_f32, 0, &arena.msgs_f32, 3 * row_bytes_f32),
            (&controllers[3], post_gamma, &arena.mlp_normed),
            MessageCtrlParams {
                rows: args.m_rows as u32,
                hidden_size: hidden as u32,
                rank: rank as u32,
                eps: text.rms_norm_eps,
            },
        );
    } else {
        encode_rmsnorm_f32(
            ctx,
            batch,
            (&arena.mlp_mixed_f32, 0, post_gamma, &arena.mlp_normed),
            RmsNormParams {
                rows: args.m_rows as u32,
                hidden_size: hidden as u32,
                eps: text.rms_norm_eps,
                in_f32: 1,
            },
        );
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
    let params = RouterParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        num_experts: text.n_routed_experts as u32,
        top_k: text.num_experts_per_tok as u32,
        route_scale: text.route_scale,
    };
    batch.set_pipeline(&ctx.pipelines().fused_moe_router);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, &layer.moe.gate_weight, 0);
    batch.set_buffer(2, &layer.moe.e_score_correction_bias, 0);
    batch.set_buffer(3, &arena.router_indices, 0);
    batch.set_buffer(4, &arena.router_weights, 0);
    batch.set_bytes(5, &params);
    batch.dispatch([m_rows as u32, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_grouped_moe_and_sconv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    state: (&Arena, &VisitCache),
    run: (&LayerRunArgs, usize),
) {
    let (text, layer) = model;
    let (arena, visit) = state;
    let (args, active_experts) = run;
    encode_grouped_moe_only(
        ctx,
        batch,
        (text, layer),
        arena,
        (args.m_rows, active_experts),
    );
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
            add_residual: true,
            record_hist: args.mode.records_hist(),
        },
        arena,
    );
}

pub(crate) fn encode_grouped_moe_only(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    model: (&TextConfig, &LayerWeights),
    arena: &Arena,
    run: (usize, usize),
) {
    let (text, layer) = model;
    let (m_rows, active_experts) = run;
    let params = GroupedMoeParams {
        num_active_experts: active_experts as u32,
        hidden_size: text.hidden_size as u32,
        intermediate_size: text.intermediate_size as u32,
        gate_cap: text.mlp_gate_softcap,
        up_cap: text.mlp_up_softcap,
    };
    let grids = (
        (text.intermediate_size as u32).div_ceil(4),
        (text.hidden_size as u32).div_ceil(4),
        active_experts as u32,
    );
    match &layer.moe.experts {
        ExpertWeights::Nvfp4 { .. } => {
            encode_moe_nvfp4(ctx, batch, &layer.moe.experts, arena, (params, grids));
        }
        ExpertWeights::Mxfp8 { .. } => {
            encode_moe_mxfp8(ctx, batch, &layer.moe.experts, arena, (params, grids));
        }
    }
    let combine = CombineRoutesParams {
        rows: m_rows as u32,
        hidden_size: text.hidden_size as u32,
        top_k: text.num_experts_per_tok as u32,
    };
    batch.set_pipeline(&ctx.pipelines().moe_combine_routes);
    batch.set_buffer(0, &arena.route_out, 0);
    batch.set_buffer(1, &arena.router_weights, 0);
    batch.set_buffer(2, &arena.moe_out, 0);
    batch.set_bytes(3, &combine);
    batch.dispatch(
        [
            (text.hidden_size as u32).div_ceil(16),
            (m_rows as u32).div_ceil(16),
            1,
        ],
        [16, 16, 1],
    );
}

fn encode_moe_nvfp4(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    experts: &ExpertWeights,
    arena: &Arena,
    cfg: (GroupedMoeParams, (u32, u32, u32)),
) {
    let (params, (w13_tgs, down_tgs, active)) = cfg;
    let ExpertWeights::Nvfp4 {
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
        return;
    };
    batch.set_pipeline(&ctx.pipelines().moe_nvfp4_w13_swiglu);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, w_gate, 0);
    batch.set_buffer(2, s_gate, 0);
    batch.set_buffer(3, gs_gate, 0);
    batch.set_buffer(4, w_up, 0);
    batch.set_buffer(5, s_up, 0);
    batch.set_buffer(6, gs_up, 0);
    batch.set_buffer(7, &arena.active_experts, 0);
    batch.set_buffer(8, &arena.expert_offsets, 0);
    batch.set_buffer(9, &arena.sorted_tokens, 0);
    batch.set_buffer(10, &arena.sorted_routes, 0);
    batch.set_buffer(11, &arena.act_buf, 0);
    batch.set_bytes(12, &params);
    batch.dispatch([w13_tgs, active, 1], [128, 1, 1]);

    batch.set_pipeline(&ctx.pipelines().moe_nvfp4_down);
    batch.set_buffer(0, &arena.act_buf, 0);
    batch.set_buffer(1, w_down, 0);
    batch.set_buffer(2, s_down, 0);
    batch.set_buffer(3, gs_down, 0);
    batch.set_buffer(4, &arena.active_experts, 0);
    batch.set_buffer(5, &arena.expert_offsets, 0);
    batch.set_buffer(6, &arena.sorted_routes, 0);
    batch.set_buffer(7, &arena.route_out, 0);
    batch.set_bytes(8, &params);
    batch.dispatch([down_tgs, active, 1], [128, 1, 1]);
}

fn encode_moe_mxfp8(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    experts: &ExpertWeights,
    arena: &Arena,
    cfg: (GroupedMoeParams, (u32, u32, u32)),
) {
    let (params, (w13_tgs, down_tgs, active)) = cfg;
    let ExpertWeights::Mxfp8 {
        w_gate,
        s_gate,
        w_up,
        s_up,
        w_down,
        s_down,
    } = experts
    else {
        return;
    };
    batch.set_pipeline(&ctx.pipelines().moe_mxfp8_w13_swiglu);
    batch.set_buffer(0, &arena.mlp_normed, 0);
    batch.set_buffer(1, w_gate, 0);
    batch.set_buffer(2, s_gate, 0);
    batch.set_buffer(3, w_up, 0);
    batch.set_buffer(4, s_up, 0);
    batch.set_buffer(5, &arena.active_experts, 0);
    batch.set_buffer(6, &arena.expert_offsets, 0);
    batch.set_buffer(7, &arena.sorted_tokens, 0);
    batch.set_buffer(8, &arena.sorted_routes, 0);
    batch.set_buffer(9, &arena.act_buf, 0);
    batch.set_bytes(10, &params);
    batch.dispatch([w13_tgs, active, 1], [128, 1, 1]);

    batch.set_pipeline(&ctx.pipelines().moe_mxfp8_down);
    batch.set_buffer(0, &arena.act_buf, 0);
    batch.set_buffer(1, w_down, 0);
    batch.set_buffer(2, s_down, 0);
    batch.set_buffer(3, &arena.active_experts, 0);
    batch.set_buffer(4, &arena.expert_offsets, 0);
    batch.set_buffer(5, &arena.sorted_routes, 0);
    batch.set_buffer(6, &arena.route_out, 0);
    batch.set_bytes(7, &params);
    batch.dispatch([down_tgs, active, 1], [128, 1, 1]);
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
            &weights.final_input_query,
            &arena.final_mixed_f32,
        ),
        AttnResParams {
            rows: m_rows as u32,
            hidden_size: text.hidden_size as u32,
            num_sources: (num_blocks + 1) as u32,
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
    run: (usize, DenseMode),
) {
    let (input, out_bf16, out_f32) = buffers;
    let (m_rows, _mode) = run;
    encode_bf16_linear(
        ctx,
        batch,
        (input, &proj.bf16, out_bf16, out_f32),
        (m_rows, proj.out_dim, proj.in_dim),
    );
}

pub(crate) fn encode_short_conv(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    dispatch: &ConvDispatch<'_>,
    arena: &Arena,
) {
    let params = ShortConvParams {
        rows: dispatch.m_rows as u32,
        channels: dispatch.channels as u32,
        kernel_size: dispatch.visit.kernel_size as u32,
        use_tree: u32::from(dispatch.use_tree),
        add_residual: u32::from(dispatch.add_residual),
        record_hist: u32::from(dispatch.record_hist),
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
    batch.set_bytes(8, &params);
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
    let (conv, raw_in, dyn_in, conv_out) = io;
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
                add_residual: false,
                record_hist: args.mode.records_hist(),
            },
            arena,
        ),
        ConvWeights::Dynamic {
            static_weight,
            weight_proj,
        } => {
            let dyn_dim = text.num_key_value_heads * text.sconv_kernel_size;
            encode_bf16_linear(
                ctx,
                batch,
                (dyn_in, weight_proj, &arena.dyn_w, &arena.dummy_f32),
                (args.m_rows, dyn_dim, text.hidden_size),
            );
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
            batch.set_buffer(2, &arena.dyn_w, 0);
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
        batch.dispatch([(n_cols as u32).div_ceil(4), 1, 1], [128, 1, 1]);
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
    buffers: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    params: AttnResParams,
) {
    let (sources, queries, out) = buffers;
    batch.set_pipeline(&ctx.pipelines().fused_attention_residual);
    batch.set_buffer(0, sources, 0);
    batch.set_buffer(1, queries, 0);
    batch.set_buffer(2, out, 0);
    batch.set_bytes(3, &params);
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

fn encode_ctrl_rmsnorm(
    ctx: &MetalContext,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, usize, &MetalBuffer, usize),
    weights: (&MessageControllerWeights, &MetalBuffer, &MetalBuffer),
    params: MessageCtrlParams,
) {
    let (x_in, x_off, msg_in, msg_off) = inputs;
    let (ctrl, gamma, out_bf16) = weights;
    batch.set_pipeline(&ctx.pipelines().fused_message_controller_rmsnorm);
    batch.set_buffer(0, x_in, x_off);
    batch.set_buffer(1, msg_in, msg_off);
    batch.set_buffer(2, &ctrl.down_weight, 0);
    batch.set_buffer(3, &ctrl.forget_weight, 0);
    batch.set_buffer(4, &ctrl.gain_weight, 0);
    batch.set_buffer(5, gamma, 0);
    batch.set_buffer(6, out_bf16, 0);
    batch.set_bytes(7, &params);
    batch.dispatch([params.rows, 1, 1], [256, 1, 1]);
}
