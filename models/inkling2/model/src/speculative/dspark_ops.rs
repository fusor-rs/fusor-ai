use crate::Error;
use metal::{CommandBatch, MetalBuffer, MetalContext, Pipeline};

pub(crate) const DSPARK_METAL_SOURCE: &str = include_str!("../../metal/dspark.metal");
pub(crate) const MARKOV_VOCAB_TILE: usize = 256;

pub(crate) struct DSparkPipelines {
    pub quantize_q4: Pipeline,
    pub quantize_q4_nibble: Pipeline,
    pub fold_hidden_out: Pipeline,
    pub dflare_mix: Pipeline,
    pub embed_anchor: Pipeline,
    pub add_rmsnorm: Pipeline,
    pub q4_gemm: Pipeline,
    pub q4_nibble_gemm: Pipeline,
    pub qk_norm_rope: Pipeline,
    pub bidir_attn: Pipeline,
    pub swiglu: Pipeline,
    pub markov_context: Pipeline,
    pub markov_rnn_step: Pipeline,
    pub markov_logits_top4: Pipeline,
    pub markov_reduce_top2: Pipeline,
}

impl DSparkPipelines {
    pub(crate) fn load(ctx: &MetalContext) -> Result<Self, Error> {
        Ok(Self {
            quantize_q4: ctx.load_pipeline("dspark_quantize_bf16_to_q4")?,
            quantize_q4_nibble: ctx.load_pipeline("dspark_quantize_bf16_to_q4_nibble")?,
            fold_hidden_out: ctx.load_pipeline("dspark_fold_hidden_out_q4")?,
            dflare_mix: ctx.load_pipeline("dspark_dflare_mix")?,
            embed_anchor: ctx.load_pipeline("dspark_embed_anchor_and_masks")?,
            add_rmsnorm: ctx.load_pipeline("dspark_add_rmsnorm")?,
            q4_gemm: ctx.load_pipeline("dspark_q4_gemm_m8")?,
            q4_nibble_gemm: ctx.load_pipeline("dspark_q4_nibble_gemm_m8")?,
            qk_norm_rope: ctx.load_pipeline("dspark_qk_norm_rope_kv_write")?,
            bidir_attn: ctx.load_pipeline("dspark_bidir_attn")?,
            swiglu: ctx.load_pipeline("dspark_swiglu")?,
            markov_context: ctx.load_pipeline("dspark_markov_context")?,
            markov_rnn_step: ctx.load_pipeline("dspark_markov_rnn_step")?,
            markov_logits_top4: ctx.load_pipeline("dspark_markov_logits_top4")?,
            markov_reduce_top2: ctx.load_pipeline("dspark_markov_reduce_top2")?,
        })
    }
}

pub(crate) struct Q4Matrix {
    pub weights: MetalBuffer,
    pub scales: MetalBuffer,
    pub rows: usize,
    pub cols: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct QuantizeQ4Params {
    pub rows: u32,
    pub cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FoldHiddenParams {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DflareMixParams {
    pub num_tokens: u32,
    pub num_taps: u32,
    pub hidden: u32,
    pub src_token_offset: u32,
    pub eps: f32,
    pub alpha: [f32; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EmbedAnchorParams {
    pub anchor_token: u32,
    pub block_size: u32,
    pub hidden: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AddRmsNormParams {
    pub rows: u32,
    pub hidden: u32,
    pub has_residual: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Q4GemmParams {
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub out_f32: u32,
    pub x_row_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct QkNormRopeParams {
    pub num_tokens: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub pos_offset: u32,
    pub cache_cap: u32,
    pub write_kv_cache: u32,
    pub eps: f32,
    pub log_rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BidirAttnParams {
    pub block_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub ctx_start: u32,
    pub ctx_count: u32,
    pub cache_cap: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MarkovContextParams {
    pub count: u32,
    pub hidden: u32,
    pub rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MarkovStepParams {
    pub step_idx: u32,
    pub hidden: u32,
    pub rank: u32,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MarkovLogitsParams {
    pub vocab_size: u32,
    pub rank: u32,
    pub step_idx: u32,
    pub sampling_pos: u32,
    pub softcap: f32,
    pub temperature: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub num_tgs: u32,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MarkovReduceParams {
    pub num_items: u32,
    pub step_idx: u32,
    pub block_size: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DSparkChoice {
    pub best_tok: u32,
    pub alt1_tok: u32,
    pub alt2_tok: u32,
    pub beam1_tok: u32,
    pub beam2_tok: u32,
    pub beam1_fork_step: u32,
    pub beam2_fork_step: u32,
    pub beam2_fork_is_alt2: u32,
    pub best_prob: f32,
    pub alt1_prob: f32,
    pub alt2_prob: f32,
    pub beam1_prob: f32,
    pub beam2_prob: f32,
    pub alt3_tok: u32,
    pub alt3_prob: f32,
    pub _pad: u32,
}

pub(crate) struct MarkovScratch<'buf> {
    pub tg_top_tok: &'buf MetalBuffer,
    pub tg_top_score: &'buf MetalBuffer,
    pub tg_top_logit: &'buf MetalBuffer,
    pub tg_lse: &'buf MetalBuffer,
    pub step_tokens: &'buf MetalBuffer,
    pub choices_out: &'buf MetalBuffer,
}

pub(crate) fn quantize_gpu_bf16(
    ctx: &MetalContext,
    pipes: &DSparkPipelines,
    src_bf16: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<Q4Matrix, Error> {
    if !cols.is_multiple_of(32) || rows == 0 {
        return Err(Error::Config(format!(
            "invalid Q4 matrix shape [{rows}, {cols}]"
        )));
    }
    let groups = cols / 32;
    let weights = ctx.alloc_typed::<u8>(rows * cols)?;
    let scales = ctx.alloc_typed::<u16>(rows * groups)?;
    let params = QuantizeQ4Params {
        rows: rows as u32,
        cols: cols as u32,
    };
    let mut batch = ctx.begin_batch()?;
    batch.set_pipeline(&pipes.quantize_q4);
    batch.set_buffer(0, src_bf16, 0);
    batch.set_buffer(1, &weights, 0);
    batch.set_buffer(2, &scales, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([(groups as u32).div_ceil(4), rows as u32, 1], [128, 1, 1]);
    batch.commit_and_wait()?;
    Ok(Q4Matrix {
        weights,
        scales,
        rows,
        cols,
    })
}

pub(crate) fn quantize_gpu_bf16_q4(
    ctx: &MetalContext,
    pipes: &DSparkPipelines,
    src_bf16: &MetalBuffer,
    rows: usize,
    cols: usize,
) -> Result<Q4Matrix, Error> {
    if !cols.is_multiple_of(32) || rows == 0 {
        return Err(Error::Config(format!(
            "invalid Q4 matrix shape [{rows}, {cols}]"
        )));
    }
    let groups = cols / 32;
    let weights = ctx.alloc_typed::<u8>(rows * (cols / 2))?;
    let scales = ctx.alloc_typed::<u16>(rows * groups)?;
    let params = QuantizeQ4Params {
        rows: rows as u32,
        cols: cols as u32,
    };
    let mut batch = ctx.begin_batch()?;
    batch.set_pipeline(&pipes.quantize_q4_nibble);
    batch.set_buffer(0, src_bf16, 0);
    batch.set_buffer(1, &weights, 0);
    batch.set_buffer(2, &scales, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([(groups as u32).div_ceil(4), rows as u32, 1], [128, 1, 1]);
    batch.commit_and_wait()?;
    Ok(Q4Matrix {
        weights,
        scales,
        rows,
        cols,
    })
}

pub(crate) fn fold_hidden_out_gpu(
    ctx: &MetalContext,
    pipes: &DSparkPipelines,
    lm_head_bf16: &MetalBuffer,
    proj: (&MetalBuffer, &MetalBuffer),
    dims: (usize, usize, usize),
) -> Result<(Q4Matrix, MetalBuffer), Error> {
    let (vocab_size, hidden_size, rank) = dims;
    let (proj_w, proj_b) = proj;
    if rank == 0 || rank > 256 || !rank.is_multiple_of(32) {
        return Err(Error::Config(format!(
            "markov_rank {rank} must be a multiple of 32 in 32..=256"
        )));
    }
    let fold_w = ctx.alloc_typed::<u8>(vocab_size * (rank / 2))?;
    let fold_s = ctx.alloc_typed::<u16>(vocab_size * (rank / 32))?;
    let fold_b = ctx.alloc_typed::<f32>(vocab_size)?;
    let params = FoldHiddenParams {
        vocab_size: vocab_size as u32,
        hidden_size: hidden_size as u32,
        rank: rank as u32,
    };
    let mut batch = ctx.begin_batch()?;
    batch.set_pipeline(&pipes.fold_hidden_out);
    batch.set_buffer(0, lm_head_bf16, 0);
    batch.set_buffer(1, proj_w, 0);
    batch.set_buffer(2, proj_b, 0);
    batch.set_buffer(3, &fold_w, 0);
    batch.set_buffer(4, &fold_s, 0);
    batch.set_buffer(5, &fold_b, 0);
    batch.set_bytes(6, &params);
    batch.dispatch([vocab_size as u32, 1, 1], [256, 1, 1]);
    batch.commit_and_wait()?;
    Ok((
        Q4Matrix {
            weights: fold_w,
            scales: fold_s,
            rows: vocab_size,
            cols: rank,
        },
        fold_b,
    ))
}

pub(crate) fn encode_dflare_mix(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    bufs: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    params: DflareMixParams,
) {
    let (taps, norm_w, out_bf16) = bufs;
    batch.set_pipeline(&pipes.dflare_mix);
    batch.set_buffer(0, taps, 0);
    batch.set_buffer(1, norm_w, 0);
    batch.set_buffer(2, out_bf16, 0);
    batch.set_bytes(3, &params);
    batch.dispatch([params.num_tokens, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_embed_anchor(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    bufs: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    params: EmbedAnchorParams,
) {
    let (embed_tokens, embed_norm, mask_embed, out_bf16) = bufs;
    batch.set_pipeline(&pipes.embed_anchor);
    batch.set_buffer(0, embed_tokens, 0);
    batch.set_buffer(1, embed_norm, 0);
    batch.set_buffer(2, mask_embed, 0);
    batch.set_buffer(3, out_bf16, 0);
    batch.set_bytes(4, &params);
    batch.dispatch([params.block_size, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_add_rmsnorm(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    outputs: (&MetalBuffer, &MetalBuffer),
    params: AddRmsNormParams,
) {
    let (x_in, res_in, gamma) = inputs;
    let (res_out, normed_out) = outputs;
    batch.set_pipeline(&pipes.add_rmsnorm);
    batch.set_buffer(0, x_in, 0);
    batch.set_buffer(1, res_in, 0);
    batch.set_buffer(2, gamma, 0);
    batch.set_buffer(3, res_out, 0);
    batch.set_buffer(4, normed_out, 0);
    batch.set_bytes(5, &params);
    batch.dispatch([params.rows, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_q4_gemm_bf16(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    bufs: (&MetalBuffer, &Q4Matrix, &MetalBuffer),
    rows: usize,
) {
    let (x_in, mat, out_bf16) = bufs;
    let params = Q4GemmParams {
        rows: rows as u32,
        cols: mat.rows as u32,
        inner: mat.cols as u32,
        out_f32: 0,
        x_row_offset: 0,
    };
    batch.set_pipeline(&pipes.q4_gemm);
    batch.set_buffer(0, x_in, 0);
    batch.set_buffer(1, &mat.weights, 0);
    batch.set_buffer(2, &mat.scales, 0);
    batch.set_buffer(3, out_bf16, 0);
    batch.set_buffer(4, out_bf16, 0);
    batch.set_bytes(5, &params);
    batch.dispatch(
        [params.cols.div_ceil(16), params.rows.div_ceil(8), 1],
        [128, 1, 1],
    );
}

pub(crate) fn encode_q4_gemm_bf16_offset(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    bufs: (&MetalBuffer, &Q4Matrix, &MetalBuffer),
    row_span: (usize, usize),
) {
    let (x_in, mat, out_bf16) = bufs;
    let (x_row_offset, rows) = row_span;
    let params = Q4GemmParams {
        rows: rows as u32,
        cols: mat.rows as u32,
        inner: mat.cols as u32,
        out_f32: 0,
        x_row_offset: x_row_offset as u32,
    };
    batch.set_pipeline(&pipes.q4_nibble_gemm);
    batch.set_buffer(0, x_in, 0);
    batch.set_buffer(1, &mat.weights, 0);
    batch.set_buffer(2, &mat.scales, 0);
    batch.set_buffer(3, out_bf16, 0);
    batch.set_buffer(4, out_bf16, 0);
    batch.set_bytes(5, &params);
    batch.dispatch(
        [params.cols.div_ceil(16), params.rows.div_ceil(8), 1],
        [128, 1, 1],
    );
}

pub(crate) fn encode_qk_norm_rope(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    kv_cache: (&MetalBuffer, &MetalBuffer),
    params: QkNormRopeParams,
) {
    let (qk_buf, v_in, norm_w) = inputs;
    let (k_cache, v_cache) = kv_cache;
    batch.set_pipeline(&pipes.qk_norm_rope);
    batch.set_buffer(0, qk_buf, 0);
    batch.set_buffer(1, v_in, 0);
    batch.set_buffer(2, norm_w, 0);
    batch.set_buffer(3, k_cache, 0);
    batch.set_buffer(4, v_cache, 0);
    batch.set_bytes(5, &params);
    batch.dispatch([params.num_heads, params.num_tokens, 1], [64, 1, 1]);
}

pub(crate) fn encode_bidir_attn(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    blk_qkv: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    kv_and_out: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    params: BidirAttnParams,
) {
    let (q_blk, k_blk, v_blk) = blk_qkv;
    let (k_cache, v_cache, attn_out) = kv_and_out;
    batch.set_pipeline(&pipes.bidir_attn);
    batch.set_buffer(0, q_blk, 0);
    batch.set_buffer(1, k_blk, 0);
    batch.set_buffer(2, v_blk, 0);
    batch.set_buffer(3, k_cache, 0);
    batch.set_buffer(4, v_cache, 0);
    batch.set_buffer(5, attn_out, 0);
    batch.set_bytes(6, &params);
    batch.dispatch([params.num_heads, params.block_size, 1], [128, 1, 1]);
}

pub(crate) fn encode_swiglu(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    bufs: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    count: usize,
) {
    let (gate, up, out) = bufs;
    let count_u32 = count as u32;
    batch.set_pipeline(&pipes.swiglu);
    batch.set_buffer(0, gate, 0);
    batch.set_buffer(1, up, 0);
    batch.set_buffer(2, out, 0);
    batch.set_bytes(3, &count_u32);
    batch.dispatch([count_u32.div_ceil(256), 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_markov_context(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    ctx_out: &MetalBuffer,
    params: MarkovContextParams,
) {
    let (block_normed, f_rnn, rnn_w, rnn_b) = inputs;
    batch.set_pipeline(&pipes.markov_context);
    batch.set_buffer(0, block_normed, 0);
    batch.set_buffer(1, f_rnn, 0);
    batch.set_buffer(2, rnn_w, 0);
    batch.set_buffer(3, rnn_b, 0);
    batch.set_buffer(4, ctx_out, 0);
    batch.set_bytes(5, &params);
    batch.dispatch(
        [(3 * params.rank).div_ceil(4), params.count, 1],
        [128, 1, 1],
    );
}

pub(crate) fn encode_markov_rnn_step(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    inputs: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    outputs: (&MetalBuffer, &MetalBuffer),
    params: MarkovStepParams,
) {
    let (step_tokens, markov_w1, rnn_w, ctx_f32) = inputs;
    let (state_bf16, latent_bf16) = outputs;
    batch.set_pipeline(&pipes.markov_rnn_step);
    batch.set_buffer(0, step_tokens, 0);
    batch.set_buffer(1, markov_w1, 0);
    batch.set_buffer(2, rnn_w, 0);
    batch.set_buffer(3, ctx_f32, 0);
    batch.set_buffer(4, state_bf16, 0);
    batch.set_buffer(5, latent_bf16, 0);
    batch.set_bytes(6, &params);
    batch.dispatch([3, 1, 1], [256, 1, 1]);
}

pub(crate) fn encode_markov_logits_and_reduce(
    pipes: &DSparkPipelines,
    batch: &mut CommandBatch<'_>,
    fold_and_in: (&Q4Matrix, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    scratch: &MarkovScratch<'_>,
    step_cfg: (MarkovLogitsParams, u32),
) {
    let (fold_w, fold_b, base_logits, latent_bf16) = fold_and_in;
    let (mut params, count) = step_cfg;
    let num_tgs = (params.vocab_size as usize).div_ceil(MARKOV_VOCAB_TILE) as u32;
    params.num_tgs = num_tgs;

    batch.set_pipeline(&pipes.markov_logits_top4);
    batch.set_buffer(0, base_logits, 0);
    batch.set_buffer(1, latent_bf16, 0);
    batch.set_buffer(2, &fold_w.weights, 0);
    batch.set_buffer(3, &fold_w.scales, 0);
    batch.set_buffer(4, fold_b, 0);
    batch.set_buffer(5, scratch.tg_top_tok, 0);
    batch.set_buffer(6, scratch.tg_top_score, 0);
    batch.set_buffer(7, scratch.step_tokens, 0);
    batch.set_buffer(8, scratch.tg_top_logit, 0);
    batch.set_buffer(9, scratch.tg_lse, 0);
    batch.set_bytes(10, &params);
    batch.dispatch([num_tgs, 1, 1], [128, 1, 1]);

    let reduce_params = MarkovReduceParams {
        num_items: num_tgs * 4,
        step_idx: params.step_idx,
        block_size: params.block_size,
        count,
    };
    batch.set_pipeline(&pipes.markov_reduce_top2);
    batch.set_buffer(0, scratch.tg_top_tok, 0);
    batch.set_buffer(1, scratch.tg_top_score, 0);
    batch.set_buffer(2, scratch.step_tokens, 0);
    batch.set_buffer(3, scratch.choices_out, 0);
    batch.set_buffer(4, scratch.tg_top_logit, 0);
    batch.set_buffer(5, scratch.tg_lse, 0);
    batch.set_bytes(6, &reduce_params);
    batch.dispatch([1, 1, 1], [128, 1, 1]);
}
