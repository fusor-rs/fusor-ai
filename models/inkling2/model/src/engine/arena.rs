use crate::Error;
use crate::config::TextConfig;
use crate::gpu::{MetalBuffer, MetalContext};

pub const MAX_BLOCKS: usize = 16;
pub const FLASH_SPLITS: usize = 64;
pub const FLASH_ROWS: usize = 8;
pub const FLASH_THREADS: u32 = 128;
const FLASH_MIN_SPLIT_KEYS: usize = 512;
pub const MAX_CAPTURES: usize = 8;

/// Keys per attention split for a KV cache of `kv_capacity` slots. It depends only on the cache,
/// never on the batch, so a query row reduces in the same order alone or in a speculative batch;
/// and any key span of at most `kv_capacity` keys touches at most `FLASH_SPLITS` splits.
pub fn flash_split_keys(kv_capacity: usize) -> usize {
    kv_capacity
        .div_ceil(FLASH_SPLITS - 1)
        .next_power_of_two()
        .max(FLASH_MIN_SPLIT_KEYS)
}

/// Splits a launch dispatches for a key span of at most `span_keys` keys starting anywhere.
pub fn flash_split_count(span_keys: usize, split_keys: usize) -> u32 {
    (span_keys.div_ceil(split_keys) + 1).min(FLASH_SPLITS) as u32
}

pub struct CtrlScratch {
    pub in_bf16: MetalBuffer,
    pub hidden_f32: MetalBuffer,
    pub blend_f32: MetalBuffer,
}

pub struct RouterScratch {
    pub scores: MetalBuffer,
    pub biased: MetalBuffer,
    pub indices: MetalBuffer,
    pub weights: MetalBuffer,
    pub active_experts: MetalBuffer,
    pub expert_offsets: MetalBuffer,
    pub hot_active_experts: MetalBuffer,
    pub hot_expert_offsets: MetalBuffer,
    pub sorted_tokens: MetalBuffer,
    pub sorted_routes: MetalBuffer,
    pub indirect_args: MetalBuffer,
}

impl CtrlScratch {
    fn new(ctx: &MetalContext, text: &TextConfig, max_batch: usize) -> Result<Self, Error> {
        let row_elems = max_batch * text.hidden_size;
        let ctrl_rank = text
            .loop_config
            .as_ref()
            .map_or(1, |looped| looped.gate_rank)
            .max(1);
        Ok(Self {
            in_bf16: ctx.alloc_typed::<u16>(3 * 2 * row_elems)?,
            hidden_f32: ctx.alloc_typed::<f32>(3 * max_batch * ctrl_rank)?,
            blend_f32: ctx.alloc_typed::<f32>(3 * row_elems)?,
        })
    }
}

impl RouterScratch {
    fn new(ctx: &MetalContext, text: &TextConfig, max_batch: usize) -> Result<Self, Error> {
        let routes = max_batch * text.num_experts_per_tok;
        Ok(Self {
            scores: ctx.alloc_typed::<f32>(max_batch * text.n_routed_experts)?,
            biased: ctx.alloc_typed::<f32>(max_batch * text.n_routed_experts)?,
            indices: ctx.alloc_typed::<u32>(routes)?,
            weights: ctx.alloc_typed::<f32>(routes)?,
            active_experts: ctx.alloc_typed::<u32>(text.n_routed_experts)?,
            expert_offsets: ctx.alloc_typed::<u32>(text.n_routed_experts + 1)?,
            hot_active_experts: ctx.alloc_typed::<u32>(text.n_routed_experts)?,
            hot_expert_offsets: ctx.alloc_typed::<u32>(text.n_routed_experts + 1)?,
            sorted_tokens: ctx.alloc_typed::<u32>(routes)?,
            sorted_routes: ctx.alloc_typed::<u32>(routes)?,
            indirect_args: ctx.alloc_typed::<u32>(12)?,
        })
    }
}

pub struct Arena {
    pub max_batch: usize,
    pub hidden: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub r_dim: usize,
    pub inter: usize,
    pub top_k: usize,
    pub token_ids: MetalBuffer,
    pub positions: MetalBuffer,
    pub tree_parents: MetalBuffer,
    pub tree_masks: MetalBuffer,
    pub cur_bf16: MetalBuffer,
    pub cur_f32: MetalBuffer,
    pub blocks_f32: MetalBuffer,
    pub prelude_f32: MetalBuffer,
    pub prelude_blocks_f32: MetalBuffer,
    pub bank_f32: MetalBuffer,
    pub msgs_f32: MetalBuffer,
    pub ctrl: CtrlScratch,
    pub attn_mixed_f32: MetalBuffer,
    pub mlp_mixed_f32: MetalBuffer,
    pub q_normed: MetalBuffer,
    pub k_normed: MetalBuffer,
    pub v_normed: MetalBuffer,
    pub mlp_normed: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub k_raw: MetalBuffer,
    pub v_raw: MetalBuffer,
    pub k_conv: MetalBuffer,
    pub v_conv: MetalBuffer,
    pub r_buf: MetalBuffer,
    pub gate_buf: MetalBuffer,
    pub sinks: MetalBuffer,
    pub dyn_k_w: MetalBuffer,
    pub dyn_v_w: MetalBuffer,
    pub flash_partials: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub o_out: MetalBuffer,
    pub attn_conv_bf16: MetalBuffer,
    pub residual_f32: MetalBuffer,
    pub router: RouterScratch,
    pub act_buf: MetalBuffer,
    pub route_out: MetalBuffer,
    pub moe_out: MetalBuffer,
    pub final_mixed_f32: MetalBuffer,
    pub final_normed: MetalBuffer,
    pub capture_bf16: MetalBuffer,
    pub dummy_bf16: MetalBuffer,
    pub dummy_f32: MetalBuffer,
}

struct ArenaDims {
    hidden: usize,
    q_dim: usize,
    kv_dim: usize,
    r_dim: usize,
    inter: usize,
    top_k: usize,
    routes: usize,
    row_elems: usize,
    dyn_dim: usize,
    flash_elems: usize,
}

impl ArenaDims {
    fn new(text: &TextConfig, max_batch: usize) -> Self {
        Self {
            hidden: text.hidden_size,
            q_dim: text.num_attention_heads * text.head_dim,
            kv_dim: text.num_key_value_heads * text.head_dim,
            r_dim: text.num_attention_heads * text.d_rel,
            inter: text.intermediate_size,
            top_k: text.num_experts_per_tok,
            routes: max_batch * text.num_experts_per_tok,
            row_elems: max_batch * text.hidden_size,
            dyn_dim: text.num_key_value_heads * text.sconv_kernel_size,
            flash_elems: max_batch * text.num_attention_heads * FLASH_SPLITS * (text.head_dim + 2),
        }
    }
}

impl Arena {
    pub fn new(ctx: &MetalContext, text: &TextConfig, max_batch: usize) -> Result<Self, Error> {
        let dim = ArenaDims::new(text, max_batch);
        let alloc_u16 = |count| ctx.alloc_typed::<u16>(count);
        let alloc_f32 = |count| ctx.alloc_typed::<f32>(count);
        let alloc_u32 = |count| ctx.alloc_typed::<u32>(count);
        Ok(Self {
            max_batch,
            hidden: dim.hidden,
            q_dim: dim.q_dim,
            kv_dim: dim.kv_dim,
            r_dim: dim.r_dim,
            inter: dim.inter,
            top_k: dim.top_k,
            token_ids: alloc_u32(max_batch)?,
            positions: alloc_u32(max_batch)?,
            tree_parents: ctx.alloc_typed::<i32>(max_batch)?,
            tree_masks: ctx.alloc_typed::<u64>(max_batch)?,
            cur_bf16: alloc_u16(dim.row_elems)?,
            cur_f32: alloc_f32(dim.row_elems)?,
            blocks_f32: alloc_f32(MAX_BLOCKS * dim.row_elems)?,
            prelude_f32: alloc_f32(dim.row_elems)?,
            prelude_blocks_f32: alloc_f32(MAX_BLOCKS * dim.row_elems)?,
            bank_f32: alloc_f32(MAX_BLOCKS * dim.row_elems)?,
            msgs_f32: alloc_f32(4 * dim.row_elems)?,
            ctrl: CtrlScratch::new(ctx, text, max_batch)?,
            attn_mixed_f32: alloc_f32(3 * dim.row_elems)?,
            mlp_mixed_f32: alloc_f32(dim.row_elems)?,
            q_normed: alloc_u16(dim.row_elems)?,
            k_normed: alloc_u16(dim.row_elems)?,
            v_normed: alloc_u16(dim.row_elems)?,
            mlp_normed: alloc_u16(dim.row_elems)?,
            q_buf: alloc_u16(max_batch * dim.q_dim)?,
            k_raw: alloc_u16(max_batch * dim.kv_dim)?,
            v_raw: alloc_u16(max_batch * dim.kv_dim)?,
            k_conv: alloc_u16(max_batch * dim.kv_dim)?,
            v_conv: alloc_u16(max_batch * dim.kv_dim)?,
            r_buf: alloc_u16(max_batch * dim.r_dim)?,
            gate_buf: alloc_u16(max_batch * dim.q_dim)?,
            sinks: alloc_u16(max_batch * text.num_attention_heads)?,
            dyn_k_w: alloc_u16(max_batch * dim.dyn_dim)?,
            dyn_v_w: alloc_u16(max_batch * dim.dyn_dim)?,
            flash_partials: alloc_f32(dim.flash_elems)?,
            attn_out: alloc_u16(max_batch * dim.q_dim)?,
            o_out: alloc_u16(dim.row_elems)?,
            attn_conv_bf16: alloc_u16(dim.row_elems)?,
            residual_f32: alloc_f32(dim.row_elems)?,
            router: RouterScratch::new(ctx, text, max_batch)?,
            act_buf: alloc_u16(dim.routes * dim.inter)?,
            route_out: alloc_u16(dim.routes * dim.hidden)?,
            moe_out: alloc_u16(dim.row_elems)?,
            final_mixed_f32: alloc_f32(dim.row_elems)?,
            final_normed: alloc_u16(dim.row_elems)?,
            capture_bf16: alloc_u16(MAX_CAPTURES * dim.row_elems)?,
            dummy_bf16: alloc_u16(dim.row_elems)?,
            dummy_f32: alloc_f32(dim.row_elems)?,
        })
    }
}
