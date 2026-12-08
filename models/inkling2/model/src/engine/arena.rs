use crate::Error;
use crate::config::TextConfig;
use crate::gpu::{MetalBuffer, MetalContext};

pub const MAX_BLOCKS: usize = 16;
pub const FLASH_SPLITS: usize = 16;

/// Pre-allocated static unified-memory workspace for zero-allocation inference.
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
    pub dyn_w: MetalBuffer,
    pub flash_partials: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub o_out: MetalBuffer,
    pub attn_conv_bf16: MetalBuffer,
    pub residual_f32: MetalBuffer,
    pub router_indices: MetalBuffer,
    pub router_weights: MetalBuffer,
    pub active_experts: MetalBuffer,
    pub expert_offsets: MetalBuffer,
    pub sorted_tokens: MetalBuffer,
    pub sorted_routes: MetalBuffer,
    pub act_buf: MetalBuffer,
    pub route_out: MetalBuffer,
    pub moe_out: MetalBuffer,
    pub final_mixed_f32: MetalBuffer,
    pub final_normed: MetalBuffer,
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
        Ok(Self {
            max_batch,
            hidden: dim.hidden,
            q_dim: dim.q_dim,
            kv_dim: dim.kv_dim,
            r_dim: dim.r_dim,
            inter: dim.inter,
            top_k: dim.top_k,
            token_ids: ctx.alloc_typed::<u32>(max_batch)?,
            positions: ctx.alloc_typed::<u32>(max_batch)?,
            tree_parents: ctx.alloc_typed::<i32>(max_batch)?,
            tree_masks: ctx.alloc_typed::<u64>(max_batch)?,
            cur_bf16: ctx.alloc_typed::<u16>(dim.row_elems)?,
            cur_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
            blocks_f32: ctx.alloc_typed::<f32>(MAX_BLOCKS * dim.row_elems)?,
            prelude_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
            prelude_blocks_f32: ctx.alloc_typed::<f32>(MAX_BLOCKS * dim.row_elems)?,
            bank_f32: ctx.alloc_typed::<f32>(MAX_BLOCKS * dim.row_elems)?,
            msgs_f32: ctx.alloc_typed::<f32>(4 * dim.row_elems)?,
            attn_mixed_f32: ctx.alloc_typed::<f32>(3 * dim.row_elems)?,
            mlp_mixed_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
            q_normed: ctx.alloc_typed::<u16>(dim.row_elems)?,
            k_normed: ctx.alloc_typed::<u16>(dim.row_elems)?,
            v_normed: ctx.alloc_typed::<u16>(dim.row_elems)?,
            mlp_normed: ctx.alloc_typed::<u16>(dim.row_elems)?,
            q_buf: ctx.alloc_typed::<u16>(max_batch * dim.q_dim)?,
            k_raw: ctx.alloc_typed::<u16>(max_batch * dim.kv_dim)?,
            v_raw: ctx.alloc_typed::<u16>(max_batch * dim.kv_dim)?,
            k_conv: ctx.alloc_typed::<u16>(max_batch * dim.kv_dim)?,
            v_conv: ctx.alloc_typed::<u16>(max_batch * dim.kv_dim)?,
            r_buf: ctx.alloc_typed::<u16>(max_batch * dim.r_dim)?,
            gate_buf: ctx.alloc_typed::<u16>(max_batch * dim.q_dim)?,
            sinks: ctx.alloc_typed::<u16>(max_batch * text.num_attention_heads)?,
            dyn_w: ctx.alloc_typed::<u16>(max_batch * dim.dyn_dim)?,
            flash_partials: ctx.alloc_typed::<f32>(dim.flash_elems)?,
            attn_out: ctx.alloc_typed::<u16>(max_batch * dim.q_dim)?,
            o_out: ctx.alloc_typed::<u16>(dim.row_elems)?,
            attn_conv_bf16: ctx.alloc_typed::<u16>(dim.row_elems)?,
            residual_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
            router_indices: ctx.alloc_typed::<u32>(dim.routes)?,
            router_weights: ctx.alloc_typed::<f32>(dim.routes)?,
            active_experts: ctx.alloc_typed::<u32>(text.n_routed_experts)?,
            expert_offsets: ctx.alloc_typed::<u32>(text.n_routed_experts + 1)?,
            sorted_tokens: ctx.alloc_typed::<u32>(dim.routes)?,
            sorted_routes: ctx.alloc_typed::<u32>(dim.routes)?,
            act_buf: ctx.alloc_typed::<u16>(dim.routes * dim.inter)?,
            route_out: ctx.alloc_typed::<u16>(dim.routes * dim.hidden)?,
            moe_out: ctx.alloc_typed::<u16>(dim.row_elems)?,
            final_mixed_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
            final_normed: ctx.alloc_typed::<u16>(dim.row_elems)?,
            dummy_bf16: ctx.alloc_typed::<u16>(dim.row_elems)?,
            dummy_f32: ctx.alloc_typed::<f32>(dim.row_elems)?,
        })
    }
}

/// Groups `(token, slot)` routes by `expert_id` into CSR arrays directly in
/// unified memory so each active expert's weights are streamed once per layer.
pub fn build_expert_csr(arena: &mut Arena, m_rows: usize, num_experts: usize) -> usize {
    let total_routes = m_rows * arena.top_k;
    let indices = &arena.router_indices.as_slice::<u32>()[..total_routes];
    let mut counts = vec![0u32; num_experts];
    for &expert in indices {
        counts[expert as usize] += 1;
    }

    let mut active_count = 0usize;
    let mut expert_to_active = vec![usize::MAX; num_experts];
    let mut running = 0u32;
    {
        let active_out = arena.active_experts.as_slice_mut::<u32>();
        let offsets_out = arena.expert_offsets.as_slice_mut::<u32>();
        for (expert, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            expert_to_active[expert] = active_count;
            active_out[active_count] = expert as u32;
            offsets_out[active_count] = running;
            running += count;
            active_count += 1;
        }
        offsets_out[active_count] = running;
    }

    let mut cursor = arena.expert_offsets.as_slice::<u32>()[..active_count].to_vec();
    let indices_copy = indices.to_vec();
    let tokens_out = arena.sorted_tokens.as_slice_mut::<u32>();
    let routes_out = arena.sorted_routes.as_slice_mut::<u32>();
    for (route_idx, &expert) in indices_copy.iter().enumerate() {
        let active_idx = expert_to_active[expert as usize];
        let pos = cursor[active_idx] as usize;
        cursor[active_idx] += 1;
        tokens_out[pos] = (route_idx / arena.top_k) as u32;
        routes_out[pos] = route_idx as u32;
    }
    active_count
}
