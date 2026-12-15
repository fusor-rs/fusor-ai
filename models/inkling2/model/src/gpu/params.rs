//! `#[repr(C)]` parameter blocks matching `metal/inkling.metal` structs verbatim.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmParams {
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub out_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFloat11Params {
    pub top7_packed: u64,
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub k_blocks: u32,
    pub quad_stride: u32,
    pub out_f32: u32,
    pub split0: u32,
    pub split1: u32,
    pub split2: u32,
    pub in_split_row: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LmHeadBatchParams {
    pub seed: u64,
    pub rows: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_tgs: u32,
    pub max_candidates: u32,
    pub softcap: f32,
    pub temperature: f32,
    pub bound_slack: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnResParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub num_blocks: u32,
    pub num_queries: u32,
    pub normalize_values: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoopBoundaryParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub num_blocks: u32,
    pub prelude_blocks: u32,
    pub is_first_pass: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub in_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MessageCtrlParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub rank: u32,
    pub eps: f32,
    pub streams: u32,
    pub x_stride_streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShortConvParams {
    pub rows: u32,
    pub channels: u32,
    pub kernel_size: u32,
    pub use_tree: u32,
    pub add_residual: u32,
    pub record_hist: u32,
    pub stage_boundary: u32,
    pub boundary_block_idx: u32,
    pub round_out_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DynShortConvParams {
    pub rows: u32,
    pub channels: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub kernel_size: u32,
    pub use_tree: u32,
    pub record_hist: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QkvrPrepParams {
    pub rows: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub base_pos: u32,
    pub ring_size: u32,
    pub is_sliding: u32,
    pub has_pos_buf: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FlashAttnSplitParams {
    pub rows: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub sliding_win: u32,
    pub ring_size: u32,
    pub prefix_len: u32,
    pub use_tree: u32,
    pub apply_gate: u32,
    pub has_pos_buf: u32,
    pub num_splits: u32,
    pub kv_capacity: u32,
    pub split_keys: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RouterParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub route_scale: f32,
    pub w13_tgs: u32,
    pub down_tgs: u32,
    pub hot_min_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupedMoeParams {
    pub num_active_experts: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub use_indirect_count: u32,
    pub gate_cap: f32,
    pub up_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CombineRoutesParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmbedParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub eps: f32,
    pub write_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4GemvParams {
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CrossPassParams {
    pub rows: u32,
    pub hidden_size: u32,
    pub bank_len: u32,
    pub bank_pre_normed: u32,
    pub eps: f32,
}
