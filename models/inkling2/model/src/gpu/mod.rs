//! Inkling 2 Mini Metal shader library and compiled compute pipelines.

pub mod params;

use crate::Error;
pub use metal::{CommandBatch, DeviceInfo, MetalBuffer, Pipeline};

const METAL_SOURCE: &str = include_str!("../../metal/inkling.metal");

pub struct Pipelines {
    pub bf16_gemv_rows: Pipeline,
    pub bf16_gemm_tiled: Pipeline,
    pub bf16_split_gemv_rows: Pipeline,
    pub bf16_split_gemm_tiled: Pipeline,
    pub dfloat11_gemv_rows: Pipeline,
    pub dfloat11_gemm_tiled: Pipeline,
    pub lm_head_prep_and_seed: Pipeline,
    pub q4_lm_head_scan_gemv: Pipeline,
    pub q4_lm_head_scan_tiled: Pipeline,
    pub lm_head_tighten_seed: Pipeline,
    pub lm_head_filter_tentative: Pipeline,
    pub lm_head_prep_indirect: Pipeline,
    pub bf16_lm_head_rescore: Pipeline,
    pub bf16_lm_head_full_block: Pipeline,
    pub lm_head_finalize_argmax: Pipeline,
    pub fused_attention_residual: Pipeline,
    pub loop_boundary_transition: Pipeline,
    pub copy_f32_to_bf16: Pipeline,
    pub copy_bf16: Pipeline,
    pub fused_rmsnorm: Pipeline,
    pub ctrl_norm_pair: Pipeline,
    pub ctrl_down_proj: Pipeline,
    pub ctrl_up_blend: Pipeline,
    pub ctrl_rmsnorm_out: Pipeline,
    pub fused_short_conv: Pipeline,
    pub fused_dynamic_short_conv: Pipeline,
    pub fused_qkvr_prep_kv_write: Pipeline,
    pub gqa_flash_attn_split: Pipeline,
    pub flash_attn_relbias_sink_merge: Pipeline,
    pub moe_router_logits: Pipeline,
    pub moe_router_topk_csr: Pipeline,
    pub moe_nvfp4_w13_swiglu: Pipeline,
    pub moe_nvfp4_w13_tc: Pipeline,
    pub moe_nvfp4_down: Pipeline,
    pub moe_nvfp4_down_tc: Pipeline,
    pub moe_mxfp8_w13_swiglu: Pipeline,
    pub moe_mxfp8_w13_tc: Pipeline,
    pub moe_mxfp8_down: Pipeline,
    pub moe_mxfp8_down_tc: Pipeline,
    pub moe_combine_routes: Pipeline,
    pub fused_embed_rmsnorm: Pipeline,
    pub q4_gemv_rows: Pipeline,
    pub fused_cross_pass_messages: Pipeline,
    pub bitwise_decode_parity_probe: Pipeline,
}

pub struct MetalContext {
    device: metal::MetalContext,
    pipelines: Pipelines,
}

impl MetalContext {
    pub fn new() -> Result<Self, Error> {
        let device = metal::MetalContext::with_source(METAL_SOURCE)?;
        let pipelines = compile_pipelines(&device)?;
        Ok(Self { device, pipelines })
    }

    pub fn info(&self) -> &DeviceInfo {
        self.device.info()
    }

    pub fn pipelines(&self) -> &Pipelines {
        &self.pipelines
    }

    pub fn alloc_buffer(&self, bytes: usize) -> Result<MetalBuffer, Error> {
        Ok(self.device.alloc_buffer(bytes)?)
    }

    pub fn alloc_typed<T: Copy>(&self, count: usize) -> Result<MetalBuffer, Error> {
        Ok(self.device.alloc_typed::<T>(count)?)
    }

    pub fn upload_slice<T: Copy>(&self, items: &[T]) -> Result<MetalBuffer, Error> {
        Ok(self.device.upload_slice(items)?)
    }

    pub fn begin_batch(&self) -> Result<CommandBatch<'_>, Error> {
        Ok(self.device.begin_batch()?)
    }
}

fn compile_pipelines(device: &metal::MetalContext) -> Result<Pipelines, Error> {
    Ok(Pipelines {
        bf16_gemv_rows: device.load_pipeline("bf16_gemv_rows")?,
        bf16_gemm_tiled: device.load_pipeline("bf16_gemm_tiled")?,
        bf16_split_gemv_rows: device.load_pipeline("bf16_split_gemv_rows")?,
        bf16_split_gemm_tiled: device.load_pipeline("bf16_split_gemm_tiled")?,
        dfloat11_gemv_rows: device.load_pipeline("dfloat11_gemv_rows")?,
        dfloat11_gemm_tiled: device.load_pipeline("dfloat11_gemm_tiled")?,
        lm_head_prep_and_seed: device.load_pipeline("lm_head_prep_and_seed")?,
        q4_lm_head_scan_gemv: device.load_pipeline("q4_lm_head_scan_gemv")?,
        q4_lm_head_scan_tiled: device.load_pipeline("q4_lm_head_scan_tiled")?,
        lm_head_tighten_seed: device.load_pipeline("lm_head_tighten_seed")?,
        lm_head_filter_tentative: device.load_pipeline("lm_head_filter_tentative")?,
        lm_head_prep_indirect: device.load_pipeline("lm_head_prep_indirect")?,
        bf16_lm_head_rescore: device.load_pipeline("bf16_lm_head_rescore")?,
        bf16_lm_head_full_block: device.load_pipeline("bf16_lm_head_full_block")?,
        lm_head_finalize_argmax: device.load_pipeline("lm_head_finalize_argmax")?,
        fused_attention_residual: device.load_pipeline("fused_attention_residual")?,
        loop_boundary_transition: device.load_pipeline("loop_boundary_transition")?,
        copy_f32_to_bf16: device.load_pipeline("copy_f32_to_bf16")?,
        copy_bf16: device.load_pipeline("copy_bf16")?,
        fused_rmsnorm: device.load_pipeline("fused_rmsnorm")?,
        ctrl_norm_pair: device.load_pipeline("ctrl_norm_pair")?,
        ctrl_down_proj: device.load_pipeline("ctrl_down_proj")?,
        ctrl_up_blend: device.load_pipeline("ctrl_up_blend")?,
        ctrl_rmsnorm_out: device.load_pipeline("ctrl_rmsnorm_out")?,
        fused_short_conv: device.load_pipeline("fused_short_conv")?,
        fused_dynamic_short_conv: device.load_pipeline("fused_dynamic_short_conv")?,
        fused_qkvr_prep_kv_write: device.load_pipeline("fused_qkvr_prep_kv_write")?,
        gqa_flash_attn_split: device.load_pipeline("gqa_flash_attn_split")?,
        flash_attn_relbias_sink_merge: device.load_pipeline("flash_attn_relbias_sink_merge")?,
        moe_router_logits: device.load_pipeline("moe_router_logits")?,
        moe_router_topk_csr: device.load_pipeline("moe_router_topk_csr")?,
        moe_nvfp4_w13_swiglu: device.load_pipeline("moe_nvfp4_w13_swiglu")?,
        moe_nvfp4_w13_tc: device.load_pipeline("moe_nvfp4_w13_tc")?,
        moe_nvfp4_down: device.load_pipeline("moe_nvfp4_down")?,
        moe_nvfp4_down_tc: device.load_pipeline("moe_nvfp4_down_tc")?,
        moe_mxfp8_w13_swiglu: device.load_pipeline("moe_mxfp8_w13_swiglu")?,
        moe_mxfp8_w13_tc: device.load_pipeline("moe_mxfp8_w13_tc")?,
        moe_mxfp8_down: device.load_pipeline("moe_mxfp8_down")?,
        moe_mxfp8_down_tc: device.load_pipeline("moe_mxfp8_down_tc")?,
        moe_combine_routes: device.load_pipeline("moe_combine_routes")?,
        fused_embed_rmsnorm: device.load_pipeline("fused_embed_rmsnorm")?,
        q4_gemv_rows: device.load_pipeline("q4_gemv_rows")?,
        fused_cross_pass_messages: device.load_pipeline("fused_cross_pass_messages")?,
        bitwise_decode_parity_probe: device.load_pipeline("bitwise_decode_parity_probe")?,
    })
}
