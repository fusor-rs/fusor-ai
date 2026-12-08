//! Inkling 2 Mini Metal shader library and compiled compute pipelines.

pub mod params;

use crate::Error;
pub use metal::{CommandBatch, DeviceInfo, MetalBuffer, Pipeline};

const METAL_SOURCE: &str = include_str!("../../metal/inkling.metal");

pub struct Pipelines {
    pub bf16_gemv_rows: Pipeline,
    pub bf16_gemm_tiled: Pipeline,
    pub dfloat11_gemv_rows: Pipeline,
    pub q4_lm_head_scan: Pipeline,
    pub q4_lm_head_filter: Pipeline,
    pub bf16_lm_head_rescore: Pipeline,
    pub fused_attention_residual: Pipeline,
    pub fused_rmsnorm: Pipeline,
    pub fused_message_controller_rmsnorm: Pipeline,
    pub fused_short_conv: Pipeline,
    pub fused_dynamic_short_conv: Pipeline,
    pub fused_qkvr_prep_kv_write: Pipeline,
    pub flash_attn_relbias_sink: Pipeline,
    pub flash_attn_relbias_sink_split: Pipeline,
    pub flash_attn_relbias_sink_merge: Pipeline,
    pub fused_moe_router: Pipeline,
    pub moe_nvfp4_w13_swiglu: Pipeline,
    pub moe_nvfp4_down: Pipeline,
    pub moe_mxfp8_w13_swiglu: Pipeline,
    pub moe_mxfp8_down: Pipeline,
    pub moe_combine_routes: Pipeline,
    pub fused_embed_rmsnorm: Pipeline,
    pub q4_gemv_rows: Pipeline,
    pub fused_cross_pass_messages: Pipeline,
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
        dfloat11_gemv_rows: device.load_pipeline("dfloat11_gemv_rows")?,
        q4_lm_head_scan: device.load_pipeline("q4_lm_head_scan")?,
        q4_lm_head_filter: device.load_pipeline("q4_lm_head_filter")?,
        bf16_lm_head_rescore: device.load_pipeline("bf16_lm_head_rescore")?,
        fused_attention_residual: device.load_pipeline("fused_attention_residual")?,
        fused_rmsnorm: device.load_pipeline("fused_rmsnorm")?,
        fused_message_controller_rmsnorm: device
            .load_pipeline("fused_message_controller_rmsnorm")?,
        fused_short_conv: device.load_pipeline("fused_short_conv")?,
        fused_dynamic_short_conv: device.load_pipeline("fused_dynamic_short_conv")?,
        fused_qkvr_prep_kv_write: device.load_pipeline("fused_qkvr_prep_kv_write")?,
        flash_attn_relbias_sink: device.load_pipeline("flash_attn_relbias_sink")?,
        flash_attn_relbias_sink_split: device.load_pipeline("flash_attn_relbias_sink_split")?,
        flash_attn_relbias_sink_merge: device.load_pipeline("flash_attn_relbias_sink_merge")?,
        fused_moe_router: device.load_pipeline("fused_moe_router")?,
        moe_nvfp4_w13_swiglu: device.load_pipeline("moe_nvfp4_w13_swiglu")?,
        moe_nvfp4_down: device.load_pipeline("moe_nvfp4_down")?,
        moe_mxfp8_w13_swiglu: device.load_pipeline("moe_mxfp8_w13_swiglu")?,
        moe_mxfp8_down: device.load_pipeline("moe_mxfp8_down")?,
        moe_combine_routes: device.load_pipeline("moe_combine_routes")?,
        fused_embed_rmsnorm: device.load_pipeline("fused_embed_rmsnorm")?,
        q4_gemv_rows: device.load_pipeline("q4_gemv_rows")?,
        fused_cross_pass_messages: device.load_pipeline("fused_cross_pass_messages")?,
    })
}
