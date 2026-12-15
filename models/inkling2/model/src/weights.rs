//! Zero-copy `.safetensors` mmap loader, Inkling 2 Mini tensor sanitizer,
//! DFloat11 / NVFP4 / MXFP8 GPU weight packing, and deterministic synthetic
//! weight builder for parity tests and local Metal GPU benchmarks.

use crate::Error;
use crate::config::{ModelConfig, MtpConfig, TextConfig};
use crate::dfloat11::{DFloat11Host, DFloat11Matrix, GemvTarget, SplitTarget};
use crate::float16::{bf16_to_f32, f32_to_bf16};
use crate::gpu::params::DFloat11Params;
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use crate::lm_head::{ExactLmHead, QuantizedShadow};
use crate::mmap::MappedFile;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

/// Read-only memory-mapped `.safetensors` file.
pub struct MappedSafetensors {
    file: MappedFile,
    data_offset: usize,
    tensors: HashMap<String, TensorMeta>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

impl MappedSafetensors {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = MappedFile::open(path)?;
        let bytes = file.as_bytes();
        if bytes.len() < 8 {
            return Err(Error::Safetensors(format!(
                "{} is shorter than 8-byte header",
                path.display()
            )));
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| Error::Safetensors("invalid safetensors header length".to_owned()))?;
        let raw_map: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..data_offset])
                .map_err(|source| Error::json(path, source))?;
        let mut tensors = HashMap::new();
        for (name, value) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let info: TensorMeta = serde_json::from_value(value)
                .map_err(|error| Error::Safetensors(format!("{name}: {error}")))?;
            tensors.insert(name, info);
        }
        Ok(Self {
            file,
            data_offset,
            tensors,
        })
    }

    pub fn get_bytes(&self, name: &str) -> Option<(&TensorMeta, &[u8])> {
        let meta = self.tensors.get(name)?;
        let start = self.data_offset + meta.data_offsets[0];
        let end = self.data_offset + meta.data_offsets[1];
        let data = self.file.as_bytes().get(start..end)?;
        Some((meta, data))
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}

/// Collection of sharded or single `.safetensors` files in a checkpoint folder.
pub struct CheckpointFiles {
    shards: Vec<MappedSafetensors>,
    index: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct ShardedIndex {
    weight_map: BTreeMap<String, String>,
}

impl CheckpointFiles {
    pub fn open_folder(folder: &Path) -> Result<Self, Error> {
        let index_path = folder.join("model.safetensors.index.json");
        let mut shard_paths = Vec::new();
        if index_path.is_file() {
            let text =
                fs::read_to_string(&index_path).map_err(|source| Error::io(&index_path, source))?;
            let parsed: ShardedIndex =
                serde_json::from_str(&text).map_err(|source| Error::json(&index_path, source))?;
            let mut unique: Vec<String> = parsed.weight_map.into_values().collect();
            unique.sort();
            unique.dedup();
            for name in unique {
                shard_paths.push(folder.join(name));
            }
        } else {
            let single = folder.join("model.safetensors");
            if !single.is_file() {
                return Err(Error::Safetensors(format!(
                    "no model.safetensors or index in {}",
                    folder.display()
                )));
            }
            shard_paths.push(single);
        }
        let mtp_path = folder.join("mtp.safetensors");
        if mtp_path.is_file() {
            shard_paths.push(mtp_path);
        }
        Self::open_files(&shard_paths)
    }

    fn open_files(paths: &[PathBuf]) -> Result<Self, Error> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for path in paths {
            let shard_id = shards.len();
            let mapped = MappedSafetensors::open(path)?;
            for name in mapped.names() {
                index.insert(name.to_owned(), shard_id);
            }
            shards.push(mapped);
        }
        Ok(Self { shards, index })
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorMeta, &[u8]), Error> {
        let shard_id = *self
            .index
            .get(name)
            .ok_or_else(|| Error::Safetensors(format!("missing tensor {name}")))?;
        self.shards[shard_id]
            .get_bytes(name)
            .ok_or_else(|| Error::Safetensors(format!("corrupt offset for {name}")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
}

const RAW_BF16_WORKING_SET_MIN: u64 = 24 * 1024 * 1024 * 1024;

/// Returns whether raw BF16 dense attention projections are active on `ctx`.
/// Enabled automatically when Metal's recommended working set is at least 24 GiB
/// (or overridden via `INKLING_DENSE_BF16=0|1`).
pub fn prefers_raw_bf16_dense(ctx: &MetalContext) -> bool {
    if let Ok(val) = std::env::var("INKLING_DENSE_BF16") {
        return val != "0";
    }
    ctx.info().recommended_working_set >= RAW_BF16_WORKING_SET_MIN
}

pub enum DenseBackend {
    Bf16(MetalBuffer),
    DFloat11(DFloat11Matrix),
}

/// Lossless dense projection backed either by raw `BF16` (`16.0` bits/wt on
/// `>= 24 GiB` working-set Macs) or `DF11-BP3` (`~11.4` bits/wt).
pub struct DenseProjection {
    pub out_dim: usize,
    pub in_dim: usize,
    pub backend: DenseBackend,
    pub bits_per_weight: f64,
}

impl DenseProjection {
    pub fn from_bf16(
        ctx: &MetalContext,
        data: &[u16],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, Error> {
        if prefers_raw_bf16_dense(ctx) {
            Self::from_raw_bf16(ctx, data, out_dim, in_dim)
        } else {
            Self::from_dfloat11(ctx, data, out_dim, in_dim)
        }
    }

    pub fn from_raw_bf16(
        ctx: &MetalContext,
        data: &[u16],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, Error> {
        assert_eq!(data.len(), out_dim * in_dim);
        Ok(Self {
            out_dim,
            in_dim,
            backend: DenseBackend::Bf16(ctx.upload_slice(data)?),
            bits_per_weight: 16.0,
        })
    }

    pub fn from_dfloat11(
        ctx: &MetalContext,
        data: &[u16],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, Error> {
        let host = DFloat11Host::encode(data, out_dim, in_dim);
        let bits_per_weight = host.bits_per_weight();
        let dfloat11 = host.upload(ctx)?;
        Ok(Self {
            out_dim,
            in_dim,
            backend: DenseBackend::DFloat11(dfloat11),
            bits_per_weight,
        })
    }

    pub fn encode_gemv(
        &self,
        ctx: &MetalContext,
        batch: &mut CommandBatch<'_>,
        target: &GemvTarget<'_>,
    ) {
        self.encode_split(
            ctx,
            batch,
            &SplitTarget {
                in0: target.input_bf16,
                in1: target.input_bf16,
                outs: [
                    target.out_bf16,
                    target.out_bf16,
                    target.out_bf16,
                    target.out_bf16,
                ],
                dummy_f32: target.out_f32,
                rows: target.rows,
                splits: [0, 0, 0],
                in_split_row: 0,
                write_f32: target.write_f32,
            },
        );
    }

    pub(crate) fn encode_split(
        &self,
        ctx: &MetalContext,
        batch: &mut CommandBatch<'_>,
        target: &SplitTarget<'_>,
    ) {
        match &self.backend {
            DenseBackend::DFloat11(mat) => mat.encode_split(ctx, batch, target),
            DenseBackend::Bf16(w_buf) => self.encode_raw_bf16_split(ctx, batch, w_buf, target),
        }
    }

    fn encode_raw_bf16_split(
        &self,
        ctx: &MetalContext,
        batch: &mut CommandBatch<'_>,
        w_buf: &MetalBuffer,
        target: &SplitTarget<'_>,
    ) {
        let params = DFloat11Params {
            top7_packed: 0,
            rows: target.rows as u32,
            cols: self.out_dim as u32,
            inner: self.in_dim as u32,
            k_blocks: 0,
            quad_stride: 0,
            out_f32: u32::from(target.write_f32),
            split0: target.splits[0],
            split1: target.splits[1],
            split2: target.splits[2],
            in_split_row: target.in_split_row,
        };
        let use_tiled = target.rows >= 9
            && (target.in_split_row == 0 || target.in_split_row.is_multiple_of(32));
        batch.set_pipeline(if use_tiled {
            &ctx.pipelines().bf16_split_gemm_tiled
        } else {
            &ctx.pipelines().bf16_split_gemv_rows
        });
        batch.set_buffer(0, target.in0, 0);
        batch.set_buffer(1, target.in1, 0);
        batch.set_buffer(2, w_buf, 0);
        batch.set_buffer(3, target.outs[0], 0);
        batch.set_buffer(4, target.outs[1], 0);
        batch.set_buffer(5, target.outs[2], 0);
        batch.set_buffer(6, target.outs[3], 0);
        batch.set_buffer(7, target.dummy_f32, 0);
        batch.set_bytes(8, &params);
        if use_tiled {
            batch.dispatch(
                [
                    (self.out_dim as u32).div_ceil(32),
                    (target.rows as u32).div_ceil(16),
                    1,
                ],
                [128, 1, 1],
            );
        } else {
            batch.dispatch([(self.out_dim as u32).div_ceil(8), 1, 1], [64, 1, 1]);
        }
    }
}

pub enum ConvWeights {
    Static {
        weight: MetalBuffer,
    },
    Dynamic {
        static_weight: MetalBuffer,
        weight_proj: MetalBuffer,
    },
}

pub struct AttentionWeights {
    pub qrgs_proj: DenseProjection,
    pub kv_proj: DenseProjection,
    pub o_proj: DenseProjection,
    pub q_scale: MetalBuffer,
    pub rel_scale: MetalBuffer,
    // Transposed to `[rel_extent, d_rel]` BF16 for coalesced 32-byte reads per distance.
    pub rel_proj: MetalBuffer,
    pub k_sconv: ConvWeights,
    pub v_sconv: ConvWeights,
}

pub struct MessageControllerWeights {
    pub down_weight: MetalBuffer,
    // Transposed to `[rank, D]` BF16 for coalesced reads across 256 threads.
    pub forget_weight: MetalBuffer,
    pub gain_weight: MetalBuffer,
}

pub enum ExpertWeights {
    Nvfp4 {
        w_gate_up: MetalBuffer,
        s_gate_up: MetalBuffer,
        gs_gate: MetalBuffer,
        gs_up: MetalBuffer,
        w_down: MetalBuffer,
        s_down: MetalBuffer,
        gs_down: MetalBuffer,
    },
    Mxfp8 {
        w_gate_up: MetalBuffer,
        s_gate_up: MetalBuffer,
        w_down: MetalBuffer,
        s_down: MetalBuffer,
    },
}

pub struct MoeWeights {
    pub gate_weight: MetalBuffer,             // [E, D] FP32
    pub e_score_correction_bias: MetalBuffer, // [E] FP32
    pub experts: ExpertWeights,
}

pub enum LayerNorms {
    Sliding {
        input: MetalBuffer,
        post_attn: MetalBuffer,
    },
    Global {
        q_input: MetalBuffer,
        k_input: MetalBuffer,
        v_input: MetalBuffer,
        post_attn: MetalBuffer,
    },
}

pub struct LayerControllers {
    pub qkv: MessageControllerWeights,
    pub qkv_gamma: MetalBuffer,
    pub mlp: MessageControllerWeights,
}

pub struct LayerWeights {
    pub is_sliding: bool,
    pub is_block_boundary: bool,
    pub attn_res_query: Option<MetalBuffer>, // [1 or 3, D] FP32
    pub mlp_res_query: MetalBuffer,          // [D] FP32
    pub norms: LayerNorms,
    pub attn: AttentionWeights,
    pub attn_sconv: MetalBuffer, // [D, 4] BF16
    pub mlp_sconv: MetalBuffer,  // [D, 4] BF16
    pub controllers: Option<LayerControllers>,
    pub moe: MoeWeights,
}

/// Quantized DSpark drafter weights (`mtp.safetensors`):
/// Uses Q4_0 for the 103 MB folded Markov head and 4-bit draft `lm_head` so
/// drafting runs in ~2 ms while target verification preserves 100% exactness.
pub struct DSparkWeights {
    pub config: MtpConfig,
    pub fuse_weight: Vec<f32>, // [num_layers + 1, num_taps]
    pub mask_embed: Vec<f32>,  // [D]
    pub markov_w1: Vec<f32>,   // [V, rank] (or compressed on demand)
    pub fold_q4_weights: MetalBuffer,
    pub fold_q4_scales: MetalBuffer,
    pub fold_bias: MetalBuffer,
}

pub struct ModelWeights {
    pub config: ModelConfig,
    pub embed_tokens: MetalBuffer,            // [V, D] BF16
    pub embed_norm: MetalBuffer,              // [D] BF16
    pub layers: Vec<LayerWeights>,            // 24 physical layers
    pub message_queries: Option<MetalBuffer>, // [core_len, 4, D] FP32
    pub final_input_query: MetalBuffer,       // [D] FP32
    pub final_norm: MetalBuffer,              // [D] BF16
    pub lm_head: ExactLmHead,
    pub dspark: Option<DSparkWeights>,
    pub mean_dfloat11_bpw: f64,
}

pub type HostController = (Vec<u16>, Vec<u16>, Vec<u16>);

/// Pure-CPU host copy of weights used both for uploading to GPU and for the
/// independent CPU FP32 mathematical reference model.
pub struct HostLayer {
    pub is_sliding: bool,
    pub is_block_boundary: bool,
    pub attn_res_query: Option<Vec<f32>>,
    pub mlp_res_query: Vec<f32>,
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    pub v_norm: Vec<u16>,
    pub post_attn_norm: Vec<u16>,
    pub q_proj: Vec<u16>,
    pub k_proj: Vec<u16>,
    pub v_proj: Vec<u16>,
    pub r_proj: Vec<u16>,
    pub gate_proj: Vec<u16>,
    pub o_proj: Vec<u16>,
    pub sink_proj: Vec<u16>,
    pub q_scale: Vec<u16>,
    pub rel_scale: Vec<u16>,
    pub rel_proj: Vec<u16>,
    pub k_sconv_static: Vec<u16>,
    pub k_sconv_proj: Option<Vec<u16>>,
    pub v_sconv_static: Vec<u16>,
    pub v_sconv_proj: Option<Vec<u16>>,
    pub attn_sconv: Vec<u16>,
    pub mlp_sconv: Vec<u16>,
    pub controllers: Option<[HostController; 4]>,
    pub router_weight: Vec<f32>,
    pub router_bias: Vec<f32>,
    pub experts: HostExperts,
}

pub enum HostExperts {
    Nvfp4 {
        w_gate: Vec<u8>,
        s_gate: Vec<u8>,
        gs_gate: Vec<f32>,
        w_up: Vec<u8>,
        s_up: Vec<u8>,
        gs_up: Vec<f32>,
        w_down: Vec<u8>,
        s_down: Vec<u8>,
        gs_down: Vec<f32>,
    },
    Mxfp8 {
        w_gate: Vec<u8>,
        s_gate: Vec<u8>,
        w_up: Vec<u8>,
        s_up: Vec<u8>,
        w_down: Vec<u8>,
        s_down: Vec<u8>,
    },
}

pub struct HostModel {
    pub config: ModelConfig,
    pub embed_tokens: Vec<u16>,
    pub embed_norm: Vec<u16>,
    pub layers: Vec<HostLayer>,
    pub message_queries: Option<Vec<f32>>,
    pub final_input_query: Vec<f32>,
    pub final_norm: Vec<u16>,
    pub lm_head: Vec<u16>,
}

impl ModelWeights {
    /// Loads a native Hugging Face Inkling 2 Mini checkpoint folder directly,
    /// streaming one layer at a time to avoid duplicating multi-GB host buffers.
    pub fn load_checkpoint(ctx: &MetalContext, folder: &Path) -> Result<Self, Error> {
        let config = ModelConfig::load(folder)?;
        let files = CheckpointFiles::open_folder(folder)?;
        let text = &config.text_config;
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        let mut bpw_sum = 0.0f64;
        let mut bpw_count = 0usize;
        for layer_idx in 0..text.num_hidden_layers {
            let host_layer = load_checkpoint_layer(&files, text, layer_idx)?;
            let uploaded = upload_layer(ctx, text, &host_layer)?;
            bpw_sum += uploaded.attn.qrgs_proj.bits_per_weight
                + uploaded.attn.kv_proj.bits_per_weight
                + uploaded.attn.o_proj.bits_per_weight;
            bpw_count += 3;
            layers.push(uploaded);
        }
        let message_queries = if text.loop_config.is_some() {
            Some(ctx.upload_slice(&load_message_queries(&files, text.hidden_size)?)?)
        } else {
            None
        };
        let embed_tokens = ctx.upload_slice(&read_bf16(&files, "model.llm.embed.weight")?)?;
        let embed_norm = ctx.upload_slice(&read_bf16(&files, "model.llm.embed_norm.weight")?)?;
        let final_input_query =
            ctx.upload_slice(&read_f32(&files, "model.llm.attn_res.output_query")?)?;
        let final_norm = ctx.upload_slice(&read_bf16(&files, "model.llm.norm.weight")?)?;
        let lm_raw = read_bf16(&files, "model.llm.unembed.weight")?;
        let unpadded = text.unpadded_vocab();
        let lm_head = ExactLmHead::from_bf16(
            ctx,
            &lm_raw[..unpadded * text.hidden_size],
            unpadded,
            text.hidden_size,
        )?;
        let dspark = match &config.mtp_config {
            Some(mtp) if files.has("mtp.mask_embed") || files.has("model.mtp.mask_embed") => {
                Some(load_dspark_weights(ctx, mtp, &files, &lm_raw)?)
            }
            _ => None,
        };
        Ok(Self {
            config,
            embed_tokens,
            embed_norm,
            layers,
            message_queries,
            final_input_query,
            final_norm,
            lm_head,
            dspark,
            mean_dfloat11_bpw: bpw_sum / bpw_count.max(1) as f64,
        })
    }

    pub fn from_host(ctx: &MetalContext, host: &HostModel) -> Result<Self, Error> {
        let text = &host.config.text_config;
        let mut layers = Vec::with_capacity(host.layers.len());
        let mut bpw_sum = 0.0f64;
        let mut bpw_count = 0usize;

        for layer in &host.layers {
            let uploaded = upload_layer(ctx, text, layer)?;
            bpw_sum += uploaded.attn.qrgs_proj.bits_per_weight
                + uploaded.attn.kv_proj.bits_per_weight
                + uploaded.attn.o_proj.bits_per_weight;
            bpw_count += 3;
            layers.push(uploaded);
        }
        let message_queries = host
            .message_queries
            .as_ref()
            .map(|queries| ctx.upload_slice(queries))
            .transpose()?;
        let unpadded = text.unpadded_vocab();
        let lm_slice = &host.lm_head[..unpadded * text.hidden_size];
        Ok(Self {
            config: host.config.clone(),
            embed_tokens: ctx.upload_slice(&host.embed_tokens)?,
            embed_norm: ctx.upload_slice(&host.embed_norm)?,
            layers,
            message_queries,
            final_input_query: ctx.upload_slice(&host.final_input_query)?,
            final_norm: ctx.upload_slice(&host.final_norm)?,
            lm_head: ExactLmHead::from_bf16(ctx, lm_slice, unpadded, text.hidden_size)?,
            dspark: None,
            mean_dfloat11_bpw: bpw_sum / bpw_count.max(1) as f64,
        })
    }
}

fn upload_layer(
    ctx: &MetalContext,
    text: &TextConfig,
    layer: &HostLayer,
) -> Result<LayerWeights, Error> {
    let q_dim = text.num_attention_heads * text.head_dim;
    let kv_dim = text.num_key_value_heads * text.head_dim;
    let r_dim = text.num_attention_heads * text.d_rel;
    let hidden = text.hidden_size;

    let mut qrgs = Vec::with_capacity((2 * q_dim + r_dim + text.num_attention_heads) * hidden);
    qrgs.extend_from_slice(&layer.q_proj);
    qrgs.extend_from_slice(&layer.gate_proj);
    qrgs.extend_from_slice(&layer.r_proj);
    qrgs.extend_from_slice(&layer.sink_proj);

    let mut kv = Vec::with_capacity(2 * kv_dim * hidden);
    kv.extend_from_slice(&layer.k_proj);
    kv.extend_from_slice(&layer.v_proj);

    let rel_t = transpose_u16(&layer.rel_proj, text.d_rel, text.rel_extent);
    let attn = AttentionWeights {
        qrgs_proj: DenseProjection::from_bf16(
            ctx,
            &qrgs,
            2 * q_dim + r_dim + text.num_attention_heads,
            hidden,
        )?,
        kv_proj: DenseProjection::from_bf16(ctx, &kv, 2 * kv_dim, hidden)?,
        o_proj: DenseProjection::from_bf16(ctx, &layer.o_proj, hidden, q_dim)?,
        q_scale: ctx.upload_slice(&layer.q_scale)?,
        rel_scale: ctx.upload_slice(&layer.rel_scale)?,
        rel_proj: ctx.upload_slice(&rel_t)?,
        k_sconv: upload_conv(ctx, &layer.k_sconv_static, layer.k_sconv_proj.as_deref())?,
        v_sconv: upload_conv(ctx, &layer.v_sconv_static, layer.v_sconv_proj.as_deref())?,
    };
    let norms = upload_norms(ctx, layer)?;
    let controllers = match &layer.controllers {
        Some(ctrls) => Some(upload_layer_controllers(ctx, layer, ctrls, hidden)?),
        None => None,
    };
    Ok(LayerWeights {
        is_sliding: layer.is_sliding,
        is_block_boundary: layer.is_block_boundary,
        attn_res_query: layer
            .attn_res_query
            .as_ref()
            .map(|query| ctx.upload_slice(query))
            .transpose()?,
        mlp_res_query: ctx.upload_slice(&layer.mlp_res_query)?,
        norms,
        attn,
        attn_sconv: ctx.upload_slice(&layer.attn_sconv)?,
        mlp_sconv: ctx.upload_slice(&layer.mlp_sconv)?,
        controllers,
        moe: MoeWeights {
            gate_weight: ctx.upload_slice(&layer.router_weight)?,
            e_score_correction_bias: ctx.upload_slice(&layer.router_bias)?,
            experts: upload_experts(ctx, &layer.experts)?,
        },
    })
}

fn upload_norms(ctx: &MetalContext, layer: &HostLayer) -> Result<LayerNorms, Error> {
    if layer.is_sliding {
        return Ok(LayerNorms::Sliding {
            input: ctx.upload_slice(&layer.q_norm)?,
            post_attn: ctx.upload_slice(&layer.post_attn_norm)?,
        });
    }
    Ok(LayerNorms::Global {
        q_input: ctx.upload_slice(&layer.q_norm)?,
        k_input: ctx.upload_slice(&layer.k_norm)?,
        v_input: ctx.upload_slice(&layer.v_norm)?,
        post_attn: ctx.upload_slice(&layer.post_attn_norm)?,
    })
}

fn transpose_u16(matrix: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = matrix[row * cols + col];
        }
    }
    out
}

pub(crate) fn interleave_chunks(left: &[u8], right: &[u8], chunk: usize) -> Vec<u8> {
    assert_eq!(left.len(), right.len());
    let mut out = Vec::with_capacity(left.len() * 2);
    for (lc, rc) in left.chunks_exact(chunk).zip(right.chunks_exact(chunk)) {
        out.extend_from_slice(lc);
        out.extend_from_slice(rc);
    }
    out
}

fn upload_conv(
    ctx: &MetalContext,
    static_w: &[u16],
    proj_w: Option<&[u16]>,
) -> Result<ConvWeights, Error> {
    match proj_w {
        None => Ok(ConvWeights::Static {
            weight: ctx.upload_slice(static_w)?,
        }),
        Some(proj) => Ok(ConvWeights::Dynamic {
            static_weight: ctx.upload_slice(static_w)?,
            weight_proj: ctx.upload_slice(proj)?,
        }),
    }
}

fn upload_layer_controllers(
    ctx: &MetalContext,
    layer: &HostLayer,
    ctrls: &[HostController; 4],
    hidden: usize,
) -> Result<LayerControllers, Error> {
    let rank = ctrls[0].1.len() / hidden;
    let mut down = Vec::with_capacity(3 * ctrls[0].0.len());
    let mut forget = Vec::with_capacity(3 * rank * hidden);
    let mut gain = Vec::with_capacity(3 * rank * hidden);
    for ctrl in &ctrls[0..3] {
        down.extend_from_slice(&ctrl.0);
        forget.extend_from_slice(&transpose_u16(&ctrl.1, hidden, rank));
        gain.extend_from_slice(&transpose_u16(&ctrl.2, hidden, rank));
    }
    let mut qkv_gamma = Vec::with_capacity(3 * hidden);
    qkv_gamma.extend_from_slice(&layer.q_norm);
    qkv_gamma.extend_from_slice(&layer.k_norm);
    qkv_gamma.extend_from_slice(&layer.v_norm);
    Ok(LayerControllers {
        qkv: MessageControllerWeights {
            down_weight: ctx.upload_slice(&down)?,
            forget_weight: ctx.upload_slice(&forget)?,
            gain_weight: ctx.upload_slice(&gain)?,
        },
        qkv_gamma: ctx.upload_slice(&qkv_gamma)?,
        mlp: upload_controller(ctx, &ctrls[3], hidden)?,
    })
}

fn upload_controller(
    ctx: &MetalContext,
    ctrl: &(Vec<u16>, Vec<u16>, Vec<u16>),
    hidden: usize,
) -> Result<MessageControllerWeights, Error> {
    let rank = ctrl.1.len() / hidden;
    let forget_t = transpose_u16(&ctrl.1, hidden, rank);
    let gain_t = transpose_u16(&ctrl.2, hidden, rank);
    Ok(MessageControllerWeights {
        down_weight: ctx.upload_slice(&ctrl.0)?,
        forget_weight: ctx.upload_slice(&forget_t)?,
        gain_weight: ctx.upload_slice(&gain_t)?,
    })
}

fn upload_experts(ctx: &MetalContext, experts: &HostExperts) -> Result<ExpertWeights, Error> {
    match experts {
        HostExperts::Nvfp4 {
            w_gate,
            s_gate,
            gs_gate,
            w_up,
            s_up,
            gs_up,
            w_down,
            s_down,
            gs_down,
        } => Ok(ExpertWeights::Nvfp4 {
            w_gate_up: ctx.upload_slice(&interleave_chunks(w_gate, w_up, 8))?,
            s_gate_up: ctx.upload_slice(&interleave_chunks(s_gate, s_up, 1))?,
            gs_gate: ctx.upload_slice(gs_gate)?,
            gs_up: ctx.upload_slice(gs_up)?,
            w_down: ctx.upload_slice(w_down)?,
            s_down: ctx.upload_slice(s_down)?,
            gs_down: ctx.upload_slice(gs_down)?,
        }),
        HostExperts::Mxfp8 {
            w_gate,
            s_gate,
            w_up,
            s_up,
            w_down,
            s_down,
        } => Ok(ExpertWeights::Mxfp8 {
            w_gate_up: ctx.upload_slice(&interleave_chunks(w_gate, w_up, 8))?,
            s_gate_up: ctx.upload_slice(&interleave_chunks(s_gate, s_up, 1))?,
            w_down: ctx.upload_slice(w_down)?,
            s_down: ctx.upload_slice(s_down)?,
        }),
    }
}

fn read_bf16(files: &CheckpointFiles, name: &str) -> Result<Vec<u16>, Error> {
    let (meta, bytes) = files.tensor(name)?;
    match meta.dtype.as_str() {
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect()),
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|quad| f32_to_bf16(f32::from_le_bytes(*quad)))
            .collect()),
        other => Err(Error::Safetensors(format!(
            "{name}: unexpected dtype {other}"
        ))),
    }
}

fn read_f32(files: &CheckpointFiles, name: &str) -> Result<Vec<f32>, Error> {
    let (meta, bytes) = files.tensor(name)?;
    match meta.dtype.as_str() {
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|quad| f32::from_le_bytes(*quad))
            .collect()),
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16_to_f32(u16::from_le_bytes(*pair)))
            .collect()),
        other => Err(Error::Safetensors(format!(
            "{name}: unexpected dtype {other}"
        ))),
    }
}

fn load_message_queries(files: &CheckpointFiles, width: usize) -> Result<Vec<f32>, Error> {
    let attn_mlp = read_f32(files, "model.llm.middle_cycle_cross_pass_queries")?;
    let kv = read_f32(files, "model.llm.middle_cycle_cross_pass_kv_queries")?;
    let core_len = attn_mlp.len() / (2 * width);
    let mut out = Vec::with_capacity(core_len * 4 * width);
    for layer in 0..core_len {
        let am_base = layer * 2 * width;
        let kv_base = layer * 2 * width;
        out.extend_from_slice(&attn_mlp[am_base..am_base + width]);
        out.extend_from_slice(&kv[kv_base..kv_base + 2 * width]);
        out.extend_from_slice(&attn_mlp[am_base + width..am_base + 2 * width]);
    }
    Ok(out)
}

fn load_checkpoint_layer(
    files: &CheckpointFiles,
    text: &TextConfig,
    layer_idx: usize,
) -> Result<HostLayer, Error> {
    let base = format!("model.llm.layers.{layer_idx}");
    let is_sliding = text.is_sliding(layer_idx);
    let attn_res_query = (layer_idx > 0)
        .then(|| {
            read_f32(
                files,
                &format!("model.llm.attn_res.attn_queries.{}", layer_idx - 1),
            )
        })
        .transpose()?;
    let (q_norm, k_norm, v_norm) = load_layer_norms(files, &base, is_sliding)?;
    let (k_sconv_static, k_sconv_proj) = load_conv_pair(files, &base, "k_sconv", is_sliding)?;
    let (v_sconv_static, v_sconv_proj) = load_conv_pair(files, &base, "v_sconv", is_sliding)?;
    let controllers = text
        .is_core_layer(layer_idx)
        .then(|| {
            Ok::<_, Error>([
                load_ctrl(files, &base, "attn")?,
                load_ctrl(files, &base, "k")?,
                load_ctrl(files, &base, "v")?,
                load_ctrl(files, &base, "mlp")?,
            ])
        })
        .transpose()?;
    Ok(HostLayer {
        is_sliding,
        is_block_boundary: layer_idx.is_multiple_of(text.n_layers_per_attn_res_block),
        attn_res_query,
        mlp_res_query: read_f32(
            files,
            &format!("model.llm.attn_res.mlp_queries.{layer_idx}"),
        )?,
        q_norm,
        k_norm,
        v_norm,
        post_attn_norm: read_bf16(files, &format!("{base}.mlp_norm.weight"))?,
        q_proj: read_bf16(files, &format!("{base}.attn.wq_du.weight"))?,
        k_proj: read_bf16(files, &format!("{base}.attn.wk_dv.weight"))?,
        v_proj: read_bf16(files, &format!("{base}.attn.wv_dv.weight"))?,
        r_proj: read_bf16(files, &format!("{base}.attn.wr_du.weight"))?,
        gate_proj: read_bf16(files, &format!("{base}.attn.gate_attn.weight"))?,
        o_proj: read_bf16(files, &format!("{base}.attn.wo_ud.weight"))?,
        sink_proj: read_bf16(files, &format!("{base}.attn.attn_sink_proj.weight"))?,
        q_scale: read_bf16(files, &format!("{base}.attn.q_l2_clip.scale"))?,
        rel_scale: read_bf16(files, &format!("{base}.attn.rel_l2_clip.scale"))?,
        rel_proj: read_bf16(files, &format!("{base}.attn.rel_logits_proj.proj"))?,
        k_sconv_static,
        k_sconv_proj,
        v_sconv_static,
        v_sconv_proj,
        attn_sconv: read_bf16(files, &format!("{base}.attn_sconv.weight"))?,
        mlp_sconv: read_bf16(files, &format!("{base}.mlp_sconv.weight"))?,
        controllers,
        router_weight: read_f32(files, &format!("{base}.mlp.gate.weight"))?,
        router_bias: read_f32(files, &format!("{base}.mlp.gate.bias"))?,
        experts: load_checkpoint_experts(files, &base, text)?,
    })
}

fn load_layer_norms(
    files: &CheckpointFiles,
    base: &str,
    is_sliding: bool,
) -> Result<HostController, Error> {
    if is_sliding {
        let shared = read_bf16(files, &format!("{base}.attn_norm.weight"))?;
        return Ok((shared.clone(), shared.clone(), shared));
    }
    Ok((
        read_bf16(files, &format!("{base}.q_input_norm.weight"))?,
        read_bf16(files, &format!("{base}.k_input_norm.weight"))?,
        read_bf16(files, &format!("{base}.v_input_norm.weight"))?,
    ))
}

fn load_conv_pair(
    files: &CheckpointFiles,
    base: &str,
    name: &str,
    is_sliding: bool,
) -> Result<(Vec<u16>, Option<Vec<u16>>), Error> {
    if is_sliding {
        Ok((
            read_bf16(files, &format!("{base}.attn.{name}.weight"))?,
            None,
        ))
    } else {
        Ok((
            read_bf16(files, &format!("{base}.attn.{name}.static_w"))?,
            Some(read_bf16(
                files,
                &format!("{base}.attn.{name}.weight_proj"),
            )?),
        ))
    }
}

fn load_ctrl(files: &CheckpointFiles, base: &str, name: &str) -> Result<HostController, Error> {
    Ok((
        read_bf16(files, &format!("{base}.controllers.{name}.down_weight"))?,
        read_bf16(files, &format!("{base}.controllers.{name}.forget_weight"))?,
        read_bf16(files, &format!("{base}.controllers.{name}.gain_weight"))?,
    ))
}

fn load_checkpoint_experts(
    files: &CheckpointFiles,
    base: &str,
    text: &TextConfig,
) -> Result<HostExperts, Error> {
    let w13_key = format!("{base}.mlp.experts.w13_weight");
    let w2_key = format!("{base}.mlp.experts.w2_weight");
    let has_amax = files.has(&format!("{w13_key}_amax"));
    let (_, w13_bytes) = files.tensor(&w13_key)?;
    let (_, s13_bytes) = files.tensor(&format!("{w13_key}_scale"))?;
    let (_, w2_bytes) = files.tensor(&w2_key)?;
    let (_, s2_bytes) = files.tensor(&format!("{w2_key}_scale"))?;
    let (w_gate, w_up) =
        split_gate_up_bytes(w13_bytes, text.n_routed_experts, text.intermediate_size);
    let (s_gate, s_up) =
        split_gate_up_bytes(s13_bytes, text.n_routed_experts, text.intermediate_size);

    if has_amax {
        let gs13 = load_outer_scale(files, &w13_key, text.n_routed_experts)?;
        let gs2 = load_outer_scale(files, &w2_key, text.n_routed_experts)?;
        Ok(HostExperts::Nvfp4 {
            w_gate,
            s_gate,
            gs_gate: gs13.clone(),
            w_up,
            s_up,
            gs_up: gs13,
            w_down: w2_bytes.to_vec(),
            s_down: s2_bytes.to_vec(),
            gs_down: gs2,
        })
    } else {
        Ok(HostExperts::Mxfp8 {
            w_gate,
            s_gate,
            w_up,
            s_up,
            w_down: w2_bytes.to_vec(),
            s_down: s2_bytes.to_vec(),
        })
    }
}

fn load_outer_scale(
    files: &CheckpointFiles,
    prefix: &str,
    num_experts: usize,
) -> Result<Vec<f32>, Error> {
    let amax = read_f32(files, &format!("{prefix}_amax"))?;
    let denom = read_f32(files, &format!("{prefix}_outer_scale_denominator"))?;
    let mut scales = vec![1.0f32; num_experts];
    for (idx, slot) in scales.iter_mut().enumerate() {
        let num = amax.get(idx).copied().unwrap_or(amax[0]);
        let den = denom.get(idx).copied().unwrap_or(denom[0]);
        *slot = num / den;
    }
    Ok(scales)
}

fn split_gate_up_bytes(w13: &[u8], num_experts: usize, intermediate: usize) -> (Vec<u8>, Vec<u8>) {
    let expert_bytes = w13.len() / num_experts;
    let row_bytes = expert_bytes / (2 * intermediate);
    let half = expert_bytes / 2;
    let mut gate = Vec::with_capacity(num_experts * half);
    let mut up = Vec::with_capacity(num_experts * half);
    for expert in 0..num_experts {
        let base = expert * expert_bytes;
        for row in 0..intermediate {
            let gate_off = base + (2 * row) * row_bytes;
            let up_off = gate_off + row_bytes;
            gate.extend_from_slice(&w13[gate_off..gate_off + row_bytes]);
            up.extend_from_slice(&w13[up_off..up_off + row_bytes]);
        }
    }
    (gate, up)
}

fn load_dspark_weights(
    ctx: &MetalContext,
    mtp: &MtpConfig,
    files: &CheckpointFiles,
    lm_head_bf16: &[u16],
) -> Result<DSparkWeights, Error> {
    let prefix = if files.has("mtp.mask_embed") {
        "mtp"
    } else {
        "model.mtp"
    };
    let fuse_weight = read_f32(files, &format!("{prefix}.fuse_weight"))?;
    let mask_embed = read_f32(files, &format!("{prefix}.mask_embed"))?;
    let markov_w1 = read_f32(files, &format!("{prefix}.markov_head.markov_w1.weight"))?;
    let proj = read_f32(files, &format!("{prefix}.markov_head.hidden_out.weight"))?;
    let bias = read_f32(files, &format!("{prefix}.markov_head.hidden_out.bias"))?;

    let vocab = lm_head_bf16.len() / mtp.hidden_size;
    let rank = mtp.markov_rank;
    let mut folded_w = vec![0u16; vocab * rank];
    let mut folded_b = vec![0.0f32; vocab];
    for row in 0..vocab {
        let head_row = &lm_head_bf16[row * mtp.hidden_size..(row + 1) * mtp.hidden_size];
        let mut b_acc = 0.0f64;
        for (dim, &wb) in head_row.iter().enumerate() {
            b_acc += f64::from(bf16_to_f32(wb)) * f64::from(bias[dim]);
        }
        folded_b[row] = b_acc as f32;
        for col in 0..rank {
            let mut w_acc = 0.0f64;
            for (dim, &wb) in head_row.iter().enumerate() {
                w_acc += f64::from(bf16_to_f32(wb)) * f64::from(proj[dim * rank + col]);
            }
            folded_w[row * rank + col] = f32_to_bf16(w_acc as f32);
        }
    }
    let shadow = QuantizedShadow::quantize_bf16(&folded_w, vocab, rank);
    Ok(DSparkWeights {
        config: mtp.clone(),
        fuse_weight,
        mask_embed,
        markov_w1,
        fold_q4_weights: ctx.upload_slice(&shadow.q4_weights)?,
        fold_q4_scales: ctx.upload_slice(&shadow.q4_scales)?,
        fold_bias: ctx.upload_slice(&folded_b)?,
    })
}

/// Deterministic synthetic Inkling 2 model generator for exact CPU-vs-Metal
/// parity tests and full-scale kernel roofline benchmarks.
pub fn build_synthetic_host_model(config: ModelConfig, seed: u64) -> HostModel {
    let text = &config.text_config;
    let mut rng = FastRng(seed);
    let hidden = text.hidden_size;
    let vocab = text.vocab_size;

    let embed_tokens = rng.bf16_vec(vocab * hidden, 0.05);
    let embed_norm = vec![f32_to_bf16(1.0); hidden];
    let final_norm = vec![f32_to_bf16(1.0); hidden];
    let lm_head = rng.bf16_vec(vocab * hidden, 0.04);
    let final_input_query = rng.f32_vec(hidden, 0.1);
    let message_queries = text.loop_config.as_ref().map(|looped| {
        let core_len = looped.core_end - looped.core_start;
        rng.f32_vec(core_len * 4 * hidden, 0.1)
    });
    let layers = (0..text.num_hidden_layers)
        .map(|layer_idx| synthetic_layer(text, layer_idx, &mut rng))
        .collect();
    HostModel {
        config,
        embed_tokens,
        embed_norm,
        layers,
        message_queries,
        final_input_query,
        final_norm,
        lm_head,
    }
}

fn synthetic_layer(text: &TextConfig, layer_idx: usize, rng: &mut FastRng) -> HostLayer {
    let hidden = text.hidden_size;
    let q_dim = text.num_attention_heads * text.head_dim;
    let kv_dim = text.num_key_value_heads * text.head_dim;
    let r_dim = text.num_attention_heads * text.d_rel;
    let is_sliding = text.is_sliding(layer_idx);
    let ones_hidden = vec![f32_to_bf16(1.0); hidden];
    let (k_sconv_static, k_sconv_proj, v_sconv_static, v_sconv_proj) =
        synthetic_kv_convs(text, is_sliding, rng);
    let controllers = synthetic_controllers(text, layer_idx, rng);
    HostLayer {
        is_sliding,
        is_block_boundary: layer_idx.is_multiple_of(text.n_layers_per_attn_res_block),
        attn_res_query: (layer_idx > 0).then(|| {
            let queries = if is_sliding { 1 } else { 3 };
            rng.f32_vec(queries * hidden, 0.1)
        }),
        mlp_res_query: rng.f32_vec(hidden, 0.1),
        q_norm: ones_hidden.clone(),
        k_norm: ones_hidden.clone(),
        v_norm: ones_hidden.clone(),
        post_attn_norm: ones_hidden,
        q_proj: rng.bf16_vec(q_dim * hidden, 0.04),
        k_proj: rng.bf16_vec(kv_dim * hidden, 0.04),
        v_proj: rng.bf16_vec(kv_dim * hidden, 0.04),
        r_proj: rng.bf16_vec(r_dim * hidden, 0.04),
        gate_proj: rng.bf16_vec(q_dim * hidden, 0.04),
        o_proj: rng.bf16_vec(hidden * q_dim, 0.04),
        sink_proj: rng.bf16_vec(text.num_attention_heads * hidden, 0.04),
        q_scale: vec![f32_to_bf16(1.0); q_dim],
        rel_scale: vec![f32_to_bf16(1.0); r_dim],
        rel_proj: rng.bf16_vec(text.d_rel * text.rel_extent, 0.05),
        k_sconv_static,
        k_sconv_proj,
        v_sconv_static,
        v_sconv_proj,
        attn_sconv: rng.bf16_vec(hidden * text.sconv_kernel_size, 0.2),
        mlp_sconv: rng.bf16_vec(hidden * text.sconv_kernel_size, 0.2),
        controllers,
        router_weight: rng.f32_vec(text.n_routed_experts * hidden, 0.05),
        router_bias: rng.f32_vec(text.n_routed_experts, 0.02),
        experts: synthetic_experts(text, layer_idx * 4 >= text.num_hidden_layers * 3, rng),
    }
}

type SyntheticConvs = (Vec<u16>, Option<Vec<u16>>, Vec<u16>, Option<Vec<u16>>);

fn synthetic_kv_convs(text: &TextConfig, is_sliding: bool, rng: &mut FastRng) -> SyntheticConvs {
    let kv_dim = text.num_key_value_heads * text.head_dim;
    if is_sliding {
        return (
            rng.bf16_vec(kv_dim * text.sconv_kernel_size, 0.2),
            None,
            rng.bf16_vec(kv_dim * text.sconv_kernel_size, 0.2),
            None,
        );
    }
    let dyn_out = text.num_key_value_heads * text.sconv_kernel_size;
    (
        rng.bf16_vec(text.sconv_kernel_size * kv_dim, 0.2),
        Some(rng.bf16_vec(dyn_out * text.hidden_size, 0.05)),
        rng.bf16_vec(text.sconv_kernel_size * kv_dim, 0.2),
        Some(rng.bf16_vec(dyn_out * text.hidden_size, 0.05)),
    )
}

fn synthetic_controllers(
    text: &TextConfig,
    layer_idx: usize,
    rng: &mut FastRng,
) -> Option<[HostController; 4]> {
    text.is_core_layer(layer_idx).then(|| {
        let rank = text.loop_config.as_ref().expect("core layer").gate_rank;
        let hidden = text.hidden_size;
        let make = |rng: &mut FastRng| {
            (
                rng.bf16_vec(rank * 2 * hidden, 0.05),
                rng.bf16_vec(hidden * rank, 0.05),
                rng.bf16_vec(hidden * rank, 0.05),
            )
        };
        [make(rng), make(rng), make(rng), make(rng)]
    })
}

fn synthetic_experts(text: &TextConfig, use_mxfp8: bool, rng: &mut FastRng) -> HostExperts {
    let experts = text.n_routed_experts;
    let hidden = text.hidden_size;
    let inter = text.intermediate_size;
    if !use_mxfp8 {
        // FP8 E4M3FN byte 0x20 = 0.0625 (well-scaled positive group scale).
        let scale_byte = 0x20u8;
        return HostExperts::Nvfp4 {
            w_gate: rng.byte_vec(experts * inter * (hidden / 2)),
            s_gate: vec![scale_byte; experts * inter * (hidden / 16)],
            gs_gate: vec![0.125; experts],
            w_up: rng.byte_vec(experts * inter * (hidden / 2)),
            s_up: vec![scale_byte; experts * inter * (hidden / 16)],
            gs_up: vec![0.125; experts],
            w_down: rng.byte_vec(experts * hidden * (inter / 2)),
            s_down: vec![scale_byte; experts * hidden * (inter / 16)],
            gs_down: vec![0.125; experts],
        };
    }
    // E8M0 byte 122 = 2^-5 = 0.03125; FP8 weights kept off NaN (0x7F/0xFF).
    let fp8_weights = |len: usize, rng: &mut FastRng| -> Vec<u8> {
        rng.byte_vec(len)
            .into_iter()
            .map(|byte| {
                let sign = byte & 0x80;
                let mag = (byte & 0x3F).min(0x3E);
                sign | mag
            })
            .collect()
    };
    HostExperts::Mxfp8 {
        w_gate: fp8_weights(experts * inter * hidden, rng),
        s_gate: vec![122u8; experts * inter * (hidden / 32)],
        w_up: fp8_weights(experts * inter * hidden, rng),
        s_up: vec![122u8; experts * inter * (hidden / 32)],
        w_down: fp8_weights(experts * hidden * inter, rng),
        s_down: vec![122u8; experts * hidden * (inter / 32)],
    }
}

struct FastRng(u64);

impl FastRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_normal(&mut self, std: f32) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 + 0.5) / 16_777_216.0;
        let u2 = ((self.next_u64() >> 40) as f32 + 0.5) / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
    }

    fn bf16_vec(&mut self, len: usize, std: f32) -> Vec<u16> {
        (0..len)
            .map(|_| f32_to_bf16(self.next_normal(std)))
            .collect()
    }

    fn f32_vec(&mut self, len: usize, std: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_normal(std)).collect()
    }

    fn byte_vec(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        out
    }
}
