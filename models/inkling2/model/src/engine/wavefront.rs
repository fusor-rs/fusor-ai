//! Wavefront Looped-Core Prefill:
//! Batches `(C_i, Pass 1)`, `(C_{i-1}, Pass 2)`, and `(C_{i-2}, Pass 3)`
//! simultaneously through every physical core layer `6..18` so core weights are
//! streamed from DRAM once instead of three times.

use crate::Error;
use crate::cache::ModelCache;
use crate::config::{LoopConfig, TextConfig};
use crate::engine::ops::{self, ConvDispatch, ConvResidual, LayerRunArgs, SequenceMode};
use crate::engine::{Engine, ForwardOutput, ForwardRequest};
use crate::float16::{bf16_to_f32, f32_to_bf16};
use std::collections::HashMap;

struct ChunkState {
    offset: usize,
    len: usize,
    prelude_x: Vec<f32>,
    prelude_blocks: Vec<Vec<f32>>,
    cur_x: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    bank: Vec<Vec<f32>>,
}

impl ChunkState {
    fn begin_next_pass(&mut self) {
        let start = self.prelude_blocks.len() + 1;
        let mut next_bank = Vec::with_capacity(self.blocks.len().saturating_sub(start) + 1);
        if start < self.blocks.len() {
            next_bank.extend(self.blocks[start..].iter().cloned());
        }
        next_bank.push(self.cur_x.clone());
        self.bank = next_bank;
        self.cur_x = self.prelude_x.clone();
        self.blocks = self.prelude_blocks.clone();
    }
}

struct SliceSpan {
    chunk_idx: usize,
    pass: usize,
    start: usize,
    rows: usize,
}

struct PackedAttnInputs {
    spans: Vec<SliceSpan>,
    qkv: [Vec<u16>; 3],
    gpu_seconds: f64,
}

struct PackedMlpInputs {
    mlp_in: Vec<u16>,
    residuals: Vec<Vec<f32>>,
    gpu_seconds: f64,
}

struct PackedQkvrsg {
    q_all: Vec<u16>,
    k_all: Vec<u16>,
    v_all: Vec<u16>,
    r_all: Vec<u16>,
    g_all: Vec<u16>,
    s_all: Vec<u16>,
}

impl Engine {
    pub fn prefill_wavefront(
        &mut self,
        tokens: &[u32],
        cache: &mut ModelCache,
        micro_chunk: usize,
        capture_visits: &[usize],
    ) -> Result<ForwardOutput, Error> {
        let text = self.weights.config.text_config.clone();
        let Some(looped) = text.loop_config.clone() else {
            return self.prefill_sequential(tokens, cache, micro_chunk, capture_visits);
        };
        let chunk_size = micro_chunk
            .max(1)
            .min(self.arena.max_batch / looped.num_passes.max(1));
        let needs_interior_taps = capture_visits
            .iter()
            .any(|&visit| visit < text.layer_visits().len());
        if needs_interior_taps || chunk_size == 0 || tokens.len() < chunk_size * looped.num_passes {
            return self.prefill_sequential(
                tokens,
                cache,
                micro_chunk.max(1).min(self.arena.max_batch),
                capture_visits,
            );
        }

        let base_seq = cache.seq_len;
        let (mut states, mut gpu_s) =
            self.run_wavefront_prelude(tokens, chunk_size, cache, &looped)?;
        gpu_s += self.run_wavefront_core(&mut states, cache, &looped)?;
        let (coda_gpu, captures) =
            self.run_wavefront_coda(&states, cache, (&text, &looped), capture_visits)?;
        gpu_s += coda_gpu;
        cache.seq_len = base_seq + tokens.len();

        Ok(ForwardOutput {
            num_tokens: states.last().map_or(0, |st| st.len),
            captures,
            gpu_seconds: gpu_s,
        })
    }

    fn run_wavefront_prelude(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        cache: &mut ModelCache,
        looped: &LoopConfig,
    ) -> Result<(Vec<ChunkState>, f64), Error> {
        let chunks: Vec<&[u32]> = tokens.chunks(chunk_size).collect();
        let mut states = Vec::with_capacity(chunks.len());
        let mut gpu_s = 0.0f64;
        let base_seq = cache.seq_len;
        let mut offset = 0usize;

        for chunk in chunks {
            let m_rows = chunk.len();
            let req = ForwardRequest {
                tokens: chunk,
                positions: None,
                tree_parents: None,
                tree_masks: None,
                record_spec_hist: false,
                capture_visits: &[],
            };
            self.upload_request_inputs(&req, base_seq + offset);
            gpu_s += self.run_embed(m_rows)?;
            let mut num_blocks = 0usize;
            for layer_idx in 0..looped.core_start {
                gpu_s += self.run_layer_visit(
                    &LayerRunArgs {
                        visit_idx: layer_idx,
                        layer_idx,
                        m_rows,
                        num_blocks,
                        has_messages: false,
                        prefix_len: base_seq + offset,
                        mode: SequenceMode::Linear,
                        has_pos_buf: false,
                    },
                    cache,
                )?;
                num_blocks += usize::from(self.weights.layers[layer_idx].is_block_boundary);
            }
            let prelude_x =
                self.arena.cur_f32.as_slice::<f32>()[..m_rows * self.arena.hidden].to_vec();
            let prelude_blocks = self.copy_blocks_out(m_rows, num_blocks);
            states.push(ChunkState {
                offset: base_seq + offset,
                len: m_rows,
                prelude_x: prelude_x.clone(),
                prelude_blocks: prelude_blocks.clone(),
                cur_x: prelude_x,
                blocks: prelude_blocks,
                bank: Vec::new(),
            });
            offset += m_rows;
        }
        Ok((states, gpu_s))
    }

    fn run_wavefront_core(
        &mut self,
        states: &mut [ChunkState],
        cache: &mut ModelCache,
        looped: &LoopConfig,
    ) -> Result<f64, Error> {
        let num_chunks = states.len();
        let core_len = looped.core_end - looped.core_start;
        let total_waves = num_chunks + looped.num_passes - 1;
        let mut gpu_s = 0.0f64;

        for wave in 0..total_waves {
            let active = collect_wave_slices(wave, num_chunks, looped.num_passes, states);
            for core_off in 0..core_len {
                let layer_idx = looped.core_start + core_off;
                gpu_s += self.run_wavefront_core_layer(layer_idx, &active, states, cache)?;
            }
        }
        Ok(gpu_s)
    }

    fn run_wavefront_coda(
        &mut self,
        states: &[ChunkState],
        cache: &mut ModelCache,
        cfg: (&TextConfig, &LoopConfig),
        capture_visits: &[usize],
    ) -> Result<(f64, HashMap<usize, Vec<u16>>), Error> {
        let (text, looped) = cfg;
        let core_len = looped.core_end - looped.core_start;
        let coda_visit_start = looped.core_start + core_len * looped.num_passes;
        let mut gpu_s = 0.0f64;
        let mut captures = HashMap::new();

        for (chunk_idx, state) in states.iter().enumerate() {
            let m_rows = state.len;
            self.load_chunk_state_into_arena(state);
            let mut num_blocks = state.blocks.len();
            for (coda_off, layer_idx) in (looped.core_end..text.num_hidden_layers).enumerate() {
                gpu_s += self.run_layer_visit(
                    &LayerRunArgs {
                        visit_idx: coda_visit_start + coda_off,
                        layer_idx,
                        m_rows,
                        num_blocks,
                        has_messages: false,
                        prefix_len: state.offset,
                        mode: SequenceMode::Linear,
                        has_pos_buf: false,
                    },
                    cache,
                )?;
                num_blocks += usize::from(self.weights.layers[layer_idx].is_block_boundary);
            }
            if chunk_idx + 1 == states.len() {
                gpu_s += self.run_final_head_norm(m_rows, num_blocks)?;
                let total_visits = text.layer_visits().len();
                if capture_visits.contains(&total_visits) {
                    captures.insert(total_visits, self.read_final_normed(m_rows));
                }
            }
        }
        Ok((gpu_s, captures))
    }

    fn run_wavefront_core_layer(
        &mut self,
        layer_idx: usize,
        active: &[(usize, usize)],
        chunks: &mut [ChunkState],
        cache: &mut ModelCache,
    ) -> Result<f64, Error> {
        let total_m: usize = active.iter().map(|&(c_idx, _)| chunks[c_idx].len).sum();
        let packed_attn = self.wavefront_pack_attn_inputs(layer_idx, active, chunks, total_m)?;
        let mut gpu_s = packed_attn.gpu_seconds;
        let (qkvrsg, proj_gpu) =
            self.wavefront_shared_qkvrsg(layer_idx, total_m, &packed_attn.qkv)?;
        gpu_s += proj_gpu;

        let (attn_out_all, attn_gpu) = self.wavefront_per_slice_attn(
            layer_idx,
            (&packed_attn.spans, chunks),
            (&qkvrsg, &packed_attn.qkv),
            cache,
        )?;
        gpu_s += attn_gpu;

        let (o_all, o_gpu) = self.wavefront_shared_o_proj(layer_idx, total_m, &attn_out_all)?;
        gpu_s += o_gpu;

        let packed_mlp = self.wavefront_pack_mlp_inputs(
            layer_idx,
            (&packed_attn.spans, chunks),
            (&o_all, total_m),
            cache,
        )?;
        gpu_s += packed_mlp.gpu_seconds;

        let (moe_all, moe_gpu) =
            self.wavefront_shared_moe(layer_idx, total_m, &packed_mlp.mlp_in)?;
        gpu_s += moe_gpu;

        gpu_s += self.wavefront_finish_mlp(
            layer_idx,
            (&packed_attn.spans, chunks),
            (&moe_all, &packed_mlp.residuals),
            cache,
        )?;
        Ok(gpu_s)
    }

    fn wavefront_pack_attn_inputs(
        &mut self,
        layer_idx: usize,
        active: &[(usize, usize)],
        chunks: &[ChunkState],
        total_m: usize,
    ) -> Result<PackedAttnInputs, Error> {
        let text = self.weights.config.text_config.clone();
        let hidden = self.arena.hidden;
        let mut packed_q = vec![0u16; total_m * hidden];
        let mut packed_k = vec![0u16; total_m * hidden];
        let mut packed_v = vec![0u16; total_m * hidden];
        let mut spans = Vec::with_capacity(active.len());
        let mut cursor = 0usize;
        let mut gpu_s = 0.0f64;

        for &(chunk_idx, pass) in active {
            let state = &chunks[chunk_idx];
            let m_rows = state.len;
            self.load_chunk_state_into_arena(state);
            let has_messages = pass > 0 && !state.bank.is_empty();
            if has_messages {
                gpu_s += self.run_cross_pass_messages(layer_idx, m_rows, state.bank.len())?;
            }
            let num_blocks = state.blocks.len();
            let row_elems = m_rows * hidden;
            let is_sliding = self.weights.layers[layer_idx].is_sliding;
            let mut batch = self.ctx.begin_batch()?;
            ops::encode_attn_input_norm(
                &self.ctx,
                &mut batch,
                (&text, &self.weights.layers[layer_idx]),
                &self.arena,
                (m_rows, num_blocks, has_messages),
            );
            gpu_s += batch.commit_and_wait()?;
            let dst = cursor * hidden..(cursor + m_rows) * hidden;
            let q_slice = &self.arena.q_normed.as_slice::<u16>()[..row_elems];
            packed_q[dst.clone()].copy_from_slice(q_slice);
            if is_sliding && !has_messages {
                packed_k[dst.clone()].copy_from_slice(q_slice);
                packed_v[dst].copy_from_slice(q_slice);
            } else {
                packed_k[dst.clone()]
                    .copy_from_slice(&self.arena.k_normed.as_slice::<u16>()[..row_elems]);
                packed_v[dst].copy_from_slice(&self.arena.v_normed.as_slice::<u16>()[..row_elems]);
            }
            spans.push(SliceSpan {
                chunk_idx,
                pass,
                start: cursor,
                rows: m_rows,
            });
            cursor += m_rows;
        }
        Ok(PackedAttnInputs {
            spans,
            qkv: [packed_q, packed_k, packed_v],
            gpu_seconds: gpu_s,
        })
    }

    fn wavefront_shared_qkvrsg(
        &mut self,
        layer_idx: usize,
        total_m: usize,
        packed_qkv: &[Vec<u16>; 3],
    ) -> Result<(PackedQkvrsg, f64), Error> {
        let hidden = self.arena.hidden;
        let elems = total_m * hidden;
        self.arena.q_normed.as_slice_mut::<u16>()[..elems].copy_from_slice(&packed_qkv[0]);
        self.arena.k_normed.as_slice_mut::<u16>()[..elems].copy_from_slice(&packed_qkv[1]);
        self.arena.v_normed.as_slice_mut::<u16>()[..elems].copy_from_slice(&packed_qkv[2]);

        let text = &self.weights.config.text_config;
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_qkvrsg_projections(
            &self.ctx,
            &mut batch,
            (text, &self.weights.layers[layer_idx]),
            &self.arena,
            (total_m, false),
        );
        let gpu_s = batch.commit_and_wait()?;
        let packed = PackedQkvrsg {
            q_all: self.arena.q_buf.as_slice::<u16>()[..total_m * self.arena.q_dim].to_vec(),
            k_all: self.arena.k_raw.as_slice::<u16>()[..total_m * self.arena.kv_dim].to_vec(),
            v_all: self.arena.v_raw.as_slice::<u16>()[..total_m * self.arena.kv_dim].to_vec(),
            r_all: self.arena.r_buf.as_slice::<u16>()[..total_m * self.arena.r_dim].to_vec(),
            g_all: self.arena.gate_buf.as_slice::<u16>()[..total_m * self.arena.q_dim].to_vec(),
            s_all: self.arena.sinks.as_slice::<u16>()[..total_m * text.num_attention_heads]
                .to_vec(),
        };
        Ok((packed, gpu_s))
    }

    fn wavefront_per_slice_attn(
        &mut self,
        layer_idx: usize,
        slices: (&[SliceSpan], &[ChunkState]),
        inputs: (&PackedQkvrsg, &[Vec<u16>; 3]),
        cache: &mut ModelCache,
    ) -> Result<(Vec<u16>, f64), Error> {
        let (spans, chunks) = slices;
        let (qkvrsg, packed_qkv) = inputs;
        let text = self.weights.config.text_config.clone();
        let looped = text.loop_config.as_ref().expect("wavefront needs loop");
        let core_len = looped.core_end - looped.core_start;
        let total_m: usize = spans.iter().map(|span| span.rows).sum();
        let mut attn_out_all = vec![0u16; total_m * self.arena.q_dim];
        let mut gpu_s = 0.0f64;

        for span in spans {
            let visit_idx =
                looped.core_start + span.pass * core_len + (layer_idx - looped.core_start);
            self.load_slice_qkvrsg(span, qkvrsg, packed_qkv, text.num_attention_heads);
            let args = LayerRunArgs {
                visit_idx,
                layer_idx,
                m_rows: span.rows,
                num_blocks: chunks[span.chunk_idx].blocks.len(),
                has_messages: span.pass > 0,
                prefix_len: chunks[span.chunk_idx].offset,
                mode: SequenceMode::Linear,
                has_pos_buf: false,
            };
            let mut batch = self.ctx.begin_batch()?;
            ops::encode_dyn_conv_projections(
                &self.ctx,
                &mut batch,
                (&text, &self.weights.layers[layer_idx]),
                &self.arena,
                span.rows,
            );
            batch.memory_barrier();
            ops::encode_conv_kv_and_flash_attn(
                &self.ctx,
                &mut batch,
                (&text, &self.weights.layers[layer_idx]),
                (&self.arena, &cache.visits[visit_idx]),
                &args,
            );
            gpu_s += batch.commit_and_wait()?;
            let q_dim = self.arena.q_dim;
            attn_out_all[span.start * q_dim..(span.start + span.rows) * q_dim]
                .copy_from_slice(&self.arena.attn_out.as_slice::<u16>()[..span.rows * q_dim]);
        }
        Ok((attn_out_all, gpu_s))
    }

    fn load_slice_qkvrsg(
        &mut self,
        span: &SliceSpan,
        qkvrsg: &PackedQkvrsg,
        packed_qkv: &[Vec<u16>; 3],
        heads: usize,
    ) {
        let copy_slice = |dst: &mut [u16], src: &[u16], width: usize| {
            let src_range = span.start * width..(span.start + span.rows) * width;
            dst[..span.rows * width].copy_from_slice(&src[src_range]);
        };
        copy_slice(
            self.arena.q_buf.as_slice_mut(),
            &qkvrsg.q_all,
            self.arena.q_dim,
        );
        copy_slice(
            self.arena.k_raw.as_slice_mut(),
            &qkvrsg.k_all,
            self.arena.kv_dim,
        );
        copy_slice(
            self.arena.v_raw.as_slice_mut(),
            &qkvrsg.v_all,
            self.arena.kv_dim,
        );
        copy_slice(
            self.arena.r_buf.as_slice_mut(),
            &qkvrsg.r_all,
            self.arena.r_dim,
        );
        copy_slice(
            self.arena.gate_buf.as_slice_mut(),
            &qkvrsg.g_all,
            self.arena.q_dim,
        );
        copy_slice(self.arena.sinks.as_slice_mut(), &qkvrsg.s_all, heads);
        copy_slice(
            self.arena.k_normed.as_slice_mut(),
            &packed_qkv[1],
            self.arena.hidden,
        );
        copy_slice(
            self.arena.v_normed.as_slice_mut(),
            &packed_qkv[2],
            self.arena.hidden,
        );
    }

    fn wavefront_shared_o_proj(
        &mut self,
        layer_idx: usize,
        total_m: usize,
        attn_out_all: &[u16],
    ) -> Result<(Vec<u16>, f64), Error> {
        self.arena.attn_out.as_slice_mut::<u16>()[..total_m * self.arena.q_dim]
            .copy_from_slice(attn_out_all);
        let mut batch = self.ctx.begin_batch()?;
        ops::encode_dense(
            &self.ctx,
            &mut batch,
            &self.weights.layers[layer_idx].attn.o_proj,
            (
                &self.arena.attn_out,
                &self.arena.o_out,
                &self.arena.dummy_f32,
            ),
            total_m,
        );
        let gpu_s = batch.commit_and_wait()?;
        let o_all = self.arena.o_out.as_slice::<u16>()[..total_m * self.arena.hidden].to_vec();
        Ok((o_all, gpu_s))
    }

    fn wavefront_pack_mlp_inputs(
        &mut self,
        layer_idx: usize,
        slices: (&[SliceSpan], &mut [ChunkState]),
        proj: (&[u16], usize),
        cache: &mut ModelCache,
    ) -> Result<PackedMlpInputs, Error> {
        let (spans, chunks) = slices;
        let (o_all, total_m) = proj;
        let hidden = self.arena.hidden;
        let mut mlp_in = vec![0u16; total_m * hidden];
        let mut residuals = Vec::with_capacity(spans.len());
        let mut gpu_s = 0.0f64;

        for span in spans {
            let (residual, slice_gpu) = self.wavefront_prepare_slice_mlp(
                (layer_idx, span),
                &mut chunks[span.chunk_idx],
                o_all,
                cache,
            )?;
            gpu_s += slice_gpu;
            let row_elems = span.rows * hidden;
            mlp_in[span.start * hidden..(span.start + span.rows) * hidden]
                .copy_from_slice(&self.arena.mlp_normed.as_slice::<u16>()[..row_elems]);
            residuals.push(residual);
        }
        Ok(PackedMlpInputs {
            mlp_in,
            residuals,
            gpu_seconds: gpu_s,
        })
    }

    fn wavefront_prepare_slice_mlp(
        &mut self,
        target: (usize, &SliceSpan),
        chunk: &mut ChunkState,
        o_all: &[u16],
        cache: &mut ModelCache,
    ) -> Result<(Vec<f32>, f64), Error> {
        let (layer_idx, span) = target;
        let text = self.weights.config.text_config.clone();
        let looped = text.loop_config.as_ref().expect("wavefront needs loop");
        let visit_idx = looped.core_start
            + span.pass * (looped.core_end - looped.core_start)
            + (layer_idx - looped.core_start);
        let hidden = self.arena.hidden;
        let row_elems = span.rows * hidden;
        let is_boundary = self.weights.layers[layer_idx].is_block_boundary;

        self.load_chunk_state_into_arena(chunk);
        let has_messages = span.pass > 0 && !chunk.bank.is_empty();
        let mut gpu_s = if has_messages {
            self.run_cross_pass_messages(layer_idx, span.rows, chunk.bank.len())?
        } else {
            0.0
        };
        gpu_s += self.run_slice_attn_sconv(
            (layer_idx, visit_idx, span.rows),
            &o_all[span.start * hidden..(span.start + span.rows) * hidden],
            is_boundary,
            cache,
        )?;
        let residual = self.extract_attn_residual(row_elems, is_boundary);
        if is_boundary {
            chunk.blocks.push(chunk.cur_x.clone());
        }
        let num_blocks = chunk.blocks.len();
        self.load_blocks_into_arena(&chunk.blocks, span.rows);
        self.arena.residual_f32.as_slice_mut::<f32>()[..row_elems].copy_from_slice(&residual);
        let args = LayerRunArgs {
            visit_idx,
            layer_idx,
            m_rows: span.rows,
            num_blocks,
            has_messages,
            prefix_len: chunk.offset,
            mode: SequenceMode::Linear,
            has_pos_buf: false,
        };
        let mut prep_batch = self.ctx.begin_batch()?;
        ops::encode_mlp_norm_only(
            &self.ctx,
            &mut prep_batch,
            (&text, &self.weights.layers[layer_idx]),
            &self.arena,
            (&args, num_blocks),
        );
        gpu_s += prep_batch.commit_and_wait()?;
        Ok((residual, gpu_s))
    }

    fn run_slice_attn_sconv(
        &mut self,
        ids: (usize, usize, usize),
        o_slice: &[u16],
        is_boundary: bool,
        cache: &ModelCache,
    ) -> Result<f64, Error> {
        let (layer_idx, visit_idx, m_rows) = ids;
        self.arena.o_out.as_slice_mut::<u16>()[..o_slice.len()].copy_from_slice(o_slice);
        let mut conv_batch = self.ctx.begin_batch()?;
        ops::encode_short_conv(
            &self.ctx,
            &mut conv_batch,
            &ConvDispatch {
                input: &self.arena.o_out,
                weight: &self.weights.layers[layer_idx].attn_sconv,
                visit: &cache.visits[visit_idx],
                slot: 2,
                residual: &self.arena.cur_f32,
                out_bf16: &self.arena.attn_conv_bf16,
                out_f32: &self.arena.residual_f32,
                m_rows,
                channels: self.arena.hidden,
                use_tree: false,
                record_hist: false,
                residual_op: if is_boundary {
                    ConvResidual::None
                } else {
                    ConvResidual::AddFp32
                },
            },
            &self.arena,
        );
        Ok(conv_batch.commit_and_wait()?)
    }

    fn wavefront_shared_moe(
        &mut self,
        layer_idx: usize,
        total_m: usize,
        packed_mlp: &[u16],
    ) -> Result<(Vec<u16>, f64), Error> {
        let hidden = self.arena.hidden;
        self.arena.mlp_normed.as_slice_mut::<u16>()[..total_m * hidden].copy_from_slice(packed_mlp);
        let text = &self.weights.config.text_config;

        let mut batch = self.ctx.begin_batch()?;
        ops::encode_router(
            &self.ctx,
            &mut batch,
            (text, &self.weights.layers[layer_idx]),
            &self.arena,
            total_m,
        );
        ops::encode_grouped_moe_indirect(
            &self.ctx,
            &mut batch,
            (text, &self.weights.layers[layer_idx]),
            &self.arena,
            total_m,
        );
        let gpu_s = batch.commit_and_wait()?;
        let moe_all = self.arena.moe_out.as_slice::<u16>()[..total_m * hidden].to_vec();
        Ok((moe_all, gpu_s))
    }

    fn wavefront_finish_mlp(
        &mut self,
        layer_idx: usize,
        slices: (&[SliceSpan], &mut [ChunkState]),
        inputs: (&[u16], &[Vec<f32>]),
        cache: &mut ModelCache,
    ) -> Result<f64, Error> {
        let (spans, chunks) = slices;
        let (moe_all, residuals) = inputs;
        let looped = self
            .weights
            .config
            .text_config
            .loop_config
            .as_ref()
            .expect("wavefront needs loop");
        let core_start = looped.core_start;
        let core_len = looped.core_end - looped.core_start;
        let hidden = self.arena.hidden;
        let mut gpu_s = 0.0f64;

        for (slice_pos, span) in spans.iter().enumerate() {
            let visit_idx = core_start + span.pass * core_len + (layer_idx - core_start);
            let row_elems = span.rows * hidden;
            self.arena.moe_out.as_slice_mut::<u16>()[..row_elems]
                .copy_from_slice(&moe_all[span.start * hidden..(span.start + span.rows) * hidden]);
            self.arena.residual_f32.as_slice_mut::<f32>()[..row_elems]
                .copy_from_slice(&residuals[slice_pos]);
            let mut conv_batch = self.ctx.begin_batch()?;
            ops::encode_short_conv(
                &self.ctx,
                &mut conv_batch,
                &ConvDispatch {
                    input: &self.arena.moe_out,
                    weight: &self.weights.layers[layer_idx].mlp_sconv,
                    visit: &cache.visits[visit_idx],
                    slot: 3,
                    residual: &self.arena.residual_f32,
                    out_bf16: &self.arena.attn_conv_bf16,
                    out_f32: &self.arena.cur_f32,
                    m_rows: span.rows,
                    channels: hidden,
                    use_tree: false,
                    record_hist: false,
                    residual_op: ConvResidual::AddBf16,
                },
                &self.arena,
            );
            gpu_s += conv_batch.commit_and_wait()?;
            chunks[span.chunk_idx].cur_x = self.arena.cur_f32.as_slice::<f32>()[..row_elems]
                .iter()
                .map(|&val| bf16_to_f32(f32_to_bf16(val)))
                .collect();
        }
        Ok(gpu_s)
    }

    fn extract_attn_residual(&self, row_elems: usize, is_boundary: bool) -> Vec<f32> {
        if is_boundary {
            self.arena.attn_conv_bf16.as_slice::<u16>()[..row_elems]
                .iter()
                .map(|&bits| bf16_to_f32(bits))
                .collect()
        } else {
            self.arena.residual_f32.as_slice::<f32>()[..row_elems].to_vec()
        }
    }

    fn load_chunk_state_into_arena(&mut self, state: &ChunkState) {
        let row_elems = state.len * self.arena.hidden;
        self.arena.cur_f32.as_slice_mut::<f32>()[..row_elems].copy_from_slice(&state.cur_x);
        let cur_bf16 = self.arena.cur_bf16.as_slice_mut::<u16>();
        for (idx, &val) in state.cur_x.iter().enumerate() {
            cur_bf16[idx] = f32_to_bf16(val);
        }
        self.load_blocks_into_arena(&state.blocks, state.len);
        if !state.bank.is_empty() {
            let bank_dst = self.arena.bank_f32.as_slice_mut::<f32>();
            for (idx, data) in state.bank.iter().enumerate() {
                bank_dst[idx * row_elems..(idx + 1) * row_elems].copy_from_slice(data);
            }
        }
    }
}

fn collect_wave_slices(
    wave: usize,
    num_chunks: usize,
    num_passes: usize,
    states: &mut [ChunkState],
) -> Vec<(usize, usize)> {
    let mut active = Vec::new();
    for pass in (0..num_passes).rev() {
        if wave < pass || wave - pass >= num_chunks {
            continue;
        }
        let chunk_idx = wave - pass;
        if pass > 0 {
            states[chunk_idx].begin_next_pass();
        }
        active.push((chunk_idx, pass));
    }
    active
}
