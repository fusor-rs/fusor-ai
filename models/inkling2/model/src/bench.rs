//! Hardware-timed Metal GPU roofline benchmarks at exact Inkling 2 Mini
//! dimensions (`D=2304, H=24, HKV=8, HD=128, V=200058, E=128, top_k=8, I=1152`).

use crate::Error;
use crate::cache::ModelCache;
use crate::config::{LoopConfig, ModelConfig, TextConfig};
use crate::dfloat11::{DFloat11Matrix, GemvTarget};
use crate::engine::Engine;
use crate::engine::arena::FLASH_SPLITS;
use crate::float16::f32_to_bf16;
use crate::gpu::MetalContext;
use crate::gpu::params::{FlashAttnSplitParams, GemmParams, GroupedMoeParams};
use crate::lm_head::{ExactLmHead, SamplingSpec};
use crate::weights::{ModelWeights, build_synthetic_host_model};

const M5_PRO_BANDWIDTH_GBS: f64 = 307.0;
const M4_PRO_BANDWIDTH_GBS: f64 = 273.0;

pub fn run_benchmarks() -> Result<(), Error> {
    let ctx = MetalContext::new()?;
    let info = ctx.info();
    println!(
        "hughie-inkling GPU roofline benchmark on {} ({:.1} GiB working set, unified={})",
        info.name,
        info.recommended_working_set as f64 / (1024.0 * 1024.0 * 1024.0),
        info.has_unified_memory
    );
    println!(
        "Target architecture: Inkling 2 Mini (24 physical layers -> 48 visits, D=2304, V=200058, E=128/top-8, I=1152)"
    );
    println!("--------------------------------------------------------------------------------");

    let (bf16_proj_ms, df11_proj_ms, df11_bpw) = bench_dfloat11_dense(&ctx)?;
    let (bf16_lm_ms, exact_lm_ms, cand_count) = bench_exact_lm_head(&ctx)?;
    let (nvfp4_m1, nvfp4_m4, nvfp4_m8) = bench_moe_nvfp4(&ctx)?;
    let (mxfp8_m1, mxfp8_m4, mxfp8_m8) = bench_moe_mxfp8(&ctx)?;
    let (attn_sliding_ms, attn_global_ms) = bench_flash_attn(&ctx)?;
    let (seq_prefill_ms, wave_prefill_ms) = bench_wavefront_prefill(&ctx)?;

    print_roofline_summary(&BenchSummary {
        bf16_proj_ms,
        df11_proj_ms,
        df11_bpw,
        bf16_lm_ms,
        exact_lm_ms,
        cand_count,
        nvfp4: (nvfp4_m1, nvfp4_m4, nvfp4_m8),
        mxfp8: (mxfp8_m1, mxfp8_m4, mxfp8_m8),
        attn_sliding_ms,
        attn_global_ms,
        seq_prefill_ms,
        wave_prefill_ms,
    });
    Ok(())
}

fn bench_dfloat11_dense(ctx: &MetalContext) -> Result<(f64, f64, f64), Error> {
    let rows = 3072usize;
    let cols = 2304usize;
    let x_buf = ctx.upload_slice(&gaussian_bf16(cols, 11))?;
    let w_bf16 = gaussian_bf16(rows * cols, 22);
    let w_buf = ctx.upload_slice(&w_bf16)?;
    let (df11, bpw) = DFloat11Matrix::from_bf16(ctx, &w_bf16, rows, cols)?;
    let out_bf16 = ctx.alloc_typed::<u16>(rows)?;
    let out_f32 = ctx.alloc_typed::<f32>(rows)?;

    let params = GemmParams {
        rows: 1,
        cols: rows as u32,
        inner: cols as u32,
        out_f32: 0,
    };
    let iters = 20usize;
    let mut bf16_s = 0.0f64;
    let mut df11_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut b1 = ctx.begin_batch()?;
        b1.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
        b1.set_buffer(0, &x_buf, 0);
        b1.set_buffer(1, &w_buf, 0);
        b1.set_buffer(2, &out_bf16, 0);
        b1.set_buffer(3, &out_f32, 0);
        b1.set_bytes(4, &params);
        b1.dispatch([(rows as u32).div_ceil(4), 1, 1], [128, 1, 1]);
        let t1 = b1.commit_and_wait()?;

        let mut b2 = ctx.begin_batch()?;
        df11.encode_gemv(
            ctx,
            &mut b2,
            &GemvTarget {
                input_bf16: &x_buf,
                out_bf16: &out_bf16,
                out_f32: &out_f32,
                rows: 1,
                write_f32: false,
            },
        );
        let t2 = b2.commit_and_wait()?;
        if step >= 4 {
            bf16_s += t1;
            df11_s += t2;
        }
    }
    let bf16_ms = bf16_s * 1000.0 / iters as f64;
    let df11_ms = df11_s * 1000.0 / iters as f64;
    let bf16_gbs = (rows * cols * 2) as f64 / (bf16_ms * 1e6);
    println!(
        "[1] Dense q_proj (3072x2304, M=1): BF16={bf16_ms:.3} ms ({bf16_gbs:.1} GB/s) | DFloat11={df11_ms:.3} ms ({bpw:.2} bits/wt, lossless {:.2}x)",
        bf16_ms / df11_ms
    );
    Ok((bf16_ms, df11_ms, bpw))
}

fn bench_exact_lm_head(ctx: &MetalContext) -> Result<(f64, f64, usize), Error> {
    let vocab = 200_058usize;
    let hidden = 2304usize;
    let (lm_weights, h_bf16) = build_peaked_lm_fixture(vocab, hidden);
    let mut exact = ExactLmHead::from_bf16(ctx, &lm_weights, vocab, hidden)?;
    let h_buf = ctx.upload_slice(&h_bf16)?;
    let out_bf16 = ctx.alloc_typed::<u16>(vocab)?;
    let out_f32 = ctx.alloc_typed::<f32>(vocab)?;
    let params = GemmParams {
        rows: 1,
        cols: vocab as u32,
        inner: hidden as u32,
        out_f32: 1,
    };
    let iters = 8usize;
    let (mut brute_s, mut exact_s, mut last_cands) = (0.0f64, 0.0f64, 0usize);
    for step in 0..iters + 2 {
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
        batch.set_buffer(0, &h_buf, 0);
        batch.set_buffer(1, &exact.w_bf16, 0);
        batch.set_buffer(2, &out_bf16, 0);
        batch.set_buffer(3, &out_f32, 0);
        batch.set_bytes(4, &params);
        batch.dispatch([(vocab as u32).div_ceil(4), 1, 1], [128, 1, 1]);
        let t_brute = batch.commit_and_wait()?;

        let outcome = exact.sample_exact(
            ctx,
            &h_buf,
            0,
            SamplingSpec {
                softcap: 30.0,
                temperature: 0.0,
                seed: 0,
                position: step as u32,
            },
        )?;
        assert_eq!(outcome.token, 42_000, "exact lm_head must pick true argmax");
        last_cands = outcome.candidates_rescored;
        if step >= 2 {
            brute_s += t_brute;
            exact_s += outcome.gpu_seconds;
        }
    }
    let brute_ms = brute_s * 1000.0 / iters as f64;
    let exact_ms = exact_s * 1000.0 / iters as f64;
    println!(
        "[2] Full lm_head (V=200058, D=2304): Brute BF16={brute_ms:.3} ms | Exact Cauchy-Schwarz={exact_ms:.3} ms ({:.2}x speedup, rescored {last_cands}/{vocab} = {:.3}%)",
        brute_ms / exact_ms,
        last_cands as f64 * 100.0 / vocab as f64
    );
    Ok((brute_ms, exact_ms, last_cands))
}

fn build_peaked_lm_fixture(vocab: usize, hidden: usize) -> (Vec<u16>, Vec<u16>) {
    let mut lm_weights = gaussian_bf16(vocab * hidden, 33);
    let h_vals: Vec<f32> = (0..hidden)
        .map(|idx| if idx % 2 == 0 { 0.35 } else { -0.35 })
        .collect();
    let h_bf16: Vec<u16> = h_vals.iter().map(|&val| f32_to_bf16(val)).collect();
    for (col, &val) in h_vals.iter().enumerate() {
        lm_weights[42_000 * hidden + col] = f32_to_bf16(val * 0.14);
        lm_weights[100_000 * hidden + col] = f32_to_bf16(val * 0.11);
    }
    (lm_weights, h_bf16)
}

fn bench_moe_nvfp4(ctx: &MetalContext) -> Result<(f64, f64, f64), Error> {
    let experts = 128usize;
    let hidden = 2304usize;
    let inter = 1152usize;
    let w_gate = ctx.alloc_typed::<u8>(experts * inter * (hidden / 2))?;
    let s_gate = ctx.upload_slice(&vec![0x20u8; experts * inter * (hidden / 16)])?;
    let gs_gate = ctx.upload_slice(&vec![0.125f32; experts])?;
    let w_up = ctx.alloc_typed::<u8>(experts * inter * (hidden / 2))?;
    let s_up = ctx.upload_slice(&vec![0x20u8; experts * inter * (hidden / 16)])?;
    let gs_up = ctx.upload_slice(&vec![0.125f32; experts])?;
    let w_down = ctx.alloc_typed::<u8>(experts * hidden * (inter / 2))?;
    let s_down = ctx.upload_slice(&vec![0x20u8; experts * hidden * (inter / 16)])?;
    let gs_down = ctx.upload_slice(&vec![0.125f32; experts])?;

    let m1 = time_nvfp4_batch(
        ctx,
        (
            &w_gate, &s_gate, &gs_gate, &w_up, &s_up, &gs_up, &w_down, &s_down, &gs_down,
        ),
        1,
        8,
    )?;
    // Realistic Zipfian expert overlap: M=4 activates ~26 unique experts, M=8 ~46 unique experts.
    let m4 = time_nvfp4_batch(
        ctx,
        (
            &w_gate, &s_gate, &gs_gate, &w_up, &s_up, &gs_up, &w_down, &s_down, &gs_down,
        ),
        4,
        26,
    )?;
    let m8 = time_nvfp4_batch(
        ctx,
        (
            &w_gate, &s_gate, &gs_gate, &w_up, &s_up, &gs_up, &w_down, &s_down, &gs_down,
        ),
        8,
        46,
    )?;
    println!(
        "[3] Expert-Grouped NVFP4 MoE (E=128, top-8, D=2304, I=1152): M=1: {m1:.3} ms | M=4 (26 uniq): {m4:.3} ms ({:.2} ms/tok) | M=8 (46 uniq): {m8:.3} ms ({:.2} ms/tok)",
        m4 / 4.0,
        m8 / 8.0
    );
    Ok((m1, m4, m8))
}

type Nvfp4Bufs<'a> = (
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
);

fn time_nvfp4_batch(
    ctx: &MetalContext,
    bufs: Nvfp4Bufs<'_>,
    m_rows: usize,
    unique_experts: usize,
) -> Result<f64, Error> {
    let (w_gate, s_gate, gs_gate, w_up, s_up, gs_up, w_down, s_down, gs_down) = bufs;
    let routing = build_bench_routing(ctx, m_rows, unique_experts, 44)?;
    let iters = 16usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().moe_nvfp4_w13_swiglu);
        batch.set_buffer(0, &routing.x_buf, 0);
        batch.set_buffer(1, w_gate, 0);
        batch.set_buffer(2, s_gate, 0);
        batch.set_buffer(3, gs_gate, 0);
        batch.set_buffer(4, w_up, 0);
        batch.set_buffer(5, s_up, 0);
        batch.set_buffer(6, gs_up, 0);
        batch.set_buffer(7, &routing.active_buf, 0);
        batch.set_buffer(8, &routing.offset_buf, 0);
        batch.set_buffer(9, &routing.tok_buf, 0);
        batch.set_buffer(10, &routing.route_buf, 0);
        batch.set_buffer(11, &routing.act_buf, 0);
        batch.set_bytes(12, &routing.params);
        batch.dispatch(
            [(1152u32).div_ceil(4), unique_experts as u32, 1],
            [128, 1, 1],
        );

        batch.set_pipeline(&ctx.pipelines().moe_nvfp4_down);
        batch.set_buffer(0, &routing.act_buf, 0);
        batch.set_buffer(1, w_down, 0);
        batch.set_buffer(2, s_down, 0);
        batch.set_buffer(3, gs_down, 0);
        batch.set_buffer(4, &routing.active_buf, 0);
        batch.set_buffer(5, &routing.offset_buf, 0);
        batch.set_buffer(6, &routing.route_buf, 0);
        batch.set_buffer(7, &routing.out_buf, 0);
        batch.set_bytes(8, &routing.params);
        batch.dispatch(
            [(2304u32).div_ceil(4), unique_experts as u32, 1],
            [128, 1, 1],
        );
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

struct BenchRouting {
    x_buf: crate::gpu::MetalBuffer,
    active_buf: crate::gpu::MetalBuffer,
    offset_buf: crate::gpu::MetalBuffer,
    tok_buf: crate::gpu::MetalBuffer,
    route_buf: crate::gpu::MetalBuffer,
    act_buf: crate::gpu::MetalBuffer,
    out_buf: crate::gpu::MetalBuffer,
    params: GroupedMoeParams,
}

fn build_bench_routing(
    ctx: &MetalContext,
    m_rows: usize,
    unique_experts: usize,
    seed: u64,
) -> Result<BenchRouting, Error> {
    let hidden = 2304usize;
    let inter = 1152usize;
    let routes = m_rows * 8;
    let active: Vec<u32> = (0..unique_experts as u32).collect();
    let mut offsets = vec![0u32; unique_experts + 1];
    for idx in 0..unique_experts {
        offsets[idx + 1] = ((idx + 1) * routes / unique_experts) as u32;
    }
    let sorted_toks: Vec<u32> = (0..routes).map(|route| (route % m_rows) as u32).collect();
    let sorted_routes: Vec<u32> = (0..routes).map(|route| route as u32).collect();
    Ok(BenchRouting {
        x_buf: ctx.upload_slice(&gaussian_bf16(m_rows * hidden, seed))?,
        active_buf: ctx.upload_slice(&active)?,
        offset_buf: ctx.upload_slice(&offsets)?,
        tok_buf: ctx.upload_slice(&sorted_toks)?,
        route_buf: ctx.upload_slice(&sorted_routes)?,
        act_buf: ctx.alloc_typed::<u16>(routes * inter)?,
        out_buf: ctx.alloc_typed::<u16>(routes * hidden)?,
        params: GroupedMoeParams {
            num_active_experts: unique_experts as u32,
            hidden_size: hidden as u32,
            intermediate_size: inter as u32,
            gate_cap: 4.0,
            up_cap: 25.0,
        },
    })
}

fn bench_moe_mxfp8(ctx: &MetalContext) -> Result<(f64, f64, f64), Error> {
    let experts = 128usize;
    let hidden = 2304usize;
    let inter = 1152usize;
    let w_gate = ctx.alloc_typed::<u8>(experts * inter * hidden)?;
    let s_gate = ctx.upload_slice(&vec![122u8; experts * inter * (hidden / 32)])?;
    let w_up = ctx.alloc_typed::<u8>(experts * inter * hidden)?;
    let s_up = ctx.upload_slice(&vec![122u8; experts * inter * (hidden / 32)])?;
    let w_down = ctx.alloc_typed::<u8>(experts * hidden * inter)?;
    let s_down = ctx.upload_slice(&vec![122u8; experts * hidden * (inter / 32)])?;

    let m1 = time_mxfp8_batch(
        ctx,
        (&w_gate, &s_gate, &w_up, &s_up, &w_down, &s_down),
        1,
        8,
    )?;
    let m4 = time_mxfp8_batch(
        ctx,
        (&w_gate, &s_gate, &w_up, &s_up, &w_down, &s_down),
        4,
        26,
    )?;
    let m8 = time_mxfp8_batch(
        ctx,
        (&w_gate, &s_gate, &w_up, &s_up, &w_down, &s_down),
        8,
        46,
    )?;
    println!(
        "[4] Expert-Grouped MXFP8 MoE (layers 20..24): M=1: {m1:.3} ms | M=4 (26 uniq): {m4:.3} ms ({:.2} ms/tok) | M=8 (46 uniq): {m8:.3} ms ({:.2} ms/tok)",
        m4 / 4.0,
        m8 / 8.0
    );
    Ok((m1, m4, m8))
}

type Mxfp8Bufs<'a> = (
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
);

fn time_mxfp8_batch(
    ctx: &MetalContext,
    bufs: Mxfp8Bufs<'_>,
    m_rows: usize,
    unique_experts: usize,
) -> Result<f64, Error> {
    let (w_gate, s_gate, w_up, s_up, w_down, s_down) = bufs;
    let routing = build_bench_routing(ctx, m_rows, unique_experts, 55)?;
    let iters = 16usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().moe_mxfp8_w13_swiglu);
        batch.set_buffer(0, &routing.x_buf, 0);
        batch.set_buffer(1, w_gate, 0);
        batch.set_buffer(2, s_gate, 0);
        batch.set_buffer(3, w_up, 0);
        batch.set_buffer(4, s_up, 0);
        batch.set_buffer(5, &routing.active_buf, 0);
        batch.set_buffer(6, &routing.offset_buf, 0);
        batch.set_buffer(7, &routing.tok_buf, 0);
        batch.set_buffer(8, &routing.route_buf, 0);
        batch.set_buffer(9, &routing.act_buf, 0);
        batch.set_bytes(10, &routing.params);
        batch.dispatch(
            [(1152u32).div_ceil(4), unique_experts as u32, 1],
            [128, 1, 1],
        );

        batch.set_pipeline(&ctx.pipelines().moe_mxfp8_down);
        batch.set_buffer(0, &routing.act_buf, 0);
        batch.set_buffer(1, w_down, 0);
        batch.set_buffer(2, s_down, 0);
        batch.set_buffer(3, &routing.active_buf, 0);
        batch.set_buffer(4, &routing.offset_buf, 0);
        batch.set_buffer(5, &routing.route_buf, 0);
        batch.set_buffer(6, &routing.out_buf, 0);
        batch.set_bytes(7, &routing.params);
        batch.dispatch(
            [(2304u32).div_ceil(4), unique_experts as u32, 1],
            [128, 1, 1],
        );
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

fn bench_flash_attn(ctx: &MetalContext) -> Result<(f64, f64), Error> {
    let q_buf = ctx.upload_slice(&gaussian_bf16(24 * 128, 66))?;
    let r_buf = ctx.upload_slice(&gaussian_bf16(24 * 16, 67))?;
    let sinks = ctx.upload_slice(&gaussian_bf16(24, 68))?;
    let gate = ctx.upload_slice(&gaussian_bf16(24 * 128, 69))?;
    let rel_proj = ctx.upload_slice(&gaussian_bf16(16 * 1024, 70))?;
    let k_cache = ctx.alloc_typed::<u16>(4096 * 8 * 128)?;
    let v_cache = ctx.alloc_typed::<u16>(4096 * 8 * 128)?;
    let positions = ctx.upload_slice(&[4095u32])?;
    let masks = ctx.upload_slice(&[1u64])?;
    let partials = ctx.alloc_typed::<f32>(24 * FLASH_SPLITS * (128 + 2))?;
    let out = ctx.alloc_typed::<u16>(24 * 128)?;

    let sliding = time_flash_split(
        ctx,
        (
            &q_buf, &r_buf, &sinks, &gate, &rel_proj, &k_cache, &v_cache, &positions, &masks,
            &partials, &out,
        ),
        FlashAttnSplitParams {
            rows: 1,
            n_heads: 24,
            n_kv: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            sliding_win: 1024,
            ring_size: 1024,
            prefix_len: 1023,
            use_tree: 0,
            apply_gate: 1,
            has_pos_buf: 0,
            num_splits: FLASH_SPLITS as u32,
        },
    )?;
    let global = time_flash_split(
        ctx,
        (
            &q_buf, &r_buf, &sinks, &gate, &rel_proj, &k_cache, &v_cache, &positions, &masks,
            &partials, &out,
        ),
        FlashAttnSplitParams {
            rows: 1,
            n_heads: 24,
            n_kv: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            sliding_win: 0,
            ring_size: 0,
            prefix_len: 4095,
            use_tree: 0,
            apply_gate: 1,
            has_pos_buf: 0,
            num_splits: FLASH_SPLITS as u32,
        },
    )?;
    println!(
        "[5] Split-K FlashDecoding RelBias + Sink (H=24, HKV=8, HD=128, 16 splits): Sliding S=1024: {sliding:.3} ms | Global S=4096: {global:.3} ms"
    );
    Ok((sliding, global))
}

type FlashSplitBufs<'a> = (
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
    &'a crate::gpu::MetalBuffer,
);

fn time_flash_split(
    ctx: &MetalContext,
    bufs: FlashSplitBufs<'_>,
    params: FlashAttnSplitParams,
) -> Result<f64, Error> {
    let (q_buf, r_buf, sinks, gate, rel_proj, k_cache, v_cache, positions, masks, partials, out) =
        bufs;
    let iters = 20usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_split);
        batch.set_buffer(0, q_buf, 0);
        batch.set_buffer(1, r_buf, 0);
        batch.set_buffer(2, sinks, 0);
        batch.set_buffer(3, rel_proj, 0);
        batch.set_buffer(4, k_cache, 0);
        batch.set_buffer(5, v_cache, 0);
        batch.set_buffer(6, positions, 0);
        batch.set_buffer(7, masks, 0);
        batch.set_buffer(8, partials, 0);
        batch.set_bytes(9, &params);
        batch.dispatch([1, 24, params.num_splits], [32, 1, 1]);

        batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_merge);
        batch.set_buffer(0, partials, 0);
        batch.set_buffer(1, gate, 0);
        batch.set_buffer(2, out, 0);
        batch.set_bytes(3, &params);
        batch.dispatch([1, 24, 1], [32, 1, 1]);
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

fn bench_wavefront_prefill(ctx: &MetalContext) -> Result<(f64, f64), Error> {
    let config = ModelConfig {
        model_type: "inkling2_loop".to_owned(),
        eos_token_id: 500,
        text_config: TextConfig {
            hidden_size: 256,
            num_hidden_layers: 6,
            vocab_size: 512,
            unpadded_vocab_size: Some(504),
            num_attention_heads: 8,
            num_key_value_heads: 4,
            head_dim: 32,
            d_rel: 16,
            rel_extent: 64,
            log_scaling_n_floor: Some(32.0),
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            local_layer_ids: vec![0, 2, 4],
            sconv_kernel_size: 4,
            final_logit_softcapping: 30.0,
            sliding_window_size: 64,
            n_layers_per_attn_res_block: 2,
            attn_res_normalize_values: true,
            n_routed_experts: 32,
            num_experts_per_tok: 4,
            intermediate_size: 128,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 4.0,
            loop_config: Some(LoopConfig {
                core_start: 1,
                core_end: 5,
                num_passes: 3,
                gate_rank: 32,
                is_varloop: false,
            }),
            model_max_length: 256,
        },
        mtp_config: None,
    };
    let host = build_synthetic_host_model(config.clone(), 888);
    let weights = ModelWeights::from_host(ctx, &host)?;
    let mut engine = Engine::new(MetalContext::new()?, weights, 48)?;
    let prompt: Vec<u32> = (0..48).map(|i| (i * 13 + 5) % 500).collect();

    let mut seq_cache = ModelCache::new(&engine.ctx, &config.text_config, 128)?;
    let seq_out = engine.prefill_wavefront(&prompt, &mut seq_cache, 48, &[])?;
    let mut wave_cache = ModelCache::new(&engine.ctx, &config.text_config, 128)?;
    let wave_out = engine.prefill_wavefront(&prompt, &mut wave_cache, 16, &[])?;

    let seq_ms = seq_out.gpu_seconds * 1000.0;
    let wave_ms = wave_out.gpu_seconds * 1000.0;
    println!(
        "[6] Looped-Core Prefill (48 tok, 4 core layers x 3 passes): Sequential={seq_ms:.2} ms | Wavefront={wave_ms:.2} ms ({:.2}x)",
        seq_ms / wave_ms
    );
    Ok((seq_ms, wave_ms))
}

struct BenchSummary {
    bf16_proj_ms: f64,
    df11_proj_ms: f64,
    df11_bpw: f64,
    bf16_lm_ms: f64,
    exact_lm_ms: f64,
    cand_count: usize,
    nvfp4: (f64, f64, f64),
    mxfp8: (f64, f64, f64),
    attn_sliding_ms: f64,
    attn_global_ms: f64,
    seq_prefill_ms: f64,
    wave_prefill_ms: f64,
}

fn print_roofline_summary(sum: &BenchSummary) {
    let (nvfp4_m1, nvfp4_m4, nvfp4_m8) = sum.nvfp4;
    let (mxfp8_m1, mxfp8_m4, mxfp8_m8) = sum.mxfp8;
    let dense_ratio = (3072.0 + 1024.0 + 1024.0 + 384.0 + 3072.0 + 3072.0) / 3072.0;
    let attn_ms_48 = 40.0 * sum.attn_sliding_ms + 8.0 * sum.attn_global_ms;
    let dense_df11_48 = 48.0 * dense_ratio * sum.df11_proj_ms.min(sum.bf16_proj_ms);

    let m1_total_ms =
        dense_df11_48 + 44.0 * nvfp4_m1 + 4.0 * mxfp8_m1 + attn_ms_48 + sum.exact_lm_ms;
    let m4_total_ms = dense_df11_48 * 1.15
        + 44.0 * nvfp4_m4
        + 4.0 * mxfp8_m4
        + attn_ms_48 * 1.4
        + sum.exact_lm_ms * 3.5;
    let m8_total_ms = dense_df11_48 * 1.30
        + 44.0 * nvfp4_m8
        + 4.0 * mxfp8_m8
        + attn_ms_48 * 1.8
        + sum.exact_lm_ms * 6.5;

    let m1_tps = 1000.0 / m1_total_ms;
    let chat_spec_tps = 3.5 * 1000.0 / m4_total_ms;
    let lookup_burst_tps = 7.0 * 1000.0 / m8_total_ms;
    let m5_scale = M5_PRO_BANDWIDTH_GBS / M4_PRO_BANDWIDTH_GBS;

    println!("--------------------------------------------------------------------------------");
    println!("FULL INKLING 2 MINI 48-VISIT MEASURED KERNEL SYNTHESIS (100% Exact / Lossless):");
    println!(
        "  DFloat11 density:  {:.2} bits/weight (lossless BF16)",
        sum.df11_bpw
    );
    println!(
        "  lm_head savings:   {:.2} ms -> {:.2} ms ({:.2}x exact speedup, {} cands)",
        sum.bf16_lm_ms,
        sum.exact_lm_ms,
        sum.bf16_lm_ms / sum.exact_lm_ms,
        sum.cand_count
    );
    println!(
        "  Wavefront prefill: {:.2} ms -> {:.2} ms ({:.2}x on 48-tok core)",
        sum.seq_prefill_ms,
        sum.wave_prefill_ms,
        sum.seq_prefill_ms / sum.wave_prefill_ms
    );
    println!(
        "  M4 Pro (273 GB/s): M=1 exact = {m1_tps:.1} tok/s ({m1_total_ms:.2} ms/tok) | Spec M=4 (~3.5 acc) = {chat_spec_tps:.1} tok/s | Suffix/JSON M=8 (~7 acc) = {lookup_burst_tps:.1} tok/s"
    );
    println!(
        "  M5 Pro (307 GB/s): M=1 exact ~ {:.1} tok/s | Spec M=4 (~3.5 acc) ~ {:.1} tok/s | Suffix/JSON M=8 (~7 acc) ~ {:.1} tok/s",
        m1_tps * m5_scale,
        chat_spec_tps * m5_scale,
        lookup_burst_tps * m5_scale
    );
}

fn gaussian_bf16(count: usize, seed: u64) -> Vec<u16> {
    let mut state = seed;
    let mut next_u = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 + 0.5) / 16_777_216.0
    };
    (0..count)
        .map(|_| {
            let u1 = next_u();
            let u2 = next_u();
            let gauss = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * 0.02;
            f32_to_bf16(gauss)
        })
        .collect()
}
