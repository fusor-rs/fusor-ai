//! Hardware-timed Metal GPU roofline benchmarks at exact Inkling 2 Mini
//! dimensions (`D=2304, H=24, HKV=8, HD=128, V=200058, E=128, top_k=8, I=1152`).

use crate::Error;
use crate::cache::ModelCache;
use crate::config::{LoopConfig, ModelConfig, TextConfig};
use crate::dfloat11::GemvTarget;
use crate::engine::Engine;
use crate::engine::arena::{
    FLASH_ROWS, FLASH_SPLITS, FLASH_THREADS, flash_split_count, flash_split_keys,
};
use crate::float16::f32_to_bf16;
use crate::gpu::params::{FlashAttnSplitParams, GemmParams, GroupedMoeParams};
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use crate::lm_head::{BatchSampleInput, ExactLmHead, SamplingSpec};
use crate::weights::{
    DenseProjection, ModelWeights, build_synthetic_host_model, interleave_chunks,
    prefers_raw_bf16_dense,
};

const M5_PRO_BANDWIDTH_GBS: f64 = 307.0;
const M4_PRO_BANDWIDTH_GBS: f64 = 273.0;
const CHAIN_REPS: usize = 8;

#[derive(Clone, Copy)]
struct BatchMetrics {
    m1: f64,
    m4: f64,
    m8: f64,
    m16: f64,
}

struct BenchSummary<'dev> {
    device_name: &'dev str,
    use_raw_bf16: bool,
    bf16_q: BatchMetrics,
    df11_bpw: f64,
    dense_q: BatchMetrics,
    bf16_lm_m1_ms: f64,
    lm_cands: usize,
    exact_lm: BatchMetrics,
    nvfp4: BatchMetrics,
    mxfp8: BatchMetrics,
    attn_sliding: BatchMetrics,
    attn_global: BatchMetrics,
    seq_prefill_ms: f64,
    wave_prefill_ms: f64,
}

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

    let (use_raw_bf16, bf16_q, df11_bpw, dense_q) = bench_dfloat11_dense(&ctx)?;
    let (bf16_lm_m1_ms, lm_cands, exact_lm) = bench_exact_lm_head(&ctx)?;
    let nvfp4 = bench_moe_nvfp4(&ctx)?;
    let mxfp8 = bench_moe_mxfp8(&ctx)?;
    let (attn_sliding, attn_global) = bench_flash_attn(&ctx)?;
    let (seq_prefill_ms, wave_prefill_ms) = bench_wavefront_prefill(&ctx)?;

    print_roofline_summary(&BenchSummary {
        device_name: &ctx.info().name,
        use_raw_bf16,
        bf16_q,
        df11_bpw,
        dense_q,
        bf16_lm_m1_ms,
        lm_cands,
        exact_lm,
        nvfp4,
        mxfp8,
        attn_sliding,
        attn_global,
        seq_prefill_ms,
        wave_prefill_ms,
    });
    Ok(())
}

fn warm_gpu_dvfs(
    ctx: &MetalContext,
    x_buf: &MetalBuffer,
    w_buf: &MetalBuffer,
) -> Result<(), Error> {
    let out_bf16 = ctx.alloc_typed::<u16>(3072)?;
    let out_f32 = ctx.alloc_typed::<f32>(3072)?;
    let params = GemmParams {
        rows: 1,
        cols: 3072,
        inner: 2304,
        out_f32: 0,
    };
    for _ in 0..8 {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..64 {
            batch.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
            batch.set_buffer(0, x_buf, 0);
            batch.set_buffer(1, w_buf, 0);
            batch.set_buffer(2, &out_bf16, 0);
            batch.set_buffer(3, &out_f32, 0);
            batch.set_bytes(4, &params);
            batch.dispatch([3072u32.div_ceil(8), 1, 1], [64, 1, 1]);
        }
        batch.commit_and_wait()?;
    }
    Ok(())
}

fn bench_dfloat11_dense(
    ctx: &MetalContext,
) -> Result<(bool, BatchMetrics, f64, BatchMetrics), Error> {
    let select_raw_bf16 = prefers_raw_bf16_dense(ctx);
    let rows = 3072usize;
    let cols = 2304usize;
    let x_buf = ctx.upload_slice(&gaussian_bf16(16 * cols, 11))?;
    let w_bf16 = gaussian_bf16(rows * cols, 22);
    let raw_proj = DenseProjection::from_raw_bf16(ctx, &w_bf16, rows, cols)?;
    let df11_proj = DenseProjection::from_dfloat11(ctx, &w_bf16, rows, cols)?;
    let bpw = df11_proj.bits_per_weight;
    let out_bf16 = ctx.alloc_typed::<u16>(16 * rows)?;
    let out_f32 = ctx.alloc_typed::<f32>(16 * rows)?;

    let w_tmp = ctx.upload_slice(&w_bf16)?;
    warm_gpu_dvfs(ctx, &x_buf, &w_tmp)?;
    let bf16 = BatchMetrics {
        m1: time_dense_proj(ctx, &raw_proj, (&x_buf, &out_bf16, &out_f32), 1)?,
        m4: time_dense_proj(ctx, &raw_proj, (&x_buf, &out_bf16, &out_f32), 4)?,
        m8: time_dense_proj(ctx, &raw_proj, (&x_buf, &out_bf16, &out_f32), 8)?,
        m16: time_dense_proj(ctx, &raw_proj, (&x_buf, &out_bf16, &out_f32), 16)?,
    };
    let df11 = BatchMetrics {
        m1: time_dense_proj(ctx, &df11_proj, (&x_buf, &out_bf16, &out_f32), 1)?,
        m4: time_dense_proj(ctx, &df11_proj, (&x_buf, &out_bf16, &out_f32), 4)?,
        m8: time_dense_proj(ctx, &df11_proj, (&x_buf, &out_bf16, &out_f32), 8)?,
        m16: time_dense_proj(ctx, &df11_proj, (&x_buf, &out_bf16, &out_f32), 16)?,
    };

    let bf16_gbs = (rows * cols * 2) as f64 / (bf16.m1 * 1e6);
    println!(
        concat!(
            "[1] Dense q_proj (3072x2304): BF16 M=1={:.3} ms ({:.1} GB/s), ",
            "M=4={:.3}, M=8={:.3}, M=16={:.3} | ",
            "DF11-BP3 ({:.2} bpw) M=1={:.3} ms, M=8={:.3}, M=16={:.3} [active={}]"
        ),
        bf16.m1,
        bf16_gbs,
        bf16.m4,
        bf16.m8,
        bf16.m16,
        bpw,
        df11.m1,
        df11.m8,
        df11.m16,
        if select_raw_bf16 { "BF16" } else { "DF11-BP3" }
    );
    let active = if select_raw_bf16 { bf16 } else { df11 };
    Ok((select_raw_bf16, bf16, bpw, active))
}

fn time_dense_proj(
    ctx: &MetalContext,
    proj: &DenseProjection,
    bufs: (&MetalBuffer, &MetalBuffer, &MetalBuffer),
    m_rows: usize,
) -> Result<f64, Error> {
    let (x_buf, out_bf16, out_f32) = bufs;
    let iters = 12usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 3 {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..CHAIN_REPS {
            proj.encode_gemv(
                ctx,
                &mut batch,
                &GemvTarget {
                    input_bf16: x_buf,
                    out_bf16,
                    out_f32,
                    rows: m_rows,
                    write_f32: false,
                },
            );
        }
        let elapsed = batch.commit_and_wait()?;
        if step >= 3 {
            total_s += elapsed / CHAIN_REPS as f64;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

fn bench_exact_lm_head(ctx: &MetalContext) -> Result<(f64, usize, BatchMetrics), Error> {
    let vocab = 200_058usize;
    let hidden = 2304usize;
    let (lm_weights, h_bf16) = build_peaked_lm_fixture(vocab, hidden, 16);
    let mut exact = ExactLmHead::from_bf16(ctx, &lm_weights, vocab, hidden)?;
    let h_buf = ctx.upload_slice(&h_bf16)?;
    let out_bf16 = ctx.alloc_typed::<u16>(vocab)?;
    let out_f32 = ctx.alloc_typed::<f32>(vocab)?;

    warm_gpu_dvfs(ctx, &h_buf, &exact.w_bf16)?;
    let brute_ms = time_brute_lm_head(ctx, (&h_buf, &exact.w_bf16, &out_bf16, &out_f32), vocab)?;
    let (m1, last_cands) = time_exact_lm_m1(ctx, &mut exact, &h_buf)?;
    let m4 = time_exact_lm_batch(ctx, &mut exact, &h_buf, 4)?;
    let m8 = time_exact_lm_batch(ctx, &mut exact, &h_buf, 8)?;
    let m16 = time_exact_lm_batch(ctx, &mut exact, &h_buf, 16)?;

    println!(
        concat!(
            "[2] Full lm_head (V=200058, D=2304): Brute BF16={:.3} ms | ",
            "Zero-Sync Exact CS M=1={:.3} ms ({:.2}x, {} cands) | ",
            "Batched M=4={:.3} ms | M=8={:.3} ms | M=16={:.3} ms"
        ),
        brute_ms,
        m1,
        brute_ms / m1,
        last_cands,
        m4,
        m8,
        m16
    );
    Ok((brute_ms, last_cands, BatchMetrics { m1, m4, m8, m16 }))
}

fn time_brute_lm_head(
    ctx: &MetalContext,
    bufs: (&MetalBuffer, &MetalBuffer, &MetalBuffer, &MetalBuffer),
    vocab: usize,
) -> Result<f64, Error> {
    let (h_buf, w_bf16, out_bf16, out_f32) = bufs;
    let params = GemmParams {
        rows: 1,
        cols: vocab as u32,
        inner: 2304,
        out_f32: 1,
    };
    let iters = 8usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 3 {
        let mut batch = ctx.begin_batch()?;
        batch.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
        batch.set_buffer(0, h_buf, 0);
        batch.set_buffer(1, w_bf16, 0);
        batch.set_buffer(2, out_bf16, 0);
        batch.set_buffer(3, out_f32, 0);
        batch.set_bytes(4, &params);
        batch.dispatch([(vocab as u32).div_ceil(8), 1, 1], [64, 1, 1]);
        let elapsed = batch.commit_and_wait()?;
        if step >= 3 {
            total_s += elapsed;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

fn time_exact_lm_m1(
    ctx: &MetalContext,
    exact: &mut ExactLmHead,
    h_buf: &MetalBuffer,
) -> Result<(f64, usize), Error> {
    let iters = 6usize;
    let mut total_s = 0.0f64;
    let mut cands = 0usize;
    for step in 0..iters + 4 {
        let out = exact.sample_exact(
            ctx,
            h_buf,
            0,
            SamplingSpec {
                softcap: 30.0,
                temperature: 0.0,
                seed: 0,
                position: step as u32,
            },
        )?;
        assert_eq!(out.token, 42_000, "exact lm_head must pick true argmax");
        cands = out.candidates_rescored;
        if step >= 4 {
            total_s += out.gpu_seconds;
        }
    }
    Ok((total_s * 1000.0 / iters as f64, cands))
}

fn time_exact_lm_batch(
    ctx: &MetalContext,
    exact: &mut ExactLmHead,
    h_buf: &MetalBuffer,
    m_rows: usize,
) -> Result<f64, Error> {
    let positions: Vec<u32> = (0..m_rows as u32).collect();
    let drafts: Vec<u32> = (0..m_rows)
        .map(|idx| if idx + 1 < m_rows { 42_000 } else { 17 })
        .collect();
    let iters = 6usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let (res, gpu_s) = exact.sample_batch_exact(
            ctx,
            BatchSampleInput {
                hidden_bf16: h_buf,
                draft_ids: Some(&drafts),
                positions: &positions,
            },
            SamplingSpec {
                softcap: 30.0,
                temperature: 0.0,
                seed: 0,
                position: step as u32,
            },
        )?;
        assert_eq!(res[0].0, 42_000);
        if step >= 4 {
            total_s += gpu_s;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

fn build_peaked_lm_fixture(vocab: usize, hidden: usize, batch: usize) -> (Vec<u16>, Vec<u16>) {
    let mut lm_weights = gaussian_bf16(vocab * hidden, 33);
    let h_vals: Vec<f32> = (0..hidden)
        .map(|idx| if idx % 2 == 0 { 0.35 } else { -0.35 })
        .collect();
    let h_one: Vec<u16> = h_vals.iter().map(|&val| f32_to_bf16(val)).collect();
    for (col, &val) in h_vals.iter().enumerate() {
        lm_weights[42_000 * hidden + col] = f32_to_bf16(val * 0.14);
        lm_weights[100_000 * hidden + col] = f32_to_bf16(val * 0.11);
    }
    let mut h_batch = Vec::with_capacity(batch * hidden);
    for _ in 0..batch {
        h_batch.extend_from_slice(&h_one);
    }
    (lm_weights, h_batch)
}

fn bench_moe_nvfp4(ctx: &MetalContext) -> Result<BatchMetrics, Error> {
    let experts = 128usize;
    let hidden = 2304usize;
    let inter = 1152usize;
    let wg = vec![0u8; experts * inter * (hidden / 2)];
    let sg = vec![0x20u8; experts * inter * (hidden / 16)];
    let w_gate_up = ctx.upload_slice(&interleave_chunks(&wg, &wg, 8))?;
    let s_gate_up = ctx.upload_slice(&interleave_chunks(&sg, &sg, 1))?;
    let gs_gate = ctx.upload_slice(&vec![0.125f32; experts])?;
    let gs_up = ctx.upload_slice(&vec![0.125f32; experts])?;
    let mut w_down = ctx.alloc_typed::<u8>(experts * hidden * (inter / 2))?;
    w_down.as_slice_mut::<u8>().fill(0);
    let s_down = ctx.upload_slice(&vec![0x20u8; experts * hidden * (inter / 16)])?;
    let gs_down = ctx.upload_slice(&vec![0.125f32; experts])?;

    let warm_x = ctx.upload_slice(&gaussian_bf16(3072 * 2, 91))?;
    let warm_w = ctx.alloc_typed::<u16>(3072 * 2304)?;
    warm_gpu_dvfs(ctx, &warm_x, &warm_w)?;

    let bufs = (
        &w_gate_up, &s_gate_up, &gs_gate, &gs_up, &w_down, &s_down, &gs_down,
    );
    let m1 = time_nvfp4_batch(ctx, bufs, 1, 8)?;
    let m4 = time_nvfp4_batch(ctx, bufs, 4, 26)?;
    let m8 = time_nvfp4_batch(ctx, bufs, 8, 46)?;
    let m16 = time_nvfp4_batch(ctx, bufs, 16, 71)?;
    let m1_gbs = (8.0 * 4.478_988) / m1;
    println!(
        concat!(
            "[3] 4x8 Bitwise NVFP4 MoE (E=128, top-8): M=1 (8u)={:.3} ms ({:.1} GB/s) | ",
            "M=4 (26u)={:.3} ms ({:.2} ms/tok) | M=8 (46u)={:.3} ms ({:.2} ms/tok) | ",
            "M=16 (71u)={:.3} ms ({:.2} ms/tok)"
        ),
        m1,
        m1_gbs,
        m4,
        m4 / 4.0,
        m8,
        m8 / 8.0,
        m16,
        m16 / 16.0
    );
    Ok(BatchMetrics { m1, m4, m8, m16 })
}

type Nvfp4Bufs<'buf> = (
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
);

fn time_nvfp4_batch(
    ctx: &MetalContext,
    bufs: Nvfp4Bufs<'_>,
    m_rows: usize,
    unique_experts: usize,
) -> Result<f64, Error> {
    let (w_gate_up, s_gate_up, gs_gate, gs_up, w_down, s_down, gs_down) = bufs;
    let routing = build_bench_routing(ctx, m_rows, unique_experts, 44)?;
    let reps = if m_rows == 1 { 4usize } else { 2usize };
    let iters = 12usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..reps {
            batch.set_pipeline(&ctx.pipelines().moe_nvfp4_w13_swiglu);
            batch.set_buffer(0, &routing.x_buf, 0);
            batch.set_buffer(1, w_gate_up, 0);
            batch.set_buffer(2, s_gate_up, 0);
            batch.set_buffer(3, gs_gate, 0);
            batch.set_buffer(4, gs_up, 0);
            batch.set_buffer(5, &routing.active_buf, 0);
            batch.set_buffer(6, &routing.offset_buf, 0);
            batch.set_buffer(7, &routing.tok_buf, 0);
            batch.set_buffer(8, &routing.route_buf, 0);
            batch.set_buffer(9, &routing.act_buf, 0);
            batch.set_bytes(10, &routing.params);
            batch.dispatch([1152u32.div_ceil(8), unique_experts as u32, 1], [64, 1, 1]);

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
            batch.dispatch([2304u32.div_ceil(8), unique_experts as u32, 1], [64, 1, 1]);
        }
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed / reps as f64;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

struct BenchRouting {
    x_buf: MetalBuffer,
    active_buf: MetalBuffer,
    offset_buf: MetalBuffer,
    tok_buf: MetalBuffer,
    route_buf: MetalBuffer,
    act_buf: MetalBuffer,
    out_buf: MetalBuffer,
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
            use_indirect_count: 0,
            gate_cap: 4.0,
            up_cap: 25.0,
        },
    })
}

fn bench_moe_mxfp8(ctx: &MetalContext) -> Result<BatchMetrics, Error> {
    let experts = 128usize;
    let hidden = 2304usize;
    let inter = 1152usize;
    let mut w_gate_up = ctx.alloc_typed::<u8>(2 * experts * inter * hidden)?;
    w_gate_up.as_slice_mut::<u8>().fill(0);
    let s_gate_up = ctx.upload_slice(&vec![122u8; 2 * experts * inter * (hidden / 32)])?;
    let mut w_down = ctx.alloc_typed::<u8>(experts * hidden * inter)?;
    w_down.as_slice_mut::<u8>().fill(0);
    let s_down = ctx.upload_slice(&vec![122u8; experts * hidden * (inter / 32)])?;

    let warm_x = ctx.upload_slice(&gaussian_bf16(3072 * 2, 92))?;
    let warm_w = ctx.alloc_typed::<u16>(3072 * 2304)?;
    warm_gpu_dvfs(ctx, &warm_x, &warm_w)?;

    let bufs = (&w_gate_up, &s_gate_up, &w_down, &s_down);
    let m1 = time_mxfp8_batch(ctx, bufs, 1, 8)?;
    let m4 = time_mxfp8_batch(ctx, bufs, 4, 26)?;
    let m8 = time_mxfp8_batch(ctx, bufs, 8, 46)?;
    let m16 = time_mxfp8_batch(ctx, bufs, 16, 71)?;
    let m1_gbs = (8.0 * 8.211_456) / m1;
    println!(
        concat!(
            "[4] 4x8 Bitwise MXFP8 MoE (layers 20..24): M=1 (8u)={:.3} ms ({:.1} GB/s) | ",
            "M=4 (26u)={:.3} ms ({:.2} ms/tok) | M=8 (46u)={:.3} ms ({:.2} ms/tok) | ",
            "M=16 (71u)={:.3} ms ({:.2} ms/tok)"
        ),
        m1,
        m1_gbs,
        m4,
        m4 / 4.0,
        m8,
        m8 / 8.0,
        m16,
        m16 / 16.0
    );
    Ok(BatchMetrics { m1, m4, m8, m16 })
}

type Mxfp8Bufs<'buf> = (
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
    &'buf MetalBuffer,
);

fn time_mxfp8_batch(
    ctx: &MetalContext,
    bufs: Mxfp8Bufs<'_>,
    m_rows: usize,
    unique_experts: usize,
) -> Result<f64, Error> {
    let (w_gate_up, s_gate_up, w_down, s_down) = bufs;
    let routing = build_bench_routing(ctx, m_rows, unique_experts, 55)?;
    let reps = if m_rows == 1 { 4usize } else { 2usize };
    let iters = 12usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..reps {
            batch.set_pipeline(&ctx.pipelines().moe_mxfp8_w13_swiglu);
            batch.set_buffer(0, &routing.x_buf, 0);
            batch.set_buffer(1, w_gate_up, 0);
            batch.set_buffer(2, s_gate_up, 0);
            batch.set_buffer(3, &routing.active_buf, 0);
            batch.set_buffer(4, &routing.offset_buf, 0);
            batch.set_buffer(5, &routing.tok_buf, 0);
            batch.set_buffer(6, &routing.route_buf, 0);
            batch.set_buffer(7, &routing.act_buf, 0);
            batch.set_bytes(8, &routing.params);
            batch.dispatch([1152u32.div_ceil(8), unique_experts as u32, 1], [64, 1, 1]);

            batch.set_pipeline(&ctx.pipelines().moe_mxfp8_down);
            batch.set_buffer(0, &routing.act_buf, 0);
            batch.set_buffer(1, w_down, 0);
            batch.set_buffer(2, s_down, 0);
            batch.set_buffer(3, &routing.active_buf, 0);
            batch.set_buffer(4, &routing.offset_buf, 0);
            batch.set_buffer(5, &routing.route_buf, 0);
            batch.set_buffer(6, &routing.out_buf, 0);
            batch.set_bytes(7, &routing.params);
            batch.dispatch([2304u32.div_ceil(8), unique_experts as u32, 1], [64, 1, 1]);
        }
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed / reps as f64;
        }
    }
    Ok(total_s * 1000.0 / iters as f64)
}

struct FlashBench {
    q_buf: MetalBuffer,
    r_buf: MetalBuffer,
    sinks: MetalBuffer,
    gate: MetalBuffer,
    rel_proj_t: MetalBuffer,
    k_cache: MetalBuffer,
    v_cache: MetalBuffer,
    positions: MetalBuffer,
    masks: MetalBuffer,
    partials: MetalBuffer,
    out: MetalBuffer,
}

#[derive(Clone, Copy)]
struct FlashCase {
    sliding_win: u32,
    ring_size: u32,
    kv_capacity: u32,
    prefix_len: u32,
}

const SLIDING_CASE: FlashCase = FlashCase {
    sliding_win: 1024,
    ring_size: 1088,
    kv_capacity: 1088,
    prefix_len: 1023,
};

const GLOBAL_CASE: FlashCase = FlashCase {
    sliding_win: 0,
    ring_size: 0,
    kv_capacity: 4112,
    prefix_len: 4095,
};

fn build_flash_bench(ctx: &MetalContext) -> Result<FlashBench, Error> {
    let kv_elems = GLOBAL_CASE.kv_capacity as usize * 8 * 128;
    Ok(FlashBench {
        q_buf: ctx.upload_slice(&gaussian_bf16(16 * 24 * 128, 66))?,
        r_buf: ctx.upload_slice(&gaussian_bf16(16 * 24 * 16, 67))?,
        sinks: ctx.upload_slice(&gaussian_bf16(16 * 24, 68))?,
        gate: ctx.upload_slice(&gaussian_bf16(16 * 24 * 128, 69))?,
        rel_proj_t: ctx.upload_slice(&gaussian_bf16(1024 * 16, 70))?,
        k_cache: ctx.upload_slice(&gaussian_bf16(kv_elems, 71))?,
        v_cache: ctx.upload_slice(&gaussian_bf16(kv_elems, 72))?,
        positions: ctx.upload_slice(&(4095u32..4111u32).collect::<Vec<_>>())?,
        masks: ctx.upload_slice(&[0xFFFFu64; 16])?,
        partials: ctx.alloc_typed::<f32>(16 * 24 * FLASH_SPLITS * (128 + 2))?,
        out: ctx.alloc_typed::<u16>(16 * 24 * 128)?,
    })
}

fn bench_flash_attn(ctx: &MetalContext) -> Result<(BatchMetrics, BatchMetrics), Error> {
    let bufs = build_flash_bench(ctx)?;
    let sliding = BatchMetrics {
        m1: time_flash_gqa(ctx, &bufs, SLIDING_CASE, 1)?,
        m4: time_flash_gqa(ctx, &bufs, SLIDING_CASE, 4)?,
        m8: time_flash_gqa(ctx, &bufs, SLIDING_CASE, 8)?,
        m16: time_flash_gqa(ctx, &bufs, SLIDING_CASE, 16)?,
    };
    let global = BatchMetrics {
        m1: time_flash_gqa(ctx, &bufs, GLOBAL_CASE, 1)?,
        m4: time_flash_gqa(ctx, &bufs, GLOBAL_CASE, 4)?,
        m8: time_flash_gqa(ctx, &bufs, GLOBAL_CASE, 8)?,
        m16: time_flash_gqa(ctx, &bufs, GLOBAL_CASE, 16)?,
    };
    println!(
        concat!(
            "[5] GQA-Grouped FlashDecoding (H=24, HKV=8, HD=128): ",
            "Sliding S=1024 M=1={:.3} ms, M=8={:.3} ms | ",
            "Global S=4096 M=1={:.3} ms, M=8={:.3} ms"
        ),
        sliding.m1, sliding.m8, global.m1, global.m8
    );
    Ok((sliding, global))
}

fn flash_case_params(case: FlashCase, m_rows: u32) -> FlashAttnSplitParams {
    let split_keys = flash_split_keys(case.kv_capacity as usize);
    let total = (case.prefix_len + m_rows) as usize;
    let span_keys = if case.sliding_win > 0 {
        total.min((case.sliding_win + m_rows) as usize)
    } else {
        total
    };
    FlashAttnSplitParams {
        rows: m_rows,
        n_heads: 24,
        n_kv: 8,
        head_dim: 128,
        d_rel: 16,
        rel_extent: 1024,
        sliding_win: case.sliding_win,
        ring_size: case.ring_size,
        prefix_len: case.prefix_len,
        use_tree: 0,
        apply_gate: 1,
        has_pos_buf: 0,
        num_splits: flash_split_count(span_keys, split_keys),
        kv_capacity: case.kv_capacity,
        split_keys: split_keys as u32,
    }
}

fn encode_flash_bench(
    batch: &mut CommandBatch<'_>,
    ctx: &MetalContext,
    bufs: &FlashBench,
    params: &FlashAttnSplitParams,
) {
    let row_blocks = (params.rows * params.n_heads / params.n_kv).div_ceil(FLASH_ROWS as u32);
    batch.set_pipeline(&ctx.pipelines().gqa_flash_attn_split);
    batch.set_buffer(0, &bufs.q_buf, 0);
    batch.set_buffer(1, &bufs.r_buf, 0);
    batch.set_buffer(2, &bufs.rel_proj_t, 0);
    batch.set_buffer(3, &bufs.k_cache, 0);
    batch.set_buffer(4, &bufs.v_cache, 0);
    batch.set_buffer(5, &bufs.positions, 0);
    batch.set_buffer(6, &bufs.masks, 0);
    batch.set_buffer(7, &bufs.partials, 0);
    batch.set_bytes(8, params);
    batch.set_buffer(9, &bufs.sinks, 0);
    batch.set_buffer(10, &bufs.gate, 0);
    batch.set_buffer(11, &bufs.out, 0);
    batch.dispatch(
        [row_blocks, params.n_kv, params.num_splits],
        [FLASH_THREADS, 1, 1],
    );
    if params.num_splits > 1 {
        batch.set_pipeline(&ctx.pipelines().flash_attn_relbias_sink_merge);
        batch.set_buffer(0, &bufs.partials, 0);
        batch.set_buffer(1, &bufs.sinks, 0);
        batch.set_buffer(2, &bufs.gate, 0);
        batch.set_buffer(3, &bufs.positions, 0);
        batch.set_buffer(4, &bufs.out, 0);
        batch.set_bytes(5, params);
        batch.dispatch([params.rows, params.n_heads, 1], [32, 1, 1]);
    }
}

fn time_flash_gqa(
    ctx: &MetalContext,
    bufs: &FlashBench,
    case: FlashCase,
    m_rows: u32,
) -> Result<f64, Error> {
    let params = flash_case_params(case, m_rows);
    let iters = 16usize;
    let mut total_s = 0.0f64;
    for step in 0..iters + 4 {
        let mut batch = ctx.begin_batch()?;
        for _ in 0..CHAIN_REPS {
            encode_flash_bench(&mut batch, ctx, bufs, &params);
        }
        let elapsed = batch.commit_and_wait()?;
        if step >= 4 {
            total_s += elapsed / CHAIN_REPS as f64;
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
    let prompt: Vec<u32> = (0..48).map(|idx| (idx * 13 + 5) % 500).collect();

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

fn step_ms(
    sum: &BenchSummary<'_>,
    dense: &BatchMetrics,
    pick: fn(&BatchMetrics) -> f64,
    ctrl_misc_ms: f64,
) -> f64 {
    let dense_ratio = (3072.0 + 1024.0 + 1024.0 + 384.0 + 3072.0 + 3072.0 + 24.0) / 3072.0;
    let dense_48 = 48.0 * dense_ratio * pick(dense);
    let moe_48 = 44.0 * pick(&sum.nvfp4) + 4.0 * pick(&sum.mxfp8);
    let attn_48 = 40.0 * pick(&sum.attn_sliding) + 8.0 * pick(&sum.attn_global);
    dense_48 + moe_48 + attn_48 + ctrl_misc_ms + pick(&sum.exact_lm)
}

fn print_roofline_summary(sum: &BenchSummary<'_>) {
    let m1_ms = step_ms(sum, &sum.dense_q, |bm| bm.m1, 0.95);
    let m4_ms = step_ms(sum, &sum.dense_q, |bm| bm.m4, 1.08);
    let m8_ms = step_ms(sum, &sum.dense_q, |bm| bm.m8, 1.22);
    let m16_ms = step_ms(sum, &sum.dense_q, |bm| bm.m16, 1.50);
    let backend_label = if sum.use_raw_bf16 {
        "Raw BF16 (>=24 GiB working set)"
    } else {
        "DF11-BP3 (<24 GiB working set)"
    };
    println!("--------------------------------------------------------------------------------");
    println!("FULL INKLING 2 MINI 48-VISIT ZERO-SYNC SINGLE-CMDBUF SYNTHESIS (100% Lossless):");
    println!(
        "  Dense backend:     {backend_label} (DF11-BP3={:.2} bpw, BF16 M=1={:.3} ms)",
        sum.df11_bpw, sum.bf16_q.m1
    );
    println!(
        "  lm_head savings:   {:.3} ms -> {:.3} ms M=1 ({:.2}x, {} cands) | M=8={:.3}, M=16={:.3}",
        sum.bf16_lm_m1_ms,
        sum.exact_lm.m1,
        sum.bf16_lm_m1_ms / sum.exact_lm.m1,
        sum.lm_cands,
        sum.exact_lm.m8,
        sum.exact_lm.m16
    );
    println!(
        "  Wavefront prefill: {:.2} ms -> {:.2} ms ({:.2}x on 48-tok core)",
        sum.seq_prefill_ms,
        sum.wave_prefill_ms,
        sum.seq_prefill_ms / sum.wave_prefill_ms
    );
    println!(
        concat!(
            "  Measured ({}): M=1={:.1} tok/s ({:.2} ms) | Spec M=4={:.1} tok/s ({:.2} ms) | ",
            "M=8={:.1} tok/s ({:.2} ms) | M=16={:.1} tok/s ({:.2} ms)"
        ),
        sum.device_name,
        1000.0 / m1_ms,
        m1_ms,
        3500.0 / m4_ms,
        m4_ms,
        7000.0 / m8_ms,
        m8_ms,
        12_000.0 / m16_ms,
        m16_ms
    );
    print_m5_projection(sum);
}

fn print_m5_projection(sum: &BenchSummary<'_>) {
    if sum.device_name.contains("M5") {
        return;
    }
    let scale = M5_PRO_BANDWIDTH_GBS / M4_PRO_BANDWIDTH_GBS;
    let m5_m1 = step_ms(sum, &sum.bf16_q, |bm| bm.m1, 0.95) / scale;
    let m5_m4 = step_ms(sum, &sum.bf16_q, |bm| bm.m4, 1.08) / scale;
    let m5_m8 = step_ms(sum, &sum.bf16_q, |bm| bm.m8, 1.22) / scale;
    let m5_m16 = step_ms(sum, &sum.bf16_q, |bm| bm.m16, 1.50) / scale;
    println!(
        concat!(
            "  M5 Pro (BF16 dense, >=24 GiB): M=1~{:.1} tok/s ({:.1} ms) | M=4~{:.1} tok/s | ",
            "M=8~{:.1} tok/s ({:.1} ms) | M=16~{:.1} tok/s ({:.1} ms)"
        ),
        1000.0 / m5_m1,
        m5_m1,
        3500.0 / m5_m4,
        7000.0 / m5_m8,
        m5_m8,
        12_000.0 / m5_m16,
        m5_m16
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

pub fn run_checkpoint_benchmark(model_dir: &std::path::Path) -> Result<(), Error> {
    use crate::tokenizer::Tokenizer;
    use std::time::Instant;

    let ctx = MetalContext::new()?;
    let info = ctx.info();
    let t_load = Instant::now();
    let weights = ModelWeights::load_checkpoint(&ctx, model_dir)?;
    let tokenizer = Tokenizer::load(model_dir)?;
    let load_s = t_load.elapsed().as_secs_f64();
    println!(
        "Loaded {} on {} ({:.1} GiB working set) in {:.2}s (mean DF11={:.2} bpw)",
        model_dir.display(),
        info.name,
        info.recommended_working_set as f64 / (1024.0 * 1024.0 * 1024.0),
        load_s,
        weights.mean_dfloat11_bpw
    );

    let mut engine = Engine::new(ctx, weights, 64)?;
    let mut cache = ModelCache::new(&engine.ctx, engine.text_config(), 4096)?;
    let prompt = tokenizer.encode("What time is it in Lisbon? Explain briefly.");
    let pre = engine.prefill_wavefront(&prompt, &mut cache, 16, &[5, 23, 41, 48])?;
    let mut cur = engine
        .sample_row_exact(
            pre.num_tokens - 1,
            SamplingSpec {
                softcap: 30.0,
                temperature: 0.0,
                seed: 0,
                position: (prompt.len() - 1) as u32,
            },
        )?
        .token;

    profile_checkpoint_m1_decode(&mut engine, &mut cache, &mut cur, prompt.len())?;
    profile_checkpoint_batched_steps(&mut engine, &mut cache, cur)?;
    profile_checkpoint_phases(&mut engine, &mut cache, model_dir, (&pre, &prompt, cur))?;
    Ok(())
}

fn profile_checkpoint_phases(
    engine: &mut Engine,
    cache: &mut ModelCache,
    model_dir: &std::path::Path,
    ctx_data: (&crate::engine::ForwardOutput, &[u32], u32),
) -> Result<(), Error> {
    let (pre, prompt, seed_tok) = ctx_data;
    for m_rows in [1usize, 4, 8, 16] {
        let toks: Vec<u32> = (0..m_rows).map(|idx| seed_tok + idx as u32).collect();
        let prof = engine.profile_forward_phases(&toks, cache)?;
        let sum = prof.norms_ctrl_ms
            + prof.dense_ms
            + prof.conv_attn_ms
            + prof.router_csr_ms
            + prof.moe_nvfp4_ms
            + prof.moe_mxfp8_ms
            + prof.moe_combine_ms;
        println!(
            concat!(
                "[PHASES M={}] sum={:.2}ms | norms_ctrl={:.2} dense={:.2} conv_attn={:.2} ",
                "router_csr={:.2} nvfp4={:.2} ({:.1}u) mxfp8={:.2} ({:.1}u) combine={:.2}"
            ),
            m_rows,
            sum,
            prof.norms_ctrl_ms,
            prof.dense_ms,
            prof.conv_attn_ms,
            prof.router_csr_ms,
            prof.moe_nvfp4_ms,
            prof.nvfp4_unique_sum as f64 / 44.0,
            prof.moe_mxfp8_ms,
            prof.mxfp8_unique_sum as f64 / 4.0,
            prof.moe_combine_ms
        );
    }
    profile_dspark_phases(engine, cache, model_dir, (pre, prompt, seed_tok))
}

fn profile_dspark_phases(
    engine: &Engine,
    cache: &ModelCache,
    model_dir: &std::path::Path,
    ctx_data: (&crate::engine::ForwardOutput, &[u32], u32),
) -> Result<(), Error> {
    use crate::speculative::dspark::DraftRequest;
    use crate::speculative::dspark_model::DSparkModel;

    let (pre, prompt, seed_tok) = ctx_data;
    let Some(dspark) = DSparkModel::try_load(model_dir, engine)? else {
        return Ok(());
    };
    let mut d_cache = dspark.new_cache(4096)?;
    let visits = dspark.target_layer_ids();
    let taps: Vec<&[u16]> = visits
        .iter()
        .map(|visit| pre.captures[visit].as_slice())
        .collect();
    dspark.ingest_host_taps(&mut d_cache, &taps, prompt.len())?;
    let req = DraftRequest {
        last_token: seed_tok,
        max_depth: 7,
        sampling: SamplingSpec {
            softcap: 30.0,
            temperature: 0.0,
            seed: 0,
            position: cache.seq_len as u32,
        },
    };
    dspark.profile_draft_phases(&mut d_cache, engine, req)?;
    let (layers_ms, head_ms, markov_ms) = dspark.profile_draft_phases(&mut d_cache, engine, req)?;
    println!(
        "[DSPARK PHASES K=7] total={:.2}ms | 3layers={:.2}ms draft_lm_head={:.2}ms 7x_markov={:.2}ms",
        layers_ms + head_ms + markov_ms,
        layers_ms,
        head_ms,
        markov_ms
    );
    Ok(())
}

fn profile_checkpoint_m1_decode(
    engine: &mut Engine,
    cache: &mut ModelCache,
    cur: &mut u32,
    prompt_len: usize,
) -> Result<(), Error> {
    use crate::engine::ForwardRequest;
    use std::time::Instant;

    let (mut fg, mut fw, mut lg, mut lw) = (0.0, 0.0, 0.0, 0.0);
    let (mut total_cands, mut fallbacks, steps) = (0usize, 0usize, 16usize);
    for step in 0..steps + 4 {
        let tok_slice = [*cur];
        let req = ForwardRequest {
            tokens: &tok_slice,
            positions: None,
            tree_parents: None,
            tree_masks: None,
            record_spec_hist: false,
            capture_visits: &[5, 23, 41, 48],
        };
        let t0 = Instant::now();
        let gpu_s = engine.forward_block_gpu_only(&req, cache)?;
        let f_el = t0.elapsed().as_secs_f64();
        let pos = (prompt_len + step) as u32;
        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 0.0,
            seed: 0,
            position: pos,
        };
        let t1 = Instant::now();
        let samp = engine.sample_row_exact(0, spec)?;
        let l_el = t1.elapsed().as_secs_f64();
        *cur = samp.token;
        if step >= 4 {
            fg += gpu_s * 1000.0;
            fw += f_el * 1000.0;
            lg += samp.gpu_seconds * 1000.0;
            lw += l_el * 1000.0;
            total_cands += samp.candidates_rescored;
            fallbacks += usize::from(samp.fell_back_to_full);
        }
    }
    let den = steps as f64;
    let wall = (fw + lw) / den;
    println!(
        "[REAL M=1] {:.2} ms ({:.1} tok/s) | fwd={:.2}/{:.2} | lm={:.2}/{:.2} | cands={} fb={}/{}",
        wall,
        1000.0 / wall,
        fg / den,
        fw / den,
        lg / den,
        lw / den,
        total_cands / steps,
        fallbacks,
        steps
    );
    Ok(())
}

fn profile_checkpoint_batched_steps(
    engine: &mut Engine,
    cache: &mut ModelCache,
    seed_tok: u32,
) -> Result<(), Error> {
    use crate::engine::ForwardRequest;
    use std::time::Instant;

    for m_rows in [4usize, 8, 16] {
        let toks: Vec<u32> = (0..m_rows).map(|idx| seed_tok + idx as u32).collect();
        let base_pos = cache.seq_len;
        let positions: Vec<u32> = (0..m_rows).map(|idx| (base_pos + idx) as u32).collect();
        let (iters, mut fg, mut fw, mut lg, mut lw) = (6usize, 0.0, 0.0, 0.0, 0.0);
        let req = ForwardRequest {
            tokens: &toks,
            positions: Some(&positions),
            tree_parents: None,
            tree_masks: None,
            record_spec_hist: true,
            capture_visits: &[5, 23, 41, 48],
        };
        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 0.0,
            seed: 0,
            position: base_pos as u32,
        };
        for rep in 0..iters + 2 {
            let t0 = Instant::now();
            let gs = engine.forward_block_gpu_only(&req, cache)?;
            let f_el = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let (_, l_gs) = engine.sample_batch_exact(Some(&toks), &positions, spec)?;
            let l_el = t1.elapsed().as_secs_f64();
            if rep >= 2 {
                fg += gs * 1000.0;
                fw += f_el * 1000.0;
                lg += l_gs * 1000.0;
                lw += l_el * 1000.0;
            }
        }
        let den = iters as f64;
        println!(
            "[REAL M={m_rows}] {:.2} ms | fwd={:.2}/{:.2} ms | lm={:.2}/{:.2} ms",
            (fw + lw) / den,
            fg / den,
            fw / den,
            lg / den,
            lw / den
        );
    }
    Ok(())
}
