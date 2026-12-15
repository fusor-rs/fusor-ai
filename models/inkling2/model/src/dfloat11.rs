//! Lossless BF16 weight compression (`DF11-BP3`): packed 3-bit bit-plane
//! exponent codes indexing a 7-entry scalar-register dictionary plus a
//! popcount-indexed sparse raw-exponent escape stream.

use crate::Error;
use crate::gpu::params::DFloat11Params;
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};

const BLOCK_WEIGHTS: usize = 32;
const QUAD_BLOCKS: usize = 4;
const ESCAPE_CODE: u8 = 7;

pub struct DFloat11Host {
    pub rows: usize,
    pub cols: usize,
    pub k_blocks: usize,
    pub quad_stride: usize,
    pub top7_packed: u64,
    pub sm_bytes: Vec<u8>,
    pub exp_planes: Vec<u32>,
    pub quad_exc_base: Vec<u32>,
    pub exc_bytes: Vec<u8>,
}

pub struct DFloat11Matrix {
    pub rows: usize,
    pub cols: usize,
    pub k_blocks: usize,
    pub quad_stride: usize,
    pub top7_packed: u64,
    pub sm_bytes: MetalBuffer,
    pub exp_planes: MetalBuffer,
    pub quad_exc_base: MetalBuffer,
    pub exc_bytes: MetalBuffer,
}

pub struct GemvTarget<'buf> {
    pub input_bf16: &'buf MetalBuffer,
    pub out_bf16: &'buf MetalBuffer,
    pub out_f32: &'buf MetalBuffer,
    pub rows: usize,
    pub write_f32: bool,
}

pub(crate) struct SplitTarget<'buf> {
    pub in0: &'buf MetalBuffer,
    pub in1: &'buf MetalBuffer,
    pub outs: [&'buf MetalBuffer; 4],
    pub dummy_f32: &'buf MetalBuffer,
    pub rows: usize,
    pub splits: [u32; 3],
    pub in_split_row: u32,
    pub write_f32: bool,
}

impl DFloat11Host {
    /// Compresses a row-major `[rows, cols]` BF16 matrix bit-for-bit losslessly.
    pub fn encode(bf16_weights: &[u16], rows: usize, cols: usize) -> Self {
        assert_eq!(
            bf16_weights.len(),
            rows * cols,
            "BF16 buffer length must match rows * cols"
        );
        let k_blocks = cols.div_ceil(BLOCK_WEIGHTS);
        let quad_stride = k_blocks.div_ceil(QUAD_BLOCKS);
        let (exp_to_code, top7_packed) = build_top7_exponents(bf16_weights);

        let mut sm_bytes = vec![0u8; rows * k_blocks * BLOCK_WEIGHTS];
        let mut exp_planes = vec![0u32; rows * k_blocks * 3];
        let mut quad_exc_base = vec![0u32; rows * quad_stride];
        let mut exc_bytes = Vec::new();

        for row in 0..rows {
            let row_slice = &bf16_weights[row * cols..(row + 1) * cols];
            let sm_row =
                &mut sm_bytes[row * k_blocks * BLOCK_WEIGHTS..(row + 1) * k_blocks * BLOCK_WEIGHTS];
            let planes_row = &mut exp_planes[row * k_blocks * 3..(row + 1) * k_blocks * 3];
            let quad_row = &mut quad_exc_base[row * quad_stride..(row + 1) * quad_stride];
            encode_row(
                row_slice,
                &exp_to_code,
                (sm_row, planes_row, quad_row),
                &mut exc_bytes,
            );
        }
        if exc_bytes.is_empty() {
            exc_bytes.resize(4, 0);
        }
        Self {
            rows,
            cols,
            k_blocks,
            quad_stride,
            top7_packed,
            sm_bytes,
            exp_planes,
            quad_exc_base,
            exc_bytes,
        }
    }

    /// Bit-exact CPU decode back to `[rows, cols]` BF16, used to verify lossless parity.
    pub fn decode(&self) -> Vec<u16> {
        let mut output = vec![0u16; self.rows * self.cols];
        for row in 0..self.rows {
            decode_row(
                self,
                row,
                &mut output[row * self.cols..(row + 1) * self.cols],
            );
        }
        output
    }

    pub fn compressed_bytes(&self) -> usize {
        let exc_len = if self.exc_bytes.len() == 4 && self.quad_exc_base.iter().all(|&off| off == 0)
        {
            self.real_escape_count()
        } else {
            self.exc_bytes.len()
        };
        self.sm_bytes.len()
            + self.exp_planes.len() * size_of::<u32>()
            + self.quad_exc_base.len() * size_of::<u32>()
            + exc_len
    }

    fn real_escape_count(&self) -> usize {
        self.exp_planes
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pl| (pl[0] & pl[1] & pl[2]).count_ones() as usize)
            .sum()
    }

    pub fn original_bytes(&self) -> usize {
        self.rows * self.cols * size_of::<u16>()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() as f64 * 8.0) / (self.rows * self.cols).max(1) as f64
    }

    pub fn upload(&self, ctx: &MetalContext) -> Result<DFloat11Matrix, Error> {
        Ok(DFloat11Matrix {
            rows: self.rows,
            cols: self.cols,
            k_blocks: self.k_blocks,
            quad_stride: self.quad_stride,
            top7_packed: self.top7_packed,
            sm_bytes: ctx.upload_slice(&self.sm_bytes)?,
            exp_planes: ctx.upload_slice(&self.exp_planes)?,
            quad_exc_base: ctx.upload_slice(&self.quad_exc_base)?,
            exc_bytes: ctx.upload_slice(&self.exc_bytes)?,
        })
    }
}

impl DFloat11Matrix {
    pub fn from_bf16(
        ctx: &MetalContext,
        bf16_weights: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Self, f64), Error> {
        let host = DFloat11Host::encode(bf16_weights, rows, cols);
        let bpw = host.bits_per_weight();
        Ok((host.upload(ctx)?, bpw))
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
        let params = DFloat11Params {
            top7_packed: self.top7_packed,
            rows: target.rows as u32,
            cols: self.rows as u32,
            inner: self.cols as u32,
            k_blocks: self.k_blocks as u32,
            quad_stride: self.quad_stride as u32,
            out_f32: u32::from(target.write_f32),
            split0: target.splits[0],
            split1: target.splits[1],
            split2: target.splits[2],
            in_split_row: target.in_split_row,
        };
        let use_tiled = target.rows >= 3
            && (target.in_split_row == 0 || target.in_split_row.is_multiple_of(32));
        let pipeline = if use_tiled {
            &ctx.pipelines().dfloat11_gemm_tiled
        } else {
            &ctx.pipelines().dfloat11_gemv_rows
        };
        batch.set_pipeline(pipeline);
        batch.set_buffer(0, target.in0, 0);
        batch.set_buffer(1, target.in1, 0);
        batch.set_buffer(2, &self.sm_bytes, 0);
        batch.set_buffer(3, &self.exp_planes, 0);
        batch.set_buffer(4, &self.quad_exc_base, 0);
        batch.set_buffer(5, &self.exc_bytes, 0);
        batch.set_buffer(6, target.outs[0], 0);
        batch.set_buffer(7, target.outs[1], 0);
        batch.set_buffer(8, target.outs[2], 0);
        batch.set_buffer(9, target.outs[3], 0);
        batch.set_buffer(10, target.dummy_f32, 0);
        batch.set_bytes(11, &params);
        if use_tiled {
            batch.dispatch(
                [
                    (self.rows as u32).div_ceil(32),
                    (target.rows as u32).div_ceil(32),
                    1,
                ],
                [128, 1, 1],
            );
        } else {
            batch.dispatch([(self.rows as u32).div_ceil(4), 1, 1], [64, 1, 1]);
        }
    }
}

fn build_top7_exponents(bf16_weights: &[u16]) -> ([u8; 256], u64) {
    let mut freq = [0u64; 256];
    for &bits in bf16_weights {
        freq[((bits >> 7) & 0xFF) as usize] += 1;
    }
    let mut ranked: Vec<(u64, u8)> = freq
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count > 0)
        .map(|(exp, &count)| (count, exp as u8))
        .collect();
    ranked.sort_unstable_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));

    let mut exp_to_code = [ESCAPE_CODE; 256];
    let mut top7_packed = 0u64;
    for (code_idx, &(_, exp)) in ranked.iter().take(7).enumerate() {
        exp_to_code[exp as usize] = code_idx as u8;
        top7_packed |= u64::from(exp) << (code_idx * 8);
    }
    (exp_to_code, top7_packed)
}

fn encode_row(
    row_slice: &[u16],
    exp_to_code: &[u8; 256],
    dst: (&mut [u8], &mut [u32], &mut [u32]),
    exc_bytes: &mut Vec<u8>,
) {
    let (sm_row, planes_row, quad_row) = dst;
    let k_blocks = planes_row.len() / 3;
    for blk in 0..k_blocks {
        if (blk & 3) == 0 {
            quad_row[blk >> 2] = u32::try_from(exc_bytes.len()).expect("DF11 escapes fit in u32");
        }
        let (mut p0, mut p1, mut p2) = (0u32, 0u32, 0u32);
        for off in 0..BLOCK_WEIGHTS {
            let col = blk * BLOCK_WEIGHTS + off;
            let bits = match row_slice.get(col) {
                Some(&val) => val,
                None => 0,
            };
            sm_row[blk * BLOCK_WEIGHTS + off] = (((bits >> 8) & 0x80) | (bits & 0x7F)) as u8;
            let code = if col < row_slice.len() {
                let exp = ((bits >> 7) & 0xFF) as u8;
                let mapped = exp_to_code[exp as usize];
                if mapped == ESCAPE_CODE {
                    exc_bytes.push(exp);
                }
                mapped
            } else {
                0
            };
            p0 |= u32::from(code & 1) << off;
            p1 |= u32::from((code >> 1) & 1) << off;
            p2 |= u32::from((code >> 2) & 1) << off;
        }
        planes_row[blk * 3] = p0;
        planes_row[blk * 3 + 1] = p1;
        planes_row[blk * 3 + 2] = p2;
    }
}

fn decode_row(host: &DFloat11Host, row: usize, out_row: &mut [u16]) {
    let sm_base = row * host.k_blocks * BLOCK_WEIGHTS;
    let pl_base = row * host.k_blocks * 3;
    let qd_base = row * host.quad_stride;

    for blk in 0..host.k_blocks {
        let quad_start = blk & !3;
        let mut exc_idx = host.quad_exc_base[qd_base + (blk >> 2)] as usize;
        for prev in quad_start..blk {
            let pp = &host.exp_planes[pl_base + prev * 3..pl_base + prev * 3 + 3];
            exc_idx += (pp[0] & pp[1] & pp[2]).count_ones() as usize;
        }
        let pl = &host.exp_planes[pl_base + blk * 3..pl_base + blk * 3 + 3];
        for off in 0..BLOCK_WEIGHTS {
            let col = blk * BLOCK_WEIGHTS + off;
            let Some(slot) = out_row.get_mut(col) else {
                break;
            };
            let code =
                ((pl[0] >> off) & 1) | (((pl[1] >> off) & 1) << 1) | (((pl[2] >> off) & 1) << 2);
            let exp = if code == u32::from(ESCAPE_CODE) {
                let raw = u16::from(host.exc_bytes[exc_idx]);
                exc_idx += 1;
                raw
            } else {
                ((host.top7_packed >> (code * 8)) & 0xFF) as u16
            };
            let sm = u16::from(host.sm_bytes[sm_base + blk * BLOCK_WEIGHTS + off]);
            *slot = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DFloat11Host, DFloat11Matrix, GemvTarget};
    use crate::float16::{bf16_to_f32, f32_to_bf16};
    use crate::gpu::MetalContext;
    use crate::gpu::params::GemmParams;

    fn pseudo_gaussian_bf16(count: usize, seed: u64) -> Vec<u16> {
        let mut state = seed;
        let mut next_u = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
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

    #[test]
    fn df11_bp3_roundtrip_is_bit_exact_across_all_65536_bf16_patterns_and_compresses() {
        let all_patterns: Vec<u16> = (0u32..=65_535).map(|val| val as u16).collect();
        let all_encoded = DFloat11Host::encode(&all_patterns, 64, 1024);
        assert_eq!(all_encoded.decode(), all_patterns);

        let rows = 128;
        let cols = 2304;
        let mut weights = pseudo_gaussian_bf16(rows * cols, 42);
        weights[0] = 0x0000;
        weights[1] = 0x8000;
        weights[2] = 0x0001;
        weights[3] = 0x7F7F;
        weights[4] = 0xFF7F;

        let encoded = DFloat11Host::encode(&weights, rows, cols);
        assert_eq!(encoded.decode(), weights);
        assert!(
            encoded.bits_per_weight() < 11.6,
            "expected < 11.6 bits/weight on Gaussian BF16, got {:.2}",
            encoded.bits_per_weight()
        );
    }

    fn assert_df11_case(
        ctx: &MetalContext,
        w_buf: &crate::gpu::MetalBuffer,
        df11_mat: &DFloat11Matrix,
        m_rows: usize,
    ) {
        let n_cols = df11_mat.rows;
        let k_inner = df11_mat.cols;
        let x_bf16 = pseudo_gaussian_bf16(m_rows * k_inner, 101 + m_rows as u64);
        let x_buf = ctx.upload_slice(&x_bf16).unwrap();
        let dummy_bf16 = ctx.alloc_typed::<u16>(m_rows * n_cols).unwrap();
        let out_ref = ctx.alloc_typed::<f32>(m_rows * n_cols).unwrap();
        let out_df11 = ctx.alloc_typed::<f32>(m_rows * n_cols).unwrap();

        let mut batch = ctx.begin_batch().unwrap();
        let gemm = GemmParams {
            rows: m_rows as u32,
            cols: n_cols as u32,
            inner: k_inner as u32,
            out_f32: 1,
        };
        let use_tiled = m_rows > 2;
        batch.set_pipeline(if use_tiled {
            &ctx.pipelines().bf16_gemm_tiled
        } else {
            &ctx.pipelines().bf16_gemv_rows
        });
        batch.set_buffer(0, &x_buf, 0);
        batch.set_buffer(1, w_buf, 0);
        batch.set_buffer(2, &dummy_bf16, 0);
        batch.set_buffer(3, &out_ref, 0);
        batch.set_bytes(4, &gemm);
        if use_tiled {
            batch.dispatch(
                [
                    (n_cols as u32).div_ceil(32),
                    (m_rows as u32).div_ceil(32),
                    1,
                ],
                [128, 1, 1],
            );
        } else {
            batch.dispatch([(n_cols as u32).div_ceil(8), 1, 1], [64, 1, 1]);
        }
        df11_mat.encode_gemv(
            ctx,
            &mut batch,
            &GemvTarget {
                input_bf16: &x_buf,
                out_bf16: &dummy_bf16,
                out_f32: &out_df11,
                rows: m_rows,
                write_f32: true,
            },
        );
        batch.commit_and_wait().unwrap();

        let max_diff = out_ref
            .as_slice::<f32>()
            .iter()
            .zip(out_df11.as_slice::<f32>())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "m_rows={m_rows}: DF11-BP3 diverged from BF16 by {max_diff}"
        );
    }

    #[test]
    fn df11_bp3_metal_gemv_and_gemm_match_bf16_reference() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let n_cols = 256usize;
        let k_inner = 2304usize;
        let w_bf16 = pseudo_gaussian_bf16(n_cols * k_inner, 202);
        let w_buf = ctx.upload_slice(&w_bf16).unwrap();
        let (df11_mat, bpw) = DFloat11Matrix::from_bf16(&ctx, &w_bf16, n_cols, k_inner).unwrap();
        assert!(bpw < 11.6);

        for m_rows in [1usize, 2, 4, 8, 12, 17] {
            assert_df11_case(&ctx, &w_buf, &df11_mat, m_rows);
            assert_raw_bf16_split_parity(&ctx, &w_bf16, &df11_mat, m_rows);
        }
    }

    fn assert_raw_bf16_split_parity(
        ctx: &MetalContext,
        w_bf16: &[u16],
        df11_mat: &DFloat11Matrix,
        m_rows: usize,
    ) {
        use super::SplitTarget;
        use crate::weights::DenseProjection;
        let (n_cols, k_inner) = (df11_mat.rows, df11_mat.cols);
        let raw_proj = DenseProjection::from_raw_bf16(ctx, w_bf16, n_cols, k_inner).unwrap();
        let x0 = ctx
            .upload_slice(&pseudo_gaussian_bf16(m_rows * k_inner, 301))
            .unwrap();
        let x1 = ctx
            .upload_slice(&pseudo_gaussian_bf16(m_rows * k_inner, 401))
            .unwrap();
        let dummy = ctx.alloc_typed::<f32>(16).unwrap();
        let df_outs = [
            ctx.alloc_typed::<u16>(m_rows * 128).unwrap(),
            ctx.alloc_typed::<u16>(m_rows * 128).unwrap(),
        ];
        let bf_outs = [
            ctx.alloc_typed::<u16>(m_rows * 128).unwrap(),
            ctx.alloc_typed::<u16>(m_rows * 128).unwrap(),
        ];
        let mut batch = ctx.begin_batch().unwrap();
        for (is_raw, outs) in [(false, &df_outs), (true, &bf_outs)] {
            let target = SplitTarget {
                in0: &x0,
                in1: &x1,
                outs: [&outs[0], &outs[1], &outs[1], &outs[1]],
                dummy_f32: &dummy,
                rows: m_rows,
                splits: [128, 256, 256],
                in_split_row: 128,
                write_f32: false,
            };
            if is_raw {
                raw_proj.encode_split(ctx, &mut batch, &target);
            } else {
                df11_mat.encode_split(ctx, &mut batch, &target);
            }
        }
        batch.commit_and_wait().unwrap();
        for (df_buf, bf_buf) in df_outs.iter().zip(&bf_outs) {
            let max_diff = df_buf
                .as_slice::<u16>()
                .iter()
                .zip(bf_buf.as_slice::<u16>())
                .map(|(&lhs, &rhs)| (bf16_to_f32(lhs) - bf16_to_f32(rhs)).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "m_rows={m_rows} split diff={max_diff}");
        }
    }

    fn assert_one_hot_chunk_exact(
        ctx: &MetalContext,
        df11_mat: &DFloat11Matrix,
        finite_patterns: &[u16],
        chunk_rows: usize,
    ) {
        let n_rows = df11_mat.rows;
        let k_cols = df11_mat.cols;
        let one_bf16 = f32_to_bf16(1.0);
        let mut eye = vec![0u16; k_cols * k_cols];
        for col in 0..k_cols {
            eye[col * k_cols + col] = one_bf16;
        }
        let out_bf16 = ctx.alloc_typed::<u16>(chunk_rows * n_rows).unwrap();
        let out_f32 = ctx.alloc_typed::<f32>(chunk_rows * n_rows).unwrap();

        for base_col in (0..k_cols).step_by(chunk_rows) {
            let x_slice = &eye[base_col * k_cols..(base_col + chunk_rows) * k_cols];
            let x_buf = ctx.upload_slice(x_slice).unwrap();
            let mut batch = ctx.begin_batch().unwrap();
            df11_mat.encode_gemv(
                ctx,
                &mut batch,
                &GemvTarget {
                    input_bf16: &x_buf,
                    out_bf16: &out_bf16,
                    out_f32: &out_f32,
                    rows: chunk_rows,
                    write_f32: true,
                },
            );
            df11_mat.encode_gemv(
                ctx,
                &mut batch,
                &GemvTarget {
                    input_bf16: &x_buf,
                    out_bf16: &out_bf16,
                    out_f32: &out_f32,
                    rows: chunk_rows,
                    write_f32: false,
                },
            );
            batch.commit_and_wait().unwrap();
            verify_one_hot_outputs(
                finite_patterns,
                out_f32.as_slice::<f32>(),
                out_bf16.as_slice::<u16>(),
                (n_rows, k_cols, base_col, chunk_rows),
            );
        }
    }

    // Metal compute shaders flush BF16/FP32 denormals (`exp == 0`) to `+0.0`; all 65,024 normal
    // finite BF16 patterns (`exp in 1..=254`) reconstruct to exact `to_bits()` identity.
    fn verify_one_hot_outputs(
        finite_patterns: &[u16],
        got_f32: &[f32],
        got_bf16: &[u16],
        dims: (usize, usize, usize, usize),
    ) {
        let (n_rows, k_cols, base_col, chunk_rows) = dims;
        for step in 0..chunk_rows {
            let col = base_col + step;
            for row in 0..n_rows {
                let expected_bits = finite_patterns[row * k_cols + col];
                let is_ftz = (expected_bits & 0x7F80) == 0;
                let expected_f32 = if is_ftz {
                    0.0f32
                } else {
                    bf16_to_f32(expected_bits)
                };
                let expected_u16 = if is_ftz { 0x0000 } else { expected_bits };
                let out_idx = step * n_rows + row;
                assert_eq!(
                    got_f32[out_idx].to_bits(),
                    expected_f32.to_bits(),
                    "f32 mismatch chunk={chunk_rows} row={row} col={col} bits={expected_bits:#06x}"
                );
                assert_eq!(
                    got_bf16[out_idx], expected_u16,
                    "bf16 mismatch chunk={chunk_rows} row={row} col={col} bits={expected_bits:#06x}"
                );
            }
        }
    }

    #[test]
    fn df11_bp3_gpu_kernels_reconstruct_all_finite_bf16_patterns_bit_exact() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let finite_patterns: Vec<u16> = (0u32..=65_535)
            .map(|val| val as u16)
            .filter(|&bits| (bits & 0x7F80) != 0x7F80)
            .collect();
        assert_eq!(finite_patterns.len(), 65_280);
        let n_rows = 1020usize;
        let k_cols = 64usize;
        let (df11_mat, _) =
            DFloat11Matrix::from_bf16(&ctx, &finite_patterns, n_rows, k_cols).unwrap();

        for chunk_rows in [1usize, 2, 4] {
            assert_one_hot_chunk_exact(&ctx, &df11_mat, &finite_patterns, chunk_rows);
        }
    }
}
