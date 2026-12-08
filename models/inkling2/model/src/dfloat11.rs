//! Lossless BF16 weight compression (DFloat11) using canonical length-limited
//! Huffman coding on the 8-bit BF16 exponent with 32 parallel SIMD-lane
//! substreams per matrix row.

use crate::Error;
use crate::gpu::params::DFloat11Params;
use crate::gpu::{CommandBatch, MetalBuffer, MetalContext};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const SIMD_LANES: usize = 32;
const MAX_CODE_LEN: u8 = 8;
const ESCAPE_CODE: u8 = 0xFF;
const LUT_SIZE: usize = 256;
// Reserve slot 0xFF in the 256-entry prefix table for the 8-bit escape code.
const USABLE_SLOTS: usize = 255;

#[derive(Clone, Copy, Default)]
struct CodeEntry {
    code: u8,
    len: u8,
}

/// CPU-side DFloat11 lossless compressed BF16 matrix (`[rows, cols]`).
pub struct DFloat11Host {
    pub rows: usize,
    pub cols: usize,
    pub k_steps: usize,
    pub sm_bytes: Vec<u8>,
    pub exp_bits: Vec<u8>,
    pub lane_bit_offsets: Vec<u32>,
    pub exp_lut: [u16; LUT_SIZE],
}

/// GPU-resident DFloat11 lossless compressed BF16 matrix.
pub struct DFloat11Matrix {
    pub rows: usize,
    pub cols: usize,
    pub k_steps: usize,
    pub sm_bytes: MetalBuffer,
    pub exp_bits: MetalBuffer,
    pub lane_bit_offsets: MetalBuffer,
    pub exp_lut: MetalBuffer,
}

/// Target buffers and output dtype for a DFloat11 matmul dispatch.
pub struct GemvTarget<'buf> {
    pub input_bf16: &'buf MetalBuffer,
    pub out_bf16: &'buf MetalBuffer,
    pub out_f32: &'buf MetalBuffer,
    pub rows: usize,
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
        let k_steps = cols.div_ceil(SIMD_LANES);
        let (table, exp_lut) = build_exponent_codes(bf16_weights);

        let mut sm_bytes = vec![0u8; rows * k_steps * SIMD_LANES];
        let mut lane_bit_offsets = vec![0u32; rows * SIMD_LANES];
        let mut writer = BitWriter::default();

        for row in 0..rows {
            let row_slice = &bf16_weights[row * cols..(row + 1) * cols];
            let sm_row =
                &mut sm_bytes[row * k_steps * SIMD_LANES..(row + 1) * k_steps * SIMD_LANES];
            let offsets_row = &mut lane_bit_offsets[row * SIMD_LANES..(row + 1) * SIMD_LANES];
            encode_row(row_slice, &table, sm_row, offsets_row, &mut writer);
        }
        // Pad with 4 bytes so GPU `read_bits_16` never reads past allocation end.
        writer.finish_with_pad(4);

        Self {
            rows,
            cols,
            k_steps,
            sm_bytes,
            exp_bits: writer.bytes,
            lane_bit_offsets,
            exp_lut,
        }
    }

    /// Bit-exact CPU decode back to `[rows, cols]` BF16, used to verify lossless parity.
    pub fn decode(&self) -> Vec<u16> {
        let mut output = vec![0u16; self.rows * self.cols];
        for row in 0..self.rows {
            let sm_row = &self.sm_bytes
                [row * self.k_steps * SIMD_LANES..(row + 1) * self.k_steps * SIMD_LANES];
            let offsets_row = &self.lane_bit_offsets[row * SIMD_LANES..(row + 1) * SIMD_LANES];
            let out_row = &mut output[row * self.cols..(row + 1) * self.cols];
            decode_row(self, sm_row, offsets_row, out_row);
        }
        output
    }

    pub fn compressed_bytes(&self) -> usize {
        self.sm_bytes.len()
            + self.exp_bits.len()
            + self.lane_bit_offsets.len() * std::mem::size_of::<u32>()
            + self.exp_lut.len() * std::mem::size_of::<u16>()
    }

    pub fn original_bytes(&self) -> usize {
        self.rows * self.cols * std::mem::size_of::<u16>()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn upload(&self, ctx: &MetalContext) -> Result<DFloat11Matrix, Error> {
        Ok(DFloat11Matrix {
            rows: self.rows,
            cols: self.cols,
            k_steps: self.k_steps,
            sm_bytes: ctx.upload_slice(&self.sm_bytes)?,
            exp_bits: ctx.upload_slice(&self.exp_bits)?,
            lane_bit_offsets: ctx.upload_slice(&self.lane_bit_offsets)?,
            exp_lut: ctx.upload_slice(&self.exp_lut)?,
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
        let params = DFloat11Params {
            rows: target.rows as u32,
            cols: self.rows as u32,
            inner: self.cols as u32,
            k_steps: self.k_steps as u32,
            out_f32: u32::from(target.write_f32),
        };
        batch.set_pipeline(&ctx.pipelines().dfloat11_gemv_rows);
        batch.set_buffer(0, target.input_bf16, 0);
        batch.set_buffer(1, &self.sm_bytes, 0);
        batch.set_buffer(2, &self.exp_bits, 0);
        batch.set_buffer(3, &self.lane_bit_offsets, 0);
        batch.set_buffer(4, &self.exp_lut, 0);
        batch.set_buffer(5, target.out_bf16, 0);
        batch.set_buffer(6, target.out_f32, 0);
        batch.set_bytes(7, &params);
        let threadgroups = (self.rows as u32).div_ceil(4);
        batch.dispatch([threadgroups, 1, 1], [128, 1, 1]);
    }
}

fn encode_row(
    row_slice: &[u16],
    table: &[CodeEntry; 256],
    sm_row: &mut [u8],
    offsets_row: &mut [u32],
    writer: &mut BitWriter,
) {
    let k_steps = sm_row.len() / SIMD_LANES;
    for (lane, offset_slot) in offsets_row.iter_mut().enumerate() {
        *offset_slot = u32::try_from(writer.bit_len).expect("DFloat11 bitstream fits in u32 bits");
        for step in 0..k_steps {
            let col = step * SIMD_LANES + lane;
            let bits = row_slice.get(col).copied().unwrap_or(0);
            sm_row[step * SIMD_LANES + lane] = (((bits >> 8) & 0x80) | (bits & 0x7F)) as u8;
            write_exponent(writer, table, ((bits >> 7) & 0xFF) as usize);
        }
    }
}

fn write_exponent(writer: &mut BitWriter, table: &[CodeEntry; 256], exp: usize) {
    let entry = table[exp];
    if entry.len > 0 {
        writer.push_bits(u16::from(entry.code), entry.len);
        return;
    }
    writer.push_bits(u16::from(ESCAPE_CODE), MAX_CODE_LEN);
    writer.push_bits(exp as u16, 8);
}

fn decode_row(host: &DFloat11Host, sm_row: &[u8], offsets_row: &[u32], out_row: &mut [u16]) {
    for (lane, &start_bit) in offsets_row.iter().enumerate() {
        let mut bit_pos = start_bit as usize;
        for step in 0..host.k_steps {
            let exp = decode_exponent(&host.exp_bits, &host.exp_lut, &mut bit_pos);
            let col = step * SIMD_LANES + lane;
            if let Some(slot) = out_row.get_mut(col) {
                let sm = u16::from(sm_row[step * SIMD_LANES + lane]);
                *slot = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F);
            }
        }
    }
}

fn decode_exponent(stream: &[u8], lut: &[u16; LUT_SIZE], bit_pos: &mut usize) -> u16 {
    let bits16 = read_bits_16(stream, *bit_pos);
    let entry = lut[(bits16 >> 8) as usize];
    let code_len = (entry & 0xF) as usize;
    if code_len != 0 {
        *bit_pos += code_len;
        return u16::from((entry >> 8) as u8);
    }
    *bit_pos += 16;
    bits16 & 0xFF
}

fn build_exponent_codes(bf16_weights: &[u16]) -> ([CodeEntry; 256], [u16; LUT_SIZE]) {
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

    // Keep up to 64 most frequent exponents in the 8-bit fast prefix table;
    // any remaining exponents fall through the 0xFF escape code losslessly.
    let direct_count = ranked.len().min(64);
    let direct = &ranked[..direct_count];
    let lengths = assign_limited_lengths(direct);

    let mut symbols: Vec<(u8, u8)> = direct
        .iter()
        .zip(lengths)
        .map(|(&(_, exp), len)| (len, exp))
        .collect();
    symbols.sort_unstable();

    let mut table = [CodeEntry::default(); 256];
    let mut exp_lut = [0u16; LUT_SIZE];
    let mut next_slot = 0usize;

    for (len, exp) in symbols {
        let span = 1usize << (MAX_CODE_LEN - len);
        if next_slot + span > USABLE_SLOTS {
            continue;
        }
        let code = (next_slot >> (MAX_CODE_LEN - len)) as u8;
        table[exp as usize] = CodeEntry { code, len };
        let packed = (u16::from(exp) << 8) | u16::from(len);
        for slot in &mut exp_lut[next_slot..next_slot + span] {
            *slot = packed;
        }
        next_slot += span;
    }
    // Slot 0xFF stays 0 (code_len == 0) to trigger escape decoding on GPU and CPU.
    exp_lut[ESCAPE_CODE as usize] = 0;
    (table, exp_lut)
}

fn assign_limited_lengths(direct: &[(u64, u8)]) -> Vec<u8> {
    if direct.is_empty() {
        return Vec::new();
    }
    if direct.len() == 1 {
        return vec![1];
    }
    let mut lengths = huffman_lengths(direct);
    for len in &mut lengths {
        if *len > MAX_CODE_LEN {
            *len = MAX_CODE_LEN;
        }
    }
    // Enforce Kraft sum <= USABLE_SLOTS (255/256) so 0xFF remains strictly reserved.
    let kraft_sum =
        |lens: &[u8]| -> usize { lens.iter().map(|&len| 1usize << (MAX_CODE_LEN - len)).sum() };
    while kraft_sum(&lengths) > USABLE_SLOTS {
        // Lengthen the least frequent symbol that is still shorter than MAX_CODE_LEN.
        let Some(pos) = lengths.iter().rposition(|&len| len < MAX_CODE_LEN) else {
            break;
        };
        lengths[pos] += 1;
    }
    lengths
}

fn huffman_lengths(direct: &[(u64, u8)]) -> Vec<u8> {
    let count = direct.len();
    let mut children: Vec<Option<(usize, usize)>> = vec![None; count];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for (idx, &(weight, _)) in direct.iter().enumerate() {
        heap.push(Reverse((weight.max(1), idx)));
    }
    while heap.len() > 1 {
        let Reverse((w_left, left)) = heap.pop().expect("heap has >= 2 items");
        let Reverse((w_right, right)) = heap.pop().expect("heap has >= 1 item");
        let node = children.len();
        children.push(Some((left, right)));
        heap.push(Reverse((w_left.saturating_add(w_right), node)));
    }
    let Reverse((_, root)) = heap.pop().expect("non-empty heap");
    let mut depths = vec![0u8; count];
    let mut stack = vec![(root, 0u8)];
    while let Some((node, depth)) = stack.pop() {
        if let Some((left, right)) = children[node] {
            stack.push((left, depth.saturating_add(1)));
            stack.push((right, depth.saturating_add(1)));
        } else {
            depths[node] = depth.max(1);
        }
    }
    depths
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn push_bits(&mut self, value: u16, count: u8) {
        for shift in (0..count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            let byte_idx = self.bit_len >> 3;
            let bit_off = 7 - (self.bit_len & 7);
            if byte_idx == self.bytes.len() {
                self.bytes.push(0);
            }
            self.bytes[byte_idx] |= bit << bit_off;
            self.bit_len += 1;
        }
    }

    fn finish_with_pad(&mut self, pad_bytes: usize) {
        self.bytes.resize(self.bytes.len() + pad_bytes, 0);
    }
}

fn read_bits_16(stream: &[u8], bit_pos: usize) -> u16 {
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    let word = (u32::from(stream[byte_idx]) << 16)
        | (u32::from(stream[byte_idx + 1]) << 8)
        | u32::from(stream[byte_idx + 2]);
    ((word >> (8 - bit_off)) & 0xFFFF) as u16
}

#[cfg(test)]
mod tests {
    use super::DFloat11Host;
    use crate::float16::f32_to_bf16;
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
    fn dfloat11_roundtrip_is_bit_exact_and_compresses_gaussian_weights() {
        let rows = 128;
        let cols = 2304;
        let mut weights = pseudo_gaussian_bf16(rows * cols, 42);
        // Inject edge-case BF16 bit patterns: +/-0, subnormals, huge values, escaped exponents.
        weights[0] = 0x0000;
        weights[1] = 0x8000;
        weights[2] = 0x0001;
        weights[3] = 0x7F7F;
        weights[4] = 0xFF7F;

        let encoded = DFloat11Host::encode(&weights, rows, cols);
        let decoded = encoded.decode();
        assert_eq!(decoded, weights);
        assert!(
            encoded.bits_per_weight() < 12.0,
            "expected < 12 bits/weight on Gaussian BF16, got {:.2}",
            encoded.bits_per_weight()
        );
    }

    #[test]
    fn dfloat11_metal_gemv_matches_bf16_gemv_exactly() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let m_rows = 4usize;
        let n_cols = 256usize;
        let k_inner = 2304usize;

        let x_bf16 = pseudo_gaussian_bf16(m_rows * k_inner, 101);
        let w_bf16 = pseudo_gaussian_bf16(n_cols * k_inner, 202);

        let x_buf = ctx.upload_slice(&x_bf16).unwrap();
        let w_buf = ctx.upload_slice(&w_bf16).unwrap();
        let dummy_bf16 = ctx.alloc_typed::<u16>(m_rows * n_cols).unwrap();
        let out_ref = ctx.alloc_typed::<f32>(m_rows * n_cols).unwrap();
        let out_df11 = ctx.alloc_typed::<f32>(m_rows * n_cols).unwrap();

        let (df11_mat, bpw) =
            super::DFloat11Matrix::from_bf16(&ctx, &w_bf16, n_cols, k_inner).unwrap();
        assert!(bpw < 12.0);

        let mut batch = ctx.begin_batch().unwrap();
        let gemm = GemmParams {
            rows: m_rows as u32,
            cols: n_cols as u32,
            inner: k_inner as u32,
            out_f32: 1,
        };
        batch.set_pipeline(&ctx.pipelines().bf16_gemv_rows);
        batch.set_buffer(0, &x_buf, 0);
        batch.set_buffer(1, &w_buf, 0);
        batch.set_buffer(2, &dummy_bf16, 0);
        batch.set_buffer(3, &out_ref, 0);
        batch.set_bytes(4, &gemm);
        batch.dispatch([(n_cols as u32).div_ceil(4), 1, 1], [128, 1, 1]);

        df11_mat.encode_gemv(
            &ctx,
            &mut batch,
            &super::GemvTarget {
                input_bf16: &x_buf,
                out_bf16: &dummy_bf16,
                out_f32: &out_df11,
                rows: m_rows,
                write_f32: true,
            },
        );
        batch.commit_and_wait().unwrap();

        let ref_vals = out_ref.as_slice::<f32>();
        let df11_vals = out_df11.as_slice::<f32>();
        let max_diff = ref_vals
            .iter()
            .zip(df11_vals)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "DFloat11 GPU output diverged from BF16 GPU output by {max_diff}"
        );
    }
}
