//! Matrix multiply against quantized or f32 weights.
//!
//! Quantized weights are multiplied with activations quantized to int8 per group (`d = absmax /
//! 127`, ties-even rounding), a group being the values that share a weight scale: 32 for `Q7b32`
//! and `Q4b32`, 128 for `T2b128`. A group's integer dot product is `Σ u·a − zero_point · Σ a`,
//! where `u` are the stored (offset) weight codes; the correction seeds the accumulator before
//! the dot instructions over the group's blocks, then the group result is scaled by `d_w · d_a`
//! into f32, as ggml's Q8_0 dot does. The weights' quad layout (`quant`) gives every dot
//! instruction four output columns, one per lane.

#![expect(
    unsafe_code,
    reason = "unchecked block loads after one bounds assertion per call"
)]

use std::hint::black_box;
use std::mem::MaybeUninit;
use std::ops::Range;

use crate::arch::{Active, Backend, CHUNKS, DOTS, activation_scale};
use crate::quant::{
    BLOCK, CHUNK_INPUTS, QUAD, QuantFormat, TERNARY_GROUP, WORD, pack_q7_lane, q7_scale,
};
use crate::tensor::{Matrix, MatrixStorage};

/// Rows of activations quantized for one weight format.
#[derive(Default)]
pub struct QuantizedRows {
    quants: Vec<i8>,
    /// One scale and one correction per group.
    scales: Vec<f32>,
    corrections: Vec<i32>,
}

/// A matrix quantized to `Q7b32` at run time, row by row (an attention's keys and values): its
/// `matrix` multiplies like a model's weights.
#[derive(Default)]
pub struct QuantizedMatrix {
    quants: Vec<u8>,
    scales: Vec<f32>,
    cols: usize,
    rows: usize,
}

impl QuantizedMatrix {
    /// Empties it for rows of `cols` values, a multiple of `BLOCK`.
    pub fn reset(&mut self, cols: usize) {
        assert!(cols.is_multiple_of(BLOCK), "rows of whole blocks");
        self.quants.clear();
        self.scales.clear();
        self.cols = cols;
        self.rows = 0;
    }

    /// Appends `row`, `cols` values.
    pub fn push(&mut self, row: &[f32]) {
        assert_eq!(row.len(), self.cols, "a row of the matrix's width");
        let index = self.rows;
        self.extend(1);
        for (block, values) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
            self.set_block(index, block, values);
        }
    }

    /// Appends `rows` rows, every block of which `set_block` then writes once.
    pub fn extend(&mut self, rows: usize) {
        self.rows += rows;
        let blocks = self.rows.div_ceil(QUAD) * (self.cols / BLOCK);
        let quad_bytes = QuantFormat::Q7b32.quant_bytes(QUAD * BLOCK);
        self.quants.resize(blocks * quad_bytes, 0);
        self.scales.resize(blocks * QUAD, 0.0);
    }

    /// Writes block `block` of row `row`, once since the row was appended: the codes and the
    /// scale `QuantFormat::quantize` gives it, by the backend's sweeps (the same division and
    /// rounding, then the format's clamp).
    pub fn set_block(&mut self, row: usize, block: usize, values: &[f32; BLOCK]) {
        let format = QuantFormat::Q7b32;
        let (quad, lane) = (row / QUAD, row % QUAD);
        let quad_bytes = format.quant_bytes(QUAD * BLOCK);
        let index = quad * (self.cols / BLOCK) + block;
        let scale = q7_scale(Active::absmax(values));
        let mut levels = [0; BLOCK];
        Active::quantize_block(values, scale, &mut levels);
        self.scales[index * QUAD + lane] = scale;
        let at = index * quad_bytes;
        pack_q7_lane(lane, &levels, &mut self.quants[at..at + quad_bytes]);
    }

    pub fn matrix(&self) -> Matrix<'_> {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            storage: MatrixStorage::Quant {
                format: QuantFormat::Q7b32,
                quants: &self.quants,
                scales: &self.scales,
            },
        }
    }
}

/// Rows quantized to int8 for one weight format, as `matmul` reads them: `quants` row-major,
/// one scale and one correction per group.
#[derive(Clone, Copy)]
pub struct Quantized<'rows> {
    pub format: QuantFormat,
    pub quants: &'rows [i8],
    pub scales: &'rows [f32],
    pub corrections: &'rows [i32],
}

/// The activations a matmul reads: the f32 rows themselves for f32 weights, else their int8 form
/// for one quantized format.
pub enum Input<'rows> {
    F32(&'rows [f32]),
    Quant(Quantized<'rows>),
}

impl Input<'_> {
    /// How many rows of `width` values the input holds.
    fn rows(&self, width: usize) -> usize {
        match self {
            Input::F32(values) => values.len() / width,
            Input::Quant(rows) => rows.quants.len() / width,
        }
    }

    /// Rows `rows` of an input of rows of `width` values.
    pub fn block(&self, width: usize, rows: Range<usize>) -> Input<'_> {
        let values = rows.start * width..rows.end * width;
        match self {
            Input::F32(all) => Input::F32(&all[values]),
            Input::Quant(all) => {
                let per_row = width / all.format.group();
                let groups = rows.start * per_row..rows.end * per_row;
                Input::Quant(Quantized {
                    format: all.format,
                    quants: &all.quants[values],
                    scales: &all.scales[groups.clone()],
                    corrections: &all.corrections[groups],
                })
            }
        }
    }
}

impl QuantizedRows {
    /// Prepares `x`, whole rows of `weights.cols` values, as the input of `weights`.
    pub fn input<'rows>(&'rows mut self, weights: &Matrix, x: &'rows [f32]) -> Input<'rows> {
        assert!(
            x.len().is_multiple_of(weights.cols),
            "the input is whole rows of the weights' width"
        );
        let MatrixStorage::Quant { format, .. } = weights.storage else {
            return Input::F32(x);
        };
        Input::Quant(self.quantize(format, std::iter::once(x)))
    }

    /// `slabs`, each whole groups of `format`, end to end in int8.
    pub fn quantize<'slab>(
        &mut self,
        format: QuantFormat,
        slabs: impl Iterator<Item = &'slab [f32]> + Clone,
    ) -> Quantized<'_> {
        let group = format.group();
        let values: usize = slabs.clone().map(<[f32]>::len).sum();
        self.quants.resize(values, 0);
        self.scales.resize(values / group, 0.0);
        self.corrections.resize(values / group, 0);
        let mut at = 0;
        for slab in slabs {
            let groups = at / group..(at + slab.len()) / group;
            quantize_rows(
                slab,
                format,
                &mut self.quants[at..at + slab.len()],
                &mut self.scales[groups.clone()],
                &mut self.corrections[groups],
            );
            at += slab.len();
        }
        self.view(format)
    }

    /// Rows `taps` of `rows`, each `width` values (whole groups), end to end; `None` is a row
    /// of zeros as `quantize` writes one.
    pub fn gather(
        &mut self,
        rows: &Quantized,
        width: usize,
        taps: impl Iterator<Item = Option<usize>>,
    ) -> Quantized<'_> {
        let groups = width / rows.format.group();
        self.quants.clear();
        self.scales.clear();
        self.corrections.clear();
        taps.for_each(|tap| match tap {
            Some(row) => {
                let (values, groups) = (
                    row * width..(row + 1) * width,
                    row * groups..(row + 1) * groups,
                );
                self.quants.extend_from_slice(&rows.quants[values]);
                self.scales.extend_from_slice(&rows.scales[groups.clone()]);
                self.corrections
                    .extend_from_slice(&rows.corrections[groups]);
            }
            None => {
                self.quants.resize(self.quants.len() + width, 0);
                self.scales
                    .resize(self.scales.len() + groups, activation_scale(0.0));
                self.corrections.resize(self.scales.len(), 0);
            }
        });
        self.view(rows.format)
    }

    fn view(&self, format: QuantFormat) -> Quantized<'_> {
        Quantized {
            format,
            quants: &self.quants,
            scales: &self.scales,
            corrections: &self.corrections,
        }
    }
}

/// `x`, whole groups of `format`, to int8 (`d = absmax / 127` per group, ties-even rounding)
/// into `quants`, with each group's scale and correction (`−zero_point · Σq`).
pub fn quantize_rows(
    x: &[f32],
    format: QuantFormat,
    quants: &mut [i8],
    scales: &mut [f32],
    corrections: &mut [i32],
) {
    let neg_zero_point = -format.zero_point();
    match format {
        QuantFormat::Q7b32 | QuantFormat::Q4b32 => {
            quantize_groups::<BLOCK>(x, neg_zero_point, quants, scales, corrections);
        }
        QuantFormat::T2b128 => {
            quantize_groups::<TERNARY_GROUP>(x, neg_zero_point, quants, scales, corrections);
        }
    }
}

#[inline(never)]
fn quantize_groups<const GROUP: usize>(
    x: &[f32],
    neg_zero_point: i32,
    quants: &mut [i8],
    scales: &mut [f32],
    corrections: &mut [i32],
) {
    if GROUP == BLOCK {
        quantize_blocks_32(x, neg_zero_point, quants, scales, corrections);
        return;
    }
    let outputs = quants.as_chunks_mut::<GROUP>().0.iter_mut();
    let slots = outputs.zip(scales).zip(corrections);
    for (values, ((output, scale), correction)) in x.as_chunks::<GROUP>().0.iter().zip(slots) {
        let blocks = values.as_chunks::<BLOCK>().0;
        let largest = blocks
            .iter()
            .map(|block| Active::absmax(block))
            .fold(0.0, f32::max);
        let block_scale = activation_scale(largest);
        *scale = block_scale;
        let outputs = output.as_chunks_mut::<BLOCK>().0;
        let sum: i32 = if block_scale >= f32::MIN_POSITIVE {
            let inv = if largest == 0.0 { 1.0 } else { 127.0 / largest };
            blocks
                .iter()
                .zip(outputs)
                .map(|(block, out)| Active::quantize_block_inv(block, inv, out))
                .sum()
        } else {
            blocks
                .iter()
                .zip(outputs)
                .map(|(block, out)| Active::quantize_block(block, block_scale, out))
                .sum()
        };
        *correction = neg_zero_point * sum;
    }
}

/// Processes two 32-element blocks at a time so both `127 / absmax` divisions overlap in the
/// pipelined FP divider instead of stalling every block on a 10-cycle scalar division.
fn quantize_blocks_32(
    x: &[f32],
    neg_zero_point: i32,
    quants: &mut [i8],
    scales: &mut [f32],
    corrections: &mut [i32],
) {
    let blocks = x.len() / BLOCK;
    let pairs = blocks / 2;
    for pair in 0..pairs {
        let idx0 = pair * 2;
        let idx1 = idx0 + 1;
        let (x0, x1) = (
            &x[idx0 * BLOCK..(idx0 + 1) * BLOCK],
            &x[idx1 * BLOCK..(idx1 + 1) * BLOCK],
        );
        let (m0, m1) = (Active::absmax(x0), Active::absmax(x1));
        let (s0, s1) = (activation_scale(m0), activation_scale(m1));
        scales[idx0] = s0;
        scales[idx1] = s1;
        let (q0, q1) = quants[idx0 * BLOCK..(idx1 + 1) * BLOCK].split_at_mut(BLOCK);
        let sum0 = if s0 >= f32::MIN_POSITIVE {
            let inv0 = if m0 == 0.0 { 1.0 } else { 127.0 / m0 };
            Active::quantize_block_inv(x0, inv0, q0)
        } else {
            Active::quantize_block(x0, s0, q0)
        };
        let sum1 = if s1 >= f32::MIN_POSITIVE {
            let inv1 = if m1 == 0.0 { 1.0 } else { 127.0 / m1 };
            Active::quantize_block_inv(x1, inv1, q1)
        } else {
            Active::quantize_block(x1, s1, q1)
        };
        corrections[idx0] = neg_zero_point * sum0;
        corrections[idx1] = neg_zero_point * sum1;
    }
    if blocks % 2 == 1 {
        let last = blocks - 1;
        let block = &x[last * BLOCK..(last + 1) * BLOCK];
        let largest = Active::absmax(block);
        let scale = activation_scale(largest);
        scales[last] = scale;
        let out = &mut quants[last * BLOCK..(last + 1) * BLOCK];
        let sum = if scale >= f32::MIN_POSITIVE {
            let inv = if largest == 0.0 { 1.0 } else { 127.0 / largest };
            Active::quantize_block_inv(block, inv, out)
        } else {
            Active::quantize_block(block, scale, out)
        };
        corrections[last] = neg_zero_point * sum;
    }
}

/// `store(row, col, values)` for every input row and every quad of output columns in `cols`,
/// `values[i]` being `Σ_k weights[col + i][k] · x[row][k]` (0 for a column past the weights'
/// rows). `cols` starts and ends on quads.
///
/// # Panics
/// When `x` was prepared for another format than the weights', or `cols` is not whole quads.
pub fn matmul(
    weights: &Matrix,
    x: &Input,
    cols: Range<usize>,
    store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    assert!(
        cols.start.is_multiple_of(QUAD) && cols.end.is_multiple_of(QUAD),
        "columns in whole quads"
    );
    matmul_with::<Active>(weights, x, cols, store);
}

fn matmul_with<B: Backend>(
    weights: &Matrix,
    x: &Input,
    cols: Range<usize>,
    store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    let rows = x.rows(weights.cols);
    match (weights.storage, x) {
        (MatrixStorage::F32(values), Input::F32(x)) => {
            let dense = F32Weights {
                values,
                cols: weights.cols,
            };
            f32_matmul::<B>(&dense, x, cols, store);
        }
        (
            MatrixStorage::Quant {
                format,
                quants,
                scales,
            },
            Input::Quant(x),
        ) => {
            assert_eq!(
                x.format, format,
                "the input is prepared for the weights' format"
            );
            let quantized = QuantWeights {
                format,
                quants,
                scales,
                cols: weights.cols,
            };
            quant_matmul::<B>(&quantized, x, rows, cols, store);
        }
        _ => {
            unreachable!("Input::F32 is built for f32 weights and Input::Quant for quantized ones")
        }
    }
}

struct F32Weights<'tensor> {
    values: &'tensor [f32],
    cols: usize,
}

/// Activation rows per register-blocked f32 tile (`F32_TILE × QUAD = 16` accumulators).
const F32_TILE: usize = DOTS;

/// Values of a block of rows of the f32 product: 64 KB, what a core's first-level cache holds
/// beside a quad of weight rows.
const F32_BLOCK: usize = 16 << 10;

/// A block of rows at a time so its activations stay in L1 while every column passes over them.
fn f32_matmul<B: Backend>(
    weights: &F32Weights,
    x: &[f32],
    cols: Range<usize>,
    mut store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if B::SME && weights.cols > 0 && crate::arch::sme::available() {
        crate::arch::sme::f32_matmul((weights.values, weights.cols), x, cols, store);
        return;
    }
    let fitting = (F32_BLOCK / weights.cols / F32_TILE * F32_TILE).clamp(F32_TILE, ROWS_PER_CALL);
    for (index, block) in x.chunks(fitting * weights.cols).enumerate() {
        let start = index * fitting;
        f32_block::<B>(weights, block, cols.clone(), |row, col, values| {
            store(start + row, col, values);
        });
    }
}

/// `f32_matmul` of `x`, at most `ROWS_PER_CALL` rows, `F32_TILE × QUAD` register-blocked.
///
/// Never inlined, as `quant_tiles`: the dots are inlined into it, and a product is entered once
/// per image.
#[inline(never)]
fn f32_block<B: Backend>(
    weights: &F32Weights,
    x: &[f32],
    cols: Range<usize>,
    mut store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    let width = weights.cols;
    let (outputs, rows) = (weights.values.len() / width, x.len() / width);
    let activation = |row: usize| &x[row * width..(row + 1) * width];
    for first in cols.step_by(QUAD) {
        let valid = outputs.saturating_sub(first).min(QUAD);
        let weight_rows: [&[f32]; QUAD] = std::array::from_fn(|lane| {
            let col = (first + lane).min(outputs - 1);
            &weights.values[col * width..(col + 1) * width]
        });
        let full = rows / F32_TILE * F32_TILE;
        for start in (0..full).step_by(F32_TILE) {
            let acts: [&[f32]; F32_TILE] = std::array::from_fn(|offset| activation(start + offset));
            for (offset, mut values) in B::dot_f32_tile(weight_rows, acts).into_iter().enumerate() {
                values[valid..].fill(0.0);
                store(start + offset, first, values);
            }
        }
        for row in full..rows {
            let [mut values] = B::dot_f32_tile(weight_rows, [activation(row)]);
            values[valid..].fill(0.0);
            store(row, first, values);
        }
    }
}

struct QuantWeights<'tensor> {
    format: QuantFormat,
    quants: &'tensor [u8],
    scales: &'tensor [f32],
    cols: usize,
}

/// Rows per call of `quant_tiles`: V8 optimizes a function once a call has spent its tiering
/// budget, so the first product of an image runs its first rows in baseline code and the
/// rest optimized, rather than all of its thousands of rows.
pub const ROWS_PER_CALL: usize = 64;
/// Output columns per call of `quant_single` for single-row decode: wide vocabulary heads
/// otherwise run their entire first call in V8's baseline compiler.
const COLS_PER_CALL: usize = 64;

fn quant_matmul<B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    rows: usize,
    cols: Range<usize>,
    mut store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if B::SME
        && rows >= crate::arch::sme::quant_min_rows(weights.format)
        && crate::arch::sme::available()
    {
        let matrix = crate::arch::sme::QuantMatrix {
            format: weights.format,
            quants: weights.quants,
            scales: weights.scales,
            width: weights.cols,
        };
        crate::arch::sme::quant_matmul(&matrix, x, rows, cols, store);
        return;
    }
    if rows == 1 {
        dispatch_single::<B>(weights, x, cols, store);
        return;
    }
    for first in (0..rows).step_by(ROWS_PER_CALL) {
        let rows = first..(first + ROWS_PER_CALL).min(rows);
        match weights.format {
            QuantFormat::Q7b32 => quant_tiles::<Q7, B>(weights, x, rows, cols.clone(), &mut store),
            QuantFormat::Q4b32 => quant_tiles::<Q4, B>(weights, x, rows, cols.clone(), &mut store),
            QuantFormat::T2b128 => quant_tiles::<T2, B>(weights, x, rows, cols.clone(), &mut store),
        }
    }
}

/// Widest single decode row broadcast once across all output quads (`16 KB` on wasm/NEON).
const SINGLE_BROADCAST_COLS: usize = 4096;
const SINGLE_CHUNKS: usize = SINGLE_BROADCAST_COLS / CHUNK_INPUTS;

/// Quads per `quant_single` call (`64 / 4 = 16` quads = `256` bytes on the stack).
const SINGLE_CALL_QUADS: usize = COLS_PER_CALL / QUAD;

fn dispatch_single<B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    cols: Range<usize>,
    mut store: impl FnMut(usize, usize, [f32; QUAD]),
) {
    let mut broadcast = [const { MaybeUninit::<B::Chunk>::uninit() }; SINGLE_CHUNKS];
    let use_broadcast = weights.cols <= SINGLE_BROADCAST_COLS;
    let row_ptr: *const u8 = if use_broadcast {
        broadcast_chunks::<B>(&x.quants[..weights.cols], &mut broadcast);
        broadcast.as_ptr().cast()
    } else {
        x.quants.as_ptr().cast()
    };
    let mut out = [[0.0f32; QUAD]; SINGLE_CALL_QUADS];
    for first in (cols.start..cols.end).step_by(COLS_PER_CALL) {
        let slice = first..(first + COLS_PER_CALL).min(cols.end);
        let count = (slice.end - slice.start) / QUAD;
        let dst = &mut out[..count];
        if use_broadcast {
            match weights.format {
                QuantFormat::Q7b32 => {
                    quant_single::<Broadcast, Q7, B>(weights, x, row_ptr, slice.clone(), dst);
                }
                QuantFormat::Q4b32 => {
                    quant_single::<Broadcast, Q4, B>(weights, x, row_ptr, slice.clone(), dst);
                }
                QuantFormat::T2b128 => {
                    quant_single::<Broadcast, T2, B>(weights, x, row_ptr, slice.clone(), dst);
                }
            }
        } else {
            match weights.format {
                QuantFormat::Q7b32 => {
                    quant_single::<Compact, Q7, B>(weights, x, row_ptr, slice.clone(), dst);
                }
                QuantFormat::Q4b32 => {
                    quant_single::<Compact, Q4, B>(weights, x, row_ptr, slice.clone(), dst);
                }
                QuantFormat::T2b128 => {
                    quant_single::<Compact, T2, B>(weights, x, row_ptr, slice.clone(), dst);
                }
            }
        }
        for (idx, &values) in dst.iter().enumerate() {
            store(0, slice.start + idx * QUAD, values);
        }
    }
}

/// How one quantized format stores a quad's block of 32 weights.
trait Format {
    /// Words of a quad block, each holding the codes of `CHUNKS / WORDS` chunks: chunk `c`'s
    /// are part `c / WORDS` of word `c % WORDS`.
    const WORDS: usize;
    const PARTS: usize = CHUNKS / Self::WORDS;
    const QUAD_BYTES: usize = Self::WORDS * WORD;
    /// Blocks along a row that share one weight scale (and one activation scale): a group.
    const BLOCKS_PER_GROUP: usize = 1;
    /// Low-bit mask per byte for packed formats (`0` when unpacked).
    const MASK: u8 = 0;

    /// Extracts chunk `PART` (`0..PARTS`) from `word` using the hoisted `mask`.
    fn part<B: Backend, const PART: usize>(word: B::Chunk, mask: B::Chunk) -> B::Chunk;

    /// Whether `I16_ACC` backends subtract `Q7`'s zero point (64) and flush every 4 words.
    const SIGNED_Q7: bool = false;

    fn seed<B: Backend>(correction: i32) -> B::Dots {
        B::seed::<false>(correction)
    }

    fn prepare_weights<B: Backend>(chunk: B::Chunk) -> B::Weights {
        B::prepare_weights::<false>(chunk)
    }
}

struct Q7;
struct Q4;
struct T2;

impl Format for Q7 {
    const WORDS: usize = CHUNKS;
    const SIGNED_Q7: bool = true;

    #[inline(always)]
    fn part<B: Backend, const PART: usize>(word: B::Chunk, _mask: B::Chunk) -> B::Chunk {
        word
    }

    #[inline(always)]
    fn seed<B: Backend>(correction: i32) -> B::Dots {
        B::seed::<true>(correction)
    }

    #[inline(always)]
    fn prepare_weights<B: Backend>(chunk: B::Chunk) -> B::Weights {
        B::prepare_weights::<true>(chunk)
    }
}

impl Format for Q4 {
    const WORDS: usize = CHUNKS / 2;
    const MASK: u8 = 0x0f;

    #[inline(always)]
    fn part<B: Backend, const PART: usize>(word: B::Chunk, mask: B::Chunk) -> B::Chunk {
        if PART == 0 {
            B::and_chunk(word, mask)
        } else if B::I16_ACC {
            B::and_chunk(B::shr_chunk::<4>(word), mask)
        } else {
            B::shr_chunk::<4>(word)
        }
    }
}

impl Format for T2 {
    const WORDS: usize = CHUNKS / 4;
    const BLOCKS_PER_GROUP: usize = TERNARY_GROUP / BLOCK;
    const MASK: u8 = 0b11;

    #[inline(always)]
    fn part<B: Backend, const PART: usize>(word: B::Chunk, mask: B::Chunk) -> B::Chunk {
        match PART {
            0 => B::and_chunk(word, mask),
            1 => B::and_chunk(B::shr_chunk::<2>(word), mask),
            2 => B::and_chunk(B::shr_chunk::<4>(word), mask),
            _ if B::I16_ACC => B::and_chunk(B::shr_chunk::<6>(word), mask),
            _ => B::shr_chunk::<6>(word),
        }
    }
}

/// How the dots read a tile's activations, a chunk at a time: four values of a row on every
/// lane.
trait Activations<B: Backend> {
    /// Bytes from one chunk of a row to the next.
    const CHUNK_BYTES: usize;

    /// # Safety
    /// A chunk readable at `at`.
    unsafe fn chunk(at: *const u8) -> B::Chunk;
}

/// The quantized rows as they lie: a chunk's four values are broadcast at every read.
struct Compact;

/// A tile's rows broadcast beforehand, a chunk per four values. V8 pays a vector operation for a
/// broadcast and none for a load, and a tile reads each chunk once per pass.
struct Broadcast;

impl<B: Backend> Activations<B> for Compact {
    const CHUNK_BYTES: usize = CHUNK_INPUTS;

    #[inline(always)]
    unsafe fn chunk(at: *const u8) -> B::Chunk {
        // SAFETY: forwarded from the caller.
        unsafe { B::broadcast(at.cast()) }
    }
}

impl<B: Backend> Activations<B> for Broadcast {
    const CHUNK_BYTES: usize = size_of::<B::Chunk>();

    #[inline(always)]
    unsafe fn chunk(at: *const u8) -> B::Chunk {
        // SAFETY: forwarded from the caller; `broadcast_tile` stored the chunk, aligned.
        unsafe { *at.cast() }
    }
}

/// Widest rows broadcast directly in one pass (`4 × 4096 / 4 × 16 = 64 KB`, half of L1);
/// wider matrices K-tile in `BROADCAST_COLS` chunks.
const BROADCAST_COLS: usize = 4096;
/// The rows of the tallest tile (`Backend::TILE`).
const MAX_TILE: usize = 4;

#[inline(always)]
fn format_mask<F: Format, B: Backend>() -> B::Chunk {
    if F::MASK == 0 {
        B::splat_u8(0)
    } else {
        B::splat_u8(F::MASK)
    }
}

/// Single-row quantized matmul for decode: two quads per pass with independent accumulators per
/// group to hide dot-product latency, shared across every caller (`store`-independent) so V8
/// compiles one copy per format once and reuses it across every layer.
#[inline(never)]
fn quant_single<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    row_ptr: *const u8,
    cols: Range<usize>,
    out: &mut [[f32; QUAD]],
) {
    let blocks = weights.cols / BLOCK;
    let groups = blocks / F::BLOCKS_PER_GROUP;
    let quads = cols.end / QUAD;
    let first_quad = cols.start / QUAD;
    assert!(
        weights.quants.len() >= quads * blocks * F::QUAD_BYTES
            && weights.scales.len() >= quads * groups * QUAD
            && out.len() >= quads - first_quad,
        "weights and output cover the columns"
    );
    assert!(
        x.quants.len() >= weights.cols && x.scales.len() >= groups && x.corrections.len() >= groups,
        "activations cover the row"
    );
    let mask = format_mask::<F, B>();
    let one = black_box(1);
    if one == 0 {
        return;
    }
    let pairs_end = first_quad + (quads - first_quad) / 2 * 2;
    for quad in (first_quad..pairs_end).step_by(2) {
        let (mut sum0, mut sum1) = (B::zero(), B::zero());
        for group in 0..groups {
            // SAFETY: bounds checked above for `group < groups` and `quad + 1 < quads`.
            let correction = unsafe { *x.corrections.get_unchecked(group) };
            let (dots0, dots1) = if !B::I16_ACC {
                single_group_pair::<A, F, B>(weights, row_ptr, (quad, group, one), correction, mask)
            } else {
                single_group_pair_i16::<A, F, B>(
                    weights,
                    row_ptr,
                    (quad, group, one),
                    correction,
                    mask,
                )
            };
            // SAFETY: `(quad + 1) * groups + group < quads * groups` and `group < groups`.
            let (scales0, scales1, row_scale) = unsafe {
                let scale0 = (quad * groups + group) * QUAD;
                let scale1 = ((quad + 1) * groups + group) * QUAD;
                (
                    B::load_scales(weights.scales.as_ptr().add(scale0)),
                    B::load_scales(weights.scales.as_ptr().add(scale1)),
                    *x.scales.get_unchecked(group),
                )
            };
            sum0 = B::scale(sum0, dots0, (scales0, row_scale));
            sum1 = B::scale(sum1, dots1, (scales1, row_scale));
        }
        out[quad - first_quad] = B::lanes(sum0);
        out[quad + 1 - first_quad] = B::lanes(sum1);
    }
    if pairs_end < quads {
        out[pairs_end - first_quad] = quant_single_odd::<A, F, B>(weights, x, row_ptr, pairs_end);
    }
}

#[cold]
#[inline(never)]
fn quant_single_odd<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    row_ptr: *const u8,
    quad: usize,
) -> [f32; QUAD] {
    let groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    let mask = format_mask::<F, B>();
    let mut sum = B::zero();
    for group in 0..groups {
        // SAFETY: caller asserted `quad` and `group` within weights and activations.
        let correction = unsafe { *x.corrections.get_unchecked(group) };
        let dots = single_group::<A, F, B>(weights, row_ptr, (quad, group), correction, mask);
        // SAFETY: `quad * groups + group` within asserted scales.
        let (column_scales, row_scale) = unsafe {
            let scale_at = (quad * groups + group) * QUAD;
            (
                B::load_scales(weights.scales.as_ptr().add(scale_at)),
                *x.scales.get_unchecked(group),
            )
        };
        sum = B::scale(sum, dots, (column_scales, row_scale));
    }
    B::lanes(sum)
}

#[inline(always)]
unsafe fn single_pair_ptrs<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    row_ptr: *const u8,
    quad: usize,
    group: usize,
) -> (*const u8, *const u8, *const u8) {
    let blocks = weights.cols / BLOCK;
    let block0 = group * F::BLOCKS_PER_GROUP;
    let quad_stride = blocks * F::QUAD_BYTES;
    // SAFETY: forwarded from caller, which asserted `quad + 2` and `group` in bounds.
    unsafe {
        let base = weights
            .quants
            .as_ptr()
            .add((quad * blocks + block0) * F::QUAD_BYTES);
        (
            base,
            base.add(quad_stride),
            row_ptr.add(block0 * CHUNKS * A::CHUNK_BYTES),
        )
    }
}

/// Two-quad group dot product for decode on `I16_ACC` (wasm SIMD128): halves activation loads
/// and keeps 4 `i16x8` accumulator pairs in flight (`8` regs) without spilling.
#[inline(always)]
fn single_group_pair_i16<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    row_ptr: *const u8,
    (quad, group, one): (usize, usize, usize),
    correction: i32,
    mask: B::Chunk,
) -> (B::Dots, B::Dots) {
    // SAFETY: caller asserted `weights` covers `quad + 2` and `row_ptr` covers `group`.
    let ptrs = unsafe { single_pair_ptrs::<A, F, B>(weights, row_ptr, quad, group) };
    let (a0, a1, b0, b1) = if F::PARTS == 1 {
        // SAFETY: `ptrs` covers the Q7 block bytes and row chunks.
        unsafe { single_pair_i16_q7::<A, F, B>(ptrs, one) }
    } else if F::PARTS == 2 {
        // SAFETY: `ptrs` covers the Q4 block bytes and row chunks.
        unsafe { single_pair_i16_q4::<A, F, B>(ptrs, one, mask) }
    } else {
        // SAFETY: `ptrs` covers the T2 group bytes and row chunks.
        unsafe { single_pair_i16_t2::<A, F, B>(ptrs, one, mask) }
    };
    let seed = F::seed::<B>(correction);
    (
        B::flush_acc(B::flush_acc(seed, a0), a1),
        B::flush_acc(B::flush_acc(seed, b0), b1),
    )
}

#[inline(always)]
unsafe fn single_pair_i16_q7<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    one: usize,
) -> (B::Acc, B::Acc, B::Acc, B::Acc) {
    let (mut a0, mut a1, mut b0, mut b1) =
        (B::zero_acc(), B::zero_acc(), B::zero_acc(), B::zero_acc());
    for pair in 0..4 * one {
        let base = pair * 2;
        // SAFETY: `base + 0..2 < 8`, within asserted Q7 block bytes and row chunks.
        unsafe {
            let x0 = A::chunk(act_ptr.add(base * A::CHUNK_BYTES));
            let x1 = A::chunk(act_ptr.add((base + 1) * A::CHUNK_BYTES));
            let wa0 = F::prepare_weights::<B>(B::load_word(q0.add(base * WORD)));
            let wb0 = F::prepare_weights::<B>(B::load_word(q1.add(base * WORD)));
            let wa1 = F::prepare_weights::<B>(B::load_word(q0.add((base + 1) * WORD)));
            let wb1 = F::prepare_weights::<B>(B::load_word(q1.add((base + 1) * WORD)));
            a0 = B::dot_acc(a0, x0, wa0);
            b0 = B::dot_acc(b0, x0, wb0);
            a1 = B::dot_acc(a1, x1, wa1);
            b1 = B::dot_acc(b1, x1, wb1);
        }
    }
    (a0, a1, b0, b1)
}

#[inline(always)]
unsafe fn single_pair_i16_q4<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    one: usize,
    mask: B::Chunk,
) -> (B::Acc, B::Acc, B::Acc, B::Acc) {
    let (mut a0, mut a1, mut b0, mut b1) =
        (B::zero_acc(), B::zero_acc(), B::zero_acc(), B::zero_acc());
    for word in 0..F::WORDS * one {
        // SAFETY: `word < 4`, within asserted Q4 block bytes and row chunks.
        unsafe {
            let r0 = B::load_word(q0.add(word * WORD));
            let r1 = B::load_word(q1.add(word * WORD));
            let x0 = A::chunk(act_ptr.add(word * A::CHUNK_BYTES));
            let x1 = A::chunk(act_ptr.add((word + F::WORDS) * A::CHUNK_BYTES));
            a0 = B::dot_acc(a0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r0, mask)));
            b0 = B::dot_acc(b0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r1, mask)));
            a1 = B::dot_acc(a1, x1, F::prepare_weights::<B>(F::part::<B, 1>(r0, mask)));
            b1 = B::dot_acc(b1, x1, F::prepare_weights::<B>(F::part::<B, 1>(r1, mask)));
        }
    }
    (a0, a1, b0, b1)
}

#[inline(always)]
unsafe fn single_pair_i16_t2<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    one: usize,
    mask: B::Chunk,
) -> (B::Acc, B::Acc, B::Acc, B::Acc) {
    let (mut a0, mut a1, mut b0, mut b1) =
        (B::zero_acc(), B::zero_acc(), B::zero_acc(), B::zero_acc());
    for index in 0..F::BLOCKS_PER_GROUP * F::WORDS * one {
        let (block, word) = (index / F::WORDS, index % F::WORDS);
        let base = block * CHUNKS + word;
        // SAFETY: `index < 8` and `base + part * 2 < 32`, within asserted bounds.
        unsafe {
            let mut r0 = B::load_word(q0.add(index * WORD));
            let mut r1 = B::load_word(q1.add(index * WORD));
            for part in 0..2 * one {
                let c0 = base + (part * 2) * F::WORDS;
                let c1 = base + (part * 2 + 1) * F::WORDS;
                let x0 = A::chunk(act_ptr.add(c0 * A::CHUNK_BYTES));
                let x1 = A::chunk(act_ptr.add(c1 * A::CHUNK_BYTES));
                a0 = B::dot_acc(a0, x0, F::prepare_weights::<B>(B::and_chunk(r0, mask)));
                b0 = B::dot_acc(b0, x0, F::prepare_weights::<B>(B::and_chunk(r1, mask)));
                r0 = B::shr_chunk::<2>(r0);
                r1 = B::shr_chunk::<2>(r1);
                a1 = B::dot_acc(a1, x1, F::prepare_weights::<B>(B::and_chunk(r0, mask)));
                b1 = B::dot_acc(b1, x1, F::prepare_weights::<B>(B::and_chunk(r1, mask)));
                r0 = B::shr_chunk::<2>(r0);
                r1 = B::shr_chunk::<2>(r1);
            }
        }
    }
    (a0, a1, b0, b1)
}

/// Two-quad multi-accumulator group dot product for decode (`ROWS == 1`, `!I16_ACC`):
/// keeps 8 independent dot accumulators in flight without spilling in V8.
#[inline(always)]
fn single_group_pair<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    row_ptr: *const u8,
    (quad, group, one): (usize, usize, usize),
    correction: i32,
    mask: B::Chunk,
) -> (B::Dots, B::Dots) {
    // SAFETY: caller asserted `weights` covers `quad + 2` and `row_ptr` covers `group`.
    let ptrs = unsafe { single_pair_ptrs::<A, F, B>(weights, row_ptr, quad, group) };
    let seed = F::seed::<B>(correction);
    if F::PARTS == 1 {
        // SAFETY: `ptrs` covers the Q7 block bytes and row chunks.
        unsafe { single_pair_q7::<A, F, B>(ptrs, seed, one) }
    } else if F::PARTS == 2 {
        // SAFETY: `ptrs` covers the Q4 block bytes and row chunks.
        unsafe { single_pair_q4::<A, F, B>(ptrs, seed, mask) }
    } else {
        // SAFETY: `ptrs` covers the T2 group bytes and row chunks.
        unsafe { single_pair_t2::<A, F, B>(ptrs, seed, mask, one) }
    }
}

#[inline(always)]
unsafe fn single_pair_q7<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    seed: B::Dots,
    one: usize,
) -> (B::Dots, B::Dots) {
    let (mut a0, mut a1, mut a2, mut a3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    let (mut b0, mut b1, mut b2, mut b3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    for half in 0..2 * one {
        let base = half * 4;
        // SAFETY: `base + 0..4 < 8`, within asserted Q7 block bytes and row chunks.
        unsafe {
            let x0 = A::chunk(act_ptr.add(base * A::CHUNK_BYTES));
            let x1 = A::chunk(act_ptr.add((base + 1) * A::CHUNK_BYTES));
            let x2 = A::chunk(act_ptr.add((base + 2) * A::CHUNK_BYTES));
            let x3 = A::chunk(act_ptr.add((base + 3) * A::CHUNK_BYTES));
            a0 = B::dot(
                a0,
                x0,
                F::prepare_weights::<B>(B::load_word(q0.add(base * WORD))),
            );
            b0 = B::dot(
                b0,
                x0,
                F::prepare_weights::<B>(B::load_word(q1.add(base * WORD))),
            );
            a1 = B::dot(
                a1,
                x1,
                F::prepare_weights::<B>(B::load_word(q0.add((base + 1) * WORD))),
            );
            b1 = B::dot(
                b1,
                x1,
                F::prepare_weights::<B>(B::load_word(q1.add((base + 1) * WORD))),
            );
            a2 = B::dot(
                a2,
                x2,
                F::prepare_weights::<B>(B::load_word(q0.add((base + 2) * WORD))),
            );
            b2 = B::dot(
                b2,
                x2,
                F::prepare_weights::<B>(B::load_word(q1.add((base + 2) * WORD))),
            );
            a3 = B::dot(
                a3,
                x3,
                F::prepare_weights::<B>(B::load_word(q0.add((base + 3) * WORD))),
            );
            b3 = B::dot(
                b3,
                x3,
                F::prepare_weights::<B>(B::load_word(q1.add((base + 3) * WORD))),
            );
        }
    }
    (
        B::add_dots(B::add_dots(a0, a1), B::add_dots(a2, a3)),
        B::add_dots(B::add_dots(b0, b1), B::add_dots(b2, b3)),
    )
}

#[inline(always)]
unsafe fn single_pair_q4<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    seed: B::Dots,
    mask: B::Chunk,
) -> (B::Dots, B::Dots) {
    let (mut a0, mut a1, mut a2, mut a3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    let (mut b0, mut b1, mut b2, mut b3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    for half in 0..2 {
        let w0 = half * 2;
        let w1 = w0 + 1;
        // SAFETY: `w0, w1 < 4`, within asserted Q4 block bytes and row chunks.
        unsafe {
            let r00 = B::load_word(q0.add(w0 * WORD));
            let r10 = B::load_word(q1.add(w0 * WORD));
            let r01 = B::load_word(q0.add(w1 * WORD));
            let r11 = B::load_word(q1.add(w1 * WORD));
            let x0 = A::chunk(act_ptr.add(w0 * A::CHUNK_BYTES));
            let x1 = A::chunk(act_ptr.add(w1 * A::CHUNK_BYTES));
            let x2 = A::chunk(act_ptr.add((w0 + F::WORDS) * A::CHUNK_BYTES));
            let x3 = A::chunk(act_ptr.add((w1 + F::WORDS) * A::CHUNK_BYTES));
            a0 = B::dot(a0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r00, mask)));
            b0 = B::dot(b0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r10, mask)));
            a1 = B::dot(a1, x1, F::prepare_weights::<B>(F::part::<B, 0>(r01, mask)));
            b1 = B::dot(b1, x1, F::prepare_weights::<B>(F::part::<B, 0>(r11, mask)));
            a2 = B::dot(a2, x2, F::prepare_weights::<B>(F::part::<B, 1>(r00, mask)));
            b2 = B::dot(b2, x2, F::prepare_weights::<B>(F::part::<B, 1>(r10, mask)));
            a3 = B::dot(a3, x3, F::prepare_weights::<B>(F::part::<B, 1>(r01, mask)));
            b3 = B::dot(b3, x3, F::prepare_weights::<B>(F::part::<B, 1>(r11, mask)));
        }
    }
    (
        B::add_dots(B::add_dots(a0, a1), B::add_dots(a2, a3)),
        B::add_dots(B::add_dots(b0, b1), B::add_dots(b2, b3)),
    )
}

#[inline(always)]
unsafe fn single_pair_t2<A: Activations<B>, F: Format, B: Backend>(
    (q0, q1, act_ptr): (*const u8, *const u8, *const u8),
    seed: B::Dots,
    mask: B::Chunk,
    one: usize,
) -> (B::Dots, B::Dots) {
    let (mut a0, mut a1, mut a2, mut a3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    let (mut b0, mut b1, mut b2, mut b3) = (seed, B::zero_dots(), B::zero_dots(), B::zero_dots());
    for index in 0..F::BLOCKS_PER_GROUP * F::WORDS * one {
        let (block, word) = (index / F::WORDS, index % F::WORDS);
        let base = block * CHUNKS + word;
        // SAFETY: `index < 8` and `base + part * 2 < 32`, within asserted bounds.
        unsafe {
            let r0 = B::load_word(q0.add(index * WORD));
            let r1 = B::load_word(q1.add(index * WORD));
            let x0 = A::chunk(act_ptr.add(base * A::CHUNK_BYTES));
            let x1 = A::chunk(act_ptr.add((base + 2) * A::CHUNK_BYTES));
            let x2 = A::chunk(act_ptr.add((base + 4) * A::CHUNK_BYTES));
            let x3 = A::chunk(act_ptr.add((base + 6) * A::CHUNK_BYTES));
            a0 = B::dot(a0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r0, mask)));
            b0 = B::dot(b0, x0, F::prepare_weights::<B>(F::part::<B, 0>(r1, mask)));
            a1 = B::dot(a1, x1, F::prepare_weights::<B>(F::part::<B, 1>(r0, mask)));
            b1 = B::dot(b1, x1, F::prepare_weights::<B>(F::part::<B, 1>(r1, mask)));
            a2 = B::dot(a2, x2, F::prepare_weights::<B>(F::part::<B, 2>(r0, mask)));
            b2 = B::dot(b2, x2, F::prepare_weights::<B>(F::part::<B, 2>(r1, mask)));
            a3 = B::dot(a3, x3, F::prepare_weights::<B>(F::part::<B, 3>(r0, mask)));
            b3 = B::dot(b3, x3, F::prepare_weights::<B>(F::part::<B, 3>(r1, mask)));
        }
    }
    (
        B::add_dots(B::add_dots(a0, a1), B::add_dots(a2, a3)),
        B::add_dots(B::add_dots(b0, b1), B::add_dots(b2, b3)),
    )
}

/// Multi-accumulator single-stream group dot product for decode (`ROWS == 1`), using constant
/// accumulator lanes so LLVM keeps every accumulator in registers (never linear memory).
#[inline(always)]
fn single_group<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    row_ptr: *const u8,
    (quad, group): (usize, usize),
    correction: i32,
    mask: B::Chunk,
) -> B::Dots {
    let blocks = weights.cols / BLOCK;
    let block0 = group * F::BLOCKS_PER_GROUP;
    // SAFETY: caller asserted `weights` and `row_ptr` cover `quad` and `group`.
    let (quad_ptr, act_ptr) = unsafe {
        (
            weights
                .quants
                .as_ptr()
                .add((quad * blocks + block0) * F::QUAD_BYTES),
            row_ptr.add(block0 * CHUNKS * A::CHUNK_BYTES),
        )
    };
    if !B::I16_ACC {
        return single_group_dots::<A, F, B>(quad_ptr, act_ptr, correction, mask);
    }
    single_group_i16::<A, F, B>(quad_ptr, act_ptr, correction, mask)
}

#[inline(always)]
fn single_group_dots<A: Activations<B>, F: Format, B: Backend>(
    quad_ptr: *const u8,
    act_ptr: *const u8,
    correction: i32,
    mask: B::Chunk,
) -> B::Dots {
    let (mut d0, mut d1, mut d2, mut d3) = (
        F::seed::<B>(correction),
        B::zero_dots(),
        B::zero_dots(),
        B::zero_dots(),
    );
    if F::PARTS == 1 {
        for base in [0usize, 4] {
            // SAFETY: `base + 0..4 < 8`, within the asserted Q7 block bytes and row chunks.
            unsafe {
                let c0 = F::prepare_weights::<B>(B::load_word(quad_ptr.add(base * WORD)));
                let c1 = F::prepare_weights::<B>(B::load_word(quad_ptr.add((base + 1) * WORD)));
                let c2 = F::prepare_weights::<B>(B::load_word(quad_ptr.add((base + 2) * WORD)));
                let c3 = F::prepare_weights::<B>(B::load_word(quad_ptr.add((base + 3) * WORD)));
                d0 = B::dot(d0, A::chunk(act_ptr.add(base * A::CHUNK_BYTES)), c0);
                d1 = B::dot(d1, A::chunk(act_ptr.add((base + 1) * A::CHUNK_BYTES)), c1);
                d2 = B::dot(d2, A::chunk(act_ptr.add((base + 2) * A::CHUNK_BYTES)), c2);
                d3 = B::dot(d3, A::chunk(act_ptr.add((base + 3) * A::CHUNK_BYTES)), c3);
            }
        }
    } else if F::PARTS == 2 {
        // SAFETY: Q4 has 4 words per block, 2 parts per word, within asserted bounds.
        unsafe {
            let step = |dot: B::Dots, word: usize| {
                let raw = B::load_word(quad_ptr.add(word * WORD));
                let low = F::prepare_weights::<B>(F::part::<B, 0>(raw, mask));
                let high = F::prepare_weights::<B>(F::part::<B, 1>(raw, mask));
                let a0 = A::chunk(act_ptr.add(word * A::CHUNK_BYTES));
                let a1 = A::chunk(act_ptr.add((word + F::WORDS) * A::CHUNK_BYTES));
                B::dot(B::dot(dot, a0, low), a1, high)
            };
            d0 = step(d0, 0);
            d1 = step(d1, 1);
            d2 = step(d2, 2);
            d3 = step(d3, 3);
        }
    } else {
        for index in 0..F::BLOCKS_PER_GROUP * F::WORDS {
            let (block, word) = (index / F::WORDS, index % F::WORDS);
            let base = block * CHUNKS + word;
            // SAFETY: `index < 8` and `base + part * 2 < 32`, within asserted bounds.
            unsafe {
                let raw = B::load_word(quad_ptr.add(index * WORD));
                let p0 = F::prepare_weights::<B>(F::part::<B, 0>(raw, mask));
                let p1 = F::prepare_weights::<B>(F::part::<B, 1>(raw, mask));
                let p2 = F::prepare_weights::<B>(F::part::<B, 2>(raw, mask));
                let p3 = F::prepare_weights::<B>(F::part::<B, 3>(raw, mask));
                d0 = B::dot(d0, A::chunk(act_ptr.add(base * A::CHUNK_BYTES)), p0);
                d1 = B::dot(d1, A::chunk(act_ptr.add((base + 2) * A::CHUNK_BYTES)), p1);
                d2 = B::dot(d2, A::chunk(act_ptr.add((base + 4) * A::CHUNK_BYTES)), p2);
                d3 = B::dot(d3, A::chunk(act_ptr.add((base + 6) * A::CHUNK_BYTES)), p3);
            }
        }
    }
    B::add_dots(B::add_dots(d0, d1), B::add_dots(d2, d3))
}

#[inline(always)]
fn single_group_i16<A: Activations<B>, F: Format, B: Backend>(
    quad_ptr: *const u8,
    act_ptr: *const u8,
    correction: i32,
    mask: B::Chunk,
) -> B::Dots {
    let (mut acc0, mut acc1) = (B::zero_acc(), B::zero_acc());
    if F::PARTS == 1 {
        for base in [0usize, 2, 4, 6] {
            // SAFETY: `base + 0..2 < 8`, within asserted Q7 block bytes and row chunks.
            unsafe {
                let w0 = F::prepare_weights::<B>(B::load_word(quad_ptr.add(base * WORD)));
                let w1 = F::prepare_weights::<B>(B::load_word(quad_ptr.add((base + 1) * WORD)));
                acc0 = B::dot_acc(acc0, A::chunk(act_ptr.add(base * A::CHUNK_BYTES)), w0);
                acc1 = B::dot_acc(acc1, A::chunk(act_ptr.add((base + 1) * A::CHUNK_BYTES)), w1);
            }
        }
    } else if F::PARTS == 2 {
        for word in 0..F::WORDS {
            // SAFETY: `word < 4`, within asserted Q4 block bytes and row chunks.
            unsafe {
                let raw = B::load_word(quad_ptr.add(word * WORD));
                let w0 = F::prepare_weights::<B>(F::part::<B, 0>(raw, mask));
                let w1 = F::prepare_weights::<B>(F::part::<B, 1>(raw, mask));
                acc0 = B::dot_acc(acc0, A::chunk(act_ptr.add(word * A::CHUNK_BYTES)), w0);
                acc1 = B::dot_acc(
                    acc1,
                    A::chunk(act_ptr.add((word + F::WORDS) * A::CHUNK_BYTES)),
                    w1,
                );
            }
        }
    } else {
        for index in 0..F::BLOCKS_PER_GROUP * F::WORDS {
            let (block, word) = (index / F::WORDS, index % F::WORDS);
            let base = block * CHUNKS + word;
            // SAFETY: `index < 8` and `base + part * 2 < 32`, within asserted bounds.
            unsafe {
                let raw = B::load_word(quad_ptr.add(index * WORD));
                let p0 = F::prepare_weights::<B>(F::part::<B, 0>(raw, mask));
                let p1 = F::prepare_weights::<B>(F::part::<B, 1>(raw, mask));
                let p2 = F::prepare_weights::<B>(F::part::<B, 2>(raw, mask));
                let p3 = F::prepare_weights::<B>(F::part::<B, 3>(raw, mask));
                acc0 = B::dot_acc(acc0, A::chunk(act_ptr.add(base * A::CHUNK_BYTES)), p0);
                acc1 = B::dot_acc(acc1, A::chunk(act_ptr.add((base + 2) * A::CHUNK_BYTES)), p1);
                acc0 = B::dot_acc(acc0, A::chunk(act_ptr.add((base + 4) * A::CHUNK_BYTES)), p2);
                acc1 = B::dot_acc(acc1, A::chunk(act_ptr.add((base + 6) * A::CHUNK_BYTES)), p3);
            }
        }
    }
    B::flush_acc(B::flush_acc(F::seed::<B>(correction), acc0), acc1)
}

/// Output quads per N-panel when K-tiling wide matrices (`128` quads × `4` rows = `8 KB` in L1).
const KPANEL_QUADS: usize = 128;

/// Never inlined: V8 optimizes a wasm function only on a later call, once its tiering budget is
/// spent, never a loop already running (no on-stack replacement), so the hot loops live in a
/// function called per `ROWS_PER_CALL` rows rather than in a caller entered once per image.
#[inline(never)]
fn quant_tiles<F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    rows: Range<usize>,
    cols: Range<usize>,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let blocks = weights.cols / BLOCK;
    let groups = blocks / F::BLOCKS_PER_GROUP;
    let quads = cols.end / QUAD;
    assert!(
        weights.quants.len() >= quads * blocks * F::QUAD_BYTES
            && weights.scales.len() >= quads * groups * QUAD,
        "weights cover the columns"
    );
    assert!(
        x.quants.len() >= rows.end * weights.cols
            && x.scales.len() >= rows.end * groups
            && x.corrections.len() >= rows.end * groups,
        "activations cover the rows"
    );
    let one = black_box(1);
    if one == 0 {
        return;
    }
    let mut broadcast = [const { MaybeUninit::<B::Chunk>::uninit() }; TILE_CHUNKS];
    for start in rows.clone().step_by(B::TILE) {
        let tile = (rows.end - start).min(B::TILE);
        let quants = &x.quants[start * weights.cols..(start + tile) * weights.cols];
        let mut store_tile =
            |row: usize, col: usize, values: [f32; QUAD]| store(start + row, col, values);
        if tile == B::TILE && weights.cols <= BROADCAST_COLS {
            broadcast_chunks::<B>(quants, &mut broadcast);
            let stride = weights.cols / CHUNK_INPUTS * size_of::<B::Chunk>();
            let span = TileSpan {
                first_row: start,
                rows: Strided {
                    first: broadcast.as_ptr().cast(),
                    stride,
                },
                cols: cols.clone(),
                one,
            };
            quant_tile::<4, Broadcast, F, B>(weights, x, &span, &mut store_tile);
        } else if tile == B::TILE && weights.cols > BROADCAST_COLS {
            quant_tile_ktiled::<4, F, B>(
                weights,
                x,
                (start, cols.clone(), one),
                &mut broadcast,
                &mut store_tile,
            );
        } else {
            dispatch_compact_tile::<F, B>(
                weights,
                x,
                (tile, start, cols.clone(), one),
                quants.as_ptr().cast(),
                &mut store_tile,
            );
        }
    }
}

#[inline(always)]
fn dispatch_compact_tile<F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    (tile, start, cols, one): (usize, usize, Range<usize>, usize),
    first: *const u8,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let span = TileSpan {
        first_row: start,
        rows: Strided {
            first,
            stride: weights.cols,
        },
        cols,
        one,
    };
    match tile {
        1 => quant_tile::<1, Compact, F, B>(weights, x, &span, store),
        2 => quant_tile::<2, Compact, F, B>(weights, x, &span, store),
        3 => quant_tile::<3, Compact, F, B>(weights, x, &span, store),
        _ => unreachable!("tail tiles have fewer than {MAX_TILE} rows"),
    }
}

/// Broadcasts `ROWS` rows of `quants[start..start + ROWS]` for input slice `k_start..k_end`.
fn broadcast_panel<const ROWS: usize, B: Backend>(
    quants: &[i8],
    width: usize,
    (start, k_start, k_len): (usize, usize, usize),
    chunks: &mut [MaybeUninit<B::Chunk>],
) {
    let row_chunks = k_len / CHUNK_INPUTS;
    for row in 0..ROWS {
        let src = &quants[(start + row) * width + k_start..][..k_len];
        let dst = &mut chunks[row * row_chunks..(row + 1) * row_chunks];
        broadcast_chunks::<B>(src, dst);
    }
}

/// Wide-K tiled broadcast path (`weights.cols > BROADCAST_COLS`): accumulates all K-panels into
/// `panel_sums` via the `store`-independent `quant_tile_kpanels`, then flushes to `store`.
fn quant_tile_ktiled<const ROWS: usize, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    (start, cols, one): (usize, Range<usize>, usize),
    broadcast: &mut [MaybeUninit<B::Chunk>; TILE_CHUNKS],
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let mut panel_sums = [[B::zero(); KPANEL_QUADS]; ROWS];
    let (first_quad, end_quad) = (cols.start / QUAD, cols.end / QUAD);
    for q_start in (first_quad..end_quad).step_by(KPANEL_QUADS) {
        let q_end = (q_start + KPANEL_QUADS).min(end_quad);
        quant_tile_kpanels::<ROWS, F, B>(
            weights,
            x,
            (start, q_start..q_end, one),
            broadcast,
            &mut panel_sums,
        );
        for (row, row_sums) in panel_sums.iter().enumerate() {
            for (local, &sum) in row_sums[..q_end - q_start].iter().enumerate() {
                store(row, (q_start + local) * QUAD, B::lanes(sum));
            }
        }
    }
}

#[inline(never)]
fn quant_tile_kpanels<const ROWS: usize, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    (start, q_range, one): (usize, Range<usize>, usize),
    broadcast: &mut [MaybeUninit<B::Chunk>; TILE_CHUNKS],
    panel_sums: &mut [[B::Sums; KPANEL_QUADS]; ROWS],
) {
    let panel_groups = BROADCAST_COLS / (BLOCK * F::BLOCKS_PER_GROUP);
    let total_groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    let mut noop = |_, _, _| {};
    for g_start in (0..total_groups).step_by(panel_groups) {
        let g_end = (g_start + panel_groups).min(total_groups);
        let k_start = g_start * BLOCK * F::BLOCKS_PER_GROUP;
        let k_len = (g_end - g_start) * BLOCK * F::BLOCKS_PER_GROUP;
        broadcast_panel::<ROWS, B>(x.quants, weights.cols, (start, k_start, k_len), broadcast);
        let stride = k_len / CHUNK_INPUTS * size_of::<B::Chunk>();
        let span = TileSpan {
            first_row: start,
            rows: Strided {
                first: broadcast.as_ptr().cast(),
                stride,
            },
            cols: q_range.start * QUAD..q_range.end * QUAD,
            one,
        };
        let is_first = g_start == 0;
        quant_tile_kpanel::<ROWS, F, B>(
            weights,
            x,
            (&span, g_start..g_end),
            (is_first, false, panel_sums),
            &mut noop,
        );
    }
}

#[inline(always)]
fn quant_tile_kpanel<const ROWS: usize, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, group_range): (&TileSpan, Range<usize>),
    (is_first, is_last, panel_sums): (bool, bool, &mut [[B::Sums; KPANEL_QUADS]; ROWS]),
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    match B::QUADS {
        2 => quant_kpanel_pass::<ROWS, 2, F, B>(
            weights,
            x,
            (span, group_range),
            (is_first, is_last, panel_sums),
            store,
        ),
        3 => quant_kpanel_pass::<ROWS, 3, F, B>(
            weights,
            x,
            (span, group_range),
            (is_first, is_last, panel_sums),
            store,
        ),
        4 => quant_kpanel_pass::<ROWS, 4, F, B>(
            weights,
            x,
            (span, group_range),
            (is_first, is_last, panel_sums),
            store,
        ),
        _ => unreachable!("a backend's QUADS is 2, 3, or 4"),
    }
}

/// Running sums of one output-quad slice across wide-K broadcast panels.
struct PanelSlice<'a, S, const ROWS: usize> {
    offset: usize,
    is_first: bool,
    is_last: bool,
    sums: &'a mut [[S; KPANEL_QUADS]; ROWS],
}

#[inline(always)]
fn quant_kpanel_pass<const ROWS: usize, const PASS: usize, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, group_range): (&TileSpan, Range<usize>),
    (is_first, is_last, panel_sums): (bool, bool, &mut [[B::Sums; KPANEL_QUADS]; ROWS]),
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let (first, end) = (span.cols.start / QUAD, span.cols.end / QUAD);
    let full = first + (end - first) / PASS * PASS;
    for quad in (first..full).step_by(PASS) {
        let panel = PanelSlice {
            offset: quad - first,
            is_first,
            is_last,
            sums: panel_sums,
        };
        quad_pass_range::<ROWS, PASS, Broadcast, F, B>(
            weights,
            x,
            (span, quad, group_range.clone()),
            Some(panel),
            store,
        );
    }
    for quad in full..end {
        let panel = PanelSlice {
            offset: quad - first,
            is_first,
            is_last,
            sums: panel_sums,
        };
        quad_pass_range::<ROWS, 1, Broadcast, F, B>(
            weights,
            x,
            (span, quad, group_range.clone()),
            Some(panel),
            store,
        );
    }
}

/// Chunks of the largest tile that is broadcast beforehand.
const TILE_CHUNKS: usize = MAX_TILE * BROADCAST_COLS / CHUNK_INPUTS;

/// `quants` into `chunks`: each four values broadcast onto every lane.
fn broadcast_chunks<B: Backend>(quants: &[i8], chunks: &mut [MaybeUninit<B::Chunk>]) {
    for (chunk, inputs) in chunks.iter_mut().zip(quants.as_chunks::<CHUNK_INPUTS>().0) {
        // SAFETY: four readable values.
        chunk.write(unsafe { B::broadcast(inputs.as_ptr()) });
    }
}

/// The activation rows `first_row..first_row + ROWS` and weight rows `cols` of one tile.
struct TileSpan {
    first_row: usize,
    /// The rows' first chunks, as the tile's `Activations` read them.
    rows: Strided,
    cols: Range<usize>,
    /// 1, as the compiler cannot see it: its multiples are run-time values to the tile's loops.
    one: usize,
}

/// One tile: `B::QUADS` quads per pass, then the quads left over one at a time.
#[inline(always)]
fn quant_tile<const ROWS: usize, A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    span: &TileSpan,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    match B::QUADS {
        2 => quant_tile_pass::<ROWS, 2, A, F, B>(weights, x, span, store),
        3 => quant_tile_pass::<ROWS, 3, A, F, B>(weights, x, span, store),
        4 => quant_tile_pass::<ROWS, 4, A, F, B>(weights, x, span, store),
        _ => unreachable!("a backend's QUADS is 2, 3, or 4"),
    }
}

#[inline(always)]
fn quant_tile_pass<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    weights: &QuantWeights,
    x: &Quantized,
    span: &TileSpan,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let (first, end) = (span.cols.start / QUAD, span.cols.end / QUAD);
    let full = if ROWS == 1 {
        first
    } else {
        first + (end - first) / PASS * PASS
    };
    for quad in (first..full).step_by(PASS) {
        quad_pass::<ROWS, PASS, A, F, B>(weights, x, span, quad, store);
    }
    for quad in full..end {
        quad_pass::<ROWS, 1, A, F, B>(weights, x, span, quad, store);
    }
}

/// `ROWS` activation rows against `PASS` quads from `first_quad`; each group's blocks add up as
/// integers before one scaling.
#[inline(always)]
fn quad_pass<const ROWS: usize, const PASS: usize, A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    x: &Quantized,
    span: &TileSpan,
    first_quad: usize,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    quad_pass_range::<ROWS, PASS, A, F, B>(weights, x, (span, first_quad, 0..groups), None, store);
}

#[inline(always)]
fn quad_pass_range<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, first_quad, group_range): (&TileSpan, usize, Range<usize>),
    panel: Option<PanelSlice<'_, B::Sums, ROWS>>,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    if !B::I16_ACC && ROWS * PASS <= 12 {
        quad_pass_reg_sums::<ROWS, PASS, A, F, B>(
            weights,
            x,
            (span, first_quad, group_range),
            panel,
            store,
        );
    } else {
        quad_pass_mem_sums::<ROWS, PASS, A, F, B>(
            weights,
            x,
            (span, first_quad, group_range),
            panel,
            store,
        );
    }
}

#[inline(always)]
fn quad_pass_reg_sums<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, first_quad, group_range): (&TileSpan, usize, Range<usize>),
    panel: Option<PanelSlice<'_, B::Sums, ROWS>>,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    let step_one = if ROWS == 1 { 1 } else { span.one };
    let mask = format_mask::<F, B>();
    let group_base = group_range.start;
    let mut reg_sums: [[B::Sums; PASS]; ROWS] = match &panel {
        Some(slice) if !slice.is_first => std::array::from_fn(|row| {
            std::array::from_fn(|quad| slice.sums[row][slice.offset + quad])
        }),
        _ => [[B::zero(); PASS]; ROWS],
    };
    for group in group_range {
        let dots = accumulate_group::<ROWS, PASS, A, F, B>(
            weights,
            x,
            (span, first_quad, group, group - group_base),
            mask,
            step_one,
        );
        // SAFETY: the quads' scales lie within the asserted weight scales.
        let column_scales: [B::Sums; PASS] = std::array::from_fn(|quad| unsafe {
            let index = ((first_quad + quad) * groups + group) * QUAD;
            B::load_scales(weights.scales.as_ptr().add(index))
        });
        for (row, (row_sums, row_dots)) in reg_sums.iter_mut().zip(&dots).enumerate() {
            // SAFETY: the scale lies within the asserted activation scales.
            let row_scale = unsafe {
                *x.scales
                    .get_unchecked((span.first_row + row) * groups + group)
            };
            for ((sum, dot), scales) in row_sums.iter_mut().zip(row_dots).zip(&column_scales) {
                *sum = B::scale(*sum, *dot, (*scales, row_scale));
            }
        }
    }
    match panel {
        Some(slice) if !slice.is_last => {
            for (dst_row, row_sums) in slice.sums.iter_mut().zip(reg_sums) {
                dst_row[slice.offset..slice.offset + PASS].copy_from_slice(&row_sums);
            }
        }
        _ => {
            for (row, row_sums) in reg_sums.into_iter().enumerate() {
                for (quad, sum) in row_sums.into_iter().enumerate() {
                    store(row, (first_quad + quad) * QUAD, B::lanes(sum));
                }
            }
        }
    }
}

#[inline(always)]
fn quad_pass_mem_sums<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, first_quad, group_range): (&TileSpan, usize, Range<usize>),
    panel: Option<PanelSlice<'_, B::Sums, ROWS>>,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    let groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    let mut sums = [[MaybeUninit::<B::Sums>::uninit(); PASS]; ROWS];
    let stride = PASS * span.one;
    let sums_at: *mut B::Sums = sums.as_mut_ptr().cast();
    let step_one = if ROWS == 1 { 1 } else { span.one };
    let mask = format_mask::<F, B>();
    let group_base = group_range.start;
    // SAFETY: `stride` is `PASS`, so `row * stride + quad` lies within `sums`.
    unsafe { init_mem_sums::<ROWS, PASS, B>(sums_at, stride, panel.as_ref()) };
    for group in group_range {
        let dots = accumulate_group::<ROWS, PASS, A, F, B>(
            weights,
            x,
            (span, first_quad, group, group - group_base),
            mask,
            step_one,
        );
        // SAFETY: the quads' scales lie within the asserted weight scales.
        let column_scales: [B::Sums; PASS] = std::array::from_fn(|quad| unsafe {
            let index = ((first_quad + quad) * groups + group) * QUAD;
            B::load_scales(weights.scales.as_ptr().add(index))
        });
        for (row, row_dots) in dots.iter().enumerate() {
            // SAFETY: the scale lies within the asserted activation scales.
            let row_scale = unsafe {
                *x.scales
                    .get_unchecked((span.first_row + row) * groups + group)
            };
            for (quad, (dot, scales)) in row_dots.iter().zip(&column_scales).enumerate() {
                // SAFETY: `row < ROWS`, `quad < PASS` and `stride` is `PASS`: within `sums`.
                unsafe {
                    let sum = sums_at.add(row * stride + quad);
                    *sum = B::scale(*sum, *dot, (*scales, row_scale));
                }
            }
        }
    }
    // SAFETY: `stride` is `PASS`, so `row * stride + quad` lies within initialized `sums`.
    unsafe { finish_mem_sums::<ROWS, PASS, B>(sums_at, stride, first_quad, panel, store) };
}

#[inline(always)]
unsafe fn init_mem_sums<const ROWS: usize, const PASS: usize, B: Backend>(
    sums_at: *mut B::Sums,
    stride: usize,
    panel: Option<&PanelSlice<'_, B::Sums, ROWS>>,
) {
    match panel {
        Some(slice) if !slice.is_first => {
            for (row, src_row) in slice.sums.iter().enumerate() {
                for (quad, &val) in src_row[slice.offset..slice.offset + PASS]
                    .iter()
                    .enumerate()
                {
                    // SAFETY: forwarded from caller (`row * stride + quad < ROWS * PASS`).
                    unsafe { sums_at.add(row * stride + quad).write_volatile(val) };
                }
            }
        }
        _ => {
            for index in 0..ROWS * stride {
                // SAFETY: forwarded from caller (`index < ROWS * PASS`).
                unsafe { sums_at.add(index).write_volatile(B::zero()) };
            }
        }
    }
}

#[inline(always)]
unsafe fn finish_mem_sums<const ROWS: usize, const PASS: usize, B: Backend>(
    sums_at: *const B::Sums,
    stride: usize,
    first_quad: usize,
    panel: Option<PanelSlice<'_, B::Sums, ROWS>>,
    store: &mut impl FnMut(usize, usize, [f32; QUAD]),
) {
    match panel {
        Some(slice) if !slice.is_last => {
            for (row, dst_row) in slice.sums.iter_mut().enumerate() {
                for (quad, dst) in dst_row[slice.offset..slice.offset + PASS]
                    .iter_mut()
                    .enumerate()
                {
                    // SAFETY: forwarded from caller (`row * stride + quad < ROWS * PASS`).
                    *dst = unsafe { *sums_at.add(row * stride + quad) };
                }
            }
        }
        _ => {
            for row in 0..ROWS {
                for quad in 0..PASS {
                    // SAFETY: forwarded from caller (`row * stride + quad < ROWS * PASS`).
                    let sum = unsafe { *sums_at.add(row * stride + quad) };
                    store(row, (first_quad + quad) * QUAD, B::lanes(sum));
                }
            }
        }
    }
}

/// Operands `stride` bytes apart from `first`: a pass's quads of weights, or a tile's rows of
/// activations.
#[derive(Clone, Copy)]
struct Strided {
    first: *const u8,
    stride: usize,
}

impl Strided {
    /// Operand `index`, `offset` bytes in.
    ///
    /// # Safety
    /// The bytes read there lie within the operands' allocation.
    unsafe fn at(self, index: usize, offset: usize) -> *const u8 {
        // SAFETY: forwarded from the caller.
        unsafe { self.first.add(index * self.stride + offset) }
    }
}

#[inline(always)]
unsafe fn group_ptrs<A: Activations<B>, F: Format, B: Backend>(
    weights: &QuantWeights,
    span: &TileSpan,
    first_quad: usize,
    group: usize,
    local_group: usize,
) -> (Strided, Strided) {
    let blocks = weights.cols / BLOCK;
    let block0 = group * F::BLOCKS_PER_GROUP;
    let local_block0 = local_group * F::BLOCKS_PER_GROUP;
    // SAFETY: forwarded from caller, which asserted weights cover `first_quad + PASS` and rows.
    unsafe {
        let quad = weights
            .quants
            .as_ptr()
            .add((first_quad * blocks + block0) * F::QUAD_BYTES);
        let row = span.rows.at(0, local_block0 * CHUNKS * A::CHUNK_BYTES);
        (
            Strided {
                first: quad,
                stride: blocks * F::QUAD_BYTES,
            },
            Strided {
                first: row,
                stride: span.rows.stride,
            },
        )
    }
}

/// Accumulates all blocks of `group` into `dots`. On `I16_ACC` targets (`wasm32` without
/// relaxed SIMD), accumulates in `i16x8` and flushes once per group (`Q4`/`T2`, keeping `dots`
/// dead during the inner loop to free registers) or twice per block (`Q7`).
#[inline(always)]
fn accumulate_group<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    weights: &QuantWeights,
    x: &Quantized,
    (span, first_quad, group, local_group): (&TileSpan, usize, usize, usize),
    mask: B::Chunk,
    step_one: usize,
) -> [[B::Dots; PASS]; ROWS] {
    let groups = weights.cols / (BLOCK * F::BLOCKS_PER_GROUP);
    let seed_dots = || -> [[B::Dots; PASS]; ROWS] {
        std::array::from_fn(|row| {
            let idx = (span.first_row + row) * groups + group;
            // SAFETY: `idx < rows * groups` asserted in `quant_tiles`.
            [F::seed::<B>(unsafe { *x.corrections.get_unchecked(idx) }); PASS]
        })
    };
    // SAFETY: callers asserted weights cover `first_quad + PASS` and `span.rows` covers `ROWS`.
    let ptrs = unsafe { group_ptrs::<A, F, B>(weights, span, first_quad, group, local_group) };
    let words = 0..F::BLOCKS_PER_GROUP * F::WORDS * step_one;
    if !B::I16_ACC {
        let mut dots = seed_dots();
        if F::PARTS == 2 && PASS <= 3 {
            accumulate_q4_word_outer::<ROWS, PASS, A, F, B>(&mut dots, ptrs, words, mask);
        } else {
            accumulate_parts::<ROWS, PASS, A, F, B, _>(&mut dots, ptrs, words, mask, B::dot);
        }
        return dots;
    }
    if F::SIGNED_Q7 {
        let half = F::WORDS / 2;
        let mut dots = seed_dots();
        for first_word in [0, half] {
            let mut acc = [[B::zero_acc(); PASS]; ROWS];
            let slice = first_word..first_word + half * step_one;
            accumulate_part::<ROWS, PASS, A, F, B, _, 0>(&mut acc, ptrs, slice, mask, &B::dot_acc);
            flush_all::<ROWS, PASS, B>(&mut dots, &acc);
        }
        return dots;
    }
    let mut acc = [[B::zero_acc(); PASS]; ROWS];
    accumulate_words_i16::<ROWS, PASS, A, F, B>(&mut acc, ptrs, (words, step_one), mask);
    let mut dots = seed_dots();
    flush_all::<ROWS, PASS, B>(&mut dots, &acc);
    dots
}

/// `I16_ACC` word-outer accumulation with an opaque part loop so V8 keeps only one unpacked part
/// live at a time.
#[inline(always)]
fn accumulate_words_i16<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    acc: &mut [[B::Acc; PASS]; ROWS],
    (quads, rows): (Strided, Strided),
    (words, step_one): (Range<usize>, usize),
    mask: B::Chunk,
) {
    for index in words {
        // SAFETY: `index` lies within the group's weight bytes asserted in `quant_tiles`.
        let mut codes: [B::Chunk; PASS] =
            std::array::from_fn(|quad| unsafe { B::load_word(quads.at(quad, index * WORD)) });
        let (block, word) = if F::BLOCKS_PER_GROUP == 1 {
            (0, index)
        } else {
            (index / F::WORDS, index % F::WORDS)
        };
        let base_chunk = block * CHUNKS + word;
        for part in 0..F::PARTS * step_one {
            let chunks = codes.map(|code| F::prepare_weights::<B>(B::and_chunk(code, mask)));
            codes = codes.map(|code| {
                if F::PARTS == 2 {
                    B::shr_chunk::<4>(code)
                } else {
                    B::shr_chunk::<2>(code)
                }
            });
            let chunk = base_chunk + part * F::WORDS;
            for (row, row_acc) in acc.iter_mut().enumerate() {
                // SAFETY: `chunk` lies within the tile's rows.
                let activations = unsafe { A::chunk(rows.at(row, chunk * A::CHUNK_BYTES)) };
                for (slot, weight) in row_acc.iter_mut().zip(chunks) {
                    *slot = B::dot_acc(*slot, activations, weight);
                }
            }
        }
    }
}

#[inline(always)]
fn flush_all<const ROWS: usize, const PASS: usize, B: Backend>(
    dots: &mut [[B::Dots; PASS]; ROWS],
    acc: &[[B::Acc; PASS]; ROWS],
) {
    for (row_dots, row_acc) in dots.iter_mut().zip(acc) {
        for (dot, &part) in row_dots.iter_mut().zip(row_acc) {
            *dot = B::flush_acc(*dot, part);
        }
    }
}

/// Single-load `Q4` loop for `PASS <= 3` (`3 codes + 3 unpacked + 4 acts + 12 dots + 1 mask = 23`):
/// loads each packed word once for both nibble parts without spilling.
#[inline(always)]
fn accumulate_q4_word_outer<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
>(
    dots: &mut [[B::Dots; PASS]; ROWS],
    (quads, rows): (Strided, Strided),
    words: Range<usize>,
    mask: B::Chunk,
) {
    for word in words {
        // SAFETY: `word` lies within the group's weight bytes asserted in `quant_tiles`.
        let raw: [B::Chunk; PASS] =
            std::array::from_fn(|quad| unsafe { B::load_word(quads.at(quad, word * WORD)) });
        let low = raw.map(|code| F::prepare_weights::<B>(F::part::<B, 0>(code, mask)));
        for (row, row_dots) in dots.iter_mut().enumerate() {
            // SAFETY: `word` lies within the tile's rows.
            let act = unsafe { A::chunk(rows.at(row, word * A::CHUNK_BYTES)) };
            for (slot, weight) in row_dots.iter_mut().zip(low) {
                *slot = B::dot(*slot, act, weight);
            }
        }
        let high = raw.map(|code| F::prepare_weights::<B>(F::part::<B, 1>(code, mask)));
        let chunk = F::WORDS + word;
        for (row, row_dots) in dots.iter_mut().enumerate() {
            // SAFETY: `chunk` lies within the tile's rows.
            let act = unsafe { A::chunk(rows.at(row, chunk * A::CHUNK_BYTES)) };
            for (slot, weight) in row_dots.iter_mut().zip(high) {
                *slot = B::dot(*slot, act, weight);
            }
        }
    }
}

/// Runs each packed `PART` in its own word loop so V8 never holds raw words AND unpacked chunks
/// live simultaneously across `4 × 4` accumulators (re-reads of a 64–128 byte group hit L1).
#[inline(always)]
fn accumulate_parts<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
    Acc: Copy,
>(
    acc: &mut [[Acc; PASS]; ROWS],
    ptrs: (Strided, Strided),
    words: Range<usize>,
    mask: B::Chunk,
    step: impl Fn(Acc, B::Chunk, B::Weights) -> Acc,
) {
    accumulate_part::<ROWS, PASS, A, F, B, _, 0>(acc, ptrs, words.clone(), mask, &step);
    if F::PARTS >= 2 {
        accumulate_part::<ROWS, PASS, A, F, B, _, 1>(acc, ptrs, words.clone(), mask, &step);
    }
    if F::PARTS >= 4 {
        accumulate_part::<ROWS, PASS, A, F, B, _, 2>(acc, ptrs, words.clone(), mask, &step);
        accumulate_part::<ROWS, PASS, A, F, B, _, 3>(acc, ptrs, words, mask, &step);
    }
}

#[inline(always)]
fn accumulate_part<
    const ROWS: usize,
    const PASS: usize,
    A: Activations<B>,
    F: Format,
    B: Backend,
    Acc: Copy,
    const PART: usize,
>(
    acc: &mut [[Acc; PASS]; ROWS],
    (quads, rows): (Strided, Strided),
    words: Range<usize>,
    mask: B::Chunk,
    step: &impl Fn(Acc, B::Chunk, B::Weights) -> Acc,
) {
    for index in words {
        let chunks: [B::Weights; PASS] = std::array::from_fn(|quad| {
            // SAFETY: `index` lies within the group's weight bytes asserted in `quant_tiles`.
            let raw = unsafe { B::load_word(quads.at(quad, index * WORD)) };
            F::prepare_weights::<B>(F::part::<B, PART>(raw, mask))
        });
        let chunk = if F::BLOCKS_PER_GROUP == 1 {
            PART * F::WORDS + index
        } else {
            (index / F::WORDS) * CHUNKS + PART * F::WORDS + (index % F::WORDS)
        };
        for (row, row_acc) in acc.iter_mut().enumerate() {
            // SAFETY: `chunk` lies within the tile's rows.
            let activations = unsafe { A::chunk(rows.at(row, chunk * A::CHUNK_BYTES)) };
            for (slot, weight) in row_acc.iter_mut().zip(chunks) {
                *slot = step(*slot, activations, weight);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{QuantizedMatrix, QuantizedRows, matmul_with};
    use crate::arch::{Active, Backend, Scalar};
    use crate::quant::{BLOCK, QUAD};
    use crate::tensor::{DType, Matrix, MatrixStorage, Table, Tensor};

    fn pseudo_random(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    /// The dequantized weights times the activations dequantized from int8 per `group` values,
    /// in f64.
    fn reference(weights: &Matrix, x: &[f32], (rows, group): (usize, usize)) -> Vec<f64> {
        let width = weights.cols;
        let mut weight_row = vec![0.0; width];
        let mut out = vec![0.0; rows * weights.rows];
        for col in 0..weights.rows {
            weights.dequantize_row(col, &mut weight_row);
            for row in 0..rows {
                let quantized = x[row * width..(row + 1) * width]
                    .chunks(group)
                    .flat_map(|block| {
                        let scale = block.iter().fold(0.0f32, |max, x| max.max(x.abs())) / 127.0;
                        block
                            .iter()
                            .map(move |x| f64::from((x / scale).round_ties_even() * scale))
                    });
                let products = weight_row
                    .iter()
                    .zip(quantized)
                    .map(|(&weight, x)| f64::from(weight) * x);
                out[row * weights.rows + col] = products.sum();
            }
        }
        out
    }

    fn assert_matches_dequantized_product<B: Backend>() {
        let (outputs, width) = (25, 128);
        let values = pseudo_random(outputs * width, 1);
        for dtype in [DType::Q7b32, DType::Q4b32, DType::T2b128] {
            let tensor = Tensor::encode(dtype, vec![outputs, width], &values).unwrap();
            let table = Table::new(tensor).unwrap();
            let weights = table.matrix();
            let group = dtype.quant_format().unwrap().group();
            for rows in [1, 3, 8, 11] {
                let x = pseudo_random(rows * width, 7 + rows as u32);
                let expected = reference(&weights, &x, (rows, group));
                let mut scratch = QuantizedRows::default();
                let input = scratch.input(&weights, &x);
                let quads = outputs.next_multiple_of(QUAD);
                let mut got = vec![0.0f32; rows * quads];
                matmul_with::<B>(&weights, &input, 0..quads, |row, col, values| {
                    got[row * quads + col..][..QUAD].copy_from_slice(&values);
                });
                let got = got.chunks_exact(quads).flat_map(|row| &row[..outputs]);
                for (value, want) in got.zip(&expected) {
                    let error = (f64::from(*value) - want).abs();
                    assert!(
                        error < 1e-4 * (1.0 + want.abs()),
                        "{dtype:?} rows={rows}: {value} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_backend_matches_the_dequantized_product() {
        assert_matches_dequantized_product::<Active>();
        assert_matches_dequantized_product::<Scalar>();
    }

    fn assert_active_matches_scalar(
        dtype: DType,
        (outputs, width): (usize, usize),
        cols: std::ops::Range<usize>,
        rows_list: &[usize],
    ) {
        let values = pseudo_random(outputs * width, 31 + outputs as u32);
        let tensor = Tensor::encode(dtype, vec![outputs, width], &values).unwrap();
        let table = Table::new(tensor).unwrap();
        let weights = table.matrix();
        let span = cols.len();
        for &rows in rows_list {
            let x = pseudo_random(rows * width, 71 + rows as u32);
            let mut scratch = QuantizedRows::default();
            let input = scratch.input(&weights, &x);
            let mut got = vec![f32::NAN; rows * span];
            let mut want = vec![f32::NAN; rows * span];
            matmul_with::<Active>(&weights, &input, cols.clone(), |row, col, vals| {
                got[row * span + (col - cols.start)..][..QUAD].copy_from_slice(&vals);
            });
            matmul_with::<Scalar>(&weights, &input, cols.clone(), |row, col, vals| {
                want[row * span + (col - cols.start)..][..QUAD].copy_from_slice(&vals);
            });
            for (index, (&actual, &expected)) in got.iter().zip(&want).enumerate() {
                let error = (actual - expected).abs();
                assert!(
                    error < 1e-4 * (1.0 + expected.abs()),
                    "{dtype:?} ({outputs}x{width}, {cols:?}) rows={rows} idx={index}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn active_backend_matches_scalar_across_edge_shapes_and_col_slices() {
        let edge_rows = &[1, 5, 13, 17, 33, 65];
        for (outputs, width, cols) in [
            (25, 17, 0..28),
            (36, 129, 4..36),
            (68, 260, 16..68),
            (12, 1, 0..12),
        ] {
            assert_active_matches_scalar(DType::F32, (outputs, width), cols, edge_rows);
        }
        let quant_rows = &[1, 5, 13, 17, 33, 64];
        for (dtype, outputs, width, cols, rows) in [
            (DType::Q7b32, 25, 160, 4..28, quant_rows.as_slice()),
            (DType::Q4b32, 68, 384, 16..68, quant_rows.as_slice()),
            (DType::T2b128, 36, 384, 8..36, quant_rows.as_slice()),
            (DType::Q7b32, 20, 4224, 4..20, &[13][..]),
            (DType::Q4b32, 20, 4224, 4..20, &[13][..]),
            (DType::T2b128, 20, 4224, 4..20, &[13][..]),
        ] {
            assert_active_matches_scalar(dtype, (outputs, width), cols, rows);
        }
    }

    #[test]
    fn a_row_of_subnormal_values_keeps_seven_bit_codes() {
        let mut row = [0.0; BLOCK];
        row[0] = f32::from_bits(94);
        let mut matrix = QuantizedMatrix::default();
        matrix.reset(BLOCK);
        matrix.push(&row);
        let MatrixStorage::Quant { quants, .. } = matrix.matrix().storage else {
            panic!("a quantized matrix");
        };
        assert_eq!(quants[..2], [127, 64]);
    }
}
