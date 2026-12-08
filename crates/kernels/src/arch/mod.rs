//! The only per-target code: one `Backend` per instruction set — wasm relaxed SIMD
//! (`i32x4.relaxed_dot_i8x16_i7x16_add_s`; weights are 7-bit, so the result is defined on every
//! engine) or SIMD128 (`extmul` and pairwise adds), aarch64 SME2 (`smopa`/`fmopa`, runtime
//! detected) and NEON (`sdot`), and scalar. `Active` is chosen at compile time from the target
//! features; the scalar backend is also built for tests, which check every backend against an
//! f64 reference.

#![expect(
    unsafe_code,
    reason = "the backend contract loads blocks through raw pointers"
)]

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
mod neon;
#[cfg(any(
    test,
    not(any(
        target_arch = "wasm32",
        all(target_arch = "aarch64", target_feature = "dotprod")
    ))
))]
mod scalar;
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
pub(crate) mod sme;
#[cfg(target_arch = "wasm32")]
mod wasm;

use std::ops::Range;

use crate::quant::{BLOCK, CHUNK_INPUTS, QUAD, group_scale};

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
pub(crate) type Active = neon::Neon;
#[cfg(not(any(
    target_arch = "wasm32",
    all(target_arch = "aarch64", target_feature = "dotprod")
)))]
pub(crate) type Active = scalar::Scalar;
#[cfg(test)]
pub(crate) use scalar::Scalar;
#[cfg(target_arch = "wasm32")]
pub(crate) type Active = wasm::Wasm;

/// Lanes of a dot product: the rows of a quad, one output column each.
pub(crate) const LANES: usize = QUAD;
/// Chunks of a block.
pub(crate) const CHUNKS: usize = BLOCK / CHUNK_INPUTS;
/// Values per run of `exp_sweep`: the partial sums it returns, one per offset in a run.
pub(crate) const EXP_RUN: usize = 8;

/// Parameters of a depthwise convolution's interior 4-pixel pass: bias, tap-major weights and
/// each tap's offset in the input slice.
#[derive(Clone, Copy)]
pub(crate) struct DepthwiseKernel<'a> {
    pub(crate) bias: &'a [f32],
    pub(crate) taps: &'a [f32],
    pub(crate) offsets: &'a [usize],
}

/// The int8 dot-product contract every instruction set implements over the quad layout
/// (`quant`): a chunk is 16 codes, four consecutive inputs of each of a quad's four rows; the
/// activations that meet it are one row's same four inputs, broadcast to every lane; a dot
/// adds each lane's four products to it. The blocks of a group share a weight scale per lane
/// and one activation scale, so their integer dot products add up before one conversion to
/// f32.
pub(crate) trait Backend {
    type Chunk: Copy;
    /// A chunk of weights prepared for `dot`: `Chunk` on dot-product targets, or widened `i16x8`
    /// halves on non-relaxed wasm SIMD128.
    type Weights: Copy;
    /// Four i32 partial dot products, one per lane.
    type Dots: Copy;
    /// Per-chunk accumulator (`Dots` on dot-product targets, `[v128; 2]` of `i16x8` on
    /// non-relaxed wasm SIMD128).
    type Acc: Copy;
    /// Four f32 partial sums, one per lane.
    type Sums: Copy;

    /// Activation rows per matmul tile (each weight chunk is loaded once for all of them): as
    /// many as the target keeps in registers, measured per instruction set (at most 6).
    const TILE: usize;
    /// Quads per pass of a tile (at most 4).
    const QUADS: usize = 4;
    /// Whether `dot` accumulates in `i16x8` and flushes to `Dots` (non-relaxed wasm SIMD128).
    const I16_ACC: bool = false;
    /// Whether this backend dispatches large matmuls to the aarch64 SME2 matrix engine when
    /// detected at run time.
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    const SME: bool = false;

    /// A word of a stored quad block: the codes of one chunk (`Q7b32`), or of the chunks that
    /// share its bytes.
    ///
    /// # Safety
    /// 16 readable bytes at `at`.
    unsafe fn load_word(at: *const u8) -> Self::Chunk;

    /// Prepares a chunk of weight codes for `dot` (once per chunk, shared across a tile's rows).
    /// When `SIGNED_Q7` is true on `I16_ACC` targets, subtracts `Q7`'s zero point (64) so four
    /// chunks fit `i16`.
    fn prepare_weights<const SIGNED_Q7: bool>(chunk: Self::Chunk) -> Self::Weights;

    /// `byte` replicated across every byte of a chunk (hoisted out of loops on wasm).
    fn splat_u8(byte: u8) -> Self::Chunk;

    /// Bitwise AND of two chunks (masking packed low nibbles or bit pairs).
    fn and_chunk(left: Self::Chunk, right: Self::Chunk) -> Self::Chunk;

    /// Unsigned right shift of every byte in `word` by `BITS`.
    fn shr_chunk<const BITS: i32>(word: Self::Chunk) -> Self::Chunk;

    /// Four activations, broadcast to every lane.
    ///
    /// # Safety
    /// 4 readable bytes at `at`.
    unsafe fn broadcast(at: *const i8) -> Self::Chunk;

    /// A quad's scales for one group.
    ///
    /// # Safety
    /// 4 readable f32s at `at`.
    unsafe fn load_scales(at: *const f32) -> Self::Sums;

    fn zero() -> Self::Sums;

    /// The largest magnitude of 32 values.
    fn absmax(x: &[f32]) -> f32;

    /// The largest of `x` (`−∞` of none).
    fn maximum(x: &[f32]) -> f32;

    /// Quantizes 32 values to int8 at scale `scale` (`round_ties_even(x / scale)`); returns `Σq`.
    fn quantize_block(x: &[f32], scale: f32, out: &mut [i8]) -> i32;

    /// Quantizes 32 values using precomputed finite reciprocal `inv_scale = 1 / scale`; returns
    /// `Σq`.
    fn quantize_block_inv(x: &[f32], inv_scale: f32, out: &mut [i8]) -> i32 {
        Self::quantize_block(x, 1.0 / inv_scale, out)
    }

    /// Zeroed `Dots` accumulator (for multi-accumulator decode streams).
    fn zero_dots() -> Self::Dots {
        Self::seed::<false>(0)
    }

    /// Lane-wise integer addition of two `Dots` accumulators.
    fn add_dots(left: Self::Dots, right: Self::Dots) -> Self::Dots;

    /// The dot products of a group before its first block: `correction`, its `−zero_point · Σa`,
    /// in every lane (zero when `SIGNED_Q7` already removed the zero point in `prepare_weights`).
    fn seed<const SIGNED_Q7: bool>(correction: i32) -> Self::Dots;

    /// `dots + Σ a·w` over one chunk, per lane (dot-product targets).
    fn dot(dots: Self::Dots, activations: Self::Chunk, weights: Self::Weights) -> Self::Dots;

    /// Zeroed `Acc` for an `I16_ACC` run.
    fn zero_acc() -> Self::Acc;

    /// `acc + a·w` over one chunk in `i16x8` (`I16_ACC` targets).
    fn dot_acc(acc: Self::Acc, activations: Self::Chunk, weights: Self::Weights) -> Self::Acc;

    /// Widens and reduces `acc` into `dots` (`I16_ACC` targets).
    fn flush_acc(dots: Self::Dots, acc: Self::Acc) -> Self::Dots;

    /// `sums + dots · column_scales · row_scale`.
    fn scale(sums: Self::Sums, dots: Self::Dots, scales: (Self::Sums, f32)) -> Self::Sums;

    fn lanes(sums: Self::Sums) -> [f32; LANES];

    /// `x[i] = exp(x[i] − shift)` with `ops::exp`'s arithmetic over the whole runs of `EXP_RUN`
    /// values at the start of `x` (the rest untouched); returns the sums of the results at
    /// each offset in a run.
    fn exp_sweep(x: &mut [f32], shift: f32) -> [f32; EXP_RUN];

    /// `exp_sweep` with `ops::exp_fast`'s arithmetic, for `x[i] − shift ≤ 0` at every `i`.
    fn exp_sweep_fast(x: &mut [f32], shift: f32) -> [f32; EXP_RUN];

    /// `x[i] = ops::gelu_tanh(x[i])`, with its arithmetic.
    fn gelu_tanh_sweep(x: &mut [f32]);

    /// `x[i] = ops::silu(x[i])`, with its arithmetic.
    fn silu_sweep(x: &mut [f32]);

    /// `x[i] = ops::gelu_erf(x[i])`, with its arithmetic.
    fn gelu_erf_sweep(x: &mut [f32]);

    /// `x[i] = ops::elu(x[i])`, with its arithmetic.
    fn elu_sweep(x: &mut [f32]);

    /// `x[i] = ops::hard_swish(x[i])`, with its arithmetic.
    fn hard_swish_sweep(x: &mut [f32]);

    /// `x[i] = ops::quick_gelu(x[i])`, with its arithmetic.
    fn quick_gelu_sweep(x: &mut [f32]);

    /// `x[i] *= factor` for every element of `x`.
    fn scale_f32(x: &mut [f32], factor: f32) {
        for value in x {
            *value *= factor;
        }
    }

    /// `out[i] = x[i] * factor * weight[i]`, no fused ops.
    fn scale_mul_f32(x: &[f32], weight: &[f32], factor: f32, out: &mut [f32]) {
        for ((output, value), scale) in out.iter_mut().zip(x).zip(weight) {
            *output = value * factor * scale;
        }
    }

    /// `out[i] = (x[i] - mean) * inverse * weight[i] + bias[i]`, no fused ops.
    fn affine_norm_f32(
        x: &[f32],
        (mean, inverse): (f32, f32),
        (weight, bias): (&[f32], &[f32]),
        out: &mut [f32],
    ) {
        let affine = weight.iter().zip(bias);
        for ((output, value), (scale, shift)) in out.iter_mut().zip(x).zip(affine) {
            *output = (value - mean) * inverse * scale + shift;
        }
    }

    /// Rotation by halves (`first[i]`, `second[i]` by `cos[i]`, `sin[i]`), no fused ops.
    fn rope_half(first: &mut [f32], second: &mut [f32], cos: &[f32], sin: &[f32]) {
        for i in 0..first.len() {
            let (left, right) = (first[i], second[i]);
            first[i] = left * cos[i] - right * sin[i];
            second[i] = right * cos[i] + left * sin[i];
        }
    }

    /// Interleaved rotation (`head[2i]`, `head[2i + 1]` by `cos[i]`, `sin[i]`), no fused ops.
    fn rope_interleaved(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        for (i, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (left, right) = (pair[0], pair[1]);
            pair[0] = left * cos[i] - right * sin[i];
            pair[1] = right * cos[i] + left * sin[i];
        }
    }

    /// `out[i] += input[i] * weight[i]` (fused on FMA targets).
    fn mul_add_f32(out: &mut [f32], input: &[f32], weight: &[f32]) {
        for ((slot, &value), &factor) in out.iter_mut().zip(input).zip(weight) {
            *slot = crate::ops::fma(value, factor, *slot);
        }
    }

    /// Four consecutive interior depthwise output pixels (`4 × channels` contiguous in `out`),
    /// each accumulated in exact tap order.
    fn depthwise_quad(
        kernel: DepthwiseKernel<'_>,
        input: &[f32],
        pixel_stride: usize,
        out: &mut [f32],
    ) {
        let channels = kernel.bias.len();
        for pixel in 0..DOTS {
            let row = &mut out[pixel * channels..(pixel + 1) * channels];
            row.copy_from_slice(kernel.bias);
            for (tap, &offset) in kernel.offsets.iter().enumerate() {
                let start = offset + pixel * pixel_stride;
                let weights = &kernel.taps[tap * channels..(tap + 1) * channels];
                Self::mul_add_f32(row, &input[start..start + channels], weights);
            }
        }
    }

    /// `out[i] = values[i] / (1.0 + exp(-gates[i]))`, bit for bit the scalar's.
    fn glu_f32(values: &[f32], gates: &[f32], out: &mut [f32]) {
        for ((output, &value), &gate) in out.iter_mut().zip(values).zip(gates) {
            *output = value / (1.0 + crate::ops::exp(-gate));
        }
    }

    fn dot_f32(left: &[f32], right: &[f32]) -> f32;

    /// `dot_f32(left, right)` for each of `rights`, each summed in exactly its order.
    fn dot_f32_many<const N: usize>(left: &[f32], rights: [&[f32]; N]) -> [f32; N] {
        rights.map(|right| Self::dot_f32(left, right))
    }

    /// `dot_f32(weights[col], activations[row])` for `ROWS × LANES`, each summed in `dot_f32`'s
    /// order.
    fn dot_f32_tile<const ROWS: usize>(
        weights: [&[f32]; LANES],
        activations: [&[f32]; ROWS],
    ) -> [[f32; LANES]; ROWS] {
        let mut out = [[0.0; LANES]; ROWS];
        for (col, weight) in weights.into_iter().enumerate() {
            let dots = Self::dot_f32_many(weight, activations);
            for (row, dot) in dots.into_iter().enumerate() {
                out[row][col] = dot;
            }
        }
        out
    }

    /// `out[i] += weights[k] · rights[k][i]` for `k` in order, each product added on its own
    /// (no fused multiply-add), as adding the rows one at a time would.
    fn axpy_f32_many(out: &mut [f32], weights: [f32; DOTS], rights: [&[f32]; DOTS]) {
        for (weight, right) in weights.iter().zip(rights) {
            for (output, value) in out.iter_mut().zip(right) {
                *output += weight * value;
            }
        }
    }

    /// `rows[r][i] = decay · rows[r][i] + deltas[r] · key[i]` for the `DOTS` rows, each
    /// element as two multiplies and one add (no fused multiply-add), as updating the rows one
    /// at a time would.
    fn decay_rows(rows: [&mut [f32]; DOTS], decay: f32, deltas: [f32; DOTS], key: &[f32]) {
        for (row, delta) in rows.into_iter().zip(deltas) {
            for (value, key) in row.iter_mut().zip(key) {
                *value = decay * *value + delta * key;
            }
        }
    }
}

/// The dot product of two f32 slices with the target's SIMD.
pub fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    <Active as Backend>::dot_f32(left, right)
}

/// How many dot products `dot_f32_many` takes at once.
pub const DOTS: usize = 4;

/// `dot_f32(left, right)` for each of `rights`, reading `left` once.
pub fn dot_f32_many(left: &[f32], rights: [&[f32]; DOTS]) -> [f32; DOTS] {
    <Active as Backend>::dot_f32_many(left, rights)
}

/// `rows[r][i] = decay · rows[r][i] + deltas[r] · key[i]` for the `DOTS` rows with the target's
/// SIMD, each element as two multiplies and one add.
pub fn decay_rows(rows: [&mut [f32]; DOTS], decay: f32, deltas: [f32; DOTS], key: &[f32]) {
    <Active as Backend>::decay_rows(rows, decay, deltas, key);
}

/// `each(i, dot_f32(left, right(i)))` for `i < count`, `DOTS` dot products at a time, each
/// summed in exactly `dot_f32`'s order.
pub fn dot_f32_each<'rows>(
    left: &[f32],
    count: usize,
    right: impl Fn(usize) -> &'rows [f32],
    each: impl FnMut(usize, f32),
) {
    dot_f32_each_with::<Active, DOTS>(left, count, right, each);
}

/// `dot_f32_each` taking `WIDE` dot products at a time while that many are left, then `DOTS`,
/// then one.
pub(crate) fn dot_f32_each_with<'rows, B: Backend, const WIDE: usize>(
    left: &[f32],
    count: usize,
    right: impl Fn(usize) -> &'rows [f32],
    mut each: impl FnMut(usize, f32),
) {
    let done = dot_f32_groups::<B, WIDE>(left, 0..count, &right, &mut each);
    let done = dot_f32_groups::<B, DOTS>(left, done..count, &right, &mut each);
    for index in done..count {
        each(index, B::dot_f32(left, right(index)));
    }
}

/// `dot_f32_each` over the whole groups of `N` of `range`; returns where they end.
fn dot_f32_groups<'rows, B: Backend, const N: usize>(
    left: &[f32],
    range: Range<usize>,
    right: &impl Fn(usize) -> &'rows [f32],
    each: &mut impl FnMut(usize, f32),
) -> usize {
    let end = range.end - range.len() % N;
    for first in (range.start..end).step_by(N) {
        let rights: [&[f32]; N] = std::array::from_fn(|offset| right(first + offset));
        for (offset, value) in B::dot_f32_many(left, rights).into_iter().enumerate() {
            each(first + offset, value);
        }
    }
    end
}

const ACTIVATION_MAX: f32 = 127.0;

/// `d = absmax / 127` (1 for an all-zero group): an activation group's scale.
pub(crate) fn activation_scale(absmax: f32) -> f32 {
    group_scale(absmax, ACTIVATION_MAX)
}
