#![expect(unsafe_code, reason = "SIMD loads and stores through raw pointers")]

use std::hint::black_box;

use core::arch::wasm32::{
    f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_div, f32x4_extract_lane, f32x4_gt, f32x4_max,
    f32x4_min, f32x4_mul, f32x4_nearest, f32x4_neg, f32x4_splat, f32x4_sub, i8x16_shuffle,
    i16x8_shuffle, i32x4_add, i32x4_extract_lane, i32x4_shl, i32x4_shuffle, i32x4_splat,
    i32x4_trunc_sat_f32x4, u8x16_splat, v128, v128_and, v128_bitselect, v128_load,
    v128_load32_splat, v128_store,
};
#[cfg(target_feature = "relaxed-simd")]
use core::arch::wasm32::{f32x4_relaxed_madd, i32x4_relaxed_dot_i8x16_i7x16_add, u8x16_shr};
#[cfg(not(target_feature = "relaxed-simd"))]
use core::arch::wasm32::{
    i8x16_splat, i8x16_sub, i16x8_add, i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16,
    i32x4_extadd_pairwise_i16x8, u32x4_shr,
};

use super::{Backend, DOTS, DepthwiseKernel, EXP_RUN, LANES};
use crate::ops::{
    ERF_DENOMINATOR, ERF_LIMIT, ERF_NUMERATOR, EXP_MAX, EXP_MIN, EXP_POLYNOMIAL, EXP_TAYLOR,
    GELU_TANH_CUBIC, GELU_TANH_SCALE, HARD_SWISH_SLOPE, QUICK_GELU_SHARPNESS, elu, fma, gelu_erf,
    gelu_tanh, hard_swish, quick_gelu, silu,
};
#[cfg(not(target_feature = "relaxed-simd"))]
use crate::ops::{LN2_HIGH, LN2_LOW};
use crate::quant::BLOCK;

pub(crate) struct Wasm;

/// `1.5 · 2²³`: f32s from `2²³` to `2²⁴` are the integers, so adding it to a value within
/// `±2²²` rounds the value to its nearest integer, ties to even, and leaves that integer in
/// the sum's low bits.
const ROUNDING: f32 = 12_582_912.0;

impl super::Backend for Wasm {
    type Chunk = v128;
    type Weights = v128;
    type Dots = v128;
    #[cfg(target_feature = "relaxed-simd")]
    type Acc = v128;
    #[cfg(not(target_feature = "relaxed-simd"))]
    type Acc = [v128; 2];
    type Sums = v128;
    #[cfg(target_feature = "relaxed-simd")]
    const TILE: usize = 4;
    #[cfg(target_feature = "relaxed-simd")]
    const QUADS: usize = 3;
    #[cfg(not(target_feature = "relaxed-simd"))]
    const TILE: usize = 4;
    #[cfg(not(target_feature = "relaxed-simd"))]
    const QUADS: usize = 2;
    #[cfg(not(target_feature = "relaxed-simd"))]
    const I16_ACC: bool = true;

    #[inline(always)]
    unsafe fn load_word(at: *const u8) -> v128 {
        // SAFETY: the caller guarantees 16 readable bytes; v128.load is unaligned.
        unsafe { v128_load(at.cast()) }
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn prepare_weights<const SIGNED_Q7: bool>(chunk: v128) -> v128 {
        chunk
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn prepare_weights<const SIGNED_Q7: bool>(chunk: v128) -> v128 {
        // Subtracting Q7's zero point (64) keeps `q ∈ [−64, 63]`, so 4 chunks stay within i16.
        if SIGNED_Q7 {
            i8x16_sub(chunk, i8x16_splat(64))
        } else {
            chunk
        }
    }

    #[inline(always)]
    fn splat_u8(byte: u8) -> v128 {
        u8x16_splat(black_box(byte))
    }

    #[inline(always)]
    fn and_chunk(left: v128, right: v128) -> v128 {
        v128_and(left, right)
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn shr_chunk<const BITS: i32>(word: v128) -> v128 {
        u8x16_shr(word, BITS as u32)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn shr_chunk<const BITS: i32>(word: v128) -> v128 {
        // Lane-wise `u8x16_shr` lets LLVM prove bit 7 is zero and rewrite signed `extmul` into
        // `uxtl + sxtl + mla`; shifting 32-bit lanes keeps bit 7 opaque until the `and` mask.
        u32x4_shr(word, BITS as u32)
    }

    #[inline(always)]
    unsafe fn broadcast(at: *const i8) -> v128 {
        // SAFETY: the caller guarantees 4 readable bytes; v128.load32_splat is unaligned.
        unsafe { v128_load32_splat(at.cast()) }
    }

    #[inline(always)]
    unsafe fn load_scales(at: *const f32) -> v128 {
        // SAFETY: the caller guarantees 4 readable f32s; v128.load is unaligned.
        unsafe { v128_load(at.cast()) }
    }

    #[inline(always)]
    fn zero() -> v128 {
        f32x4_splat(0.0)
    }

    #[inline(always)]
    fn absmax(x: &[f32]) -> f32 {
        assert!(x.len() >= 32, "one block");
        // SAFETY: 32 readable f32s (asserted); v128 loads are unaligned.
        let lanes: [v128; 8] =
            unsafe { std::array::from_fn(|i| f32x4_abs(v128_load(x.as_ptr().add(4 * i).cast()))) };
        let first = f32x4_max(lanes[0], lanes[1]);
        let second = f32x4_max(lanes[2], lanes[3]);
        let third = f32x4_max(lanes[4], lanes[5]);
        let fourth = f32x4_max(lanes[6], lanes[7]);
        let max = f32x4_max(f32x4_max(first, second), f32x4_max(third, fourth));
        // Reduced as vectors: `f32::max` skips NaNs, a compare and a select per operand.
        let pairs = f32x4_max(max, i32x4_shuffle::<2, 3, 2, 3>(max, max));
        let all = f32x4_max(pairs, i32x4_shuffle::<1, 1, 1, 1>(pairs, pairs));
        f32x4_extract_lane::<0>(all)
    }

    fn maximum(x: &[f32]) -> f32 {
        // Four maxima in flight: one would wait for itself at every load.
        let (runs, rest) = x.as_chunks::<16>();
        let mut maxima = [f32x4_splat(f32::NEG_INFINITY); 4];
        for run in runs {
            for (max, quad) in maxima.iter_mut().zip(run.as_chunks::<4>().0) {
                // SAFETY: four readable f32s; v128.load is unaligned.
                *max = f32x4_max(*max, unsafe { v128_load(quad.as_ptr().cast()) });
            }
        }
        let [first, second, third, fourth] = maxima;
        let lanes = Self::lanes(f32x4_max(
            f32x4_max(first, second),
            f32x4_max(third, fourth),
        ));
        rest.iter()
            .chain(&lanes)
            .fold(f32::NEG_INFINITY, |max, &value| max.max(value))
    }

    #[inline(always)]
    fn quantize_block(x: &[f32], scale: f32, out: &mut [i8]) -> i32 {
        if scale.abs() >= f32::MIN_POSITIVE {
            Self::quantize_block_inv(x, 1.0 / scale, out)
        } else {
            quantize_block_subnormal(x, scale, out)
        }
    }

    #[inline(always)]
    fn quantize_block_inv(x: &[f32], inv_scale: f32, out: &mut [i8]) -> i32 {
        assert!(
            x.len() >= 32 && out.len() >= 32,
            "one block in, one block out"
        );
        // SAFETY: 32 readable f32s and 32 writable bytes (asserted); v128 loads and stores are
        // unaligned.
        unsafe {
            let rounding = f32x4_splat(ROUNDING);
            let inv = f32x4_splat(inv_scale);
            let levels: [v128; 8] = std::array::from_fn(|i| {
                let lane = v128_load(x.as_ptr().add(4 * i).cast());
                multiply_add(lane, inv, rounding)
            });
            store_and_sum_levels(levels, out)
        }
    }

    #[inline(always)]
    fn add_dots(left: v128, right: v128) -> v128 {
        i32x4_add(left, right)
    }

    #[inline(always)]
    fn seed<const SIGNED_Q7: bool>(correction: i32) -> v128 {
        #[cfg(not(target_feature = "relaxed-simd"))]
        if SIGNED_Q7 {
            return i32x4_splat(0);
        }
        i32x4_splat(correction)
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn dot(dots: v128, activations: v128, weights: v128) -> v128 {
        i32x4_relaxed_dot_i8x16_i7x16_add(activations, weights, dots)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn dot(dots: v128, activations: v128, weights: v128) -> v128 {
        Self::flush_acc(dots, Self::dot_acc(Self::zero_acc(), activations, weights))
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn zero_acc() -> v128 {
        i32x4_splat(0)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn zero_acc() -> [v128; 2] {
        [i32x4_splat(0); 2]
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn dot_acc(acc: v128, activations: v128, weights: v128) -> v128 {
        Self::dot(acc, activations, weights)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn dot_acc(acc: [v128; 2], activations: v128, weights: v128) -> [v128; 2] {
        [
            i16x8_add(acc[0], i16x8_extmul_low_i8x16(activations, weights)),
            i16x8_add(acc[1], i16x8_extmul_high_i8x16(activations, weights)),
        ]
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn flush_acc(dots: v128, acc: v128) -> v128 {
        i32x4_add(dots, acc)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn flush_acc(dots: v128, acc: [v128; 2]) -> v128 {
        let low = i32x4_extadd_pairwise_i16x8(acc[0]);
        let high = i32x4_extadd_pairwise_i16x8(acc[1]);
        let columns = i32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(low, high),
            i32x4_shuffle::<1, 3, 5, 7>(low, high),
        );
        i32x4_add(dots, columns)
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn scale(sums: v128, dots: v128, (column_scales, row_scale): (v128, f32)) -> v128 {
        let scales = f32x4_mul(column_scales, f32x4_splat(row_scale));
        f32x4_relaxed_madd(f32x4_convert_i32x4(dots), scales, sums)
    }

    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn scale(sums: v128, dots: v128, (column_scales, row_scale): (v128, f32)) -> v128 {
        let scales = f32x4_mul(column_scales, f32x4_splat(row_scale));
        f32x4_add(sums, f32x4_mul(f32x4_convert_i32x4(dots), scales))
    }

    #[inline(always)]
    fn lanes(sums: v128) -> [f32; LANES] {
        [
            f32x4_extract_lane::<0>(sums),
            f32x4_extract_lane::<1>(sums),
            f32x4_extract_lane::<2>(sums),
            f32x4_extract_lane::<3>(sums),
        ]
    }

    fn exp_sweep(x: &mut [f32], shift: f32) -> [f32; EXP_RUN] {
        let exponential = Exp::new();
        sweep(x, shift, |lanes| exponential.of(lanes))
    }

    fn exp_sweep_fast(x: &mut [f32], shift: f32) -> [f32; EXP_RUN] {
        let exponential = FastExp::new();
        sweep(x, shift, |lanes| exponential.of(lanes))
    }

    fn gelu_tanh_sweep(x: &mut [f32]) {
        let exponential = Exp::new();
        let scalars = black_box([GELU_TANH_CUBIC, GELU_TANH_SCALE, -2.0]);
        let [cubic, scale, minus_two] = scalars.map(|value| f32x4_splat(value));
        let gelu = |x: v128| {
            let scaled_square = f32x4_mul(f32x4_mul(cubic, x), x);
            let inner = f32x4_mul(scale, multiply_add(scaled_square, x, x));
            let exps = exponential.of(f32x4_mul(minus_two, inner));
            f32x4_div(x, f32x4_add(exponential.one, exps))
        };
        activate(x, gelu, gelu_tanh);
    }

    fn silu_sweep(x: &mut [f32]) {
        let exponential = Exp::new();
        let silu_lanes = |x: v128| {
            let exps = exponential.of(f32x4_neg(x));
            f32x4_div(x, f32x4_add(exponential.one, exps))
        };
        activate(x, silu_lanes, silu);
    }

    fn gelu_erf_sweep(x: &mut [f32]) {
        let [half, one, inv_sqrt2, limit, neg_limit] = black_box([
            0.5,
            1.0,
            std::f32::consts::FRAC_1_SQRT_2,
            ERF_LIMIT,
            -ERF_LIMIT,
        ])
        .map(|value| f32x4_splat(value));
        let numerator = black_box(ERF_NUMERATOR).map(|value| f32x4_splat(value));
        let denominator = black_box(ERF_DENOMINATOR).map(|value| f32x4_splat(value));
        let gelu = |x: v128| {
            let scaled = f32x4_max(f32x4_min(f32x4_mul(x, inv_sqrt2), limit), neg_limit);
            let square = f32x4_mul(scaled, scaled);
            let mut num = numerator[0];
            for &term in &numerator[1..] {
                num = multiply_add(num, square, term);
            }
            let mut den = denominator[0];
            for &term in &denominator[1..] {
                den = multiply_add(den, square, term);
            }
            let erf = f32x4_div(f32x4_mul(scaled, num), den);
            f32x4_mul(f32x4_mul(half, x), f32x4_add(one, erf))
        };
        activate(x, gelu, gelu_erf);
    }

    fn elu_sweep(x: &mut [f32]) {
        let exponential = Exp::new();
        let zero = f32x4_splat(black_box(0.0));
        let elu_lanes = |x: v128| {
            let negative = f32x4_sub(exponential.of(f32x4_min(x, zero)), exponential.one);
            v128_bitselect(x, negative, f32x4_gt(x, zero))
        };
        activate(x, elu_lanes, elu);
    }

    fn hard_swish_sweep(x: &mut [f32]) {
        let [slope, half, zero, one] =
            black_box([HARD_SWISH_SLOPE, 0.5, 0.0, 1.0]).map(|value| f32x4_splat(value));
        let swish = |x: v128| {
            let inner = multiply_add(slope, x, half);
            f32x4_mul(x, f32x4_max(f32x4_min(inner, one), zero))
        };
        activate(x, swish, hard_swish);
    }

    fn quick_gelu_sweep(x: &mut [f32]) {
        let exponential = Exp::new();
        let neg_sharpness = f32x4_splat(black_box(-QUICK_GELU_SHARPNESS));
        let quick = |x: v128| {
            let exps = exponential.of(f32x4_mul(neg_sharpness, x));
            f32x4_div(x, f32x4_add(exponential.one, exps))
        };
        activate(x, quick, quick_gelu);
    }

    fn scale_f32(x: &mut [f32], factor: f32) {
        let factor_vec = f32x4_splat(factor);
        let (runs, tail) = x.as_chunks_mut::<{ 4 * LANES }>();
        for run in runs {
            // SAFETY: 16 f32s of `run`, read then written; v128 loads/stores are unaligned.
            unsafe {
                let ptr = run.as_mut_ptr();
                for offset in 0..4 {
                    let slot = ptr.add(offset * LANES).cast();
                    v128_store(slot, f32x4_mul(v128_load(slot), factor_vec));
                }
            }
        }
        let (quads, rest) = tail.as_chunks_mut::<LANES>();
        for quad in quads {
            // SAFETY: 4 f32s of `quad`, read then written; v128 loads/stores are unaligned.
            unsafe {
                let slot = quad.as_mut_ptr().cast();
                v128_store(slot, f32x4_mul(v128_load(slot), factor_vec));
            }
        }
        for value in rest {
            *value *= factor;
        }
    }

    fn scale_mul_f32(x: &[f32], weight: &[f32], factor: f32, out: &mut [f32]) {
        assert!(x.len() == weight.len() && x.len() == out.len());
        let factor_vec = f32x4_splat(factor);
        let chunks = x.len() / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); v128 loads/stores unaligned.
            unsafe {
                let value = v128_load(x.as_ptr().add(at).cast());
                let scale = v128_load(weight.as_ptr().add(at).cast());
                v128_store(
                    out.as_mut_ptr().add(at).cast(),
                    f32x4_mul(f32x4_mul(value, factor_vec), scale),
                );
            }
        }
        for i in chunks * 4..x.len() {
            out[i] = x[i] * factor * weight[i];
        }
    }

    fn affine_norm_f32(
        x: &[f32],
        (mean, inverse): (f32, f32),
        (weight, bias): (&[f32], &[f32]),
        out: &mut [f32],
    ) {
        assert!(x.len() == weight.len() && x.len() == bias.len() && x.len() == out.len());
        let (mean_vec, inv_vec) = (f32x4_splat(mean), f32x4_splat(inverse));
        let chunks = x.len() / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); v128 loads/stores unaligned.
            unsafe {
                let value = v128_load(x.as_ptr().add(at).cast());
                let scale = v128_load(weight.as_ptr().add(at).cast());
                let shift = v128_load(bias.as_ptr().add(at).cast());
                let centered = f32x4_mul(f32x4_sub(value, mean_vec), inv_vec);
                v128_store(
                    out.as_mut_ptr().add(at).cast(),
                    f32x4_add(f32x4_mul(centered, scale), shift),
                );
            }
        }
        for i in chunks * 4..x.len() {
            out[i] = (x[i] - mean) * inverse * weight[i] + bias[i];
        }
    }

    fn rope_half(first: &mut [f32], second: &mut [f32], cos: &[f32], sin: &[f32]) {
        assert!(
            first.len() == second.len() && first.len() == cos.len() && first.len() == sin.len()
        );
        let chunks = first.len() / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); v128 loads/stores unaligned.
            unsafe {
                let left = v128_load(first.as_ptr().add(at).cast());
                let right = v128_load(second.as_ptr().add(at).cast());
                let cos_vec = v128_load(cos.as_ptr().add(at).cast());
                let sin_vec = v128_load(sin.as_ptr().add(at).cast());
                let out_first = f32x4_sub(f32x4_mul(left, cos_vec), f32x4_mul(right, sin_vec));
                let out_second = f32x4_add(f32x4_mul(right, cos_vec), f32x4_mul(left, sin_vec));
                v128_store(first.as_mut_ptr().add(at).cast(), out_first);
                v128_store(second.as_mut_ptr().add(at).cast(), out_second);
            }
        }
        for i in chunks * 4..first.len() {
            let (left, right) = (first[i], second[i]);
            first[i] = left * cos[i] - right * sin[i];
            second[i] = right * cos[i] + left * sin[i];
        }
    }

    fn rope_interleaved(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let pairs = cos.len();
        assert!(head.len() >= pairs * 2 && sin.len() == pairs);
        let chunks = pairs / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ pairs and (at + 4)·2 ≤ head.len() (asserted).
            unsafe {
                let low = v128_load(head.as_ptr().add(at * 2).cast());
                let high = v128_load(head.as_ptr().add(at * 2 + 4).cast());
                let left = i32x4_shuffle::<0, 2, 4, 6>(low, high);
                let right = i32x4_shuffle::<1, 3, 5, 7>(low, high);
                let cos_vec = v128_load(cos.as_ptr().add(at).cast());
                let sin_vec = v128_load(sin.as_ptr().add(at).cast());
                let rot_x = f32x4_sub(f32x4_mul(left, cos_vec), f32x4_mul(right, sin_vec));
                let rot_y = f32x4_add(f32x4_mul(right, cos_vec), f32x4_mul(left, sin_vec));
                v128_store(
                    head.as_mut_ptr().add(at * 2).cast(),
                    i32x4_shuffle::<0, 4, 1, 5>(rot_x, rot_y),
                );
                v128_store(
                    head.as_mut_ptr().add(at * 2 + 4).cast(),
                    i32x4_shuffle::<2, 6, 3, 7>(rot_x, rot_y),
                );
            }
        }
        for i in chunks * 4..pairs {
            let (left, right) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = left * cos[i] - right * sin[i];
            head[2 * i + 1] = right * cos[i] + left * sin[i];
        }
    }

    fn mul_add_f32(out: &mut [f32], input: &[f32], weight: &[f32]) {
        let len = out.len();
        assert!(input.len() >= len && weight.len() >= len);
        let mut at = 0;
        while at + 16 <= len {
            // SAFETY: at + 16 ≤ len for every slice (asserted); v128 loads/stores are unaligned.
            unsafe {
                for offset in [0, 4, 8, 12] {
                    let dst = out.as_mut_ptr().add(at + offset).cast();
                    let value = v128_load(input.as_ptr().add(at + offset).cast());
                    let factor = v128_load(weight.as_ptr().add(at + offset).cast());
                    v128_store(dst, multiply_add(value, factor, v128_load(dst)));
                }
            }
            at += 16;
        }
        while at + 4 <= len {
            // SAFETY: at + 4 ≤ len for every slice (asserted); v128 loads/stores are unaligned.
            unsafe {
                let dst = out.as_mut_ptr().add(at).cast();
                let value = v128_load(input.as_ptr().add(at).cast());
                let factor = v128_load(weight.as_ptr().add(at).cast());
                v128_store(dst, multiply_add(value, factor, v128_load(dst)));
            }
            at += 4;
        }
        for i in at..len {
            out[i] = fma(input[i], weight[i], out[i]);
        }
    }

    fn depthwise_quad(
        kernel: DepthwiseKernel<'_>,
        input: &[f32],
        pixel_stride: usize,
        out: &mut [f32],
    ) {
        let channels = kernel.bias.len();
        let max_offset = kernel.offsets.iter().copied().fold(0, usize::max);
        assert!(
            out.len() >= DOTS * channels
                && kernel.taps.len() >= kernel.offsets.len() * channels
                && input.len() >= max_offset + (DOTS - 1) * pixel_stride + channels,
            "depthwise quad bounds"
        );
        let mut channel = 0;
        while channel + 12 <= channels {
            // SAFETY: bounds checked above for `channel + 12 <= channels` and every tap/pixel.
            unsafe { depthwise_quad_step::<3>(&kernel, input, pixel_stride, channel, out) };
            channel += 12;
        }
        while channel + 8 <= channels {
            // SAFETY: bounds checked above for `channel + 8 <= channels` and every tap/pixel.
            unsafe { depthwise_quad_step::<2>(&kernel, input, pixel_stride, channel, out) };
            channel += 8;
        }
        while channel + 4 <= channels {
            // SAFETY: bounds checked above for `channel + 4 <= channels` and every tap/pixel.
            unsafe { depthwise_quad_step::<1>(&kernel, input, pixel_stride, channel, out) };
            channel += 4;
        }
        for channel in channel..channels {
            for pixel in 0..DOTS {
                let mut sum = kernel.bias[channel];
                for (tap, &offset) in kernel.offsets.iter().enumerate() {
                    let value = input[offset + pixel * pixel_stride + channel];
                    let weight = kernel.taps[tap * channels + channel];
                    sum = fma(value, weight, sum);
                }
                out[pixel * channels + channel] = sum;
            }
        }
    }

    fn glu_f32(values: &[f32], gates: &[f32], out: &mut [f32]) {
        let len = out.len();
        assert!(
            values.len() == len && gates.len() == len,
            "glu slices of equal length"
        );
        let exp = Exp::new();
        let mut at = 0;
        while at + 16 <= len {
            // SAFETY: at + 16 ≤ len for every slice (asserted equal); v128 loads/stores unaligned.
            unsafe {
                let results: [v128; 4] = std::array::from_fn(|quad| {
                    let offset = at + quad * 4;
                    let value = v128_load(values.as_ptr().add(offset).cast());
                    let gate = v128_load(gates.as_ptr().add(offset).cast());
                    f32x4_div(value, f32x4_add(exp.one, exp.of(f32x4_neg(gate))))
                });
                for (quad, result) in results.into_iter().enumerate() {
                    v128_store(out.as_mut_ptr().add(at + quad * 4).cast(), result);
                }
            }
            at += 16;
        }
        while at + 4 <= len {
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); v128 loads/stores unaligned.
            unsafe {
                let value = v128_load(values.as_ptr().add(at).cast());
                let gate = v128_load(gates.as_ptr().add(at).cast());
                let denom = f32x4_add(exp.one, exp.of(f32x4_neg(gate)));
                v128_store(out.as_mut_ptr().add(at).cast(), f32x4_div(value, denom));
            }
            at += 4;
        }
        for i in at..len {
            out[i] = values[i] / (1.0 + crate::ops::exp(-gates[i]));
        }
    }

    fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len(), "dot product of equal lengths");
        let mut sums = f32x4_splat(0.0);
        let chunks = left.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for both slices (asserted equal); v128.load is unaligned.
            let (x, y) = unsafe {
                (
                    v128_load(left.as_ptr().add(i * 4).cast()),
                    v128_load(right.as_ptr().add(i * 4).cast()),
                )
            };
            sums = multiply_add(x, y, sums);
        }
        let tail = left[chunks * 4..].iter().zip(&right[chunks * 4..]);
        horizontal(sums) + tail.map(|(x, y)| x * y).sum::<f32>()
    }

    fn axpy_f32_many(out: &mut [f32], weights: [f32; DOTS], rights: [&[f32]; DOTS]) {
        assert!(
            rights.iter().all(|right| right.len() == out.len()),
            "rows of the output's length"
        );
        let splats = weights.map(|weight| f32x4_splat(weight));
        let chunks = out.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); v128 loads and stores are
            // unaligned.
            unsafe {
                let at = out.as_mut_ptr().add(i * 4).cast();
                let mut sum = v128_load(at);
                for (weight, right) in splats.iter().zip(rights) {
                    let value = v128_load(right.as_ptr().add(i * 4).cast());
                    sum = f32x4_add(sum, f32x4_mul(*weight, value));
                }
                v128_store(at, sum);
            }
        }
        for i in chunks * 4..out.len() {
            for (weight, right) in weights.iter().zip(rights) {
                out[i] += weight * right[i];
            }
        }
    }

    fn decay_rows(mut rows: [&mut [f32]; DOTS], decay: f32, deltas: [f32; DOTS], key: &[f32]) {
        assert!(
            rows.iter().all(|row| row.len() == key.len()),
            "rows of the key's length"
        );
        let decay_lanes = f32x4_splat(decay);
        let delta_lanes = deltas.map(|delta| f32x4_splat(delta));
        let chunks = key.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); v128 loads and stores are
            // unaligned.
            unsafe {
                let keys = v128_load(key.as_ptr().add(i * 4).cast());
                for (row, delta) in rows.iter_mut().zip(delta_lanes) {
                    let at = row.as_mut_ptr().add(i * 4).cast();
                    let decayed = f32x4_mul(decay_lanes, v128_load(at));
                    v128_store(at, f32x4_add(decayed, f32x4_mul(delta, keys)));
                }
            }
        }
        for (row, delta) in rows.into_iter().zip(deltas) {
            for (value, key) in row[chunks * 4..].iter_mut().zip(&key[chunks * 4..]) {
                *value = decay * *value + delta * key;
            }
        }
    }

    fn dot_f32_many<const N: usize>(left: &[f32], rights: [&[f32]; N]) -> [f32; N] {
        assert!(
            rights.iter().all(|right| right.len() == left.len()),
            "dot products of equal lengths"
        );
        let mut sums = [f32x4_splat(0.0); N];
        let chunks = left.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); v128.load is unaligned.
            let x = unsafe { v128_load(left.as_ptr().add(i * 4).cast()) };
            for (sum, right) in sums.iter_mut().zip(rights) {
                // SAFETY: as above.
                let y = unsafe { v128_load(right.as_ptr().add(i * 4).cast()) };
                *sum = multiply_add(x, y, *sum);
            }
        }
        let mut out = [0.0; N];
        for ((value, sum), right) in out.iter_mut().zip(sums).zip(rights) {
            let tail = left[chunks * 4..].iter().zip(&right[chunks * 4..]);
            *value = horizontal(sum) + tail.map(|(x, y)| x * y).sum::<f32>();
        }
        out
    }

    fn dot_f32_tile<const ROWS: usize>(
        weights: [&[f32]; LANES],
        activations: [&[f32]; ROWS],
    ) -> [[f32; LANES]; ROWS] {
        let width = weights[0].len();
        assert!(
            weights.iter().all(|row| row.len() == width)
                && activations.iter().all(|row| row.len() == width),
            "dot products of equal lengths"
        );
        let mut sums = [[f32x4_splat(0.0); LANES]; ROWS];
        let chunks = width / 4;
        for chunk in 0..chunks {
            // SAFETY: chunk·4 + 4 ≤ width for every slice (asserted equal); v128.load is unaligned.
            let weight_lanes: [v128; LANES] = std::array::from_fn(|col| unsafe {
                v128_load(weights[col].as_ptr().add(chunk * 4).cast())
            });
            for (row_sums, row) in sums.iter_mut().zip(activations) {
                // SAFETY: as above.
                let act = unsafe { v128_load(row.as_ptr().add(chunk * 4).cast()) };
                for (sum, &weight) in row_sums.iter_mut().zip(&weight_lanes) {
                    *sum = multiply_add(weight, act, *sum);
                }
            }
        }
        let mut out = [[0.0; LANES]; ROWS];
        for ((out_row, row_sums), row) in out.iter_mut().zip(sums).zip(activations) {
            let act_tail = &row[chunks * 4..];
            for ((slot, sum), weight) in out_row.iter_mut().zip(row_sums).zip(weights) {
                let tail = weight[chunks * 4..].iter().zip(act_tail);
                *slot = horizontal(sum) + tail.map(|(x, y)| x * y).sum::<f32>();
            }
        }
        out
    }
}

#[inline(always)]
fn horizontal(sums: v128) -> f32 {
    f32x4_extract_lane::<0>(sums)
        + f32x4_extract_lane::<1>(sums)
        + f32x4_extract_lane::<2>(sums)
        + f32x4_extract_lane::<3>(sums)
}

/// # Safety
/// Caller asserted `out.len() >= 32`.
#[inline(always)]
unsafe fn store_and_sum_levels(levels: [v128; 8], out: &mut [i8]) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe {
        let narrow = |quarter: &[v128]| {
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(quarter[0], quarter[1]),
                i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(quarter[2], quarter[3]),
            )
        };
        v128_store(out.as_mut_ptr().cast(), narrow(&levels[..4]));
        v128_store(out.as_mut_ptr().add(16).cast(), narrow(&levels[4..]));
        let sum_01 = i32x4_add(levels[0], levels[1]);
        let sum_23 = i32x4_add(levels[2], levels[3]);
        let sum_45 = i32x4_add(levels[4], levels[5]);
        let sum_67 = i32x4_add(levels[6], levels[7]);
        let sums = i32x4_add(i32x4_add(sum_01, sum_23), i32x4_add(sum_45, sum_67));
        let bits = i32x4_extract_lane::<0>(sums)
            .wrapping_add(i32x4_extract_lane::<1>(sums))
            .wrapping_add(i32x4_extract_lane::<2>(sums))
            .wrapping_add(i32x4_extract_lane::<3>(sums));
        bits.wrapping_sub((ROUNDING.to_bits() as i32).wrapping_mul(BLOCK as i32))
    }
}

#[cold]
#[inline(never)]
fn quantize_block_subnormal(x: &[f32], scale: f32, out: &mut [i8]) -> i32 {
    assert!(
        x.len() >= 32 && out.len() >= 32,
        "one block in, one block out"
    );
    // SAFETY: 32 readable f32s and 32 writable bytes (asserted); v128 loads and stores are
    // unaligned.
    unsafe {
        let scale_vec = f32x4_splat(scale);
        let rounding = f32x4_splat(ROUNDING);
        let levels: [v128; 8] = std::array::from_fn(|i| {
            let lane = v128_load(x.as_ptr().add(4 * i).cast());
            f32x4_add(f32x4_div(lane, scale_vec), rounding)
        });
        store_and_sum_levels(levels, out)
    }
}

fn sweep(x: &mut [f32], shift: f32, exponential: impl Fn(v128) -> v128) -> [f32; EXP_RUN] {
    let shift = f32x4_splat(shift);
    let mut sums = [f32x4_splat(0.0); EXP_RUN / 4];
    let (pairs, tail) = x.as_chunks_mut::<{ 2 * EXP_RUN }>();
    for pair in pairs {
        let [a_low, a_high, b_low, b_high] = exp_quads(pair, shift, &exponential);
        sums[0] = f32x4_add(sums[0], a_low);
        sums[1] = f32x4_add(sums[1], a_high);
        sums[0] = f32x4_add(sums[0], b_low);
        sums[1] = f32x4_add(sums[1], b_high);
    }
    if let Some(run) = tail.first_chunk_mut::<EXP_RUN>() {
        let [low, high] = exp_quads(run, shift, &exponential);
        sums[0] = f32x4_add(sums[0], low);
        sums[1] = f32x4_add(sums[1], high);
    }
    let [low, high] = sums.map(Wasm::lanes);
    [
        low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3],
    ]
}

fn exp_quads<const QUADS: usize>(
    x: &mut [f32],
    shift: v128,
    exponential: impl Fn(v128) -> v128,
) -> [v128; QUADS] {
    let quads = x.as_chunks_mut::<4>().0;
    std::array::from_fn(|index| {
        let quad = &mut quads[index];
        // SAFETY: the four f32s of `quad`, read then written; v128 loads and stores are
        // unaligned.
        unsafe {
            let exps = exponential(f32x4_sub(v128_load(quad.as_ptr().cast()), shift));
            v128_store(quad.as_mut_ptr().cast(), exps);
            exps
        }
    })
}

/// `x[i] = scalar(x[i])`, sixteen then four at a time through `lanes`, which is `scalar` on
/// every lane.
fn activate(x: &mut [f32], lanes: impl Fn(v128) -> v128, scalar: fn(f32) -> f32) {
    let (runs, tail) = x.as_chunks_mut::<{ 4 * LANES }>();
    for run in runs {
        // SAFETY: 16 f32s of `run`, read then written; v128 loads and stores are unaligned.
        unsafe {
            let ptr = run.as_mut_ptr();
            let results: [v128; 4] =
                std::array::from_fn(|quad| lanes(v128_load(ptr.add(quad * LANES).cast())));
            for (quad, result) in results.into_iter().enumerate() {
                v128_store(ptr.add(quad * LANES).cast(), result);
            }
        }
    }
    let (quads, rest) = tail.as_chunks_mut::<LANES>();
    for quad in quads {
        // SAFETY: the four f32s of `quad`, read then written; v128 loads and stores are
        // unaligned.
        unsafe {
            let ptr = quad.as_mut_ptr();
            v128_store(ptr.cast(), lanes(v128_load(ptr.cast())));
        }
    }
    for value in rest {
        *value = scalar(*value);
    }
}

/// Accumulates `VECS · 4` channels from `channel` across all taps for 4 consecutive pixels in
/// registers, loading each tap's weights once.
///
/// # Safety
/// Caller asserted `channel + VECS * 4 <= channels` and slice bounds for every tap and pixel.
#[inline(always)]
unsafe fn depthwise_quad_step<const VECS: usize>(
    kernel: &DepthwiseKernel<'_>,
    input: &[f32],
    pixel_stride: usize,
    channel: usize,
    out: &mut [f32],
) {
    let channels = kernel.bias.len();
    // SAFETY: bounds guaranteed by caller.
    unsafe {
        let bias: [v128; VECS] = std::array::from_fn(|vec| {
            v128_load(kernel.bias.as_ptr().add(channel + vec * 4).cast())
        });
        let mut acc = [bias; DOTS];
        for (tap, &offset) in kernel.offsets.iter().enumerate() {
            let weight_base = kernel.taps.as_ptr().add(tap * channels + channel);
            let weights: [v128; VECS] =
                std::array::from_fn(|vec| v128_load(weight_base.add(vec * 4).cast()));
            for (pixel, row_acc) in acc.iter_mut().enumerate() {
                let src_base = input.as_ptr().add(offset + pixel * pixel_stride + channel);
                for (vec, (slot, &weight)) in row_acc.iter_mut().zip(&weights).enumerate() {
                    let value = v128_load(src_base.add(vec * 4).cast());
                    *slot = multiply_add(value, weight, *slot);
                }
            }
        }
        for (pixel, row_acc) in acc.into_iter().enumerate() {
            let dst_base = out.as_mut_ptr().add(pixel * channels + channel);
            for (vec, values) in row_acc.into_iter().enumerate() {
                v128_store(dst_base.add(vec * 4).cast(), values);
            }
        }
    }
}

/// `ops::exp`'s constants on four lanes, as values the compiler cannot see: V8 keeps a value
/// in a register across a loop, and builds a constant again where it is used.
struct Exp {
    max: v128,
    min: v128,
    log2_e: v128,
    #[cfg(target_feature = "relaxed-simd")]
    minus_ln_2: v128,
    #[cfg(not(target_feature = "relaxed-simd"))]
    ln2_high: v128,
    #[cfg(not(target_feature = "relaxed-simd"))]
    ln2_low: v128,
    polynomial: [v128; EXP_POLYNOMIAL.len()],
    one: v128,
}

impl Exp {
    fn new() -> Self {
        #[cfg(target_feature = "relaxed-simd")]
        let [max, min, log2_e, minus_ln_2, one] = black_box([
            EXP_MAX,
            EXP_MIN,
            std::f32::consts::LOG2_E,
            -std::f32::consts::LN_2,
            1.0,
        ])
        .map(|value| f32x4_splat(value));
        #[cfg(not(target_feature = "relaxed-simd"))]
        let [max, min, log2_e, ln2_high, ln2_low, one] = black_box([
            EXP_MAX,
            EXP_MIN,
            std::f32::consts::LOG2_E,
            LN2_HIGH,
            LN2_LOW,
            1.0,
        ])
        .map(|value| f32x4_splat(value));
        Self {
            max,
            min,
            log2_e,
            #[cfg(target_feature = "relaxed-simd")]
            minus_ln_2,
            #[cfg(not(target_feature = "relaxed-simd"))]
            ln2_high,
            #[cfg(not(target_feature = "relaxed-simd"))]
            ln2_low,
            polynomial: black_box(EXP_POLYNOMIAL).map(|value| f32x4_splat(value)),
            one,
        }
    }

    /// `ops::exp` of each lane: its operations in its order, the last product as the
    /// addition of the exponents.
    #[inline(always)]
    fn of(&self, x: v128) -> v128 {
        let x = f32x4_max(f32x4_min(x, self.max), self.min);
        let exponent = f32x4_nearest(f32x4_mul(x, self.log2_e));
        #[cfg(target_feature = "relaxed-simd")]
        let remainder = multiply_add(exponent, self.minus_ln_2, x);
        #[cfg(not(target_feature = "relaxed-simd"))]
        let remainder = {
            let reduced = f32x4_sub(x, f32x4_mul(exponent, self.ln2_high));
            f32x4_sub(reduced, f32x4_mul(exponent, self.ln2_low))
        };
        let mut poly = self.polynomial[0];
        for &coefficient in &self.polynomial[1..] {
            poly = multiply_add(poly, remainder, coefficient);
        }
        poly = multiply_add(poly, remainder, self.one);
        poly = multiply_add(poly, remainder, self.one);
        times_power_of_two(poly, exponent)
    }
}

/// `ops::exp_fast`'s constants on four lanes, as values the compiler cannot see: V8 keeps a
/// value in a register across a loop, and builds a constant again where it is used (seven
/// times an iteration of the sweep).
struct FastExp {
    min: v128,
    log2_e: v128,
    minus_ln_2: v128,
    taylor: [v128; EXP_TAYLOR.len()],
}

impl FastExp {
    fn new() -> Self {
        let [min, log2_e, minus_ln_2] =
            black_box([EXP_MIN, std::f32::consts::LOG2_E, -std::f32::consts::LN_2])
                .map(|value| f32x4_splat(value));
        Self {
            min,
            log2_e,
            minus_ln_2,
            taylor: black_box(EXP_TAYLOR).map(|value| f32x4_splat(value)),
        }
    }

    /// `ops::exp_fast` of each lane, operation for operation.
    #[inline(always)]
    fn of(&self, x: v128) -> v128 {
        let x = f32x4_max(x, self.min);
        let exponent = f32x4_nearest(f32x4_mul(x, self.log2_e));
        let remainder = multiply_add(exponent, self.minus_ln_2, x);
        let mut poly = self.taylor[0];
        for &coefficient in &self.taylor[1..] {
            poly = multiply_add(poly, remainder, coefficient);
        }
        times_power_of_two(poly, exponent)
    }
}

#[cfg(target_feature = "relaxed-simd")]
#[inline(always)]
fn multiply_add(left: v128, right: v128, addend: v128) -> v128 {
    f32x4_relaxed_madd(left, right, addend)
}

#[cfg(not(target_feature = "relaxed-simd"))]
#[inline(always)]
fn multiply_add(left: v128, right: v128, addend: v128) -> v128 {
    f32x4_add(f32x4_mul(left, right), addend)
}

/// `value · 2^exponent` (the lanes of `exponent` integral) as the addition of `exponent` to
/// `value`'s own: the product's bits where both are normal, as the exponentials' clamps keep
/// them (`e⁻⁸⁷` is above the smallest normal f32 and `e⁸⁸` below the largest).
#[inline(always)]
fn times_power_of_two(value: v128, exponent: v128) -> v128 {
    i32x4_add(value, i32x4_shl(i32x4_trunc_sat_f32x4(exponent), 23))
}
