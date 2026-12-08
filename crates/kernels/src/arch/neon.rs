#![expect(unsafe_code, reason = "NEON intrinsics and loads through raw pointers")]

use std::arch::aarch64::{
    float32x4_t, float32x4x2_t, int8x16_t, int32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vaddvq_f32,
    vaddvq_s32, vandq_s8, vbslq_f32, vcgtq_f32, vcvtq_f32_s32, vcvtq_s32_f32, vdivq_f32, vdotq_s32,
    vdupq_n_f32, vdupq_n_s8, vdupq_n_s32, vfmaq_f32, vfmsq_f32, vgetq_lane_f32, vld1q_dup_s32,
    vld1q_f32, vld1q_s8, vld2q_f32, vmaxq_f32, vmaxvq_f32, vminq_f32, vmulq_f32, vmulq_n_f32,
    vnegq_f32, vreinterpretq_f32_s32, vreinterpretq_s8_s32, vreinterpretq_s8_u8,
    vreinterpretq_s32_f32, vreinterpretq_u8_s8, vreinterpretq_u8_u16, vreinterpretq_u16_f32,
    vrndnq_f32, vshlq_n_s32, vshrq_n_u8, vst1q_f32, vst1q_s8, vst2q_f32, vsubq_f32, vuzp1q_u8,
    vuzp1q_u16,
};

use super::{Backend, DOTS, DepthwiseKernel, EXP_RUN, LANES};
use crate::ops::{
    ERF_DENOMINATOR, ERF_LIMIT, ERF_NUMERATOR, EXP_MAX, EXP_MIN, EXP_POLYNOMIAL, EXP_TAYLOR,
    GELU_TANH_CUBIC, GELU_TANH_SCALE, HARD_SWISH_SLOPE, QUICK_GELU_SHARPNESS, elu, fma, gelu_erf,
    gelu_tanh, hard_swish, quick_gelu, silu,
};
use crate::quant::BLOCK;

pub(crate) struct Neon;

/// `1.5 · 2²³`: adding it to a value within `±2²²` rounds ties-even to the nearest integer in
/// the sum's low bits.
const ROUNDING: f32 = 12_582_912.0;

impl super::Backend for Neon {
    type Chunk = int8x16_t;
    type Weights = int8x16_t;
    type Dots = int32x4_t;
    type Acc = int32x4_t;
    type Sums = float32x4_t;
    const TILE: usize = 4;
    const SME: bool = true;

    #[inline(always)]
    unsafe fn load_word(at: *const u8) -> int8x16_t {
        // SAFETY: the caller guarantees 16 readable bytes; NEON loads are unaligned.
        unsafe { vld1q_s8(at.cast()) }
    }

    #[inline(always)]
    fn prepare_weights<const SIGNED_Q7: bool>(chunk: int8x16_t) -> int8x16_t {
        chunk
    }

    #[inline(always)]
    fn splat_u8(byte: u8) -> int8x16_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vdupq_n_s8(byte as i8) }
    }

    #[inline(always)]
    fn and_chunk(left: int8x16_t, right: int8x16_t) -> int8x16_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vandq_s8(left, right) }
    }

    #[inline(always)]
    fn shr_chunk<const BITS: i32>(word: int8x16_t) -> int8x16_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vreinterpretq_s8_u8(vshrq_n_u8::<BITS>(vreinterpretq_u8_s8(word))) }
    }

    #[inline(always)]
    unsafe fn broadcast(at: *const i8) -> int8x16_t {
        // SAFETY: the caller guarantees 4 readable bytes; NEON loads are unaligned.
        unsafe { vreinterpretq_s8_s32(vld1q_dup_s32(at.cast())) }
    }

    #[inline(always)]
    unsafe fn load_scales(at: *const f32) -> float32x4_t {
        // SAFETY: the caller guarantees 4 readable f32s; NEON loads are unaligned.
        unsafe { vld1q_f32(at) }
    }

    #[inline(always)]
    fn zero() -> float32x4_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vdupq_n_f32(0.0) }
    }

    #[inline(always)]
    fn absmax(x: &[f32]) -> f32 {
        assert!(x.len() >= 32, "one block");
        // SAFETY: 32 readable f32s (asserted); NEON loads are unaligned.
        unsafe {
            let lanes: [float32x4_t; 8] =
                std::array::from_fn(|i| vabsq_f32(vld1q_f32(x.as_ptr().add(4 * i))));
            let first = vmaxq_f32(lanes[0], lanes[1]);
            let second = vmaxq_f32(lanes[2], lanes[3]);
            let third = vmaxq_f32(lanes[4], lanes[5]);
            let fourth = vmaxq_f32(lanes[6], lanes[7]);
            vmaxvq_f32(vmaxq_f32(
                vmaxq_f32(first, second),
                vmaxq_f32(third, fourth),
            ))
        }
    }

    fn maximum(x: &[f32]) -> f32 {
        let (runs, rest) = x.as_chunks::<16>();
        // SAFETY: 16 readable f32s per run; NEON loads are unaligned.
        let head = unsafe {
            let mut maxima = [vdupq_n_f32(f32::NEG_INFINITY); 4];
            for run in runs {
                for (max, quad) in maxima.iter_mut().zip(run.as_chunks::<4>().0) {
                    *max = vmaxq_f32(*max, vld1q_f32(quad.as_ptr()));
                }
            }
            let [first, second, third, fourth] = maxima;
            vmaxvq_f32(vmaxq_f32(
                vmaxq_f32(first, second),
                vmaxq_f32(third, fourth),
            ))
        };
        rest.iter().fold(head, |max, &value| max.max(value))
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
        // SAFETY: 32 readable f32s and 32 writable bytes (asserted); NEON loads and stores are
        // unaligned.
        unsafe {
            let rounding = vdupq_n_f32(ROUNDING);
            let inv_vec = vdupq_n_f32(inv_scale);
            let levels: [float32x4_t; 8] = std::array::from_fn(|i| {
                let lane = vld1q_f32(x.as_ptr().add(4 * i));
                vfmaq_f32(rounding, lane, inv_vec)
            });
            store_and_sum_levels(levels, out)
        }
    }

    #[inline(always)]
    fn add_dots(left: int32x4_t, right: int32x4_t) -> int32x4_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vaddq_s32(left, right) }
    }

    #[inline(always)]
    fn seed<const SIGNED_Q7: bool>(correction: i32) -> int32x4_t {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        unsafe { vdupq_n_s32(correction) }
    }

    #[inline(always)]
    fn dot(dots: int32x4_t, activations: int8x16_t, weights: int8x16_t) -> int32x4_t {
        // SAFETY: `dotprod` is enabled for this module (cfg); no memory is accessed.
        unsafe { vdotq_s32(dots, activations, weights) }
    }

    #[inline(always)]
    fn zero_acc() -> int32x4_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vdupq_n_s32(0) }
    }

    #[inline(always)]
    fn dot_acc(acc: int32x4_t, activations: int8x16_t, weights: int8x16_t) -> int32x4_t {
        Self::dot(acc, activations, weights)
    }

    #[inline(always)]
    fn flush_acc(dots: int32x4_t, acc: int32x4_t) -> int32x4_t {
        // SAFETY: NEON is always available on aarch64.
        unsafe { vaddq_s32(dots, acc) }
    }

    #[inline(always)]
    fn scale(
        sums: float32x4_t,
        dots: int32x4_t,
        (column_scales, row_scale): (float32x4_t, f32),
    ) -> float32x4_t {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        unsafe {
            vfmaq_f32(
                sums,
                vcvtq_f32_s32(dots),
                vmulq_n_f32(column_scales, row_scale),
            )
        }
    }

    #[inline(always)]
    fn lanes(sums: float32x4_t) -> [f32; LANES] {
        // SAFETY: NEON is always available on aarch64.
        unsafe {
            [
                vgetq_lane_f32::<0>(sums),
                vgetq_lane_f32::<1>(sums),
                vgetq_lane_f32::<2>(sums),
                vgetq_lane_f32::<3>(sums),
            ]
        }
    }

    fn exp_sweep(x: &mut [f32], shift: f32) -> [f32; EXP_RUN] {
        // SAFETY: NEON is always available on aarch64; `exp` accesses no memory.
        sweep(x, shift, |lanes| unsafe { exp(lanes) })
    }

    fn exp_sweep_fast(x: &mut [f32], shift: f32) -> [f32; EXP_RUN] {
        // SAFETY: NEON is always available on aarch64; `exp_fast` accesses no memory.
        sweep(x, shift, |lanes| unsafe { exp_fast(lanes) })
    }

    fn gelu_tanh_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let scaled_square = vmulq_f32(vmulq_n_f32(x, GELU_TANH_CUBIC), x);
            let inner = vmulq_n_f32(vfmaq_f32(x, scaled_square, x), GELU_TANH_SCALE);
            let exps = exp(vmulq_n_f32(inner, -2.0));
            vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), exps))
        };
        activate(x, lanes, gelu_tanh);
    }

    fn silu_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let exps = exp(vnegq_f32(x));
            vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), exps))
        };
        activate(x, lanes, silu);
    }

    fn gelu_erf_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let scaled = vmaxq_f32(
                vminq_f32(
                    vmulq_n_f32(x, std::f32::consts::FRAC_1_SQRT_2),
                    vdupq_n_f32(ERF_LIMIT),
                ),
                vdupq_n_f32(-ERF_LIMIT),
            );
            let square = vmulq_f32(scaled, scaled);
            let mut num = vdupq_n_f32(ERF_NUMERATOR[0]);
            for &term in &ERF_NUMERATOR[1..] {
                num = vfmaq_f32(vdupq_n_f32(term), num, square);
            }
            let mut den = vdupq_n_f32(ERF_DENOMINATOR[0]);
            for &term in &ERF_DENOMINATOR[1..] {
                den = vfmaq_f32(vdupq_n_f32(term), den, square);
            }
            let erf = vdivq_f32(vmulq_f32(scaled, num), den);
            vmulq_f32(vmulq_n_f32(x, 0.5), vaddq_f32(vdupq_n_f32(1.0), erf))
        };
        activate(x, lanes, gelu_erf);
    }

    fn elu_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let zero = vdupq_n_f32(0.0);
            let negative = vsubq_f32(exp(vminq_f32(x, zero)), vdupq_n_f32(1.0));
            vbslq_f32(vcgtq_f32(x, zero), x, negative)
        };
        activate(x, lanes, elu);
    }

    fn hard_swish_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let inner = vfmaq_f32(vdupq_n_f32(0.5), x, vdupq_n_f32(HARD_SWISH_SLOPE));
            let clamped = vmaxq_f32(vminq_f32(inner, vdupq_n_f32(1.0)), vdupq_n_f32(0.0));
            vmulq_f32(x, clamped)
        };
        activate(x, lanes, hard_swish);
    }

    fn quick_gelu_sweep(x: &mut [f32]) {
        // SAFETY: NEON is always available on aarch64; no memory is accessed.
        let lanes = |x: float32x4_t| unsafe {
            let exps = exp(vmulq_n_f32(x, -QUICK_GELU_SHARPNESS));
            vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), exps))
        };
        activate(x, lanes, quick_gelu);
    }

    fn scale_f32(x: &mut [f32], factor: f32) {
        let (runs, tail) = x.as_chunks_mut::<{ 4 * LANES }>();
        for run in runs {
            // SAFETY: 16 f32s of `run`, read then written; NEON loads/stores are unaligned.
            unsafe {
                let ptr = run.as_mut_ptr();
                for offset in 0..4 {
                    let slot = ptr.add(offset * LANES);
                    vst1q_f32(slot, vmulq_n_f32(vld1q_f32(slot), factor));
                }
            }
        }
        let (quads, rest) = tail.as_chunks_mut::<LANES>();
        for quad in quads {
            // SAFETY: 4 f32s of `quad`, read then written; NEON loads/stores are unaligned.
            unsafe {
                let slot = quad.as_mut_ptr();
                vst1q_f32(slot, vmulq_n_f32(vld1q_f32(slot), factor));
            }
        }
        for value in rest {
            *value *= factor;
        }
    }

    fn scale_mul_f32(x: &[f32], weight: &[f32], factor: f32, out: &mut [f32]) {
        assert!(x.len() == weight.len() && x.len() == out.len());
        let chunks = x.len() / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); NEON loads/stores unaligned.
            unsafe {
                let value = vld1q_f32(x.as_ptr().add(at));
                let scale = vld1q_f32(weight.as_ptr().add(at));
                vst1q_f32(
                    out.as_mut_ptr().add(at),
                    vmulq_f32(vmulq_n_f32(value, factor), scale),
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
        let chunks = x.len() / 4;
        for chunk in 0..chunks {
            let at = chunk * 4;
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); NEON loads/stores unaligned.
            unsafe {
                let value = vld1q_f32(x.as_ptr().add(at));
                let scale = vld1q_f32(weight.as_ptr().add(at));
                let shift = vld1q_f32(bias.as_ptr().add(at));
                let centered = vmulq_n_f32(vsubq_f32(value, vdupq_n_f32(mean)), inverse);
                vst1q_f32(
                    out.as_mut_ptr().add(at),
                    vaddq_f32(vmulq_f32(centered, scale), shift),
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
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); NEON loads/stores unaligned.
            unsafe {
                let left = vld1q_f32(first.as_ptr().add(at));
                let right = vld1q_f32(second.as_ptr().add(at));
                let cos_vec = vld1q_f32(cos.as_ptr().add(at));
                let sin_vec = vld1q_f32(sin.as_ptr().add(at));
                let out_first = vsubq_f32(vmulq_f32(left, cos_vec), vmulq_f32(right, sin_vec));
                let out_second = vaddq_f32(vmulq_f32(right, cos_vec), vmulq_f32(left, sin_vec));
                vst1q_f32(first.as_mut_ptr().add(at), out_first);
                vst1q_f32(second.as_mut_ptr().add(at), out_second);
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
                let float32x4x2_t(left, right) = vld2q_f32(head.as_ptr().add(at * 2));
                let cos_vec = vld1q_f32(cos.as_ptr().add(at));
                let sin_vec = vld1q_f32(sin.as_ptr().add(at));
                let rot_x = vsubq_f32(vmulq_f32(left, cos_vec), vmulq_f32(right, sin_vec));
                let rot_y = vaddq_f32(vmulq_f32(right, cos_vec), vmulq_f32(left, sin_vec));
                vst2q_f32(head.as_mut_ptr().add(at * 2), float32x4x2_t(rot_x, rot_y));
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
            // SAFETY: at + 16 ≤ len for every slice (asserted); NEON loads/stores are unaligned.
            unsafe {
                for offset in [0, 4, 8, 12] {
                    let dst = out.as_mut_ptr().add(at + offset);
                    let value = vld1q_f32(input.as_ptr().add(at + offset));
                    let factor = vld1q_f32(weight.as_ptr().add(at + offset));
                    vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), value, factor));
                }
            }
            at += 16;
        }
        while at + 4 <= len {
            // SAFETY: at + 4 ≤ len for every slice (asserted); NEON loads/stores are unaligned.
            unsafe {
                let dst = out.as_mut_ptr().add(at);
                let value = vld1q_f32(input.as_ptr().add(at));
                let factor = vld1q_f32(weight.as_ptr().add(at));
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), value, factor));
            }
            at += 4;
        }
        for i in at..len {
            out[i] = fma(input[i], weight[i], out[i]);
        }
    }

    fn glu_f32(values: &[f32], gates: &[f32], out: &mut [f32]) {
        let len = out.len();
        assert!(
            values.len() == len && gates.len() == len,
            "glu slices of equal length"
        );
        let mut at = 0;
        while at + 16 <= len {
            // SAFETY: at + 16 ≤ len for every slice (asserted equal); NEON loads/stores unaligned.
            unsafe {
                let one = vdupq_n_f32(1.0);
                let results: [float32x4_t; 4] = std::array::from_fn(|quad| {
                    let offset = at + quad * 4;
                    let value = vld1q_f32(values.as_ptr().add(offset));
                    let gate = vld1q_f32(gates.as_ptr().add(offset));
                    vdivq_f32(value, vaddq_f32(one, exp(vnegq_f32(gate))))
                });
                for (quad, result) in results.into_iter().enumerate() {
                    vst1q_f32(out.as_mut_ptr().add(at + quad * 4), result);
                }
            }
            at += 16;
        }
        while at + 4 <= len {
            // SAFETY: at + 4 ≤ len for every slice (asserted equal); NEON loads/stores unaligned.
            unsafe {
                let value = vld1q_f32(values.as_ptr().add(at));
                let gate = vld1q_f32(gates.as_ptr().add(at));
                let denom = vaddq_f32(vdupq_n_f32(1.0), exp(vnegq_f32(gate)));
                vst1q_f32(out.as_mut_ptr().add(at), vdivq_f32(value, denom));
            }
            at += 4;
        }
        for i in at..len {
            out[i] = values[i] / (1.0 + crate::ops::exp(-gates[i]));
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
        while channel + 16 <= channels {
            // SAFETY: bounds checked above for `channel + 16 <= channels` and every tap/pixel.
            unsafe { depthwise_quad_step::<4>(&kernel, input, pixel_stride, channel, out) };
            channel += 16;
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

    fn axpy_f32_many(out: &mut [f32], weights: [f32; DOTS], rights: [&[f32]; DOTS]) {
        assert!(
            rights.iter().all(|right| right.len() == out.len()),
            "rows of the output's length"
        );
        let chunks = out.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); NEON loads and stores are
            // unaligned. No fused multiply-add, so the rounding is the scalar's.
            unsafe {
                let at = out.as_mut_ptr().add(i * 4);
                let mut sum = vld1q_f32(at);
                for (weight, right) in weights.iter().zip(rights) {
                    let value = vld1q_f32(right.as_ptr().add(i * 4));
                    sum = vaddq_f32(sum, vmulq_n_f32(value, *weight));
                }
                vst1q_f32(at, sum);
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
        let chunks = key.len() / 4;
        for i in 0..chunks {
            // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); NEON loads and stores are
            // unaligned. No fused multiply-add, so the rounding is the scalar's.
            unsafe {
                let keys = vld1q_f32(key.as_ptr().add(i * 4));
                for (row, delta) in rows.iter_mut().zip(deltas) {
                    let at = row.as_mut_ptr().add(i * 4);
                    let decayed = vmulq_n_f32(vld1q_f32(at), decay);
                    vst1q_f32(at, vaddq_f32(decayed, vmulq_n_f32(keys, delta)));
                }
            }
        }
        for (row, delta) in rows.into_iter().zip(deltas) {
            for (value, key) in row[chunks * 4..].iter_mut().zip(&key[chunks * 4..]) {
                *value = decay * *value + delta * key;
            }
        }
    }

    fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len(), "dot product of equal lengths");
        let chunks = left.len() / 4;
        // SAFETY: i·4 + 4 ≤ len for both slices (asserted equal); NEON loads are unaligned.
        let head = unsafe {
            let mut sums = vdupq_n_f32(0.0);
            for i in 0..chunks {
                let x = vld1q_f32(left.as_ptr().add(i * 4));
                let y = vld1q_f32(right.as_ptr().add(i * 4));
                sums = vfmaq_f32(sums, x, y);
            }
            vaddvq_f32(sums)
        };
        let tail = left[chunks * 4..].iter().zip(&right[chunks * 4..]);
        head + tail.map(|(x, y)| x * y).sum::<f32>()
    }

    fn dot_f32_many<const N: usize>(left: &[f32], rights: [&[f32]; N]) -> [f32; N] {
        assert!(
            rights.iter().all(|right| right.len() == left.len()),
            "dot products of equal lengths"
        );
        let chunks = left.len() / 4;
        // SAFETY: i·4 + 4 ≤ len for every slice (asserted equal); NEON loads are unaligned.
        let heads = unsafe {
            let mut sums = [vdupq_n_f32(0.0); N];
            for i in 0..chunks {
                let x = vld1q_f32(left.as_ptr().add(i * 4));
                for (sum, right) in sums.iter_mut().zip(rights) {
                    *sum = vfmaq_f32(*sum, x, vld1q_f32(right.as_ptr().add(i * 4)));
                }
            }
            sums.map(|sum| vaddvq_f32(sum))
        };
        let mut out = [0.0; N];
        for ((value, head), right) in out.iter_mut().zip(heads).zip(rights) {
            let tail = left[chunks * 4..].iter().zip(&right[chunks * 4..]);
            *value = head + tail.map(|(x, y)| x * y).sum::<f32>();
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
        let chunks = width / 4;
        // SAFETY: chunk·4 + 4 ≤ width for every slice (asserted equal); NEON loads are unaligned.
        let heads = unsafe {
            let mut sums = [[vdupq_n_f32(0.0); LANES]; ROWS];
            for chunk in 0..chunks {
                let weight_lanes: [float32x4_t; LANES] =
                    std::array::from_fn(|col| vld1q_f32(weights[col].as_ptr().add(chunk * 4)));
                for (row_sums, row) in sums.iter_mut().zip(activations) {
                    let act = vld1q_f32(row.as_ptr().add(chunk * 4));
                    for (sum, &weight) in row_sums.iter_mut().zip(&weight_lanes) {
                        *sum = vfmaq_f32(*sum, weight, act);
                    }
                }
            }
            sums.map(|row_sums| row_sums.map(|sum| vaddvq_f32(sum)))
        };
        let mut out = [[0.0; LANES]; ROWS];
        for ((out_row, head_row), row) in out.iter_mut().zip(heads).zip(activations) {
            let act_tail = &row[chunks * 4..];
            for ((slot, head), weight) in out_row.iter_mut().zip(head_row).zip(weights) {
                let tail = weight[chunks * 4..].iter().zip(act_tail);
                *slot = head + tail.map(|(x, y)| x * y).sum::<f32>();
            }
        }
        out
    }
}

/// `x[i] = scalar(x[i])`, sixteen then four at a time through `lanes`, which is `scalar` on
/// every lane.
fn activate(x: &mut [f32], lanes: impl Fn(float32x4_t) -> float32x4_t, scalar: fn(f32) -> f32) {
    let (runs, tail) = x.as_chunks_mut::<{ 4 * LANES }>();
    for run in runs {
        // SAFETY: 16 f32s of `run`, read then written; NEON loads and stores are unaligned.
        unsafe {
            let ptr = run.as_mut_ptr();
            let results: [float32x4_t; 4] =
                std::array::from_fn(|quad| lanes(vld1q_f32(ptr.add(quad * LANES))));
            for (quad, result) in results.into_iter().enumerate() {
                vst1q_f32(ptr.add(quad * LANES), result);
            }
        }
    }
    let (quads, rest) = tail.as_chunks_mut::<LANES>();
    for quad in quads {
        // SAFETY: the four f32s of `quad`, read then written; NEON loads and stores are
        // unaligned.
        unsafe { vst1q_f32(quad.as_mut_ptr(), lanes(vld1q_f32(quad.as_ptr()))) };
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
        let bias: [float32x4_t; VECS] =
            std::array::from_fn(|vec| vld1q_f32(kernel.bias.as_ptr().add(channel + vec * 4)));
        let mut acc = [bias; DOTS];
        for (tap, &offset) in kernel.offsets.iter().enumerate() {
            let weight_base = kernel.taps.as_ptr().add(tap * channels + channel);
            let weights: [float32x4_t; VECS] =
                std::array::from_fn(|vec| vld1q_f32(weight_base.add(vec * 4)));
            for (pixel, row_acc) in acc.iter_mut().enumerate() {
                let src_base = input.as_ptr().add(offset + pixel * pixel_stride + channel);
                for (vec, (slot, &weight)) in row_acc.iter_mut().zip(&weights).enumerate() {
                    let value = vld1q_f32(src_base.add(vec * 4));
                    *slot = vfmaq_f32(*slot, value, weight);
                }
            }
        }
        for (pixel, row_acc) in acc.into_iter().enumerate() {
            let dst_base = out.as_mut_ptr().add(pixel * channels + channel);
            for (vec, values) in row_acc.into_iter().enumerate() {
                vst1q_f32(dst_base.add(vec * 4), values);
            }
        }
    }
}

fn sweep(
    x: &mut [f32],
    shift: f32,
    exponential: impl Fn(float32x4_t) -> float32x4_t,
) -> [f32; EXP_RUN] {
    // SAFETY: whole runs of f32s, read then written; NEON loads and stores are unaligned.
    unsafe {
        let shift = vdupq_n_f32(shift);
        let mut sums = [vdupq_n_f32(0.0); EXP_RUN / 4];
        let (pairs, tail) = x.as_chunks_mut::<{ 2 * EXP_RUN }>();
        for pair in pairs {
            let [first_low, first_high, second_low, second_high] =
                exp_quads(pair, shift, &exponential);
            sums[0] = vaddq_f32(sums[0], first_low);
            sums[1] = vaddq_f32(sums[1], first_high);
            sums[0] = vaddq_f32(sums[0], second_low);
            sums[1] = vaddq_f32(sums[1], second_high);
        }
        if let Some(run) = tail.first_chunk_mut::<EXP_RUN>() {
            let [low, high] = exp_quads(run, shift, &exponential);
            sums[0] = vaddq_f32(sums[0], low);
            sums[1] = vaddq_f32(sums[1], high);
        }
        let [low, high] = sums.map(Neon::lanes);
        [
            low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3],
        ]
    }
}

fn exp_quads<const QUADS: usize>(
    x: &mut [f32],
    shift: float32x4_t,
    exponential: impl Fn(float32x4_t) -> float32x4_t,
) -> [float32x4_t; QUADS] {
    let quads = x.as_chunks_mut::<4>().0;
    std::array::from_fn(|index| {
        let quad = &mut quads[index];
        // SAFETY: the four f32s of `quad`, read then written; NEON loads and stores are
        // unaligned.
        unsafe {
            let exps = exponential(vsubq_f32(vld1q_f32(quad.as_ptr()), shift));
            vst1q_f32(quad.as_mut_ptr(), exps);
            exps
        }
    })
}

/// `ops::exp` on four lanes, operation for operation.
///
/// # Safety
/// NEON is always available on aarch64; no memory is accessed.
unsafe fn exp(x: float32x4_t) -> float32x4_t {
    // SAFETY: forwarded from the caller.
    unsafe {
        let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(EXP_MAX)), vdupq_n_f32(EXP_MIN));
        let exponent = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        let remainder = vfmsq_f32(x, exponent, vdupq_n_f32(std::f32::consts::LN_2));
        let one = vdupq_n_f32(1.0);
        let mut poly = vdupq_n_f32(EXP_POLYNOMIAL[0]);
        for &coefficient in &EXP_POLYNOMIAL[1..] {
            poly = vfmaq_f32(vdupq_n_f32(coefficient), poly, remainder);
        }
        poly = vfmaq_f32(one, poly, remainder);
        poly = vfmaq_f32(one, poly, remainder);
        times_power_of_two(poly, exponent)
    }
}

/// `ops::exp_fast` on four lanes, operation for operation (its multiply-adds fused, as the
/// scalar `mul_add` is).
///
/// # Safety
/// NEON is always available on aarch64; no memory is accessed.
unsafe fn exp_fast(x: float32x4_t) -> float32x4_t {
    // SAFETY: forwarded from the caller.
    unsafe {
        let x = vmaxq_f32(x, vdupq_n_f32(EXP_MIN));
        let exponent = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        let remainder = vfmsq_f32(x, exponent, vdupq_n_f32(std::f32::consts::LN_2));
        let mut poly = vdupq_n_f32(EXP_TAYLOR[0]);
        for &coefficient in &EXP_TAYLOR[1..] {
            poly = vfmaq_f32(vdupq_n_f32(coefficient), poly, remainder);
        }
        times_power_of_two(poly, exponent)
    }
}

// `value · 2^exponent` as integer exponent addition (both operands stay normal inside the clamps).
unsafe fn times_power_of_two(value: float32x4_t, exponent: float32x4_t) -> float32x4_t {
    // SAFETY: forwarded from the caller.
    unsafe {
        let shifted = vshlq_n_s32::<23>(vcvtq_s32_f32(exponent));
        vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(value), shifted))
    }
}

/// # Safety
/// Caller asserted `out.len() >= 32`.
#[inline(always)]
unsafe fn store_and_sum_levels(levels: [float32x4_t; 8], out: &mut [i8]) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe {
        let narrow = |quarter: &[float32x4_t]| {
            let low = vuzp1q_u16(
                vreinterpretq_u16_f32(quarter[0]),
                vreinterpretq_u16_f32(quarter[1]),
            );
            let high = vuzp1q_u16(
                vreinterpretq_u16_f32(quarter[2]),
                vreinterpretq_u16_f32(quarter[3]),
            );
            vreinterpretq_s8_u8(vuzp1q_u8(
                vreinterpretq_u8_u16(low),
                vreinterpretq_u8_u16(high),
            ))
        };
        vst1q_s8(out.as_mut_ptr(), narrow(&levels[..4]));
        vst1q_s8(out.as_mut_ptr().add(16), narrow(&levels[4..]));
        let ints: [int32x4_t; 8] = levels.map(|level| vreinterpretq_s32_f32(level));
        let sums = vaddq_s32(
            vaddq_s32(vaddq_s32(ints[0], ints[1]), vaddq_s32(ints[2], ints[3])),
            vaddq_s32(vaddq_s32(ints[4], ints[5]), vaddq_s32(ints[6], ints[7])),
        );
        vaddvq_s32(sums).wrapping_sub((ROUNDING.to_bits() as i32).wrapping_mul(BLOCK as i32))
    }
}

#[cold]
#[inline(never)]
fn quantize_block_subnormal(x: &[f32], scale: f32, out: &mut [i8]) -> i32 {
    assert!(
        x.len() >= 32 && out.len() >= 32,
        "one block in, one block out"
    );
    // SAFETY: 32 readable f32s and 32 writable bytes (asserted); NEON loads and stores are
    // unaligned.
    unsafe {
        let scale_vec = vdupq_n_f32(scale);
        let rounding = vdupq_n_f32(ROUNDING);
        let levels: [float32x4_t; 8] = std::array::from_fn(|i| {
            let lane = vld1q_f32(x.as_ptr().add(4 * i));
            vaddq_f32(vdivq_f32(lane, scale_vec), rounding)
        });
        store_and_sum_levels(levels, out)
    }
}
