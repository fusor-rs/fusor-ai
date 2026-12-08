//! f32 operations of transformer inference: normalization, rotary embeddings, activations,
//! attention and bfloat16 rounding.

use crate::arch::{Active, Backend, DOTS, EXP_RUN, dot_f32, dot_f32_each};

/// `out = x · rsqrt(mean(x²) + eps) · weight` for every row of `x` (rows of `weight.len()`).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let dim = weight.len();
    for (row, out_row) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = dot_f32(row, row) / dim as f32;
        let inverse = 1.0 / (mean + eps).sqrt();
        Active::scale_mul_f32(row, weight, inverse, out_row);
    }
}

/// Rows `layer_norm` takes the sums of together.
pub const NORM_ROWS: usize = 8;

/// `out = (x − mean(x)) · rsqrt(var(x) + eps) · weight + bias` for every row of `x` (rows of
/// `weight.len()`; the variance is the biased one, as `nn.LayerNorm`).
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let dim = weight.len();
    let groups = x.chunks(NORM_ROWS * dim);
    for (rows, out_rows) in groups.zip(out.chunks_mut(NORM_ROWS * dim)) {
        let mut statistics = [(0.0, 0.0); NORM_ROWS];
        if rows.len() == NORM_ROWS * dim {
            statistics = moments(std::array::from_fn(|row| &rows[row * dim..][..dim]));
        } else {
            for (statistic, row) in statistics.iter_mut().zip(rows.chunks_exact(dim)) {
                [*statistic] = moments([row]);
            }
        }
        let rows = rows.chunks_exact(dim).zip(out_rows.chunks_exact_mut(dim));
        for ((row, out_row), (mean, variance)) in rows.zip(statistics) {
            let inverse = 1.0 / (variance + eps).sqrt();
            Active::affine_norm_f32(row, (mean, inverse), (weight, bias), out_row);
        }
    }
}

/// The mean and the biased variance of each of `rows`, of one length. A sum is a chain of
/// additions, each waiting for the one before: the rows' chains are interleaved, each row's
/// values added in their order from the `−0.0` a float sum starts at.
fn moments<const ROWS: usize>(rows: [&[f32]; ROWS]) -> [(f32, f32); ROWS] {
    let dim = rows[0].len();
    let rows = rows.map(|row| &row[..dim]);
    let mut sums = [-0.0; ROWS];
    for index in 0..dim {
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum += row[index];
        }
    }
    let means = sums.map(|sum| sum / dim as f32);
    let mut squares = [-0.0; ROWS];
    for index in 0..dim {
        for ((sum, row), mean) in squares.iter_mut().zip(rows).zip(means) {
            *sum += (row[index] - mean).powi(2);
        }
    }
    std::array::from_fn(|row| (means[row], squares[row] / dim as f32))
}

/// RoPE frequencies `base^(−2i/head_dim)` for `i < head_dim / 2`, computed in f32 like
/// `1 / base ** (arange(0, d, 2).float() / d)`.
pub fn rope_inv_freq(base: f32, head_dim: usize) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// Rotation by halves (`rotate_half`, Llama/Qwen): element `i` pairs with `i + d/2`.
pub fn rope_half(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    let (first, second) = head.split_at_mut(half);
    Active::rope_half(first, second, &cos[..half], &sin[..half]);
}

/// Interleaved rotation (x-transformers): element `2i` pairs with `2i + 1`, both rotated by
/// angle `i`.
pub fn rope_interleaved(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let pairs = head.len() / 2;
    Active::rope_interleaved(&mut head[..pairs * 2], &cos[..pairs], &sin[..pairs]);
}

/// `left · right + addend`: fused on aarch64 and wasm relaxed SIMD, unfused elsewhere so
/// scalar transcendental operations and tails match the active SIMD backend bit for bit.
#[inline(always)]
pub(crate) fn fma(left: f32, right: f32, addend: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        left.mul_add(right, addend)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        use core::arch::wasm32::{f32x4_extract_lane, f32x4_relaxed_madd, f32x4_splat};
        f32x4_extract_lane::<0>(f32x4_relaxed_madd(
            f32x4_splat(left),
            f32x4_splat(right),
            f32x4_splat(addend),
        ))
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "relaxed-simd")
    )))]
    {
        left * right + addend
    }
}

/// `exp`'s range: clamped outside `[EXP_MIN, EXP_MAX]`; `exp_fast` clamps below at `EXP_MIN` too.
pub(crate) const EXP_MIN: f32 = -87.0;
pub(crate) const EXP_MAX: f32 = 88.0;
/// `ln 2` in two parts for non-FMA range reduction (`x − n · ln 2`).
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "relaxed-simd")
)))]
pub(crate) const LN2_HIGH: f32 = 0.693_359_4;
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "relaxed-simd")
)))]
pub(crate) const LN2_LOW: f32 = -2.121_944_4e-4;
/// Degree-6 minimax polynomial of `eʳ` on `|r| ≤ ln 2 / 2` with `c₁ = c₀ = 1`, highest degree
/// first (the linear and constant `1.0` terms follow in Horner evaluation).
pub(crate) const EXP_POLYNOMIAL: [f32; 5] = [
    1.395_048_9e-3,
    8.368_889e-3,
    4.166_620_6e-2,
    0.166_665_18,
    0.5,
];
/// f32's exponent bias.
pub(crate) const EXP_BIAS: i32 = 127;

#[inline(always)]
fn exp_remainder(x: f32, exponent: f32) -> f32 {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "relaxed-simd")
    ))]
    {
        fma(-exponent, std::f32::consts::LN_2, x)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "relaxed-simd")
    )))]
    {
        x - exponent * LN2_HIGH - exponent * LN2_LOW
    }
}

/// `eˣ` within 1–2 ulp for `x ∈ [EXP_MIN, EXP_MAX]` (clamped outside), branch-free:
/// `2ⁿ · p(r)` with `n = round(x / ln 2)` and a degree-6 minimax polynomial on `|r| ≤ ln 2 / 2`.
/// The backends' `exp_sweep` runs the exact same arithmetic on four lanes.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(EXP_MIN, EXP_MAX);
    let exponent = (x * std::f32::consts::LOG2_E).round_ties_even();
    let remainder = exp_remainder(x, exponent);
    let mut poly = EXP_POLYNOMIAL[0];
    for &coefficient in &EXP_POLYNOMIAL[1..] {
        poly = fma(poly, remainder, coefficient);
    }
    poly = fma(poly, remainder, 1.0);
    poly = fma(poly, remainder, 1.0);
    poly * f32::from_bits(((exponent as i32 + EXP_BIAS) << 23) as u32)
}

/// `exp_fast`'s degree-4 minimax polynomial of `eʳ` on `|r| ≤ ln 2 / 2`, highest first.
pub(crate) const EXP_TAYLOR: [f32; 5] =
    [4.195_948_7e-2, 0.167_921_6, 0.499_983_67, 0.999_962_3, 1.0];

/// `eˣ` for `x ≤ 0` within 5e-6 relative, over a thousand times under the 1/127 step of the
/// int8 probabilities it feeds: `2ⁿ · p(r)` with `n = round(x / ln 2)`, `r = x − n · ln 2`,
/// and `p` a degree-4 minimax polynomial. Matches the backends' `exp_sweep_fast` bit for bit.
#[inline(always)]
pub(crate) fn exp_fast(x: f32) -> f32 {
    let x = x.max(EXP_MIN);
    let exponent = (x * std::f32::consts::LOG2_E).round_ties_even();
    let remainder = fma(-exponent, std::f32::consts::LN_2, x);
    let mut poly = EXP_TAYLOR[0];
    for &coefficient in &EXP_TAYLOR[1..] {
        poly = fma(poly, remainder, coefficient);
    }
    poly * f32::from_bits(((exponent as i32 + EXP_BIAS) << 23) as u32)
}

/// The exponential of a row of scores less their maximum: `Exact` is `exp`, within 2 ulp;
/// `Fast` is `exp_fast`, for scores whose exponentials are quantized to int8 next, where its
/// error is far under the quantization's step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Exponentials {
    Exact,
    Fast,
}

impl Exponentials {
    /// `scores` replaced by the exponential of each score less their maximum; returns their sum.
    pub fn apply(self, scores: &mut [f32]) -> f32 {
        let max = Active::maximum(scores);
        let sums = self.exponentiate(scores, max);
        let (_, rest) = scores.as_chunks::<EXP_RUN>();
        rest.iter().chain(&sums).sum()
    }

    /// `scores` replaced by the variant's exponential of `score − max`: the backend's sweep over
    /// the whole runs of `EXP_RUN` values, its scalar twin over the rest; returns the sweep's
    /// sums of its results at each offset in a run.
    fn exponentiate(self, scores: &mut [f32], max: f32) -> [f32; EXP_RUN] {
        let (sums, exponential): (_, fn(f32) -> f32) = match self {
            Self::Exact => (Active::exp_sweep(scores, max), exp),
            Self::Fast => (Active::exp_sweep_fast(scores, max), exp_fast),
        };
        let (_, rest) = scores.as_chunks_mut::<EXP_RUN>();
        for score in rest.iter_mut() {
            *score = exponential(*score - max);
        }
        sums
    }
}

/// `gelu_tanh`'s `u = √(2/π) · (x + 0.044715 · x³)`.
pub(crate) const GELU_TANH_SCALE: f32 = 0.797_884_6;
pub(crate) const GELU_TANH_CUBIC: f32 = 0.044_715;

/// GELU, tanh approximation (`nn.GELU(approximate="tanh")`), as `x · σ(2u)`
/// (`0.5 · (1 + tanh u) = σ(2u)`).
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    let inner = GELU_TANH_SCALE * fma(GELU_TANH_CUBIC * x * x, x, x);
    x / (1.0 + exp(-2.0 * inner))
}

/// `gelu_tanh` of every value of `values`, in place, each bit for bit the scalar's.
///
/// Never inlined, as `silu_sweep`: V8 optimizes a wasm function on a later call, never a loop
/// already running, and a caller sweeps a row at a time from a function a layer enters once.
#[inline(never)]
pub fn gelu_tanh_sweep(values: &mut [f32]) {
    Active::gelu_tanh_sweep(values);
}

/// Eigen/XLA rational `erf` coefficients on `[−4, 4]`, highest degree first.
pub(crate) const ERF_LIMIT: f32 = 4.0;
pub(crate) const ERF_NUMERATOR: [f32; 7] = [
    -2.726_142_3e-10,
    2.770_681_4e-8,
    -2.101_024e-6,
    -5.692_506_4e-5,
    -7.349_906_3e-4,
    -2.954_600_1e-3,
    -1.609_603_3e-2,
];
pub(crate) const ERF_DENOMINATOR: [f32; 5] = [
    -1.456_607_2e-5,
    -2.133_740_6e-4,
    -1.682_827e-3,
    -7.373_329_2e-3,
    -1.426_474e-2,
];

/// `erf(x)` within about 2e-7 absolute, branch-free: the odd rational approximation on
/// `[−4, 4]` that Eigen and XLA use for f32 (`erf` is ±1 in f32 beyond).
#[inline(always)]
pub fn erf(x: f32) -> f32 {
    let x = x.clamp(-ERF_LIMIT, ERF_LIMIT);
    let square = x * x;
    let mut numerator = ERF_NUMERATOR[0];
    for &term in &ERF_NUMERATOR[1..] {
        numerator = fma(numerator, square, term);
    }
    let mut denominator = ERF_DENOMINATOR[0];
    for &term in &ERF_DENOMINATOR[1..] {
        denominator = fma(denominator, square, term);
    }
    x * numerator / denominator
}

/// GELU with the exact erf (`nn.GELU()`): `x · (1 + erf(x / √2)) / 2`.
#[inline(always)]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// `gelu_erf` of every value of `values`, in place, each bit for bit the scalar's.
#[inline(never)]
pub fn gelu_erf_sweep(values: &mut [f32]) {
    Active::gelu_erf_sweep(values);
}

pub(crate) const QUICK_GELU_SHARPNESS: f32 = 1.702;

/// CLIP's GELU approximation, `x · σ(1.702 x)`.
#[inline(always)]
pub fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + exp(-QUICK_GELU_SHARPNESS * x))
}

/// `quick_gelu` of every value of `values`, in place, each bit for bit the scalar's.
#[inline(never)]
pub fn quick_gelu_sweep(values: &mut [f32]) {
    Active::quick_gelu_sweep(values);
}

/// ELU with `α = 1`: `x` for `x > 0`, `eˣ − 1` otherwise.
#[inline(always)]
pub fn elu(x: f32) -> f32 {
    let negative = exp(x.min(0.0)) - 1.0;
    if x > 0.0 { x } else { negative }
}

/// `elu` of every value of `values`, in place, each bit for bit the scalar's.
#[inline(never)]
pub fn elu_sweep(values: &mut [f32]) {
    Active::elu_sweep(values);
}

pub(crate) const HARD_SWISH_SLOPE: f32 = 1.0 / 6.0;

/// HardSwish as ONNX defines it, `x · HardSigmoid(x)` with `HardSigmoid(x) = clamp(x/6 + 1/2,
/// 0, 1)`.
#[inline(always)]
pub fn hard_swish(x: f32) -> f32 {
    x * fma(HARD_SWISH_SLOPE, x, 0.5).clamp(0.0, 1.0)
}

/// `hard_swish` of every value of `values`, in place, each bit for bit the scalar's.
#[inline(never)]
pub fn hard_swish_sweep(values: &mut [f32]) {
    Active::hard_swish_sweep(values);
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// `silu` of every value of `values`, in place, each bit for bit the scalar's.
#[inline(never)]
pub fn silu_sweep(values: &mut [f32]) {
    Active::silu_sweep(values);
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `out[i] = values[i] / (1.0 + exp(-gates[i]))`, bit for bit the scalar's.
#[inline(never)]
pub fn glu_f32(values: &[f32], gates: &[f32], out: &mut [f32]) {
    Active::glu_f32(values, gates, out);
}

/// `out[i] += input[i] * weight[i]`, fused on aarch64 and wasm relaxed SIMD.
pub fn mul_add_f32(out: &mut [f32], input: &[f32], weight: &[f32]) {
    Active::mul_add_f32(out, input, weight);
}

/// `out[i] += weights[k] · rights[k][i]` for `k` in order, bit for bit the scalar's.
pub fn axpy_f32_many(out: &mut [f32], weights: [f32; DOTS], rights: [&[f32]; DOTS]) {
    Active::axpy_f32_many(out, weights, rights);
}

/// bfloat16 keeps an f32's upper 16 bits.
const BF16_SHIFT: u32 = 16;
const BF16_HALF: u32 = 0x7FFF;
const BF16_MASK: u32 = 0xFFFF_0000;

/// `value` rounded to the nearest bfloat16 (ties to even) and back, as `x.to(torch.bfloat16)`
/// rounds a finite f32.
pub fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = BF16_HALF + ((bits >> BF16_SHIFT) & 1);
    f32::from_bits((bits + rounding) & BF16_MASK)
}

/// `scores` replaced by their softmax.
pub fn softmax(scores: &mut [f32]) {
    let total = Exponentials::Exact.apply(scores);
    Active::scale_f32(scores, 1.0 / total);
}

/// Softmax attention of one query over `keys` positions, with `1/√d` scaling. `key_value(j)`
/// gives position `j`'s key and value (each `query.len()` long); `scores` is scratch.
pub fn attend<'cache>(
    query: &[f32],
    keys: usize,
    key_value: impl Fn(usize) -> (&'cache [f32], &'cache [f32]),
    scores: &mut Vec<f32>,
    out: &mut [f32],
) {
    let scale = 1.0 / (query.len() as f32).sqrt();
    scores.resize(keys, 0.0);
    dot_f32_each(
        query,
        keys,
        |j| key_value(j).0,
        |j, dot| scores[j] = dot * scale,
    );
    weigh(scores, |j| key_value(j).1, out);
}

/// `scores` replaced by their softmax, and `out` the sum of `value(j)` times score `j`.
pub fn weigh<'cache>(scores: &mut [f32], value: impl Fn(usize) -> &'cache [f32], out: &mut [f32]) {
    softmax(scores);
    out.fill(0.0);
    let (blocks, rest) = scores.as_chunks::<DOTS>();
    for (block, weights) in blocks.iter().enumerate() {
        let values = std::array::from_fn(|offset| value(block * DOTS + offset));
        Active::axpy_f32_many(out, *weights, values);
    }
    for (j, weight) in (blocks.len() * DOTS..).zip(rest) {
        for (output, component) in out.iter_mut().zip(value(j)) {
            *output += weight * component;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Exponentials, NORM_ROWS, elu, elu_sweep, exp, exp_fast, gelu_erf, gelu_erf_sweep,
        gelu_tanh, gelu_tanh_sweep, glu_f32, hard_swish, hard_swish_sweep, layer_norm, quick_gelu,
        quick_gelu_sweep, rms_norm, rope_half, rope_interleaved, round_bf16, silu, silu_sweep,
    };
    use crate::arch::{Active, Backend, DOTS};

    #[test]
    fn exp_and_activations_match_the_f64_reference() {
        for i in -2000..=2000 {
            let x = i as f32 / 100.0;
            let want = f64::from(x).exp();
            assert!(((f64::from(exp(x)) - want) / want).abs() < 4e-7, "exp({x})");
            if x <= 0.0 {
                let error = (f64::from(exp_fast(x)) - want) / want;
                assert!(error.abs() < 6e-5, "exp_fast({x})");
            }
            let elu_want = if x > 0.0 { f64::from(x) } else { want - 1.0 };
            assert!((f64::from(elu(x)) - elu_want).abs() < 1e-7, "elu({x})");
            let wide = f64::from(x);
            let gelu =
                0.5 * wide * (1.0 + (0.797_884_6 * (wide + 0.044_715 * wide.powi(3))).tanh());
            let error = (f64::from(gelu_tanh(x)) - gelu).abs();
            assert!(error < 1e-6 * (1.0 + gelu.abs()), "gelu({x})");
        }
        let erf_gelu = [
            (-3.0, -0.004_049_694_950_713),
            (-1.0, -0.158_655_253_931_457),
            (-0.5, -0.154_268_769_362_993),
            (0.5, 0.345_731_230_637_007),
            (1.0, 0.841_344_746_068_543),
            (2.0, 1.954_499_736_103_642),
            (5.0, 4.999_998_566_734_9),
        ];
        for (x, want) in erf_gelu {
            let error = (f64::from(gelu_erf(x as f32)) - want).abs();
            assert!(error < 3e-7 * (1.0 + want.abs()), "gelu_erf({x})");
        }
    }

    #[test]
    fn axpy_f32_many_adds_the_rows_one_at_a_time_bit_for_bit() {
        let rows: [Vec<f32>; DOTS] = std::array::from_fn(|row| {
            (0..37)
                .map(|i| ((i * 7 + row * 3) % 11) as f32 / 3.0 - 1.5)
                .collect()
        });
        let weights = [0.3, -1.25, 0.7, 2.0];
        let mut want: Vec<f32> = (0..37).map(|i| i as f32 / 5.0).collect();
        let mut got = want.clone();
        for (weight, row) in weights.iter().zip(&rows) {
            for (output, value) in want.iter_mut().zip(row) {
                *output += weight * value;
            }
        }
        Active::axpy_f32_many(&mut got, weights, rows.each_ref().map(Vec::as_slice));
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn decay_rows_updates_the_rows_one_at_a_time_bit_for_bit() {
        let mut want: [Vec<f32>; DOTS] = std::array::from_fn(|row| {
            (0..37)
                .map(|i| ((i * 7 + row * 3) % 11) as f32 / 3.0 - 1.5)
                .collect()
        });
        let mut got = want.clone();
        let key: Vec<f32> = (0..37).map(|i| ((i * 5) % 13) as f32 / 4.0 - 1.0).collect();
        let decay = 0.93;
        let deltas = [0.3, -1.25, 0.7, 2.0];
        for (row, delta) in want.iter_mut().zip(deltas) {
            for (value, key) in row.iter_mut().zip(&key) {
                *value = decay * *value + delta * key;
            }
        }
        Active::decay_rows(got.each_mut().map(Vec::as_mut_slice), decay, deltas, &key);
        let bits = |rows: &[Vec<f32>]| {
            rows.iter()
                .flatten()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn activation_sweeps_are_the_scalar_activations_bit_for_bit() {
        let sweeps = [
            (
                gelu_tanh_sweep as fn(&mut [f32]),
                gelu_tanh as fn(f32) -> f32,
            ),
            (silu_sweep, silu),
            (gelu_erf_sweep, gelu_erf),
            (elu_sweep, elu),
            (hard_swish_sweep, hard_swish),
            (quick_gelu_sweep, quick_gelu),
        ];
        for (index, (sweep, scalar)) in sweeps.into_iter().enumerate() {
            let mut values: Vec<f32> = (-2000..=2000).map(|i| i as f32 / 100.0).collect();
            let want: Vec<u32> = values.iter().map(|&x| scalar(x).to_bits()).collect();
            sweep(&mut values);
            let got: Vec<u32> = values.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, want, "activation {index}");
        }
        let values: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.07).collect();
        let gates: Vec<f32> = (-200..=200).map(|i| (i as f32 - 30.0) * 0.11).collect();
        let mut got = vec![0.0; values.len()];
        glu_f32(&values, &gates, &mut got);
        for ((&got, &value), &gate) in got.iter().zip(&values).zip(&gates) {
            assert_eq!(got.to_bits(), (value / (1.0 + exp(-gate))).to_bits());
        }
    }

    #[test]
    fn norm_and_rope_match_scalar_bit_for_bit() {
        let len = 37;
        let x: Vec<f32> = (0..len).map(|i| (i as f32 - 18.0) * 0.13).collect();
        let weight: Vec<f32> = (0..len).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let bias: Vec<f32> = (0..len).map(|i| -0.3 + (i % 5) as f32 * 0.15).collect();
        let mut got_rms = vec![0.0; len];
        rms_norm(&x, &weight, 1e-5, &mut got_rms);
        let rms_inv = 1.0 / (Active::dot_f32(&x, &x) / len as f32 + 1e-5).sqrt();
        for i in 0..len {
            assert_eq!(got_rms[i].to_bits(), (x[i] * rms_inv * weight[i]).to_bits());
        }
        let mut got_ln = vec![0.0; len];
        layer_norm(&x, &weight, &bias, 1e-5, &mut got_ln);
        let mean = x.iter().fold(-0.0, |sum, &value| sum + value) / len as f32;
        let var = x
            .iter()
            .fold(-0.0, |sum, &value| sum + (value - mean).powi(2))
            / len as f32;
        let ln_inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..len {
            let want = (x[i] - mean) * ln_inv * weight[i] + bias[i];
            assert_eq!(got_ln[i].to_bits(), want.to_bits());
        }
        let head_dim = 38;
        let base: Vec<f32> = (0..head_dim).map(|i| (i as f32 - 19.0) * 0.11).collect();
        let cos: Vec<f32> = (0..head_dim / 2).map(|i| (i as f32 * 0.2).cos()).collect();
        let sin: Vec<f32> = (0..head_dim / 2).map(|i| (i as f32 * 0.2).sin()).collect();
        let mut got_half = base.clone();
        rope_half(&mut got_half, &cos, &sin);
        let half = head_dim / 2;
        for i in 0..half {
            assert_eq!(
                got_half[i].to_bits(),
                (base[i] * cos[i] - base[i + half] * sin[i]).to_bits()
            );
            assert_eq!(
                got_half[i + half].to_bits(),
                (base[i + half] * cos[i] + base[i] * sin[i]).to_bits()
            );
        }
        let mut got_inter = base.clone();
        rope_interleaved(&mut got_inter, &cos, &sin);
        for i in 0..half {
            assert_eq!(
                got_inter[2 * i].to_bits(),
                (base[2 * i] * cos[i] - base[2 * i + 1] * sin[i]).to_bits()
            );
            assert_eq!(
                got_inter[2 * i + 1].to_bits(),
                (base[2 * i + 1] * cos[i] + base[2 * i] * sin[i]).to_bits()
            );
        }
    }

    #[test]
    fn exponentials_are_the_scalar_exp_of_every_score_less_their_maximum() {
        let variants = [
            (Exponentials::Exact, exp as fn(f32) -> f32, 1e-6),
            (Exponentials::Fast, exp_fast, 1e-4),
        ];
        for (exponentials, exponential, tolerance) in variants {
            for length in [37, 45] {
                let scores: Vec<f32> = (0..length)
                    .map(|i| (i as f32).mul_add(-0.37, -1.5))
                    .collect();
                let mut swept = scores.clone();
                let sum = exponentials.apply(&mut swept);
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for (score, value) in scores.iter().zip(&swept) {
                    assert_eq!(
                        value.to_bits(),
                        exponential(score - max).to_bits(),
                        "{exponentials:?}: exp({score} − {max})"
                    );
                }
                let want: f64 = scores
                    .iter()
                    .map(|score| f64::from(score - max).exp())
                    .sum();
                assert!(
                    (f64::from(sum) - want).abs() < tolerance * want,
                    "{exponentials:?}: {sum} vs {want}"
                );
            }
        }
    }

    #[test]
    fn layer_norm_centers_scales_and_shifts_each_row() {
        let rows = NORM_ROWS + 1;
        let patterns = [
            ([0.0, 0.0, 2.0, 2.0], [-1.0, -2.0, 2.0, 1.0]),
            ([3.0, 3.0, 1.0, 1.0], [1.0, 2.0, 0.0, -1.0]),
        ];
        let x: Vec<f32> = (0..rows)
            .flat_map(|row| patterns[row % 2].0.map(|value| value * (row + 1) as f32))
            .collect();
        let mut out = vec![0.0; x.len()];
        layer_norm(
            &x,
            &[1.0, 2.0, 1.0, 1.0],
            &[0.0, 0.0, 1.0, 0.0],
            0.0,
            &mut out,
        );
        for (row, got) in out.as_chunks::<4>().0.iter().enumerate() {
            for (got, want) in got.iter().zip(patterns[row % 2].1) {
                assert!((got - want).abs() < 1e-6, "row {row}: {out:?}");
            }
        }
    }

    #[test]
    fn round_bf16_rounds_to_nearest_ties_to_even() {
        let cases = [
            (1.0 + 1.0 / 256.0, 1.0),
            (1.0 + 3.0 / 256.0, 1.015_625),
            (1.005, 1.007_812_5),
            (-3.3, -3.296_875),
        ];
        for (value, rounded) in cases {
            assert_eq!(round_bf16(value), rounded, "{value}");
        }
    }
}
