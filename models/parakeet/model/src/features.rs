//! The log-mel frontend: pre-emphasis, a 512-point FFT every 10 ms of a 25 ms Hann window
//! (centred on the hop, zeros around the recording), the power spectrum through the Slaney mel
//! filterbank, `ln(· + 2⁻²⁴)`, and each mel bin normalized over the recording by its mean and
//! unbiased standard deviation. A recording of `n` samples has `n / HOP` frames.

use std::ops::Range;
use std::sync::Arc;

use bundle::{Load, Scope, Store};
use kernels::{Table, Vector};
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::Error;
use crate::model::{BINS, FFT, HOP, MELS};

const PREEMPHASIS: f32 = 0.97;
/// Added to every mel energy before the logarithm (2⁻²⁴).
const LOG_GUARD: f32 = 5.960_464_5e-8;
/// Added to each bin's standard deviation before dividing by it.
const DEVIATION_GUARD: f32 = 1e-5;
/// The fewest frames, the least a deviation needs.
pub(crate) const MIN_FRAMES: usize = 2;
pub(crate) const MIN_SAMPLES: usize = MIN_FRAMES * HOP;

pub(crate) struct Frontend {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    filters: Vec<f32>,
    /// The bins where each mel filter is not zero.
    supports: Vec<Range<usize>>,
}

impl Frontend {
    fn new(window: Vec<f32>, filters: Vec<f32>) -> Self {
        let supports = filters
            .as_chunks::<BINS>()
            .0
            .iter()
            .map(|filter| {
                // The lowest filters are narrower than a bin and can be all zeros: no support.
                let first = filter.iter().position(|&weight| weight != 0.0);
                let last = filter.iter().rposition(|&weight| weight != 0.0);
                first
                    .zip(last)
                    .map_or(0..0, |(first, last)| first..last + 1)
            })
            .collect();
        Self {
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(FFT),
            window,
            filters,
            supports,
        }
    }

    /// The normalized features of `pcm` (16 kHz), `frames × MELS` row-major, into `out`.
    /// Returns the frames.
    pub(crate) fn compute(&self, pcm: &[f32], out: &mut Vec<f32>) -> Result<usize, Error> {
        if pcm.len() < MIN_SAMPLES {
            return Err(Error::Request(format!(
                "{} samples is too short: at least {MIN_SAMPLES}",
                pcm.len()
            )));
        }
        let frames = pcm.len() / HOP;
        out.clear();
        out.resize(frames * MELS, 0.0);
        let padded = emphasized(pcm);
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        for (frame, row) in out.as_chunks_mut::<MELS>().0.iter_mut().enumerate() {
            let samples = &padded[frame * HOP..frame * HOP + FFT];
            for (sample, (value, weight)) in input.iter_mut().zip(samples.iter().zip(&self.window))
            {
                *sample = value * weight;
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("the buffers come from the plan");
            self.log_mel(&spectrum, row);
        }
        normalize(out, frames);
        Ok(frames)
    }

    fn log_mel(&self, spectrum: &[Complex<f32>], row: &mut [f32]) {
        let mut power = [0.0f32; BINS];
        for (slot, bin) in power.iter_mut().zip(spectrum) {
            *slot = bin.norm_sqr();
        }
        let filters = self
            .filters
            .as_chunks::<BINS>()
            .0
            .iter()
            .zip(&self.supports);
        for (energy, (filter, support)) in row.iter_mut().zip(filters) {
            let bins = power[support.clone()].iter().zip(&filter[support.clone()]);
            let mel: f32 = bins.map(|(level, weight)| level * weight).sum();
            *energy = (mel + LOG_GUARD).ln();
        }
    }
}

/// `p.window`, the Hann window centred in `FFT` samples, and `p.mel`, the Slaney filterbank
/// `[MELS, BINS]`.
impl Load for Frontend {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let mut scope = Scope::new(store, prefix);
        let window: Vector = scope.load("window", FFT)?;
        let mel: Table = scope.load("mel", [MELS, BINS])?;
        Ok(Self::new(window.values().to_vec(), mel.dequantize()))
    }
}

/// The pre-emphasized recording with `FFT / 2` zeros on each side, so frame `t`'s window
/// starts at sample `t · HOP`.
fn emphasized(pcm: &[f32]) -> Vec<f32> {
    let mut padded = vec![0.0; pcm.len() + FFT];
    let signal = &mut padded[FFT / 2..FFT / 2 + pcm.len()];
    signal[0] = pcm[0];
    for (index, sample) in signal.iter_mut().enumerate().skip(1) {
        *sample = pcm[index] - PREEMPHASIS * pcm[index - 1];
    }
    padded
}

/// Each mel bin minus its mean over the frames, over its unbiased standard deviation.
fn normalize(features: &mut [f32], frames: usize) {
    let mut sums = [0.0f64; MELS];
    for row in features.as_chunks::<MELS>().0 {
        for (sum, &value) in sums.iter_mut().zip(row) {
            *sum += f64::from(value);
        }
    }
    let means = sums.map(|sum| sum / frames as f64);
    let mut variances = [0.0f64; MELS];
    for row in features.as_chunks::<MELS>().0 {
        for ((variance, &value), &mean) in variances.iter_mut().zip(row).zip(&means) {
            *variance += (f64::from(value) - mean).powi(2);
        }
    }
    let mean_f32 = means.map(|mean| mean as f32);
    let scale = (frames - 1) as f64;
    let denominators = variances.map(|var| (var / scale).sqrt() as f32 + DEVIATION_GUARD);
    for row in features.as_chunks_mut::<MELS>().0 {
        for ((value, &mean), &denom) in row.iter_mut().zip(&mean_f32).zip(&denominators) {
            *value = (*value - mean) / denom;
        }
    }
}
