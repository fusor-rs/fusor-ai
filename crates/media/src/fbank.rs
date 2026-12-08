//! Log mel filterbanks as Kaldi computes them (`torchaudio.compliance.kaldi.fbank` with no dither,
//! `snip_edges`, and SeamlessM4T's feature extractor, which computes the same in f64): frames of
//! `frame` samples every `shift`, each with its mean removed, pre-emphasized by 0.97 (its first
//! sample by itself), windowed, zero-padded to a power of two, its power spectrum through `mels`
//! triangular filters spaced evenly on Kaldi's mel scale (`1127 · ln(1 + f / 700)`) from `low_hz`
//! to the Nyquist frequency, and the log of each energy (floored at f32's epsilon). Computed in
//! f32.
//!
//! `stacked` standardizes such energies and stacks consecutive frames, as SeamlessM4T's feature
//! extractor (w2v-BERT 2.0's input) does.

use std::sync::Arc;

use kernels::{dot_f32, numpy};
use realfft::{RealFftPlanner, RealToComplex};

use crate::mel::sparse_filter;

const PREEMPHASIS: f32 = 0.97;
const HAMMING_ALPHA: f64 = 0.54;
const HAMMING_BETA: f64 = 0.46;
/// Kaldi's Povey window: the Hann window to this power.
const POVEY_POWER: f64 = 0.85;
/// Added to each mel's variance before its square root (SeamlessM4T's feature extractor).
const VARIANCE_FLOOR: f32 = 1e-7;
/// What `stacked` pads the last row's missing frames with (SeamlessM4T's `padding_value`).
const STACK_PADDING: f32 = 1.0;
/// Kaldi's mel scale: `MEL_SCALE · ln(1 + f / MEL_BREAK)`.
const MEL_SCALE: f32 = 1127.0;
const MEL_BREAK: f32 = 700.0;

/// Kaldi's frame windows, symmetric (their last sample mirrors their first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    Hamming,
    /// The Hann window to the power 0.85.
    Povey,
}

impl Window {
    fn weight(self, angle: f64) -> f64 {
        match self {
            Window::Hamming => HAMMING_ALPHA - HAMMING_BETA * angle.cos(),
            Window::Povey => (0.5 - 0.5 * angle.cos()).powf(POVEY_POWER),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub sample_rate: u32,
    /// Samples of a frame.
    pub frame: usize,
    /// Samples from one frame's start to the next's.
    pub shift: usize,
    pub mels: usize,
    /// The lowest filter's lower edge.
    pub low_hz: f32,
    pub window: Window,
}

pub struct Fbank {
    shape: Shape,
    window: Vec<f32>,
    /// Each mel filter's 4-aligned nonzero `(start, weights)` span.
    filters: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Fbank {
    pub fn new(shape: Shape) -> Self {
        let padded = shape.frame.next_power_of_two();
        let last = (shape.frame - 1) as f64;
        let window = (0..shape.frame)
            .map(|n| shape.window.weight(std::f64::consts::TAU * n as f64 / last) as f32)
            .collect();
        Self {
            filters: filters(&shape, padded),
            window,
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(padded),
            shape,
        }
    }

    /// Frames of a whole clip: `1 + (samples − frame) / shift` of them.
    pub fn frames(&self, samples: usize) -> usize {
        samples
            .checked_sub(self.shape.frame)
            .map_or(0, |rest| 1 + rest / self.shape.shift)
    }

    /// The log filterbank energies of `samples`, `frames × mels`, frame-major.
    pub fn compute(&self, samples: &[f32]) -> Vec<f32> {
        let Shape {
            frame, shift, mels, ..
        } = self.shape;
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0; spectrum.len()];
        let mut out = Vec::with_capacity(self.frames(samples.len()) * mels);
        for start in (0..self.frames(samples.len())).map(|index| index * shift) {
            let values = &samples[start..start + frame];
            let mean = values.iter().sum::<f32>() / frame as f32;
            input.fill(0.0);
            for (index, slot) in input[..frame].iter_mut().enumerate() {
                let previous = values[index.saturating_sub(1)] - mean;
                *slot = (values[index] - mean - PREEMPHASIS * previous) * self.window[index];
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("buffer sizes come from the plan");
            for (power, bin) in power.iter_mut().zip(&spectrum) {
                *power = bin.norm_sqr();
            }
            for (start, filter) in &self.filters {
                let energy = if filter.is_empty() {
                    0.0
                } else {
                    dot_f32(filter, &power[*start..*start + filter.len()])
                };
                out.push(energy.max(f32::EPSILON).ln());
            }
        }
        out
    }
}

/// `energies` (`frames × mels`, frame-major) standardized per mel over the frames (zero mean,
/// unit variance with Bessel's correction, as NumPy computes them in f32), then `stride`
/// consecutive frames to a row: `⌈frames / stride⌉ × stride · mels`, the last row's missing
/// frames padded with 1.
///
/// # Panics
/// With fewer than two frames.
pub fn stacked(energies: &[f32], mels: usize, stride: usize) -> Vec<f32> {
    let frames = energies.len() / mels;
    assert!(frames > 1, "a variance needs two frames");
    let (mut column, mut squares) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
    let mut out = vec![STACK_PADDING; frames.div_ceil(stride) * stride * mels];
    for mel in 0..mels {
        column.clear();
        column.extend(energies.iter().skip(mel).step_by(mels));
        let mean = numpy::sum::<f32>(&column) / frames as f32;
        squares.clear();
        squares.extend(column.iter().map(|value| (value - mean) * (value - mean)));
        let variance = numpy::sum::<f32>(&squares) / (frames - 1) as f32;
        let deviation = (variance + VARIANCE_FLOOR).sqrt();
        for (frame, value) in column.iter().enumerate() {
            out[frame * mels + mel] = (value - mean) / deviation;
        }
    }
    out
}

/// Per triangular filter, its 4-aligned nonzero `(start, weights)` span, the Nyquist bin zero.
fn filters(shape: &Shape, padded: usize) -> Vec<(usize, Vec<f32>)> {
    let mel = |hz: f32| MEL_SCALE * (1.0 + hz / MEL_BREAK).ln();
    let nyquist = shape.sample_rate as f32 / 2.0;
    let (low, high) = (mel(shape.low_hz), mel(nyquist));
    let delta = (high - low) / (shape.mels + 1) as f32;
    let bin_width = shape.sample_rate as f32 / padded as f32;
    let bins = padded / 2 + 1;
    let mut row = vec![0.0; bins];
    (0..shape.mels)
        .map(|index| {
            let left = low + index as f32 * delta;
            let center = low + (index + 1) as f32 * delta;
            let right = low + (index + 2) as f32 * delta;
            row.fill(0.0);
            for (bin, weight) in row[..bins - 1].iter_mut().enumerate() {
                let at = mel(bin_width * bin as f32);
                let up = (at - left) / (center - left);
                let down = (right - at) / (right - center);
                *weight = up.min(down).max(0.0);
            }
            sparse_filter(&row)
        })
        .collect()
}
