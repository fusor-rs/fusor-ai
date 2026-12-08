//! The inverse short-time Fourier transform of a neural vocoder head, streamed frame by frame.
//!
//! `Istft::frame` turns one position's log-magnitude and phase (`n_fft / 2 + 1` bins each)
//! into a windowed time frame (`irfft` with `1/n` scaling, as `torch.fft.irfft`). `OverlapAdd`
//! adds frames at `hop` intervals and divides by the summed squared window, dropping
//! `(n_fft − hop) / 2` samples at both ends ("same" padding, as Vocos' `ISTFT`). A sample is
//! final once the frame starting at or before it is the last that can reach it, so `emit_ready`
//! streams exactly what a one-shot transform of the whole sequence would give.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner};

pub struct Istft {
    window: Vec<f32>,
    fft: Arc<dyn ComplexToReal<f32>>,
}

/// One thread's buffers for `Istft::frame`.
pub struct FftScratch {
    input: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    output: Vec<f32>,
}

impl Istft {
    /// The transform for frames of `window.len()` samples.
    pub fn new(window: Vec<f32>) -> Self {
        let fft = RealFftPlanner::<f32>::new().plan_fft_inverse(window.len());
        Self { window, fft }
    }

    pub fn n_fft(&self) -> usize {
        self.window.len()
    }

    pub fn bins(&self) -> usize {
        self.n_fft() / 2 + 1
    }

    /// The overlap-add of this transform's frames at `hop` intervals, `(n_fft − hop) / 2` samples
    /// dropped at both ends ("same" padding).
    pub fn overlap_add(&self, hop: usize) -> OverlapAdd {
        let pad = (self.n_fft() - hop) / 2;
        self.overlap_add_padded(hop, (pad, self.n_fft() - pad))
    }

    /// The overlap-add of this transform's frames at `hop` intervals as `torch.istft` with
    /// `center=True` and a length of `hop` per frame: `n_fft / 2` samples dropped at the start,
    /// the output ending `n_fft / 2` samples after the last frame's start plus `hop`.
    pub fn centered_overlap_add(&self, hop: usize) -> OverlapAdd {
        let pad = self.n_fft() / 2;
        self.overlap_add_padded(hop, (pad, pad + hop))
    }

    fn overlap_add_padded(&self, hop: usize, (pad, tail): (usize, usize)) -> OverlapAdd {
        OverlapAdd {
            window: self.window.clone(),
            hop,
            pad,
            tail,
            frames: 0,
            sum: Vec::new(),
            envelope: Vec::new(),
            head: 0,
            base: 0,
        }
    }

    pub fn scratch(&self) -> FftScratch {
        FftScratch {
            input: vec![Complex::default(); self.bins()],
            scratch: vec![Complex::default(); self.fft.get_scratch_len()],
            output: vec![0.0; self.n_fft()],
        }
    }

    /// `out = irfft(m · e^{iφ}) · window`, with `m = min(e^{log_magnitude}, max_magnitude)`.
    pub fn frame(
        &self,
        polar: (&[f32], &[f32]),
        max_magnitude: f32,
        scratch: &mut FftScratch,
        out: &mut [f32],
    ) {
        let (log_magnitude, phase) = polar;
        let bins = scratch.input.iter_mut().zip(log_magnitude).zip(phase);
        for ((bin, &level), &angle) in bins {
            let magnitude = level.exp().min(max_magnitude);
            *bin = Complex::new(magnitude * angle.cos(), magnitude * angle.sin());
        }
        // The inverse real FFT ignores the imaginary parts of the DC and Nyquist bins, like
        // torch's irfft.
        let last = self.bins() - 1;
        scratch.input[0].im = 0.0;
        scratch.input[last].im = 0.0;
        self.fft
            .process_with_scratch(
                &mut scratch.input,
                &mut scratch.output,
                &mut scratch.scratch,
            )
            .expect("buffer sizes come from the plan");
        let scale = 1.0 / self.n_fft() as f32;
        let samples = out.iter_mut().zip(&scratch.output).zip(&self.window);
        for ((sample, &value), &weight) in samples {
            *sample = value * scale * weight;
        }
    }
}

/// Overlap-add sums and squared-window sums of a stream; index `head` is padded sample `base`.
pub struct OverlapAdd {
    window: Vec<f32>,
    hop: usize,
    /// Padded samples dropped before the first output sample.
    pad: usize,
    /// Where the output ends, counted from the last frame's start.
    tail: usize,
    frames: usize,
    sum: Vec<f32>,
    envelope: Vec<f32>,
    head: usize,
    base: usize,
}

impl OverlapAdd {
    /// Frames added so far (the next frame's position).
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn reset(&mut self) {
        self.frames = 0;
        self.sum.clear();
        self.envelope.clear();
        self.head = 0;
        self.base = 0;
    }

    fn n_fft(&self) -> usize {
        self.window.len()
    }

    /// Adds one windowed frame at the next position.
    pub fn add(&mut self, frame: &[f32]) {
        let start = self.head + self.frames * self.hop - self.base;
        let end = start + self.n_fft();
        if self.sum.len() < end {
            self.sum.resize(end, 0.0);
            self.envelope.resize(end, 0.0);
        }
        for ((offset, &value), &weight) in frame.iter().enumerate().zip(&self.window) {
            self.sum[start + offset] += value;
            self.envelope[start + offset] += weight * weight;
        }
        self.frames += 1;
    }

    /// Appends the samples no later frame can change.
    pub fn emit_ready(&mut self, out: &mut Vec<f32>) {
        self.emit(self.frames * self.hop, out);
    }

    /// Appends the rest, up to the trailing padding.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let Some(last) = self.frames.checked_sub(1) else {
            return;
        };
        self.emit(last * self.hop + self.tail, out);
    }

    /// Appends padded samples `[base, limit)` past the leading padding, normalized by the
    /// envelope, and advances past them (compacting once the dead prefix grows past `4 · n_fft`).
    fn emit(&mut self, limit: usize, out: &mut Vec<f32>) {
        let take = limit - self.base;
        let skip = self.pad.saturating_sub(self.base).min(take);
        let from = self.head + skip;
        let until = self.head + take;
        out.extend(
            self.sum[from..until]
                .iter()
                .zip(&self.envelope[from..until])
                .map(|(sum, env)| sum / env),
        );
        self.head = until;
        self.base = limit;
        if self.head >= 4 * self.n_fft() {
            let kept = self.sum.len() - self.head;
            self.sum.copy_within(self.head.., 0);
            self.sum.truncate(kept);
            self.envelope.copy_within(self.head.., 0);
            self.envelope.truncate(kept);
            self.head = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Istft;

    /// Streaming, frame by frame, gives what the one-shot overlap-add of every frame gives:
    /// `Σ frames / Σ window²` at `hop` intervals, `(n_fft − hop) / 2` samples dropped at each end.
    #[test]
    fn streams_the_one_shot_overlap_add() {
        let (n_fft, hop, count) = (16, 4, 9);
        let window: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n_fft as f32).cos())
            .collect();
        let frames: Vec<Vec<f32>> = (0..count)
            .map(|frame| {
                (0..n_fft)
                    .map(|i| window[i] * ((frame * 7 + i * 3) % 11) as f32)
                    .collect()
            })
            .collect();
        let length = (count - 1) * hop + n_fft;
        let (mut sum, mut envelope) = (vec![0.0; length], vec![0.0; length]);
        for (index, frame) in frames.iter().enumerate() {
            for (offset, (value, weight)) in frame.iter().zip(&window).enumerate() {
                sum[index * hop + offset] += value;
                envelope[index * hop + offset] += weight * weight;
            }
        }
        let pad = (n_fft - hop) / 2;
        let expected: Vec<f32> = (pad..length - pad)
            .map(|at| sum[at] / envelope[at])
            .collect();
        let mut overlap = Istft::new(window).overlap_add(hop);
        let mut streamed = Vec::new();
        for frame in &frames {
            overlap.add(frame);
            overlap.emit_ready(&mut streamed);
        }
        overlap.finish(&mut streamed);
        assert_eq!(streamed, expected);
    }
}
