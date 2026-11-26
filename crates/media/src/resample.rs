//! Audio resampled as torchaudio's `Resample` (`sinc_interp_hann`) resamples it: the rates reduced
//! by their greatest common divisor to `from` and `to`, each of the `to` phases a windowed-sinc
//! filter of `2 · width + from` taps (computed in f64 and rounded to f32, as the transform caches
//! it), output sample `n · to + i` the dot of phase `i` with the input from `n · from − width`
//! (zeros outside the signal), `⌈to · len / from⌉` samples in all.
//!
//! A `Stream` takes the input in pieces and gives each output sample once every input it reads
//! has arrived, so pieces give the samples the whole signal gives. Most of a phase's taps are
//! exactly zero in f32; a phase keeps only its run of the others.

use std::f64::consts::PI;

use kernels::dot_f32;

pub struct Resampler {
    from: usize,
    to: usize,
    /// Input samples before a block's own in its window.
    width: usize,
    /// Each of the `to` phases' taps that are not zero (whole runs of 4 from a multiple of 4,
    /// so that each tap keeps its lane in `dot_f32`'s sums), and where they start.
    phases: Vec<(usize, Vec<f32>)>,
}

impl Resampler {
    /// From `from_rate` to `to_rate` Hz, the filter reaching `lowpass_width` zero crossings of
    /// the sinc, its cutoff `rolloff` times the lower rate's Nyquist frequency.
    pub fn new(from_rate: u32, to_rate: u32, lowpass_width: usize, rolloff: f64) -> Self {
        let divisor = gcd(from_rate, to_rate);
        let (from, to) = ((from_rate / divisor) as usize, (to_rate / divisor) as usize);
        let base = from.min(to) as f64 * rolloff;
        let width = (lowpass_width as f64 * from as f64 / base).ceil() as usize;
        let taps = 2 * width + from;
        let crossings = lowpass_width as f64;
        let mut phases = Vec::with_capacity(to);
        for phase in 0..to {
            let mut kernel = Vec::with_capacity(taps);
            // torchaudio divides the phase in f32 and adds the taps' offsets in f64.
            let shift = f64::from(-(phase as f32) / to as f32);
            for tap in 0..taps {
                let offset = (tap as f64 - width as f64) / from as f64;
                let time = ((shift + offset) * base).clamp(-crossings, crossings);
                let window = (time * PI / crossings / 2.0).cos().powi(2);
                let angle = time * PI;
                let sinc = if angle == 0.0 {
                    1.0
                } else {
                    angle.sin() / angle
                };
                kernel.push((sinc * window * (base / from as f64)) as f32);
            }
            phases.push(nonzero(&kernel));
        }
        Self {
            from,
            to,
            width,
            phases,
        }
    }

    fn taps(&self) -> usize {
        2 * self.width + self.from
    }

    /// The whole signal resampled.
    pub fn resample(&self, input: &[f32]) -> Vec<f32> {
        let mut stream = self.stream();
        let mut out = Vec::new();
        self.push(&mut stream, input, &mut out);
        self.finish(&mut stream, &mut out);
        out
    }

    /// A signal to resample in pieces.
    pub fn stream(&self) -> Stream {
        Stream {
            padded: vec![0.0; self.width],
            base: 0,
            pushed: 0,
            blocks: 0,
        }
    }

    /// Takes `input` after what `stream` took before; appends the samples now final to `out`.
    pub fn push(&self, stream: &mut Stream, input: &[f32], out: &mut Vec<f32>) {
        stream.padded.extend_from_slice(input);
        stream.pushed += input.len();
        let available = stream.base + stream.padded.len();
        let ready = (available + self.from).saturating_sub(self.taps()) / self.from;
        self.emit(stream, ready, out);
    }

    /// The end of `stream`'s signal: appends the rest, `⌈to · len / from⌉` samples in all. The
    /// blocks `push` emitted all end within them, so the excess is the last block's.
    pub fn finish(&self, stream: &mut Stream, out: &mut Vec<f32>) {
        let total = (self.to * stream.pushed).div_ceil(self.from);
        let padded = stream.padded.len() + self.width + self.from;
        stream.padded.resize(padded, 0.0);
        self.emit(stream, total.div_ceil(self.to), out);
        out.truncate(out.len() - (stream.blocks * self.to - total));
    }

    /// Appends `stream`'s blocks up to `end`, then drops the input no later block reads.
    fn emit(&self, stream: &mut Stream, end: usize, out: &mut Vec<f32>) {
        let taps = self.taps();
        for block in stream.blocks..end {
            let start = block * self.from - stream.base;
            let window = &stream.padded[start..start + taps];
            for (offset, phase) in &self.phases {
                out.push(dot_f32(phase, &window[*offset..*offset + phase.len()]));
            }
        }
        stream.blocks = stream.blocks.max(end);
        let keep_from = stream.blocks * self.from;
        if keep_from > stream.base {
            stream.padded.drain(..keep_from - stream.base);
            stream.base = keep_from;
        }
    }
}

/// A signal on its way through a `Resampler`: the input from padded sample `base` on (the
/// signal behind `width` zeros), the samples taken and the blocks of `to` outputs emitted.
pub struct Stream {
    padded: Vec<f32>,
    base: usize,
    pushed: usize,
    blocks: usize,
}

/// `kernel`'s taps from the first nonzero's run of 4 to the last's, and where they start: the
/// taps left out are zeros, whole runs of 4 that `dot_f32` adds into each lane, and the tail it
/// adds after them, all zero products.
fn nonzero(kernel: &[f32]) -> (usize, Vec<f32>) {
    // A phase of zeros keeps no taps.
    let first = kernel.iter().position(|&tap| tap != 0.0).unwrap_or(0);
    let last = kernel
        .iter()
        .rposition(|&tap| tap != 0.0)
        .map_or(0, |last| last + 1);
    let start = first / 4 * 4;
    let end = last.next_multiple_of(4).min(kernel.len() / 4 * 4).max(last);
    (start, kernel[start..end].to_vec())
}

fn gcd(first: u32, second: u32) -> u32 {
    if second == 0 {
        first
    } else {
        gcd(second, first % second)
    }
}
