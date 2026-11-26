//! The multi-resolution iSTFT head (`MultiResISTFTHead`): causal ConvNeXt blocks over the 240 Hz
//! rows, a LayerNorm, then per branch a linear to `n_fft / 2 + 1` log-magnitudes (clamped at
//! ln 100) and as many phases, synthesized by a centered inverse STFT at the shared hop; a
//! zero-phase FIR mixer of the two branches (`MIXER_TAPS` taps, as many samples of look-ahead
//! as of history) makes the 44,160 Hz signal, resampled to 44,100 Hz as torchaudio's
//! `Resample(44160, 44100, lowpass_filter_width=16, rolloff=0.99)` does.
//!
//! Tensors under `codec.head`: `blocks.{b}…` (`blocks::convnext`), `norm`, `outs.{branch}`,
//! `mixer` (`[branches, taps]`).

use blocks::convnext;
use blocks::istft::{FftScratch, Istft, OverlapAdd};
use blocks::norm::LayerNorm;
use bundle::{Error, Load, Scope, Store};
use kernels::conv::{Patches, project_rows};
use kernels::{DOTS, Linear, Table, dot_f32_many};
use media::resample::{self, Resampler};
use team::{Ctx, PerThread, SharedBuf};

use super::latent::{CONVNEXT_EPS, CONVNEXT_KERNEL};
use super::{BRANCHES, Chain, ChainStream, HEAD_BLOCKS, MAX_CHUNK, rows_per_frame};
use crate::model::SAMPLE_RATE;

const WIDTH: usize = 768;
const HIDDEN: usize = 2048;
/// Each branch's FFT size: 4 and 12 hops.
const N_FFTS: [usize; BRANCHES] = [736, 2208];
/// Samples per row at the internal rate.
const HOP: usize = 184;
const INTERNAL_RATE: u32 = 44_160;
const MAX_MAGNITUDE: f32 = 100.0;
const MIXER_TAPS: usize = 127;
/// The mixer's samples of look-ahead (and of history).
const MIXER_REACH: usize = (MIXER_TAPS - 1) / 2;
const RESAMPLER_WIDTH: usize = 16;
const RESAMPLER_ROLLOFF: f64 = 0.99;
/// Rows of the head per call: every stage's rows per frame, the last stage's.
const ROWS: usize = MAX_CHUNK * rows_per_frame(super::STAGES.len() - 1);

pub(super) struct Head {
    blocks: Chain,
    norm: LayerNorm,
    outs: Vec<Linear>,
    /// `[branches, taps]`.
    mixer: Vec<f32>,
    istfts: [Istft; BRANCHES],
    resampler: Resampler,
}

pub(super) struct Stream {
    chain: ChainStream,
    normed: SharedBuf,
    /// Each branch's log-magnitudes and phases, `rows × (n_fft + 2)`.
    spectra: [SharedBuf; BRANCHES],
    /// Each branch's windowed frames, `rows × n_fft`.
    frames: [SharedBuf; BRANCHES],
    ffts: PerThread<[FftScratch; BRANCHES]>,
    overlaps: [OverlapAdd; BRANCHES],
    /// Each branch's samples the mixer has yet to reach past, from sample `mixed − MIXER_REACH`.
    mixing: [Vec<f32>; BRANCHES],
    /// Mixed samples emitted.
    mixed: usize,
    /// Rows synthesized.
    rows: usize,
    resampling: resample::Stream,
    internal: Vec<f32>,
}

impl Load for Head {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let shape = convnext::Shape {
            channels: WIDTH,
            kernel: CONVNEXT_KERNEL,
            hidden: HIDDEN,
            norm_eps: CONVNEXT_EPS,
        };
        let blocks = Chain::load(store, &format!("{prefix}.blocks"), (HEAD_BLOCKS, shape))?;
        let outs = N_FFTS
            .iter()
            .enumerate()
            .map(|(branch, n_fft)| {
                let name = format!("{prefix}.outs.{branch}");
                Linear::load(store, &name, [n_fft + 2, WIDTH])
            })
            .collect::<Result<_, Error>>()?;
        let mut scope = Scope::new(store, prefix);
        let mixer: Table = scope.load("mixer", [BRANCHES, MIXER_TAPS])?;
        Ok(Self {
            blocks,
            norm: scope.load("norm", WIDTH)?,
            outs,
            mixer: mixer.dequantize(),
            istfts: N_FFTS.map(|n_fft| Istft::new(hann(n_fft))),
            resampler: Resampler::new(
                INTERNAL_RATE,
                SAMPLE_RATE,
                RESAMPLER_WIDTH,
                RESAMPLER_ROLLOFF,
            ),
        })
    }
}

/// The periodic Hann window of `len` samples.
fn hann(len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let angle = std::f64::consts::TAU * index as f64 / len as f64;
            (0.5 - 0.5 * angle.cos()) as f32
        })
        .collect()
}

impl Head {
    pub(super) fn stream(&self, threads: usize) -> Stream {
        Stream {
            chain: self.blocks.stream(ROWS, threads),
            normed: SharedBuf::new(ROWS * WIDTH),
            spectra: N_FFTS.map(|n_fft| SharedBuf::new(ROWS * (n_fft + 2))),
            frames: N_FFTS.map(|n_fft| SharedBuf::new(ROWS * n_fft)),
            ffts: PerThread::new(threads, || {
                std::array::from_fn(|branch| self.istfts[branch].scratch())
            }),
            overlaps: std::array::from_fn(|branch| self.istfts[branch].centered_overlap_add(HOP)),
            mixing: std::array::from_fn(|_| vec![0.0; MIXER_REACH]),
            mixed: 0,
            rows: 0,
            resampling: self.resampler.stream(),
            internal: Vec::new(),
        }
    }

    /// Inside a team run: `rows` rows of `input` through the blocks, the norm and the branches'
    /// linears, each row's frames synthesized by this thread's rows; each phase ends with a
    /// barrier.
    pub(super) fn forward(
        &self,
        (ctx, patches): (&Ctx, &mut Patches),
        stream: &Stream,
        (input, rows): (&SharedBuf, usize),
    ) {
        let blocks = self.blocks.forward(ctx, &stream.chain, (input, rows));
        let (blocks, normed) = (blocks.read(), &stream.normed);
        for row in ctx.split(rows, 1) {
            let span = row * WIDTH..(row + 1) * WIDTH;
            self.norm
                .apply(&blocks[span.clone()], CONVNEXT_EPS, normed.part(span));
        }
        ctx.barrier();
        for (out, spectra) in self.outs.iter().zip(&stream.spectra) {
            let width = out.matrix().rows;
            project_rows(
                ctx,
                out,
                (normed.read(), rows),
                patches,
                |row, column, value| {
                    spectra.set(row * width + column, value);
                },
            );
        }
        ctx.barrier();
        let ffts = stream.ffts.get(ctx);
        for row in ctx.split(rows, 1) {
            for (branch, istft) in self.istfts.iter().enumerate() {
                let (n_fft, bins) = (istft.n_fft(), istft.bins());
                let spectrum =
                    &stream.spectra[branch].read()[row * (n_fft + 2)..(row + 1) * (n_fft + 2)];
                let (magnitudes, phases) = spectrum.split_at(bins);
                let frame = stream.frames[branch].part(row * n_fft..(row + 1) * n_fft);
                istft.frame(
                    (magnitudes, phases),
                    MAX_MAGNITUDE,
                    &mut ffts[branch],
                    frame,
                );
            }
        }
        ctx.barrier();
    }

    /// After `forward` of `rows` rows: their frames overlap-added, mixed and resampled, the
    /// samples now final appended to `out`.
    pub(super) fn emit(&self, stream: &mut Stream, rows: usize, out: &mut Vec<f32>) {
        for (branch, overlap) in stream.overlaps.iter_mut().enumerate() {
            let n_fft = N_FFTS[branch];
            let frames = stream.frames[branch].read();
            for row in 0..rows {
                overlap.add(&frames[row * n_fft..(row + 1) * n_fft]);
            }
            overlap.emit_ready(&mut stream.mixing[branch]);
        }
        stream.rows += rows;
        self.mix(stream, out);
    }

    /// The end of the stream: the overlap-adds' tails, the mixer's last samples over zeros past
    /// the signal, the resampler's tail.
    pub(super) fn finish(&self, stream: &mut Stream, out: &mut Vec<f32>) {
        let length = stream.rows * HOP;
        for (overlap, mixing) in stream.overlaps.iter_mut().zip(&mut stream.mixing) {
            overlap.finish(mixing);
            mixing.resize(MIXER_REACH + length - stream.mixed + MIXER_REACH, 0.0);
        }
        self.mix(stream, out);
        self.resampler.finish(&mut stream.resampling, out);
    }

    /// Every mixed sample both branches reach, resampled into `out`.
    fn mix(&self, stream: &mut Stream, out: &mut Vec<f32>) {
        let available = stream.mixing.iter().map(Vec::len).min().unwrap_or(0);
        let outputs = (available + 1).saturating_sub(MIXER_TAPS);
        stream.internal.clear();
        let mut first = 0;
        while first < outputs {
            let count = DOTS.min(outputs - first);
            let mut sums = [0.0; DOTS];
            for (branch, taps) in stream
                .mixing
                .iter()
                .zip(self.mixer.as_chunks::<MIXER_TAPS>().0)
            {
                let windows = std::array::from_fn(|offset| {
                    let start = (first + offset).min(first + count - 1);
                    &branch[start..start + MIXER_TAPS]
                });
                let dots = dot_f32_many(taps, windows);
                for (sum, dot) in sums.iter_mut().zip(dots) {
                    *sum += dot;
                }
            }
            stream.internal.extend_from_slice(&sums[..count]);
            first += count;
        }
        for mixing in &mut stream.mixing {
            mixing.drain(..outputs);
        }
        stream.mixed += outputs;
        self.resampler
            .push(&mut stream.resampling, &stream.internal, out);
    }
}

impl Stream {
    /// The last call's `rows` rows of each branch's spectra appended to `spectra`.
    pub(super) fn trace(&self, rows: usize, spectra: &mut [Vec<f32>; BRANCHES]) {
        for ((branch, n_fft), out) in self.spectra.iter().zip(N_FFTS).zip(spectra) {
            out.extend_from_slice(&branch.read()[..rows * (n_fft + 2)]);
        }
    }
}
