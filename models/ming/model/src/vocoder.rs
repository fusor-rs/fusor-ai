//! The VAE decoder as a streaming vocoder: latents in, 44.1 kHz samples out, equal
//! to the reference's one-shot `AudioVAE.decode` of the whole utterance.
//!
//! Per latent frame `i`: `h_i = fc1(latent_i)`, linear upsampling ×4 (`align_corners=False`)
//! gives positions `4i + j` from `h_{i−1}, h_i, h_{i+1}` with edge clamping, so a frame's last two
//! positions wait for the next frame; the Qwen2 backbone attends over a 64-position window;
//! `head.out` gives `log|S|` and phase for 1765 bins, and `blocks::istft` turns each position into
//! 882 new samples (`n_fft` 3528, "same" padding), streaming exactly what the one-shot decode
//! gives.

use blocks::istft::{FftScratch, Istft, OverlapAdd};
use blocks::lm::Decoder;
use blocks::transformer::{Buffers, KvCache, Mask, Span};
use bundle::{Load, Scope, Store};
use kernels::{
    BLOCK, Input, Linear, MatrixStorage, Quantized, QuantizedRows, Vector, quantize_rows,
};
use team::{Ctx, PerThread, SharedBuf, Team};

use crate::flow_head::LATENT;
use crate::model::{HIDDEN, QWEN2_SHAPE};

const HOP: usize = 882;
const UPSAMPLE: usize = 4;
/// Samples per latent frame (80 ms at 44.1 kHz), and of an iSTFT frame.
pub const FRAME_SAMPLES: usize = UPSAMPLE * HOP;
const WINDOW: usize = 64;
/// Ring slots: the window plus one call's positions, rounded up.
const RING: usize = 128;
const MAX_MAGNITUDE: f32 = 100.0;
/// Column granularity of the spectrum split: its `2 · bins` columns are even, not a multiple of
/// `COLUMN_ALIGN`.
const SPECTRUM_ALIGN: usize = 2;
/// `(weight of h_{i−1}, weight of h_i)` for positions `4i + 0, 4i + 1` …
const EARLY: [(f32, f32); 2] = [(0.375, 0.625), (0.125, 0.875)];
/// … and for positions `4(i−1) + 2, 4(i−1) + 3`, which needed `h_i`.
const LATE: [(f32, f32); 2] = [(0.875, 0.125), (0.625, 0.375)];
/// A frame after the first completes the previous frame's last two positions and starts its own.
const LATE_THEN_EARLY: [(f32, f32); 4] = [LATE[0], LATE[1], EARLY[0], EARLY[1]];

pub(crate) struct Vocoder {
    fc1: Linear,
    qwen2: Decoder,
    head: Linear,
    istft: Istft,
}

/// One utterance's decoding state.
pub(crate) struct VocoderState {
    cache: KvCache,
    buffers: Buffers,
    normed: SharedBuf,
    quants: SharedBuf<i8>,
    scales: SharedBuf<f32>,
    corrections: SharedBuf<i32>,
    spectrum: SharedBuf,
    frames: SharedBuf,
    fft_scratch: PerThread<FftScratch>,
    row_norm: PerThread<Vec<f32>>,
    fc1_quant: QuantizedRows,
    current: Vec<f32>,
    previous: Vec<f32>,
    has_previous: bool,
    overlap: OverlapAdd,
}

impl VocoderState {
    pub(crate) fn new(vocoder: &Vocoder, threads: usize) -> Self {
        let istft = &vocoder.istft;
        let head_values = UPSAMPLE * HIDDEN;
        let head_groups = head_values.div_ceil(BLOCK);
        Self {
            cache: KvCache::new(QWEN2_SHAPE, RING),
            buffers: QWEN2_SHAPE.buffers(UPSAMPLE, threads),
            normed: SharedBuf::new(head_values),
            quants: SharedBuf::new(head_values),
            scales: SharedBuf::new(head_groups),
            corrections: SharedBuf::new(head_groups),
            spectrum: SharedBuf::new(UPSAMPLE * 2 * istft.bins()),
            frames: SharedBuf::new(UPSAMPLE * istft.n_fft()),
            fft_scratch: PerThread::new(threads, || istft.scratch()),
            row_norm: PerThread::new(threads, || vec![0.0; HIDDEN]),
            fc1_quant: QuantizedRows::default(),
            current: vec![0.0; HIDDEN],
            previous: vec![0.0; HIDDEN],
            has_previous: false,
            overlap: istft.overlap_add(HOP),
        }
    }

    /// Forgets the utterance (the KV ring needs no clearing: positions restart at 0 and every
    /// slot is written before it is read).
    pub(crate) fn reset(&mut self) {
        self.has_previous = false;
        self.overlap.reset();
    }
}

impl Vocoder {
    /// Adds one latent frame; appends the samples that became final to `out`.
    pub(crate) fn push(
        &self,
        team: &Team,
        state: &mut VocoderState,
        latent: &[f32],
        out: &mut Vec<f32>,
    ) {
        self.fc1
            .apply(latent, &mut state.fc1_quant, &mut state.current);
        // The first frame clamps h_{−1} to h_0 and has no earlier positions to complete.
        let weights = if state.has_previous {
            &LATE_THEN_EARLY[..]
        } else {
            state.previous.copy_from_slice(&state.current);
            state.has_previous = true;
            &EARLY[..]
        };
        let hidden = state.buffers.hidden.get_mut();
        for (row, &(previous_weight, current_weight)) in weights.iter().enumerate() {
            let dst = &mut hidden[row * HIDDEN..(row + 1) * HIDDEN];
            for ((slot, &prev), &curr) in dst.iter_mut().zip(&state.previous).zip(&state.current) {
                *slot = previous_weight * prev + current_weight * curr;
            }
        }
        self.run_rows(team, state, weights.len());
        std::mem::swap(&mut state.previous, &mut state.current);
        state.overlap.emit_ready(out);
    }

    /// Flushes the last frame's two positions (h_T clamped to h_{T−1}) and the tail.
    pub(crate) fn finish(&self, team: &Team, state: &mut VocoderState, out: &mut Vec<f32>) {
        if !state.has_previous {
            return;
        }
        state.has_previous = false;
        let hidden = state.buffers.hidden.get_mut();
        for row in 0..LATE.len() {
            hidden[row * HIDDEN..(row + 1) * HIDDEN].copy_from_slice(&state.previous);
        }
        self.run_rows(team, state, LATE.len());
        state.overlap.finish(out);
    }

    /// Runs `rows` upsampled positions already in `buffers.hidden` through the backbone, the
    /// head and the inverse STFT, then overlap-adds them.
    fn run_rows(&self, team: &Team, state: &mut VocoderState, rows: usize) {
        let span = Span {
            rows,
            first: state.overlap.frames(),
            mask: Mask::Window(WINDOW),
        };
        let shared = &*state;
        team.run(|ctx| {
            self.qwen2
                .body
                .forward(ctx, &shared.cache, &shared.buffers, span);
            self.prepare_spectrum(ctx, shared, rows);
            ctx.barrier();
            self.spectrum(ctx, shared, rows);
            ctx.barrier();
            self.frames(ctx, shared, rows);
        });
        let n_fft = self.istft.n_fft();
        for frame in state.frames.read()[..rows * n_fft].chunks_exact(n_fft) {
            state.overlap.add(frame);
        }
    }

    /// Norms and quantizes this thread's rows of `buffers.hidden` once for `self.head`.
    fn prepare_spectrum(&self, ctx: &Ctx, state: &VocoderState, rows: usize) {
        let storage = self.head.matrix().storage;
        let row_norm = state.row_norm.get(ctx);
        for row in ctx.split(rows, 1) {
            let values = row * HIDDEN..(row + 1) * HIDDEN;
            match storage {
                MatrixStorage::F32(_) => {
                    self.qwen2
                        .final_norm(&state.buffers, row, state.normed.part(values));
                }
                MatrixStorage::Quant { format, .. } => {
                    self.qwen2.final_norm(&state.buffers, row, row_norm);
                    let group = format.group();
                    let groups = values.start / group..values.end / group;
                    quantize_rows(
                        row_norm,
                        format,
                        state.quants.part(values),
                        state.scales.part(groups.clone()),
                        state.corrections.part(groups),
                    );
                }
            }
        }
    }

    /// `spectrum[row, cols] = head(norm(hidden[row]))` for this thread's columns.
    fn spectrum(&self, ctx: &Ctx, state: &VocoderState, rows: usize) {
        let width = 2 * self.istft.bins();
        let len = rows * HIDDEN;
        let input = match self.head.matrix().storage {
            MatrixStorage::F32(_) => Input::F32(&state.normed.read()[..len]),
            MatrixStorage::Quant { format, .. } => {
                let groups = len / format.group();
                Input::Quant(Quantized {
                    format,
                    quants: &state.quants.read()[..len],
                    scales: &state.scales.read()[..groups],
                    corrections: &state.corrections.read()[..groups],
                })
            }
        };
        let cols = ctx.split(width, SPECTRUM_ALIGN);
        self.head.project(&input, cols, |row, col, value| {
            state.spectrum.set(row * width + col, value);
        });
    }

    /// The time frames of this thread's rows of `spectrum`.
    fn frames(&self, ctx: &Ctx, state: &VocoderState, rows: usize) {
        let (bins, n_fft) = (self.istft.bins(), self.istft.n_fft());
        let spectrum = state.spectrum.read();
        for row in ctx.split(rows, 1) {
            let polar = spectrum[row * 2 * bins..(row + 1) * 2 * bins].split_at(bins);
            let frame = state.frames.part(row * n_fft..(row + 1) * n_fft);
            let scratch = state.fft_scratch.get(ctx);
            self.istft.frame(polar, MAX_MAGNITUDE, scratch, frame);
        }
    }
}

/// `p.fc1`, the Qwen2 backbone under `p`, `p.head` and the iSTFT window `p.window`.
impl Load for Vocoder {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, bundle::Error> {
        let mut scope = Scope::new(store, prefix);
        let window: Vector = scope.load("window", FRAME_SAMPLES)?;
        let istft = Istft::new(window.values().to_vec());
        Ok(Self {
            fc1: scope.load("fc1", [HIDDEN, LATENT])?,
            head: scope.load("head", [2 * istft.bins(), HIDDEN])?,
            qwen2: Decoder::load(store, prefix, QWEN2_SHAPE)?,
            istft,
        })
    }
}
