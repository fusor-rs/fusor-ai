//! A lane's codes from its latent and its 44.1 kHz samples (`MossCodec.quantize_dual`): the
//! samples at 16 kHz through SeamlessM4T's filterbanks and w2v-BERT 2.0 (`teacher`), the
//! teacher's frames averaged onto the lane's (`average_ssl_frames`), the semantic encoder and the
//! semantic codebook → code 0; the semantic head's prediction from that code taken from the latent,
//! and each residual codebook quantizing what the ones before it left → codes 1 to 9.
//!
//! A codebook quantizes as DAC's `VectorQuantize`: the row's projection (8 values) normalized,
//! the nearest normalized codebook row (the first of equals), and the projection of the
//! straight-through lookup `z + (code − z)`.

use blocks::w2v_bert;
use bundle::{Error, Load, Scope, Store, load_each};
use kernels::conv::{Patches, project_rows};
use kernels::{Input, Linear};
use media::fbank::{self, Fbank, Window};
use media::resample::Resampler;
use team::{Ctx, PerThread, SharedBuf, Team};

use super::super::latent::{CODEBOOK_WIDTH, Quantizer, SEMANTIC_BLOCK, SEMANTIC_WIDTH};
use super::super::{Chain, LATENT, SEMANTIC_BLOCKS};
use super::{LANE_FRAMES, LANE_SAMPLES};
use crate::model::{CODEBOOKS, Frame, SAMPLE_RATE};

/// The rate the teacher reads.
const TEACHER_RATE: u32 = 16_000;
const RESAMPLER_WIDTH: usize = 6;
const RESAMPLER_ROLLOFF: f64 = 0.99;
/// The samples' scale before the filterbank (16-bit full scale).
const SCALE: f32 = 32_768.0;
const MELS: usize = 80;
/// Filterbank frames a teacher frame stacks.
const STACK: usize = 2;
const FBANK: fbank::Shape = fbank::Shape {
    sample_rate: TEACHER_RATE,
    frame: 400,
    shift: 160,
    mels: MELS,
    low_hz: 20.0,
    window: Window::Povey,
};
const TEACHER: w2v_bert::Shape = w2v_bert::Shape {
    features: STACK * MELS,
    hidden: 1024,
    layers: 16,
    heads: 16,
    feed_forward: 4096,
    kernel: 31,
    left: 64,
    right: 8,
    norm_eps: 1e-5,
};
/// A lane frame's window over the teacher's frames, in lane frames.
const POOL_WINDOW: f32 = 2.0;
/// A projection's floor of norm before it divides (`F.normalize`).
const NORM_FLOOR: f32 = 1e-12;

/// A codebook as the encoder reads it: its input projection and its rows normalized.
struct Codebook {
    input: Linear,
    normalized: Vec<[f32; CODEBOOK_WIDTH]>,
    /// Each normalized row's squared norm.
    squares: Vec<f32>,
    quantizer: Quantizer,
}

pub(super) struct Semantic {
    teacher: w2v_bert::Encoder,
    input: Linear,
    encoder: Chain,
    head: Chain,
    head_out: Linear,
    codebooks: Vec<Codebook>,
    resampler: Resampler,
    fbank: Fbank,
}

/// One lane's semantic activations.
pub(super) struct State {
    teacher: w2v_bert::Buffers,
    /// The teacher's features, `frames × 160`.
    features: Vec<f32>,
    frames: usize,
    /// The teacher's frames averaged onto the lane's, `LANE_FRAMES × 1024`.
    pooled: SharedBuf,
    /// The semantic encoder's input rows.
    rows: SharedBuf,
    /// Code 0's lookups projected: the semantic head's input rows.
    quantized: SharedBuf,
    /// What the codebooks have left of the latent, `LANE_FRAMES × 1024`.
    residual: SharedBuf,
    codes: Vec<Frame>,
    patches: PerThread<Patches>,
    threads: usize,
}

impl Load for Codebook {
    type Shape = usize;

    fn load(store: &mut Store, prefix: &str, width: usize) -> Result<Self, Error> {
        let quantizer = Quantizer::load(store, prefix, width)?;
        let input = Scope::new(store, prefix).load("input", [CODEBOOK_WIDTH, width])?;
        let rows = quantizer.codebook.dequantize();
        let normalized: Vec<[f32; CODEBOOK_WIDTH]> = rows
            .as_chunks::<CODEBOOK_WIDTH>()
            .0
            .iter()
            .map(normalized)
            .collect();
        let squares = normalized.iter().map(square).collect();
        Ok(Self {
            input,
            normalized,
            squares,
            quantizer,
        })
    }
}

impl Load for Semantic {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let mut widths = std::iter::once(SEMANTIC_WIDTH).chain(std::iter::repeat(LATENT));
        let codebooks = load_each(
            store,
            &format!("{prefix}.codebooks"),
            CODEBOOKS,
            |store, name| Codebook::load(store, name, widths.next().expect("a width a codebook")),
        )?;
        let blocks = (SEMANTIC_BLOCKS, SEMANTIC_BLOCK);
        let encoder = Chain::load(store, &format!("{prefix}.semantic.blocks"), blocks)?;
        let head = Chain::load(store, &format!("{prefix}.head.blocks"), blocks)?;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            teacher: scope.load("teacher", TEACHER)?,
            input: scope.load("semantic.input", [SEMANTIC_WIDTH, LATENT])?,
            encoder,
            head,
            head_out: scope.load("head.out", [LATENT, SEMANTIC_WIDTH])?,
            codebooks,
            resampler: Resampler::new(
                SAMPLE_RATE,
                TEACHER_RATE,
                RESAMPLER_WIDTH,
                RESAMPLER_ROLLOFF,
            ),
            fbank: Fbank::new(FBANK),
        })
    }
}

impl State {
    pub(super) fn new(semantic: &Semantic, threads: usize) -> Self {
        // In u64: a lane's samples times the rate pass 2³² (wasm's usize).
        let samples =
            (LANE_SAMPLES as u64 * u64::from(TEACHER_RATE)).div_ceil(u64::from(SAMPLE_RATE));
        let frames = semantic.fbank.frames(samples as usize).div_ceil(STACK);
        Self {
            teacher: w2v_bert::Buffers::new(TEACHER, frames, threads),
            features: Vec::new(),
            frames,
            pooled: SharedBuf::new(LANE_FRAMES * LATENT),
            rows: SharedBuf::new(LANE_FRAMES * SEMANTIC_WIDTH),
            quantized: SharedBuf::new(LANE_FRAMES * SEMANTIC_WIDTH),
            residual: SharedBuf::new(LANE_FRAMES * LATENT),
            codes: vec![[0; CODEBOOKS]; LANE_FRAMES],
            patches: PerThread::new(threads, Patches::default),
            threads,
        }
    }

    /// The teacher's features of the last lane, `frames × 160`.
    pub(super) fn features(&self) -> &[f32] {
        &self.features
    }

    /// The teacher's output of the last lane, `frames × 1024`.
    pub(super) fn teacher(&self) -> &[f32] {
        &self.teacher.hidden()[..self.frames * TEACHER.hidden]
    }

    /// The teacher's frames averaged onto the last lane's.
    pub(super) fn pooled(&self) -> &[f32] {
        self.pooled.read()
    }

    /// The last lane's codes, a frame per lane frame.
    pub(super) fn codes(&self) -> &[Frame] {
        &self.codes
    }
}

impl Semantic {
    /// The teacher over the lane's 44.1 kHz samples (`LANE_SAMPLES`).
    pub(super) fn teacher(&self, team: &Team, state: &mut State, lane: &[f32]) {
        let resampled = self.resampler.resample(lane);
        let scaled: Vec<f32> = resampled.iter().map(|sample| sample * SCALE).collect();
        state.features = fbank::stacked(&self.fbank.compute(&scaled), MELS, STACK);
        let state = &*state;
        team.run(|ctx| {
            let features = (state.features.as_slice(), state.frames);
            self.teacher.forward(ctx, &state.teacher, features);
        });
    }

    /// The lane's codes from its latent (`LANE_FRAMES × 1024`), after `teacher`.
    pub(super) fn codes(&self, team: &Team, state: &mut State, latent: &[f32]) {
        let encoder = self.encoder.stream(LANE_FRAMES, state.threads);
        let head = self.head.stream(LANE_FRAMES, state.threads);
        let codes = SharedBuf::<u32>::new(LANE_FRAMES * CODEBOOKS);
        let state_ref = &*state;
        team.run(|ctx| {
            pool(ctx, state_ref.teacher(), &state_ref.pooled);
            let patches = state_ref.patches.get(ctx);
            let rows = &state_ref.rows;
            project_rows(
                ctx,
                &self.input,
                (state_ref.pooled.read(), LANE_FRAMES),
                patches,
                |row, col, value| {
                    rows.set(row * SEMANTIC_WIDTH + col, value);
                },
            );
            ctx.barrier();
            let semantic = self.encoder.forward(ctx, &encoder, (rows, LANE_FRAMES));
            let quantized = &state_ref.quantized;
            self.quantize_semantic(ctx, (semantic, quantized), &codes);
            let headed = self.head.forward(ctx, &head, (quantized, LANE_FRAMES));
            let residual = &state_ref.residual;
            project_rows(
                ctx,
                &self.head_out,
                (headed.read(), LANE_FRAMES),
                patches,
                |row, col, value| {
                    let at = row * LATENT + col;
                    residual.set(at, latent[at] - value);
                },
            );
            ctx.barrier();
            for row in ctx.split(LANE_FRAMES, 1) {
                let values = residual.part(row * LATENT..(row + 1) * LATENT);
                for (index, codebook) in self.codebooks.iter().enumerate().skip(1) {
                    codes.set(row * CODEBOOKS + index, codebook.subtract(values));
                }
            }
        });
        for (frame, codes) in state
            .codes
            .iter_mut()
            .zip(codes.read().as_chunks::<CODEBOOKS>().0)
        {
            *frame = *codes;
        }
    }

    /// Code 0 of this thread's rows of `semantic` (`LANE_FRAMES × 768`), its lookup's projection
    /// into `quantized`'s rows; ends with a barrier.
    fn quantize_semantic(
        &self,
        ctx: &Ctx,
        (semantic, quantized): (&SharedBuf, &SharedBuf),
        codes: &SharedBuf<u32>,
    ) {
        let codebook = &self.codebooks[0];
        let semantic = semantic.read();
        for row in ctx.split(LANE_FRAMES, 1) {
            let values = &semantic[row * SEMANTIC_WIDTH..(row + 1) * SEMANTIC_WIDTH];
            let target = quantized.part(row * SEMANTIC_WIDTH..(row + 1) * SEMANTIC_WIDTH);
            let code = codebook.encode(values, |column, value| target[column] = value);
            codes.set(row * CODEBOOKS, code);
        }
        ctx.barrier();
    }
}

impl Codebook {
    /// The code nearest `row`; its lookup's projection into `store`.
    fn encode(&self, row: &[f32], store: impl FnMut(usize, f32)) -> u32 {
        let mut projected = [0.0; CODEBOOK_WIDTH];
        self.input
            .project(&Input::F32(row), 0..CODEBOOK_WIDTH, |_, column, value| {
                projected[column] = value;
            });
        let encoded = normalized(&projected);
        let length = square(&encoded);
        let mut best = (f32::INFINITY, 0);
        for (index, (code, code_square)) in self.normalized.iter().zip(&self.squares).enumerate() {
            let product: f32 = encoded
                .iter()
                .zip(code)
                .map(|(left, right)| left * right)
                .sum();
            let distance = length - 2.0 * product + code_square;
            if distance < best.0 {
                best = (distance, index);
            }
        }
        let mut code = [0.0; CODEBOOK_WIDTH];
        self.quantizer
            .codebook
            .matrix()
            .dequantize_row(best.1, &mut code);
        let lookup = std::array::from_fn(|at| projected[at] + (code[at] - projected[at]));
        self.quantizer.project(&lookup, store);
        best.1 as u32
    }

    /// The code nearest `row`, its lookup's projection taken from `row`.
    fn subtract(&self, row: &mut [f32]) -> u32 {
        let mut quantized = [0.0; LATENT];
        let code = self.encode(row, |column, value| quantized[column] = value);
        for (value, taken) in row.iter_mut().zip(quantized) {
            *value -= taken;
        }
        code
    }
}

/// `row` over its norm, floored.
fn normalized(row: &[f32; CODEBOOK_WIDTH]) -> [f32; CODEBOOK_WIDTH] {
    let norm = square(row).sqrt().max(NORM_FLOOR);
    row.map(|value| value / norm)
}

fn square(row: &[f32; CODEBOOK_WIDTH]) -> f32 {
    row.iter().map(|value| value * value).sum()
}

/// The teacher's frames (`frames × 1024`) averaged onto `LANE_FRAMES` lane frames
/// (`average_ssl_frames`): each lane frame's window `POOL_WINDOW` frames wide around its centre,
/// clipped to the teacher's, the fractional frames at its edges weighed by their overlap; by this
/// thread's channels, then a barrier.
fn pool(ctx: &Ctx, teacher: &[f32], pooled: &SharedBuf) {
    let width = LATENT;
    let frames = teacher.len() / width;
    // In f64 as Python's floats, and rounded to f32 where they meet the tensors.
    let wide_ratio = frames as f64 / LANE_FRAMES as f64;
    let ratio = wide_ratio as f32;
    let half = (0.5 * f64::from(POOL_WINDOW) * wide_ratio) as f32;
    let mut prefix = vec![0.0f32; frames + 1];
    for channel in ctx.split(width, 1) {
        let mut sum = 0.0f64;
        for (frame, slot) in prefix[1..].iter_mut().enumerate() {
            sum += f64::from(teacher[frame * width + channel]);
            *slot = sum as f32;
        }
        let integral = |position: f32| {
            let index = position.floor() as usize;
            let fraction = position - index as f32;
            prefix[index] + teacher[index.min(frames - 1) * width + channel] * fraction
        };
        for lane_frame in 0..LANE_FRAMES {
            let center = (lane_frame as f32 + 0.5) * ratio;
            let left = (center - half).clamp(0.0, frames as f32);
            let right = (center + half).clamp(0.0, frames as f32);
            let value = (integral(right) - integral(left)) / (right - left);
            pooled.set(lane_frame * width + channel, value);
        }
    }
    ctx.barrier();
}
