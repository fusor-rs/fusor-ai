//! The MECT-B2 speaker encoder (`ownmect_s2`, `zonos3.models.mect_speaker`): a clip at 16 kHz
//! (resampled as torchaudio's `Resample` does, at most 60 s) becomes Kaldi log filterbanks (80
//! mels, 25 ms every 10 ms, the samples scaled by 2¹⁵), each mel's mean over the clip removed;
//! a stem convolution and 14 MECT blocks (`block`) read them as an image of mels by frames, the
//! last block of each of the four stages giving a 2,560-wide feature of every frame; a softmax per
//! feature weighs the four, attentive statistics pooling (ASTP) gives each feature's weighted mean
//! and deviation over the frames, and a linear (its BatchNorm folded in) the 192-wide embedding.
//!
//! Tensors under `speaker`: `stem` (depthwise taps `[32, 9]`, its BatchNorm folded, and its bias),
//! `blocks.{b}…` (`block`), `dense` (`[4, 2560]`, the stages' weights before their softmax),
//! `pool1`, `pool2` and `out` (linears).

mod block;

use bundle::{Error, Load, Scope, Store, load_each};
use kernels::conv::{Depthwise2d, DepthwiseShape, Grid, project_rows};
use kernels::ops::softmax;
use kernels::{Input, Linear, Table};
use media::fbank::{self, Fbank, Window};
use media::resample::Resampler;
use team::{Ctx, SharedBuf, Team};

use self::block::{Block, Images};
use crate::model::SPEAKER_WIDTH;

pub const SPEAKER: &str = "speaker";
/// The rate the encoder reads.
const RATE: u32 = 16_000;
/// The most of a clip it reads.
pub const MAX_SECONDS: usize = 60;
/// The samples' scale before the filterbank (16-bit full scale).
const SCALE: f32 = 32_768.0;
const FBANK: fbank::Shape = fbank::Shape {
    sample_rate: RATE,
    frame: 400,
    shift: 160,
    mels: MELS,
    low_hz: 20.0,
    window: Window::Hamming,
};
const MELS: usize = 80;
const STEM_CHANNELS: usize = 32;
/// Every stage's frame features, `channels · mels` of its output.
const FEATURES: usize = 2560;
const POOL_HIDDEN: usize = 128;
/// The ASTP deviation's floor.
const VARIANCE_FLOOR: f32 = 1e-7;
const RESAMPLER_WIDTH: usize = 6;
const RESAMPLER_ROLLOFF: f64 = 0.99;

/// A block: its input channels and mels, its residual blocks' output channels, their count and
/// first stride (mels, frames), and whether a reduction follows them.
#[derive(Clone, Copy)]
pub(crate) struct BlockShape {
    pub(crate) inputs: usize,
    pub(crate) mels: usize,
    pub(crate) channels: usize,
    pub(crate) residuals: usize,
    pub(crate) stride: [usize; 2],
    pub(crate) reduced: bool,
}

const fn block(
    inputs: usize,
    mels: usize,
    (channels, residuals): (usize, usize),
    stride: [usize; 2],
    reduced: bool,
) -> BlockShape {
    BlockShape {
        inputs,
        mels,
        channels,
        residuals,
        stride,
        reduced,
    }
}

/// MECT-B2's blocks; the last of each stage gives a feature.
const BLOCKS: [BlockShape; 14] = [
    block(32, 80, (128, 3), [1, 1], true),
    block(32, 80, (128, 3), [1, 1], true),
    block(32, 80, (128, 3), [2, 1], true),
    block(64, 40, (128, 3), [1, 2], true),
    block(64, 40, (128, 3), [1, 2], true),
    block(64, 40, (128, 3), [1, 2], true),
    block(64, 40, (256, 3), [2, 1], true),
    block(128, 20, (256, 3), [1, 2], true),
    block(128, 20, (256, 3), [1, 2], true),
    block(128, 20, (256, 3), [1, 2], true),
    block(128, 20, (256, 3), [1, 2], true),
    block(128, 20, (256, 3), [2, 1], false),
    block(256, 10, (256, 2), [1, 2], false),
    block(256, 10, (256, 2), [1, 2], false),
];
/// The blocks whose outputs are the four stages' features.
const STAGE_ENDS: [usize; 4] = [1, 5, 10, 13];

pub struct Speaker {
    stem: Depthwise2d,
    blocks: Vec<Block>,
    /// The stages' weights of each feature, `[4, FEATURES]`, after their softmax.
    dense: Vec<f32>,
    pool1: Linear,
    pool2: Linear,
    out: Linear,
    fbank: Fbank,
    resampler: Option<(u32, Resampler)>,
}

impl Load for Speaker {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let mut shapes = BLOCKS.iter();
        let blocks = load_each(
            store,
            &format!("{prefix}.blocks"),
            BLOCKS.len(),
            |store, name| Block::load(store, name, *shapes.next().expect("one shape a block")),
        )?;
        let mut scope = Scope::new(store, prefix);
        let stem = DepthwiseShape {
            channels: STEM_CHANNELS,
            window: [3, 3],
            stride: 1,
        };
        let dense: Table = scope.load("dense", [STAGE_ENDS.len(), FEATURES])?;
        Ok(Self {
            stem: scope.load("stem", stem)?,
            blocks,
            dense: stage_weights(&dense.dequantize()),
            pool1: scope.load("pool1", [POOL_HIDDEN, FEATURES])?,
            pool2: scope.load("pool2", [FEATURES, POOL_HIDDEN])?,
            out: scope.load("out", [SPEAKER_WIDTH, 2 * FEATURES])?,
            fbank: Fbank::new(FBANK),
            resampler: None,
        })
    }
}

/// Each feature's softmax over the stages' weights, stage-major.
fn stage_weights(weights: &[f32]) -> Vec<f32> {
    let stages = STAGE_ENDS.len();
    let mut out = vec![0.0; weights.len()];
    let mut column = vec![0.0; stages];
    for feature in 0..FEATURES {
        for (stage, value) in column.iter_mut().enumerate() {
            *value = weights[stage * FEATURES + feature];
        }
        softmax(&mut column);
        for (stage, value) in column.iter().enumerate() {
            out[stage * FEATURES + feature] = *value;
        }
    }
    out
}

impl Speaker {
    /// The clip's filterbanks, `frames × 80`: `samples` at `rate` Hz, mono, its first
    /// `MAX_SECONDS` at 16 kHz.
    pub fn features(&mut self, samples: &[f32], rate: u32) -> Vec<f32> {
        let resampled = if rate == RATE {
            samples.to_vec()
        } else {
            if self
                .resampler
                .as_ref()
                .is_none_or(|(from, _)| *from != rate)
            {
                let resampler = Resampler::new(rate, RATE, RESAMPLER_WIDTH, RESAMPLER_ROLLOFF);
                self.resampler = Some((rate, resampler));
            }
            let (_, resampler) = self.resampler.as_ref().expect("set above");
            resampler.resample(samples)
        };
        let kept = &resampled[..resampled.len().min(MAX_SECONDS * RATE as usize)];
        let scaled: Vec<f32> = kept.iter().map(|sample| sample * SCALE).collect();
        self.fbank.compute(&scaled)
    }

    /// The embedding (192 values) of `features` (`features`' output, at least one frame).
    pub fn embed(&self, team: &Team, features: &[f32]) -> Vec<f32> {
        let frames = features.len() / MELS;
        let mut images = Images::new(frames, team.threads());
        let dense = SharedBuf::new(frames * FEATURES);
        let pooled = SharedBuf::new(2 * FEATURES);
        images.images[1].get_mut()[..frames * MELS].copy_from_slice(&mel_image(features, frames));
        team.run(|ctx| {
            self.stem(ctx, &images, frames);
            let mut stage = 0;
            for (index, block) in self.blocks.iter().enumerate() {
                block.forward(ctx, &images, frames);
                if STAGE_ENDS.contains(&index) {
                    self.weigh_stage(ctx, (&images.flat, &dense), (stage, frames));
                    stage += 1;
                }
            }
            self.pool(ctx, &images, (&dense, frames), &pooled);
        });
        let mut embedding = vec![0.0; SPEAKER_WIDTH];
        self.out.project(
            &Input::F32(pooled.read()),
            0..SPEAKER_WIDTH,
            |_, column, value| {
                embedding[column] = value;
            },
        );
        embedding
    }

    /// The first block's input in `images.flat`: the stem convolution of the mel image (in
    /// `images.images[1]`), its one channel spread to all of the stem's.
    fn stem(&self, ctx: &Ctx, images: &Images, frames: usize) {
        let pixels = MELS * frames;
        let (single, spread) = (images.images[1].read(), &images.images[0]);
        for pixel in ctx.split(pixels, 1) {
            spread
                .part(pixel * STEM_CHANNELS..(pixel + 1) * STEM_CHANNELS)
                .fill(single[pixel]);
        }
        ctx.barrier();
        let grid = Grid {
            images: 1,
            height: MELS,
            width: frames,
        };
        let pixel = &mut Vec::new();
        self.stem
            .forward(ctx, (spread.read(), grid), pixel, |at, values| {
                let (mel, frame) = (at / frames, at % frames);
                let at = frame * FEATURES + mel * STEM_CHANNELS;
                images
                    .flat
                    .part(at..at + STEM_CHANNELS)
                    .copy_from_slice(values);
            });
        ctx.barrier();
    }

    /// `dense` plus stage `stage`'s weights times its feature (`flat`), by this thread's frames:
    /// the stages' weighted sum, in their order, from zero.
    fn weigh_stage(
        &self,
        ctx: &Ctx,
        (flat, dense): (&SharedBuf, &SharedBuf),
        (stage, frames): (usize, usize),
    ) {
        let weights = &self.dense[stage * FEATURES..(stage + 1) * FEATURES];
        let flat = flat.read();
        for frame in ctx.split(frames, 1) {
            let span = frame * FEATURES..(frame + 1) * FEATURES;
            let sums = dense.part(span.clone());
            if stage == 0 {
                sums.fill(0.0);
            }
            for ((sum, value), weight) in sums.iter_mut().zip(&flat[span]).zip(weights) {
                *sum += weight * value;
            }
        }
        ctx.barrier();
    }

    /// `pooled`: attentive statistics pooling of `dense`'s frames, each feature's weighted mean
    /// then its weighted deviation, by this thread's features.
    fn pool(
        &self,
        ctx: &Ctx,
        images: &Images,
        (dense, frames): (&SharedBuf, usize),
        pooled: &SharedBuf,
    ) {
        let (hidden, scores) = (&images.images[0], &images.images[1]);
        let patches = images.patches.get(ctx);
        project_rows(
            ctx,
            &self.pool1,
            (dense.read(), frames),
            patches,
            |row, column, value| {
                hidden.set(row * POOL_HIDDEN + column, value.tanh());
            },
        );
        ctx.barrier();
        project_rows(
            ctx,
            &self.pool2,
            (hidden.read(), frames),
            patches,
            |row, column, value| {
                scores.set(row * FEATURES + column, value);
            },
        );
        ctx.barrier();
        let (values, scores) = (dense.read(), scores.read());
        let mut weights = vec![0.0; frames];
        for feature in ctx.split(FEATURES, 1) {
            for (frame, weight) in weights.iter_mut().enumerate() {
                *weight = scores[frame * FEATURES + feature];
            }
            softmax(&mut weights);
            let (mut mean, mut square) = (0.0, 0.0);
            for (frame, weight) in weights.iter().enumerate() {
                let value = values[frame * FEATURES + feature];
                mean += weight * value;
                square += weight * value * value;
            }
            pooled.set(feature, mean);
            pooled.set(
                FEATURES + feature,
                (square - mean * mean).max(VARIANCE_FLOOR).sqrt(),
            );
        }
        ctx.barrier();
    }
}

/// The mel image of `features` (`frames × 80`), pixel after pixel (each mel's frames in turn),
/// each mel's mean over the frames removed.
fn mel_image(features: &[f32], frames: usize) -> Vec<f32> {
    let mut image = vec![0.0; MELS * frames];
    for mel in 0..MELS {
        let values = (0..frames).map(|frame| features[frame * MELS + mel]);
        let mean = values.clone().sum::<f32>() / frames as f32;
        for (frame, value) in values.enumerate() {
            image[mel * frames + frame] = value - mean;
        }
    }
    image
}
