//! The dual codec's encoder (`zonos3.codec.codec_adapter.MossAutoencoder`): a clip at 44.1 kHz to
//! the codes of its frames, in lanes of `LANE_FRAMES` frames, each but the first after
//! `CONTEXT_FRAMES` frames of the clip before it, zero-padded to a whole lane; a lane gives the
//! codes of its frames after its context.
//!
//! A lane's acoustic path (`acoustic`) reads the clip resampled to 44.16 kHz, 2944 samples a
//! frame, into its latent; its semantic path (`semantic`) reads the lane's 44.1 kHz samples and
//! quantizes the latent.
//!
//! Tensors under `encoder`: `encoder.front…` (`blocks::dac`), `encoder.stages.{s}.{input,
//! layers…, output}` (each stage's input columns in the order its patch lays its rows),
//! `encoder.teacher…` (`blocks::w2v_bert`), `encoder.semantic.{input, blocks…}`,
//! `encoder.head.{blocks…, out}` and `encoder.codebooks.{c}.{input, codebook, project}`.

mod acoustic;
mod semantic;

use bundle::{Error, Load, Store};
use media::resample::Resampler;
use team::Team;

use crate::model::{FRAME_SAMPLES, Frame, SAMPLE_RATE};

pub const ENCODER: &str = "encoder";
/// Frames of a lane.
pub const LANE_FRAMES: usize = 300;
/// Frames of the clip before a lane's own that each lane after the first reads.
pub const CONTEXT_FRAMES: usize = 150;
/// The acoustic path's rate, and its samples a frame.
const INTERNAL_RATE: u32 = 44_160;
const INTERNAL_HOP: usize = 2944;
const INTERNAL_WIDTH: usize = 16;
const INTERNAL_ROLLOFF: f64 = 0.99;
/// The front's tiles a lane.
const TILES: usize = 10;
/// A lane's 44.1 kHz samples.
const LANE_SAMPLES: usize = LANE_FRAMES * FRAME_SAMPLES;

/// A step of a lane, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Front,
    Stage(usize),
    Teacher,
    Codes,
}

impl Step {
    /// Steps a lane takes: the front, the stages, the teacher and the codes.
    pub const PER_LANE: usize = acoustic::STAGE_COUNT + 3;

    fn next(self) -> Self {
        match self {
            Step::Front => Step::Stage(0),
            Step::Stage(index) if index + 1 < acoustic::STAGE_COUNT => Step::Stage(index + 1),
            Step::Stage(_) => Step::Teacher,
            Step::Teacher => Step::Codes,
            Step::Codes => Step::Front,
        }
    }
}

pub struct Encoder {
    acoustic: acoustic::Acoustic,
    semantic: semantic::Semantic,
    internal: Resampler,
}

impl Load for Encoder {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        Ok(Self {
            acoustic: acoustic::Acoustic::load(store, prefix, ())?,
            semantic: semantic::Semantic::load(store, prefix, ())?,
            internal: Resampler::new(SAMPLE_RATE, INTERNAL_RATE, INTERNAL_WIDTH, INTERNAL_ROLLOFF),
        })
    }
}

/// Where a lane lies in the clip: its first frame, its context's frames before its own, and its
/// own frames.
#[derive(Debug, Clone, Copy)]
struct Lane {
    first: usize,
    context: usize,
    frames: usize,
}

/// One clip's encoding, a step at a time.
pub struct Encoding {
    clip: Vec<f32>,
    /// The clip at 44.16 kHz, `frames × 2944` samples.
    internal: Vec<f32>,
    /// The next lane's first own frame.
    next: usize,
    step: Step,
    codes: Vec<Frame>,
    acoustic: acoustic::State,
    semantic: semantic::State,
}

impl Encoder {
    /// The encoding of `clip`, mono at 44.1 kHz.
    pub fn start(&self, clip: Vec<f32>, threads: usize) -> Encoding {
        let frames = clip.len().div_ceil(FRAME_SAMPLES);
        let mut internal = self.internal.resample(&clip);
        internal.resize(frames * INTERNAL_HOP, 0.0);
        Encoding {
            clip,
            internal,
            next: 0,
            step: Step::Front,
            codes: Vec::with_capacity(frames),
            acoustic: acoustic::State::new(
                &self.acoustic,
                (LANE_FRAMES * INTERNAL_HOP / TILES, threads),
            ),
            semantic: semantic::State::new(&self.semantic, threads),
        }
    }

    /// The encoding's next step; returns it.
    ///
    /// # Panics
    /// When the encoding is done.
    pub fn step(&self, team: &Team, encoding: &mut Encoding) -> Step {
        assert!(!encoding.done(), "an encoding steps until it is done");
        let (lane, step) = (encoding.lane(), encoding.step);
        match step {
            Step::Front => {
                let samples = lane_samples(&encoding.internal, lane, INTERNAL_HOP);
                self.acoustic.front(team, &mut encoding.acoustic, &samples);
            }
            Step::Stage(index) => self.acoustic.stage(team, &encoding.acoustic, index),
            Step::Teacher => {
                let samples = lane_samples(&encoding.clip, lane, FRAME_SAMPLES);
                self.semantic
                    .teacher(team, &mut encoding.semantic, &samples);
            }
            Step::Codes => {
                let latent = encoding.acoustic.output();
                self.semantic.codes(team, &mut encoding.semantic, latent);
                let own = lane.context..lane.context + lane.frames;
                encoding
                    .codes
                    .extend_from_slice(&encoding.semantic.codes()[own]);
                encoding.next += lane.frames;
            }
        }
        encoding.step = step.next();
        step
    }
}

impl Encoding {
    /// Frames of the clip.
    pub fn frames(&self) -> usize {
        self.internal.len() / INTERNAL_HOP
    }

    /// Steps of the whole clip.
    pub fn steps(&self) -> usize {
        let lanes = std::iter::successors(Some(0), |&first| {
            let lane = lane_at(first, self.frames());
            Some(first + lane.frames).filter(|&next| next < self.frames())
        });
        lanes.count() * Step::PER_LANE
    }

    pub fn done(&self) -> bool {
        self.next >= self.frames()
    }

    /// The codes of the frames of the lanes done.
    pub fn codes(&self) -> &[Frame] {
        &self.codes
    }

    fn lane(&self) -> Lane {
        lane_at(self.next, self.frames())
    }

    /// The last step's output (a check against the reference): a stage's rows; the teacher's
    /// features and output; the pooled frames and the lane's codes.
    pub fn trace(&self) -> Trace<'_> {
        Trace {
            stage: self.acoustic.output(),
            features: self.semantic.features(),
            teacher: self.semantic.teacher(),
            pooled: self.semantic.pooled(),
            codes: self.semantic.codes(),
        }
    }
}

/// What a lane's steps leave, as `Encoding::trace` gives it.
pub struct Trace<'encoding> {
    /// The last stage's output rows (the whole buffer: the stage's rows lead it).
    pub stage: &'encoding [f32],
    pub features: &'encoding [f32],
    pub teacher: &'encoding [f32],
    pub pooled: &'encoding [f32],
    pub codes: &'encoding [Frame],
}

/// The lane whose own frames start at `first` in a clip of `frames` frames.
fn lane_at(first: usize, frames: usize) -> Lane {
    let context = if first == 0 { 0 } else { CONTEXT_FRAMES };
    Lane {
        first: first - context,
        context,
        frames: (frames - first).min(LANE_FRAMES - context),
    }
}

/// The lane's samples of `signal` (`hop` a frame), zero-padded to a whole lane.
fn lane_samples(signal: &[f32], lane: Lane, hop: usize) -> Vec<f32> {
    let start = lane.first * hop;
    let end = ((lane.first + lane.context + lane.frames) * hop).min(signal.len());
    let mut samples = signal[start..end].to_vec();
    samples.resize(LANE_FRAMES * hop, 0.0);
    samples
}
