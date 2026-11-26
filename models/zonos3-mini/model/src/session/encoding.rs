//! A clip's encoding into the codes a take reads as its speaker's reference (the `encoder`
//! bundle): `start` with the clip, then `step` until done, and `codes`.
//!
//! The clip is prepared as `zonos3.tokenizer.dual_reference.prepare_reference` prepares it: at
//! 44.1 kHz (torchaudio's default resampling), divided by its peak above 1, and cut to its first
//! `MAX_SECONDS` of whole frames.

use bundle::{Error, Load, Store};
use media::resample::Resampler;
use serde::Serialize;
use team::Team;

use crate::codec::encoder::{ENCODER, Encoder, Encoding, Step, Trace};
use crate::model::{FRAME_SAMPLES, FRAMES_PER_SECOND, Frame, SAMPLE_RATE};
use crate::speaker::MAX_SECONDS;

const RESAMPLER_WIDTH: usize = 6;
const RESAMPLER_ROLLOFF: f64 = 0.99;
/// The shortest clip the encoder takes, in samples at 44.1 kHz: half a second.
const SHORTEST: usize = SAMPLE_RATE as usize / 2;

pub struct EncoderEngine {
    encoder: Encoder,
    team: Team,
    encoding: Option<Encoding>,
    /// Steps done of the encoding.
    steps: usize,
}

/// One step done: the steps done and of the whole clip, and whether its codes are ready.
#[derive(Debug, Clone, Serialize)]
pub struct EncodeProgress {
    pub steps: usize,
    pub total: usize,
    pub done: bool,
}

impl bundle::Engine for EncoderEngine {
    fn new(store: &mut Store) -> Result<Self, Error> {
        Ok(Self {
            encoder: Encoder::load(store, ENCODER, ())?,
            team: Team::global(),
            encoding: None,
            steps: 0,
        })
    }

    fn threads(&self) -> usize {
        self.team.threads()
    }

    fn cancel(&mut self) {
        self.encoding = None;
    }
}

impl EncoderEngine {
    /// Starts encoding `samples`, mono at `rate` Hz; returns its frames.
    ///
    /// # Errors
    /// When the clip is shorter than half a second at 44.1 kHz, or not finite.
    pub fn start(&mut self, samples: &[f32], rate: u32) -> Result<usize, Error> {
        self.encoding = None;
        let clip = prepared(samples, rate)?;
        let encoding = self.encoder.start(clip, self.team.threads());
        let frames = encoding.frames();
        self.encoding = Some(encoding);
        self.steps = 0;
        Ok(frames)
    }

    /// The encoding's next step; returns the step and the progress.
    ///
    /// # Errors
    /// When no encoding is in progress, or it is done.
    pub fn step(&mut self) -> Result<(Step, EncodeProgress), Error> {
        let encoding = self.encoding.as_mut().ok_or_else(no_encoding)?;
        if encoding.done() {
            return Err(Error::Request("the clip's codes are done".into()));
        }
        let step = self.encoder.step(&self.team, encoding);
        self.steps += 1;
        let progress = EncodeProgress {
            steps: self.steps,
            total: encoding.steps(),
            done: encoding.done(),
        };
        Ok((step, progress))
    }

    /// The codes of the clip's frames so far: all of them once done.
    ///
    /// # Errors
    /// When no encoding was started.
    pub fn codes(&self) -> Result<&[Frame], Error> {
        Ok(self.encoding.as_ref().ok_or_else(no_encoding)?.codes())
    }

    /// What the last step left (a check against the reference).
    ///
    /// # Errors
    /// When no encoding was started.
    pub fn trace(&self) -> Result<Trace<'_>, Error> {
        Ok(self.encoding.as_ref().ok_or_else(no_encoding)?.trace())
    }
}

/// The clip as the encoder reads it: at 44.1 kHz, divided by its peak above 1, its first
/// `MAX_SECONDS` of whole frames.
fn prepared(samples: &[f32], rate: u32) -> Result<Vec<f32>, Error> {
    if !samples.iter().all(|sample| sample.is_finite()) {
        return Err(Error::Request(
            "the clip has samples that are not finite".into(),
        ));
    }
    let mut clip = if rate == SAMPLE_RATE {
        samples.to_vec()
    } else {
        Resampler::new(rate, SAMPLE_RATE, RESAMPLER_WIDTH, RESAMPLER_ROLLOFF).resample(samples)
    };
    if clip.len() < SHORTEST {
        return Err(Error::Request(
            "the clip is shorter than half a second".into(),
        ));
    }
    let peak = clip
        .iter()
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    if peak > 1.0 {
        clip.iter_mut().for_each(|sample| *sample /= peak);
    }
    clip.truncate(MAX_SECONDS * FRAMES_PER_SECOND * FRAME_SAMPLES);
    Ok(clip)
}

fn no_encoding() -> Error {
    Error::Request("no clip is being encoded".into())
}
