//! The decoder's samples as the reference serves them (`zonos3.tts.audio.output_pcm`, the
//! synthesis's `_Emit`): the take's leading frames dropped, times the output gain (the decoder's
//! headroom), through the soft limiter (samples above the knee bend smoothly into full scale),
//! and the last `fade_out_ms` held back to fade out with a raised cosine at the end.

use serde::Deserialize;

use crate::model::{FRAME_SAMPLES, SAMPLE_RATE};

/// The limiter's knee, −1 dBFS (`output_limit_dbfs`).
const KNEE_DBFS: f32 = -1.0;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The output gain is `−headroom_db` dB (the decoders' 3 dB by default).
    pub headroom_db: f32,
    pub fade_out_ms: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            headroom_db: 3.0,
            fade_out_ms: 0.0,
        }
    }
}

pub struct Output {
    gain: f32,
    knee: f32,
    /// Samples still to drop: the leading frames'.
    skip: usize,
    /// Samples held back for the fade.
    hold: usize,
    held: Vec<f32>,
}

impl Output {
    /// The output of a take decoded after `leading` frames it drops.
    pub fn new(settings: &Settings, leading: usize) -> Self {
        let decibels = |level: f32| 10f32.powf(level / 20.0);
        let hold = (SAMPLE_RATE as f32 * settings.fade_out_ms.max(0.0) / 1000.0) as usize;
        Self {
            gain: decibels(-settings.headroom_db),
            knee: decibels(KNEE_DBFS),
            skip: leading * FRAME_SAMPLES,
            hold,
            held: Vec::new(),
        }
    }

    /// Takes decoded samples; appends those that leave now to `out`.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        let dropped = self.skip.min(samples.len());
        self.skip -= dropped;
        let (gain, knee) = (self.gain, self.knee);
        self.held.extend(
            samples[dropped..]
                .iter()
                .map(|&sample| limit(sample * gain, knee)),
        );
        let leave = self.held.len().saturating_sub(self.hold);
        out.extend(self.held.drain(..leave));
    }

    /// The end of the take: the held samples, faded out over `0.5 · (1 + cos θ)`, θ from 0 to π.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let count = self.held.len();
        let step = std::f32::consts::PI / count.saturating_sub(1).max(1) as f32;
        let faded = self.held.drain(..).enumerate();
        out.extend(faded.map(|(index, sample)| sample * 0.5 * (1.0 + (index as f32 * step).cos())));
    }
}

/// `x` through the soft limiter: unchanged up to the knee `k`, else
/// `sign(x) · (k + (1 − k) · tanh((|x| − k) / (1 − k)))`.
fn limit(x: f32, knee: f32) -> f32 {
    if x.abs() <= knee {
        return x;
    }
    let width = 1.0 - knee;
    x.signum() * (knee + width * ((x.abs() - knee) / width).tanh())
}
