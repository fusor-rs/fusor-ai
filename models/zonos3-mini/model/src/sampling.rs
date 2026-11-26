//! Drawing a row's codes as the reference's sampler does (`zonos3.tts.sampler.sample_tts`), each
//! codebook on its own: the padding and every special id but the end of audio out of reach; each
//! code of the codebook's last `repetition_window` generated rows (the first
//! `repetition_codebooks` codebooks) penalized once (its positive logit divided, its negative one
//! multiplied); the logits over the temperature; those below the `top_k`-th likeliest dropped;
//! of the probabilities, those after the likeliest whose sum before them exceeds `top_p`, and
//! those under `min_p` times the likeliest's, dropped; then a draw. The random numbers are
//! `kernels::rng`'s, not torch's: an equal seed does not draw the reference's codes.

use kernels::ops::softmax;
use kernels::rng::Rng;
use serde::{Deserialize, Serialize};

use crate::model::{AUDIO_VOCABULARY, CODEBOOKS, CODES, END_OF_AUDIO, Frame};

/// The generation registry's defaults (`registries/generation.json`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Settings {
    pub temperature: f32,
    /// At least 1; 0 keeps every code.
    pub top_k: usize,
    /// In (0, 1); 0 or 1 keeps every code.
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub repetition_codebooks: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            temperature: 0.75,
            top_k: 80,
            top_p: 0.69,
            min_p: 0.0,
            repetition_penalty: 2.4,
            repetition_window: 96,
            repetition_codebooks: 6,
        }
    }
}

/// The lowest temperature, as the reference clamps it.
const MIN_TEMPERATURE: f32 = 1e-6;

/// One take's draws: the settings, the seeded generator and each draw's scratch.
pub struct Sampler {
    settings: Settings,
    rng: Rng,
    /// The kept codes of a codebook, likeliest first, and their probabilities.
    kept: Vec<u32>,
    probabilities: Vec<f32>,
}

impl Sampler {
    pub fn new(settings: Settings, seed: u64) -> Self {
        Self {
            settings,
            rng: Rng::new(seed),
            kept: Vec::new(),
            probabilities: Vec::new(),
        }
    }

    /// A row's codes from its logits (`CODEBOOKS × AUDIO_VOCABULARY`, penalized in place) after
    /// the generated rows `history`, the end of audio's logit raised by `stop_bias` in every
    /// codebook (LACI's stop boost, 0 without).
    pub fn draw(&mut self, logits: &mut [f32], history: &[Frame], stop_bias: f32) -> Frame {
        let mut row = [0; CODEBOOKS];
        let codebooks = logits.as_chunks_mut::<AUDIO_VOCABULARY>().0;
        for (codebook, (code, logits)) in row.iter_mut().zip(codebooks).enumerate() {
            logits[END_OF_AUDIO as usize] += stop_bias;
            self.penalize(logits, codebook, history);
            *code = self.draw_codebook(logits);
        }
        row
    }

    /// The padding and the specials but the end of audio out of reach; the codes of the
    /// codebook's recent rows penalized once each.
    fn penalize(&self, logits: &mut [f32], codebook: usize, history: &[Frame]) {
        logits[CODES + 1..].fill(f32::NEG_INFINITY);
        let Settings {
            repetition_penalty: penalty,
            repetition_window: window,
            repetition_codebooks: codebooks,
            ..
        } = self.settings;
        if penalty <= 1.0 || codebook >= codebooks {
            return;
        }
        let recent = &history[history.len().saturating_sub(window)..];
        let mut penalized = [false; CODES];
        for frame in recent {
            let code = frame[codebook] as usize;
            if code < CODES && !std::mem::replace(&mut penalized[code], true) {
                let logit = &mut logits[code];
                *logit = if *logit > 0.0 {
                    *logit / penalty
                } else {
                    *logit * penalty
                };
            }
        }
    }

    /// A code from one codebook's prepared logits.
    fn draw_codebook(&mut self, logits: &[f32]) -> u32 {
        let Settings {
            temperature,
            top_k,
            top_p,
            min_p,
            ..
        } = self.settings;
        let temperature = temperature.max(MIN_TEMPERATURE);
        let top_k = if top_k == 0 { CODES } else { top_k };
        let likelier = |first: &u32, second: &u32| {
            let order = logits[*second as usize].total_cmp(&logits[*first as usize]);
            order.then(first.cmp(second))
        };
        self.kept.clear();
        self.kept.extend(0..AUDIO_VOCABULARY as u32);
        let kth = top_k.min(self.kept.len()) - 1;
        self.kept.select_nth_unstable_by(kth, likelier);
        let threshold = logits[self.kept[kth] as usize];
        self.kept.clear();
        let reachable = (0..AUDIO_VOCABULARY as u32).filter(|&code| {
            let logit = logits[code as usize];
            logit >= threshold && logit > f32::NEG_INFINITY
        });
        self.kept.extend(reachable);
        self.kept.sort_unstable_by(likelier);
        self.probabilities.clear();
        let scaled = self
            .kept
            .iter()
            .map(|&code| logits[code as usize] / temperature);
        self.probabilities.extend(scaled);
        softmax(&mut self.probabilities);
        let nucleus = nucleus(&self.probabilities, top_p);
        let largest = self.probabilities[0];
        let kept = self.probabilities[..nucleus]
            .iter()
            .take_while(|&&probability| probability >= min_p * largest)
            .count();
        self.kept[self.rng.choose(&self.probabilities[..kept])]
    }
}

/// How many of the likeliest-first `probabilities` top-p keeps: each whose predecessors sum to
/// at most `top_p` (`cumsum − p > top_p` dropped); all of them unless `top_p` is in (0, 1).
fn nucleus(probabilities: &[f32], top_p: f32) -> usize {
    if top_p <= 0.0 || top_p >= 1.0 {
        return probabilities.len();
    }
    let mut sum = 0.0;
    probabilities
        .iter()
        .take_while(|&&probability| {
            sum += probability;
            sum - probability <= top_p
        })
        .count()
}
