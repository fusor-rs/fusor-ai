//! Short texts (`zonos3.tts.short_text`): a text of a few words is generated under LACI as the
//! text, the pause marker and its language's filler sentence, and cut once the reading reaches
//! the filler: at the first frame a codes-only silence classifier calls silent, searched from
//! `lookback` frames before the reading reached the filler, with `min_voiced` voiced frames up to
//! it. A take that reaches no such frame within `max_frames` frames of the reading reaching the
//! filler ran into it (a run-on).

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::model::{CODEBOOKS, CODES};
use crate::prompt::Row;

/// The registry's JSON part in the bundle (`registries/short_text.json` without its classifier's
/// weights).
pub const SHORT_TEXT_PART: &str = "short_text.json";
/// The classifier's weights in the bundle: `CODEBOOKS × CODES` signed bytes, codebook-major.
pub const SILENCE_PART: &str = "short_text.silence";

#[derive(Debug, Clone, Deserialize)]
struct CutSettings {
    lookback: usize,
    min_voiced: usize,
    max_frames: usize,
    max_retries: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct Registry {
    pause_marker: String,
    max_words: usize,
    max_ratio: (usize, usize),
    cut: CutSettings,
    threshold: i32,
    /// Per request language, the filler with the space that joins it to the marker.
    fillers: BTreeMap<String, String>,
}

/// The registry and the silence classifier.
#[derive(Clone)]
pub struct ShortText {
    registry: Registry,
    weights: Vec<i8>,
}

impl ShortText {
    pub fn parse(json: &[u8], weights: &[u8]) -> Result<Self, bundle::Error> {
        let registry: Registry = serde_json::from_slice(json)
            .map_err(|invalid| bundle::Error::Format(format!("{SHORT_TEXT_PART}: {invalid}")))?;
        if weights.len() != CODEBOOKS * CODES {
            return Err(bundle::Error::Format(format!(
                "{SILENCE_PART}: {} weights, not {CODEBOOKS} × {CODES}",
                weights.len()
            )));
        }
        let weights = weights.iter().map(|&byte| byte.cast_signed()).collect();
        Ok(Self { registry, weights })
    }

    pub fn pause_marker(&self) -> &str {
        &self.registry.pause_marker
    }

    /// The filler of `language`, with its joining space; `None` for a language without one.
    pub fn filler(&self, language: &str) -> Option<&str> {
        self.registry.fillers.get(language).map(String::as_str)
    }

    /// Whether a text of `words` words and `tokens` text tokens is short beside a filler of
    /// `filler_tokens`.
    pub fn is_short(&self, words: usize, tokens: usize, filler_tokens: usize) -> bool {
        let (numerator, denominator) = self.registry.max_ratio;
        words <= self.registry.max_words
            && tokens > 0
            && tokens * denominator <= filler_tokens * numerator
    }

    /// A frame is silent when the sum of its codes' weights exceeds the threshold; a frame with a
    /// code outside the codebooks (the end of audio, the pad) is not.
    fn silent(&self, codes: &[u32; CODEBOOKS]) -> bool {
        let mut sum = 0;
        for (codebook, &code) in codes.iter().enumerate() {
            if code as usize >= CODES {
                return false;
            }
            sum += i32::from(self.weights[codebook * CODES + code as usize]);
        }
        sum > self.registry.threshold
    }
}

/// What a short text's cut decided: keep the generated frames before `.0`, or the take ran into
/// the filler, which the reading reached at frame `.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    Cut(usize),
    RunOn(usize),
}

/// The cut of one take over its generated frames (frame `f` is codebook `k` of generated row
/// `f + k`).
pub struct ShortCut {
    text: ShortText,
    filler_token: usize,
    codebooks: usize,
    entered: Option<usize>,
    decided: Option<Cut>,
    rows: Vec<Row>,
    /// Per complete frame.
    silent: Vec<bool>,
}

impl ShortCut {
    pub fn new(text: ShortText, filler_token: usize, codebooks: usize) -> Self {
        Self {
            text,
            filler_token,
            codebooks,
            entered: None,
            decided: None,
            rows: Vec::new(),
            silent: Vec::new(),
        }
    }

    pub fn entered(&self) -> Option<usize> {
        self.entered
    }

    pub fn decided(&self) -> Option<Cut> {
        self.decided
    }

    pub fn max_retries(&self) -> usize {
        self.text.registry.cut.max_retries
    }

    /// Keeps the first `rows` generated rows (a rollback).
    pub fn truncate(&mut self, rows: usize) {
        self.rows.truncate(rows);
        self.silent
            .truncate((rows + 1).saturating_sub(self.codebooks));
        if self.entered.is_some_and(|frame| frame >= rows) {
            self.entered = None;
        }
        self.decided = None;
        self.decide();
    }

    /// The reading of generated row `frame` was text token `position`.
    pub fn observe_reading(&mut self, frame: usize, position: usize) {
        if self.entered.is_none() && position >= self.filler_token {
            self.entered = Some(frame);
            self.decide();
        }
    }

    pub fn observe_row(&mut self, row: &Row) {
        self.rows.push(*row);
        let Some(frame) = self.rows.len().checked_sub(self.codebooks) else {
            return;
        };
        let codes = std::array::from_fn(|codebook| self.rows[frame + codebook][codebook]);
        self.silent.push(self.text.silent(&codes));
        self.decide();
    }

    fn decide(&mut self) {
        let (Some(entered), None) = (self.entered, self.decided) else {
            return;
        };
        let cut = &self.text.registry.cut;
        let mut voiced = 0;
        for (frame, &silent) in self.silent.iter().enumerate() {
            voiced += usize::from(!silent);
            if frame + cut.lookback < entered {
                continue;
            }
            if frame + 1 > entered + cut.max_frames {
                self.decided = Some(Cut::RunOn(entered));
                return;
            }
            if silent && voiced >= cut.min_voiced {
                self.decided = Some(Cut::Cut(frame + 1));
                return;
            }
        }
    }
}
