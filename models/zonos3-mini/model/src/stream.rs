//! The take's rows as frames to decode, as the reference's prefix stream hands them out
//! (`zonos3.tts.stream.PrefixDecoder`, `StreamDecoder`): rows arrive delayed (codebook `j` of
//! frame `f` in row `f + j`) after the silence prefill's rows; a frame is complete once its last
//! codebook's row arrived. Chunks ramp from one frame, each the frames emitted so far plus one,
//! up to `CHUNK` (1, 2, 4, 8, 15, 15, …); the first chunk also decodes the silence prefill's
//! frames and the reference tail when a request asks for it as context. With early decoding, a
//! chunk (the first, or every one) takes frames whose first `codebooks` codebooks arrived, the
//! others missing. The end of audio (the generation's aligned frame, or a row's end-of-audio
//! code) bounds the frames; `finish` hands out the rest.

use crate::model::{AUDIO_PAD, CODEBOOKS, END_OF_AUDIO, Frame};

/// The most frames of a chunk after the ramp.
const CHUNK: usize = 15;

/// Which chunks take frames early.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    First,
    All,
}

pub struct Frames {
    /// Each row's audio columns: the prefill's, then the generated ones.
    rows: Vec<Frame>,
    prefill: usize,
    /// Frames handed out, the prefill's included.
    emitted: usize,
    /// The first frame past the audio, once known.
    end: Option<usize>,
    codebooks: usize,
    scope: Scope,
    /// Frames to decode before the prefill's on the first chunk, their samples dropped.
    context: Vec<Frame>,
}

impl Frames {
    /// `prefill` rows (the silence prefill's audio columns), early decoding of `codebooks`
    /// codebooks for `scope`, `context` frames before the first.
    pub fn new(prefill: &[Frame], (codebooks, scope): (usize, Scope), context: Vec<Frame>) -> Self {
        Self {
            rows: prefill.to_vec(),
            prefill: prefill.len(),
            emitted: prefill.len(),
            end: None,
            codebooks,
            scope,
            context,
        }
    }

    /// Frames before the take's: the context's and the prefill's, whose samples are dropped.
    pub fn leading(&self) -> usize {
        self.context.len() + self.prefill
    }

    /// Takes a generated row, with the generation's end-of-audio frame (counted in generated
    /// rows) when it knows it; returns the next chunk's frames, maybe none.
    pub fn push(&mut self, row: Frame, end: Option<usize>) -> Vec<Frame> {
        self.rows.push(row);
        let mut candidates = end
            .map(|end| end + self.prefill)
            .into_iter()
            .collect::<Vec<_>>();
        if let Some(last) = row.iter().rposition(|&code| code == END_OF_AUDIO) {
            candidates.push((self.rows.len() - 1).saturating_sub(last));
        }
        if let Some(observed) = candidates.into_iter().min() {
            self.end = Some(self.end.map_or(observed, |end| end.min(observed)));
        }
        let ready = self.ready();
        if ready.saturating_sub(self.emitted) < self.need() {
            return Vec::new();
        }
        self.take(ready)
    }

    /// The end of the take: every complete frame before the end of audio not yet handed out.
    pub fn finish(&mut self) -> Vec<Frame> {
        let target = self.complete();
        if target > self.emitted {
            self.take(target)
        } else {
            Vec::new()
        }
    }

    /// Complete frames before the end of audio.
    fn complete(&self) -> usize {
        let complete = (self.rows.len() + 1).saturating_sub(CODEBOOKS);
        self.end.map_or(complete, |end| complete.min(end))
    }

    /// Frames decodable now: complete ones, or with early decoding every frame whose first
    /// `codebooks` codebooks arrived, up to the end and before any whose semantic code is not a
    /// code.
    fn ready(&self) -> usize {
        let complete = self.complete();
        let early = self.scope == Scope::All || self.emitted == self.prefill;
        if self.codebooks >= CODEBOOKS || !early {
            return complete;
        }
        let mut ready = (self.rows.len() + 1).saturating_sub(self.codebooks);
        if let Some(end) = self.end {
            ready = ready.min(end);
        }
        while ready > complete.max(self.emitted) && self.rows[ready - 1][0] >= END_OF_AUDIO {
            ready -= 1;
        }
        ready
    }

    /// Frames the next chunk waits for.
    fn need(&self) -> usize {
        CHUNK.min(1 + self.emitted - self.prefill)
    }

    /// Frames up to `end` undelayed (the prefill's too on the first chunk, after the context).
    fn take(&mut self, end: usize) -> Vec<Frame> {
        let start = if self.emitted == self.prefill {
            0
        } else {
            self.emitted
        };
        let mut frames = std::mem::take(&mut self.context);
        frames.extend((start..end).map(|frame| {
            std::array::from_fn(|codebook| {
                self.rows
                    .get(frame + codebook)
                    .map_or(AUDIO_PAD, |row| row[codebook])
            })
        }));
        self.emitted = end;
        frames
    }
}
