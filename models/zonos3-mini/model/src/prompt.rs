//! A request's prompt in the training layout (`zonos3.tts.plan.prompt_rows`): the speaker row or
//! the reference prefix, the condition rows, the text rows, then the silence prefill. Each row is
//! ten audio columns and a text column; a row the LM reads from a table of its own (the speaker
//! row, a condition row) holds padding in all of them.
//!
//! The text is SuperBPE behind the begin id and before the end id, its ids offset by the four
//! specials (`zonos3.tts.superbpe`), with the release text rows' markers: a pronunciation group
//! (`open` phonemes `close`) as its open id, one id per phoneme and its close id; the start marker
//! as its id, first; a pause marker as its bucket's id. The markers' ids and phonemes come with
//! the bundle (`TEXT_ROWS_PART`, the checkpoint's `pause_tokens_s5000.json`).

use bundle::{Error, Tokenizer};
use serde::Deserialize;

use crate::model::{AUDIO_PAD, CODEBOOKS, CONDITIONS, Frame, SILENCE, TEXT_PAD};

/// The bundle part holding the release text rows' markers and ids.
pub const TEXT_ROWS_PART: &str = "text_rows.json";
/// A row: the audio columns, then the text column.
pub const COLUMNS: usize = CODEBOOKS + 1;
const BEGIN: u32 = 2;
const END: u32 = 3;
/// SuperBPE's ids are offset by the specials before them.
const SPECIALS: u32 = 4;
/// The pause markers' range; markers past the checkpoint's buckets are refused.
const PAUSE_MARKERS: std::ops::RangeInclusive<char> = '\u{e003}'..='\u{e00a}';

pub type Row = [u32; COLUMNS];

/// The release text rows' markers and ids.
#[derive(Debug, Clone, Deserialize)]
pub struct TextRows {
    phonemes: Phonemes,
    start: Marker,
    pauses: Pauses,
}

#[derive(Debug, Clone, Deserialize)]
struct Phonemes {
    open_id: u32,
    close_id: u32,
    symbols: Vec<char>,
    open_marker: char,
    close_marker: char,
}

#[derive(Debug, Clone, Deserialize)]
struct Marker {
    id: u32,
    marker: char,
}

#[derive(Debug, Clone, Deserialize)]
struct Pauses {
    ids: Vec<u32>,
    markers: Vec<char>,
}

impl TextRows {
    /// # Errors
    /// When the part is not the markers' JSON.
    pub fn parse(json: &[u8]) -> Result<Self, Error> {
        serde_json::from_slice(json).map_err(|error| Error::Format(format!("text rows: {error}")))
    }

    /// The text's ids, begin and end included.
    ///
    /// # Errors
    /// When a marker is misplaced or unknown, a pronunciation group unbalanced, empty or of
    /// phonemes outside the inventory, or the tokenizer fails.
    pub fn ids(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = vec![BEGIN];
        let body = match text.strip_prefix(self.start.marker) {
            Some(rest) => {
                ids.push(self.start.id);
                rest
            }
            None => text,
        };
        if body.contains(self.start.marker) {
            return Err(refused(
                "the start marker (U+E002) must open the text, once",
            ));
        }
        let mut stretch = 0;
        for (at, marker) in body
            .char_indices()
            .filter(|(_, character)| PAUSE_MARKERS.contains(character))
        {
            let bucket = self
                .pauses
                .markers
                .iter()
                .position(|&known| known == marker);
            let bucket = bucket.ok_or_else(|| {
                refused(&format!(
                    "pause marker U+{:04X} is outside the {} pause buckets",
                    u32::from(marker),
                    self.pauses.ids.len()
                ))
            })?;
            self.groups(tokenizer, &body[stretch..at], &mut ids)?;
            ids.push(self.pauses.ids[bucket]);
            stretch = at + marker.len_utf8();
        }
        self.groups(tokenizer, &body[stretch..], &mut ids)?;
        ids.push(END);
        Ok(ids)
    }

    /// `text`'s ids, its pronunciation groups by phoneme, the rest by SuperBPE.
    fn groups(&self, tokenizer: &Tokenizer, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        let Phonemes {
            open_marker: open,
            close_marker: close,
            ..
        } = self.phonemes;
        let mut rest = text;
        while !rest.is_empty() {
            let (plain, group) = rest.split_once(open).unwrap_or((rest, ""));
            if plain.contains(close) {
                return Err(refused("unbalanced phoneme group markers"));
            }
            superbpe(tokenizer, plain, ids)?;
            if plain.len() == rest.len() {
                break;
            }
            let (phonemes, after) = group
                .split_once(close)
                .filter(|(phonemes, _)| !phonemes.is_empty() && !phonemes.contains(open))
                .ok_or_else(|| refused("unbalanced or empty phoneme group"))?;
            self.phonemes(phonemes, ids)?;
            rest = after;
        }
        Ok(())
    }

    fn phonemes(&self, phonemes: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        let Phonemes {
            open_id,
            close_id,
            ref symbols,
            ..
        } = self.phonemes;
        ids.push(open_id);
        for phoneme in phonemes.chars() {
            let index = symbols.iter().position(|&symbol| symbol == phoneme);
            let index = index
                .ok_or_else(|| refused(&format!("phoneme {phoneme:?} is outside the inventory")))?;
            ids.push(open_id + 2 + index as u32);
        }
        ids.push(close_id);
        Ok(())
    }
}

fn superbpe(tokenizer: &Tokenizer, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
    if !text.is_empty() {
        ids.extend(tokenizer.encode(text)?.into_iter().map(|id| id + SPECIALS));
    }
    Ok(())
}

fn refused(message: &str) -> Error {
    Error::Request(message.into())
}

/// What conditions a prompt: the speaker (an embedding replacing the first row, or reference
/// frames before the rest), each condition row's bucket, and the silence prefill's frames.
pub struct Conditioning<'speaker> {
    pub speaker: Speaker<'speaker>,
    pub buckets: [usize; CONDITIONS.len()],
    pub silence: usize,
}

#[derive(Clone, Copy)]
pub enum Speaker<'speaker> {
    /// A row for the speaker embedding.
    Embedding,
    /// The reference prefix of these frames.
    Reference(&'speaker [Frame]),
    None,
}

/// A prompt's rows and where its embedding-replaced rows are.
pub struct Prompt {
    pub rows: Vec<Row>,
    /// The row the speaker embedding replaces.
    pub speaker_row: Option<usize>,
    /// The first condition row; condition row `i` reads bucket `buckets[i]` of table `i`.
    pub condition_row: usize,
    pub buckets: [usize; CONDITIONS.len()],
}

impl Prompt {
    /// The prompt of `text_ids` under `conditioning`.
    pub fn new(text_ids: &[u32], conditioning: &Conditioning) -> Self {
        let mut rows = Vec::new();
        let speaker_row = match conditioning.speaker {
            Speaker::Embedding => {
                rows.push(padding());
                Some(0)
            }
            Speaker::Reference(frames) => {
                rows.extend(reference_prefix(frames));
                None
            }
            Speaker::None => None,
        };
        let condition_row = rows.len();
        rows.extend((0..CONDITIONS.len()).map(|_| padding()));
        rows.extend(text_ids.iter().map(|&id| {
            let mut row = padding();
            row[CODEBOOKS] = id;
            row
        }));
        rows.extend(silence_rows(conditioning.silence));
        Self {
            rows,
            speaker_row,
            condition_row,
            buckets: conditioning.buckets,
        }
    }

    /// The speaker-CFG twin (`zonos3.speaker_cfg.speaker_cfg_twin`): the same prompt without the
    /// speaker row or reference prefix, every condition row unknown.
    pub fn twin(&self) -> Self {
        let removed = self.condition_row;
        Self {
            rows: self.rows[removed..].to_vec(),
            speaker_row: None,
            condition_row: 0,
            buckets: CONDITIONS.map(|condition| condition.buckets()),
        }
    }

    /// The rows of the text, its begin and end included.
    pub fn text_span(&self) -> std::ops::Range<usize> {
        let text = |id: u32| self.rows.iter().position(|row| row[CODEBOOKS] == id);
        let begin = text(BEGIN).expect("a prompt's text has its begin");
        let end = text(END).expect("a prompt's text has its end");
        begin..end + 1
    }

    /// Whether the prompt ends with audio (the silence prefill), which leaves the generated rows'
    /// delay pattern to the LM.
    pub fn ends_with_audio(&self) -> bool {
        let last = self.rows.last().expect("a prompt has rows");
        last[..CODEBOOKS].iter().any(|&code| code != AUDIO_PAD)
    }
}

/// A row read from a table of its own: padding in every column.
fn padding() -> Row {
    let mut row = [AUDIO_PAD; COLUMNS];
    row[CODEBOOKS] = TEXT_PAD;
    row
}

/// `frames` delayed (codebook `j` shifted down `j` rows) and flushed with padding: `frames +
/// CODEBOOKS − 1` rows.
fn reference_prefix(frames: &[Frame]) -> Vec<Row> {
    (0..frames.len() + CODEBOOKS - 1)
        .map(|row| delayed_row(row, |frame| frames.get(frame)))
        .collect()
}

/// The first `frames` rows of `frames` silence frames delayed, without the flush: the generated
/// rows continue the delay pattern.
pub fn silence_rows(frames: usize) -> Vec<Row> {
    (0..frames)
        .map(|row| delayed_row(row, |frame| (frame < frames).then_some(&SILENCE)))
        .collect()
}

/// Row `row` of a delayed stream: codebook `j` of frame `row − j`, padding where there is none.
fn delayed_row<'frames>(row: usize, frame: impl Fn(usize) -> Option<&'frames Frame>) -> Row {
    let mut out = padding();
    for (codebook, slot) in out[..CODEBOOKS].iter_mut().enumerate() {
        if let Some(codes) = row.checked_sub(codebook).and_then(&frame) {
            *slot = codes[codebook];
        }
    }
    out
}
