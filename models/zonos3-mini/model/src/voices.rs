//! The checkpoint's default voices (`gguf/voices`): each its reference frames, the dual codec's
//! codes of its clip, and its MECT speaker embedding, as shipped.
//!
//! The bundle holds `VOICES_PART`, the voices' ids (`<language>/<name>`) in order, and for voice
//! `v` the tensors `voices.{v}.codes` (`[frames, CODEBOOKS]`, the codes as f32) and
//! `voices.{v}.embedding` (`SPEAKER_WIDTH`).

use bundle::{Error, Load, Store};
use kernels::{Table, Vector};

use crate::model::{CODEBOOKS, Frame, SPEAKER_WIDTH};

/// The bundle part holding the voices' ids.
pub const VOICES_PART: &str = "voices.json";
pub const VOICES: &str = "voices";

pub struct Voice {
    pub id: String,
    pub frames: Vec<Frame>,
    pub embedding: Vec<f32>,
}

pub struct Voices(Vec<Voice>);

impl Voices {
    /// # Errors
    /// When the bundle lacks the voices or their list.
    pub fn take(store: &mut Store) -> Result<Self, Error> {
        let ids: Vec<String> = serde_json::from_slice(&store.take_blob(VOICES_PART)?)
            .map_err(|error| Error::Format(format!("voices: {error}")))?;
        let voices = ids
            .into_iter()
            .enumerate()
            .map(|(index, id)| {
                let codes = Table::new(store.take(&format!("{VOICES}.{index}.codes"))?)?;
                let name = format!("{VOICES}.{index}.embedding");
                let embedding = Vector::load(store, &name, SPEAKER_WIDTH)?;
                let frames = codes
                    .dequantize()
                    .as_chunks::<CODEBOOKS>()
                    .0
                    .iter()
                    .map(|frame| frame.map(|code| code as u32))
                    .collect();
                Ok(Voice {
                    id,
                    frames,
                    embedding: embedding.values().to_vec(),
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self(voices))
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|voice| voice.id.as_str())
    }

    /// # Errors
    /// When no voice has the id.
    pub fn find(&self, id: &str) -> Result<&Voice, Error> {
        self.0
            .iter()
            .find(|voice| voice.id == id)
            .ok_or_else(|| Error::Request(format!("no default voice {id:?}")))
    }
}
