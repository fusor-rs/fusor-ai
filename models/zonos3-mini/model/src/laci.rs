//! LACI, Localized Attention-Constrained Inference (`zonos3.tts.laci`, arXiv 2609.16989): while a
//! take is drawn, the alignment heads' attention over the text gives a reading position per row
//! (`Lm`'s readout); a skip, a hallucination or a truncation rolls the take back to the failure's
//! onset and regenerates it from there under a new seed, with the heads' attention held to a
//! window around the reading (ACI, arXiv 2404.19723) until it passes the failure. Once the text
//! is read the end of audio is boosted, and the take ends `TAIL_ROWS` rows later.

pub mod detector;
pub mod session;
pub mod short_text;

use std::collections::BTreeMap;

use serde::Deserialize;

/// The alignment heads of every request language, in the bundle: `{"languages": {code: file},
/// "files": {file: heads}}` (the checkpoint's `web/laci/index.json` and the files it names).
pub const LACI_PART: &str = "laci.json";
/// Failures a take regenerates from at most; later ones are recorded and ignored.
pub const MAX_RETRIES: usize = 8;
/// The logit added to the end of audio once the text is done and `STOP_BOOST_DELAY` rows
/// followed: a take that would run on past the text ends at its next likely stop.
pub const STOP_BOOST: f32 = 3.0;
pub const STOP_BOOST_DELAY: usize = 6;

/// One alignment head: a query head of a global attention layer, and its ACI window's half-width.
#[derive(Debug, Clone, Deserialize)]
pub struct Head {
    pub layer: usize,
    pub head: usize,
    pub radius: usize,
}

/// The alignment heads of one language, and the pace prior until the reading has covered a few
/// bins.
#[derive(Debug, Clone, Deserialize)]
pub struct Heads {
    pub frames_per_token: f64,
    pub heads: Vec<Head>,
}

#[derive(Debug, Deserialize)]
pub struct Alignments {
    languages: BTreeMap<String, String>,
    files: BTreeMap<String, Heads>,
}

impl Alignments {
    pub fn parse(json: &[u8]) -> Result<Self, bundle::Error> {
        let alignments: Self = serde_json::from_slice(json)
            .map_err(|invalid| bundle::Error::Format(format!("{LACI_PART}: {invalid}")))?;
        if let Some((language, file)) = alignments
            .languages
            .iter()
            .find(|(_, file)| !alignments.files.contains_key(*file))
        {
            return Err(bundle::Error::Format(format!(
                "{LACI_PART}: {language} names {file}, which it does not hold"
            )));
        }
        Ok(alignments)
    }

    /// The heads of request language `language`.
    pub fn heads(&self, language: &str) -> Option<&Heads> {
        self.files.get(self.languages.get(language)?)
    }

    pub fn languages(&self) -> impl Iterator<Item = &str> {
        self.languages.keys().map(String::as_str)
    }
}
