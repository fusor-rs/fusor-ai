//! How ZONOS3-Mini speaks, stage by stage.
//!
//! A request's clip goes through `Embed`; its prompt (and the speaker-CFG twin's) through
//! `Prefill`; each row the LM draws is one `Speak`, which hands out the frames that complete; the
//! codec engine turns each chunk of frames into samples (`Decode`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The voice clip through the MECT speaker encoder: its embedding (once per clip).
    Embed,
    /// The prompt through the LM: the first row's logits.
    Prefill,
    /// A row: its codes drawn, and the LM's read of it.
    Speak,
    /// A chunk of frames through the decoder: its samples.
    Decode,
}

impl bundle::Stages for Stage {
    const ALL: &'static [Stage] = &[Stage::Embed, Stage::Prefill, Stage::Speak, Stage::Decode];

    fn name(self) -> &'static str {
        match self {
            Stage::Embed => "embed",
            Stage::Prefill => "prefill",
            Stage::Speak => "speak",
            Stage::Decode => "decode",
        }
    }
}
