//! The engines a host drives: `SpeechEngine` (the language model, the default voices and the
//! speaker encoder, the `speech` bundle) draws a take's frames; `DecoderEngine` (a decoder's
//! bundle, `codec` or `codec-full`) turns them into the samples served; `EncoderEngine` (the
//! `encoder` bundle) turns a clip into the codes a take reads as its speaker's reference.

mod decoding;
mod encoding;
mod guard;
mod speech;

pub use decoding::DecoderEngine;
pub use encoding::{EncodeProgress, EncoderEngine};
pub use speech::{
    Mode, Plan, Progress, Request, SpeechEngine, StepTrace, Stepwise, Voice, prompt_rows,
};
