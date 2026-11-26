//! ZONOS3-Mini on the CPU, for native hosts and WebAssembly, built on fusor-ai's kernels, thread
//! team, blocks and bundle format.
//!
//! The model speaks a text in a voice. The text becomes SuperBPE ids with the release markers
//! (`prompt`); a default voice (`voices`) gives its reference frames or its speaker embedding, a
//! clip its embedding through the MECT speaker encoder (`speaker`). The language model (`lm`)
//! reads the prompt and draws ten codes a row (`sampling`), each codebook a row behind the one
//! before; the codec's decoder (`codec`) turns the frames into 44.1 kHz samples. `pipeline`
//! lists the stages in order; `session` runs them.

pub mod codec;
pub mod laci;
pub mod lm;
pub mod model;
pub mod output;
pub mod pipeline;
pub mod prompt;
pub mod sampling;
pub mod session;
pub mod speaker;
pub mod steering;
pub mod stream;
pub mod voices;

pub use bundle::Error;
pub use media::wav;
