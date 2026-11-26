//! The constants every part of the model shares, and the language model assembled from a loaded
//! bundle. Every component loads itself (`bundle::Load`) under its prefix — `lm`, `speaker`,
//! `voices`, `codec` — so this is the table of contents; the compiler (`zonos3-mini-compile`)
//! writes exactly these names.

use blocks::hybrid::{self, AttentionShape, DeltaShape, Gate, HeadNorm, routed};
use blocks::rotary::Rotation;

pub const SAMPLE_RATE: u32 = 44_100;
/// Samples of a 1/15 s frame.
pub const FRAME_SAMPLES: usize = 2940;
pub const FRAMES_PER_SECOND: usize = 15;
pub const HIDDEN: usize = 1024;
/// Codebooks of a frame: one semantic, nine acoustic.
pub const CODEBOOKS: usize = 10;
/// Codes of each codebook.
pub const CODES: usize = 4096;
/// The end-of-audio id, after the codes.
pub const END_OF_AUDIO: u32 = 4096;
/// The audio padding id, never drawn.
pub const AUDIO_PAD: u32 = 4097;
/// Ids of each codebook's embedding and logits: the codes, the end of audio and the padding.
pub const AUDIO_VOCABULARY: usize = 4098;
/// The text padding id: the text column of every row but the text's.
pub const TEXT_PAD: u32 = 8196;
/// Rows of the text table: the SuperBPE vocabulary behind 4 specials, the padding, then the
/// release text rows (pronunciation groups, the start marker, pauses).
pub const TEXT_ROWS: usize = 8197 + 143;
/// Width of a speaker embedding.
pub const SPEAKER_WIDTH: usize = 192;
/// Rows of the model's context: prompt and generated rows together.
pub const MAX_ROWS: usize = 32_768;
/// The logits are `SOFTCAP · tanh(x / SOFTCAP)`.
pub const SOFTCAP: f32 = 15.0;

/// A frame's codes, or a row's audio columns.
pub type Frame = [u32; CODEBOOKS];

/// The steady codes of digital silence (`registries/silence_frame_…json`), the silence prefill's
/// frame.
pub const SILENCE: Frame = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337];

/// The condition rows, in prompt order: each a name, its unit and the edges of its buckets
/// (`params.json`'s `condition_edges`); a value goes in the bucket of the first edge above it,
/// and the bucket count is the "unknown" bucket.
pub const CONDITIONS: [Condition; 3] = [
    Condition {
        name: "loudness",
        unit: "LUFS",
        edges: &[
            -29.778, -26.947, -25.047, -23.3, -21.743, -20.386, -19.186, -17.851, -15.967,
        ],
    },
    Condition {
        name: "fmax",
        unit: "Hz",
        edges: &[
            8437.5, 10242.2, 11507.8, 13359.4, 15164.1, 15585.9, 15750.0, 17765.6, 19945.3,
        ],
    },
    Condition {
        name: "speaking_rate",
        unit: "UTF-8 bytes per second",
        edges: &[
            6.546, 8.182, 9.273, 10.31, 11.054, 11.667, 12.193, 12.656, 13.083, 13.476, 13.846,
            14.196, 14.53, 14.887, 15.193, 15.517, 15.865, 16.208, 16.579, 16.972, 17.411, 17.898,
            18.434, 19.069, 19.818, 20.816, 22.286, 24.722, 29.25,
        ],
    },
];

pub struct Condition {
    pub name: &'static str,
    pub unit: &'static str,
    pub edges: &'static [f32],
}

impl Condition {
    /// Buckets of known values; the next id is the unknown bucket.
    pub fn buckets(&self) -> usize {
        self.edges.len() + 1
    }

    /// The bucket of `value`: the count of edges at or below it (`bisect_right`).
    pub fn bucket(&self, value: f32) -> usize {
        self.edges.partition_point(|&edge| edge <= value)
    }
}

pub const NORM_EPS: f32 = 1e-5;
const HEAD_NORM_EPS: f32 = 1e-6;

/// The backbone: 11 layers, every fourth global attention (16 heads of 32 over 4 KV heads,
/// headwise gates, each head RMS-normed and its queries scaled by their own temperature) and the
/// others Gated DeltaNet (4 heads of 128); a SiLU-gated feed-forward in layer 0 and a latent MoE
/// (64 experts of 1,536 over a 256-wide latent, two per row) in the others; Full Attention
/// Residuals between them.
pub const STACK: routed::Shape = routed::Shape {
    stack: hybrid::Shape {
        hidden: HIDDEN,
        layers: 11,
        attention_interval: 4,
        attention: AttentionShape {
            heads: 16,
            kv_heads: 4,
            head_dim: 32,
            rotary_dim: 32,
            rope_base: 10_000.0,
            rotation: Rotation::Sequence,
            head_norm: HeadNorm::RmsPerHead,
            gate: Gate::Headwise,
        },
        delta: DeltaShape {
            key_heads: 4,
            value_heads: 4,
            key_dim: 128,
            value_dim: 128,
            kernel: 4,
        },
        feed_forward: 2048,
        norm_eps: NORM_EPS,
    },
    dense_layers: 1,
    experts: routed::Experts {
        count: 64,
        chosen: 2,
        latent: 256,
        width: 1536,
    },
    head_norm_eps: HEAD_NORM_EPS,
};

/// The prefix of the language model's tensors.
pub const LM: &str = "lm";
