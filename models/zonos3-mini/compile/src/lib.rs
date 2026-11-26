//! `zonos3-mini compile`: the checkpoint folder (Zyphra/ZONOS3-Mini's files at their paths in the
//! repository) → the three browser bundles: `speech` (the language model, its text rows,
//! tokenizer and default voices, and the MECT speaker encoder) and the two decoders, `codec`
//! (`keep2_plain`) and `codec-full` (`full_mr`).
//!
//! Renames to the runtime's vocabulary (`zonos3_mini::model`, `zonos3_mini::codec`), appends the
//! release text rows to the text table, splits fused projections (the dense feed-forward's
//! `w_in`, the experts' `gate_up_proj`, the delta rule's `in_proj` reordered to the block's
//! layout), permutes the attention's query and key rows from interleaved rotary pairs to halves,
//! and folds what does not depend on the request: weight norms, the decoder's layer scales into
//! the rows they scale, the per-head query temperatures into the heads' norms, each decoder
//! stage's output rows into the order its patch reads. Weights are then quantized per profile
//! and packed by `BundleWriter`.

mod codec;
mod encoder;
mod laci;
mod lm;
mod speaker;
mod steering;
mod voices;

use std::path::Path;

use bundle::{Manifest, Source, TOKENIZER_PART};
use compile::{BundleWriter, Checkpoint, Error, Profile as _, Tensors};
use kernels::DType;
use zonos3_mini::codec::Decoder;

const REPO: &str = "Zyphra/ZONOS3-Mini";
const REVISION: &str = "2921b8821772b0bd10a04456863d21abf9d2f283";
const LM_WEIGHTS: &str = "lm/zonos3_mini/model.pth";
const TEXT_ROWS: &str = "lm/zonos3_mini/text_rows/pause_tokens_s5000.pt";
const TEXT_ROWS_SPEC: &str = "lm/zonos3_mini/text_rows/pause_tokens_s5000.json";
const TOKENIZER: &str = "lm/zonos3_mini/tokenizer/superbpe8192.json";
const SPEAKER_WEIGHTS: &str = "speaker_encoders/ownmect_s2/ckpt_0037.pth";
const GENERATOR: &str = "autoencoder/generator.pt";
const TEACHER: &str = "autoencoder/teacher/model.safetensors";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Every weight f32 (parity).
    F32,
    /// The large matrices 7-bit.
    Q7,
}

impl compile::Profile for Profile {
    const ALL: &'static [Self] = &[Self::F32, Self::Q7];
    /// The speaker projection, the routes' queries and the condition rows are small and decide
    /// what a take reads (the conditions in 7 bits stop more cloned takes early); the MECT
    /// encoder is small and runs once per clip; the clip encoder's codebook projections pick the
    /// nearest code.
    const ALWAYS_F32: &'static [&'static str] = &[
        "lm.speaker",
        "lm.stack.queries",
        "speaker.",
        "lm.conditions",
        "encoder.codebooks.",
    ];

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q7 => "q7",
        }
    }

    /// The routers stay f32, so that a profile does not move the experts a row picks.
    fn matrix_dtype(self, name: &str) -> DType {
        match self {
            Self::Q7 if !name.ends_with(".router.weight") => DType::Q7b32,
            Self::F32 | Self::Q7 => DType::F32,
        }
    }
}

/// The `speech` bundle into `out`.
pub fn speech(checkpoint_dir: &Path, out: &Path, profile: Profile) -> Result<Manifest, Error> {
    let mut writer = BundleWriter::create(out)?;
    let mut tensors = Tensors::new(&mut writer, profile);
    let checkpoint = Checkpoint::read_pth(&checkpoint_dir.join(LM_WEIGHTS))?;
    let text_rows = Checkpoint::read_pth(&checkpoint_dir.join(TEXT_ROWS))?;
    lm::write(&checkpoint, &text_rows, &mut tensors)?;
    drop(checkpoint);
    let speaker = Checkpoint::read_pth(&checkpoint_dir.join(SPEAKER_WEIGHTS))?;
    speaker::write(&speaker, &mut tensors)?;
    voices::write(checkpoint_dir, &mut writer)?;
    laci::write(checkpoint_dir, &mut writer)?;
    steering::write(checkpoint_dir, &mut writer)?;
    writer.add_blob_file(TOKENIZER_PART, &checkpoint_dir.join(TOKENIZER))?;
    writer.add_blob_file(
        zonos3_mini::prompt::TEXT_ROWS_PART,
        &checkpoint_dir.join(TEXT_ROWS_SPEC),
    )?;
    finish(writer, profile)
}

/// The bundle of `decoder` into `out`.
pub fn codec(
    checkpoint_dir: &Path,
    out: &Path,
    (decoder, profile): (Decoder, Profile),
) -> Result<Manifest, Error> {
    let mut writer = BundleWriter::create(out)?;
    let mut tensors = Tensors::new(&mut writer, profile);
    let generator = Checkpoint::read_pth(&checkpoint_dir.join(GENERATOR))?;
    codec::write_quantizer(&generator, &mut tensors)?;
    drop(generator);
    let head = Checkpoint::read_pth(&checkpoint_dir.join(decoder.checkpoint()))?;
    codec::write_decoder(&head, decoder, &mut tensors)?;
    writer.add_blob(zonos3_mini::codec::DECODER_PART, decoder.name().as_bytes())?;
    finish(writer, profile)
}

/// The encoder's bundle (`zonos3_mini::codec::encoder`) into `out`.
pub fn encoder(checkpoint_dir: &Path, out: &Path, profile: Profile) -> Result<Manifest, Error> {
    let mut writer = BundleWriter::create(out)?;
    let mut tensors = Tensors::new(&mut writer, profile);
    let generator = Checkpoint::read_pth(&checkpoint_dir.join(GENERATOR))?;
    encoder::write_generator(&generator, &mut tensors)?;
    drop(generator);
    let teacher = Checkpoint::read(&checkpoint_dir.join(TEACHER))?;
    encoder::write_teacher(&teacher, &mut tensors)?;
    finish(writer, profile)
}

fn finish(writer: BundleWriter, profile: Profile) -> Result<Manifest, Error> {
    writer.finish(Source {
        repo: REPO.into(),
        revision: REVISION.into(),
        profile: profile.name().into(),
    })
}

/// The JSON of the file at `path`.
fn read_json(path: &Path) -> Result<serde_json::Value, Error> {
    let bytes = std::fs::read(path).map_err(|source| voices::io(path, source))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| Error::Format(format!("{}: {error}", path.display())))
}
