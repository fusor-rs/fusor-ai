//! The encoder's tensors (`zonos3_mini::codec::encoder`): DAC's front, the stages, the semantic
//! encoder and head and the codebooks from the codec's generator; w2v-BERT 2.0 from its teacher.
//!
//! Folds each weight norm, the stages' layer scales, the teacher's half steps into its
//! feed-forwards' `ff2`, and each patch into the input columns of the stage after it: a stage
//! reads a patch's rows end to end, where the reference reads channel `c` of patch row `j` at
//! `c · patch + j`.

use compile::{Checkpoint, Error, Tensors, scale_rows};
use zonos3_mini::codec::encoder::ENCODER;

use crate::Profile;
use crate::codec::{convnext, moss_layer, normed};

const GENERATOR: &str = "generator";
const FRONT_CHANNELS: usize = 64;
const FRONT_BLOCKS: usize = 2;
const UNITS: usize = 3;
/// The reference's index of each stage, and each one's patch: the front's 23 rows, then 2.
const STAGES: [(usize, usize); 5] = [(4, 23), (6, 2), (8, 2), (10, 2), (12, 2)];
const STAGE_LAYERS: [usize; 5] = [12, 12, 12, 12, 32];
const SEMANTIC_BLOCKS: usize = 4;
const RESIDUAL_CODEBOOKS: usize = 9;
const TEACHER_LAYERS: usize = 16;
/// What the teacher's feed-forwards' outputs are weighed by: a half step.
const HALF_STEP: f32 = 0.5;

pub(crate) fn write_generator(
    generator: &Checkpoint,
    tensors: &mut Tensors<Profile>,
) -> Result<(), Error> {
    front(generator, tensors)?;
    let mut inputs = FRONT_CHANNELS << FRONT_BLOCKS;
    for (index, ((source, patch), layers)) in STAGES.iter().zip(STAGE_LAYERS).enumerate() {
        let (to, from) = (
            format!("{ENCODER}.stages.{index}"),
            format!("{GENERATOR}.encoder.{source}"),
        );
        let input = generator.f32(&format!("{from}.input_proj.weight"))?;
        let width = generator.shape(&format!("{from}.input_proj.weight"))?[0];
        tensors.linear(
            &format!("{to}.input"),
            width,
            &patched_columns(&input, inputs, *patch),
            None,
        )?;
        for layer in 0..layers {
            moss_layer(
                generator,
                tensors,
                (
                    &format!("{to}.layers.{layer}"),
                    &format!("{from}.layers.{layer}"),
                ),
            )?;
        }
        tensors.copy_linear(
            generator,
            &format!("{to}.output"),
            &format!("{from}.output_proj"),
        )?;
        inputs = generator.shape(&format!("{from}.output_proj.weight"))?[0];
    }
    semantic(generator, tensors)
}

/// The front: its first conv's taps, then per block its residual units, Snake and strided conv.
fn front(generator: &Checkpoint, tensors: &mut Tensors<Profile>) -> Result<(), Error> {
    let first = format!("{GENERATOR}.encoder.0.conv");
    let weight = normed(
        generator,
        &first,
        (
            "parametrizations.weight.original0",
            "parametrizations.weight.original1",
        ),
    )?;
    tensors.vector(&format!("{ENCODER}.front.first.weight"), &weight)?;
    tensors.vector(
        &format!("{ENCODER}.front.first.bias"),
        &generator.f32(&format!("{first}.bias"))?,
    )?;
    for block in 0..FRONT_BLOCKS {
        let (to, from) = (
            format!("{ENCODER}.front.blocks.{block}"),
            format!("{GENERATOR}.encoder.{}.module.block", block + 1),
        );
        for unit in 0..UNITS {
            let (unit_to, unit_from) = (
                format!("{to}.units.{unit}"),
                format!("{from}.{unit}.module.block"),
            );
            snake(
                generator,
                tensors,
                (&format!("{unit_to}.snake1"), &format!("{unit_from}.0")),
            )?;
            conv(
                generator,
                tensors,
                (&format!("{unit_to}.conv1"), &format!("{unit_from}.1.conv")),
            )?;
            snake(
                generator,
                tensors,
                (&format!("{unit_to}.snake2"), &format!("{unit_from}.2")),
            )?;
            conv(
                generator,
                tensors,
                (&format!("{unit_to}.conv2"), &format!("{unit_from}.3.conv")),
            )?;
        }
        snake(
            generator,
            tensors,
            (&format!("{to}.snake"), &format!("{from}.{UNITS}")),
        )?;
        conv(
            generator,
            tensors,
            (&format!("{to}.down"), &format!("{from}.{}.conv", UNITS + 1)),
        )?;
    }
    Ok(())
}

/// The semantic encoder and head, and every codebook with its input and output projections.
fn semantic(generator: &Checkpoint, tensors: &mut Tensors<Profile>) -> Result<(), Error> {
    let old_style = ("weight_g", "weight_v");
    let encoder = format!("{GENERATOR}.semantic_encoder");
    let weight = normed(generator, &format!("{encoder}.0"), old_style)?;
    let bias = generator.f32(&format!("{encoder}.0.bias"))?;
    let rows = bias.len();
    tensors.linear(
        &format!("{ENCODER}.semantic.input"),
        rows,
        &weight,
        Some(&bias),
    )?;
    let head = format!("{GENERATOR}.semantic_head");
    for block in 0..SEMANTIC_BLOCKS {
        convnext(
            generator,
            tensors,
            (
                &format!("{ENCODER}.semantic.blocks.{block}"),
                &format!("{encoder}.{}", block + 1),
            ),
        )?;
        convnext(
            generator,
            tensors,
            (
                &format!("{ENCODER}.head.blocks.{block}"),
                &format!("{head}.{block}"),
            ),
        )?;
    }
    let out = format!("{head}.{SEMANTIC_BLOCKS}");
    let weight = normed(generator, &out, old_style)?;
    let bias = generator.f32(&format!("{out}.bias"))?;
    tensors.linear(
        &format!("{ENCODER}.head.out"),
        bias.len(),
        &weight,
        Some(&bias),
    )?;
    let quantizer = format!("{GENERATOR}.quantizer");
    let sources = std::iter::once(format!("{quantizer}.semantic_quantizer.quantizers.0")).chain(
        (0..RESIDUAL_CODEBOOKS).map(|index| format!("{quantizer}.quantizer.quantizers.{index}")),
    );
    for (index, from) in sources.enumerate() {
        let to = format!("{ENCODER}.codebooks.{index}");
        let codebook = generator.f32(&format!("{from}.codebook.weight"))?;
        let rows = generator.shape(&format!("{from}.codebook.weight"))?[0];
        tensors.add(
            &format!("{to}.codebook"),
            vec![rows, codebook.len() / rows],
            &codebook,
        )?;
        for (name, source) in [("input", "in_proj"), ("project", "out_proj")] {
            let projection = format!("{from}.{source}");
            let weight = normed(generator, &projection, old_style)?;
            let bias = generator.f32(&format!("{projection}.bias"))?;
            tensors.linear(&format!("{to}.{name}"), bias.len(), &weight, Some(&bias))?;
        }
    }
    Ok(())
}

/// A snake's `α`, one per channel.
fn snake(
    generator: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    tensors.vector(to, &generator.f32(&format!("{from}.alpha"))?)
}

/// A weight-normed conv, `[out, in, k]`, as `[out, k · in]`, oldest tap first, with its bias.
fn conv(
    generator: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let names = (
        "parametrizations.weight.original0",
        "parametrizations.weight.original1",
    );
    let weight = normed(generator, from, names)?;
    let shape = generator.shape(&format!("{from}.{}", names.1))?;
    let [outputs, inputs, taps] = shape else {
        return Err(Error::Format(format!("{from}: not a 1-D conv weight")));
    };
    let mut matrix = Vec::with_capacity(weight.len());
    for output in 0..*outputs {
        for tap in 0..*taps {
            matrix.extend((0..*inputs).map(|input| weight[(output * inputs + input) * taps + tap]));
        }
    }
    let bias = generator.f32(&format!("{from}.bias"))?;
    tensors.linear(to, *outputs, &matrix, Some(&bias))
}

/// `weight`'s columns (`channels · patch` of them, channel `c` of patch row `j` at `c · patch +
/// j`) in the order of a patch's rows end to end: column `j · channels + c`.
fn patched_columns(weight: &[f32], channels: usize, patch: usize) -> Vec<f32> {
    let columns = channels * patch;
    let mut out = Vec::with_capacity(weight.len());
    for row in weight.chunks_exact(columns) {
        out.extend((0..columns).map(|column| row[(column % channels) * patch + column / channels]));
    }
    out
}

/// w2v-BERT 2.0's first `TEACHER_LAYERS` layers and its feature projection.
pub(crate) fn write_teacher(
    teacher: &Checkpoint,
    tensors: &mut Tensors<Profile>,
) -> Result<(), Error> {
    let to = format!("{ENCODER}.teacher");
    tensors.copy_norm(
        teacher,
        &format!("{to}.projection.norm"),
        "feature_projection.layer_norm",
    )?;
    tensors.copy_linear(
        teacher,
        &format!("{to}.projection.linear"),
        "feature_projection.projection",
    )?;
    for layer in 0..TEACHER_LAYERS {
        let (to, from) = (
            format!("{to}.layers.{layer}"),
            format!("encoder.layers.{layer}"),
        );
        for (name, source) in [("ff1", "ffn1"), ("ff2", "ffn2")] {
            tensors.copy_norm(
                teacher,
                &format!("{to}.{name}.norm"),
                &format!("{from}.{source}_layer_norm"),
            )?;
            tensors.copy_linear(
                teacher,
                &format!("{to}.{name}.ff1"),
                &format!("{from}.{source}.intermediate_dense"),
            )?;
            let down = format!("{from}.{source}.output_dense");
            let mut weight = teacher.f32(&format!("{down}.weight"))?;
            let mut bias = teacher.f32(&format!("{down}.bias"))?;
            scale_rows(&mut weight, &vec![HALF_STEP; bias.len()]);
            bias.iter_mut().for_each(|value| *value *= HALF_STEP);
            tensors.linear(
                &format!("{to}.{name}.ff2"),
                bias.len(),
                &weight,
                Some(&bias),
            )?;
        }
        attention(teacher, tensors, (&format!("{to}.attention"), &from))?;
        convolution(
            teacher,
            tensors,
            (&format!("{to}.conv"), &format!("{from}.conv_module")),
        )?;
        tensors.copy_norm(
            teacher,
            &format!("{to}.norm"),
            &format!("{from}.final_layer_norm"),
        )?;
    }
    Ok(())
}

/// Layer `layer`'s attention: its norm, its queries', keys' and values' projections as one, its
/// distance embeddings and its output projection.
fn attention(
    teacher: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, layer): (&str, &str),
) -> Result<(), Error> {
    tensors.copy_norm(
        teacher,
        &format!("{to}.norm"),
        &format!("{layer}.self_attn_layer_norm"),
    )?;
    let from = format!("{layer}.self_attn");
    let (mut weight, mut bias) = (Vec::new(), Vec::new());
    for part in ["q", "k", "v"] {
        weight.extend(teacher.f32(&format!("{from}.linear_{part}.weight"))?);
        bias.extend(teacher.f32(&format!("{from}.linear_{part}.bias"))?);
    }
    tensors.linear(&format!("{to}.qkv"), bias.len(), &weight, Some(&bias))?;
    let distances = teacher.f32(&format!("{from}.distance_embedding.weight"))?;
    tensors.vector(&format!("{to}.distances"), &distances)?;
    tensors.copy_linear(teacher, &format!("{to}.out"), &format!("{from}.linear_out"))
}

/// The convolution module: its norms, its pointwise projections and its depthwise taps, tap
/// major.
fn convolution(
    teacher: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    tensors.copy_norm(
        teacher,
        &format!("{to}.norm"),
        &format!("{from}.layer_norm"),
    )?;
    tensors.copy_norm(
        teacher,
        &format!("{to}.depthwise_norm"),
        &format!("{from}.depthwise_layer_norm"),
    )?;
    for (name, source) in [
        ("pointwise1", "pointwise_conv1"),
        ("pointwise2", "pointwise_conv2"),
    ] {
        tensors.copy_linear(
            teacher,
            &format!("{to}.{name}"),
            &format!("{from}.{source}"),
        )?;
    }
    let depthwise = format!("{from}.depthwise_conv.weight");
    let taps = teacher.f32(&depthwise)?;
    let kernel = teacher.shape(&depthwise)?[2];
    let channels = taps.len() / kernel;
    let tap_major: Vec<f32> = (0..kernel * channels)
        .map(|at| taps[(at % channels) * kernel + at / channels])
        .collect();
    tensors.vector(&format!("{to}.depthwise"), &tap_major)
}
