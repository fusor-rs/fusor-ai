//! A decoder's tensors (`zonos3_mini::codec`): the quantizer's codebooks and output projections
//! and the semantic head, from the codec's generator; the decoder stages and the iSTFT head, from
//! the decoder's checkpoint.

use compile::{Checkpoint, Error, Table, Tensors, scale_rows};
use zonos3_mini::codec::{CODEC, Decoder, PATCH, RESIDUAL_CODEBOOKS, SEMANTIC_BLOCKS, STAGES};

use crate::Profile;

const QUANTIZER: &str = "generator.quantizer";
const SEMANTIC_HEAD: &str = "generator.semantic_head";
const TRAINABLE: &str = "trainable";
/// A reference stage's index: the decoder's stages alternate with their patches.
const STAGE_STRIDE: usize = 2;

pub(crate) fn write_quantizer(
    generator: &Checkpoint,
    tensors: &mut Tensors<Profile>,
) -> Result<(), Error> {
    let semantic = format!("{QUANTIZER}.semantic_quantizer.quantizers.0");
    codebook(
        generator,
        tensors,
        (&format!("{CODEC}.semantic"), &semantic),
    )?;
    for block in 0..SEMANTIC_BLOCKS {
        let to = format!("{CODEC}.semantic.blocks.{block}");
        convnext(
            generator,
            tensors,
            (&to, &format!("{SEMANTIC_HEAD}.{block}")),
        )?;
    }
    let out = format!("{SEMANTIC_HEAD}.{SEMANTIC_BLOCKS}");
    weight_normed(generator, tensors, (&format!("{CODEC}.semantic.out"), &out))?;
    for codebook_index in 0..RESIDUAL_CODEBOOKS {
        let from = format!("{QUANTIZER}.quantizer.quantizers.{codebook_index}");
        let to = format!("{CODEC}.residual.{codebook_index}");
        codebook(generator, tensors, (&to, &from))?;
    }
    Ok(())
}

pub(crate) fn write_decoder(
    head: &Checkpoint,
    decoder: Decoder,
    tensors: &mut Tensors<Profile>,
) -> Result<(), Error> {
    for (index, (stage, layers)) in STAGES.iter().zip(decoder.layers()).enumerate() {
        let to = format!("{CODEC}.stages.{index}");
        let from = format!("{TRAINABLE}.stages.{}", STAGE_STRIDE * index);
        let mut table = Table::default();
        table.one(
            format!("{to}.input.weight"),
            format!("{from}.input_proj.weight"),
        );
        table.write(head, tensors)?;
        for layer in 0..layers {
            moss_layer(
                head,
                tensors,
                (
                    &format!("{to}.layers.{layer}"),
                    &format!("{from}.layers.{layer}"),
                ),
            )?;
        }
        if let Some(outputs) = stage.output {
            let output = head.f32(&format!("{from}.output_proj.weight"))?;
            tensors.linear(
                &format!("{to}.output"),
                outputs,
                &patched(&output, outputs),
                None,
            )?;
        }
    }
    let to = format!("{CODEC}.head");
    let from = format!("{TRAINABLE}.head");
    for block in 0..zonos3_mini::codec::HEAD_BLOCKS {
        convnext(
            head,
            tensors,
            (
                &format!("{to}.blocks.{block}"),
                &format!("{from}.blocks.{block}"),
            ),
        )?;
    }
    tensors.copy_norm(head, &format!("{to}.norm"), &format!("{from}.norm"))?;
    for branch in 0..zonos3_mini::codec::BRANCHES {
        tensors.copy_linear(
            head,
            &format!("{to}.outs.{branch}"),
            &format!("{from}.outs.{branch}"),
        )?;
    }
    let mixer = head.f32(&format!("{from}.mixer.weight"))?;
    let branches = zonos3_mini::codec::BRANCHES;
    tensors.add(
        &format!("{to}.mixer"),
        vec![branches, mixer.len() / branches],
        &mixer,
    )
}

/// A quantizer's codebook and its weight-normed output projection.
fn codebook(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let mut table = Table::default();
    table.one(format!("{to}.codebook"), format!("{from}.codebook.weight"));
    table.write(checkpoint, tensors)?;
    weight_normed(
        checkpoint,
        tensors,
        (&format!("{to}.project"), &format!("{from}.out_proj")),
    )
}

/// A weight-normed 1-wide convolution as a linear: each output row `g · v / ‖v‖`.
fn weight_normed(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let weight = normed(checkpoint, from, ("weight_g", "weight_v"))?;
    let bias = checkpoint.f32(&format!("{from}.bias"))?;
    tensors.linear(to, bias.len(), &weight, Some(&bias))
}

/// The weight of a weight norm under `from`, its magnitudes `g` and directions `v` named
/// `names`: each output's row of `v` (over every other dimension) scaled to its magnitude.
pub(crate) fn normed(
    checkpoint: &Checkpoint,
    from: &str,
    (magnitudes, directions): (&str, &str),
) -> Result<Vec<f32>, Error> {
    let magnitudes = checkpoint.f32(&format!("{from}.{magnitudes}"))?;
    let mut weight = checkpoint.f32(&format!("{from}.{directions}"))?;
    let columns = weight.len() / magnitudes.len();
    let scales: Vec<f32> = weight
        .chunks_exact(columns)
        .zip(&magnitudes)
        .map(|(row, magnitude)| {
            let norm: f64 = row.iter().map(|&value| f64::from(value).powi(2)).sum();
            magnitude / norm.sqrt() as f32
        })
        .collect();
    scale_rows(&mut weight, &scales);
    Ok(weight)
}

/// A causal ConvNeXt block (`blocks::convnext`): the depthwise taps, the norm and the
/// feed-forward.
pub(crate) fn convnext(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let mut table = Table::default();
    table.one(format!("{to}.depthwise"), format!("{from}.dwconv.weight"));
    table.one(
        format!("{to}.depthwise_bias"),
        format!("{from}.dwconv.bias"),
    );
    table.write(checkpoint, tensors)?;
    tensors.copy_norm(checkpoint, &format!("{to}.norm"), &format!("{from}.norm"))?;
    tensors.copy_linear(checkpoint, &format!("{to}.up"), &format!("{from}.pwconv1"))?;
    tensors.copy_linear(
        checkpoint,
        &format!("{to}.down"),
        &format!("{from}.pwconv2"),
    )
}

/// A MOSS transformer layer as `blocks::transformer`'s Kyutai layer: its layer scales folded
/// into the rows of the projections they scale.
pub(crate) fn moss_layer(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    tensors.copy_norm(checkpoint, &format!("{to}.norm1"), &format!("{from}.norm1"))?;
    tensors.copy_norm(checkpoint, &format!("{to}.norm2"), &format!("{from}.norm2"))?;
    tensors.copy_linear(checkpoint, &format!("{to}.qkv"), &format!("{from}.qkv"))?;
    tensors.copy_linear(checkpoint, &format!("{to}.ff1"), &format!("{from}.ffn.0"))?;
    for (name, source, scale) in [
        ("out", "attention_out", "attention_scale"),
        ("ff2", "ffn.3", "ffn_scale"),
    ] {
        let mut weight = checkpoint.f32(&format!("{from}.{source}.weight"))?;
        let scales = checkpoint.f32(&format!("{from}.{scale}"))?;
        scale_rows(&mut weight, &scales);
        tensors.linear(&format!("{to}.{name}"), scales.len(), &weight, None)?;
    }
    Ok(())
}

/// An output projection's rows in the order its patch reads them: the patch makes `PATCH` rows
/// of `width / PATCH` channels of each, channel `c` of new row `j` being output `c · PATCH + j`,
/// so output `c · PATCH + j` moves to row `j · width / PATCH + c` and each new row is contiguous.
fn patched(weight: &[f32], width: usize) -> Vec<f32> {
    let rows: Vec<&[f32]> = weight.chunks_exact(weight.len() / width).collect();
    let channels = width / PATCH;
    let order = (0..width).map(|row| rows[(row % channels) * PATCH + row / channels]);
    order.flatten().copied().collect()
}
