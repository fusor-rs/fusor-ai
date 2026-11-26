//! The MECT speaker encoder's tensors (`zonos3_mini::speaker`): every BatchNorm folded into the
//! convolution or linear before it (or, the pooled features', the linear after it), the grouped
//! 3×3 convolutions as depthwise taps per group member, the attention's projections fused.

use compile::{Checkpoint, Error, Tensors};
use zonos3_mini::speaker::SPEAKER;

use crate::Profile;

const SOURCE: &str = "modules.spk_model.model";
/// Blocks of each stage of MECT-B2.
const STAGES: [usize; 4] = [2, 4, 5, 3];
const BATCH_NORM_EPS: f32 = 1e-5;
const TAPS: usize = 9;

pub(crate) fn write(checkpoint: &Checkpoint, tensors: &mut Tensors<Profile>) -> Result<(), Error> {
    let backbone = format!("{SOURCE}.feature_extractor");
    let head = format!("{backbone}.head");
    let (weight, bias) = folded(checkpoint, &format!("{head}.0"), &format!("{head}.1"))?;
    tensors.linear(&format!("{SPEAKER}.stem"), bias.len(), &weight, Some(&bias))?;
    let mut index = 0;
    for (stage, blocks) in STAGES.iter().enumerate() {
        for block in 0..*blocks {
            let from = format!("{backbone}.mect_block{}.{block}", stage + 1);
            write_block(
                checkpoint,
                tensors,
                (&format!("{SPEAKER}.blocks.{index}"), &from),
            )?;
            index += 1;
        }
    }
    let dense = checkpoint.f32(&format!("{backbone}.dense3.inputs_weights"))?;
    tensors.add(
        &format!("{SPEAKER}.dense"),
        vec![STAGES.len(), dense.len() / STAGES.len()],
        &dense,
    )?;
    for (name, source) in [("pool1", "linear1"), ("pool2", "linear2")] {
        tensors.copy_linear(
            checkpoint,
            &format!("{SPEAKER}.{name}"),
            &format!("{SOURCE}.encoding_layers.{source}"),
        )?;
    }
    let (scale, shift) = batch_norm(checkpoint, &format!("{SOURCE}.bn"))?;
    let out = checkpoint.f32(&format!("{SOURCE}.linear.weight"))?;
    let zeros = vec![0.0; out.len() / scale.len()];
    tensors.linear_of_affine(&format!("{SPEAKER}.out"), (&out, zeros), (&scale, &shift))
}

fn write_block(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let mut residual = 0;
    while checkpoint.contains(&format!("{from}.cnn_block.{residual}.conv1.weight")) {
        let to = format!("{to}.residuals.{residual}");
        write_residual(
            checkpoint,
            tensors,
            (&to, &format!("{from}.cnn_block.{residual}")),
        )?;
        residual += 1;
    }
    if checkpoint.contains(&format!("{from}.reduce_conv.0.weight")) {
        let (weight, bias) = folded(
            checkpoint,
            &format!("{from}.reduce_conv.0"),
            &format!("{from}.reduce_conv.1"),
        )?;
        tensors.linear(&format!("{to}.reduce"), bias.len(), &weight, Some(&bias))?;
    }
    let position = format!("{from}.pos_conv.pos_conv");
    let (weight, bias) = folded(
        checkpoint,
        &format!("{position}.0"),
        &format!("{position}.1"),
    )?;
    tensors.linear(&format!("{to}.position"), bias.len(), &weight, Some(&bias))?;
    let attention = format!("{from}.transformer.attention");
    let projections = ["q_proj", "k_proj", "v_proj"].map(|name| format!("{attention}.{name}"));
    let mut qkv = Vec::new();
    let mut qkv_bias = Vec::new();
    for projection in &projections {
        qkv.extend(checkpoint.f32(&format!("{projection}.weight"))?);
        qkv_bias.extend(checkpoint.f32(&format!("{projection}.bias"))?);
    }
    tensors.linear(&format!("{to}.qkv"), qkv_bias.len(), &qkv, Some(&qkv_bias))?;
    let feed_forward = format!("{from}.transformer.feed_forward");
    let moe = format!("{feed_forward}.intermediate_dense.token_moe");
    for (name, source) in [
        ("project", format!("{from}.reduce_project.0")),
        ("position_out", format!("{position}.3")),
        ("out", format!("{attention}.out_proj")),
        ("gate", format!("{moe}.gate")),
        ("experts", format!("{moe}.experts")),
        ("ffn_out", format!("{feed_forward}.output_dense")),
        ("expand", format!("{from}.expansion_project.0")),
    ] {
        tensors.copy_linear(checkpoint, &format!("{to}.{name}"), &source)?;
    }
    for (name, source) in [
        ("project_norm", format!("{from}.reduce_project.1")),
        ("norm1", format!("{from}.transformer.layer_norm")),
        ("norm2", format!("{from}.transformer.final_layer_norm")),
    ] {
        tensors.copy_norm(checkpoint, &format!("{to}.{name}"), &source)?;
    }
    Ok(())
}

/// A residual block: its grouped convolutions as depthwise taps per group member, its pointwise
/// convolutions and shortcut with their BatchNorms folded.
fn write_residual(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let conv1 = checkpoint.f32(&format!("{from}.conv1.weight"))?;
    tensors.linear(&format!("{to}.conv1"), conv1.len() / TAPS, &conv1, None)?;
    let conv2 = checkpoint.f32(&format!("{from}.conv2.weight"))?;
    let group = checkpoint.shape(&format!("{from}.conv2.weight"))?[1];
    let outputs = conv2.len() / (group * TAPS);
    for member in 0..group {
        let taps: Vec<f32> = (0..outputs)
            .flat_map(|output| {
                let at = (output * group + member) * TAPS;
                conv2[at..at + TAPS].iter().copied()
            })
            .collect();
        tensors.linear(&format!("{to}.conv2.{member}"), outputs, &taps, None)?;
    }
    for (name, conv, norm) in [
        ("pw1", "conv_pw1", "bn1"),
        ("pw2", "conv_pw2", "bn2"),
        ("shortcut", "shortcut.0", "shortcut.1"),
    ] {
        let conv = format!("{from}.{conv}");
        if checkpoint.contains(&format!("{conv}.weight")) {
            let (weight, bias) = folded(checkpoint, &conv, &format!("{from}.{norm}"))?;
            tensors.linear(&format!("{to}.{name}"), bias.len(), &weight, Some(&bias))?;
        }
    }
    Ok(())
}

/// The convolution `conv` (weight, bias when it has one) followed by the BatchNorm `norm`, as
/// one: each output's row and bias times the norm's scale, its shift added.
fn folded(checkpoint: &Checkpoint, conv: &str, norm: &str) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let (scale, shift) = batch_norm(checkpoint, norm)?;
    let mut weight = checkpoint.f32(&format!("{conv}.weight"))?;
    compile::scale_rows(&mut weight, &scale);
    let bias_name = format!("{conv}.bias");
    let bias = if checkpoint.contains(&bias_name) {
        checkpoint.f32(&bias_name)?
    } else {
        vec![0.0; scale.len()]
    };
    let bias = bias
        .iter()
        .zip(&scale)
        .zip(&shift)
        .map(|((bias, scale), shift)| bias * scale + shift)
        .collect();
    Ok((weight, bias))
}

/// The BatchNorm `norm` as `x · scale + shift`.
fn batch_norm(checkpoint: &Checkpoint, norm: &str) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let part = |name: &str| checkpoint.f32(&format!("{norm}.{name}"));
    let (weight, bias, mean, variance) = (
        part("weight")?,
        part("bias")?,
        part("running_mean")?,
        part("running_var")?,
    );
    let scale: Vec<f32> = weight
        .iter()
        .zip(&variance)
        .map(|(weight, variance)| weight / (variance + BATCH_NORM_EPS).sqrt())
        .collect();
    let shift = bias
        .iter()
        .zip(&mean)
        .zip(&scale)
        .map(|((bias, mean), scale)| bias - mean * scale)
        .collect();
    Ok((scale, shift))
}
