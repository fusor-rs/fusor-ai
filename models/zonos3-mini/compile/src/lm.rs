//! The language model's tensors (`zonos3_mini::model`, `blocks::hybrid::routed`): embeddings,
//! the speaker projection, the condition tables, the stack and the head.

use compile::{Checkpoint, Error, Layout, Table, Tensors};
use zonos3_mini::model::{CODEBOOKS, HIDDEN, LM, STACK};

use crate::Profile;

/// The release text rows' tensor in their file.
const EXTRA_ROWS: &str = "rows";

pub(crate) fn write(
    checkpoint: &Checkpoint,
    text_rows: &Checkpoint,
    tensors: &mut Tensors<Profile>,
) -> Result<(), Error> {
    let mut table = Table::default();
    for codebook in 0..CODEBOOKS {
        table.one(
            format!("{LM}.embed.{codebook}"),
            format!("multi_embedder.embedders.{codebook}.weight"),
        );
    }
    table.linear(
        &format!("{LM}.speaker"),
        &["speaker_projection".into()],
        &Layout::AsIs,
    );
    for condition in 0..zonos3_mini::model::CONDITIONS.len() {
        table.one(
            format!("{LM}.conditions.{condition}"),
            format!("condition_embeddings.{condition}.weight"),
        );
    }
    table.one(
        format!("{LM}.stack.queries"),
        "block_attnres_queries".into(),
    );
    table.one(format!("{LM}.stack.norm"), "out_norm.weight".into());
    table.one(format!("{LM}.head.weight"), "multi_output.weight".into());
    table.write(checkpoint, tensors)?;
    let mut text = checkpoint.f32(&format!("multi_embedder.embedders.{CODEBOOKS}.weight"))?;
    text.extend(text_rows.f32(EXTRA_ROWS)?);
    tensors.add(
        &format!("{LM}.embed.text"),
        vec![text.len() / HIDDEN, HIDDEN],
        &text,
    )?;
    for layer in 0..STACK.stack.layers {
        write_layer(checkpoint, tensors, layer)?;
    }
    Ok(())
}

fn write_layer(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    layer: usize,
) -> Result<(), Error> {
    let to = format!("{LM}.stack.layers.{layer}");
    let from = format!("layers.{layer}");
    for (name, source) in [("input_norm", "attention_norm"), ("post_norm", "ffn_norm")] {
        let weight = checkpoint.f32(&format!("{from}.{source}.weight"))?;
        tensors.vector(&format!("{to}.{name}"), &weight)?;
    }
    if (layer + 1).is_multiple_of(STACK.stack.attention_interval) {
        attention(checkpoint, tensors, (&to, &from))?;
    } else {
        delta(checkpoint, tensors, (&to, &from))?;
    }
    if layer < STACK.dense_layers {
        dense(checkpoint, tensors, (&to, &from))
    } else {
        experts(checkpoint, tensors, (&to, &from))
    }
}

/// The gated delta rule: `in_proj`'s rows (queries, keys, values, `z`, `a`, `b`) reordered to the
/// block's (`a` after `b`), the convolution's taps per channel, the gated norm, the output.
fn delta(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let delta = STACK.stack.delta;
    let input = checkpoint.f32(&format!("{from}.attention.in_proj.weight"))?;
    let heads = delta.value_heads;
    let qkvz = 2 * delta.key_heads * delta.key_dim + 2 * heads * delta.value_dim;
    let rows = |range: std::ops::Range<usize>| &input[range.start * HIDDEN..range.end * HIDDEN];
    let reordered = [
        rows(0..qkvz),
        rows(qkvz + heads..qkvz + 2 * heads),
        rows(qkvz..qkvz + heads),
    ]
    .concat();
    let input_rows = reordered.len() / HIDDEN;
    tensors.linear(&format!("{to}.input"), input_rows, &reordered, None)?;
    let mut table = Table::default();
    for (name, source) in [
        ("conv", "conv.weight"),
        ("a_log", "A_log"),
        ("dt_bias", "dt_bias"),
        ("norm", "out_weight"),
        ("out.weight", "wo.weight"),
    ] {
        table.one(format!("{to}.{name}"), format!("{from}.attention.{source}"));
    }
    table.write(checkpoint, tensors)
}

/// Global attention: the fused projection of the query heads, key heads, value heads and the
/// heads' gates, each query and key head's rows permuted from interleaved rotary pairs to halves
/// (the heads' norms are weightless, so the scores are unchanged); the query heads' norms hold
/// their temperatures `|temp|`, the key heads' are ones.
fn attention(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let shape = STACK.stack.attention;
    let head_dim = shape.head_dim;
    let queries = checkpoint.f32(&format!("{from}.attention.wq.weight"))?;
    let keys_values = checkpoint.f32(&format!("{from}.attention.wkv.weight"))?;
    let gates = checkpoint.f32(&format!("{from}.attention.gater.weight"))?;
    let (keys, values) = keys_values.split_at(keys_values.len() / 2);
    let fused = [
        halves(&queries, head_dim).as_slice(),
        &halves(keys, head_dim),
        values,
        &gates,
    ]
    .concat();
    tensors.linear(&format!("{to}.qkv"), fused.len() / HIDDEN, &fused, None)?;
    let temperatures = checkpoint.f32(&format!("{from}.attention.temp"))?;
    let query_norm: Vec<f32> = temperatures
        .iter()
        .flat_map(|temperature| std::iter::repeat_n(temperature.abs(), head_dim))
        .collect();
    tensors.vector(&format!("{to}.q_norm"), &query_norm)?;
    tensors.vector(&format!("{to}.k_norm"), &vec![1.0; head_dim])?;
    let out = checkpoint.f32(&format!("{from}.attention.wo.weight"))?;
    tensors.linear(&format!("{to}.o"), HIDDEN, &out, None)
}

/// `weights`' rows, heads of `head_dim` rows each, with each head's interleaved pairs
/// `(2i, 2i + 1)` moved to halves `(i, i + head_dim / 2)`.
fn halves(weights: &[f32], head_dim: usize) -> Vec<f32> {
    let half = head_dim / 2;
    let rows = weights.as_chunks::<HIDDEN>().0;
    let order = (0..rows.len()).map(|row| {
        let (head, within) = (row / head_dim, row % head_dim);
        let source = if within < half {
            2 * within
        } else {
            2 * (within - half) + 1
        };
        &rows[head * head_dim + source]
    });
    order.flatten().copied().collect()
}

/// Layer 0's SiLU-gated feed-forward: `w_in`'s second half gates its first.
fn dense(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let width = STACK.stack.feed_forward;
    let inner = checkpoint.f32(&format!("{from}.feed_forward.w_in.weight"))?;
    let (up, gate) = inner.split_at(width * HIDDEN);
    tensors.linear(&format!("{to}.gate"), width, gate, None)?;
    tensors.linear(&format!("{to}.up"), width, up, None)?;
    let down = checkpoint.f32(&format!("{from}.feed_forward.w_out.weight"))?;
    tensors.linear(&format!("{to}.down"), HIDDEN, &down, None)
}

/// A latent mixture of experts: its router, the latent projections and each expert's
/// `gate_up_proj` (gate rows first) split.
fn experts(
    checkpoint: &Checkpoint,
    tensors: &mut Tensors<Profile>,
    (to, from): (&str, &str),
) -> Result<(), Error> {
    let experts = STACK.experts;
    let feed_forward = format!("{from}.feed_forward");
    let mut table = Table::default();
    for (name, source) in [
        ("router_norm", "router.rmsnorm_eda.weight"),
        ("router.weight", "router.router_linear.weight"),
        ("router_bias", "router.balancing_biases"),
        ("latent_down.weight", "latent_down.weight"),
        ("latent_up.weight", "latent_up.weight"),
    ] {
        table.one(format!("{to}.{name}"), format!("{feed_forward}.{source}"));
    }
    table.write(checkpoint, tensors)?;
    let gate_up = checkpoint.f32(&format!("{feed_forward}.experts.gate_up_proj"))?;
    let down = checkpoint.f32(&format!("{feed_forward}.experts.down_proj"))?;
    let (latent, width) = (experts.latent, experts.width);
    let gate_ups = gate_up.chunks_exact(2 * width * latent);
    for (expert, (gate_up, down)) in gate_ups.zip(down.chunks_exact(latent * width)).enumerate() {
        let name = format!("{to}.experts.{expert}");
        let (gate, up) = gate_up.split_at(width * latent);
        tensors.linear(&format!("{name}.gate"), width, gate, None)?;
        tensors.linear(&format!("{name}.up"), width, up, None)?;
        tensors.linear(&format!("{name}.down"), latent, down, None)?;
    }
    Ok(())
}
