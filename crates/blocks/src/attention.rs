//! Softmax attention without a mask over the rows of shared buffers: every query of an image
//! sees every key of that image (a spatial self-attention, or a cross-attention to a context).
//!
//! Both products run on the int8 kernels. Per (image, head), a thread quantizes the keys as
//! `Q7b32` rows and the values transposed (a row per channel, a column per key), each padded
//! with zeros to whole blocks; a unit's queries are quantized as the activations of `Q·Kᵀ`, and
//! their exponentials as those of `P·Vᵀ`, whose outputs are divided by the exponentials' sums
//! (the softmax's normalization, on `head_dim` values rather than every key's). The keys lose
//! their mean first (SageAttention's smoothing): that shifts all of a query's scores alike,
//! which the softmax ignores, and leaves the quantization a smaller range. `attend` splits
//! (image, head, block of `QUERY_BLOCK` queries) units over the team; a thread quantizes a head
//! once for its consecutive units. Models attend on their own buffers with it too (Iris's
//! transformer).

use std::ops::Range;

use kernels::ops::Exponentials;
use kernels::{BLOCK, QUAD, QuantizedMatrix, QuantizedRows, matmul};
use team::{Ctx, SharedBuf};

/// Queries per unit.
const QUERY_BLOCK: usize = BLOCK;

/// The rows of a query, key or value operand: head `h` of row `r` is the `head_dim` values at
/// `r · stride + offset + h · head_dim`.
#[derive(Clone, Copy)]
pub struct Operand<'buf> {
    pub values: &'buf [f32],
    pub stride: usize,
    pub offset: usize,
}

/// One attention: `images` images, each of `queries` query rows over `keys` key and value rows,
/// in `heads` query heads of `head_dim` over `kv_heads` key and value heads, each shared by
/// consecutive query heads.
pub struct Call<'buf> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub images: usize,
    pub queries: usize,
    pub keys: usize,
    pub query: Operand<'buf>,
    pub key: Operand<'buf>,
    pub value: Operand<'buf>,
    pub exponentials: Exponentials,
}

/// One thread's working set.
#[derive(Default)]
pub struct Scratch {
    /// The (image, key head) whose keys and values are quantized.
    head: Option<(usize, usize)>,
    keys: QuantizedMatrix,
    values: QuantizedMatrix,
    /// The keys' mean, and a row on its way into `keys` or `values`.
    mean: Vec<f32>,
    row: Vec<f32>,
    /// A unit's queries, padded; then their scores and their exponentials, padded, and the
    /// exponentials' sum of each query.
    queries: Vec<f32>,
    scores: Vec<f32>,
    sums: Vec<f32>,
    quant: QuantizedRows,
}

impl Operand<'_> {
    fn head(&self, row: usize, head: usize, head_dim: usize) -> &[f32] {
        let start = row * self.stride + self.offset + head * head_dim;
        &self.values[start..start + head_dim]
    }
}

/// `length` rounded up to whole blocks.
fn padded(length: usize) -> usize {
    length.div_ceil(BLOCK) * BLOCK
}

/// This thread's share of `call` into `out`, rows of `heads · head_dim` values, the scores
/// scaled by `1/√head_dim`.
pub fn attend(ctx: &Ctx, call: &Call, out: &SharedBuf, scratch: &mut Scratch) {
    let blocks = call.queries.div_ceil(QUERY_BLOCK);
    scratch.head = None;
    for unit in ctx.split(call.images * call.heads * blocks, 1) {
        let (pair, block) = (unit / blocks, unit % blocks);
        let (image, head) = (pair / call.heads, pair % call.heads);
        let key_head = (image, head / (call.heads / call.kv_heads));
        if scratch.head != Some(key_head) {
            scratch.quantize(call, key_head);
        }
        let first = block * QUERY_BLOCK;
        let queries = first..(first + QUERY_BLOCK).min(call.queries);
        scratch.unit(call, (image, head), queries, out);
    }
}

impl Scratch {
    /// The keys and the transposed values of `(image, key head)`, padded. Never inlined, as `unit`.
    #[inline(never)]
    fn quantize(&mut self, call: &Call, (image, head): (usize, usize)) {
        let (head_dim, keys) = (call.head_dim, call.keys);
        let first = image * keys;
        self.mean.clear();
        self.mean.resize(head_dim, 0.0);
        for key in first..first + keys {
            let row = call.key.head(key, head, head_dim);
            for (sum, value) in self.mean.iter_mut().zip(row) {
                *sum += value;
            }
        }
        for sum in &mut self.mean {
            *sum /= keys as f32;
        }
        self.keys.reset(padded(head_dim));
        self.keys.extend(keys);
        self.row.clear();
        self.row.resize(padded(head_dim), 0.0);
        for (index, key) in (first..first + keys).enumerate() {
            let row = call.key.head(key, head, head_dim);
            for ((slot, value), mean) in self.row.iter_mut().zip(row).zip(&self.mean) {
                *slot = value - mean;
            }
            for (block, values) in self.row.as_chunks::<BLOCK>().0.iter().enumerate() {
                self.keys.set_block(index, block, values);
            }
        }
        self.values.reset(padded(keys));
        self.values.extend(head_dim);
        for (block, start) in (0..keys).step_by(BLOCK).enumerate() {
            let rows = first + start..first + (start + BLOCK).min(keys);
            self.transpose(call, head, rows);
            for (channel, values) in self.row.as_chunks::<BLOCK>().0.iter().enumerate() {
                self.values.set_block(channel, block, values);
            }
        }
        self.head = Some((image, head));
    }

    /// `row` = one block of the transposed values: each channel's values at the keys `rows` (at
    /// most a block of them, zeros past them). A key's values are read where they lie, once,
    /// and not a channel at a time across every key's row.
    fn transpose(&mut self, call: &Call, head: usize, rows: Range<usize>) {
        self.row.clear();
        self.row.resize(call.head_dim * BLOCK, 0.0);
        for (column, key) in rows.enumerate() {
            let value = call.value.head(key, head, call.head_dim);
            for (channel, component) in value.iter().enumerate() {
                self.row[channel * BLOCK + column] = *component;
            }
        }
    }

    /// The attention of `queries` of `(image, head)` into `out`.
    ///
    /// Never inlined: V8 optimizes a wasm function only on a later call, once its tiering
    /// budget is spent, never a loop already running (no on-stack replacement); inlined into
    /// the stack's forward, which is entered once per image, this would run in baseline code
    /// for the whole image.
    #[inline(never)]
    fn unit(
        &mut self,
        call: &Call,
        (image, head): (usize, usize),
        queries: Range<usize>,
        out: &SharedBuf,
    ) {
        let Self {
            keys,
            values,
            queries: padded_queries,
            scores,
            sums,
            quant,
            ..
        } = self;
        let (head_dim, width) = (call.head_dim, padded(call.head_dim));
        let first = image * call.queries + queries.start;
        padded_queries.clear();
        padded_queries.resize(queries.len() * width, 0.0);
        for (row, padded_query) in padded_queries.chunks_exact_mut(width).enumerate() {
            padded_query[..head_dim].copy_from_slice(call.query.head(first + row, head, head_dim));
        }
        let (keys_matrix, columns) = (keys.matrix(), padded(call.keys));
        let keys = call.keys.next_multiple_of(QUAD);
        scores.resize(queries.len() * columns, 0.0);
        // The product writes `keys` columns of every row; the padding past them must be zero.
        for row in scores.chunks_exact_mut(columns) {
            row[keys..].fill(0.0);
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let input = quant.input(&keys_matrix, padded_queries);
        // Moved into the store, the scores as a slice: through references the product loads
        // their pointer and length, the row's width and the scale again at each of its stores,
        // any of which may be what the store before wrote.
        let scaled_scores = scores.as_mut_slice();
        matmul(&keys_matrix, &input, 0..keys, move |row, key, values| {
            let scaled = values.map(|value| value * scale);
            scaled_scores[row * columns + key..][..QUAD].copy_from_slice(&scaled);
        });
        sums.clear();
        let rows = scores.chunks_exact_mut(columns);
        sums.extend(rows.map(|row| 1.0 / call.exponentials.apply(&mut row[..call.keys])));
        let values_matrix = values.matrix();
        let input = quant.input(&values_matrix, scores);
        let stride = call.heads * head_dim;
        let head_offset = head * head_dim;
        let inv_sums = sums.as_slice();
        matmul(
            &values_matrix,
            &input,
            0..head_dim,
            move |row, channel, values| {
                let inv_sum = inv_sums[row];
                let at = (first + row) * stride + head_offset + channel;
                let scaled = values.map(|value| value * inv_sum);
                out.part(at..at + QUAD).copy_from_slice(&scaled);
            },
        );
    }
}
