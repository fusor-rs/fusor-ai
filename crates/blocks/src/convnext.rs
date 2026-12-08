//! A causal ConvNeXt block (Code2Wav's; ZONOS3's codec heads): a depthwise causal conv, a
//! LayerNorm over the channels, a feed-forward `hidden` wide with an exact GELU, and the block's
//! input added back. A checkpoint's `gamma` is folded into the feed-forward's last layer by its
//! compiler.
//!
//! Tensors under a prefix `p`: `p.depthwise` (`[channels, kernel]`, each channel's taps, oldest
//! first), `p.depthwise_bias`, the LayerNorm `p.norm`, and the linears `p.up` and `p.down`.

use bundle::{Load, Scope, Store};
use kernels::conv::{Patches, project_rows_quads};
use kernels::ops::{gelu_erf_sweep, mul_add_f32};
use kernels::{COLUMN_ALIGN, Linear, QUAD, QuantizedRows, ROWS_PER_CALL, Table, Vector};
use team::{Ctx, PerThread, SharedBuf};

use crate::norm::LayerNorm;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub channels: usize,
    pub kernel: usize,
    /// The feed-forward's inner width.
    pub hidden: usize,
    pub norm_eps: f32,
}

pub struct ConvNext {
    channels: usize,
    hidden: usize,
    /// `[kernel, channels]`: tap `j` of every channel, contiguous.
    taps: Vec<f32>,
    bias: Vector,
    norm: LayerNorm,
    up: Linear,
    down: Linear,
    norm_eps: f32,
}

impl Load for ConvNext {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let Shape {
            channels,
            kernel,
            hidden,
            norm_eps,
        } = shape;
        let mut scope = Scope::new(store, prefix);
        let depthwise: Table = scope.load("depthwise", [channels, kernel])?;
        let taps = depthwise.dequantize();
        let taps = (0..kernel)
            .flat_map(|tap| (0..channels).map(move |channel| (channel, tap)))
            .map(|(channel, tap)| taps[channel * kernel + tap])
            .collect();
        Ok(Self {
            channels,
            hidden,
            taps,
            bias: scope.load("depthwise_bias", channels)?,
            norm: scope.load("norm", channels)?,
            up: scope.load("up", [hidden, channels])?,
            down: scope.load("down", [channels, hidden])?,
            norm_eps,
        })
    }
}

/// The activations of a call of up to `rows` rows, which every block of a stream shares.
pub struct Buffers {
    depthwise: SharedBuf,
    normed: SharedBuf,
    hidden: SharedBuf,
    patches: PerThread<Patches>,
    quant: PerThread<QuantizedRows>,
}

impl Buffers {
    pub fn new(shape: &Shape, rows: usize, threads: usize) -> Self {
        let Shape {
            channels, hidden, ..
        } = *shape;
        Self {
            depthwise: SharedBuf::new(rows * channels),
            normed: SharedBuf::new(rows * channels),
            hidden: SharedBuf::new(rows * hidden),
            patches: PerThread::new(threads, Patches::default),
            quant: PerThread::new(threads, QuantizedRows::default),
        }
    }
}

/// One block's call: `rows` rows of `input` after the `history` of its rows, the result into
/// `target`.
pub struct Call<'call> {
    pub history: &'call SharedBuf,
    pub input: &'call SharedBuf,
    pub target: &'call SharedBuf,
    pub rows: usize,
}

impl ConvNext {
    /// Inside a team run, four phases with barriers between them; the caller barriers before
    /// `target` is read.
    pub fn forward(&self, ctx: &Ctx, buffers: &Buffers, call: &Call) {
        self.depthwise(ctx, buffers, call);
        ctx.barrier();
        self.normalize(ctx, buffers, call.rows);
        ctx.barrier();
        self.expand(ctx, buffers, call.rows);
        ctx.barrier();
        self.contract(ctx, buffers, call);
    }

    /// This thread's channels of the depthwise conv of every row.
    fn depthwise(&self, ctx: &Ctx, buffers: &Buffers, call: &Call) {
        let channels = self.channels;
        let kept = self.taps.len() / channels - 1;
        let (history, input) = (call.history.read(), call.input.read());
        let mine = ctx.split(channels, 1);
        for row in 0..call.rows {
            let out = buffers
                .depthwise
                .part(row * channels + mine.start..row * channels + mine.end);
            out.copy_from_slice(&self.bias.values()[mine.clone()]);
            for (tap, weights) in self.taps.chunks_exact(channels).enumerate() {
                let source = row + tap;
                let values = match source.checked_sub(kept) {
                    Some(fresh) => &input[fresh * channels..][..channels],
                    None => &history[source * channels..][..channels],
                };
                mul_add_f32(out, &values[mine.clone()], &weights[mine.clone()]);
            }
        }
    }

    fn normalize(&self, ctx: &Ctx, buffers: &Buffers, rows: usize) {
        let channels = self.channels;
        let depthwise = buffers.depthwise.read();
        for row in ctx.split(rows, 1) {
            let span = row * channels..(row + 1) * channels;
            let out = buffers.normed.part(span.clone());
            self.norm.apply(&depthwise[span], self.norm_eps, out);
        }
    }

    fn expand(&self, ctx: &Ctx, buffers: &Buffers, rows: usize) {
        let width = self.hidden;
        let matrix = self.up.matrix();
        let by_rows = rows >= width || !width.is_multiple_of(COLUMN_ALIGN);
        let (mine, cols) = if by_rows {
            (ctx.split(rows, 1), 0..width)
        } else {
            (0..rows, ctx.split(width, COLUMN_ALIGN))
        };
        let quant = buffers.quant.get(ctx);
        let normed = buffers.normed.read();
        for start in mine.clone().step_by(ROWS_PER_CALL) {
            let chunk = start..(start + ROWS_PER_CALL).min(mine.end);
            let slice = &normed[chunk.start * self.channels..chunk.end * self.channels];
            let input = quant.input(&matrix, slice);
            self.up
                .project_quads(&input, cols.clone(), |row, first, values| {
                    let at = (start + row) * width + first;
                    buffers.hidden.part(at..at + QUAD).copy_from_slice(&values);
                });
            for row in chunk {
                let span = row * width + cols.start..row * width + cols.end;
                gelu_erf_sweep(buffers.hidden.part(span));
            }
        }
    }

    fn contract(&self, ctx: &Ctx, buffers: &Buffers, call: &Call) {
        let channels = self.channels;
        let patches = buffers.patches.get(ctx);
        let input = call.input.read();
        let hidden = (buffers.hidden.read(), call.rows);
        project_rows_quads(ctx, &self.down, hidden, patches, |row, first, values| {
            let at = row * channels + first;
            let dst = call.target.part(at..at + QUAD);
            for ((slot, &skip), value) in dst.iter_mut().zip(&input[at..]).zip(values) {
                *slot = skip + value;
            }
        });
    }
}
