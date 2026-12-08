//! NVIDIA's FastConformer encoder (Parakeet, Canary): a convolutional subsampler that folds
//! several mel frames into one encoder frame, then conformer layers. A layer is a half-step
//! feed-forward, Transformer-XL relative-position self-attention, a convolution module (pointwise
//! to twice the width, GLU, depthwise over time, BatchNorm, SiLU, pointwise back) and a second
//! half-step feed-forward, each pre-LayerNorm with a residual, then a final LayerNorm. The
//! feed-forwards use SiLU.
//!
//! A checkpoint's compiler folds the half steps into the feed-forwards' `down` projections and
//! the BatchNorm into the depthwise kernel and its bias.
//!
//! `forward` runs inside a team run over one utterance, every frame valid: per layer, LayerNorms
//! by rows, projections by output columns (the relative positions' with the queries', keys' and
//! values'), attention by (head, query) pairs and the depthwise convolution by channels, with a
//! barrier between dependent phases. `subsampling` is the subsampler.
//!
//! Tensors under a prefix `p` (norms as `weight` and `bias` vectors):
//! - `p.layers.{i}.ff1.{norm, up, down}` and `ff2.{…}`;
//! - `p.layers.{i}.attention.{norm, qkv, position, out}`, linears, and `bias_u`, `bias_v`, the
//!   per-head content and position biases as `[hidden]` vectors (head-major);
//! - `p.layers.{i}.conv.{norm, pointwise1, pointwise2}`, `depthwise` (`[kernel, hidden]`, tap
//!   major) and `depthwise_bias` (`[hidden]`);
//! - `p.layers.{i}.norm`, the layer's final norm;
//! - the subsampler's, listed in `subsampling`.

mod attention;
pub mod subsampling;

use bundle::{Load, Scope, Store, load_each};
use kernels::ops::{glu_f32, mul_add_f32, silu_sweep};
use kernels::{
    BLOCK, COLUMN_ALIGN, Input, Linear, MatrixStorage, QUAD, QuantFormat, Quantized, ROWS_PER_CALL,
    Vector, project_residual_input, quantize_rows,
};
use team::{Ctx, PerThread, SharedBuf};

use crate::norm::LayerNorm;
pub use subsampling::Subsampling;

/// The dimensions of one encoder's conformer layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub feed_forward: usize,
    /// Taps of the convolution module's depthwise kernel (odd, centred).
    pub kernel: usize,
    pub norm_eps: f32,
}

impl Shape {
    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// Columns of the fused QKV projection: the queries, then the keys, then the values.
    fn qkv(&self) -> usize {
        3 * self.hidden
    }
}

struct FeedForward {
    norm: LayerNorm,
    up: Linear,
    down: Linear,
}

struct Attention {
    norm: LayerNorm,
    qkv: Linear,
    position: Linear,
    bias_u: Vector,
    bias_v: Vector,
    out: Linear,
}

struct Convolution {
    norm: LayerNorm,
    pointwise1: Linear,
    depthwise: Vector,
    depthwise_bias: Vector,
    pointwise2: Linear,
}

struct Layer {
    ff1: FeedForward,
    attention: Attention,
    conv: Convolution,
    ff2: FeedForward,
    norm: LayerNorm,
}

pub struct Encoder {
    shape: Shape,
    layers: Vec<Layer>,
}

/// Shared quantized activation rows written by every thread's share and read after a barrier.
struct SharedQuant {
    quants: SharedBuf<i8>,
    scales: SharedBuf<f32>,
    corrections: SharedBuf<i32>,
}

impl SharedQuant {
    fn new(values: usize) -> Self {
        let groups = values.div_ceil(BLOCK);
        Self {
            quants: SharedBuf::new(values),
            scales: SharedBuf::new(groups),
            corrections: SharedBuf::new(groups),
        }
    }

    fn quantize(&self, format: QuantFormat, first_value: usize, values: &[f32]) {
        let group = format.group();
        let groups = first_value / group..(first_value + values.len()) / group;
        quantize_rows(
            values,
            format,
            self.quants.part(first_value..first_value + values.len()),
            self.scales.part(groups.clone()),
            self.corrections.part(groups),
        );
    }

    fn as_input(&self, format: QuantFormat, values: usize) -> Input<'_> {
        let groups = values / format.group();
        Input::Quant(Quantized {
            format,
            quants: &self.quants.read()[..values],
            scales: &self.scales.read()[..groups],
            corrections: &self.corrections.read()[..groups],
        })
    }
}

/// Activations of one `forward` over up to `frames` encoder frames.
pub struct Buffers {
    frames: usize,
    /// The residual stream, `frames × hidden`: the input of `forward` and its output.
    pub hidden: SharedBuf,
    normed: SharedBuf,
    qkv: SharedBuf,
    /// Every layer's projected relative positions, `(2 · frames − 1) × hidden`.
    positions: SharedBuf,
    /// The feed-forwards' inner activations and the convolution module's doubled width.
    wide: SharedBuf,
    /// The attention's and the depthwise convolution's outputs, `frames × hidden`.
    mixed: SharedBuf,
    /// The current projection's quantized input rows, prepared once across the team.
    input: SharedQuant,
    /// The sinusoids of the relative positions `frames − 1` down to `1 − frames`.
    table: Vec<f32>,
    /// The call's quantized relative-position sinusoids, prepared once for every layer.
    table_quant: SharedQuant,
    scratch: PerThread<Scratch>,
}

#[derive(Default)]
struct Scratch {
    normed: Vec<f32>,
    /// A head's query plus the content bias, then plus the position bias.
    queries: Vec<f32>,
    scores: Vec<f32>,
    gated: Vec<f32>,
    sums: Vec<f32>,
}

impl Buffers {
    pub fn new(shape: Shape, frames: usize, threads: usize) -> Self {
        let wide = shape.feed_forward.max(2 * shape.hidden);
        let positions = 2 * frames - 1;
        Self {
            frames,
            hidden: SharedBuf::new(frames * shape.hidden),
            normed: SharedBuf::new(frames * shape.hidden),
            qkv: SharedBuf::new(frames * shape.qkv()),
            positions: SharedBuf::new(positions * shape.hidden),
            wide: SharedBuf::new(frames * wide),
            mixed: SharedBuf::new(frames * shape.hidden),
            input: SharedQuant::new(frames * wide),
            table: attention::position_table(frames, shape.hidden),
            table_quant: SharedQuant::new(positions * shape.hidden),
            scratch: PerThread::new(threads, Scratch::default),
        }
    }
}

/// Everything one thread's pass over the layers reads.
struct Pass<'call> {
    ctx: &'call Ctx<'call>,
    buffers: &'call Buffers,
    frames: usize,
}

impl Pass<'_> {
    fn prepare_buffer(&self, source: &SharedBuf, linear: &Linear) {
        let matrix = linear.matrix();
        let MatrixStorage::Quant { format, .. } = matrix.storage else {
            return;
        };
        let width = matrix.cols;
        let rows = self.ctx.split(self.frames, 1);
        let range = rows.start * width..rows.end * width;
        self.buffers
            .input
            .quantize(format, range.start, &source.read()[range]);
        self.ctx.barrier();
    }

    fn prepared<'a>(&'a self, source: &'a SharedBuf, linear: &Linear) -> Input<'a> {
        let matrix = linear.matrix();
        let len = self.frames * matrix.cols;
        match matrix.storage {
            MatrixStorage::F32(_) => Input::F32(&source.read()[..len]),
            MatrixStorage::Quant { format, .. } => self.buffers.input.as_input(format, len),
        }
    }
}

impl Encoder {
    /// Runs every layer over `buffers.hidden[..frames]` (in and out).
    ///
    /// # Panics
    /// When `frames` is 0 or more than the buffers hold.
    pub fn forward(&self, ctx: &Ctx, buffers: &Buffers, frames: usize) {
        assert!(
            (1..=buffers.frames).contains(&frames),
            "the buffers hold the frames"
        );
        let pass = Pass {
            ctx,
            buffers,
            frames,
        };
        let Some(first) = self.layers.first() else {
            return;
        };
        let rows = 2 * frames - 1;
        let hidden = self.shape.hidden;
        let start = (buffers.frames - frames) * hidden;
        let table_slice = &buffers.table[start..start + rows * hidden];
        let table = match first.attention.position.matrix().storage {
            MatrixStorage::F32(_) => Input::F32(table_slice),
            MatrixStorage::Quant { format, .. } => {
                let share = ctx.split(rows, 1);
                let range = share.start * hidden..share.end * hidden;
                buffers
                    .table_quant
                    .quantize(format, range.start, &table_slice[range]);
                ctx.barrier();
                buffers.table_quant.as_input(format, rows * hidden)
            }
        };
        for layer in &self.layers {
            self.feed_forward(&pass, &layer.ff1);
            self.attention(&pass, &layer.attention, &table);
            self.convolution(&pass, &layer.conv);
            self.feed_forward(&pass, &layer.ff2);
            self.normalize(&pass, &layer.norm, &buffers.hidden);
            ctx.barrier();
        }
    }

    /// `out = norm(hidden)` for this thread's rows (`out` may be `hidden`).
    fn normalize(&self, pass: &Pass, norm: &LayerNorm, out: &SharedBuf) {
        let hidden = self.shape.hidden;
        let rows = pass.ctx.split(pass.frames, 1);
        let range = rows.start * hidden..rows.end * hidden;
        let normed = &mut pass.buffers.scratch.get(pass.ctx).normed;
        normed.resize(range.len(), 0.0);
        norm.apply(
            &pass.buffers.hidden.read()[range.clone()],
            self.shape.norm_eps,
            normed,
        );
        out.part(range).copy_from_slice(normed);
    }

    /// `norm(hidden)` prepared for `linear` (quantized straight into `buffers.input`, or into
    /// `buffers.normed` for f32 weights), for this thread's rows.
    fn prepare_normed(&self, pass: &Pass, norm: &LayerNorm, linear: &Linear) {
        let hidden = self.shape.hidden;
        let rows = pass.ctx.split(pass.frames, 1);
        let range = rows.start * hidden..rows.end * hidden;
        let normed = &mut pass.buffers.scratch.get(pass.ctx).normed;
        normed.resize(range.len(), 0.0);
        norm.apply(
            &pass.buffers.hidden.read()[range.clone()],
            self.shape.norm_eps,
            normed,
        );
        match linear.matrix().storage {
            MatrixStorage::F32(_) => pass.buffers.normed.part(range).copy_from_slice(normed),
            MatrixStorage::Quant { format, .. } => {
                pass.buffers.input.quantize(format, range.start, normed);
            }
        }
    }

    /// `hidden += down(silu(up(norm(hidden))))`.
    fn feed_forward(&self, pass: &Pass, weights: &FeedForward) {
        let buffers = pass.buffers;
        self.prepare_normed(pass, &weights.norm, &weights.up);
        pass.ctx.barrier();
        let input = pass.prepared(&buffers.normed, &weights.up);
        let width = weights.up.matrix().rows;
        let cols = pass.ctx.split(width, COLUMN_ALIGN);
        for start in (0..pass.frames).step_by(ROWS_PER_CALL) {
            let rows = start..(start + ROWS_PER_CALL).min(pass.frames);
            let block = input.block(self.shape.hidden, rows.clone());
            weights
                .up
                .project_quads(&block, cols.clone(), |row, first, values| {
                    let at = (start + row) * width + first;
                    buffers.wide.part(at..at + QUAD).copy_from_slice(&values);
                });
            for row in rows {
                let span = row * width + cols.start..row * width + cols.end;
                silu_sweep(buffers.wide.part(span));
            }
        }
        pass.ctx.barrier();
        pass.prepare_buffer(&buffers.wide, &weights.down);
        let wide = pass.prepared(&buffers.wide, &weights.down);
        project_residual_input(pass.ctx, &weights.down, &wide, &buffers.hidden);
        pass.ctx.barrier();
    }

    /// `hidden += out(attention(norm(hidden)))`.
    fn attention(&self, pass: &Pass, weights: &Attention, table: &Input) {
        let buffers = pass.buffers;
        self.prepare_normed(pass, &weights.norm, &weights.qkv);
        pass.ctx.barrier();
        let normed = pass.prepared(&buffers.normed, &weights.qkv);
        let qkv_width = weights.qkv.matrix().rows;
        let qkv_cols = pass.ctx.split(qkv_width, COLUMN_ALIGN);
        weights
            .qkv
            .project_quads(&normed, qkv_cols, |row, first, values| {
                let at = row * qkv_width + first;
                buffers.qkv.part(at..at + QUAD).copy_from_slice(&values);
            });
        let outputs = weights.position.matrix().rows;
        let cols = pass.ctx.split(outputs, COLUMN_ALIGN);
        weights
            .position
            .project_quads(table, cols, |row, first, values| {
                let at = row * outputs + first;
                buffers
                    .positions
                    .part(at..at + QUAD)
                    .copy_from_slice(&values);
            });
        pass.ctx.barrier();
        attention::attend(self.shape, pass, weights, buffers.scratch.get(pass.ctx));
        pass.ctx.barrier();
        pass.prepare_buffer(&buffers.mixed, &weights.out);
        let mixed = pass.prepared(&buffers.mixed, &weights.out);
        project_residual_input(pass.ctx, &weights.out, &mixed, &buffers.hidden);
        pass.ctx.barrier();
    }

    /// `hidden += pointwise2(silu(depthwise(glu(pointwise1(norm(hidden))))))`, the BatchNorm
    /// folded into the depthwise kernel and bias.
    fn convolution(&self, pass: &Pass, weights: &Convolution) {
        let buffers = pass.buffers;
        self.prepare_normed(pass, &weights.norm, &weights.pointwise1);
        pass.ctx.barrier();
        let normed = pass.prepared(&buffers.normed, &weights.pointwise1);
        let width = weights.pointwise1.matrix().rows;
        let cols = pass.ctx.split(width, COLUMN_ALIGN);
        weights
            .pointwise1
            .project_quads(&normed, cols, |row, first, values| {
                let at = row * width + first;
                buffers.wide.part(at..at + QUAD).copy_from_slice(&values);
            });
        pass.ctx.barrier();
        self.depthwise(pass, weights, buffers.scratch.get(pass.ctx));
        pass.ctx.barrier();
        pass.prepare_buffer(&buffers.mixed, &weights.pointwise2);
        let mixed = pass.prepared(&buffers.mixed, &weights.pointwise2);
        project_residual_input(pass.ctx, &weights.pointwise2, &mixed, &buffers.hidden);
        pass.ctx.barrier();
    }

    /// GLU, the depthwise convolution over time (zeros beyond the frames), its bias and SiLU,
    /// for this thread's channels: `wide` (`2 · hidden` per frame) into `mixed`.
    fn depthwise(&self, pass: &Pass, weights: &Convolution, scratch: &mut Scratch) {
        let Shape { hidden, kernel, .. } = self.shape;
        let channels = pass.ctx.split(hidden, COLUMN_ALIGN);
        let width = channels.len();
        let wide = pass.buffers.wide.read();
        let Scratch { gated, sums, .. } = scratch;
        gated.resize(pass.frames * width, 0.0);
        for (frame, out) in gated.chunks_exact_mut(width).enumerate() {
            let row = &wide[frame * 2 * hidden..(frame + 1) * 2 * hidden];
            let (values, gates) = row.split_at(hidden);
            glu_f32(&values[channels.clone()], &gates[channels.clone()], out);
        }
        let taps = weights.depthwise.values();
        let bias = &weights.depthwise_bias.values()[channels.clone()];
        let reach = kernel / 2;
        sums.resize(width, 0.0);
        for frame in 0..pass.frames {
            sums.copy_from_slice(bias);
            let first = frame.saturating_sub(reach);
            let last = (frame + reach).min(pass.frames - 1);
            for source in first..=last {
                let tap = &taps[(source + reach - frame) * hidden..][channels.clone()];
                let input = &gated[source * width..(source + 1) * width];
                mul_add_f32(sums, input, tap);
            }
            let start = frame * hidden + channels.start;
            let out = pass.buffers.mixed.part(start..start + width);
            out.copy_from_slice(sums);
            silu_sweep(out);
        }
    }
}

/// The format of a layer's relative-position projection (`forward` prepares the sinusoids for
/// the first layer's and every layer reads them).
fn position_format(layer: &Layer) -> Option<QuantFormat> {
    match layer.attention.position.matrix().storage {
        MatrixStorage::F32(_) => None,
        MatrixStorage::Quant { format, .. } => Some(format),
    }
}

impl Load for FeedForward {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let Shape {
            hidden,
            feed_forward,
            ..
        } = shape;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            norm: scope.load("norm", hidden)?,
            up: scope.load("up", [feed_forward, hidden])?,
            down: scope.load("down", [hidden, feed_forward])?,
        })
    }
}

impl Load for Attention {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let hidden = shape.hidden;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            norm: scope.load("norm", hidden)?,
            qkv: scope.load("qkv", [shape.qkv(), hidden])?,
            position: scope.load("position", [hidden, hidden])?,
            bias_u: scope.load("bias_u", hidden)?,
            bias_v: scope.load("bias_v", hidden)?,
            out: scope.load("out", [hidden, hidden])?,
        })
    }
}

impl Load for Convolution {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let hidden = shape.hidden;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            norm: scope.load("norm", hidden)?,
            pointwise1: scope.load("pointwise1", [2 * hidden, hidden])?,
            depthwise: scope.load("depthwise", shape.kernel * hidden)?,
            depthwise_bias: scope.load("depthwise_bias", hidden)?,
            pointwise2: scope.load("pointwise2", [hidden, hidden])?,
        })
    }
}

impl Load for Layer {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            ff1: scope.load("ff1", shape)?,
            attention: scope.load("attention", shape)?,
            conv: scope.load("conv", shape)?,
            ff2: scope.load("ff2", shape)?,
            norm: scope.load("norm", shape.hidden)?,
        })
    }
}

impl Load for Encoder {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        if !shape.hidden.is_multiple_of(shape.heads) {
            return Err(bundle::Error::Format(format!(
                "{prefix}: a width of {} in {} heads",
                shape.hidden, shape.heads
            )));
        }
        let layers: Vec<Layer> = load_each(
            store,
            &format!("{prefix}.layers"),
            shape.layers,
            |store, name| Layer::load(store, name, shape),
        )?;
        if let Some(first) = layers.first()
            && layers
                .iter()
                .any(|layer| position_format(layer) != position_format(first))
        {
            return Err(bundle::Error::Format(format!(
                "{prefix}: relative-position projections of different formats"
            )));
        }
        Ok(Self { shape, layers })
    }
}
