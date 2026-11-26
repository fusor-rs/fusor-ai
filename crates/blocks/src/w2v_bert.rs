//! w2v-BERT 2.0's encoder (`Wav2Vec2BertModel`, SeamlessM4T v2's speech encoder): a feature
//! projection (LayerNorm, then a linear layer to the width), then conformer layers. A layer is a
//! half-step feed-forward (SiLU), self-attention whose scores add each query's product with an
//! embedding of the key's distance from it, clipped to `-left ..= right` (`relative_key`), a
//! convolution module (pointwise to twice the width, GLU, a causal depthwise conv, LayerNorm,
//! SiLU, pointwise back) and a second half-step feed-forward, each pre-LayerNorm with a residual,
//! then a final LayerNorm. Every frame attends to every frame.
//!
//! The compiler folds the half steps into the feed-forwards' `ff2` projections.
//!
//! `forward` runs inside a team run over one utterance: the feed-forwards and projections as
//! `layer` runs them, attention by (head, query) pairs, the depthwise conv by channels and its
//! norm by rows, with a barrier between dependent phases.
//!
//! Tensors under a prefix `p` (norms as `weight` and `bias` vectors, the rest linear layers):
//! - `p.projection.{norm, linear}`;
//! - `p.layers.{i}.ff1.{norm, ff1, ff2}` and `ff2.{…}`;
//! - `p.layers.{i}.attention.{norm, qkv, out}` and `distances`, `[left + right + 1, head_dim]`,
//!   the embedding of the distances `-left` to `right`;
//! - `p.layers.{i}.conv.{norm, pointwise1, depthwise_norm, pointwise2}` and `depthwise`,
//!   `[kernel, hidden]`, oldest tap first;
//! - `p.layers.{i}.norm`, the layer's final norm.

use std::ops::Range;

use bundle::{Load, Scope, Store, load_each};
use kernels::conv::{Patches, project_rows};
use kernels::ops::{exp, silu_sweep, weigh};
use kernels::{COLUMN_ALIGN, Linear, QUAD, Vector, dot_f32_each};
use team::{Ctx, PerThread, SharedBuf};

use crate::layer::{
    self, Activation, Heads, Norm, Pass, Source, Widths, attended_residual, feed_forward_residual,
    input, prepare,
};
use crate::norm::LayerNorm;

/// The dimensions of one encoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// Values of an input frame.
    pub features: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub feed_forward: usize,
    /// Taps of the convolution module's causal depthwise kernel.
    pub kernel: usize,
    /// The farthest distances the attention tells apart, before and after a query.
    pub left: usize,
    pub right: usize,
    pub norm_eps: f32,
}

impl Shape {
    fn heads(&self) -> Heads {
        Heads {
            heads: self.heads,
            kv_heads: self.heads,
            head_dim: self.hidden / self.heads,
        }
    }

    fn distances(&self) -> usize {
        self.left + self.right + 1
    }
}

struct FeedForward {
    norm: Norm,
    body: layer::FeedForward,
}

struct Attention {
    norm: Norm,
    qkv: Linear,
    distances: Vector,
    out: Linear,
}

struct Convolution {
    norm: Norm,
    pointwise1: Linear,
    depthwise: Vector,
    depthwise_norm: LayerNorm,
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
    projection_norm: LayerNorm,
    projection: Linear,
    layers: Vec<Layer>,
}

/// Activations of one `forward` over up to `frames` frames.
pub struct Buffers {
    layer: layer::Buffers,
    /// The input frames, normed.
    features: SharedBuf,
    scratch: PerThread<Scratch>,
}

#[derive(Default)]
struct Scratch {
    patches: Patches,
    /// A query's products with the distance embeddings.
    distances: Vec<f32>,
    scores: Vec<f32>,
    /// The GLU of this thread's channels, frame after frame.
    gated: Vec<f32>,
    normed: Vec<f32>,
}

impl Buffers {
    pub fn new(shape: Shape, frames: usize, threads: usize) -> Self {
        let widths = Widths {
            hidden: shape.hidden,
            heads: shape.heads(),
            mixer: 3 * shape.hidden,
            feed_forward: shape.feed_forward.max(2 * shape.hidden),
        };
        Self {
            layer: layer::Buffers::new(&widths, frames, threads),
            features: SharedBuf::new(frames * shape.features),
            scratch: PerThread::new(threads, Scratch::default),
        }
    }

    /// The last `forward`'s output, `frames × hidden`.
    pub fn hidden(&self) -> &[f32] {
        self.layer.hidden.read()
    }
}

impl Encoder {
    /// `frames` rows of `features` (`features` values each) through the projection and every
    /// layer into `buffers.hidden()`.
    ///
    /// # Panics
    /// When the buffers do not hold the frames.
    pub fn forward(&self, ctx: &Ctx, buffers: &Buffers, (features, frames): (&[f32], usize)) {
        assert!(frames <= buffers.layer.rows, "the buffers hold the frames");
        self.project(ctx, buffers, (features, frames));
        let pass = Pass {
            ctx,
            buffers: &buffers.layer,
            rows: frames,
            heads: self.shape.heads(),
        };
        for layer in &self.layers {
            feed_forward_residual(&pass, &layer.ff1.norm, &layer.ff1.body, None);
            self.attention(&pass, buffers, &layer.attention);
            self.convolution(&pass, buffers, &layer.conv);
            feed_forward_residual(&pass, &layer.ff2.norm, &layer.ff2.body, None);
            self.normalize(&pass, buffers, (&layer.norm, &buffers.layer.hidden));
            ctx.barrier();
        }
    }

    /// The feature projection of the frames into the residual stream.
    fn project(&self, ctx: &Ctx, buffers: &Buffers, (features, frames): (&[f32], usize)) {
        let width = self.shape.features;
        let rows = ctx.split(frames, 1);
        let values = rows.start * width..rows.end * width;
        let normed = buffers.features.part(values.clone());
        self.projection_norm
            .apply(&features[values], self.shape.norm_eps, normed);
        ctx.barrier();
        let (hidden, out) = (self.shape.hidden, &buffers.layer.hidden);
        let patches = &mut buffers.scratch.get(ctx).patches;
        let input = (buffers.features.read(), frames);
        project_rows(ctx, &self.projection, input, patches, |row, col, value| {
            out.set(row * hidden + col, value);
        });
        ctx.barrier();
    }

    /// `out = norm(source)` for this thread's rows, `source` being `normed`'s rows; `out` may be
    /// the source.
    fn normalize(&self, pass: &Pass, buffers: &Buffers, (norm, out): (&LayerNorm, &SharedBuf)) {
        let hidden = self.shape.hidden;
        let rows = pass.ctx.split(pass.rows, 1);
        let range = rows.start * hidden..rows.end * hidden;
        let normed = &mut buffers.scratch.get(pass.ctx).normed;
        normed.resize(range.len(), 0.0);
        norm.apply(&out.read()[range.clone()], self.shape.norm_eps, normed);
        out.part(range).copy_from_slice(normed);
    }

    /// `hidden += out(attention(norm(hidden)))`.
    fn attention(&self, pass: &Pass, buffers: &Buffers, weights: &Attention) {
        let source = Source::Normed(&weights.norm);
        projected(pass, source, &weights.qkv, &pass.buffers.qkv);
        let heads = self.shape.heads;
        let scratch = buffers.scratch.get(pass.ctx);
        for pair in pass.ctx.split(heads * pass.rows, 1) {
            self.attend(pass, weights, (pair % heads, pair / heads), scratch);
        }
        pass.ctx.barrier();
        attended_residual(pass, &weights.out, None);
    }

    /// Head `head` of query `query`: its scores over every frame, their softmax and the values
    /// they weigh, into the attention's output. Never inlined: V8 optimizes a wasm function only
    /// on a later call, never a loop already running.
    #[inline(never)]
    fn attend(
        &self,
        pass: &Pass,
        weights: &Attention,
        (head, query): (usize, usize),
        scratch: &mut Scratch,
    ) {
        let Shape {
            hidden,
            left,
            right,
            ..
        } = self.shape;
        let head_dim = hidden / self.shape.heads;
        let qkv = pass.buffers.qkv.read();
        let row = |frame: usize, part: usize| {
            let at = frame * 3 * hidden + part * hidden + head * head_dim;
            &qkv[at..at + head_dim]
        };
        let root = (head_dim as f32).sqrt();
        let queried = row(query, 0);
        let embeddings = weights.distances.values();
        let Scratch {
            distances, scores, ..
        } = scratch;
        distances.resize(self.shape.distances(), 0.0);
        let embedding = |distance: usize| &embeddings[distance * head_dim..][..head_dim];
        dot_f32_each(queried, distances.len(), embedding, |distance, dot| {
            distances[distance] = dot / root;
        });
        scores.resize(pass.rows, 0.0);
        dot_f32_each(
            queried,
            pass.rows,
            |key| row(key, 1),
            |key, dot| {
                let distance =
                    (key as isize - query as isize).clamp(-(left as isize), right as isize);
                scores[key] = dot / root + distances[(distance + left as isize) as usize];
            },
        );
        let at = query * hidden + head * head_dim;
        let out = pass.buffers.attention.part(at..at + head_dim);
        weigh(scores, |key| row(key, 2), out);
    }

    /// `hidden += pointwise2(silu(norm(depthwise(glu(pointwise1(norm(hidden)))))))`.
    fn convolution(&self, pass: &Pass, buffers: &Buffers, weights: &Convolution) {
        let source = Source::Normed(&weights.norm);
        projected(pass, source, &weights.pointwise1, &pass.buffers.inner);
        let scratch = buffers.scratch.get(pass.ctx);
        let channels = pass.ctx.split(self.shape.hidden, COLUMN_ALIGN);
        self.glu(pass, channels.clone(), &mut scratch.gated);
        self.depthwise(pass, (weights, channels), &scratch.gated);
        pass.ctx.barrier();
        let attention = &pass.buffers.attention;
        self.normalize(pass, buffers, (&weights.depthwise_norm, attention));
        let hidden = self.shape.hidden;
        let rows = pass.ctx.split(pass.rows, 1);
        silu_sweep(attention.part(rows.start * hidden..rows.end * hidden));
        pass.ctx.barrier();
        attended_residual(pass, &weights.pointwise2, None);
    }

    /// GLU of `inner` (`2 · hidden` per frame: the values, then their gates) for `channels`,
    /// frame after frame, into `gated`.
    #[inline(never)]
    fn glu(&self, pass: &Pass, channels: Range<usize>, gated: &mut Vec<f32>) {
        let hidden = self.shape.hidden;
        let inner = pass.buffers.inner.read();
        gated.clear();
        for frame in 0..pass.rows {
            let (values, gates) =
                inner[frame * 2 * hidden..(frame + 1) * 2 * hidden].split_at(hidden);
            let pairs = values[channels.clone()]
                .iter()
                .zip(&gates[channels.clone()]);
            gated.extend(pairs.map(|(value, gate)| value * (1.0 / (1.0 + exp(-gate)))));
        }
    }

    /// The causal depthwise conv of `gated` (`channels` of every frame, zeros before the first)
    /// into the attention's output.
    #[inline(never)]
    fn depthwise(
        &self,
        pass: &Pass,
        (weights, channels): (&Convolution, Range<usize>),
        gated: &[f32],
    ) {
        let Shape { hidden, kernel, .. } = self.shape;
        let width = channels.len();
        let taps = weights.depthwise.values();
        for frame in 0..pass.rows {
            let start = frame * hidden + channels.start;
            let out = pass.buffers.attention.part(start..start + width);
            out.fill(0.0);
            for tap in kernel.saturating_sub(frame + 1)..kernel {
                let source = frame + tap + 1 - kernel;
                let weight = &taps[tap * hidden..][channels.clone()];
                let input = &gated[source * width..(source + 1) * width];
                for ((sum, weight), value) in out.iter_mut().zip(weight).zip(input) {
                    *sum += weight * value;
                }
            }
        }
    }
}

/// `target = linear(source)` for this thread's columns, `source` prepared first.
fn projected(pass: &Pass, source: Source, linear: &Linear, target: &SharedBuf) {
    prepare(pass, source, linear);
    pass.ctx.barrier();
    let input = input(pass, source, linear);
    let width = linear.matrix().rows;
    let cols = pass.ctx.split(width, COLUMN_ALIGN);
    linear.project_quads(&input, cols, |row, first, values: [f32; QUAD]| {
        let at = row * width + first;
        target.part(at..at + QUAD).copy_from_slice(&values);
    });
    pass.ctx.barrier();
}

impl Load for FeedForward {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            norm: Norm::Layer {
                norm: scope.load("norm", shape.hidden)?,
                eps: shape.norm_eps,
            },
            body: layer::FeedForward::Plain {
                up: scope.load("ff1", [shape.feed_forward, shape.hidden])?,
                down: scope.load("ff2", [shape.hidden, shape.feed_forward])?,
                activation: Activation::Silu,
            },
        })
    }
}

impl Load for Attention {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let hidden = shape.hidden;
        let head_dim = hidden / shape.heads;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            norm: Norm::Layer {
                norm: scope.load("norm", hidden)?,
                eps: shape.norm_eps,
            },
            qkv: scope.load("qkv", [3 * hidden, hidden])?,
            distances: scope.load("distances", shape.distances() * head_dim)?,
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
            norm: Norm::Layer {
                norm: scope.load("norm", hidden)?,
                eps: shape.norm_eps,
            },
            pointwise1: scope.load("pointwise1", [2 * hidden, hidden])?,
            depthwise: scope.load("depthwise", shape.kernel * hidden)?,
            depthwise_norm: scope.load("depthwise_norm", hidden)?,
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
        let layers = load_each(
            store,
            &format!("{prefix}.layers"),
            shape.layers,
            |store, name| Layer::load(store, name, shape),
        )?;
        let projection = format!("{prefix}.projection");
        let mut scope = Scope::new(store, &projection);
        Ok(Self {
            shape,
            projection_norm: scope.load("norm", shape.features)?,
            projection: scope.load("linear", [shape.hidden, shape.features])?,
            layers,
        })
    }
}
