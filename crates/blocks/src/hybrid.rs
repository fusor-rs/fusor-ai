//! Hybrid decoder stacks (Qwen3-Next, Qwen3.5): pre-norm layers (`layer`) whose token mixer is,
//! in every `attention_interval` layers, gated full attention for the last and a Gated DeltaNet
//! for the others; each followed by a SiLU-gated MLP.
//!
//! - `attention`: grouped-query attention over a KV cache, each query and key head
//!   RMS-normalized (`HeadNorm`), the first `rotary_dim` elements of each rotated, and the output
//!   gated by a sigmoid (`Gate`); `interleaved`'s layers attend with it too.
//! - `delta`: the gated delta rule, a linear attention whose state carries from call to call.
//!
//! Tensors under a prefix `p`: `p.layers.{i}.{input_norm, post_norm, gate, up, down}`, and each
//! mixer's (its module lists them). RMSNorm weights are the multipliers themselves: a
//! checkpoint's zero-centred `1 + w` is folded by its compiler. A final norm after the last
//! layer is the model's.
//!
//! `Hybrid::forward` runs inside a team run; `forward_layers` runs a range of the layers, to read
//! the hidden states between them. Calls read consecutive rows of one sequence from its
//! first, or from a row whose state was saved (`State::save`, `State::restore`), or from the end
//! of a prefix kept with its attention rows, after other sequences were read (`State::keep_prefix`,
//! `State::restore_prefix`): the delta rule's state is the sum of every row before. The attention layers see keys under each call's mask;
//! under `Mask::Full` a row also sees the later rows of its own call, so a sequence read that way
//! is read in one call.

pub(crate) mod attention;
mod delta;
mod experts;
pub mod routed;

use std::ops::Range;

use bundle::{Load, Scope, Store, load_each};
use team::{Ctx, PerThread, SharedBuf};

pub use crate::layer::HeadNorm;
use crate::layer::{
    self, Activation, FeedForward, Heads, Norm, Pass, Source, Widths, attended_residual,
    feed_forward_residual, input, prepare,
};
use crate::rotary::Position;
use crate::transformer::{KvCache, KvRows, Mask, Span};
pub use attention::{Gate, Shape as AttentionShape};
pub use delta::Shape as DeltaShape;

/// The dimensions of one stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub hidden: usize,
    pub layers: usize,
    /// The last of every this many layers mixes by attention, the others by the delta rule.
    pub attention_interval: usize,
    pub attention: AttentionShape,
    pub delta: DeltaShape,
    pub feed_forward: usize,
    pub norm_eps: f32,
}

impl Shape {
    fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.attention_interval)
    }

    /// The layer's index among the stack's layers of its mixer.
    fn slot(&self, layer: usize) -> usize {
        let attention_through = (layer + 1) / self.attention_interval;
        if self.is_attention(layer) {
            attention_through - 1
        } else {
            layer - attention_through
        }
    }

    fn attention_layers(&self) -> usize {
        self.layers / self.attention_interval
    }

    fn delta_layers(&self) -> usize {
        self.layers - self.attention_layers()
    }

    fn widths(&self) -> Widths {
        Widths {
            hidden: self.hidden,
            heads: self.attention.heads(),
            mixer: self.attention.qkv().max(self.delta.input()),
            feed_forward: self.feed_forward,
        }
    }

    /// Activations for calls of up to `rows` rows.
    pub fn buffers(&self, rows: usize, threads: usize) -> Buffers {
        Buffers {
            stack: layer::Buffers::new(&self.widths(), rows, threads),
            convolved: SharedBuf::new(rows * self.delta.channels()),
            scratch: PerThread::new(threads, delta::Scratch::default),
        }
    }
}

/// Activations of one call.
pub struct Buffers {
    /// The layers' activations; `stack.hidden` is the residual stream, in and out.
    pub stack: layer::Buffers,
    /// The delta rule's queries, keys and values after their convolution, `rows × channels`.
    convolved: SharedBuf,
    scratch: PerThread<delta::Scratch>,
}

/// What carries from call to call: the attention layers' keys and values, and the delta rule's
/// convolution inputs and state.
pub struct State {
    cache: KvCache,
    delta: delta::State,
}

impl State {
    /// The state of sequences of up to `capacity` rows.
    pub fn new(shape: &Shape, capacity: usize) -> Self {
        Self {
            cache: KvCache::of(shape.attention_layers(), shape.attention.heads(), capacity),
            delta: delta::State::new(&shape.delta, shape.delta_layers()),
        }
    }

    /// Forgets the sequence read so far, to read a new one from its first row.
    pub fn clear(&mut self) {
        self.delta.clear();
    }

    /// Keeps the state after the rows read so far in `saved`.
    pub fn save(&self, saved: &mut Saved) {
        saved.0.copy_from(&self.delta);
    }

    /// The state after the first `rows` rows read, to read another sequence that begins with
    /// them on from there, whatever was read in between.
    pub fn keep_prefix(&self, shape: &Shape, rows: usize) -> Prefix {
        let mut saved = Saved::new(shape);
        self.save(&mut saved);
        Prefix {
            saved,
            attention: self.cache.copy_rows(rows),
        }
    }

    /// Goes back to the state after `prefix`'s rows, to read on from the row after them.
    pub fn restore_prefix(&mut self, prefix: &Prefix) {
        self.restore(&prefix.saved);
        self.cache.put_rows(&prefix.attention);
    }

    /// Goes back to the state `saved` kept, to read on from the row after the rows read then:
    /// the attention layers' keys of later rows are overwritten as those rows are read again.
    pub fn restore(&mut self, saved: &Saved) {
        self.delta.copy_from(&saved.0);
    }
}

/// The delta rule's part of a `State`, kept to read a sequence on again from where it was.
pub struct Saved(delta::State);

/// The state after a sequence's first rows: the delta rule's, and the attention layers' keys
/// and values of those rows, which a sequence read after them overwrites.
pub struct Prefix {
    saved: Saved,
    attention: KvRows,
}

impl Saved {
    pub fn new(shape: &Shape) -> Self {
        Self(delta::State::new(&shape.delta, shape.delta_layers()))
    }
}

/// Rows of one sequence: from sequence position `first`, row `r` turning its rotary angles by
/// `positions[r]`, the attention layers' keys seen under `mask`.
#[derive(Clone, Copy)]
pub struct Rows<'rows> {
    pub first: usize,
    pub positions: &'rows [Position],
    pub mask: Mask<'rows>,
}

enum Mixer {
    Attention(attention::Weights),
    Delta(delta::Weights),
}

struct HybridLayer {
    norm1: Norm,
    mixer: Mixer,
    norm2: Norm,
    feed_forward: FeedForward,
}

pub struct Hybrid {
    shape: Shape,
    layers: Vec<HybridLayer>,
}

impl Hybrid {
    /// Every layer over `buffers.stack.hidden[..rows.positions.len()]` (the residual stream, in
    /// and out).
    ///
    /// # Panics
    /// When the rows are more than the buffers hold, or reach past the cache's capacity.
    pub fn forward(&self, ctx: &Ctx, state: &State, buffers: &Buffers, rows: &Rows) {
        self.forward_layers(ctx, state, buffers, (rows, 0..self.layers.len()));
    }

    /// Layers `layers` over `buffers.stack.hidden[..rows.positions.len()]`, from the hidden states
    /// the layer before the first left: an encoder reads a model's intermediate layers a run of
    /// layers at a time, the hidden states read between the runs.
    ///
    /// # Panics
    /// As `forward`, or when `layers` reaches past the stack.
    pub fn forward_layers(
        &self,
        ctx: &Ctx,
        state: &State,
        buffers: &Buffers,
        (rows, layers): (&Rows, Range<usize>),
    ) {
        assert!(layers.end <= self.layers.len(), "the stack has the layers");
        let Rows {
            first,
            positions,
            mask,
        } = *rows;
        let rows = positions.len();
        assert!(rows <= buffers.stack.rows, "the buffers hold the rows");
        let span = Span { rows, first, mask };
        let pass = Pass {
            ctx,
            buffers: &buffers.stack,
            rows,
            heads: self.shape.attention.heads(),
        };
        for index in layers {
            let layer = &self.layers[index];
            let slot = self.shape.slot(index);
            let (projection, out) = match &layer.mixer {
                Mixer::Attention(weights) => (&weights.qkv, &weights.out),
                Mixer::Delta(weights) => (&weights.input, &weights.out),
            };
            prepare(&pass, Source::Normed(&layer.norm1), projection);
            ctx.barrier();
            let normed = input(&pass, Source::Normed(&layer.norm1), projection);
            match &layer.mixer {
                Mixer::Attention(weights) => {
                    let call = attention::Call {
                        cache: &state.cache,
                        slot,
                        span,
                        positions,
                    };
                    weights.mix(&pass, &normed, &call);
                }
                Mixer::Delta(weights) => {
                    let call = delta::Call {
                        state: &state.delta,
                        slot,
                        convolved: &buffers.convolved,
                        scratch: &buffers.scratch,
                    };
                    weights.mix(&pass, &normed, &call);
                }
            }
            attended_residual(&pass, out, None);
            feed_forward_residual(&pass, &layer.norm2, &layer.feed_forward, None);
        }
    }
}

impl Hybrid {
    /// `forward` of rows of which only the last's hidden state is read afterwards (a prompt
    /// before its reply): where the last layer attends and the mask is causal, the rows before
    /// the last leave it only their keys and values, and the layer runs on the last row alone.
    /// Their own outputs there, most of a layer's work, are nobody's input. Only the last row
    /// of `buffers.stack.hidden` is the stack's output when it returns.
    pub fn forward_to_last(&self, ctx: &Ctx, state: &State, buffers: &Buffers, rows: &Rows) {
        let last_layer = self.layers.len() - 1;
        let count = rows.positions.len();
        let layer = &self.layers[last_layer];
        let (Mixer::Attention(weights), Mask::Causal, true) = (&layer.mixer, rows.mask, count > 1)
        else {
            self.forward(ctx, state, buffers, rows);
            return;
        };
        self.forward_layers(ctx, state, buffers, (rows, 0..last_layer));
        let pass = Pass {
            ctx,
            buffers: &buffers.stack,
            rows: count,
            heads: self.shape.attention.heads(),
        };
        prepare(&pass, Source::Normed(&layer.norm1), &weights.qkv);
        ctx.barrier();
        let normed = input(&pass, Source::Normed(&layer.norm1), &weights.qkv);
        let call = attention::Call {
            cache: &state.cache,
            slot: self.shape.slot(last_layer),
            span: Span {
                rows: count,
                first: rows.first,
                mask: rows.mask,
            },
            positions: rows.positions,
        };
        weights.keep(&pass, &normed, &call);
        let last = Rows {
            first: rows.first + count - 1,
            positions: &rows.positions[count - 1..],
            mask: rows.mask,
        };
        self.move_row(ctx, buffers, count - 1, 0);
        self.forward_layers(ctx, state, buffers, (&last, last_layer..last_layer + 1));
        self.move_row(ctx, buffers, 0, count - 1);
    }

    /// `hidden[to] = hidden[from]` for this thread's columns, then a barrier.
    fn move_row(&self, ctx: &Ctx, buffers: &Buffers, from: usize, to: usize) {
        let (hidden, width) = (&buffers.stack.hidden, self.shape.hidden);
        for column in ctx.split(width, 1) {
            hidden.set(to * width + column, hidden.get(from * width + column));
        }
        ctx.barrier();
    }
}

impl Load for Hybrid {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        check(prefix, &shape)?;
        let mut index = 0;
        let layers = load_each(
            store,
            &format!("{prefix}.layers"),
            shape.layers,
            |store, name| {
                let layer = load_layer(store, name, &shape, index);
                index += 1;
                layer
            },
        )?;
        Ok(Self { shape, layers })
    }
}

/// That the mixers of `shape` fit the buffers they share.
fn check(prefix: &str, shape: &Shape) -> Result<(), bundle::Error> {
    let Heads {
        heads, kv_heads, ..
    } = shape.attention.heads();
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(bundle::Error::Format(format!(
            "{prefix}: {heads} heads over {kv_heads} KV heads"
        )));
    }
    if shape.delta.values() != shape.attention.heads().width() {
        return Err(bundle::Error::Format(format!(
            "{prefix}: the mixers' outputs differ in width, and share one buffer"
        )));
    }
    if !shape.delta.value_dim.is_multiple_of(kernels::DOTS) {
        return Err(bundle::Error::Format(format!(
            "{prefix}: the delta rule's value width {} is not a multiple of {}",
            shape.delta.value_dim,
            kernels::DOTS
        )));
    }
    Ok(())
}

/// Layer `index`, under `prefix`.
fn load_layer(
    store: &mut Store,
    prefix: &str,
    shape: &Shape,
    index: usize,
) -> Result<HybridLayer, bundle::Error> {
    let mixer = load_mixer(store, prefix, shape, (index, shape.norm_eps))?;
    let mut scope = Scope::new(store, prefix);
    let feed_forward = FeedForward::gated(
        &mut scope,
        shape.hidden,
        shape.feed_forward,
        Activation::Silu,
    )?;
    let [norm1, norm2] = load_norms(&mut scope, shape)?;
    Ok(HybridLayer {
        norm1,
        mixer,
        norm2,
        feed_forward,
    })
}

/// Layer `index`'s mixer under `prefix`, its attention heads normed with `head_norm_eps`.
fn load_mixer(
    store: &mut Store,
    prefix: &str,
    shape: &Shape,
    (index, head_norm_eps): (usize, f32),
) -> Result<Mixer, bundle::Error> {
    let hidden = shape.hidden;
    Ok(if shape.is_attention(index) {
        Mixer::Attention(attention::Weights::load(
            store,
            prefix,
            &shape.attention,
            hidden,
            head_norm_eps,
        )?)
    } else {
        Mixer::Delta(delta::Weights::load(
            store,
            prefix,
            &shape.delta,
            hidden,
            shape.norm_eps,
        )?)
    })
}

/// A layer's RMSNorms before its mixer and before its feed-forward, `input_norm` and
/// `post_norm`.
fn load_norms(scope: &mut Scope, shape: &Shape) -> Result<[Norm; 2], bundle::Error> {
    let (hidden, eps) = (shape.hidden, shape.norm_eps);
    Ok([
        Norm::Rms {
            weight: scope.load("input_norm", hidden)?,
            eps,
        },
        Norm::Rms {
            weight: scope.load("post_norm", hidden)?,
            eps,
        },
    ])
}
