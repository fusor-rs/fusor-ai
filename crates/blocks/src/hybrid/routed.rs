//! Hybrid stacks with Full Attention Residuals (ZONOS3): `Hybrid`'s layers — gated attention every
//! `attention_interval` layers, the gated delta rule in the others — whose sub-layers do not add
//! to a residual stream. Each sub-layer's output is a source; the input of every sub-layer, and
//! the stack's output, is a route: the softmax over the sources so far (the stack's input first)
//! of each source, RMS-normed without a weight, dotted with the route's learned query, weighing
//! the sources. The first `dense_layers` feed-forwards are SiLU-gated, the others latent mixtures
//! of experts (`experts`).
//!
//! Tensors under a prefix `p`: `p.queries` (`[2 · layers + 1, hidden]`, route `r`'s query in row
//! `r`: layer `l`'s mixer reads route `2l`, its feed-forward route `2l + 1`), `p.layers.{i}…` as
//! `Hybrid`'s (`input_norm`, `post_norm`, the mixers'), a dense layer's `gate`, `up` and `down`,
//! an expert layer's (`experts`), and `p.norm`, the final route's RMSNorm.
//!
//! `forward` runs inside a team run over rows of one sequence, as `Hybrid::forward`; its input is
//! source 0 of `buffers.sources`, its output, the final route, `buffers.hybrid.stack.hidden`.
//! Each sub-layer writes its source by columns; each route is one phase, by rows, or by columns
//! for a single row (a decode step). A source's mean square is taken once, by the first route
//! that reads it. Every phase ends with a barrier.
//!
//! A decode row can ask for more (`Extras`): its probed heads' queries kept for `readout`, masked
//! heads' attention recomputed over the keys their masks keep, vectors added to mixer outputs.

use std::ops::Range;

use bundle::{Load, Scope, Store, load_each};
use kernels::ops::weigh;
use kernels::{QUAD, Table, Vector, dot_f32, dot_f32_each};
use team::{Ctx, PerThread, SharedBuf};

mod extras;

use super::experts::{self, project_into};
use super::{Mixer, Rows, State, attention, check, delta, load_mixer, load_norms};
use crate::layer::{Activation, FeedForward, Norm, Pass, Source, inner, input, prepare};
use crate::transformer::Span;

pub use super::experts::Experts;
pub use extras::{Extras, Head, HeadMask};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// The layers' dimensions; `stack.feed_forward` is the dense layers' inner width.
    pub stack: super::Shape,
    /// Layers before the first with experts.
    pub dense_layers: usize,
    pub experts: Experts,
    /// The epsilon of the attention heads' RMSNorms.
    pub head_norm_eps: f32,
}

impl Shape {
    /// Sources of the final route: the input and two per layer.
    pub fn sources(&self) -> usize {
        2 * self.stack.layers + 1
    }

    /// Activations for calls of up to `rows` rows.
    pub fn buffers(&self, rows: usize, threads: usize) -> Buffers {
        let hidden = self.stack.hidden;
        Buffers {
            hybrid: self.stack.buffers(rows, threads),
            sources: SharedBuf::new(self.sources() * rows * hidden),
            mean_squares: SharedBuf::new(self.sources() * rows),
            rows,
            experts: experts::Buffers::new(
                &self.experts,
                (hidden, rows, self.stack.layers),
                threads,
            ),
            scores: PerThread::new(threads, Scores::default),
            probe: SharedBuf::new(
                self.stack.attention_layers() * self.stack.attention.heads().width(),
            ),
        }
    }
}

/// Activations of one call.
pub struct Buffers {
    /// The mixers' activations; `hybrid.stack.hidden` holds each route, the last the stack's
    /// output.
    pub hybrid: super::Buffers,
    /// Every source of the call's rows, `sources × rows × hidden`, source after source. Source 0
    /// is the stack's input, the caller's.
    pub sources: SharedBuf,
    /// Each source's rows' mean squares, `sources × rows`, once a route has read them.
    mean_squares: SharedBuf,
    rows: usize,
    experts: experts::Buffers,
    scores: PerThread<Scores>,
    /// The probed heads' queries of the last decode row, `Extras::probe`'s order.
    probe: SharedBuf,
}

#[derive(Default)]
struct Scores {
    scores: Vec<f32>,
    /// The scores' copy that `weigh` turns into weights.
    weights: Vec<f32>,
}

impl Buffers {
    /// Layer `layer`'s router logits of the last call's `rows` rows (`rows × experts`), and each
    /// row's picks (the experts' ids as values, `rows × chosen`, the likeliest first), for checks
    /// against a reference.
    pub fn router(&self, layer: usize, rows: usize) -> (&[f32], &[f32]) {
        (
            self.experts.logits(layer, rows),
            self.experts.picks(layer, rows),
        )
    }

    /// The first row of source `source` in `sources`, counted in rows.
    pub fn source_row(&self, source: usize) -> usize {
        source * self.rows
    }
}

enum Expansion {
    Dense(FeedForward),
    Experts(experts::Weights),
}

struct RoutedLayer {
    norm1: Norm,
    mixer: Mixer,
    norm2: Norm,
    expansion: Expansion,
}

pub struct Routed {
    shape: Shape,
    /// `[sources, hidden]`.
    queries: Vec<f32>,
    layers: Vec<RoutedLayer>,
    norm: Vector,
}

impl Routed {
    /// Every layer and the final route over the call's rows.
    ///
    /// # Panics
    /// When the rows are more than the buffers hold, or reach past the cache's capacity.
    pub fn forward(
        &self,
        ctx: &Ctx,
        (state, buffers): (&State, &Buffers),
        rows: &Rows,
        extras: &Extras,
    ) {
        let pass = self.pass(ctx, buffers, rows.positions.len());
        for index in 0..self.layers.len() {
            self.layer(&pass, (state, buffers), (index, rows), extras);
        }
        self.route(&pass, buffers, 2 * self.layers.len());
    }

    /// `forward` of rows of which only the last's output is read afterwards (a prompt): the rows
    /// before the last go through the last layer's route and mixer, for its state, and the rest
    /// of the stack runs on the last row alone, whose arithmetic does not depend on the rows
    /// beside it. Only the last row of `buffers.hybrid.stack.hidden` is the stack's output.
    ///
    /// # Panics
    /// As `forward`.
    pub fn forward_to_last(&self, ctx: &Ctx, state: &State, buffers: &Buffers, rows: &Rows) {
        let count = rows.positions.len();
        let last_layer = self.layers.len() - 1;
        let pass = self.pass(ctx, buffers, count);
        for index in 0..last_layer {
            self.layer(&pass, (state, buffers), (index, rows), &Extras::NONE);
        }
        self.route(&pass, buffers, 2 * last_layer);
        self.mix(&pass, (state, buffers), (last_layer, rows));
        self.move_last(&pass, buffers, (count - 1, 0));
        let last = self.pass(ctx, buffers, 1);
        self.project_mixed(&last, buffers, last_layer, &Extras::NONE);
        self.route(&last, buffers, 2 * last_layer + 1);
        self.expand(&last, buffers, last_layer);
        self.route(&last, buffers, 2 * self.layers.len());
        let hidden = &buffers.hybrid.stack.hidden;
        let width = self.shape.stack.hidden;
        for column in ctx.split(width, 1) {
            hidden.set((count - 1) * width + column, hidden.get(column));
        }
        ctx.barrier();
    }

    /// The final route's RMSNorm, its weights and epsilon.
    pub fn norm(&self) -> (&Vector, f32) {
        (&self.norm, self.shape.stack.norm_eps)
    }

    fn pass<'call>(&self, ctx: &'call Ctx, buffers: &'call Buffers, rows: usize) -> Pass<'call> {
        assert!(rows <= buffers.rows, "the buffers hold the rows");
        Pass {
            ctx,
            buffers: &buffers.hybrid.stack,
            rows,
            heads: self.shape.stack.attention.heads(),
        }
    }

    /// Layer `index`: its two routes and sub-layers.
    fn layer(
        &self,
        pass: &Pass,
        call: (&State, &Buffers),
        (index, rows): (usize, &Rows),
        extras: &Extras,
    ) {
        let buffers = call.1;
        self.route(pass, buffers, 2 * index);
        self.mix(pass, call, (index, rows));
        if !extras.probe.is_empty() || !extras.masks.is_empty() {
            self.attend_extras(pass, call, (index, rows.first), extras);
        }
        self.project_mixed(pass, buffers, index, extras);
        self.route(pass, buffers, 2 * index + 1);
        self.expand(pass, buffers, index);
    }

    /// `hidden` = route `route` of the sources before it: by rows, or by columns of one row.
    fn route(&self, pass: &Pass, buffers: &Buffers, route: usize) {
        let hidden = self.shape.stack.hidden;
        let query = &self.queries[route * hidden..(route + 1) * hidden];
        let sources = buffers.sources.read();
        let eps = self.shape.stack.norm_eps;
        let scratch = buffers.scores.get(pass.ctx);
        let (rows, cols) = if pass.rows == 1 {
            (0..1, pass.ctx.split(hidden, QUAD))
        } else {
            (pass.ctx.split(pass.rows, 1), 0..hidden)
        };
        for row in rows {
            let source = |index: usize| {
                let at = (buffers.source_row(index) + row) * hidden;
                &sources[at..at + hidden]
            };
            let newest = source(route);
            let newest_square = dot_f32(newest, newest) / hidden as f32;
            if pass.rows > 1 || pass.ctx.is_first() {
                let kept = buffers.source_row(route) + row;
                buffers.mean_squares.set(kept, newest_square);
            }
            let mean_squares = buffers.mean_squares.read();
            let mean_square = |index: usize| {
                if index == route {
                    newest_square
                } else {
                    mean_squares[buffers.source_row(index) + row]
                }
            };
            score(
                query,
                (route + 1, source),
                (mean_square, eps),
                &mut scratch.scores,
            );
            let at = row * hidden;
            let out = pass.buffers.hidden.part(at + cols.start..at + cols.end);
            mix_sources(scratch, (source, cols.clone()), out);
        }
        pass.ctx.barrier();
    }

    /// Layer `index`'s mixer over `norm1(hidden)` into `buffers.hybrid.stack.attention`.
    fn mix(
        &self,
        pass: &Pass,
        (state, buffers): (&State, &Buffers),
        (index, rows): (usize, &Rows),
    ) {
        let layer = &self.layers[index];
        let slot = self.shape.stack.slot(index);
        let projection = match &layer.mixer {
            Mixer::Attention(weights) => &weights.qkv,
            Mixer::Delta(weights) => &weights.input,
        };
        prepare(pass, Source::Normed(&layer.norm1), projection);
        pass.ctx.barrier();
        let normed = input(pass, Source::Normed(&layer.norm1), projection);
        match &layer.mixer {
            Mixer::Attention(weights) => {
                let span = Span {
                    rows: pass.rows,
                    first: rows.first,
                    mask: rows.mask,
                };
                let call = attention::Call {
                    cache: &state.cache,
                    slot,
                    span,
                    positions: rows.positions,
                };
                weights.mix(pass, &normed, &call);
            }
            Mixer::Delta(weights) => {
                let call = delta::Call {
                    state: &state.delta,
                    slot,
                    convolved: &buffers.hybrid.convolved,
                    scratch: &buffers.hybrid.scratch,
                };
                weights.mix(pass, &normed, &call);
            }
        }
    }

    /// Layer `index`'s mixer output projected into source `2 · index + 1`, plus its deltas.
    fn project_mixed(&self, pass: &Pass, buffers: &Buffers, index: usize, extras: &Extras) {
        let out = match &self.layers[index].mixer {
            Mixer::Attention(weights) => &weights.out,
            Mixer::Delta(weights) => &weights.out,
        };
        let attended = Source::Buffer(&pass.buffers.attention);
        prepare(pass, attended, out);
        pass.ctx.barrier();
        let target = (&buffers.sources, buffers.source_row(2 * index + 1));
        project_into(pass, out, &input(pass, attended, out), target);
        self.add_deltas(pass, buffers, 2 * index + 1, extras);
        pass.ctx.barrier();
    }

    /// Layer `index`'s feed-forward over `norm2(hidden)` into source `2 · index + 2`.
    fn expand(&self, pass: &Pass, buffers: &Buffers, index: usize) {
        let layer = &self.layers[index];
        let target = (&buffers.sources, buffers.source_row(2 * index + 2));
        match &layer.expansion {
            Expansion::Dense(feed_forward) => {
                prepare(pass, Source::Normed(&layer.norm2), feed_forward.first());
                pass.ctx.barrier();
                inner(pass, &layer.norm2, feed_forward);
                pass.ctx.barrier();
                let (inner, down) = (Source::Buffer(&pass.buffers.inner), feed_forward.down());
                prepare(pass, inner, down);
                pass.ctx.barrier();
                project_into(pass, down, &input(pass, inner, down), target);
                pass.ctx.barrier();
            }
            Expansion::Experts(weights) => {
                weights.forward(pass, (&layer.norm2, &buffers.experts, index), target);
            }
        }
    }

    /// Row `from` of every source the last layer's mixer reads, of their mean squares and of the
    /// mixer's output, copied to row `to`, by this thread's columns.
    fn move_last(&self, pass: &Pass, buffers: &Buffers, (from, to): (usize, usize)) {
        let hidden = self.shape.stack.hidden;
        let read = 2 * (self.layers.len() - 1) + 1;
        for source in 0..read {
            let first = buffers.source_row(source);
            for column in pass.ctx.split(hidden, 1) {
                let value = buffers.sources.get((first + from) * hidden + column);
                buffers.sources.set((first + to) * hidden + column, value);
            }
            if pass.ctx.is_first() {
                let square = buffers.mean_squares.get(first + from);
                buffers.mean_squares.set(first + to, square);
            }
        }
        let width = self.shape.stack.attention.heads().width();
        let attention = &pass.buffers.attention;
        for column in pass.ctx.split(width, 1) {
            attention.set(to * width + column, attention.get(from * width + column));
        }
        pass.ctx.barrier();
    }
}

/// `scores`: for each of `count` sources, its dot with `query` over its RMS (`rms_norm` without
/// a weight, then the dot).
///
/// Never inlined: V8 optimizes a wasm function on a later call, never a loop already running,
/// and a route is entered once per sub-layer.
#[inline(never)]
fn score<'sources>(
    query: &[f32],
    (count, source): (usize, impl Fn(usize) -> &'sources [f32]),
    (mean_square, eps): (impl Fn(usize) -> f32, f32),
    scores: &mut Vec<f32>,
) {
    scores.resize(count, 0.0);
    dot_f32_each(query, count, &source, |index, dot| {
        scores[index] = dot / (mean_square(index) + eps).sqrt();
    });
}

/// `out`: the softmax of `scratch.scores` weighing the sources' columns `cols`.
///
/// Never inlined: as `score`.
#[inline(never)]
fn mix_sources<'sources>(
    scratch: &mut Scores,
    (source, cols): (impl Fn(usize) -> &'sources [f32], Range<usize>),
    out: &mut [f32],
) {
    scratch.weights.clone_from(&scratch.scores);
    weigh(
        &mut scratch.weights,
        |index| &source(index)[cols.clone()],
        out,
    );
}

impl Load for Routed {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, bundle::Error> {
        let stack = &shape.stack;
        check(prefix, stack)?;
        let mut index = 0;
        let layers = load_each(
            store,
            &format!("{prefix}.layers"),
            stack.layers,
            |store, name| {
                let layer = load_layer(store, name, &shape, index);
                index += 1;
                layer
            },
        )?;
        let mut scope = Scope::new(store, prefix);
        let queries: Table = scope.load("queries", [shape.sources(), stack.hidden])?;
        Ok(Self {
            queries: queries.dequantize(),
            norm: scope.load("norm", stack.hidden)?,
            layers,
            shape,
        })
    }
}

/// Layer `index`, under `prefix`.
fn load_layer(
    store: &mut Store,
    prefix: &str,
    shape: &Shape,
    index: usize,
) -> Result<RoutedLayer, bundle::Error> {
    let stack = &shape.stack;
    let mixer = load_mixer(store, prefix, stack, (index, shape.head_norm_eps))?;
    let expansion = if index < shape.dense_layers {
        let mut scope = Scope::new(store, prefix);
        let width = stack.feed_forward;
        Expansion::Dense(FeedForward::gated(
            &mut scope,
            stack.hidden,
            width,
            Activation::Silu,
        )?)
    } else {
        let experts = (stack.hidden, shape.experts);
        Expansion::Experts(experts::Weights::load(
            store,
            prefix,
            experts,
            stack.norm_eps,
        )?)
    };
    let [norm1, norm2] = load_norms(&mut Scope::new(store, prefix), stack)?;
    Ok(RoutedLayer {
        norm1,
        mixer,
        norm2,
        expansion,
    })
}
