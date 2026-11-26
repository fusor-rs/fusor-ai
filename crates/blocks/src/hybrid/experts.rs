//! A latent mixture of experts (ZONOS3's feed-forward): a router over the layer's normed input,
//! RMS-normed again, picks each row's `chosen` experts by `logit − bias` and weighs them by the
//! softmax of their logits; the row goes down to a `latent` width, through each chosen expert (a
//! SiLU-gated feed-forward `width` wide) and back up, the experts' outputs summed by those
//! weights in between (the likeliest first, from zero).
//!
//! Tensors under a layer's prefix `p`: `p.router_norm`, `p.router` (`[count, hidden]`, f32 so
//! that a profile's quantization does not move the choices), `p.router_bias`, `p.latent_down`,
//! `p.latent_up` and `p.experts.{e}.{gate, up, down}`.
//!
//! `forward` takes the same phases however many experts the rows choose, each followed by a
//! barrier: the input prepared for `latent_down` and the router's input by rows; `latent_down`
//! and the router by columns; every thread ranking every row's experts alike, then gathering its
//! share of the slots (a row's place with one expert, the slots in expert order); the slots
//! prepared; every expert's gate and up by columns, swept; their output prepared; every expert's
//! down by columns; the weighted sums by rows; those prepared; `latent_up` into the target by
//! columns.

use std::ops::Range;

use bundle::{Scope, Store, load_each};
use kernels::ops::{rms_norm, silu_sweep, softmax};
use kernels::{COLUMN_ALIGN, Input, Linear, NARROW_COLUMN_ALIGN, QUAD, ROWS_PER_CALL, Vector};
use team::{PerThread, SharedBuf};

use crate::layer::{self, Heads, Norm, Pass, Source, Widths, input, prepare};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Experts {
    pub count: usize,
    /// Experts of each row.
    pub chosen: usize,
    pub latent: usize,
    /// An expert's inner width.
    pub width: usize,
}

struct Expert {
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub(super) struct Weights {
    router_norm: Vector,
    router: Linear,
    router_bias: Vector,
    latent_down: Linear,
    latent_up: Linear,
    experts: Vec<Expert>,
    shape: Experts,
    eps: f32,
}

/// The activations of a call of up to `rows` rows.
pub(super) struct Buffers {
    /// The router's input, `rows × hidden`.
    routed: SharedBuf,
    /// Every layer's router logits, `layers × rows × count`, and its rows' picks, `layers × rows ×
    /// chosen` (the experts' ids), kept for checks against a reference.
    logits: SharedBuf,
    picks: SharedBuf,
    rows: usize,
    shape: Experts,
    /// The rows down at the latent width, `rows × latent`.
    latent: SharedBuf,
    /// The slots' pass: their latents gathered into `slots.hidden`, and prepared.
    slots: layer::Buffers,
    /// The slots' experts' inner activations, `slots × width`.
    inner: SharedBuf,
    /// The slots' expert outputs, `slots × latent`.
    outputs: SharedBuf,
    /// Each row's outputs weighed and summed, `rows × latent`.
    summed: SharedBuf,
    scratch: PerThread<Scratch>,
}

/// One thread's ranking of the call's rows (the same in every thread) and its scratch.
#[derive(Default)]
struct Scratch {
    normed: Vec<f32>,
    /// Each pick (a row's `chosen` in turn, the likeliest first): its expert, row and weight.
    picks: Vec<(usize, usize, f32)>,
    /// The picks in expert order: slot `s` is pick `order[s]`.
    order: Vec<usize>,
    /// Each pick's slot.
    slots: Vec<usize>,
    /// A row's chosen logits on their way to weights.
    weights: Vec<f32>,
    /// Each expert's slots.
    ranges: Vec<Range<usize>>,
    up_share: Vec<f32>,
}

impl Buffers {
    pub(super) fn new(
        shape: &Experts,
        (hidden, rows, layers): (usize, usize, usize),
        threads: usize,
    ) -> Self {
        let slots = rows * shape.chosen;
        let widths = Widths::feed_forward(shape.latent, shape.width);
        Self {
            routed: SharedBuf::new(rows * hidden),
            logits: SharedBuf::new(layers * rows * shape.count),
            picks: SharedBuf::new(layers * rows * shape.chosen),
            rows,
            shape: *shape,
            latent: SharedBuf::new(rows * shape.latent),
            slots: layer::Buffers::new(&widths, slots, threads),
            inner: SharedBuf::new(slots * shape.width),
            outputs: SharedBuf::new(slots * shape.latent),
            summed: SharedBuf::new(rows * shape.latent),
            scratch: PerThread::new(threads, Scratch::default),
        }
    }
}

impl Buffers {
    /// Layer `layer`'s router logits of the last call's `rows` rows, `rows × count`.
    pub(super) fn logits(&self, layer: usize, rows: usize) -> &[f32] {
        let count = self.shape.count;
        &self.logits.read()[layer * self.rows * count..][..rows * count]
    }

    /// Layer `layer`'s picks of the last call's `rows` rows, `rows × chosen`, the likeliest first.
    pub(super) fn picks(&self, layer: usize, rows: usize) -> &[f32] {
        let chosen = self.shape.chosen;
        &self.picks.read()[layer * self.rows * chosen..][..rows * chosen]
    }
}

impl Weights {
    pub(super) fn load(
        store: &mut Store,
        prefix: &str,
        (hidden, shape): (usize, Experts),
        eps: f32,
    ) -> Result<Self, bundle::Error> {
        let Experts {
            count,
            latent,
            width,
            ..
        } = shape;
        let experts = load_each(store, &format!("{prefix}.experts"), count, |store, name| {
            let mut scope = Scope::new(store, name);
            Ok(Expert {
                gate: scope.load("gate", [width, latent])?,
                up: scope.load("up", [width, latent])?,
                down: scope.load("down", [latent, width])?,
            })
        })?;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            router_norm: scope.load("router_norm", hidden)?,
            router: scope.load("router", [count, hidden])?,
            router_bias: scope.load("router_bias", count)?,
            latent_down: scope.load("latent_down", [latent, hidden])?,
            latent_up: scope.load("latent_up", [hidden, latent])?,
            experts,
            shape,
            eps,
        })
    }

    /// The experts of `norm(hidden)` for the pass's rows, `latent_up` into `target` (rows
    /// `hidden` wide from `target_row`).
    pub(super) fn forward(
        &self,
        pass: &Pass,
        (norm, buffers, layer): (&Norm, &Buffers, usize),
        target: (&SharedBuf, usize),
    ) {
        let ctx = pass.ctx;
        self.prepare_input(pass, norm, buffers);
        ctx.barrier();
        let down = input(pass, Source::Normed(norm), &self.latent_down);
        project_into(pass, &self.latent_down, &down, (&buffers.latent, 0));
        self.route(pass, (buffers, layer));
        ctx.barrier();
        let scratch = buffers.scratch.get(ctx);
        self.rank((pass.rows, layer), buffers, scratch);
        if ctx.is_first() {
            let first = layer * buffers.rows * self.shape.chosen;
            let picks = buffers.picks.part(first..first + scratch.picks.len());
            for (slot, pick) in picks.iter_mut().zip(&scratch.picks) {
                *slot = pick.0 as f32;
            }
        }
        self.gather(pass, buffers, scratch);
        ctx.barrier();
        let slots = Pass {
            ctx,
            buffers: &buffers.slots,
            rows: scratch.order.len(),
            heads: Heads::NONE,
        };
        let first = &self.experts[0];
        let gathered = Source::Buffer(&buffers.slots.hidden);
        prepare(&slots, gathered, &first.gate);
        ctx.barrier();
        let gathered = input(&slots, gathered, &first.gate);
        self.expand(&slots, &gathered, (buffers, scratch));
        ctx.barrier();
        let inner = Source::Buffer(&buffers.inner);
        prepare(&slots, inner, &first.down);
        ctx.barrier();
        self.contract(
            &slots,
            &input(&slots, inner, &first.down),
            (buffers, scratch),
        );
        ctx.barrier();
        self.sum(pass, buffers, scratch);
        ctx.barrier();
        let summed = Source::Buffer(&buffers.summed);
        prepare(pass, summed, &self.latent_up);
        ctx.barrier();
        project_into(
            pass,
            &self.latent_up,
            &input(pass, summed, &self.latent_up),
            target,
        );
        ctx.barrier();
    }

    /// `norm(hidden)` prepared for `latent_down`, and this thread's rows of the router's input:
    /// that, RMS-normed again.
    fn prepare_input(&self, pass: &Pass, norm: &Norm, buffers: &Buffers) {
        prepare(pass, Source::Normed(norm), &self.latent_down);
        let hidden = self.router_norm.values().len();
        let normed = &mut buffers.scratch.get(pass.ctx).normed;
        normed.resize(hidden, 0.0);
        for row in pass.ctx.split(pass.rows, 1) {
            let span = row * hidden..(row + 1) * hidden;
            norm.apply(&pass.buffers.hidden.read()[span.clone()], normed);
            let weights = self.router_norm.values();
            rms_norm(normed, weights, self.eps, buffers.routed.part(span));
        }
    }

    /// This thread's columns of the router's logits of every row.
    fn route(&self, pass: &Pass, (buffers, layer): (&Buffers, usize)) {
        let (count, hidden) = (self.shape.count, self.router_norm.values().len());
        let quant = &mut pass.buffers.scratch.get(pass.ctx).quant;
        let routed = quant.input(
            &self.router.matrix(),
            &buffers.routed.read()[..pass.rows * hidden],
        );
        let cols = pass.ctx.split(count, NARROW_COLUMN_ALIGN);
        let (logits, first) = (&buffers.logits, layer * buffers.rows);
        self.router.project(&routed, cols, |row, expert, logit| {
            logits.set((first + row) * count + expert, logit);
        });
    }

    /// Every row's picks, and the slots in expert order: each thread ranks alike.
    fn rank(&self, (rows, layer): (usize, usize), buffers: &Buffers, scratch: &mut Scratch) {
        let count = self.shape.count;
        let logits = buffers.logits(layer, rows);
        scratch.picks.clear();
        for row in 0..rows {
            let row_logits = &logits[row * count..(row + 1) * count];
            self.choose(row_logits, row, (&mut scratch.picks, &mut scratch.weights));
        }
        let picks = &scratch.picks;
        scratch.order.clear();
        scratch.order.extend(0..picks.len());
        scratch
            .order
            .sort_unstable_by_key(|&pick| (picks[pick].0, pick));
        scratch.slots.resize(picks.len(), 0);
        scratch.ranges.clear();
        scratch.ranges.resize(count, 0..0);
        for (slot, &pick) in scratch.order.iter().enumerate() {
            scratch.slots[pick] = slot;
            let range = &mut scratch.ranges[picks[pick].0];
            if range.start == range.end {
                *range = slot..slot;
            }
            range.end = slot + 1;
        }
    }

    /// Row `row`'s picks by the largest `logit − bias` (the first of equals), each weighed by the
    /// softmax of the chosen logits, onto `picks`.
    fn choose(
        &self,
        logits: &[f32],
        row: usize,
        (picks, weights): (&mut Vec<(usize, usize, f32)>, &mut Vec<f32>),
    ) {
        let bias = self.router_bias.values();
        let biased = |expert: usize| logits[expert] - bias[expert];
        let first = picks.len();
        for _ in 0..self.shape.chosen {
            let taken = &picks[first..];
            let best = (0..logits.len())
                .filter(|&expert| taken.iter().all(|pick| pick.0 != expert))
                .max_by(|&one, &other| biased(one).total_cmp(&biased(other)).then(other.cmp(&one)))
                .expect("more experts than chosen");
            picks.push((best, row, logits[best]));
        }
        weights.clear();
        weights.extend(picks[first..].iter().map(|pick| pick.2));
        softmax(weights);
        for (pick, &weight) in picks[first..].iter_mut().zip(weights.iter()) {
            pick.2 = weight;
        }
    }

    /// This thread's slots: their rows' latents gathered.
    fn gather(&self, pass: &Pass, buffers: &Buffers, scratch: &Scratch) {
        let latent = self.shape.latent;
        let latents = buffers.latent.read();
        for slot in pass.ctx.split(scratch.order.len(), 1) {
            let row = scratch.picks[scratch.order[slot]].1;
            let gathered = buffers
                .slots
                .hidden
                .part(slot * latent..(slot + 1) * latent);
            gathered.copy_from_slice(&latents[row * latent..(row + 1) * latent]);
        }
    }

    /// `inner[slots, cols] = silu(gate) · up` of every slot's expert, for this thread's columns,
    /// `ROWS_PER_CALL` slots at a time: the activation is swept after its block's projection,
    /// not in the store.
    fn expand(&self, slots: &Pass, input: &Input, (buffers, scratch): (&Buffers, &mut Scratch)) {
        let Experts { latent, width, .. } = self.shape;
        let cols = slots.ctx.split(width, COLUMN_ALIGN);
        // A team wider than the column units leaves some threads none: they gate nothing.
        if cols.start == cols.end {
            return;
        }
        for (expert, range) in self.experts.iter().zip(&scratch.ranges) {
            for start in range.clone().step_by(ROWS_PER_CALL) {
                let rows = start..(start + ROWS_PER_CALL).min(range.end);
                let block = input.block(latent, rows.clone());
                let share = (&buffers.inner, cols.clone());
                expand_block(expert, (&block, rows), share, &mut scratch.up_share);
            }
        }
    }

    /// `outputs[slots, cols]`, every slot's expert's down projection, for this thread's columns.
    fn contract(&self, slots: &Pass, input: &Input, (buffers, scratch): (&Buffers, &Scratch)) {
        let Experts { latent, width, .. } = self.shape;
        let cols = slots.ctx.split(latent, COLUMN_ALIGN);
        let outputs = &buffers.outputs;
        for (expert, range) in self.experts.iter().zip(&scratch.ranges) {
            if range.start == range.end {
                continue;
            }
            let block = input.block(width, range.clone());
            let start = range.start;
            expert
                .down
                .project_quads(&block, cols.clone(), move |row, first, values| {
                    let at = (start + row) * latent + first;
                    outputs.part(at..at + QUAD).copy_from_slice(&values);
                });
        }
    }

    /// This thread's rows of `summed`: each pick's output by its weight, the likeliest first,
    /// added from zero.
    fn sum(&self, pass: &Pass, buffers: &Buffers, scratch: &Scratch) {
        let Experts { chosen, latent, .. } = self.shape;
        let outputs = buffers.outputs.read();
        for row in pass.ctx.split(pass.rows, 1) {
            let summed = buffers.summed.part(row * latent..(row + 1) * latent);
            summed.fill(0.0);
            for pick in row * chosen..(row + 1) * chosen {
                let (weight, slot) = (scratch.picks[pick].2, scratch.slots[pick]);
                let output = &outputs[slot * latent..(slot + 1) * latent];
                for (sum, value) in summed.iter_mut().zip(output) {
                    *sum += value * weight;
                }
            }
        }
    }
}

/// `inner[rows, cols] = silu(gate) · up` of `expert` over its slots `rows` (`block`), the ups
/// through `up_share`.
fn expand_block(
    expert: &Expert,
    (block, rows): (&Input, Range<usize>),
    (inner, cols): (&SharedBuf, Range<usize>),
    up_share: &mut Vec<f32>,
) {
    let width = expert.gate.matrix().rows;
    let (start, share, first_col) = (rows.start, cols.len(), cols.start);
    expert
        .gate
        .project_quads(block, cols.clone(), move |row, first, values| {
            let at = (start + row) * width + first;
            inner.part(at..at + QUAD).copy_from_slice(&values);
        });
    up_share.resize(rows.len() * share, 0.0);
    let ups = up_share.as_mut_slice();
    expert
        .up
        .project_quads(block, cols.clone(), move |row, first, values| {
            let at = row * share + first - first_col;
            ups[at..at + QUAD].copy_from_slice(&values);
        });
    for (slot, ups) in rows.zip(up_share.chunks_exact(share)) {
        let gated = inner.part(slot * width + cols.start..slot * width + cols.end);
        silu_sweep(gated);
        for (gated, up) in gated.iter_mut().zip(ups) {
            *gated *= up;
        }
    }
}

/// `target`'s rows from `first_row` = `linear(input)`, by this thread's columns.
pub(super) fn project_into(
    pass: &Pass,
    linear: &Linear,
    input: &Input,
    (target, first_row): (&SharedBuf, usize),
) {
    let width = linear.matrix().rows;
    let cols = pass.ctx.split(width, COLUMN_ALIGN);
    linear.project_quads(input, cols, move |row, first, values| {
        let at = (first_row + row) * width + first;
        target.part(at..at + QUAD).copy_from_slice(&values);
    });
}
