//! What a decode row of one sequence asks of `Routed` beside its forward: query heads whose
//! queries it keeps, for a readout of their attention over a span of keys (an alignment probe);
//! query heads whose attention leaves out the keys of a span outside a window (a hard mask); and
//! vectors added to mixer outputs as they are written (steering).

use std::ops::Range;

use kernels::ops::{attend, softmax};
use kernels::{COLUMN_ALIGN, dot_f32};

use super::{Buffers, Mixer, Routed, State};
use crate::layer::Pass;

/// A query head of an attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head {
    pub layer: usize,
    pub head: usize,
}

/// `head`'s attention with the keys of `span` outside `kept` left out (positions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadMask {
    pub head: Head,
    pub span: Range<usize>,
    pub kept: Range<usize>,
}

/// A decode row's extras; `Extras::NONE` for a plain read.
#[derive(Debug, Clone, Copy)]
pub struct Extras<'call> {
    /// Heads whose queries `forward` keeps for `readout`, in order.
    pub probe: &'call [Head],
    pub masks: &'call [HeadMask],
    /// A mixer output's source (`2 · layer + 1`) and the vector added to it.
    pub deltas: &'call [(usize, Vec<f32>)],
}

impl Extras<'_> {
    pub const NONE: Extras<'static> = Extras {
        probe: &[],
        masks: &[],
        deltas: &[],
    };
}

impl Routed {
    /// After layer `index`'s attention of a decode row at position `first`: the probed heads'
    /// queries kept; each masked head of the layer recomputed over the keys its mask keeps and
    /// gated again, by heads, then a barrier. No barrier for a layer without masks.
    pub(super) fn attend_extras(
        &self,
        pass: &Pass,
        (state, buffers): (&State, &Buffers),
        (index, first): (usize, usize),
        extras: &Extras,
    ) {
        let Mixer::Attention(weights) = &self.layers[index].mixer else {
            return;
        };
        let heads = self.shape.stack.attention.heads();
        let stride = self.shape.stack.attention.qkv();
        let slot = self.shape.stack.slot(index);
        let qkv = pass.buffers.qkv.read();
        let query = |head: usize| &qkv[head * heads.head_dim..][..heads.head_dim];
        if pass.ctx.is_first() {
            let kept = extras
                .probe
                .iter()
                .enumerate()
                .filter(|(_, probe)| probe.layer == index);
            for (at, probe) in kept {
                let span = at * heads.head_dim..(at + 1) * heads.head_dim;
                buffers.probe.part(span).copy_from_slice(query(probe.head));
            }
        }
        let masked = || extras.masks.iter().filter(|mask| mask.head.layer == index);
        let count = masked().count();
        if count == 0 {
            return;
        }
        let scores = &mut pass.buffers.scratch.get(pass.ctx).scores;
        let share = pass.ctx.split(count, 1);
        for mask in masked().skip(share.start).take(share.len()) {
            let head = mask.head.head;
            let kv_head = head / (heads.heads / heads.kv_heads);
            let (left, right) = (
                mask.span.start..mask.kept.start,
                mask.kept.end..mask.span.end,
            );
            // The span lies before the row: every key left out is one the row would read.
            let keys = first + 1 - left.len() - right.len();
            let position = |key: usize| {
                let key = if key >= left.start {
                    key + left.len()
                } else {
                    key
                };
                if key >= right.start {
                    key + right.len()
                } else {
                    key
                }
            };
            let at = head * heads.head_dim;
            let out = pass.buffers.attention.part(at..at + heads.head_dim);
            let key_value = |key| state.cache.head(slot, kv_head, position(key));
            attend(query(head), keys, key_value, scores, out);
            let gates = weights.gates(&qkv[..stride], head);
            for (value, gate) in out.iter_mut().zip(gates.iter().cycle()) {
                *value *= gate;
            }
        }
        pass.ctx.barrier();
    }

    /// `deltas` of source `source` added to its rows, by the columns `project_into` wrote.
    pub(super) fn add_deltas(
        &self,
        pass: &Pass,
        buffers: &Buffers,
        source: usize,
        extras: &Extras,
    ) {
        let hidden = self.shape.stack.hidden;
        let cols = pass.ctx.split(hidden, COLUMN_ALIGN);
        for (_, delta) in extras.deltas.iter().filter(|(target, _)| *target == source) {
            for row in 0..pass.rows {
                let at = (buffers.source_row(source) + row) * hidden;
                let written = buffers.sources.part(at + cols.start..at + cols.end);
                for (value, added) in written.iter_mut().zip(&delta[cols.clone()]) {
                    *value += added;
                }
            }
        }
    }

    /// The probed heads' attention over the keys of `span` from the queries the last forward
    /// kept: each head's softmax over the keys its mask keeps (all of `span` without one),
    /// summed into `sums` (one per key of `span`). One thread, after the team run.
    pub fn readout(
        &self,
        (state, buffers): (&State, &Buffers),
        (extras, span): (&Extras, Range<usize>),
        (scores, sums): (&mut Vec<f32>, &mut [f32]),
    ) {
        let heads = self.shape.stack.attention.heads();
        let scale = 1.0 / (heads.head_dim as f32).sqrt();
        let kept_queries = buffers.probe.read();
        sums.fill(0.0);
        for (at, probe) in extras.probe.iter().enumerate() {
            let query = &kept_queries[at * heads.head_dim..(at + 1) * heads.head_dim];
            let kept = extras
                .masks
                .iter()
                .find(|mask| mask.head == *probe)
                .map_or(span.clone(), |mask| mask.kept.clone());
            let (slot, kv_head) = (
                self.shape.stack.slot(probe.layer),
                probe.head / (heads.heads / heads.kv_heads),
            );
            scores.clear();
            scores.extend(
                kept.clone()
                    .map(|key| dot_f32(query, state.cache.head(slot, kv_head, key).0) * scale),
            );
            softmax(scores);
            for (key, probability) in kept.zip(scores.iter()) {
                sums[key - span.start] += probability;
            }
        }
    }
}
