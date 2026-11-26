//! The language model: a row's embedding is the sum of its columns' (ten audio tables, one text
//! table), the speaker row's the projected speaker embedding and a condition row its table's
//! bucket, RMS-normed without a weight; then the routed stack (`blocks::hybrid::routed`), and
//! from the last row read the head's logits over every codebook, softcapped.

use std::ops::Range;

use blocks::hybrid::routed::{self, Extras, Routed};
use blocks::hybrid::{Rows as StackRows, State};
use blocks::lm::Prediction;
use blocks::rotary::Position;
use blocks::transformer::Mask;
use bundle::{Load, Scope, Store, load_each};
use kernels::ops::rms_norm;
use kernels::{Input, Linear, Table};
use team::{Ctx, PerThread, Team};

use crate::model::{
    AUDIO_VOCABULARY, CODEBOOKS, CONDITIONS, HIDDEN, NORM_EPS, SOFTCAP, SPEAKER_WIDTH, STACK,
    TEXT_ROWS,
};
use crate::prompt::{COLUMNS, Row};

/// The weights of the embeddings' norm, which has none.
static UNWEIGHTED: [f32; HIDDEN] = [1.0; HIDDEN];

pub struct Lm {
    audio: Vec<Table>,
    text: Table,
    speaker: Linear,
    conditions: Vec<Table>,
    stack: Routed,
    head: Linear,
}

impl Load for Lm {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, bundle::Error> {
        let embed = format!("{prefix}.embed");
        let audio = load_each(store, &embed, CODEBOOKS, |store, name| {
            Table::load(store, name, [AUDIO_VOCABULARY, HIDDEN])
        })?;
        let conditions = CONDITIONS
            .iter()
            .enumerate()
            .map(|(index, condition)| {
                let name = format!("{prefix}.conditions.{index}");
                Table::load(store, &name, [condition.buckets() + 1, HIDDEN])
            })
            .collect::<Result<_, _>>()?;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            text: scope.load("embed.text", [TEXT_ROWS, HIDDEN])?,
            speaker: scope.load("speaker", [HIDDEN, SPEAKER_WIDTH])?,
            stack: scope.load("stack", STACK)?,
            head: scope.load("head", [CODEBOOKS * AUDIO_VOCABULARY, HIDDEN])?,
            audio,
            conditions,
        })
    }
}

/// The rows of a read: consecutive rows of one sequence from position `first`, and the
/// embeddings that replace the special rows' (positions in the sequence).
pub struct Rows<'rows> {
    pub rows: &'rows [Row],
    pub first: usize,
    /// The speaker row's position, and the speaker embedding through the projection.
    pub speaker: Option<(usize, &'rows [f32])>,
    /// The first condition row's position, and each row's bucket.
    pub conditions: Option<(usize, [usize; CONDITIONS.len()])>,
}

/// The activations every read shares: the stack's, `chunk` rows per call.
pub struct Reader {
    buffers: routed::Buffers,
    chunk: usize,
    positions: Vec<Position>,
    embedding: PerThread<Vec<f32>>,
}

/// One sequence's state and the prediction from the last row it read.
pub struct Sequence {
    state: State,
    prediction: Prediction,
}

impl Reader {
    pub fn new(chunk: usize, threads: usize) -> Self {
        Self {
            buffers: STACK.buffers(chunk, threads),
            chunk,
            positions: Vec::with_capacity(chunk),
            embedding: PerThread::new(threads, || vec![0.0; HIDDEN]),
        }
    }
}

impl Sequence {
    /// A sequence of up to `capacity` rows.
    pub fn new(capacity: usize, threads: usize) -> Self {
        Self {
            state: State::new(&STACK.stack, capacity),
            prediction: Prediction::new(HIDDEN, CODEBOOKS * AUDIO_VOCABULARY, threads),
        }
    }

    /// The softcapped logits of the last row read, `CODEBOOKS × AUDIO_VOCABULARY`.
    pub fn logits(&self) -> &[f32] {
        self.prediction.logits.read()
    }
}

/// Every stage of a read, as `Lm::trace` gives them.
pub struct Trace {
    pub sources: Vec<f32>,
    /// Each expert layer's router logits (`rows × experts`) and picks (`rows × chosen`, the
    /// likeliest first).
    pub router: Vec<(Vec<f32>, Vec<usize>)>,
    pub normed: Vec<f32>,
    pub logits: Vec<f32>,
}

/// Decode steps run on at most this many threads: decode streams the weights at the memory's
/// bandwidth, which eight workers reach, and more only wait at its barriers (knowledge.md).
const DECODE_THREADS: usize = 8;

impl Lm {
    /// The speaker row's embedding: `embedding` (192 values) through the speaker projection.
    pub fn speaker_row(&self, embedding: &[f32]) -> Vec<f32> {
        let mut row = vec![0.0; HIDDEN];
        self.speaker
            .project(&Input::F32(embedding), 0..HIDDEN, |_, column, value| {
                row[column] = value;
            });
        row
    }

    /// Reads a prompt, `rows` from position 0 of `sequence`, forgetting what it read before, in
    /// chunks of the reader's rows: the last chunk to its last row (`Routed::forward_to_last`),
    /// whose prediction it leaves.
    pub fn prefill(
        &self,
        team: &Team,
        reader: &mut Reader,
        (sequence, rows): (&mut Sequence, &Rows),
    ) {
        sequence.state.clear();
        let sequence = &*sequence;
        let count = rows.rows.len();
        for start in (0..count).step_by(reader.chunk) {
            let end = (start + reader.chunk).min(count);
            let first = rows.first + start;
            reader.positions.clear();
            reader
                .positions
                .extend((first..first + end - start).map(Position::uniform));
            let chunk = Rows {
                rows: &rows.rows[start..end],
                first,
                ..*rows
            };
            let reader = &*reader;
            let stack_rows = StackRows {
                first,
                positions: &reader.positions,
                mask: Mask::Causal,
            };
            team.run(|ctx| {
                self.embed(ctx, reader, &chunk);
                let (state, buffers) = (&sequence.state, &reader.buffers);
                if end == count {
                    self.stack.forward_to_last(ctx, state, buffers, &stack_rows);
                    self.predict(ctx, reader, (sequence, end - start - 1));
                } else {
                    self.stack
                        .forward(ctx, (state, buffers), &stack_rows, &Extras::NONE);
                }
            });
        }
    }

    /// One row read by each of `steps`' sequences (a take and its CFG twin), each with its
    /// extras, in one team run on the decode threads; each sequence's prediction is its row's.
    pub fn step(&self, team: &Team, reader: &Reader, steps: &[(&Sequence, Rows, Extras)]) {
        let threads = team.threads().min(DECODE_THREADS);
        team.run_on(threads, |ctx| {
            for (sequence, rows, extras) in steps {
                let position = [Position::uniform(rows.first)];
                let stack_rows = StackRows {
                    first: rows.first,
                    positions: &position,
                    mask: Mask::Causal,
                };
                self.embed(ctx, reader, rows);
                let call = (&sequence.state, &reader.buffers);
                self.stack.forward(ctx, call, &stack_rows, extras);
                self.predict(ctx, reader, (sequence, 0));
            }
        });
    }

    /// The probed heads' attention of the last `step`'s row of `sequence` over the prompt's keys
    /// `span`, summed per key into `sums` (`Routed::readout`).
    pub fn readout(
        &self,
        (sequence, reader): (&Sequence, &Reader),
        (extras, span): (&Extras, Range<usize>),
        (scores, sums): (&mut Vec<f32>, &mut [f32]),
    ) {
        let call = (&sequence.state, &reader.buffers);
        self.stack.readout(call, (extras, span), (scores, sums));
    }

    /// Every stage of `rows` read from position 0 in one call (a check against the reference):
    /// the stack's sources (`sources × rows × HIDDEN`, source after source), each row's final
    /// route normed (`rows × HIDDEN`) and its softcapped logits (`rows × CODEBOOKS ·
    /// AUDIO_VOCABULARY`).
    pub fn trace(&self, team: &Team, rows: &Rows) -> Trace {
        let count = rows.rows.len();
        let threads = team.threads();
        let reader = Reader::new(count, threads);
        let sequence = Sequence::new(count, threads);
        let positions: Vec<Position> = (0..count).map(Position::uniform).collect();
        let stack_rows = StackRows {
            first: 0,
            positions: &positions,
            mask: Mask::Causal,
        };
        team.run(|ctx| {
            self.embed(ctx, &reader, rows);
            self.stack.forward(
                ctx,
                (&sequence.state, &reader.buffers),
                &stack_rows,
                &Extras::NONE,
            );
        });
        let (weights, eps) = self.stack.norm();
        let hidden = reader.buffers.hybrid.stack.hidden.read();
        let mut normed = vec![0.0; count * HIDDEN];
        for (row, out) in normed.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
            rms_norm(
                &hidden[row * HIDDEN..(row + 1) * HIDDEN],
                weights.values(),
                eps,
                out,
            );
        }
        let mut logits = Vec::with_capacity(count * CODEBOOKS * AUDIO_VOCABULARY);
        for row in 0..count {
            team.run(|ctx| self.predict(ctx, &reader, (&sequence, row)));
            logits.extend_from_slice(sequence.logits());
        }
        let sources = STACK.sources() * count * HIDDEN;
        let router = (STACK.dense_layers..STACK.stack.layers)
            .map(|layer| {
                let (logits, picks) = reader.buffers.router(layer, count);
                let picks = picks.iter().map(|&expert| expert as usize).collect();
                (logits.to_vec(), picks)
            })
            .collect();
        Trace {
            sources: reader.buffers.sources.read()[..sources].to_vec(),
            router,
            normed,
            logits,
        }
    }

    /// Source 0 of this thread's rows: each row's embedding, RMS-normed without a weight.
    fn embed(&self, ctx: &Ctx, reader: &Reader, rows: &Rows) {
        let sum = reader.embedding.get(ctx);
        let input = &reader.buffers.sources;
        let first_row = reader.buffers.source_row(0);
        for index in ctx.split(rows.rows.len(), 1) {
            self.row_embedding(rows, index, sum);
            let at = (first_row + index) * HIDDEN;
            rms_norm(sum, &UNWEIGHTED, NORM_EPS, input.part(at..at + HIDDEN));
        }
        ctx.barrier();
    }

    /// Row `index`'s embedding before the norm, into `sum`.
    fn row_embedding(&self, rows: &Rows, index: usize, sum: &mut [f32]) {
        let position = rows.first + index;
        if let Some((row, embedding)) = rows.speaker
            && row == position
        {
            sum.copy_from_slice(embedding);
            return;
        }
        if let Some((first, buckets)) = rows.conditions
            && let Some(condition) = position
                .checked_sub(first)
                .filter(|&table| table < buckets.len())
        {
            self.conditions[condition]
                .matrix()
                .dequantize_row(buckets[condition], sum);
            return;
        }
        let columns: &[u32; COLUMNS] = &rows.rows[index];
        sum.fill(0.0);
        let mut row = [0.0; HIDDEN];
        let tables = self.audio.iter().chain(std::iter::once(&self.text));
        for (table, &id) in tables.zip(columns) {
            table.matrix().dequantize_row(id as usize, &mut row);
            for (total, value) in sum.iter_mut().zip(&row) {
                *total += value;
            }
        }
    }

    /// `sequence`'s prediction from row `row` of the call, softcapped by this thread's share.
    fn predict(&self, ctx: &Ctx, reader: &Reader, (sequence, row): (&Sequence, usize)) {
        let hidden = &reader.buffers.hybrid.stack.hidden.read()[row * HIDDEN..(row + 1) * HIDDEN];
        let prediction = &sequence.prediction;
        prediction.predict(ctx, hidden, self.stack.norm(), &self.head);
        ctx.barrier();
        let logits = &prediction.logits;
        softcap(logits.part(ctx.split(CODEBOOKS * AUDIO_VOCABULARY, 1)));
        ctx.barrier();
    }
}

/// `SOFTCAP · tanh(x / SOFTCAP)` of each value, in place.
///
/// Never inlined: V8 optimizes a wasm function on a later call, never a loop already running.
#[inline(never)]
fn softcap(values: &mut [f32]) {
    for value in values {
        *value = SOFTCAP * (*value / SOFTCAP).tanh();
    }
}
