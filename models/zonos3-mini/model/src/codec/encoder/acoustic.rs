//! A lane's acoustic latent: its 44.16 kHz samples through DAC's encoder front, tile by tile,
//! each tile's rows patched 23 at a time into the first stage's input; then the stages, each over
//! the whole lane `CHUNK` rows a call, its output patched 2 rows at a time into the next's input.
//!
//! A patch's input row is its rows end to end; the compiler orders each stage's input columns to
//! read them so.

use blocks::dac;
use blocks::transformer::{self, KvCache, Mask, Span};
use bundle::{Error, Load, Scope, Store};
use kernels::conv::{Patches, project_rows};
use team::{Ctx, PerThread, SharedBuf, Team};

use super::super::{Stage, StageWeights};
use super::{LANE_FRAMES, TILES};

/// DAC's front: 64 channels, then blocks at strides 2 and 4.
const FRONT: dac::Shape = dac::Shape {
    channels: 64,
    strides: &[2, 4],
    kernel: 7,
};
/// Front rows a first-stage row reads.
const FRONT_PATCH: usize = 23;
/// The most rows a stage reads a call.
const CHUNK: usize = 512;

const fn stage(input: usize, width: usize, context: usize, output: usize) -> Stage {
    let heads = width / 64;
    Stage {
        input,
        width,
        heads,
        feed_forward: 4 * width,
        context,
        output: Some(output),
    }
}

pub(super) const STAGE_COUNT: usize = 5;
/// The stages from 240 to 15 Hz.
static STAGES: [Stage; STAGE_COUNT] = [
    stage(FRONT_PATCH * 256, 768, 480, 384),
    stage(768, 768, 480, 384),
    stage(768, 768, 480, 384),
    stage(768, 768, 300, 640),
    stage(1280, 1280, 150, 1024),
];
const LAYERS: [usize; STAGE_COUNT] = [12, 12, 12, 12, 32];

/// Rows of stage `index` in a lane.
const fn stage_rows(index: usize) -> usize {
    LANE_FRAMES << (STAGES.len() - 1 - index)
}

pub(super) struct Acoustic {
    front: dac::Encoder,
    stages: Vec<StageWeights>,
}

impl Load for Acoustic {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let stages = STAGES
            .iter()
            .zip(LAYERS)
            .enumerate()
            .map(|(index, shape)| {
                StageWeights::load(store, &format!("{prefix}.stages.{index}"), shape)
            })
            .collect::<Result<_, Error>>()?;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            front: scope.load("front", FRONT)?,
            stages,
        })
    }
}

/// One lane's acoustic activations.
pub(super) struct State {
    front: dac::State,
    /// A stage's input rows, projected to its width.
    projected: SharedBuf,
    /// A stage's output rows.
    output: SharedBuf,
    buffers: Vec<transformer::Buffers>,
    patches: PerThread<Patches>,
}

impl State {
    pub(super) fn new(acoustic: &Acoustic, (tile, threads): (usize, usize)) -> Self {
        let widest = |value: fn(usize, &Stage) -> usize| {
            let values = STAGES
                .iter()
                .enumerate()
                .map(|(index, stage)| value(index, stage));
            values.max().expect("the encoder has stages")
        };
        let projected = widest(|index, stage| stage_rows(index) * stage.width);
        let output = widest(|index, stage| stage_rows(index) * stage.output.unwrap_or(0));
        let buffers = STAGES.iter().zip(LAYERS);
        Self {
            front: dac::State::new(&acoustic.front, tile, threads),
            projected: SharedBuf::new(projected),
            output: SharedBuf::new(output),
            buffers: buffers
                .map(|(stage, layers)| stage.shape(layers).buffers(CHUNK, threads))
                .collect(),
            patches: PerThread::new(threads, Patches::default),
        }
    }

    /// The last stage's output: the lane's latent, `LANE_FRAMES × 1024`.
    pub(super) fn output(&self) -> &[f32] {
        self.output.read()
    }
}

impl Acoustic {
    /// The lane's samples (`TILES` tiles) through the front, into the first stage's input.
    pub(super) fn front(&self, team: &Team, state: &mut State, lane: &[f32]) {
        state.front.reset();
        let state = &*state;
        let tile = lane.len() / TILES;
        let rows = stage_rows(0) / TILES;
        let input = &self.stages[0].input;
        let width = STAGES[0].width;
        team.run(|ctx| {
            for (index, samples) in lane.chunks_exact(tile).enumerate() {
                self.front.forward(ctx, &state.front, samples);
                let first = index * rows;
                let patches = state.patches.get(ctx);
                project_rows(
                    ctx,
                    input,
                    (state.front.output(), rows),
                    patches,
                    |row, col, value| {
                        state.projected.set((first + row) * width + col, value);
                    },
                );
                ctx.barrier();
            }
        });
    }

    /// Stage `index` over the lane, after the stage before it (or `front`).
    pub(super) fn stage(&self, team: &Team, state: &State, index: usize) {
        let (stage, weights) = (&STAGES[index], &self.stages[index]);
        let rows = stage_rows(index);
        let cache = KvCache::new(stage.shape(LAYERS[index]), stage.context + CHUNK);
        team.run(|ctx| {
            if index > 0 {
                project(ctx, state, (&weights.input, stage.width), rows);
            }
            for first in (0..rows).step_by(CHUNK) {
                let span = Span {
                    rows: CHUNK.min(rows - first),
                    first,
                    mask: Mask::Window(stage.context),
                };
                self.chunk(ctx, state, (index, &cache), span);
            }
        });
    }

    /// The stage's rows of `span`: copied into its buffers, through its layers, projected into
    /// the stage's output.
    fn chunk(&self, ctx: &Ctx, state: &State, (index, cache): (usize, &KvCache), span: Span) {
        let (stage, weights) = (&STAGES[index], &self.stages[index]);
        let buffers = &state.buffers[index];
        let width = stage.width;
        let mine = ctx.split(span.rows, 1);
        let source = (span.first + mine.start) * width..(span.first + mine.end) * width;
        buffers
            .hidden
            .part(mine.start * width..mine.end * width)
            .copy_from_slice(&state.projected.read()[source]);
        ctx.barrier();
        weights.body.forward(ctx, cache, buffers, span);
        let output = weights
            .output
            .as_ref()
            .expect("every encoder stage has an output");
        let outputs = output.matrix().rows;
        let patches = state.patches.get(ctx);
        let hidden = (buffers.hidden.read(), span.rows);
        project_rows(ctx, output, hidden, patches, |row, col, value| {
            state.output.set((span.first + row) * outputs + col, value);
        });
        ctx.barrier();
    }
}

/// The stage before's output, read as `rows` rows of `linear`'s width, projected into `width`
/// columns of the stage's input.
fn project(ctx: &Ctx, state: &State, (linear, width): (&kernels::Linear, usize), rows: usize) {
    let patches = state.patches.get(ctx);
    project_rows(
        ctx,
        linear,
        (state.output.read(), rows),
        patches,
        |row, col, value| {
            state.projected.set(row * width + col, value);
        },
    );
    ctx.barrier();
}
