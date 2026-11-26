//! DAC's encoder (descript-audio-codec, causal as S1-DAC builds it), without its last conv: a
//! 7-wide conv from the samples to `channels`, then per stride an encoder block that doubles the
//! channels: three residual units at dilations 1, 3 and 9 (Snake, a 7-wide dilated conv, Snake, a
//! 1-wide conv, plus the unit's input), then Snake and a conv of window `2 · stride` at that
//! stride.
//!
//! Activations are time-major rows of channels, a stream read tile by tile: each conv reads its
//! history (the last rows of its previous input, zeros at the stream's start) before the tile's
//! rows, so tiles give the rows of one whole call. A strided conv reads rows of `stride` time
//! steps. Snake (`x + sin²(α · x) / (α + 1e-9)`, `α` per channel) is swept over a conv's input in
//! a phase of its own. The first conv, from one channel, runs in f32.
//!
//! Tensors under a prefix `p`: `p.first.{weight, bias}` (`[channels, 7]`), and per block `b`
//! `p.blocks.{b}.units.{u}.{snake1, conv1, snake2, conv2}`, `p.blocks.{b}.snake` and
//! `p.blocks.{b}.down` (snakes: `α` per channel; convs: linear layers, oldest tap first).

use bundle::{Error, Load, Scope, Store};
use kernels::conv::{CausalConv1d, DilatedShape, Patches, project_rows};
use kernels::{Linear, Vector};
use team::{Ctx, PerThread, SharedBuf};

const DILATIONS: [usize; 3] = [1, 3, 9];
/// Snake's `α` is offset by this before its reciprocal.
const ALPHA_OFFSET: f32 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Channels of the first conv's output; each block doubles them.
    pub channels: usize,
    /// Each block's stride, in order.
    pub strides: &'static [usize],
    /// Taps of the first conv and of the residual units' wide ones.
    pub kernel: usize,
}

impl Shape {
    /// Channels of the output rows.
    pub fn outputs(&self) -> usize {
        self.channels << self.strides.len()
    }

    /// Samples per output row.
    pub fn hop(&self) -> usize {
        self.strides.iter().product()
    }

    /// The first conv's history: the samples before a tile's first that its first row reads.
    fn first_history(&self) -> usize {
        self.kernel - 1
    }

    /// Each block's input channels and stride.
    fn blocks(&self) -> impl Iterator<Item = (usize, usize)> {
        let channels = (0..).map(|block| self.channels << block);
        channels.zip(self.strides.iter().copied())
    }
}

struct Snake {
    alpha: Vec<f32>,
    /// `1 / (α + 1e-9)`.
    inverse: Vec<f32>,
}

impl Load for Snake {
    type Shape = usize;

    fn load(store: &mut Store, prefix: &str, channels: usize) -> Result<Self, Error> {
        let alpha = Vector::load(store, prefix, channels)?.values().to_vec();
        let inverse = alpha
            .iter()
            .map(|alpha| 1.0 / (alpha + ALPHA_OFFSET))
            .collect();
        Ok(Self { alpha, inverse })
    }
}

impl Snake {
    /// Snake of whole rows, in place. Never inlined: V8 optimizes a wasm function only on a
    /// later call, never a loop already running.
    #[inline(never)]
    fn apply(&self, rows: &mut [f32]) {
        for row in rows.chunks_exact_mut(self.alpha.len()) {
            for ((value, alpha), inverse) in row.iter_mut().zip(&self.alpha).zip(&self.inverse) {
                let sine = (alpha * *value).sin();
                *value += inverse * (sine * sine);
            }
        }
    }
}

struct Unit {
    snake1: Snake,
    conv1: CausalConv1d,
    snake2: Snake,
    conv2: Linear,
}

struct Block {
    units: Vec<Unit>,
    snake: Snake,
    down: CausalConv1d,
    channels: usize,
    stride: usize,
}

pub struct Encoder {
    /// The first conv's taps, `[channels, 7]`, and bias.
    first: Vec<f32>,
    first_bias: Vec<f32>,
    blocks: Vec<Block>,
    shape: Shape,
}

impl Load for Encoder {
    type Shape = Shape;

    fn load(store: &mut Store, prefix: &str, shape: Shape) -> Result<Self, Error> {
        let first_prefix = format!("{prefix}.first");
        let mut scope = Scope::new(store, &first_prefix);
        let first: Vector = scope.load("weight", shape.channels * shape.kernel)?;
        let first_bias: Vector = scope.load("bias", shape.channels)?;
        let mut blocks = Vec::new();
        for (index, (channels, stride)) in shape.blocks().enumerate() {
            blocks.push(Block::load(
                store,
                &format!("{prefix}.blocks.{index}"),
                (channels, stride, shape.kernel),
            )?);
        }
        Ok(Self {
            first: first.values().to_vec(),
            first_bias: first_bias.values().to_vec(),
            blocks,
            shape,
        })
    }
}

impl Load for Block {
    /// Input channels, stride and the residual units' kernel.
    type Shape = (usize, usize, usize);

    fn load(
        store: &mut Store,
        prefix: &str,
        (channels, stride, kernel): (usize, usize, usize),
    ) -> Result<Self, Error> {
        let units = DILATIONS
            .iter()
            .enumerate()
            .map(|(index, &dilation)| {
                let conv1 = DilatedShape {
                    inputs: channels,
                    outputs: channels,
                    window: kernel,
                    dilation,
                };
                Unit::load(store, &format!("{prefix}.units.{index}"), conv1)
            })
            .collect::<Result<_, Error>>()?;
        let mut scope = Scope::new(store, prefix);
        let down = DilatedShape {
            inputs: stride * channels,
            outputs: 2 * channels,
            window: 2,
            dilation: 1,
        };
        Ok(Self {
            units,
            snake: scope.load("snake", channels)?,
            down: scope.load("down", down)?,
            channels,
            stride,
        })
    }
}

impl Load for Unit {
    /// Its wide conv's.
    type Shape = DilatedShape;

    fn load(store: &mut Store, prefix: &str, conv1: DilatedShape) -> Result<Self, Error> {
        let channels = conv1.inputs;
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            snake1: scope.load("snake1", channels)?,
            conv1: scope.load("conv1", conv1)?,
            snake2: scope.load("snake2", channels)?,
            conv2: scope.load("conv2", [channels, channels])?,
        })
    }
}

/// One stream's histories and activations, for tiles of `tile` samples.
pub struct State {
    tile: usize,
    first_history: SharedBuf,
    /// Each conv's history: per block, its units', then its down conv's.
    histories: Vec<SharedBuf>,
    /// A conv's input: its history, then the tile's rows.
    padded: SharedBuf,
    /// A residual unit's inner rows.
    hidden: SharedBuf,
    /// Each block's input rows, then the output rows.
    streams: Vec<SharedBuf>,
    patches: PerThread<Patches>,
}

impl State {
    /// # Panics
    /// When `tile` is not whole output rows.
    pub fn new(encoder: &Encoder, tile: usize, threads: usize) -> Self {
        let shape = encoder.shape;
        assert!(
            tile.is_multiple_of(shape.hop()),
            "a tile is whole output rows"
        );
        let mut histories = Vec::new();
        let (mut padded, mut hidden) = (0, 0);
        let mut streams = vec![SharedBuf::new(tile * shape.channels)];
        let mut rows = tile;
        for block in &encoder.blocks {
            let channels = block.channels;
            for unit in &block.units {
                let history = unit.conv1.history() * channels;
                histories.push(SharedBuf::new(history));
                padded = padded.max(history + rows * channels);
            }
            histories.push(SharedBuf::new(block.stride * channels));
            padded = padded.max((block.stride + rows) * channels);
            hidden = hidden.max(rows * channels);
            rows /= block.stride;
            streams.push(SharedBuf::new(rows * 2 * channels));
        }
        Self {
            tile,
            first_history: SharedBuf::new(shape.first_history()),
            histories,
            padded: SharedBuf::new(padded),
            hidden: SharedBuf::new(hidden),
            streams,
            patches: PerThread::new(threads, Patches::default),
        }
    }

    /// The last call's output rows, `tile / hop` of `outputs()` values each.
    pub fn output(&self) -> &[f32] {
        self.streams.last().expect("a state has its output").read()
    }

    /// Forgets the stream: every history back to zeros.
    pub fn reset(&mut self) {
        self.first_history.get_mut().fill(0.0);
        for history in &mut self.histories {
            history.get_mut().fill(0.0);
        }
    }
}

impl Encoder {
    /// The rows of the next tile of the stream, `state.tile` samples, into `state.output()`;
    /// inside a team run, each phase ending with a barrier.
    ///
    /// # Panics
    /// When `samples` is not one tile.
    pub fn forward(&self, ctx: &Ctx, state: &State, samples: &[f32]) {
        assert_eq!(samples.len(), state.tile, "one tile of samples");
        self.first(ctx, state, samples);
        let mut histories = state.histories.iter();
        let mut rows = state.tile;
        for (index, block) in self.blocks.iter().enumerate() {
            let (input, output) = (&state.streams[index], &state.streams[index + 1]);
            for unit in &block.units {
                let history = histories.next().expect("a history per conv");
                unit.forward(ctx, state, (history, input), rows);
            }
            let history = histories.next().expect("a history per conv");
            block.down(ctx, state, (history, input, output), rows);
            rows /= block.stride;
        }
    }

    /// The first conv of the tile's samples, by rows, then its history kept.
    fn first(&self, ctx: &Ctx, state: &State, samples: &[f32]) {
        let channels = self.shape.channels;
        let history = state.first_history.read();
        let kept = self.shape.first_history();
        let sample = |at: usize| match at.checked_sub(kept) {
            Some(at) => samples[at],
            None => history[at],
        };
        let rows = ctx.split(samples.len(), 1);
        let out = state.streams[0].part(rows.start * channels..rows.end * channels);
        for (row, values) in rows.zip(out.chunks_exact_mut(channels)) {
            let taps = self.first.chunks_exact(self.shape.kernel);
            for ((value, taps), bias) in values.iter_mut().zip(taps).zip(&self.first_bias) {
                let products = taps
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| weight * sample(row + tap));
                *value = bias + products.sum::<f32>();
            }
        }
        ctx.barrier();
        if ctx.is_first() {
            let last = &samples[samples.len() - kept..];
            state.first_history.part(0..kept).copy_from_slice(last);
        }
        ctx.barrier();
    }
}

impl Unit {
    /// One residual unit over `rows` rows of `stream`, which it adds its result to.
    fn forward(
        &self,
        ctx: &Ctx,
        state: &State,
        (history, stream): (&SharedBuf, &SharedBuf),
        rows: usize,
    ) {
        let channels = self.snake1.alpha.len();
        let kept = self.conv1.history();
        swept(
            ctx,
            (&self.snake1, channels),
            (history, stream, rows),
            &state.padded,
        );
        let hidden = &state.hidden;
        self.conv1.forward(
            ctx,
            (state.padded.read(), rows),
            state.patches.get(ctx),
            |row, col, value| {
                hidden.set(row * channels + col, value);
            },
        );
        ctx.barrier();
        keep(
            ctx,
            &state.padded,
            (history, rows * channels, kept * channels),
        );
        let mine = ctx.split(rows, 1);
        self.snake2
            .apply(hidden.part(mine.start * channels..mine.end * channels));
        ctx.barrier();
        project_rows(
            ctx,
            &self.conv2,
            (hidden.read(), rows),
            state.patches.get(ctx),
            |row, col, value| {
                let at = row * channels + col;
                stream.set(at, stream.get(at) + value);
            },
        );
        ctx.barrier();
    }
}

impl Block {
    /// Snake of `rows` rows of `input`, then the strided conv into `output`.
    fn down(
        &self,
        ctx: &Ctx,
        state: &State,
        (history, input, output): (&SharedBuf, &SharedBuf, &SharedBuf),
        rows: usize,
    ) {
        let channels = self.channels;
        swept(
            ctx,
            (&self.snake, channels),
            (history, input, rows),
            &state.padded,
        );
        let outputs = 2 * channels;
        let steps = rows / self.stride;
        self.down.forward(
            ctx,
            (state.padded.read(), steps),
            state.patches.get(ctx),
            |row, col, value| {
                output.set(row * outputs + col, value);
            },
        );
        ctx.barrier();
        let kept = self.stride * channels;
        keep(ctx, &state.padded, (history, rows * channels, kept));
        ctx.barrier();
    }
}

/// A conv's input into `padded`: its history, then Snake of `rows` rows of `input`. Ends with a
/// barrier.
fn swept(
    ctx: &Ctx,
    (snake, channels): (&Snake, usize),
    (history, input, rows): (&SharedBuf, &SharedBuf, usize),
    padded: &SharedBuf,
) {
    let kept = history.read().len();
    let share = ctx.split(kept, 1);
    padded
        .part(share.clone())
        .copy_from_slice(&history.read()[share]);
    let mine = ctx.split(rows, 1);
    let values = mine.start * channels..mine.end * channels;
    let target = padded.part(kept + values.start..kept + values.end);
    target.copy_from_slice(&input.read()[values]);
    snake.apply(target);
    ctx.barrier();
}

/// The last `kept` values of `padded`'s first `kept + values` into `history`, by this thread's
/// share.
fn keep(ctx: &Ctx, padded: &SharedBuf, (history, values, kept): (&SharedBuf, usize, usize)) {
    let share = ctx.split(kept, 1);
    let source = &padded.read()[values + share.start..values + share.end];
    history.part(share).copy_from_slice(source);
}
