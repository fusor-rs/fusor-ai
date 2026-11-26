//! The dual codec's decoder (ZAC 1, `zonos3.codec.istft_head_a_20261002.ISTFTCodec`): a frame's
//! codes become a latent (`latent`), the latent goes up through five causal transformer stages
//! from 15 to 240 Hz, each patch between them doubling the rows, and the multi-resolution iSTFT
//! head (`head`) turns each 240 Hz row into 184 samples at 44.16 kHz, resampled to 44.1 kHz.
//!
//! Tensors under `codec`: the quantizer's and semantic head's (`latent`), `codec.stages.{s}.input`,
//! each stage's Kyutai layers (`codec.stages.{s}.layers.{i}…`, `blocks::transformer`) and, but the
//! last's, `codec.stages.{s}.output` (its rows in the order the patch reads them), and the head's
//! (`head`). The bundle's `DECODER_PART` names the decoder it holds.
//!
//! `Stream::decode` reads consecutive frames of one stream from its first: the ConvNeXt blocks
//! keep their last inputs, the stages their windows' keys and values, the head its overlap-adds,
//! mixer and resampler, so frames decoded in any number of calls give the samples of one call.

pub mod encoder;
mod head;
mod latent;

use blocks::convnext;
use blocks::rotary::Rotation;
use blocks::transformer::{self, Architecture, KvCache, Mask, Span, Transformer};
use bundle::{Error, Load, Scope, Store};
use kernels::Linear;
use kernels::conv::{Patches, project_rows};
use team::{Ctx, PerThread, SharedBuf, Team};

use crate::model::Frame;

pub const CODEC: &str = "codec";
/// The bundle part naming its decoder.
pub const DECODER_PART: &str = "decoder.txt";
pub const RESIDUAL_CODEBOOKS: usize = crate::model::CODEBOOKS - 1;
pub const SEMANTIC_BLOCKS: usize = 4;
pub const HEAD_BLOCKS: usize = 8;
/// The head's iSTFT branches.
pub const BRANCHES: usize = 2;
/// Rows a patch makes of each.
pub const PATCH: usize = 2;
/// The width of the latent the first stage reads.
const LATENT: usize = 1024;
const STAGE_NORM_EPS: f32 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;
/// The most frames a call decodes.
pub const MAX_CHUNK: usize = 32;

/// A decoder stage: a causal transformer of `heads` heads, each row seeing the last `context`
/// rows, between an input and an output projection (none in the last stage).
pub struct Stage {
    pub input: usize,
    pub width: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub context: usize,
    pub output: Option<usize>,
}

pub const STAGES: [Stage; 5] = [
    Stage {
        input: LATENT,
        width: 1280,
        heads: 20,
        feed_forward: 5120,
        context: 150,
        output: Some(1280),
    },
    Stage {
        input: 640,
        width: 768,
        heads: 12,
        feed_forward: 3072,
        context: 300,
        output: Some(768),
    },
    Stage {
        input: 384,
        width: 768,
        heads: 12,
        feed_forward: 3072,
        context: 480,
        output: Some(768),
    },
    Stage {
        input: 384,
        width: 768,
        heads: 12,
        feed_forward: 3072,
        context: 480,
        output: Some(768),
    },
    Stage {
        input: 384,
        width: 768,
        heads: 12,
        feed_forward: 3072,
        context: 480,
        output: None,
    },
];

/// The decoders the checkpoint ships: the same codec, stages and head, of different depths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decoder {
    /// `keep2_plain`, the reference's default: two layers per stage.
    Keep2,
    /// `full_mr`: every layer.
    Full,
}

impl Decoder {
    pub const ALL: [Decoder; 2] = [Decoder::Keep2, Decoder::Full];

    pub fn name(self) -> &'static str {
        match self {
            Decoder::Keep2 => "keep2_plain",
            Decoder::Full => "full_mr",
        }
    }

    /// Its checkpoint in the repository.
    pub fn checkpoint(self) -> &'static str {
        match self {
            Decoder::Keep2 => "autoencoder/heads/keep2_plain/step_0050000.pt",
            Decoder::Full => "autoencoder/heads/full_mr/step_0050000.pt",
        }
    }

    /// Layers of each stage.
    pub fn layers(self) -> [usize; STAGES.len()] {
        match self {
            Decoder::Keep2 => [2; STAGES.len()],
            Decoder::Full => [32, 12, 12, 12, 12],
        }
    }

    /// # Errors
    /// When `name` is no decoder's.
    pub fn parse(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|decoder| decoder.name() == name)
            .ok_or_else(|| Error::Request(format!("no decoder {name:?}")))
    }

    fn stage(self, index: usize) -> transformer::Shape {
        STAGES[index].shape(self.layers()[index])
    }
}

impl Stage {
    /// Its transformer of `layers` layers.
    fn shape(&self, layers: usize) -> transformer::Shape {
        transformer::Shape {
            architecture: Architecture::Kyutai,
            hidden: self.width,
            layers,
            heads: self.heads,
            kv_heads: self.heads,
            head_dim: self.width / self.heads,
            feed_forward: self.feed_forward,
            rope_base: ROPE_BASE,
            rotation: Rotation::Sequence,
            norm_eps: STAGE_NORM_EPS,
        }
    }
}

/// Rows of stage `index` per frame.
const fn rows_per_frame(index: usize) -> usize {
    PATCH.pow(index as u32)
}

struct StageWeights {
    input: Linear,
    body: Transformer,
    output: Option<Linear>,
}

impl Load for StageWeights {
    type Shape = (&'static Stage, usize);

    /// `prefix.input`, the transformer of `layers` layers, and `prefix.output` where the stage
    /// has one.
    fn load(
        store: &mut Store,
        prefix: &str,
        (stage, layers): (&'static Stage, usize),
    ) -> Result<Self, Error> {
        let body = Transformer::load(store, prefix, stage.shape(layers))?;
        let mut scope = Scope::new(store, prefix);
        let output = match stage.output {
            Some(outputs) => Some(scope.load("output", [outputs, stage.width])?),
            None => None,
        };
        Ok(Self {
            input: scope.load("input", [stage.width, stage.input])?,
            body,
            output,
        })
    }
}

pub struct Codec {
    decoder: Decoder,
    latent: latent::Latent,
    stages: Vec<StageWeights>,
    head: head::Head,
}

impl Load for Codec {
    type Shape = Decoder;

    fn load(store: &mut Store, prefix: &str, decoder: Decoder) -> Result<Self, Error> {
        let latent = latent::Latent::load(store, prefix, ())?;
        let stages = STAGES
            .iter()
            .zip(decoder.layers())
            .enumerate()
            .map(|(index, shape)| {
                StageWeights::load(store, &format!("{prefix}.stages.{index}"), shape)
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            decoder,
            latent,
            stages,
            head: head::Head::load(store, &format!("{prefix}.head"), ())?,
        })
    }
}

impl Codec {
    /// The decoder the bundle holds, named by its `DECODER_PART`.
    ///
    /// # Errors
    /// When the bundle has no decoder, or the part names none.
    pub fn take(store: &mut Store) -> Result<Self, Error> {
        let name = store.take_blob(DECODER_PART)?;
        let name = String::from_utf8_lossy(&name).into_owned();
        Self::load(store, CODEC, Decoder::parse(&name)?)
    }

    pub fn decoder(&self) -> Decoder {
        self.decoder
    }

    /// A stream of calls of up to `MAX_CHUNK` frames.
    pub fn stream(&self, threads: usize) -> Stream {
        let stages = (0..STAGES.len())
            .map(|index| {
                let shape = self.decoder.stage(index);
                let rows = MAX_CHUNK * rows_per_frame(index);
                StageStream {
                    cache: KvCache::new(shape, STAGES[index].context + rows),
                    buffers: shape.buffers(rows, threads),
                    input: SharedBuf::new(rows * STAGES[index].input),
                }
            })
            .collect();
        Stream {
            latent: self.latent.stream(threads),
            stages,
            head: self.head.stream(threads),
            patches: PerThread::new(threads, Patches::default),
            frames: 0,
        }
    }

    /// Appends the 44.1 kHz samples `frames` make final to `out`, after the frames the stream
    /// decoded before. A residual code of `CODES` or more is missing, its codebook left out of
    /// the frame (the codec trained with codebooks dropped).
    ///
    /// # Panics
    /// When `frames` are more than `MAX_CHUNK`.
    pub fn decode(&self, team: &Team, stream: &mut Stream, frames: &[Frame], out: &mut Vec<f32>) {
        assert!(frames.len() <= MAX_CHUNK, "at most MAX_CHUNK frames a call");
        let first = stream.frames;
        let stream_ref = &*stream;
        let last = STAGES.len() - 1;
        team.run(|ctx| {
            let patches = stream_ref.patches.get(ctx);
            let input = &stream_ref.stages[0].input;
            self.latent
                .forward((ctx, patches), &stream_ref.latent, frames, input);
            for index in 0..self.stages.len() {
                self.stage((ctx, patches), stream_ref, index, (first, frames.len()));
            }
            let output = &stream_ref.stages[last].buffers.hidden;
            let rows = frames.len() * rows_per_frame(last);
            self.head
                .forward((ctx, patches), &stream_ref.head, (output, rows));
        });
        stream.frames += frames.len();
        self.head
            .emit(&mut stream.head, frames.len() * rows_per_frame(last), out);
    }

    /// The end of the stream: appends the rest of its samples.
    pub fn finish(&self, stream: &mut Stream, out: &mut Vec<f32>) {
        self.head.finish(&mut stream.head, out);
    }

    /// Stage `index` over the call's rows: its input projected, its layers, its output projected
    /// into the next stage's input (whose rows its patch makes of each of this stage's).
    fn stage(
        &self,
        (ctx, patches): (&Ctx, &mut Patches),
        stream: &Stream,
        index: usize,
        (first, frames): (usize, usize),
    ) {
        let weights = &self.stages[index];
        let stage = &stream.stages[index];
        let (width, per_frame) = (STAGES[index].width, rows_per_frame(index));
        let rows = frames * per_frame;
        let hidden = &stage.buffers.hidden;
        project_rows(
            ctx,
            &weights.input,
            (stage.input.read(), rows),
            patches,
            |row, col, value| {
                hidden.set(row * width + col, value);
            },
        );
        ctx.barrier();
        let span = Span {
            rows,
            first: first * per_frame,
            mask: Mask::Window(STAGES[index].context),
        };
        weights
            .body
            .forward(ctx, &stage.cache, &stage.buffers, span);
        if let Some(output) = &weights.output {
            let next = &stream.stages[index + 1].input;
            let outputs = output.matrix().rows;
            project_rows(
                ctx,
                output,
                (hidden.read(), rows),
                patches,
                |row, col, value| {
                    next.set(row * outputs + col, value);
                },
            );
            ctx.barrier();
        }
    }
}

struct StageStream {
    cache: KvCache,
    buffers: transformer::Buffers,
    /// The stage's input rows.
    input: SharedBuf,
}

/// One utterance's decoding state.
pub struct Stream {
    latent: latent::Stream,
    stages: Vec<StageStream>,
    head: head::Stream,
    patches: PerThread<Patches>,
    frames: usize,
}

impl Stream {
    /// Frames decoded so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The last call's `frames` frames' stages appended to `trace` (a check against the
    /// reference): the latent and every stage's output but the last's, whose rows the head's
    /// blocks overwrite (the head's spectra stand for it).
    pub fn trace(&self, frames: usize, trace: &mut Trace) {
        let rows = |index: usize| frames * rows_per_frame(index);
        let input = |index: usize| {
            let width = STAGES[index].input;
            &self.stages[index].input.read()[..rows(index) * width]
        };
        trace.latent.extend_from_slice(input(0));
        trace.stages.resize(STAGES.len() - 1, Vec::new());
        for (index, stage) in trace.stages.iter_mut().enumerate() {
            stage.extend_from_slice(input(index + 1));
        }
        self.head.trace(rows(STAGES.len() - 1), &mut trace.spectra);
    }
}

/// A decode's stages, as `Stream::trace` gathers them: the latent (`frames × 1024`), each
/// stage's output but the last's in the rows its patch makes (the next stage's input), and each
/// head branch's log-magnitudes and phases.
#[derive(Default)]
pub struct Trace {
    pub latent: Vec<f32>,
    pub stages: Vec<Vec<f32>>,
    pub spectra: [Vec<f32>; BRANCHES],
}

/// Blocks run in turn over a call's rows, `input` and `other` taking turns as each one's input
/// and target; the last block's output ends in `input` or `other` as the count of blocks says.
struct Chain {
    blocks: Vec<convnext::ConvNext>,
    shape: convnext::Shape,
}

struct ChainStream {
    /// Each block's last `kernel − 1` input rows.
    kept: Vec<SharedBuf>,
    buffers: convnext::Buffers,
    other: SharedBuf,
}

impl Chain {
    fn load(
        store: &mut Store,
        prefix: &str,
        (count, shape): (usize, convnext::Shape),
    ) -> Result<Self, Error> {
        let blocks = bundle::load_each(store, prefix, count, |store, name| {
            convnext::ConvNext::load(store, name, shape)
        })?;
        Ok(Self { blocks, shape })
    }

    fn stream(&self, rows: usize, threads: usize) -> ChainStream {
        let kept = (self.shape.kernel - 1) * self.shape.channels;
        ChainStream {
            kept: (0..self.blocks.len())
                .map(|_| SharedBuf::new(kept))
                .collect(),
            buffers: convnext::Buffers::new(&self.shape, rows, threads),
            other: SharedBuf::new(rows * self.shape.channels),
        }
    }

    /// The blocks over `rows` rows of `input`; returns the buffer holding their output.
    fn forward<'stream>(
        &self,
        ctx: &Ctx,
        stream: &'stream ChainStream,
        (input, rows): (&'stream SharedBuf, usize),
    ) -> &'stream SharedBuf {
        let (mut source, mut target) = (input, &stream.other);
        for (block, kept) in self.blocks.iter().zip(&stream.kept) {
            let call = convnext::Call {
                history: kept,
                input: source,
                target,
                rows,
            };
            block.forward(ctx, &stream.buffers, &call);
            ctx.barrier();
            self.keep(ctx, kept, (source, rows));
            ctx.barrier();
            (source, target) = (target, source);
        }
        source
    }

    /// The block's last `kernel − 1` inputs after a call of `rows` rows of `input`, by this
    /// thread's channels.
    fn keep(&self, ctx: &Ctx, kept: &SharedBuf, (input, rows): (&SharedBuf, usize)) {
        let (channels, history) = (self.shape.channels, self.shape.kernel - 1);
        let input = input.read();
        for channel in ctx.split(channels, 1) {
            for slot in 0..history {
                let value = match (slot + rows).checked_sub(history) {
                    Some(row) => input[row * channels + channel],
                    None => kept.get((slot + rows) * channels + channel),
                };
                kept.set(slot * channels + channel, value);
            }
        }
    }
}
