//! A MECT block (`MECT_block`): residual blocks of grouped 3×3 convolutions over the image of
//! mels by frames (the first strided by mels or by frames), a reduction to `inputs · stride`
//! channels, then over each frame of the reduced image (`channels · mels` = 2,560 values) a
//! projection to 64 with a LayerNorm, a depthwise positional convolution of 113 frames, one
//! post-norm transformer layer (4 heads; a soft mixture of 4 experts) and a projection back;
//! that plus the reduced frame, repeated to the input's frames, plus the block's input.
//!
//! A residual block (`BasicResBlock`): `relu(pw1(conv1(x)))`, then `relu(pw2(conv2(·)))` plus
//! the shortcut (a 1×1 convolution where the shape changes, else the input); conv1 takes each
//! input channel to `e` outputs, conv2 each group of `e` channels to `e`, as `e` depthwise passes
//! over the group's `j`-th channels summed; BatchNorms are folded into the pointwise
//! convolutions by the compiler. A stride is applied by keeping the outputs it keeps.
//!
//! Tensors under a block's prefix `p`: `p.residuals.{r}.{conv1, pw1, conv2.{j}, pw2, shortcut}`,
//! `p.reduce`, `p.project`, `p.project_norm`, `p.position`, `p.position_out`, `p.qkv`, `p.out`,
//! `p.norm1`, `p.gate`, `p.experts`, `p.ffn_out`, `p.norm2`, `p.expand`.
//!
//! A frame's features are flat, mel after mel, each mel's channels together; the convolutions
//! read images pixel after pixel (each mel's frames in turn), each pixel's channels together.

use blocks::norm::LayerNorm;
use bundle::{Error, Load, Scope, Store, load_each};
use kernels::conv::{Depthwise2d, DepthwiseShape, Grid, Patches, project_rows};
use kernels::ops::{attend, gelu_erf, gelu_tanh_sweep, softmax};
use kernels::{Input, Linear};
use team::{Ctx, PerThread, SharedBuf};

use super::{BlockShape, FEATURES};

const HIDDEN: usize = 64;
const HEADS: usize = 4;
const HEAD_DIM: usize = HIDDEN / HEADS;
const EXPERTS: usize = 4;
const POSITION_TAPS: usize = 113;
const NORM_EPS: f32 = 1e-6;
/// The widest image a residual block writes, per frame: 80 mels of 128 channels.
const IMAGE: usize = 80 * 128;
const KERNEL: [usize; 2] = [3, 3];

struct Residual {
    conv1: Depthwise2d,
    pw1: Linear,
    /// One pass per channel of a group.
    conv2: Vec<Depthwise2d>,
    pw2: Linear,
    shortcut: Option<Linear>,
    stride: [usize; 2],
}

pub(super) struct Block {
    shape: BlockShape,
    residuals: Vec<Residual>,
    reduce: Option<Linear>,
    project: Linear,
    project_norm: LayerNorm,
    position: Depthwise2d,
    position_out: Linear,
    qkv: Linear,
    out: Linear,
    norm1: LayerNorm,
    gate: Linear,
    experts: Linear,
    ffn_out: Linear,
    norm2: LayerNorm,
    expand: Linear,
}

/// The activations of a clip of `frames` frames, every block's in turn.
pub(super) struct Images {
    /// The block's input, then its output: `frames × FEATURES`.
    pub(super) flat: SharedBuf,
    /// The residual blocks' images, `frames × IMAGE` each, taken in turn.
    pub(super) images: [SharedBuf; 4],
    /// The reduced frames, `frames × FEATURES`.
    reduced: SharedBuf,
    /// The transformer's rows: `frames × 64` each, and `frames × 192`.
    rows: [SharedBuf; 3],
    qkv: SharedBuf,
    pub(super) patches: PerThread<Patches>,
    scratch: PerThread<Scratch>,
}

#[derive(Default)]
struct Scratch {
    pixel: Vec<f32>,
    experts: Vec<f32>,
    scores: Vec<f32>,
}

impl Images {
    pub(super) fn new(frames: usize, threads: usize) -> Self {
        let buffer = |width: usize| SharedBuf::new(frames * width);
        Self {
            flat: buffer(FEATURES),
            images: std::array::from_fn(|_| buffer(IMAGE)),
            reduced: buffer(FEATURES),
            rows: std::array::from_fn(|_| buffer(HIDDEN)),
            qkv: buffer(3 * HIDDEN),
            patches: PerThread::new(threads, Patches::default),
            scratch: PerThread::new(threads, Scratch::default),
        }
    }
}

impl Load for Block {
    type Shape = BlockShape;

    fn load(store: &mut Store, prefix: &str, shape: BlockShape) -> Result<Self, Error> {
        let BlockShape {
            inputs,
            channels,
            residuals,
            stride,
            ..
        } = shape;
        let mut first = true;
        let residuals = load_each(
            store,
            &format!("{prefix}.residuals"),
            residuals,
            |store, name| {
                let (from, step) = if first {
                    (inputs, stride)
                } else {
                    (channels, [1, 1])
                };
                first = false;
                Residual::load(store, name, (from, channels, step))
            },
        )?;
        let mut scope = Scope::new(store, prefix);
        let reduce = if shape.reduced {
            Some(scope.load("reduce", [inputs * stride[0], channels])?)
        } else {
            None
        };
        let position = DepthwiseShape {
            channels: HIDDEN,
            window: [1, POSITION_TAPS],
            stride: 1,
        };
        Ok(Self {
            shape,
            residuals,
            reduce,
            project: scope.load("project", [HIDDEN, FEATURES])?,
            project_norm: scope.load("project_norm", HIDDEN)?,
            position: scope.load("position", position)?,
            position_out: scope.load("position_out", [HIDDEN, HIDDEN])?,
            qkv: scope.load("qkv", [3 * HIDDEN, HIDDEN])?,
            out: scope.load("out", [HIDDEN, HIDDEN])?,
            norm1: scope.load("norm1", HIDDEN)?,
            gate: scope.load("gate", [EXPERTS, HIDDEN])?,
            experts: scope.load("experts", [EXPERTS * HIDDEN, HIDDEN])?,
            ffn_out: scope.load("ffn_out", [HIDDEN, HIDDEN])?,
            norm2: scope.load("norm2", HIDDEN)?,
            expand: scope.load("expand", [FEATURES, HIDDEN])?,
        })
    }
}

impl Residual {
    fn load(
        store: &mut Store,
        prefix: &str,
        (inputs, outputs, stride): (usize, usize, [usize; 2]),
    ) -> Result<Self, Error> {
        let depthwise = DepthwiseShape {
            channels: outputs,
            window: KERNEL,
            stride: 1,
        };
        let conv2 = load_each(
            store,
            &format!("{prefix}.conv2"),
            outputs / inputs,
            |store, name| Depthwise2d::load(store, name, depthwise),
        )?;
        let mut scope = Scope::new(store, prefix);
        let shortcut = if inputs != outputs || stride != [1, 1] {
            Some(scope.load("shortcut", [outputs, inputs])?)
        } else {
            None
        };
        Ok(Self {
            conv1: scope.load("conv1", depthwise)?,
            pw1: scope.load("pw1", [outputs, outputs])?,
            conv2,
            pw2: scope.load("pw2", [outputs, outputs])?,
            shortcut,
            stride,
        })
    }
}

/// An image: which of `Images::images` holds it, its mels, frames and channels.
#[derive(Clone, Copy)]
struct Image {
    buffer: usize,
    mels: usize,
    frames: usize,
    channels: usize,
}

impl Image {
    fn grid(&self) -> Grid {
        Grid {
            images: 1,
            height: self.mels,
            width: self.frames,
        }
    }

    fn pixels(&self) -> usize {
        self.mels * self.frames
    }
}

impl Block {
    /// The block over `images.flat` (`frames` frames), its output into `images.flat`; every
    /// phase ends with a barrier.
    pub(super) fn forward(&self, ctx: &Ctx, images: &Images, frames: usize) {
        let BlockShape { inputs, mels, .. } = self.shape;
        let mut image = Image {
            buffer: 0,
            mels,
            frames,
            channels: inputs,
        };
        let flat = images.flat.read();
        let target = &images.images[0];
        for pixel in ctx.split(image.pixels(), 1) {
            let at = pixel % frames * FEATURES + pixel / frames * inputs;
            target
                .part(pixel * inputs..(pixel + 1) * inputs)
                .copy_from_slice(&flat[at..at + inputs]);
        }
        ctx.barrier();
        for residual in &self.residuals {
            image = residual.forward(ctx, images, image);
        }
        let reduced_frames = self.reduce_frames(ctx, images, image);
        self.transform(ctx, images, reduced_frames);
        self.combine(ctx, images, frames);
    }

    /// `images.reduced`: each pixel of `image` reduced to `FEATURES / mels` channels, as frames;
    /// returns their count.
    fn reduce_frames(&self, ctx: &Ctx, images: &Images, image: Image) -> usize {
        let channels = FEATURES / image.mels;
        let (reduced, frames) = (&images.reduced, image.frames);
        let place = move |pixel: usize, channel: usize| {
            pixel % frames * FEATURES + pixel / frames * channels + channel
        };
        let values = images.images[image.buffer].read();
        match &self.reduce {
            Some(reduce) => {
                let patches = images.patches.get(ctx);
                project_rows(
                    ctx,
                    reduce,
                    (values, image.pixels()),
                    patches,
                    |pixel, channel, value| {
                        reduced.set(place(pixel, channel), value);
                    },
                );
            }
            None => {
                for pixel in ctx.split(image.pixels(), 1) {
                    for channel in 0..channels {
                        reduced.set(place(pixel, channel), values[pixel * channels + channel]);
                    }
                }
            }
        }
        ctx.barrier();
        frames
    }

    /// The transformer part over `frames` reduced frames: its expansion added to
    /// `images.reduced`.
    fn transform(&self, ctx: &Ctx, images: &Images, frames: usize) {
        let [hidden, position, attended] = &images.rows;
        let patches = images.patches.get(ctx);
        let reduced = (images.reduced.read(), frames);
        project_rows(ctx, &self.project, reduced, patches, set(hidden, HIDDEN));
        ctx.barrier();
        normalize(ctx, (hidden, frames), &self.project_norm);
        self.positions(ctx, images, (hidden, position), frames);
        project_rows(
            ctx,
            &self.position_out,
            (position.read(), frames),
            patches,
            add(hidden, HIDDEN),
        );
        ctx.barrier();
        project_rows(
            ctx,
            &self.qkv,
            (hidden.read(), frames),
            patches,
            set(&images.qkv, 3 * HIDDEN),
        );
        ctx.barrier();
        self.attend(ctx, images, attended, frames);
        project_rows(
            ctx,
            &self.out,
            (attended.read(), frames),
            patches,
            add(hidden, HIDDEN),
        );
        ctx.barrier();
        normalize(ctx, (hidden, frames), &self.norm1);
        self.mix_experts(ctx, images, (hidden, attended), frames);
        project_rows(
            ctx,
            &self.ffn_out,
            (attended.read(), frames),
            patches,
            add(hidden, HIDDEN),
        );
        ctx.barrier();
        normalize(ctx, (hidden, frames), &self.norm2);
        let expanded = add(&images.reduced, FEATURES);
        project_rows(
            ctx,
            &self.expand,
            (hidden.read(), frames),
            patches,
            expanded,
        );
        ctx.barrier();
    }

    /// `position`: the GELU of the depthwise positional convolution of `hidden` over the frames.
    fn positions(
        &self,
        ctx: &Ctx,
        images: &Images,
        (hidden, position): (&SharedBuf, &SharedBuf),
        frames: usize,
    ) {
        let grid = Grid {
            images: 1,
            height: 1,
            width: frames,
        };
        let pixel = &mut images.scratch.get(ctx).pixel;
        self.position
            .forward(ctx, (hidden.read(), grid), pixel, |frame, values| {
                for (channel, value) in values.iter().enumerate() {
                    position.set(frame * HIDDEN + channel, gelu_erf(*value));
                }
            });
        ctx.barrier();
    }

    /// `out`: every frame's attention over all frames, of the queries, keys and values in
    /// `images.qkv`, by this thread's (head, frame) pairs, in f32: the int8 products of
    /// `blocks::attention` move the embedding 5e-4 (relative) from the reference's.
    fn attend(&self, ctx: &Ctx, images: &Images, out: &SharedBuf, frames: usize) {
        let (qkv, scores) = (images.qkv.read(), &mut images.scratch.get(ctx).scores);
        for unit in ctx.split(HEADS * frames, 1) {
            let pair = (unit / frames, unit % frames);
            attend_unit((qkv, frames), pair, scores, out);
        }
        ctx.barrier();
    }

    /// `out`: the soft mixture of experts of each of this thread's rows of `input`: every
    /// expert's tanh-GELU output weighed by the softmax of the gate's logits and summed, then a
    /// tanh-GELU again (the feed-forward's own).
    fn mix_experts(
        &self,
        ctx: &Ctx,
        images: &Images,
        (input, out): (&SharedBuf, &SharedBuf),
        frames: usize,
    ) {
        let experts = &mut images.scratch.get(ctx).experts;
        experts.resize(EXPERTS * HIDDEN, 0.0);
        let mut gates = [0.0; EXPERTS];
        for row in ctx.split(frames, 1) {
            let x = Input::F32(&input.read()[row * HIDDEN..(row + 1) * HIDDEN]);
            self.gate
                .project(&x, 0..EXPERTS, |_, expert, logit| gates[expert] = logit);
            softmax(&mut gates);
            self.experts
                .project(&x, 0..EXPERTS * HIDDEN, |_, column, value| {
                    experts[column] = value
                });
            gelu_tanh_sweep(experts);
            let mixed = out.part(row * HIDDEN..(row + 1) * HIDDEN);
            mixed.fill(0.0);
            for (expert, weight) in experts.as_chunks::<HIDDEN>().0.iter().zip(gates) {
                for (sum, value) in mixed.iter_mut().zip(expert) {
                    *sum += value * weight;
                }
            }
            gelu_tanh_sweep(mixed);
        }
        ctx.barrier();
    }

    /// `images.flat` (the block's input) plus `images.reduced` repeated to `frames` frames.
    fn combine(&self, ctx: &Ctx, images: &Images, frames: usize) {
        let repeat = self.shape.stride[1];
        let reduced = images.reduced.read();
        for frame in ctx.split(frames, 1) {
            let source = &reduced[frame / repeat * FEATURES..(frame / repeat + 1) * FEATURES];
            let flat = images.flat.part(frame * FEATURES..(frame + 1) * FEATURES);
            for (value, added) in flat.iter_mut().zip(source) {
                *value += added;
            }
        }
        ctx.barrier();
    }
}

/// Head `head` of frame `frame`'s attention over the `frames` frames of `qkv`, into `out`. Never
/// inlined: V8 optimizes a wasm function only on a later call, never a loop already running.
#[inline(never)]
fn attend_unit(
    (qkv, frames): (&[f32], usize),
    (head, frame): (usize, usize),
    scores: &mut Vec<f32>,
    out: &SharedBuf,
) {
    let head_of = |frame: usize, part: usize| {
        let at = frame * 3 * HIDDEN + part * HIDDEN + head * HEAD_DIM;
        &qkv[at..at + HEAD_DIM]
    };
    let key_value = |key| (head_of(key, 1), head_of(key, 2));
    let at = frame * HIDDEN + head * HEAD_DIM;
    attend(
        head_of(frame, 0),
        frames,
        key_value,
        scores,
        out.part(at..at + HEAD_DIM),
    );
}

/// Each of `frames` rows of `buffer` LayerNormed by `norm`, in place, by this thread's rows.
fn normalize(ctx: &Ctx, (buffer, frames): (&SharedBuf, usize), norm: &LayerNorm) {
    let mut copy = [0.0; HIDDEN];
    for frame in ctx.split(frames, 1) {
        let values = buffer.part(frame * HIDDEN..(frame + 1) * HIDDEN);
        copy.copy_from_slice(values);
        norm.apply(&copy, NORM_EPS, values);
    }
    ctx.barrier();
}

impl Residual {
    /// The residual block over `input`; returns its output's image, in the next of
    /// `images.images` (the two after it its scratch).
    fn forward(&self, ctx: &Ctx, images: &Images, input: Image) -> Image {
        let next = |offset: usize| (input.buffer + offset) % images.images.len();
        let (out_index, first, second) = (next(1), next(2), next(3));
        let buffer = |index: usize| &images.images[index];
        let outputs = self.pw1.matrix().rows;
        let [mel_stride, frame_stride] = self.stride;
        let output = Image {
            buffer: out_index,
            mels: input.mels.div_ceil(mel_stride),
            frames: input.frames.div_ceil(frame_stride),
            channels: outputs,
        };
        let expanded = spread(
            ctx,
            (buffer(input.buffer), input),
            (buffer(out_index), outputs),
            |channel| channel / (outputs / input.channels),
        );
        convolve(
            ctx,
            images,
            (&self.conv1, expanded, input.grid()),
            (buffer(first), output, Write::Set),
            self.stride,
        );
        let patches = images.patches.get(ctx);
        project_rows(
            ctx,
            &self.pw1,
            (buffer(first).read(), output.pixels()),
            patches,
            relu(buffer(second), outputs),
        );
        ctx.barrier();
        self.group_conv(ctx, images, output, (second, out_index, first));
        project_rows(
            ctx,
            &self.pw2,
            (buffer(first).read(), output.pixels()),
            patches,
            relu(buffer(out_index), outputs),
        );
        ctx.barrier();
        self.add_shortcut(ctx, images, (input, output), buffer(second));
        output
    }

    /// conv2: each output channel's group's `j`-th channels (of `image` in `source`, gathered
    /// into `gathered`) through pass `j`, summed into `target`.
    fn group_conv(
        &self,
        ctx: &Ctx,
        images: &Images,
        image: Image,
        (source, gathered, target): (usize, usize, usize),
    ) {
        let group = self.conv2.len();
        let outputs = image.channels;
        for (index, conv) in self.conv2.iter().enumerate() {
            let source = Image {
                buffer: source,
                ..image
            };
            let inputs = spread(
                ctx,
                (&images.images[source.buffer], source),
                (&images.images[gathered], outputs),
                |channel| channel / group * group + index,
            );
            let write = if index == 0 { Write::Set } else { Write::Add };
            let summed = (&images.images[target], image, write);
            convolve(ctx, images, (conv, inputs, image.grid()), summed, [1, 1]);
        }
    }

    /// The shortcut added to `output`: the 1×1 convolution of the pixels of `input` the stride
    /// keeps (gathered into `scratch`), or `input` itself.
    fn add_shortcut(
        &self,
        ctx: &Ctx,
        images: &Images,
        (input, output): (Image, Image),
        scratch: &SharedBuf,
    ) {
        let [mel_stride, frame_stride] = self.stride;
        let source = images.images[input.buffer].read();
        let target = &images.images[output.buffer];
        let channels = input.channels;
        let Some(shortcut) = &self.shortcut else {
            for at in ctx.split(output.pixels() * channels, 1) {
                target.set(at, target.get(at) + source[at]);
            }
            ctx.barrier();
            return;
        };
        for pixel in ctx.split(output.pixels(), 1) {
            let (mel, frame) = (pixel / output.frames, pixel % output.frames);
            let from = mel * mel_stride * input.frames + frame * frame_stride;
            scratch
                .part(pixel * channels..(pixel + 1) * channels)
                .copy_from_slice(&source[from * channels..(from + 1) * channels]);
        }
        ctx.barrier();
        let outputs = output.channels;
        let patches = images.patches.get(ctx);
        project_rows(
            ctx,
            shortcut,
            (scratch.read(), output.pixels()),
            patches,
            |pixel, channel, value| {
                let at = pixel * outputs + channel;
                target.set(at, target.get(at) + value);
            },
        );
        ctx.barrier();
    }
}

/// `target` (`outputs` channels a pixel): channel `c` of each pixel of `source` its channel
/// `from(c)`; returns `target`, or `source` itself when that is every channel in order.
fn spread<'images>(
    ctx: &Ctx,
    (source, image): (&'images SharedBuf, Image),
    (target, outputs): (&'images SharedBuf, usize),
    from: impl Fn(usize) -> usize,
) -> &'images SharedBuf {
    if outputs == image.channels && (0..outputs).all(|channel| from(channel) == channel) {
        return source;
    }
    let values = source.read();
    for pixel in ctx.split(image.pixels(), 1) {
        let row = target.part(pixel * outputs..(pixel + 1) * outputs);
        for (channel, value) in row.iter_mut().enumerate() {
            *value = values[pixel * image.channels + from(channel)];
        }
    }
    ctx.barrier();
    target
}

/// A product's store setting `buffer`'s rows of `width`.
fn set(buffer: &SharedBuf, width: usize) -> impl FnMut(usize, usize, f32) + '_ {
    move |row, column, value| buffer.set(row * width + column, value)
}

/// A product's store adding to `buffer`'s rows of `width`.
fn add(buffer: &SharedBuf, width: usize) -> impl FnMut(usize, usize, f32) + '_ {
    move |row, column, value| {
        let at = row * width + column;
        buffer.set(at, buffer.get(at) + value);
    }
}

/// A product's store setting `buffer`'s rows of `width` through a ReLU.
fn relu(buffer: &SharedBuf, width: usize) -> impl FnMut(usize, usize, f32) + '_ {
    move |row, column, value| buffer.set(row * width + column, value.max(0.0))
}

/// `conv` over `source` (`grid`), the pixels `stride` keeps into `target`, added to it when
/// `write` says.
fn convolve(
    ctx: &Ctx,
    images: &Images,
    (conv, source, grid): (&Depthwise2d, &SharedBuf, Grid),
    (target, output, write): (&SharedBuf, Image, Write),
    [mel_stride, frame_stride]: [usize; 2],
) {
    let (frames, channels) = (grid.width, output.channels);
    let pixel = &mut images.scratch.get(ctx).pixel;
    conv.forward(ctx, (source.read(), grid), pixel, |at, values| {
        let (mel, frame) = (at / frames, at % frames);
        if !mel.is_multiple_of(mel_stride) || !frame.is_multiple_of(frame_stride) {
            return;
        }
        let kept = mel / mel_stride * output.frames + frame / frame_stride;
        let out = target.part(kept * channels..(kept + 1) * channels);
        if write == Write::Add {
            out.iter_mut()
                .zip(values)
                .for_each(|(sum, value)| *sum += value);
        } else {
            out.copy_from_slice(values);
        }
    });
    ctx.barrier();
}

/// Whether a convolution sets its target or adds to it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Write {
    Set,
    Add,
}
