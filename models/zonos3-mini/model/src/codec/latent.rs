//! A frame's codes to the latent the first stage reads (`ISTFTCodec.latent`): the semantic code's
//! codebook row through its projection, the semantic head's causal ConvNeXt blocks and output
//! projection, then each present residual code's codebook row through its own projection, added
//! in codebook order.
//!
//! Tensors under `codec`: `codec.semantic.{codebook, project}`, `codec.semantic.blocks.{b}…`
//! (`blocks::convnext`), `codec.semantic.out`, `codec.residual.{i}.{codebook, project}`.

use blocks::convnext;
use bundle::{Error, Load, Scope, Store, load_each};
use kernels::conv::{Patches, project_rows};
use kernels::{Input, Linear, Table};
use team::{Ctx, SharedBuf};

use super::{Chain, ChainStream, LATENT, MAX_CHUNK, RESIDUAL_CODEBOOKS, SEMANTIC_BLOCKS};
use crate::model::{CODES, Frame};

pub(super) const CODEBOOK_WIDTH: usize = 8;
pub(super) const SEMANTIC_WIDTH: usize = 768;
const SEMANTIC_HIDDEN: usize = 2048;
pub(super) const CONVNEXT_KERNEL: usize = 7;
pub(super) const CONVNEXT_EPS: f32 = 1e-6;
/// The ConvNeXt blocks of the semantic encoder and head.
pub(super) const SEMANTIC_BLOCK: convnext::Shape = convnext::Shape {
    channels: SEMANTIC_WIDTH,
    kernel: CONVNEXT_KERNEL,
    hidden: SEMANTIC_HIDDEN,
    norm_eps: CONVNEXT_EPS,
};

/// A codebook and the projection of its rows.
pub(super) struct Quantizer {
    pub(super) codebook: Table,
    project: Linear,
}

impl Load for Quantizer {
    type Shape = usize;

    fn load(store: &mut Store, prefix: &str, width: usize) -> Result<Self, Error> {
        let mut scope = Scope::new(store, prefix);
        Ok(Self {
            codebook: scope.load("codebook", [CODES, CODEBOOK_WIDTH])?,
            project: scope.load("project", [width, CODEBOOK_WIDTH])?,
        })
    }
}

impl Quantizer {
    /// `code`'s row through the projection, each value into `store`.
    fn decode(&self, code: u32, store: impl FnMut(usize, f32)) {
        let mut row = [0.0; CODEBOOK_WIDTH];
        self.codebook
            .matrix()
            .dequantize_row(code as usize, &mut row);
        self.project(&row, store);
    }

    /// `row` through the projection, each value into `store`.
    pub(super) fn project(&self, row: &[f32; CODEBOOK_WIDTH], mut store: impl FnMut(usize, f32)) {
        let width = self.project.matrix().rows;
        self.project
            .project(&Input::F32(row), 0..width, |_, column, value| {
                store(column, value)
            });
    }
}

pub(super) struct Latent {
    semantic: Quantizer,
    blocks: Chain,
    out: Linear,
    residual: Vec<Quantizer>,
}

pub(super) struct Stream {
    chain: ChainStream,
    /// The call's semantic rows, `frames × 768`.
    semantic: SharedBuf,
}

impl Load for Latent {
    type Shape = ();

    fn load(store: &mut Store, prefix: &str, (): ()) -> Result<Self, Error> {
        let semantic = format!("{prefix}.semantic");
        let shape = SEMANTIC_BLOCK;
        let blocks = format!("{semantic}.blocks");
        let residual = load_each(
            store,
            &format!("{prefix}.residual"),
            RESIDUAL_CODEBOOKS,
            |store, name| Quantizer::load(store, name, LATENT),
        )?;
        Ok(Self {
            semantic: Quantizer::load(store, &semantic, SEMANTIC_WIDTH)?,
            blocks: Chain::load(store, &blocks, (SEMANTIC_BLOCKS, shape))?,
            out: Linear::load(store, &format!("{semantic}.out"), [LATENT, SEMANTIC_WIDTH])?,
            residual,
        })
    }
}

impl Latent {
    pub(super) fn stream(&self, threads: usize) -> Stream {
        Stream {
            chain: self.blocks.stream(MAX_CHUNK, threads),
            semantic: SharedBuf::new(MAX_CHUNK * SEMANTIC_WIDTH),
        }
    }

    /// `target` (`frames × 1024`): the latents of `frames`, each phase ending with a barrier.
    pub(super) fn forward(
        &self,
        (ctx, patches): (&Ctx, &mut Patches),
        stream: &Stream,
        frames: &[Frame],
        target: &SharedBuf,
    ) {
        for row in ctx.split(frames.len(), 1) {
            let semantic = &stream.semantic;
            self.semantic.decode(frames[row][0], |column, value| {
                semantic.set(row * SEMANTIC_WIDTH + column, value);
            });
        }
        ctx.barrier();
        let headed = self
            .blocks
            .forward(ctx, &stream.chain, (&stream.semantic, frames.len()));
        project_rows(
            ctx,
            &self.out,
            (headed.read(), frames.len()),
            patches,
            |row, column, value| {
                target.set(row * LATENT + column, value);
            },
        );
        ctx.barrier();
        for row in ctx.split(frames.len(), 1) {
            self.add_residuals(&frames[row], target.part(row * LATENT..(row + 1) * LATENT));
        }
        ctx.barrier();
    }

    /// Each present residual code's row of `frame`, through its projection, added to `latent`
    /// in codebook order.
    fn add_residuals(&self, frame: &Frame, latent: &mut [f32]) {
        let present = self.residual.iter().zip(&frame[1..]);
        for (quantizer, &code) in present.filter(|(_, code)| **code < CODES as u32) {
            quantizer.decode(code, |column, value| latent[column] += value);
        }
    }
}
