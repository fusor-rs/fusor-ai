//! The clip encoder against the reference's `golden_f32_encode`: every step of every lane on the
//! encoder's own input, then the clip's codes as the share of each codebook's that are the
//! reference's, and the share that are the codes the checkpoint ships (the reference's bf16 path).
//! The semantic codebook's follow the teacher; the residual ones follow a latent that any
//! rounding moves.

use anyhow::Result;
use compile::Checkpoint;
use harness::parity::compare;
use zonos3_mini::codec::encoder::Step;
use zonos3_mini::model::{CODEBOOKS, Frame, SAMPLE_RATE};
use zonos3_mini::session::EncoderEngine;

/// The tensor that marks a golden of the encoder.
pub(super) const CLIP: &str = "encode.clip";

pub(super) fn check(encoder: &mut EncoderEngine, file: &Checkpoint) -> Result<()> {
    encoder.start(&file.f32(CLIP)?, SAMPLE_RATE)?;
    let mut lane = 0;
    loop {
        let (step, progress) = encoder.step()?;
        let trace = encoder.trace()?;
        let lined = |name: &str, ours: &[f32]| -> Result<()> {
            let golden = file.f32(&format!("encode.{lane}.{name}"))?;
            let ours = &ours[..golden.len().min(ours.len())];
            println!(
                "{}",
                compare(&format!("encode lane {lane} {name}"), ours, &golden)?
            );
            Ok(())
        };
        match step {
            Step::Front => {}
            Step::Stage(index) => lined(&format!("stage.{index}"), trace.stage)?,
            Step::Teacher => {
                lined("features", trace.features)?;
                lined("teacher", trace.teacher)?;
            }
            Step::Codes => {
                lined("pooled", trace.pooled)?;
                let golden = file.i64(&format!("encode.{lane}.codes"))?;
                agreement(&format!("encode lane {lane} codes"), trace.codes, &golden);
                lane += 1;
            }
        }
        if progress.done {
            break;
        }
    }
    let codes = encoder.codes()?;
    agreement("encode codes", codes, &file.i64("encode.codes")?);
    agreement(
        "encode codes / shipped",
        codes,
        &file.i64("encode.shipped")?,
    );
    Ok(())
}

/// Prints the share of each codebook's codes of `ours` that `reference`'s are.
fn agreement(name: &str, ours: &[Frame], reference: &[i64]) {
    let frames = ours.len().min(reference.len() / CODEBOOKS);
    let shares: Vec<String> = (0..CODEBOOKS)
        .map(|codebook| {
            let same = (0..frames)
                .filter(|&frame| {
                    i64::from(ours[frame][codebook]) == reference[frame * CODEBOOKS + codebook]
                })
                .count();
            format!("{:.0}%", 100.0 * same as f64 / frames as f64)
        })
        .collect();
    println!("{name}: {frames} frames, per codebook {}", shares.join(" "));
}
