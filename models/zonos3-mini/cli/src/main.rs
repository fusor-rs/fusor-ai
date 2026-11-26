//! `zonos3-mini`: the native host of the runtime.
//!
//! - `compile`: checkpoint → the bundles `speech/`, `codec/`, `codec-full/` and `encoder/` (the
//!   `zonos3-mini-compile` crate).
//! - `encode`: a clip (WAV) → its codes (JSON, a frame of 10 codes after another), for a request's
//!   speaker kind "codes".
//! - `speak`: text → WAV in a default voice, an embedding or a cloned clip, printing the
//!   real-time factor.
//! - `parity`: every stage against the reference goldens.
//! - `bench`: milliseconds per stage.

mod bench;
mod parity;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use zonos3_mini::codec::Decoder;
use zonos3_mini::model::SAMPLE_RATE;
use zonos3_mini::output;
use zonos3_mini::session::{DecoderEngine, EncoderEngine, Request, SpeechEngine};
use zonos3_mini::wav;

/// The bundles of a compiled checkpoint, under one folder.
const SPEECH_BUNDLE: &str = "speech";
pub(crate) const ENCODER_BUNDLE: &str = "encoder";

#[derive(Parser)]
#[command(name = "zonos3-mini", version)]
struct Cli {
    /// Compute threads (default: min(8, cores − 2)).
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compile the checkpoint directory (as the product's scripts/fetch-checkpoint.sh downloads
    /// it) into the bundles of `out`.
    Compile {
        checkpoint: PathBuf,
        out: PathBuf,
        #[arg(long, default_value = "q7", value_parser = compile::profile::<zonos3_mini_compile::Profile>)]
        profile: zonos3_mini_compile::Profile,
    },
    /// Speak a request (`session::Request` as JSON) with a decoder, a clip (WAV) for the
    /// speaker kind "clip".
    Speak {
        /// The folder holding the bundles.
        bundle: PathBuf,
        request: PathBuf,
        #[arg(long, default_value = "keep2_plain", value_parser = Decoder::parse)]
        decoder: Decoder,
        #[arg(long)]
        clip: Option<PathBuf>,
        #[arg(short, long, default_value = "speech.wav")]
        out: PathBuf,
    },
    /// Encode a clip (WAV) into the codes a request's speaker kind "codes" reads.
    Encode {
        /// The folder holding the bundles.
        bundle: PathBuf,
        clip: PathBuf,
        #[arg(short, long, default_value = "codes.json")]
        out: PathBuf,
    },
    /// Compare every stage with the golden tensors of the reference.
    Parity {
        bundle: PathBuf,
        #[arg(required = true)]
        goldens: Vec<PathBuf>,
    },
    /// Time each stage of a take.
    Bench {
        bundle: PathBuf,
        #[arg(long, default_value = "keep2_plain", value_parser = Decoder::parse)]
        decoder: Decoder,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    harness::threads(cli.threads)?;
    match cli.command {
        Command::Compile {
            checkpoint,
            out,
            profile,
        } => {
            let speech = out.join(SPEECH_BUNDLE);
            harness::compile(|| zonos3_mini_compile::speech(&checkpoint, &speech, profile))?;
            for decoder in Decoder::ALL {
                let path = out.join(decoder_bundle(decoder));
                harness::compile(|| {
                    zonos3_mini_compile::codec(&checkpoint, &path, (decoder, profile))
                })?;
            }
            let encoder = out.join(ENCODER_BUNDLE);
            harness::compile(|| zonos3_mini_compile::encoder(&checkpoint, &encoder, profile))?;
        }
        Command::Speak {
            bundle,
            request,
            decoder,
            clip,
            out,
        } => {
            let request: Request = serde_json::from_slice(&std::fs::read(&request)?)?;
            let clip = clip.map(|path| read_clip(&path)).transpose()?;
            let mut engines = load(&bundle, decoder)?;
            speak(
                &mut engines,
                &request,
                clip.as_ref()
                    .map(|(samples, rate)| (samples.as_slice(), *rate)),
                &out,
            )?;
        }
        Command::Encode { bundle, clip, out } => encode(&bundle, &clip, &out)?,
        Command::Parity { bundle, goldens } => parity::run(&bundle, &goldens)?,
        Command::Bench { bundle, decoder } => bench::run(&mut load(&bundle, decoder)?)?,
    }
    Ok(())
}

/// The folder of `decoder`'s bundle.
pub(crate) fn decoder_bundle(decoder: Decoder) -> &'static str {
    match decoder {
        Decoder::Keep2 => "codec",
        Decoder::Full => "codec-full",
    }
}

/// The speech engine and `decoder`'s.
pub(crate) fn load(bundle: &Path, decoder: Decoder) -> Result<(SpeechEngine, DecoderEngine)> {
    let speech = harness::load(&bundle.join(SPEECH_BUNDLE))?;
    let decoding = harness::load(&bundle.join(decoder_bundle(decoder)))?;
    Ok((speech, decoding))
}

/// A WAV clip's mono samples and rate.
fn read_clip(path: &Path) -> Result<(Vec<f32>, u32)> {
    let (samples, rate) = wav::decode(&std::fs::read(path)?)?;
    if samples.is_empty() {
        bail!("{}: no samples", path.display());
    }
    Ok((samples, rate))
}

/// A take: the speech engine's frames decoded as they come.
pub(crate) fn take(
    (speech, decoding): &mut (SpeechEngine, DecoderEngine),
    request: &Request,
    clip: Option<(&[f32], u32)>,
) -> Result<(Vec<f32>, Option<f64>)> {
    let start = Instant::now();
    let plan = speech.start(request, clip)?;
    decoding.start(&output::Settings::default(), plan.leading_frames);
    let mut audio = Vec::new();
    let mut first_audio = None;
    loop {
        let progress = speech.step()?;
        audio.extend(decoding.decode(&speech.frames())?);
        if first_audio.is_none() && !audio.is_empty() {
            first_audio = Some(start.elapsed().as_secs_f64());
        }
        if progress.done {
            break;
        }
    }
    audio.extend(decoding.finish()?);
    Ok((audio, first_audio))
}

/// The clip's codes into `out`, timed.
fn encode(bundle: &Path, clip: &Path, out: &Path) -> Result<()> {
    let (samples, rate) = read_clip(clip)?;
    let mut encoder: EncoderEngine = harness::load(&bundle.join(ENCODER_BUNDLE))?;
    let start = Instant::now();
    let frames = encoder.start(&samples, rate)?;
    while !encoder.step()?.1.done {}
    std::fs::write(out, serde_json::to_vec(encoder.codes()?)?)?;
    println!(
        "{frames} frames in {:.2}s -> {}",
        start.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

fn speak(
    engines: &mut (SpeechEngine, DecoderEngine),
    request: &Request,
    clip: Option<(&[f32], u32)>,
    out: &Path,
) -> Result<()> {
    let start = Instant::now();
    let (audio, first_audio) = take(engines, request, clip)?;
    let elapsed = start.elapsed().as_secs_f64();
    let seconds = audio.len() as f64 / f64::from(SAMPLE_RATE);
    std::fs::write(out, wav::encode(&audio, SAMPLE_RATE))?;
    println!(
        "{seconds:.2}s audio in {elapsed:.2}s: RTF {:.3}, first audio {:.0} ms -> {}",
        elapsed / seconds,
        first_audio.unwrap_or(elapsed) * 1000.0,
        out.display()
    );
    Ok(())
}
