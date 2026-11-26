//! `zonos3-mini bench`: milliseconds each stage of a take takes on this machine (the prompt once;
//! a row and a chunk's decode on average), and the real-time factor of rows and decoding
//! together.

use std::time::Instant;

use anyhow::Result;
use bundle::Engine as _;
use harness::bench::row;
use zonos3_mini::model::{FRAMES_PER_SECOND, SAMPLE_RATE};
use zonos3_mini::output;
use zonos3_mini::pipeline::Stage;
use zonos3_mini::session::{DecoderEngine, Request, SpeechEngine};

/// The rows timed.
const ROWS: usize = 60;
const SENTENCE: &str = "The morning train was late again, so we walked along the river.";

pub fn run((speech, decoding): &mut (SpeechEngine, DecoderEngine)) -> Result<()> {
    println!("threads {}", speech.threads());
    let voice = speech.voices().next().map(str::to_owned);
    let voice = voice.ok_or_else(|| anyhow::anyhow!("the bundle has no default voice"))?;
    let request: Request = serde_json::from_value(serde_json::json!({
        "text": SENTENCE,
        "speaker": {"kind": "default", "id": voice, "mode": "embedding"},
        "max_frames": ROWS,
    }))?;
    let plan = speech.start(&request, None)?;
    decoding.start(&output::Settings::default(), plan.leading_frames);
    let (mut speak_ms, mut decode_ms, mut rows, mut samples) = (0.0, 0.0, 0, 0);
    loop {
        let start = Instant::now();
        let progress = speech.step()?;
        let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
        if progress.stage == "prefill" {
            row(Stage::Prefill, milliseconds, "");
        } else {
            speak_ms += milliseconds;
            rows += 1;
        }
        let start = Instant::now();
        samples += decoding.decode(&speech.frames())?.len();
        decode_ms += start.elapsed().as_secs_f64() * 1000.0;
        if progress.done {
            break;
        }
    }
    samples += decoding.finish()?.len();
    println!("  {:12} {:9.2} ms/row", "speak", speak_ms / f64::from(rows));
    let seconds = samples as f64 / f64::from(SAMPLE_RATE);
    println!(
        "  {:12} {:9.2} ms/s of audio",
        "decode",
        decode_ms / seconds
    );
    let frame_seconds = 1.0 / FRAMES_PER_SECOND as f64;
    println!(
        "  RTF {:.3}",
        (speak_ms + decode_ms) / 1000.0 / (f64::from(rows) * frame_seconds)
    );
    Ok(())
}
