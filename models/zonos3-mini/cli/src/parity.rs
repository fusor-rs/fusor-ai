//! `zonos3-mini parity`: each case's stages against the reference's goldens (`reference/dump.py`
//! documents them).
//!
//! Each stage gets the reference's own input — the speaker encoder the clip and then its
//! filterbanks, the LM the reference's prompt rows and generated rows read in order, the decoder
//! the reference's frames — so errors do not compound from stage to stage. Tensors are compared
//! by relative L2 (`‖ours − ref‖ / ‖ref‖`); the prompt's ids must be the reference's, one for one.
//! The decoder runs twice, in calls of the stream's ramp (1, 2, 4, 8, 15, … frames) and whole,
//! and both must give the same samples. A golden of LACI replays (`replay`) holds no take: its
//! traces drive the session; the encoder's (`encode`) holds a clip.

mod encode;
mod replay;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use compile::Checkpoint;
use harness::parity::compare;
use serde::Deserialize;
use zonos3_mini::codec::Decoder;
use zonos3_mini::lm::Trace;
use zonos3_mini::model::{CODEBOOKS, CONDITIONS, Frame, HIDDEN, STACK};
use zonos3_mini::prompt::{COLUMNS, Conditioning, Prompt, Row, Speaker};
use zonos3_mini::session::{DecoderEngine, SpeechEngine, Stepwise};

/// The silence prefill's frames the cases leave at the reference's default.
const SILENCE: usize = 3;
/// The stream's chunks after the first frame: each the frames so far plus one, at most this.
const CHUNK: usize = 15;
const SAMPLE_RATE: u32 = 44_100;
/// A golden's list of LACI replays (JSON names), each `laci.<name>.trace` and `.expected`.
const REPLAYS: &str = "laci.replays";

#[derive(Deserialize)]
struct Case {
    text: String,
    voice: String,
    speaker: String,
    #[serde(default)]
    condition_buckets: BTreeMap<String, usize>,
    #[serde(default)]
    speaker_cfg_scale: Option<f32>,
    decoder: String,
    language: String,
    #[serde(default)]
    controls: BTreeMap<String, f32>,
}

pub fn run(bundle: &Path, goldens: &[std::path::PathBuf]) -> Result<()> {
    let (mut speech, keep2) = crate::load(bundle, Decoder::Keep2)?;
    let full: DecoderEngine = harness::load(&bundle.join(crate::decoder_bundle(Decoder::Full)))?;
    for path in goldens {
        println!("# {}", path.display());
        let file = Checkpoint::read(path)?;
        if file.contains(REPLAYS) {
            replays(&speech, &file)?;
            continue;
        }
        if file.contains(encode::CLIP) {
            let mut encoder = harness::load(&bundle.join(crate::ENCODER_BUNDLE))?;
            encode::check(&mut encoder, &file)?;
            continue;
        }
        let case: Case = serde_json::from_slice(&file.u8("case")?)?;
        if case.speaker == "clip" {
            speaker(&mut speech, &file)?;
        }
        language_model(&mut speech, &case, &file)?;
        let decoder = if Decoder::parse(&case.decoder)? == Decoder::Full {
            &full
        } else {
            &keep2
        };
        codec(decoder, &file)?;
    }
    Ok(())
}

/// Every LACI replay the golden holds, each identical to the reference's session.
fn replays(speech: &SpeechEngine, file: &Checkpoint) -> Result<()> {
    let names: Vec<String> = serde_json::from_slice(&file.u8(REPLAYS)?)?;
    for name in names {
        let trace = file.u8(&format!("laci.{name}.trace"))?;
        let expected = file.u8(&format!("laci.{name}.expected"))?;
        replay::check(&name, (&trace, &expected), speech.short_text())?;
        println!("laci replay {name}: identical");
    }
    Ok(())
}

/// The clip through the speaker encoder: its filterbanks, then the embedding of the
/// reference's.
fn speaker(speech: &mut SpeechEngine, file: &Checkpoint) -> Result<()> {
    let features = speech.speaker_features(&file.f32("clip")?, SAMPLE_RATE);
    println!(
        "{}",
        compare("mect fbank", &features, &file.f32("mect.fbank")?)?
    );
    let embedding = speech.speaker_embedding(&file.f32("mect.fbank")?);
    println!(
        "{}",
        compare("mect embedding", &embedding, &file.f32("mect.embedding")?)?
    );
    Ok(())
}

fn rows(values: &[i64]) -> Result<Vec<Row>> {
    let ids = values
        .iter()
        .map(|&id| u32::try_from(id))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ids.as_chunks::<COLUMNS>().0.to_vec())
}

/// The prompt built from the case, then every stage of the LM over the reference's prompt and
/// generated rows; with speaker CFG, the twin's logits too.
fn language_model(speech: &mut SpeechEngine, case: &Case, file: &Checkpoint) -> Result<()> {
    let golden_prompt = rows(&file.i64("prompt")?)?;
    let prompt = case_prompt(speech, case)?;
    ensure!(
        prompt.rows == golden_prompt,
        "the prompt's rows are not the reference's"
    );
    println!("prompt: {} rows identical", prompt.rows.len());
    let embedding = if file.contains("speaker.embedding") {
        Some(file.f32("speaker.embedding")?)
    } else {
        None
    };
    let generated = rows(&file.i64("rows")?)?;
    let read = &generated[..generated.len() - 1];
    let trace = speech.trace((&prompt, embedding.as_deref()), read);
    let count = prompt.rows.len() + read.len();
    sources(&trace, count, file)?;
    experts(&trace, file)?;
    println!(
        "{}",
        compare("lm out_norm", &trace.normed, &file.f32("lm.out_norm")?)?
    );
    println!(
        "{}",
        compare("lm logits", &trace.logits, &file.f32("lm.logits")?)?
    );
    if file.contains("laci.readout") {
        let take = ((&prompt, embedding.as_deref()), read);
        laci(speech, (take, &case.language), file)?;
    }
    if !case.controls.is_empty() {
        steering(speech, case, (&prompt, read), file)?;
    }
    if case.speaker_cfg_scale.is_some_and(|scale| scale != 1.0) {
        let twin = prompt.twin();
        ensure!(
            twin.rows == rows(&file.i64("twin.prompt")?)?,
            "the twin's rows are not the reference's"
        );
        let traced = speech.trace((&twin, None), read);
        println!(
            "{}",
            compare("twin logits", &traced.logits, &file.f32("twin.logits")?)?
        );
    }
    Ok(())
}

/// A take's prompt, its speaker embedding when it has one, and the rows read after it.
type Take<'take> = ((&'take Prompt, Option<&'take [f32]>), &'take [Row]);

/// LACI's probe over the generated rows read one at a time, unmasked and with every probed head
/// masked around the text's middle token: the readings' tokens must be the reference's, their
/// centroids and the masked reads' logits close.
fn laci(
    speech: &mut SpeechEngine,
    (take, language): (Take, &str),
    file: &Checkpoint,
) -> Result<()> {
    let text = file.i64("laci.text")?;
    let center = usize::try_from(text[1])? / 2;
    for (name, held, golden) in [
        ("laci readout", None, "laci.readout"),
        ("laci masked", Some(center), "laci.masked.readout"),
    ] {
        let stepwise = Stepwise {
            laci: Some((language, held)),
            controls: &BTreeMap::new(),
        };
        let traced = speech.read_stepwise(take.0, take.1, &stepwise)?;
        let expected = file.f32(golden)?;
        let tokens = expected.chunks(2).map(|reading| reading[0] as usize);
        let same = traced
            .readings
            .iter()
            .zip(tokens)
            .filter(|((token, _), golden)| token == golden)
            .count();
        println!(
            "{name}: {same} of {} rows read the reference's token",
            traced.readings.len()
        );
        let centroids: Vec<f32> = traced
            .readings
            .iter()
            .map(|&(_, centroid)| centroid as f32)
            .collect();
        let golden: Vec<f32> = expected.chunks(2).map(|reading| reading[1]).collect();
        println!(
            "{}",
            compare(&format!("{name} centroids"), &centroids, &golden)?
        );
        if held.is_some() {
            let logits = file.f32("laci.masked.logits")?;
            println!(
                "{}",
                compare(&format!("{name} logits"), &traced.logits, &logits)?
            );
        }
    }
    Ok(())
}

/// The case's controls on its voice's embedding: the moved embedding, then the generated rows
/// read one at a time with the hidden controls' deltas, against the reference's logits.
fn steering(
    speech: &mut SpeechEngine,
    case: &Case,
    (prompt, read): (&Prompt, &[Row]),
    file: &Checkpoint,
) -> Result<()> {
    let base = speech.voice(&case.voice)?.embedding.clone();
    let stepwise = Stepwise {
        laci: None,
        controls: &case.controls,
    };
    let traced = speech.read_stepwise((prompt, Some(&base)), read, &stepwise)?;
    let moved = traced
        .embedding
        .context("the case's voice speaks by its embedding")?;
    let golden = file.f32("speaker.embedding")?;
    println!("{}", compare("steered embedding", &moved, &golden)?);
    let logits = file.f32("steering.logits")?;
    println!("{}", compare("steered logits", &traced.logits, &logits)?);
    Ok(())
}

/// The stack's sources: the embeddings and every sub-layer's output.
fn sources(trace: &Trace, count: usize, file: &Checkpoint) -> Result<()> {
    let source =
        |index: usize| &trace.sources[index * count * HIDDEN..(index + 1) * count * HIDDEN];
    println!(
        "{}",
        compare("lm emb_norm", source(0), &file.f32("lm.emb_norm")?)?
    );
    for layer in 0..STACK.stack.layers {
        let mixed = file.f32(&format!("lm.attn_out.{layer}"))?;
        let expanded = file.f32(&format!("lm.ffn_out.{layer}"))?;
        println!(
            "{}",
            compare(
                &format!("lm attn_out {layer}"),
                source(2 * layer + 1),
                &mixed
            )?
        );
        println!(
            "{}",
            compare(
                &format!("lm ffn_out {layer}"),
                source(2 * layer + 2),
                &expanded
            )?
        );
    }
    Ok(())
}

/// Each expert layer's router logits, and how many rows pick the reference's experts (in its
/// order).
fn experts(trace: &Trace, file: &Checkpoint) -> Result<()> {
    let mut differ = 0;
    for (index, (logits, picks)) in trace.router.iter().enumerate() {
        let layer = STACK.dense_layers + index;
        let name = format!("lm router {layer}");
        println!(
            "{}",
            compare(&name, logits, &file.f32(&format!("lm.router.{layer}"))?)?
        );
        let reference = file.i64(&format!("lm.choices.{layer}"))?;
        let chosen = STACK.experts.chosen;
        let rows = picks.chunks(chosen).zip(reference.chunks(chosen));
        let layer_differ = rows
            .filter(|(ours, theirs)| {
                ours.iter()
                    .zip(*theirs)
                    .any(|(&ours, &theirs)| ours as i64 != theirs)
            })
            .count();
        differ += layer_differ;
        if layer_differ > 0 {
            println!(
                "lm experts {layer}: {layer_differ} of {} rows pick others",
                picks.len() / chosen
            );
        }
    }
    println!("lm experts: {differ} rows over all layers pick other experts than the reference");
    Ok(())
}

/// The prompt of `case` as the runtime builds it.
fn case_prompt(speech: &SpeechEngine, case: &Case) -> Result<Prompt> {
    let ids = speech.text_ids(&case.text)?;
    let voice = speech.voice(&case.voice)?;
    let speaker = match case.speaker.as_str() {
        "codes" => Speaker::Reference(&voice.frames),
        _ => Speaker::Embedding,
    };
    let buckets = CONDITIONS.map(|condition| {
        let bucket = case.condition_buckets.get(condition.name);
        // A condition the case leaves out is the unknown bucket, past the measured ones.
        bucket.copied().unwrap_or(condition.buckets())
    });
    let conditioning = Conditioning {
        speaker,
        buckets,
        silence: SILENCE,
    };
    Ok(Prompt::new(&ids, &conditioning))
}

/// The reference's frames through the decoder in the stream's chunks and whole: the same
/// samples, against the reference's.
fn codec(decoder: &DecoderEngine, file: &Checkpoint) -> Result<()> {
    let codes = file.i64("codec.codes")?;
    let codes = codes
        .iter()
        .map(|&code| u32::try_from(code))
        .collect::<Result<Vec<_>, _>>()?;
    let frames: Vec<Frame> = codes.as_chunks::<CODEBOOKS>().0.to_vec();
    let whole = decoder.decode_raw(&[&frames]);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < frames.len() {
        let end = (start + CHUNK.min(start + 1)).min(frames.len());
        chunks.push(&frames[start..end]);
        start = end;
    }
    let streamed = decoder.decode_raw(&chunks);
    ensure!(
        streamed == whole,
        "the stream's chunks do not give the whole decode's samples"
    );
    let trace = decoder.trace(&frames);
    println!(
        "{}",
        compare("codec latent", &trace.latent, &file.f32("codec.latent")?)?
    );
    for (index, stage) in trace.stages.iter().enumerate() {
        let golden = file.f32(&format!("codec.stage.{}", 2 * index))?;
        println!(
            "{}",
            compare(&format!("codec stage {index}"), stage, &golden)?
        );
    }
    for (branch, spectra) in trace.spectra.iter().enumerate() {
        let golden = file.f32(&format!("codec.head.{branch}"))?;
        println!(
            "{}",
            compare(&format!("codec head {branch}"), spectra, &golden)?
        );
    }
    let decoder_name = decoder.decoder().name();
    println!(
        "{}",
        compare(
            &format!("codec audio ({decoder_name})"),
            &whole,
            &file.f32("codec.audio")?
        )?
    );
    Ok(())
}
