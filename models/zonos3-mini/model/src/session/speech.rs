//! A take: `start` takes a request (and a voice clip when it clones one), then each `step` does
//! one stage — the clip through the speaker encoder, the prompt through the LM, one row drawn
//! and read — handing out the frames each row completes (`frames`), which the codec engine
//! decodes. The rules are the reference's request rules (`zonos3.tts.plan`) for what it serves.

use std::collections::BTreeMap;

use bundle::{Error, Load, Stages as _, Store, Tokenizer};
use serde::{Deserialize, Serialize};
use team::Team;

use super::guard::{self, Guard};
use crate::laci::short_text::{SHORT_TEXT_PART, SILENCE_PART, ShortText};
use crate::laci::{Alignments, LACI_PART};
use crate::steering::{Resolved, Schedule, Speaking, Steering};
use blocks::hybrid::routed::Extras;

use crate::lm::{Lm, Reader, Rows, Sequence, Trace};
use crate::model::{AUDIO_PAD, CODEBOOKS, CODES, CONDITIONS, END_OF_AUDIO, Frame, LM, MAX_ROWS};
use crate::pipeline::Stage;
use crate::prompt::{
    self, Conditioning, Prompt, Row, Speaker as PromptSpeaker, TEXT_ROWS_PART, TextRows,
};
use crate::sampling::{self, Sampler};
use crate::speaker::{SPEAKER, Speaker};
use crate::stream::{Frames, Scope};
use crate::voices::Voices;

/// Prompt rows per call of the stack.
const PREFILL_ROWS: usize = 256;
/// The silence prefill's frames by default, and at most.
const SILENCE_FRAMES: usize = 3;
const MAX_SILENCE_FRAMES: usize = 30;
/// The reference prefix's frames at most (60 s), its tail's as decoder context by default.
const MAX_REFERENCE_FRAMES: usize = 900;
const CONTEXT_FRAMES: usize = 30;
/// The start marker, which asks for speech from the first frame.
const START_MARKER: char = '\u{e002}';
/// The release's markers: the phoneme group's, the start marker and the pause markers.
const MARKERS: std::ops::RangeInclusive<char> = '\u{e000}'..='\u{e00a}';

#[derive(Debug, Clone, Deserialize)]
pub struct Request {
    pub text: String,
    #[serde(default)]
    pub seed: u64,
    pub speaker: Voice,
    /// Bucket ids by condition name; the unknown bucket for those it leaves out.
    #[serde(default)]
    pub condition_buckets: BTreeMap<String, usize>,
    /// Raw values by condition name, bucketed by the condition's edges.
    #[serde(default)]
    pub condition_values: BTreeMap<String, f32>,
    #[serde(default)]
    pub sampling: sampling::Settings,
    #[serde(default = "unit")]
    pub speaker_cfg_scale: f32,
    pub silence_prefill_frames: Option<usize>,
    #[serde(default)]
    pub start_immediately: bool,
    /// At most the rows the context leaves after the prompt.
    pub max_frames: Option<usize>,
    #[serde(default = "first_codebook")]
    pub stream_codebooks: usize,
    #[serde(default = "first_chunk")]
    pub stream_codebooks_scope: Scope,
    #[serde(default)]
    pub decode_context: bool,
    /// The text's language (`zonos3.languages`' request codes): its LACI heads and its
    /// short-text filler.
    #[serde(default = "english")]
    pub language: String,
    /// Guard the reading with LACI (`laci`).
    #[serde(default)]
    pub laci: bool,
    /// Steering controls (`steering`): a dose for each direction id.
    #[serde(default)]
    pub controls: BTreeMap<String, f32>,
    /// Guidance away from a twin read without the hidden controls (1: none).
    #[serde(default = "unit")]
    pub controls_cfg_scale: f32,
    #[serde(flatten)]
    pub schedule: Schedule,
    pub decode_context_frames: Option<usize>,
}

fn unit() -> f32 {
    1.0
}

fn english() -> String {
    "en_us".into()
}

fn first_codebook() -> usize {
    1
}

fn first_chunk() -> Scope {
    Scope::First
}

/// Whom the take speaks as.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Voice {
    /// A default voice, by its reference frames or its embedding.
    Default { id: String, mode: Mode },
    /// A speaker embedding.
    Embedding { values: Vec<f32> },
    /// The clip `start` takes, through the speaker encoder.
    Clip,
    /// A clip's codes (`EncoderEngine`), read as the speaker's reference.
    Codes { frames: Vec<Frame> },
    /// No speaker conditioning.
    None,
}

impl Voice {
    fn speaking(&self) -> Speaking {
        match self {
            Self::Default {
                mode: Mode::Reference,
                ..
            }
            | Self::Codes { .. }
            | Self::None => Speaking::Recording,
            Self::Default { .. } | Self::Embedding { .. } | Self::Clip => Speaking::Embedding,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Reference,
    Embedding,
}

/// How a request is read.
#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub prompt_rows: usize,
    pub max_frames: usize,
    /// Frames the codec decodes before the take's, whose samples it drops.
    pub leading_frames: usize,
    pub guided: bool,
}

/// One step done: the rows drawn so far, and whether the take is over.
#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub stage: &'static str,
    pub rows: usize,
    pub frames: usize,
    pub done: bool,
}

pub struct SpeechEngine {
    lm: Lm,
    speaker: Speaker,
    voices: Voices,
    tokenizer: Tokenizer,
    text_rows: TextRows,
    alignments: Alignments,
    short_text: ShortText,
    steering: Steering,
    team: Team,
    reader: Reader,
    take: Sequence,
    twin: Sequence,
    job: Option<Job>,
    /// A step's logits on their way to its draws.
    logits: Vec<f32>,
    /// Frames completed and not yet taken.
    frames: Vec<Frame>,
}

struct Job {
    stage: Stage,
    prompt: Prompt,
    settings: sampling::Settings,
    twin: Option<Twin>,
    steering: Resolved,
    /// The steered sources' deltas of the row being read.
    deltas: Vec<(usize, Vec<f32>)>,
    /// The voice's embedding (raw) and its clip, before the speaker encoder runs.
    embedding: Option<Vec<f32>>,
    clip: Option<(Vec<f32>, u32)>,
    sampler: Sampler,
    /// The generated rows' audio columns.
    history: Vec<Frame>,
    /// The attempt's rows drawn, and at most (a take has one attempt unless LACI rolls back).
    drawn: usize,
    max_rows: usize,
    end: End,
    frames: Frames,
    guard: Option<Guard>,
}

/// A CFG twin: the guidance's scale and what the twin leaves out.
struct Twin {
    scale: f32,
    guidance: Guidance,
}

impl Twin {
    /// The prompt the twin reads: its own, or the take's `take`.
    fn prompt<'prompt>(&'prompt self, take: &'prompt Prompt) -> &'prompt Prompt {
        match &self.guidance {
            Guidance::Speaker(prompt) => prompt,
            Guidance::Controls => take,
        }
    }
}

/// What a twin leaves out: the speaker, read from its own prompt (`Prompt::twin`), or the hidden
/// controls, read from the take's.
enum Guidance {
    Speaker(Prompt),
    Controls,
}

/// The end of the take, once a row drew the end of audio: its aligned frame, and the rows left
/// to draw (each codebook's own end).
#[derive(Default)]
struct End {
    frame: Option<usize>,
    countdown: usize,
}

impl bundle::Engine for SpeechEngine {
    fn new(store: &mut Store) -> Result<Self, Error> {
        let team = Team::global();
        let threads = team.threads();
        Ok(Self {
            lm: Lm::load(store, LM, ())?,
            speaker: Speaker::load(store, SPEAKER, ())?,
            voices: Voices::take(store)?,
            tokenizer: Tokenizer::take(store)?,
            text_rows: TextRows::parse(&store.take_blob(TEXT_ROWS_PART)?)?,
            alignments: Alignments::parse(&store.take_blob(LACI_PART)?)?,
            short_text: ShortText::parse(
                &store.take_blob(SHORT_TEXT_PART)?,
                &store.take_blob(SILENCE_PART)?,
            )?,
            steering: Steering::take(store)?,
            reader: Reader::new(PREFILL_ROWS, threads),
            take: Sequence::new(MAX_ROWS, threads),
            twin: Sequence::new(MAX_ROWS, threads),
            team,
            job: None,
            logits: Vec::new(),
            frames: Vec::new(),
        })
    }

    fn threads(&self) -> usize {
        self.team.threads()
    }

    fn cancel(&mut self) {
        self.job = None;
    }
}

impl SpeechEngine {
    pub fn voices(&self) -> impl Iterator<Item = &str> {
        self.voices.ids()
    }

    /// # Errors
    /// When the bundle has no voice `id`.
    pub fn voice(&self, id: &str) -> Result<&crate::voices::Voice, Error> {
        self.voices.find(id)
    }

    /// The text's ids.
    ///
    /// # Errors
    /// When a marker is misplaced or unknown, or the tokenizer fails.
    pub fn text_ids(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.text_rows.ids(&self.tokenizer, text)
    }

    /// The languages LACI guards (`Request::language`).
    pub fn laci_languages(&self) -> impl Iterator<Item = &str> {
        self.alignments.languages()
    }

    /// The steering bundle: its controls, and the voice designer's map from sliders to doses.
    pub fn steering(&self) -> &Steering {
        &self.steering
    }

    /// The short-text registry and its silence classifier.
    pub fn short_text(&self) -> &ShortText {
        &self.short_text
    }

    /// The speaker encoder's filterbanks of a clip, `frames × 80`.
    pub fn speaker_features(&mut self, samples: &[f32], rate: u32) -> Vec<f32> {
        self.speaker.features(samples, rate)
    }

    /// The speaker encoder's embedding of `features`.
    pub fn speaker_embedding(&self, features: &[f32]) -> Vec<f32> {
        self.speaker.embed(&self.team, features)
    }

    /// Every stage of the LM over `prompt` (its speaker row's raw embedding when it has one)
    /// and then `rows`, read in one call (`Lm::trace`).
    pub fn trace(&self, (prompt, embedding): (&Prompt, Option<&[f32]>), rows: &[Row]) -> Trace {
        let speaker = embedding.map(|embedding| self.lm.speaker_row(embedding));
        let mut read = prompt.rows.clone();
        read.extend_from_slice(rows);
        let traced = Rows {
            rows: &read,
            ..prompt_rows(prompt, speaker.as_deref())
        };
        self.lm.trace(&self.team, &traced)
    }

    /// `rows` read one at a time after `prompt` (its speaker embedding when it has one, before
    /// the controls move it), a check against the reference: each row's logits, and its reading
    /// under LACI's probe when `stepwise` asks for it.
    ///
    /// # Errors
    /// When the bundle has no alignment heads for the language, or the controls break a rule.
    pub fn read_stepwise(
        &mut self,
        (prompt, embedding): (&Prompt, Option<&[f32]>),
        rows: &[Row],
        stepwise: &Stepwise,
    ) -> Result<StepTrace, Error> {
        let speaking = embedding.map_or(Speaking::Recording, |_| Speaking::Embedding);
        let steering = self
            .steering
            .resolve(stepwise.controls, speaking, Schedule::default())?;
        let mut guard = stepwise
            .laci
            .map(|(language, center)| self.probe_guard(prompt, (language, center), rows.len()))
            .transpose()?;
        let moved = embedding.map(|embedding| steering.moved(embedding));
        let speaker = moved
            .as_deref()
            .map(|embedding| self.lm.speaker_row(embedding));
        let read = prompt_rows(prompt, speaker.as_deref());
        self.lm
            .prefill(&self.team, &mut self.reader, (&mut self.take, &read));
        let (mut readings, mut logits, mut deltas) = (Vec::new(), Vec::new(), Vec::new());
        for (index, row) in rows.iter().enumerate() {
            let rows = Rows {
                rows: std::slice::from_ref(row),
                first: prompt.rows.len() + index,
                speaker: None,
                conditions: None,
            };
            steering.deltas(index + 1, &mut deltas);
            let extras = Extras {
                deltas: &deltas,
                ..guard.as_ref().map_or(Extras::NONE, Guard::extras)
            };
            self.lm
                .step(&self.team, &self.reader, &[(&self.take, rows, extras)]);
            if let Some(guard) = &mut guard {
                guard.read(&self.lm, (&self.take, &self.reader));
                readings.extend(guard.reading());
            }
            logits.extend_from_slice(self.take.logits());
        }
        Ok(StepTrace {
            embedding: moved,
            readings,
            logits,
        })
    }

    /// A guard probing `language` over a take of `prompt`, every probed head masked around
    /// `center` when given.
    fn probe_guard(
        &self,
        prompt: &Prompt,
        (language, center): (&str, Option<usize>),
        rows: usize,
    ) -> Result<Guard, Error> {
        let heads = self.alignments.heads(language).ok_or_else(|| {
            Error::Request(format!("no LACI alignment heads for language {language:?}"))
        })?;
        let mut guard = Guard::new(heads, (prompt, 0), (0, rows), None);
        if let Some(center) = center {
            guard.hold_at(center);
        }
        Ok(guard)
    }

    /// Starts a take; `clip` (mono samples and their rate) when the request clones it.
    ///
    /// # Errors
    /// When the request breaks a rule: an empty text, a misplaced marker, a condition or a
    /// setting out of range, a voice that is not the bundle's, a clip missing or given in vain,
    /// LACI with guidance or for a language without alignment heads.
    pub fn start(&mut self, request: &Request, clip: Option<(&[f32], u32)>) -> Result<Plan, Error> {
        self.job = None;
        self.frames.clear();
        check(request)?;
        let speaking = request.speaker.speaking();
        let steering = self
            .steering
            .resolve(&request.controls, speaking, request.schedule)?;
        let guided = request.speaker_cfg_scale != 1.0 || request.controls_cfg_scale != 1.0;
        let (text, start) = text_of(request);
        let short = if guided {
            None
        } else {
            self.short_prompt(&text, &request.language)?
        };
        let ids = self.text_ids(
            short
                .as_ref()
                .map_or(text.as_str(), |(full, _)| full.as_str()),
        )?;
        let silence = silence_frames(request.silence_prefill_frames, start)?;
        let (speaker, embedding, reference) = self.speaker_inputs(request, clip.is_some())?;
        let conditioning = Conditioning {
            speaker,
            buckets: buckets(request)?,
            silence,
        };
        let prompt = Prompt::new(&ids, &conditioning);
        let frames = frames_of(request, reference.as_deref(), silence);
        let max_rows = max_rows(request, &prompt)?;
        let filler = short.map(|(_, filler)| (self.short_text.clone(), filler));
        let guard = self.guard(request, (&prompt, silence), (max_rows, filler))?;
        let twin = twin(request, &prompt, (speaking, steering.steers()))?;
        let plan = Plan {
            prompt_rows: prompt.rows.len(),
            max_frames: max_rows,
            leading_frames: frames.leading(),
            guided: twin.is_some(),
        };
        self.job = Some(Job {
            stage: if clip.is_some() {
                Stage::Embed
            } else {
                Stage::Prefill
            },
            twin,
            steering,
            deltas: Vec::new(),
            prompt,
            settings: request.sampling,
            embedding,
            clip: clip.map(|(samples, rate)| (samples.to_vec(), rate)),
            sampler: Sampler::new(request.sampling, request.seed),
            history: Vec::new(),
            drawn: 0,
            max_rows,
            end: End::default(),
            frames,
            guard,
        });
        Ok(plan)
    }

    /// A short text's prompt text (the text, the pause marker, the language's filler) and the
    /// text-span index of the filler's first token (`zonos3.tts.short_text.prompt`): for a text
    /// without markers of at most a few words and tokens, in a language with a filler and
    /// alignment heads; `None` for any other.
    fn short_prompt(&self, text: &str, language: &str) -> Result<Option<(String, usize)>, Error> {
        let registry = &self.short_text;
        let Some(filler) = registry.filler(language) else {
            return Ok(None);
        };
        if self.alignments.heads(language).is_none()
            || text.chars().any(|character| MARKERS.contains(&character))
        {
            return Ok(None);
        }
        let tokens = self.text_ids(text)?.len() - 2;
        let filler_tokens = self.text_ids(filler)?.len() - 2;
        if !registry.is_short(text.split_whitespace().count(), tokens, filler_tokens) {
            return Ok(None);
        }
        let full = format!("{text}{}{filler}", registry.pause_marker());
        let ids = self.text_ids(&full)?;
        // The begin, the text's tokens and the pause; then the filler's first token that is not
        // whitespace alone.
        let mut first = tokens + 2;
        if self
            .tokenizer
            .decode(&ids[first..=first])?
            .trim()
            .is_empty()
        {
            first += 1;
        }
        Ok(Some((full, first)))
    }

    /// The take's LACI guard: when the request asks for it, or for a short text.
    fn guard(
        &self,
        request: &Request,
        (prompt, silence): (&Prompt, usize),
        (max_rows, short): (usize, Option<guard::Short>),
    ) -> Result<Option<Guard>, Error> {
        if !request.laci && short.is_none() {
            return Ok(None);
        }
        if request.speaker_cfg_scale != 1.0 || request.controls_cfg_scale != 1.0 {
            return Err(Error::Request(
                "LACI needs speaker_cfg_scale = controls_cfg_scale = 1".into(),
            ));
        }
        let heads = self.alignments.heads(&request.language).ok_or_else(|| {
            Error::Request(format!(
                "no LACI alignment heads for language {:?}",
                request.language
            ))
        })?;
        let shape = (request.seed, max_rows);
        Ok(Some(Guard::new(heads, (prompt, silence), shape, short)))
    }

    /// The prompt's speaker, the raw embedding of its row (a clip's comes later), the
    /// reference frames.
    #[expect(
        clippy::type_complexity,
        reason = "the three parts of one speaker, used once"
    )]
    fn speaker_inputs<'call>(
        &'call self,
        request: &'call Request,
        has_clip: bool,
    ) -> Result<(PromptSpeaker<'call>, Option<Vec<f32>>, Option<Vec<Frame>>), Error> {
        if has_clip != matches!(request.speaker, Voice::Clip) {
            return Err(Error::Request(
                "a clip goes with the speaker kind \"clip\", only".into(),
            ));
        }
        Ok(match &request.speaker {
            Voice::Default { id, mode } => {
                let voice = self.voices.find(id)?;
                match mode {
                    Mode::Reference => {
                        let frames = &voice.frames[..voice.frames.len().min(MAX_REFERENCE_FRAMES)];
                        (
                            PromptSpeaker::Reference(frames),
                            None,
                            Some(frames.to_vec()),
                        )
                    }
                    Mode::Embedding => (
                        PromptSpeaker::Embedding,
                        Some(voice.embedding.clone()),
                        None,
                    ),
                }
            }
            Voice::Embedding { values } => {
                if values.len() != crate::model::SPEAKER_WIDTH {
                    return Err(Error::Request(format!(
                        "a speaker embedding has {} values",
                        crate::model::SPEAKER_WIDTH
                    )));
                }
                (PromptSpeaker::Embedding, Some(values.clone()), None)
            }
            Voice::Clip => (PromptSpeaker::Embedding, None, None),
            Voice::Codes { frames } => {
                if frames.iter().flatten().any(|&code| code as usize >= CODES) {
                    return Err(Error::Request(format!("every code is below {CODES}")));
                }
                let frames = &frames[..frames.len().min(MAX_REFERENCE_FRAMES)];
                (
                    PromptSpeaker::Reference(frames),
                    None,
                    Some(frames.to_vec()),
                )
            }
            Voice::None => (PromptSpeaker::None, None, None),
        })
    }

    /// Runs the next stage: the clip's embedding, the prompt, or one row.
    ///
    /// # Errors
    /// When no take is in progress.
    pub fn step(&mut self) -> Result<Progress, Error> {
        let mut job = self
            .job
            .take()
            .ok_or_else(|| Error::Request("no take in progress".into()))?;
        let stage = job.stage;
        let done = match stage {
            Stage::Embed => {
                let (samples, rate) = job.clip.take().expect("an embed stage has its clip");
                let features = self.speaker.features(&samples, rate);
                job.embedding = Some(self.speaker.embed(&self.team, &features));
                job.stage = Stage::Prefill;
                false
            }
            Stage::Prefill => {
                self.prefill(&job);
                job.stage = Stage::Speak;
                false
            }
            Stage::Speak | Stage::Decode => self.speak(&mut job),
        };
        let progress = Progress {
            stage: stage.name(),
            rows: job.history.len(),
            frames: self.frames.len(),
            done,
        };
        if !done {
            self.job = Some(job);
        }
        Ok(progress)
    }

    /// The frames completed since the last call, to decode in order.
    pub fn frames(&mut self) -> Vec<Frame> {
        std::mem::take(&mut self.frames)
    }

    fn prefill(&mut self, job: &Job) {
        let speaker = job
            .embedding
            .as_deref()
            .map(|embedding| self.lm.speaker_row(&job.steering.moved(embedding)));
        let read = prompt_rows(&job.prompt, speaker.as_deref());
        self.lm
            .prefill(&self.team, &mut self.reader, (&mut self.take, &read));
        if let Some(twin) = &job.twin {
            let read = match &twin.guidance {
                Guidance::Speaker(prompt) => prompt_rows(prompt, None),
                Guidance::Controls => read,
            };
            self.lm
                .prefill(&self.team, &mut self.reader, (&mut self.twin, &read));
        }
    }

    /// One row: drawn from the logits (guided by the twin's), its frames handed out, and read
    /// unless it ends the take; returns whether it did.
    fn speak(&mut self, job: &mut Job) -> bool {
        let row = self.draw(job);
        let attempt = job.drawn;
        job.drawn += 1;
        job.history.push(row);
        let stopped = job.guard.as_mut().is_some_and(Guard::observe);
        let mut finished = stopped || job.drawn == job.max_rows;
        if job.end.frame.is_none()
            && let Some(last) = row.iter().rposition(|&code| code == END_OF_AUDIO)
        {
            job.end = End {
                frame: Some(attempt.saturating_sub(last)),
                countdown: CODEBOOKS + 1,
            };
        }
        if job.end.frame.is_some() {
            job.end.countdown -= 1;
            finished |= job.end.countdown == 0;
        }
        let read = stream_row(row);
        let Some(guard) = &mut job.guard else {
            self.frames.extend(job.frames.push(row, job.end.frame));
            if finished {
                self.frames.extend(job.frames.finish());
                return true;
            }
            self.read(job, read, attempt);
            return false;
        };
        guard.append(read, job.end.frame);
        if finished {
            return self.finish_attempt(job);
        }
        for committed in guard.drain() {
            self.frames.extend(job.frames.push(audio(committed), None));
        }
        self.read(job, read, attempt);
        false
    }

    /// The next row's codes from the last row's logits, guided by the twin's, with LACI's stop
    /// boost; padded where the prompt leaves the delay pattern's start to the take.
    fn draw(&mut self, job: &mut Job) -> Frame {
        let logits = &mut self.logits;
        logits.clear();
        logits.extend_from_slice(self.take.logits());
        if let Some(Twin { scale, .. }) = &job.twin {
            for (logit, unconditional) in logits.iter_mut().zip(self.twin.logits()) {
                *logit = unconditional + scale * (*logit - unconditional);
            }
        }
        let boost = job.guard.as_ref().map_or(0.0, Guard::stop_boost);
        let mut row = job.sampler.draw(logits, &job.history, boost);
        if !job.prompt.ends_with_audio() && job.drawn < CODEBOOKS - 1 {
            row[job.drawn + 1..].fill(AUDIO_PAD);
        }
        row
    }

    /// `row`, the attempt's `attempt`-th, read by the take (and its twin), with LACI's extras
    /// and reading.
    fn read(&mut self, job: &mut Job, row: Row, attempt: usize) {
        let take_rows = Rows {
            rows: std::slice::from_ref(&row),
            first: job.prompt.rows.len() + attempt,
            speaker: None,
            conditions: None,
        };
        job.steering.deltas(job.history.len(), &mut job.deltas);
        let extras = Extras {
            deltas: &job.deltas,
            ..job.guard.as_ref().map_or(Extras::NONE, Guard::extras)
        };
        match &job.twin {
            Some(twin) => {
                let twin_rows = Rows {
                    first: twin.prompt(&job.prompt).rows.len() + attempt,
                    ..take_rows
                };
                let steps = [
                    (&self.take, take_rows, extras),
                    (&self.twin, twin_rows, Extras::NONE),
                ];
                self.lm.step(&self.team, &self.reader, &steps);
            }
            None => self
                .lm
                .step(&self.team, &self.reader, &[(&self.take, take_rows, extras)]),
        }
        if let Some(guard) = &mut job.guard {
            guard.read(&self.lm, (&self.take, &self.reader));
        }
    }

    /// The attempt ended under LACI: a rollback reads its continuation from row 0 under its new
    /// seed (false), or the final take's last rows are handed out (true).
    fn finish_attempt(&mut self, job: &mut Job) -> bool {
        let guard = job.guard.as_mut().expect("an attempt is LACI's");
        let Some(continuation) = guard.finish_attempt() else {
            let (rows, end) = guard.drain_final();
            for row in rows {
                self.frames.extend(job.frames.push(audio(&row), end));
            }
            self.frames.extend(job.frames.finish());
            return true;
        };
        job.prompt.rows = guard.continued(continuation.rows);
        job.history.truncate(continuation.history_rows);
        job.sampler = Sampler::new(job.settings, continuation.seed);
        job.drawn = 0;
        job.max_rows = continuation.max_rows;
        job.end = End::default();
        self.prefill(job);
        false
    }
}

/// How `SpeechEngine::read_stepwise` reads its rows.
pub struct Stepwise<'call> {
    /// LACI's probe of a language, with every probed head masked around a text token when given.
    pub laci: Option<(&'call str, Option<usize>)>,
    pub controls: &'call BTreeMap<String, f32>,
}

/// Rows read one at a time, as `SpeechEngine::read_stepwise` gives them: the speaker embedding
/// the controls moved, each row's reading under LACI's probe (its text token and centroid) and
/// its softcapped logits, row after row.
pub struct StepTrace {
    pub embedding: Option<Vec<f32>>,
    pub readings: Vec<(usize, f64)>,
    pub logits: Vec<f32>,
}

/// A drawn row as the LM reads it: its codes and the text's padding.
fn stream_row(row: Frame) -> Row {
    let mut read = [0; prompt::COLUMNS];
    read[..CODEBOOKS].copy_from_slice(&row);
    read[CODEBOOKS] = crate::model::TEXT_PAD;
    read
}

/// A stream row's audio columns.
fn audio(row: &Row) -> Frame {
    std::array::from_fn(|codebook| row[codebook])
}

/// The text to read, the start marker in front where the request asks for it, and whether it
/// starts with one.
fn text_of(request: &Request) -> (String, bool) {
    let marked = request.text.starts_with(START_MARKER);
    if request.start_immediately && !marked {
        return (format!("{START_MARKER}{}", request.text), true);
    }
    (request.text.clone(), marked)
}

/// The rows the take may draw: the request's cap within what the context leaves after `prompt`.
fn max_rows(request: &Request, prompt: &Prompt) -> Result<usize, Error> {
    let capacity = MAX_ROWS.saturating_sub(prompt.rows.len());
    if capacity == 0 {
        return Err(Error::Request(
            "the prompt fills the model's context".into(),
        ));
    }
    Ok(request.max_frames.unwrap_or(capacity).clamp(1, capacity))
}

/// The take's CFG twin: the speaker twin (`zonos3.speaker_cfg`) when speaker guidance is asked
/// for, else the controls twin (the take read without its hidden controls) when controls guidance
/// is and hidden controls steer a voice by its embedding; one at most.
fn twin(
    request: &Request,
    prompt: &Prompt,
    (speaking, steers): (Speaking, bool),
) -> Result<Option<Twin>, Error> {
    let (speaker, controls) = (request.speaker_cfg_scale, request.controls_cfg_scale);
    if speaker != 1.0 && controls != 1.0 {
        return Err(Error::Request(
            "speaker and controls CFG cannot be combined".into(),
        ));
    }
    if speaker != 1.0 {
        return Ok(Some(Twin {
            scale: speaker,
            guidance: Guidance::Speaker(prompt.twin()),
        }));
    }
    let guided = controls != 1.0 && steers && speaking == Speaking::Embedding;
    Ok(guided.then_some(Twin {
        scale: controls,
        guidance: Guidance::Controls,
    }))
}

/// The request's rules that need nothing of the bundle: a text, a speaker for guidance, the
/// stream's codebooks in range.
fn check(request: &Request) -> Result<(), Error> {
    if request.text.trim().is_empty() {
        return Err(Error::Request("the text to speak is empty".into()));
    }
    if request.speaker_cfg_scale != 1.0 && matches!(request.speaker, Voice::None) {
        return Err(Error::Request("speaker CFG needs a speaker prompt".into()));
    }
    if !(1..=CODEBOOKS).contains(&request.stream_codebooks) {
        return Err(Error::Request(format!(
            "stream_codebooks takes 1 to {CODEBOOKS}"
        )));
    }
    Ok(())
}

/// The rows the LM reads of `prompt`, its speaker row replaced by `speaker` (the projected
/// embedding) when it has one.
pub fn prompt_rows<'prompt>(
    prompt: &'prompt Prompt,
    speaker: Option<&'prompt [f32]>,
) -> Rows<'prompt> {
    Rows {
        rows: &prompt.rows,
        first: 0,
        speaker: prompt.speaker_row.zip(speaker),
        conditions: Some((prompt.condition_row, prompt.buckets)),
    }
}

/// The take's frames as its stream hands them out: after the silence prefill's, and the
/// reference's tail as context where the request asks for it.
fn frames_of(request: &Request, reference: Option<&[Frame]>, silence: usize) -> Frames {
    let context = match (reference, request.decode_context) {
        (Some(frames), true) => {
            let wanted = request.decode_context_frames.unwrap_or(CONTEXT_FRAMES);
            frames[frames.len() - wanted.min(frames.len())..].to_vec()
        }
        _ => Vec::new(),
    };
    let prefill: Vec<Frame> = prompt::silence_rows(silence)
        .iter()
        .map(|row| std::array::from_fn(|codebook| row[codebook]))
        .collect();
    let early = (request.stream_codebooks, request.stream_codebooks_scope);
    Frames::new(&prefill, early, context)
}

/// The silence prefill's frames: the request's (at most `MAX_SILENCE_FRAMES`), else none with a
/// start marker and `SILENCE_FRAMES` without.
fn silence_frames(requested: Option<usize>, start: bool) -> Result<usize, Error> {
    match requested {
        Some(frames) if frames > MAX_SILENCE_FRAMES => Err(Error::Request(format!(
            "silence_prefill_frames takes 0 to {MAX_SILENCE_FRAMES}"
        ))),
        Some(frames) => Ok(frames),
        None if start => Ok(0),
        None => Ok(SILENCE_FRAMES),
    }
}

/// Each condition row's bucket: the request's id, else its value's bucket, else the unknown one.
fn buckets(request: &Request) -> Result<[usize; CONDITIONS.len()], Error> {
    for name in request
        .condition_buckets
        .keys()
        .chain(request.condition_values.keys())
    {
        if !CONDITIONS.iter().any(|condition| condition.name == name) {
            return Err(Error::Request(format!("no condition {name:?}")));
        }
    }
    let mut buckets = [0; CONDITIONS.len()];
    for (bucket, condition) in buckets.iter_mut().zip(&CONDITIONS) {
        *bucket = match (
            request.condition_buckets.get(condition.name),
            request.condition_values.get(condition.name),
        ) {
            (Some(&id), _) if id <= condition.buckets() => id,
            (Some(_), _) => {
                return Err(Error::Request(format!(
                    "condition {} takes buckets 0 to {} (the last unknown)",
                    condition.name,
                    condition.buckets()
                )));
            }
            (None, Some(&value)) => condition.bucket(value),
            (None, None) => condition.buckets(),
        };
    }
    Ok(buckets)
}
