//! One take under LACI (`zonos3.tts.laci.LaciSession`): its stream of rows (the prefill rows,
//! then the generated ones), its detector, its retries and the ACI probation after one.
//!
//! Per attempt: `probe_mask` for the attempt's reads; `observe` after every decode row with the
//! reading; `append` for every row the attempt draws, then `drain` for the rows that became
//! final; `finish_attempt` when the attempt ends, which returns the continuation to regenerate
//! from, or `None` when the take is final (then `drain_final`, `end_frame`, `record`).

use serde::Serialize;

use super::detector::{AciCenter, Detector, Failure, Kind, ROLLBACK_MARGIN};
use super::short_text::{Cut, ShortCut, ShortText};
use super::{Heads, MAX_RETRIES, STOP_BOOST, STOP_BOOST_DELAY};
use crate::prompt::Row;

/// Each masked head (layer, head) and its inclusive window of text tokens, in the heads' order.
pub type Mask = Vec<((usize, usize), (isize, isize))>;

/// What the probe of the attempt's reads asks for and is told.
pub struct Probe {
    pub text_len: usize,
    pub mask: Option<Mask>,
    /// The attempt stops after this row.
    pub stop: bool,
}

/// A rollback's regeneration: the stream's rows to keep (the prefill rows and the generated rows
/// before the rollback), under a new seed and the frames left.
#[derive(Debug, Clone, PartialEq)]
pub struct Continuation {
    pub rows: usize,
    pub history_rows: usize,
    pub seed: u64,
    pub max_rows: usize,
}

/// How the take ended, and its stream row of the end of audio when it has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    TextDone(usize),
    EndOfAudio(usize),
    MaxRows,
    ShortText(usize),
    ShortTextForced(usize),
}

impl End {
    pub fn name(self) -> &'static str {
        match self {
            Self::TextDone(_) => "text_done",
            Self::EndOfAudio(_) => "eos",
            Self::MaxRows => "max_tokens",
            Self::ShortText(_) => "short_text",
            Self::ShortTextForced(_) => "short_text_forced",
        }
    }

    pub fn row(self) -> Option<usize> {
        match self {
            Self::TextDone(row)
            | Self::EndOfAudio(row)
            | Self::ShortText(row)
            | Self::ShortTextForced(row) => Some(row),
            Self::MaxRows => None,
        }
    }
}

/// When rows go downstream: as the session commits them (a streamed take), or all at the end (a
/// take decoded whole).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handout {
    AsCommitted,
    AtEnd,
}

/// One failure as the take's record lists it.
#[derive(Debug, Clone, Serialize)]
pub struct FailureRecord {
    pub kind: &'static str,
    pub detect_row: usize,
    pub onset_row: usize,
    pub rollback_row: usize,
    pub clamped: bool,
    pub bin: usize,
    pub frontier: usize,
    pub retry_seed: Option<u64>,
    pub ignored: bool,
}

/// The take's record: its attempts, how it ended and its failures.
#[derive(Debug, Clone, Serialize)]
pub struct Record {
    pub attempts: usize,
    pub capped: bool,
    pub end: &'static str,
    pub text_len: usize,
    pub n_bins: usize,
    pub final_rows: usize,
    pub final_eos_row: Option<usize>,
    pub generated_total: usize,
    pub pace_tok: Option<f64>,
    pub heads: Vec<(usize, usize)>,
    pub failures: Vec<FailureRecord>,
}

pub struct Session {
    heads: Heads,
    prefill: usize,
    seed: u64,
    max_rows: usize,
    codebooks: usize,
    handout: Handout,
    pub stream: Vec<Row>,
    attempt_start: usize,
    emitted: usize,
    detector: Option<Detector>,
    text_len: usize,
    attempts: usize,
    failures: Vec<FailureRecord>,
    ignored: Vec<(Kind, usize, usize)>,
    probation: Option<(Failure, AciCenter)>,
    pending: Option<Failure>,
    text_done: bool,
    end_row: Option<usize>,
    generated_total: usize,
    end: Option<End>,
    short: Option<ShortCut>,
    short_retries: usize,
}

impl Session {
    /// A take that opens with the rows `prefill` (codec silence), a short text's cut when
    /// `short` gives its filler's first token.
    pub fn new(
        heads: Heads,
        prefill: Vec<Row>,
        (seed, max_rows, codebooks): (u64, usize, usize),
        handout: Handout,
        short: Option<(ShortText, usize)>,
    ) -> Self {
        Self {
            heads,
            prefill: prefill.len(),
            seed,
            max_rows,
            codebooks,
            handout,
            attempt_start: prefill.len(),
            stream: prefill,
            emitted: 0,
            detector: None,
            text_len: 0,
            attempts: 0,
            failures: Vec::new(),
            ignored: Vec::new(),
            probation: None,
            pending: None,
            text_done: false,
            end_row: None,
            generated_total: 0,
            end: None,
            short: short.map(|(text, filler)| ShortCut::new(text, filler, codebooks)),
            short_retries: 0,
        }
    }

    pub fn prefill_rows(&self) -> usize {
        self.prefill
    }

    fn window(&self, center: usize) -> Mask {
        let center = center as isize;
        let windows = self.heads.heads.iter().map(|head| {
            let radius = head.radius as isize;
            (
                (head.layer, head.head),
                (center - radius + 1, center + radius - 1),
            )
        });
        windows.collect()
    }

    /// The next attempt's masks: the ACI windows around the probation's centre, else none.
    pub fn probe_mask(&self) -> Option<Mask> {
        self.probation
            .as_ref()
            .map(|(_, center)| self.window(center.center))
    }

    /// The logit the sampler adds to the end of audio in every codebook for the next row: the
    /// boost once the text is done and `STOP_BOOST_DELAY` rows followed.
    pub fn stop_boost(&self) -> f32 {
        let Some(done) = self.detector.as_ref().and_then(Detector::done_row) else {
            return 0.0;
        };
        if self.stream.len() < done + STOP_BOOST_DELAY {
            return 0.0;
        }
        STOP_BOOST
    }

    /// One decode row of the attempt, its `step`-th: the reading at text token `position`,
    /// centroid `centroid`.
    pub fn observe(&mut self, probe: &mut Probe, step: usize, (position, centroid): (usize, f64)) {
        let row = self.attempt_start + step;
        let (prior, prefill) = (self.heads.frames_per_token, self.prefill);
        self.text_len = probe.text_len;
        let detector = self
            .detector
            .get_or_insert_with(|| Detector::new(probe.text_len, prior, prefill));
        let frontier = detector.frontier();
        let held = self
            .probation
            .as_mut()
            .map(|(failure, center)| (center.update(centroid), frontier > failure.frontier));
        if let Some((center, passed)) = held {
            probe.mask = (!passed).then(|| self.window(center));
            if passed {
                self.probation = None;
            }
        }
        let detector = self.detector.as_mut().expect("set above");
        if let Some(failure) = detector.observe(row, position) {
            if self.attempts < MAX_RETRIES {
                self.pending = Some(failure);
                probe.stop = true;
                return;
            }
            self.ignore(failure);
        }
        if let Some(short) = &mut self.short {
            short.observe_reading(row - self.prefill, position);
            if short.decided().is_some() {
                probe.stop = true;
                return;
            }
        }
        let detector = self.detector.as_ref().expect("set above");
        // The rows the delayed codebooks of the last kept frame need, and a margin.
        if let Some(stop) = detector.stop_row()
            && row >= stop + self.codebooks + 2
        {
            self.text_done = true;
            probe.stop = true;
        }
    }

    fn ignore(&mut self, failure: Failure) {
        let key = (failure.kind, failure.bin, failure.onset_row);
        if !self.ignored.contains(&key) {
            self.ignored.push(key);
            self.failures.push(record(&failure, None, true, None));
        }
    }

    /// A row the attempt drew; `end_frame`, the attempt's aligned end of audio (counted in its
    /// own generated rows) once the model drew it.
    pub fn append(&mut self, row: Row, end_frame: Option<usize>) {
        self.stream.push(row);
        self.generated_total += 1;
        if let Some(frame) = end_frame {
            self.end_row = Some(self.attempt_start + frame);
        }
        if let Some(short) = &mut self.short {
            short.observe_row(&row);
        }
    }

    /// The stream rows below this go downstream: no rollback the detector can still report
    /// reaches them. The last row is always held back.
    fn commit_row(&self) -> usize {
        let rows = self.stream.len();
        if self.end.is_some() {
            return rows;
        }
        if self.handout == Handout::AtEnd || self.short.is_some() {
            return self.prefill;
        }
        let commit = if self.attempts >= MAX_RETRIES {
            rows
        } else {
            let end = self
                .end_row
                .unwrap_or_else(|| (rows + 1).saturating_sub(self.codebooks));
            let commit = end.saturating_sub(ROLLBACK_MARGIN).max(self.prefill);
            match &self.detector {
                Some(detector) => detector
                    .commit_row(rows)
                    .map_or(commit, |low| commit.min(low)),
                None => self.prefill,
            }
        };
        commit.min(rows.saturating_sub(1)).max(self.prefill)
    }

    /// The generated rows that became final since the last drain.
    pub fn drain(&mut self) -> &[Row] {
        let upto = self.commit_row();
        self.take(upto)
    }

    /// Every generated row not drained yet.
    pub fn drain_final(&mut self) -> &[Row] {
        self.take(self.stream.len())
    }

    fn take(&mut self, upto: usize) -> &[Row] {
        let start = self.prefill + self.emitted;
        let rows = &self.stream[start..upto.max(start)];
        self.emitted += rows.len();
        rows
    }

    /// The attempt ended: a continuation to regenerate from, or `None` when the take is final.
    pub fn finish_attempt(&mut self) -> Option<Continuation> {
        let failure = self.pending.take().or_else(|| self.failed_end());
        let failure = failure.or_else(|| self.short_run_on());
        let Some(failure) = failure.and_then(|failure| self.within_budget(failure)) else {
            self.end = Some(self.final_end());
            return None;
        };
        let resume = failure.rollback_row.max(self.prefill + self.emitted);
        self.attempts += 1;
        let seed = self.seed + 1000 * self.attempts as u64;
        self.failures
            .push(record(&failure, Some(seed), false, Some(resume)));
        self.stream.truncate(resume);
        let detector = self
            .detector
            .as_mut()
            .expect("a failure comes from a reading");
        detector.truncate(resume);
        if let Some(short) = &mut self.short {
            short.truncate(resume - self.prefill);
        }
        if failure.kind == Kind::ShortRunOn {
            self.short_retries += 1;
            self.probation = None;
        } else {
            let start = detector.last_position_before(resume);
            self.probation = Some((failure, AciCenter::new(start, self.text_len)));
        }
        self.text_done = false;
        self.end_row = None;
        self.attempt_start = resume;
        Some(Continuation {
            rows: resume,
            history_rows: resume - self.prefill,
            seed,
            max_rows: self.max_rows - (resume - self.prefill),
        })
    }

    /// A truncation of an attempt that drew the end of audio, unless the retries are spent (then
    /// recorded as ignored). A short text's filler is there to be cut: its end is not one.
    fn failed_end(&mut self) -> Option<Failure> {
        if self.short.is_some() {
            return None;
        }
        let failure = self.detector.as_ref()?.on_end(self.end_row?)?;
        if self.attempts >= MAX_RETRIES {
            self.ignore(failure);
            return None;
        }
        Some(failure)
    }

    /// `failure` when the frames left reach past its rollback; else it is recorded as ignored.
    fn within_budget(&mut self, failure: Failure) -> Option<Failure> {
        let resume = failure.rollback_row.max(self.prefill + self.emitted);
        if self.max_rows > resume - self.prefill {
            return Some(failure);
        }
        self.ignore(failure);
        None
    }

    pub fn heads(&self) -> &Heads {
        &self.heads
    }

    fn final_end(&self) -> End {
        if let Some(short) = &self.short
            && short.entered().is_some()
        {
            return self.short_end(short);
        }
        let detector = self.detector.as_ref();
        if self.text_done
            && let Some(stop) = detector.and_then(Detector::stop_row)
        {
            return End::TextDone(stop);
        }
        self.end_row.map_or(End::MaxRows, End::EndOfAudio)
    }

    /// A short text's run-on to retake as a fresh take while retries are left; one with the
    /// retries spent is recorded as ignored.
    fn short_run_on(&mut self) -> Option<Failure> {
        let short = self.short.as_ref()?;
        let Some(Cut::RunOn(entered)) = short.decided() else {
            return None;
        };
        let frontier = self.detector.as_ref().map_or(0, Detector::frontier);
        let failure = Failure {
            kind: Kind::ShortRunOn,
            detect_row: self.stream.len() - 1,
            onset_row: self.prefill + entered,
            rollback_row: self.prefill,
            bin: frontier,
            frontier,
        };
        if self.short_retries < short.max_retries() && self.attempts < MAX_RETRIES {
            return Some(failure);
        }
        self.ignore(failure);
        None
    }

    /// The end of a short text's take: the cut, else (a run-on, or a take that ended first) the
    /// frame where the reading reached the filler, within the complete frames and before any end
    /// of audio.
    fn short_end(&self, short: &ShortCut) -> End {
        if let Some(Cut::Cut(frames)) = short.decided() {
            return End::ShortText(self.prefill + frames);
        }
        let complete = (self.stream.len() + 1).saturating_sub(self.prefill + self.codebooks);
        let mut frames = short
            .entered()
            .expect("checked by the caller")
            .min(complete);
        if let Some(end) = self.end_row {
            frames = frames.min(end - self.prefill);
        }
        End::ShortTextForced(self.prefill + frames)
    }

    /// The final take's end of audio as an aligned frame of its generated rows; `None` when the
    /// take reached its frame budget.
    pub fn end_frame(&self) -> Option<usize> {
        self.end.and_then(End::row).map(|row| row - self.prefill)
    }

    pub fn end(&self) -> Option<End> {
        self.end
    }

    pub fn record(&self) -> Record {
        let end = self.end.expect("a record is of a final take");
        let detector = self.detector.as_ref();
        let final_rows = end.row().unwrap_or(self.stream.len()) - self.prefill;
        Record {
            attempts: self.attempts,
            capped: self.attempts >= MAX_RETRIES,
            end: end.name(),
            text_len: self.text_len,
            n_bins: detector.map_or(0, Detector::bins),
            final_rows,
            final_eos_row: end.row(),
            generated_total: self.generated_total,
            pace_tok: detector.map(Detector::pace),
            heads: self
                .heads
                .heads
                .iter()
                .map(|head| (head.layer, head.head))
                .collect(),
            failures: self.failures.clone(),
        }
    }
}

/// `failure` as the record lists it; `resume` is where the regeneration resumed, when it did.
fn record(
    failure: &Failure,
    retry_seed: Option<u64>,
    ignored: bool,
    resume: Option<usize>,
) -> FailureRecord {
    let rollback_row = resume.unwrap_or(failure.rollback_row);
    FailureRecord {
        kind: failure.kind.name(),
        detect_row: failure.detect_row,
        onset_row: failure.onset_row,
        rollback_row,
        clamped: rollback_row != failure.rollback_row,
        bin: failure.bin,
        frontier: failure.frontier,
        retry_seed,
        ignored,
    }
}
