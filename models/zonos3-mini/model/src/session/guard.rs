//! A take under LACI (`laci`), as `zonos3.reference.synth._laci` drives `LaciSession`: after every
//! decode row's forward the probed heads' attention over the prompt's text gives the reading (its
//! argmax and its centroid), which the session observes when the next row is drawn; rows go to
//! the stream as the session commits them; a failure ends the attempt, whose continuation is read
//! again from row 0 (the prompt without its silence prefill, then the stream's rows kept).

use std::ops::Range;

use blocks::hybrid::routed::{Extras, Head, HeadMask};

use crate::laci::Heads;
use crate::laci::session::{Continuation, Handout, Mask, Probe, Session};
use crate::laci::short_text::ShortText;
use crate::lm::{Lm, Reader, Sequence};
use crate::model::CODEBOOKS;
use crate::prompt::{Prompt, Row};

/// A reading's floor of attention mass, below which its centroid is taken over 1e-30.
const MASS_FLOOR: f32 = 1e-30;

pub(super) struct Guard {
    session: Session,
    probe: Probe,
    /// Every probed (layer, head), as the stack takes them.
    heads: Vec<Head>,
    /// The probe's masks as the stack takes them.
    masks: Vec<HeadMask>,
    /// The prompt's text rows.
    text: Range<usize>,
    /// The prompt's rows before its silence prefill.
    template: Vec<Row>,
    /// The last forward's reading: its text token and centroid.
    reading: Option<(usize, f64)>,
    steps: usize,
    scores: Vec<f32>,
    sums: Vec<f32>,
}

/// A short text's cut: the registry and the text-span index of the filler's first token.
pub(super) type Short = (ShortText, usize);

impl Guard {
    /// A take of `prompt`, whose last `silence` rows are the silence prefill, under `heads`.
    pub(super) fn new(
        heads: &Heads,
        (prompt, silence): (&Prompt, usize),
        (seed, max_rows): (u64, usize),
        short: Option<Short>,
    ) -> Self {
        let split = prompt.rows.len() - silence;
        let text = prompt.text_span();
        let session = Session::new(
            heads.clone(),
            prompt.rows[split..].to_vec(),
            (seed, max_rows, CODEBOOKS),
            Handout::AsCommitted,
            short,
        );
        let probed = heads.heads.iter().map(|head| Head {
            layer: head.layer,
            head: head.head,
        });
        Self {
            probe: Probe {
                text_len: text.len(),
                mask: None,
                stop: false,
            },
            heads: probed.collect(),
            masks: Vec::new(),
            sums: vec![0.0; text.len()],
            text,
            template: prompt.rows[..split].to_vec(),
            session,
            reading: None,
            steps: 0,
            scores: Vec::new(),
        }
    }

    /// The next decode row's extras: the probed heads, and the masks while on probation.
    pub(super) fn extras(&self) -> Extras<'_> {
        Extras {
            probe: &self.heads,
            masks: &self.masks,
            deltas: &[],
        }
    }

    /// Every probed head masked to its ACI window around text token `center` (a check against the
    /// reference).
    pub(super) fn hold_at(&mut self, center: usize) {
        let center = center as isize;
        let windows = self.session.heads().heads.iter().map(|head| {
            let radius = head.radius as isize;
            (
                (head.layer, head.head),
                (center - radius + 1, center + radius - 1),
            )
        });
        self.masks = masks(Some(&windows.collect()), &self.text);
    }

    /// The last forward's reading: its text token and centroid.
    pub(super) fn reading(&self) -> Option<(usize, f64)> {
        self.reading
    }

    pub(super) fn stop_boost(&self) -> f32 {
        self.session.stop_boost()
    }

    /// The reading of the row `sequence` just read: the probed heads' attention over the text
    /// summed, its argmax (the first) and its centroid.
    pub(super) fn read(&mut self, lm: &Lm, (sequence, reader): (&Sequence, &Reader)) {
        let extras = Extras {
            probe: &self.heads,
            masks: &self.masks,
            deltas: &[],
        };
        let scratch = (&mut self.scores, self.sums.as_mut_slice());
        lm.readout((sequence, reader), (&extras, self.text.clone()), scratch);
        let mut best = 0;
        for (index, &mass) in self.sums.iter().enumerate() {
            if mass > self.sums[best] {
                best = index;
            }
        }
        let total: f32 = self.sums.iter().sum();
        let weighted: f32 = self
            .sums
            .iter()
            .enumerate()
            .map(|(index, mass)| index as f32 * mass)
            .sum();
        self.reading = Some((best, f64::from(weighted / total.max(MASS_FLOOR))));
    }

    /// A row was drawn: the session observes the reading before it (none before the attempt's
    /// first forward); returns whether the attempt stops after this row.
    pub(super) fn observe(&mut self) -> bool {
        if let Some(reading) = self.reading.take() {
            self.steps += 1;
            if !self.probe.stop {
                self.session.observe(&mut self.probe, self.steps, reading);
                self.masks = masks(self.probe.mask.as_ref(), &self.text);
            }
        }
        self.probe.stop
    }

    /// The drawn row and the attempt's end-of-audio frame (counted in its own rows) once drawn.
    pub(super) fn append(&mut self, row: Row, end: Option<usize>) {
        self.session.append(row, end);
    }

    /// The rows the session committed since the last call.
    pub(super) fn drain(&mut self) -> &[Row] {
        self.session.drain()
    }

    /// The attempt ended: the continuation to read, or `None` when the take is final.
    pub(super) fn finish_attempt(&mut self) -> Option<Continuation> {
        let continuation = self.session.finish_attempt()?;
        self.probe = Probe {
            text_len: self.text.len(),
            mask: self.session.probe_mask(),
            stop: false,
        };
        self.masks = masks(self.probe.mask.as_ref(), &self.text);
        self.reading = None;
        self.steps = 0;
        Some(continuation)
    }

    /// A continuation's prompt rows: the template, then the stream's first `rows` rows (the
    /// silence prefill's, then the generated rows kept).
    pub(super) fn continued(&self, rows: usize) -> Vec<Row> {
        let mut prompt = self.template.clone();
        prompt.extend_from_slice(&self.session.stream[..rows]);
        prompt
    }

    /// The final take's rows not handed out yet, and its end-of-audio frame.
    pub(super) fn drain_final(&mut self) -> (Vec<Row>, Option<usize>) {
        let end = self.session.end_frame();
        (self.session.drain_final().to_vec(), end)
    }
}

/// The probe's windows as masks over the text rows `text`: each head's window of text tokens
/// clipped to the text (`zonos3.tts.probe.clip_window`), the rest of the text left out.
fn masks(mask: Option<&Mask>, text: &Range<usize>) -> Vec<HeadMask> {
    let last = text.len() as isize - 1;
    let windows = mask.into_iter().flatten();
    windows
        .map(|&((layer, head), (low, high))| {
            let low = low.clamp(0, last);
            let high = high.max(low).min(last);
            HeadMask {
                head: Head { layer, head },
                span: text.clone(),
                kept: text.start + low as usize..text.start + high as usize + 1,
            }
        })
        .collect()
}
