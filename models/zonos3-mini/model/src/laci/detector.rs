//! The reading's failures (`zonos3.tts.laci.Detector`): fed one reading position per decode
//! row, it counts rows per bin of `BIN_TOKENS` text tokens, moves a frontier over the bins read
//! for their share, and reports a skip (a bin passed with too few rows), a hallucination (no
//! advance for too long) or, at the end of audio, a truncation (two or more bins unread).

/// Text tokens per bin.
pub const BIN_TOKENS: usize = 8;
/// A bin past the frontier becomes it once read for this share of its rows.
const COVER: f64 = 0.5;
/// A bin the frontier passes with less than this share of its rows was skipped.
const SKIP: f64 = 0.15;
/// No advance for this many bins at the pace (and at least `MIN_STALL_ROWS`) is a stall.
const STALL_BINS: f64 = 3.0;
const MIN_STALL_ROWS: usize = 45;
/// Rows the take runs on after the text is done.
pub const TAIL_ROWS: usize = 15;
/// A rollback goes back this many rows before a failure's onset.
pub const ROLLBACK_MARGIN: usize = 8;
/// The pace is the median over at most this many bins below the frontier, once there are
/// `WARMUP_BINS`; the prior before.
const PACE_WINDOW_BINS: usize = 16;
const WARMUP_BINS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Skip,
    Hallucination,
    Truncation,
    /// A short text's take that ran into its filler.
    ShortRunOn,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Skip => "skip",
            Self::Hallucination => "hallucination",
            Self::Truncation => "truncation",
            Self::ShortRunOn => "short_run_on",
        }
    }
}

/// A failure of the reading: where it was seen, where it began and where to regenerate from; the
/// bin it concerns and the frontier then.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Failure {
    pub kind: Kind,
    pub detect_row: usize,
    pub onset_row: usize,
    pub rollback_row: usize,
    pub bin: usize,
    pub frontier: usize,
}

pub struct Detector {
    text_len: usize,
    prior: f64,
    min_rollback_row: usize,
    bins: usize,
    observed: Vec<(usize, usize)>,
    /// Rows of the truncations whose row lies inside the observations kept.
    bumps: Vec<usize>,
    counts: Vec<usize>,
    first_row: Vec<Option<usize>>,
    frontier: usize,
    last_advance_row: Option<usize>,
    done_row: Option<usize>,
    /// The first row the reading was on the last text token.
    read_row: Option<usize>,
}

impl Detector {
    /// A detector of a text span of `text_len` tokens (BOS and EOS included) at a prior pace of
    /// `frames_per_token`, whose rollbacks never go below `min_rollback_row`.
    pub fn new(text_len: usize, frames_per_token: f64, min_rollback_row: usize) -> Self {
        let bins = text_len.div_ceil(BIN_TOKENS);
        Self {
            text_len,
            prior: frames_per_token,
            min_rollback_row,
            bins,
            observed: Vec::new(),
            bumps: Vec::new(),
            counts: vec![0; bins],
            first_row: vec![None; bins],
            frontier: 0,
            last_advance_row: None,
            done_row: None,
            read_row: None,
        }
    }

    fn reset(&mut self) {
        self.counts.fill(0);
        self.first_row.fill(None);
        self.frontier = 0;
        self.last_advance_row = None;
        self.done_row = None;
        self.read_row = None;
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    pub fn frontier(&self) -> usize {
        self.frontier
    }

    pub fn done_row(&self) -> Option<usize> {
        self.done_row
    }

    fn tokens(&self, bin: usize) -> usize {
        BIN_TOKENS.min(self.text_len - bin * BIN_TOKENS)
    }

    /// Rows per text token: the median over the bins below the frontier, or the prior.
    pub fn pace(&self) -> f64 {
        let low = self.frontier.saturating_sub(PACE_WINDOW_BINS);
        let mut rates: Vec<f64> = (low..self.frontier)
            .map(|bin| self.counts[bin] as f64 / self.tokens(bin) as f64)
            .collect();
        if rates.len() < WARMUP_BINS {
            return self.prior;
        }
        rates.sort_by(f64::total_cmp);
        let middle = rates.len() / 2;
        if rates.len() % 2 == 1 {
            rates[middle]
        } else {
            (rates[middle - 1] + rates[middle]) / 2.0
        }
    }

    fn share(&self, bin: usize) -> f64 {
        self.pace() * self.tokens(bin) as f64
    }

    /// The last position observed at a row below `row`; 0 if there is none.
    pub fn last_position_before(&self, row: usize) -> usize {
        let index = self.observed.partition_point(|&(seen, _)| seen < row);
        index.checked_sub(1).map_or(0, |last| self.observed[last].1)
    }

    pub fn stop_row(&self) -> Option<usize> {
        self.done_row.map(|row| row + TAIL_ROWS)
    }

    /// The lowest row any failure still to come can roll back to (observing rows from
    /// `next_row` on); `None` once the text is done, when none can.
    pub fn commit_row(&self, next_row: usize) -> Option<usize> {
        if self.done_row.is_some() {
            return None;
        }
        let stalled = self.last_advance_row.unwrap_or(next_row);
        let skipped = self.first_row.iter().skip(self.frontier + 2).flatten();
        let onset = skipped.fold(stalled.min(next_row), |low, &row| low.min(row));
        Some(self.rollback(onset))
    }

    fn rollback(&self, onset: usize) -> usize {
        onset
            .saturating_sub(ROLLBACK_MARGIN)
            .max(self.min_rollback_row)
    }

    /// The reading at `row` (rows strictly increasing) was text token `position`.
    pub fn observe(&mut self, row: usize, position: usize) -> Option<Failure> {
        self.observed.push((row, position));
        self.step(row, position)
    }

    fn step(&mut self, row: usize, position: usize) -> Option<Failure> {
        let bin = position / BIN_TOKENS;
        self.counts[bin] += 1;
        self.first_row[bin].get_or_insert(row);
        let mut last_advance = *self.last_advance_row.get_or_insert(row);
        if bin > self.frontier && self.counts[bin] as f64 >= COVER * self.share(bin) {
            if let Some(failure) = self.skipped(row, bin) {
                return Some(failure);
            }
            self.frontier = bin;
            last_advance = row;
            self.last_advance_row = Some(row);
        }
        if self.done_row.is_none() {
            let limit = (STALL_BINS * self.pace() * BIN_TOKENS as f64).max(MIN_STALL_ROWS as f64);
            if (row - last_advance) as f64 > limit {
                return Some(self.failure(Kind::Hallucination, row, last_advance));
            }
        }
        self.check_done(row, position);
        None
    }

    /// The first bin between the frontier and `bin` read for less than its share of rows.
    fn skipped(&self, row: usize, bin: usize) -> Option<Failure> {
        let skipped = (self.frontier + 1..bin)
            .find(|&passed| (self.counts[passed] as f64) < SKIP * self.share(passed))?;
        let onset = self.first_row[skipped + 1..]
            .iter()
            .flatten()
            .min()
            .copied()
            .expect("the bin just read has a first row");
        Some(Failure {
            kind: Kind::Skip,
            detect_row: row,
            onset_row: onset,
            rollback_row: self.rollback(onset),
            bin: skipped,
            frontier: bin,
        })
    }

    /// A failure of `kind` seen at `row`, begun at `onset`, at the first unread bin.
    fn failure(&self, kind: Kind, row: usize, onset: usize) -> Failure {
        Failure {
            kind,
            detect_row: row,
            onset_row: onset,
            rollback_row: self.rollback(onset),
            bin: self.frontier + 1,
            frontier: self.frontier,
        }
    }

    /// The text is done once the reading has reached its last token and the last bin is read for
    /// its share (with two bins the share alone, a pace prior, can call it a second early).
    fn check_done(&mut self, row: usize, position: usize) {
        if self.read_row.is_none() && position + 1 >= self.text_len {
            self.read_row = Some(row);
        }
        let last = self.bins - 1;
        if self.done_row.is_none()
            && self.read_row.is_some()
            && self.frontier + 2 >= self.bins
            && self.counts[last] as f64 >= self.share(last)
        {
            self.done_row = Some(row);
        }
    }

    /// The model ended the audio at `row`: a truncation when two or more bins are unread.
    pub fn on_end(&self, row: usize) -> Option<Failure> {
        (self.frontier + 2 < self.bins).then(|| self.failure(Kind::Truncation, row, row))
    }

    /// Drops the observations at rows from `row` on and rebuilds the state from the rest. The
    /// stall clock moves up to `row`, so the regeneration gets a full stall budget; earlier
    /// truncations inside what is kept replay at their place.
    pub fn truncate(&mut self, row: usize) {
        let keep = self.observed.partition_point(|&(seen, _)| seen < row);
        let kept: Vec<(usize, usize)> = self.observed.drain(..).take(keep).collect();
        let bumps: Vec<usize> = self
            .bumps
            .iter()
            .copied()
            .filter(|&bump| bump < row)
            .collect();
        self.reset();
        let mut pending = bumps.iter().peekable();
        for (seen, position) in kept {
            while let Some(&&bump) = pending.peek().filter(|&&&bump| seen > bump) {
                self.bump(bump);
                pending.next();
            }
            self.observed.push((seen, position));
            let failure = self.step(seen, position);
            assert!(failure.is_none(), "a replay of kept rows raises no failure");
        }
        self.bump(row);
        self.bumps = bumps;
        self.bumps.push(row);
    }

    fn bump(&mut self, row: usize) {
        if let Some(advance) = &mut self.last_advance_row {
            *advance = (*advance).max(row);
        }
    }
}

/// The ACI attention centre (arXiv 2404.19723, Eq. 2/5): a dynamic program over the monotone paths
/// that advance 0 or 1 text token per row from `start`; the centre is the cheapest end, held
/// monotone and limited to one token per update.
pub struct AciCenter {
    text_len: usize,
    start: usize,
    costs: Vec<f64>,
    pub center: usize,
}

impl AciCenter {
    pub fn new(start: usize, text_len: usize) -> Self {
        let start = start.min(text_len - 1);
        Self {
            text_len,
            start,
            costs: vec![0.0],
            center: start,
        }
    }

    /// The centre after a row whose reading centroid was `centroid`.
    pub fn update(&mut self, centroid: f64) -> usize {
        if self.start + self.costs.len() < self.text_len {
            self.costs.push(f64::INFINITY);
        }
        let start = self.start;
        let cost = |index: usize| (centroid - (start + index) as f64).powi(2);
        for index in (1..self.costs.len()).rev() {
            self.costs[index] = self.costs[index].min(self.costs[index - 1]) + cost(index);
        }
        self.costs[0] += cost(0);
        let mut best = 0;
        for index in 1..self.costs.len() {
            if self.costs[index] < self.costs[best] {
                best = index;
            }
        }
        self.center = (start + best).max(self.center).min(self.center + 1);
        self.center
    }
}
