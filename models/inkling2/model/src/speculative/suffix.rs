//! O(1)-amortized online + static Suffix Automaton (SAM) and zero-cost
//! lookahead N-gram pool harvested from rejected speculative verification nodes.

use std::collections::HashMap;

const MIN_SAM_MATCH: usize = 2;
const MAX_SUFFIX_DRAFT: usize = 32;
const MAX_LINK_REFRESH: usize = 4;
const LOOKAHEAD_CAP: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    DynamicSam,
    StaticSam,
    LookaheadPool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SuffixMatch {
    pub tokens: Vec<u32>,
    pub match_len: usize,
    pub hits: u32,
    pub source: DraftSource,
}

impl SuffixMatch {
    pub fn per_token_prob(&self) -> f32 {
        let base: f32 = match self.source {
            DraftSource::LookaheadPool => 0.68,
            DraftSource::DynamicSam | DraftSource::StaticSam => match self.match_len {
                0..=1 => 0.55,
                2 => 0.74,
                3..=4 => 0.86,
                5..=7 => 0.93,
                _ => 0.97,
            },
        };
        let bonus: f32 = if self.hits >= 2 { 0.015 } else { 0.0 };
        (base + bonus).min(0.985)
    }

    pub fn is_high_confidence(&self) -> bool {
        !matches!(self.source, DraftSource::LookaheadPool) && self.match_len >= 6
    }
}

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: Option<usize>,
    last_endpos: usize,
    prior_endpos: Option<usize>,
    hits: u32,
    next: HashMap<u32, usize>,
}

impl SamState {
    fn root() -> Self {
        Self {
            len: 0,
            link: None,
            last_endpos: 0,
            prior_endpos: None,
            hits: 0,
            next: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct SamAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    last: usize,
}

impl Default for SamAutomaton {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            states: vec![SamState::root()],
            last: 0,
        }
    }
}

impl SamAutomaton {
    fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let end = self.tokens.len();
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: Some(0),
            last_endpos: end,
            prior_endpos: None,
            hits: 1,
            next: HashMap::new(),
        });

        let mut cursor = Some(self.last);
        while let Some(state_idx) = cursor {
            if self.states[state_idx].next.contains_key(&token) {
                break;
            }
            self.states[state_idx].next.insert(token, cur);
            cursor = self.states[state_idx].link;
        }
        if let Some(parent_idx) = cursor {
            self.attach_suffix_link(cur, parent_idx, token);
        }
        self.refresh_ancestors(cur, end);
        self.last = cur;
    }

    fn attach_suffix_link(&mut self, cur: usize, parent_idx: usize, token: u32) {
        let target = self.states[parent_idx].next[&token];
        if self.states[parent_idx].len + 1 == self.states[target].len {
            self.states[cur].link = Some(target);
            return;
        }
        let clone_idx = self.states.len();
        let mut cloned = self.states[target].clone();
        cloned.len = self.states[parent_idx].len + 1;
        self.states.push(cloned);

        let mut cursor = Some(parent_idx);
        while let Some(state_idx) = cursor {
            if self.states[state_idx].next.get(&token) != Some(&target) {
                break;
            }
            self.states[state_idx].next.insert(token, clone_idx);
            cursor = self.states[state_idx].link;
        }
        self.states[target].link = Some(clone_idx);
        self.states[cur].link = Some(clone_idx);
    }

    fn refresh_ancestors(&mut self, cur: usize, end: usize) {
        let mut cursor = self.states[cur].link;
        let mut hops = 0usize;
        while let Some(state_idx) = cursor {
            if state_idx == 0 || hops >= MAX_LINK_REFRESH {
                break;
            }
            let state = &mut self.states[state_idx];
            if state.last_endpos < end {
                state.prior_endpos = Some(state.last_endpos);
                state.last_endpos = end;
                state.hits = state.hits.saturating_add(1);
            }
            cursor = state.link;
            hops += 1;
        }
    }

    fn query_live_suffix(&self, limit: usize) -> Option<SuffixMatch> {
        let end = self.tokens.len();
        if limit == 0 || end <= MIN_SAM_MATCH {
            return None;
        }
        let mut cursor = self.states[self.last].link;
        while let Some(state_idx) = cursor {
            let state = &self.states[state_idx];
            if state.len < MIN_SAM_MATCH {
                return None;
            }
            if let Some(matched) = self.live_match_from_state(state, end, limit) {
                return Some(matched);
            }
            cursor = state.link;
        }
        None
    }

    fn live_match_from_state(
        &self,
        state: &SamState,
        end: usize,
        limit: usize,
    ) -> Option<SuffixMatch> {
        let pos = if state.last_endpos < end {
            state.last_endpos
        } else {
            state.prior_endpos?
        };
        let avail = end.checked_sub(pos)?.min(limit);
        if avail == 0 {
            return None;
        }
        Some(SuffixMatch {
            tokens: self.tokens[pos..pos + avail].to_vec(),
            match_len: state.len,
            hits: state.hits,
            source: DraftSource::DynamicSam,
        })
    }

    fn step_cursor(&self, state_idx: &mut usize, match_len: &mut usize, token: u32) {
        while *state_idx != 0 && !self.states[*state_idx].next.contains_key(&token) {
            *state_idx = self.states[*state_idx].link.unwrap_or(0);
            *match_len = self.states[*state_idx].len;
        }
        if let Some(&next_state) = self.states[*state_idx].next.get(&token) {
            *state_idx = next_state;
            *match_len += 1;
        } else {
            *state_idx = 0;
            *match_len = 0;
        }
    }

    fn query_cursor(
        &self,
        state_idx: usize,
        match_len: usize,
        limit: usize,
    ) -> Option<SuffixMatch> {
        if limit == 0 || match_len < MIN_SAM_MATCH || state_idx == 0 {
            return None;
        }
        let state = &self.states[state_idx];
        let pos = state.last_endpos;
        let avail = self.tokens.len().saturating_sub(pos).min(limit);
        if avail == 0 {
            return None;
        }
        Some(SuffixMatch {
            tokens: self.tokens[pos..pos + avail].to_vec(),
            match_len,
            hits: state.hits,
            source: DraftSource::StaticSam,
        })
    }
}

#[derive(Default)]
struct LookaheadPool {
    trigrams: HashMap<[u32; 3], u32>,
    bigrams: HashMap<[u32; 2], u32>,
}

impl LookaheadPool {
    fn record(&mut self, context: &[u32], next_token: u32) {
        let len = context.len();
        if len >= 2 {
            if self.bigrams.len() >= LOOKAHEAD_CAP {
                self.bigrams.clear();
            }
            self.bigrams
                .insert([context[len - 2], context[len - 1]], next_token);
        }
        if len >= 3 {
            if self.trigrams.len() >= LOOKAHEAD_CAP {
                self.trigrams.clear();
            }
            self.trigrams.insert(
                [context[len - 3], context[len - 2], context[len - 1]],
                next_token,
            );
        }
    }

    fn rollout(&self, tail: &[u32], limit: usize) -> Option<SuffixMatch> {
        if limit == 0 || tail.len() < 2 {
            return None;
        }
        let mut window: Vec<u32> = tail[tail.len().saturating_sub(3)..].to_vec();
        let mut out = Vec::new();
        for _ in 0..limit.min(6) {
            let Some(next_tok) = self.lookup_next(&window) else {
                break;
            };
            out.push(next_tok);
            window.push(next_tok);
            if window.len() > 3 {
                window.remove(0);
            }
        }
        (!out.is_empty()).then_some(SuffixMatch {
            tokens: out,
            match_len: 2,
            hits: 1,
            source: DraftSource::LookaheadPool,
        })
    }

    fn lookup_next(&self, window: &[u32]) -> Option<u32> {
        let len = window.len();
        if len >= 3
            && let Some(&tok) =
                self.trigrams
                    .get(&[window[len - 3], window[len - 2], window[len - 1]])
        {
            return Some(tok);
        }
        if len >= 2 {
            return self
                .bigrams
                .get(&[window[len - 2], window[len - 1]])
                .copied();
        }
        None
    }
}

/// Online + static Suffix Automaton with a lookahead N-gram pool harvested from
/// rejected speculative verification nodes.
#[derive(Default)]
pub struct SuffixDrafter {
    dynamic: SamAutomaton,
    static_sam: Option<SamAutomaton>,
    static_state: usize,
    static_match_len: usize,
    lookahead: LookaheadPool,
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_prompt(prompt: &[u32]) -> Self {
        let mut drafter = Self::default();
        drafter.extend(prompt);
        drafter
    }

    pub fn with_static_corpus(mut self, corpus: &[u32]) -> Self {
        let mut sam = SamAutomaton::default();
        for &tok in corpus {
            sam.push(tok);
        }
        let mut state_idx = 0usize;
        let mut match_len = 0usize;
        for &tok in &self.dynamic.tokens {
            sam.step_cursor(&mut state_idx, &mut match_len, tok);
        }
        self.static_sam = Some(sam);
        self.static_state = state_idx;
        self.static_match_len = match_len;
        self
    }

    pub fn ingest(&mut self, added: &[u32]) {
        self.extend(added);
    }

    pub fn extend(&mut self, added: &[u32]) {
        for &tok in added {
            self.push(tok);
        }
    }

    pub fn push(&mut self, token: u32) {
        self.dynamic.push(token);
        if let Some(sam) = &self.static_sam {
            sam.step_cursor(&mut self.static_state, &mut self.static_match_len, token);
        }
    }

    pub fn record_lookahead(&mut self, suffix_tokens: &[u32], verified_next: u32) {
        if suffix_tokens.len() >= 2 {
            self.lookahead.record(suffix_tokens, verified_next);
            return;
        }
        let mut context = Vec::with_capacity(3);
        let hist = &self.dynamic.tokens;
        let need = 3usize.saturating_sub(suffix_tokens.len());
        let start = hist.len().saturating_sub(need);
        context.extend_from_slice(&hist[start..]);
        context.extend_from_slice(suffix_tokens);
        self.lookahead.record(&context, verified_next);
    }

    pub fn draft_match(&self, max_draft: usize) -> Option<SuffixMatch> {
        let limit = max_draft.min(MAX_SUFFIX_DRAFT);
        if limit == 0 {
            return None;
        }
        let dyn_hit = self.dynamic.query_live_suffix(limit);
        let static_hit = self
            .static_sam
            .as_ref()
            .and_then(|sam| sam.query_cursor(self.static_state, self.static_match_len, limit));
        match (dyn_hit, static_hit) {
            (Some(dyn_m), Some(stat_m)) => {
                if dyn_m.match_len >= stat_m.match_len {
                    Some(dyn_m)
                } else {
                    Some(stat_m)
                }
            }
            (Some(hit), None) | (None, Some(hit)) => Some(hit),
            (None, None) => self.lookahead.rollout(&self.dynamic.tokens, limit),
        }
    }

    pub fn draft(&self, max_draft: usize) -> Vec<u32> {
        self.draft_match(max_draft)
            .map_or_else(Vec::new, |matched| matched.tokens)
    }
}
