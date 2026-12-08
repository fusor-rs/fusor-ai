//! Zero-cost CPU suffix-lookup drafter for tool calls, JSON, quotes, and
//! repeated prompt/generation spans.

use std::collections::HashMap;

const MIN_NGRAM: usize = 3;
const MAX_NGRAM: usize = 8;
const MAX_SUFFIX_DRAFT: usize = 16;

/// Online rolling N-gram index over prompt + generated tokens.
/// Lookup takes <50 us on CPU and drafts up to 16 exact continuation tokens
/// whenever the current tail matches an earlier span in the context.
#[derive(Default)]
pub struct SuffixDrafter {
    tokens: Vec<u32>,
    /// Maps `(ngram_len, hash)` -> most recent end position in `tokens`.
    positions: HashMap<(usize, u64), usize>,
}

impl SuffixDrafter {
    pub fn from_prompt(prompt: &[u32]) -> Self {
        let mut drafter = Self::default();
        drafter.extend(prompt);
        drafter
    }

    pub fn extend(&mut self, added: &[u32]) {
        for &tok in added {
            self.push(tok);
        }
    }

    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let end = self.tokens.len();
        let max_len = MAX_NGRAM.min(end);
        for len in MIN_NGRAM..=max_len {
            let hash = hash_slice(&self.tokens[end - len..end]);
            self.positions.insert((len, hash), end);
        }
    }

    /// Looks up the longest matching prior suffix and returns up to `max_draft`
    /// continuation tokens (excluding the current token already committed).
    pub fn draft(&self, max_draft: usize) -> Vec<u32> {
        let limit = max_draft.min(MAX_SUFFIX_DRAFT);
        if limit == 0 || self.tokens.len() <= MIN_NGRAM {
            return Vec::new();
        }
        let end = self.tokens.len();
        let max_len = MAX_NGRAM.min(end - 1);
        for len in (MIN_NGRAM..=max_len).rev() {
            let tail = &self.tokens[end - len..end];
            if let Some(cont) = self.find_match(tail, limit) {
                return cont;
            }
        }
        Vec::new()
    }

    fn find_match(&self, tail: &[u32], limit: usize) -> Option<Vec<u32>> {
        let end = self.tokens.len();
        let len = tail.len();
        // Fast check via the most recent recorded end index, falling back to
        // a bounded reverse scan when the most recent occurrence is `end` itself.
        if let Some(&hit_end) = self.positions.get(&(len, hash_slice(tail)))
            && hit_end < end
            && &self.tokens[hit_end - len..hit_end] == tail
        {
            let avail = (end - hit_end).min(limit);
            if avail > 0 {
                return Some(self.tokens[hit_end..hit_end + avail].to_vec());
            }
        }
        let search_start = end.saturating_sub(4096).max(len);
        for pos in (search_start..end).rev() {
            if &self.tokens[pos - len..pos] == tail {
                let avail = (end - pos).min(limit);
                if avail > 0 {
                    return Some(self.tokens[pos..pos + avail].to_vec());
                }
            }
        }
        None
    }
}

fn hash_slice(slice: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &tok in slice {
        hash ^= u64::from(tok);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
