//! Static unified-memory KV + ShortConv caches with transactional speculative
//! rollback (linear & tree) and in-memory tenant-keyed prefix caching (APC).

use crate::Error;
use crate::config::TextConfig;
use crate::gpu::{MetalBuffer, MetalContext};
use std::collections::VecDeque;

// Maximum speculative nodes verified in one pass (tree or suffix lookup).
pub const MAX_SPEC_NODES: usize = 32;
// Short follow-up questions after a cached prefix run in one pass without
// storing a snapshot at their end (matches Hughie's replies.py policy).
pub const SHORT_SUFFIX_TOKENS: usize = 128;

pub struct VisitCache {
    pub is_sliding: bool,
    pub capacity: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub k_cache: MetalBuffer,
    pub v_cache: MetalBuffer,
    // Four ShortConv states per visit: 0=k_sconv, 1=v_sconv, 2=attn_sconv, 3=mlp_sconv.
    pub conv_states: [MetalBuffer; 4],
    pub conv_hist: [MetalBuffer; 4],
    // Ring-buffer backup for sliding layers during speculative verification.
    ring_backup_k: Vec<u16>,
    ring_backup_v: Vec<u16>,
    conv_backup: [Vec<f32>; 4],
}

impl VisitCache {
    pub fn new(
        ctx: &MetalContext,
        config: &TextConfig,
        layer_idx: usize,
        max_kv_size: usize,
    ) -> Result<Self, Error> {
        let is_sliding = config.is_sliding(layer_idx);
        let capacity = if is_sliding {
            config.sliding_window_size
        } else {
            max_kv_size
        };
        let kv_width = config.num_key_value_heads * config.head_dim;
        let conv_len = config.sconv_kernel_size.saturating_sub(1);
        let k_cache = ctx.alloc_typed::<u16>(capacity * kv_width)?;
        let v_cache = ctx.alloc_typed::<u16>(capacity * kv_width)?;
        let conv_states = [
            ctx.alloc_typed::<f32>(conv_len * kv_width)?,
            ctx.alloc_typed::<f32>(conv_len * kv_width)?,
            ctx.alloc_typed::<f32>(conv_len * config.hidden_size)?,
            ctx.alloc_typed::<f32>(conv_len * config.hidden_size)?,
        ];
        let conv_hist = [
            ctx.alloc_typed::<f32>(MAX_SPEC_NODES * conv_len * kv_width)?,
            ctx.alloc_typed::<f32>(MAX_SPEC_NODES * conv_len * kv_width)?,
            ctx.alloc_typed::<f32>(MAX_SPEC_NODES * conv_len * config.hidden_size)?,
            ctx.alloc_typed::<f32>(MAX_SPEC_NODES * conv_len * config.hidden_size)?,
        ];
        Ok(Self {
            is_sliding,
            capacity,
            n_kv: config.num_key_value_heads,
            head_dim: config.head_dim,
            hidden_size: config.hidden_size,
            kernel_size: config.sconv_kernel_size,
            k_cache,
            v_cache,
            conv_states,
            conv_hist,
            ring_backup_k: Vec::new(),
            ring_backup_v: Vec::new(),
            conv_backup: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        })
    }

    pub fn clear(&mut self) {
        self.k_cache.as_bytes_mut().fill(0);
        self.v_cache.as_bytes_mut().fill(0);
        for state in &mut self.conv_states {
            state.as_bytes_mut().fill(0);
        }
    }

    /// Saves ring slots that will be overwritten by `block_len` speculative
    /// positions starting at `prefix_len`, plus the pre-step conv states.
    pub fn begin_speculative(&mut self, prefix_len: usize, block_len: usize) {
        for (slot, state) in self.conv_states.iter().enumerate() {
            self.conv_backup[slot].clear();
            self.conv_backup[slot].extend_from_slice(state.as_slice::<f32>());
        }
        if !self.is_sliding {
            return;
        }
        let kv_width = self.n_kv * self.head_dim;
        self.ring_backup_k.resize(block_len * kv_width, 0);
        self.ring_backup_v.resize(block_len * kv_width, 0);
        let k_all = self.k_cache.as_slice::<u16>();
        let v_all = self.v_cache.as_slice::<u16>();
        for offset in 0..block_len {
            let slot = (prefix_len + offset) % self.capacity;
            let src = slot * kv_width..(slot + 1) * kv_width;
            let dst = offset * kv_width..(offset + 1) * kv_width;
            self.ring_backup_k[dst.clone()].copy_from_slice(&k_all[src.clone()]);
            self.ring_backup_v[dst].copy_from_slice(&v_all[src]);
        }
    }

    /// Commits a linear prefix of `accepted_count` tokens (1..=block_len) or an
    /// arbitrary speculative tree path `accepted_nodes` (compacting K/V in place).
    pub fn commit_speculative_path(
        &mut self,
        prefix_len: usize,
        block_len: usize,
        accepted_nodes: &[usize],
    ) {
        assert!(!accepted_nodes.is_empty());
        let kv_width = self.n_kv * self.head_dim;
        let last_node = *accepted_nodes.last().expect("non-empty accepted path");

        // Restore conv states from the final accepted node's recorded history.
        for slot in 0..4 {
            let state_len = self.conv_states[slot].as_slice::<f32>().len();
            let src_start = last_node * state_len;
            let hist_copy =
                self.conv_hist[slot].as_slice::<f32>()[src_start..src_start + state_len].to_vec();
            self.conv_states[slot]
                .as_slice_mut::<f32>()
                .copy_from_slice(&hist_copy);
        }

        // Gather accepted nodes' KV vectors before restoring rejected ring slots.
        let mut kept_k = vec![0u16; accepted_nodes.len() * kv_width];
        let mut kept_v = vec![0u16; accepted_nodes.len() * kv_width];
        {
            let k_all = self.k_cache.as_slice::<u16>();
            let v_all = self.v_cache.as_slice::<u16>();
            for (step, &node) in accepted_nodes.iter().enumerate() {
                let phys = self.phys_slot(prefix_len + node);
                let src = phys * kv_width..(phys + 1) * kv_width;
                let dst = step * kv_width..(step + 1) * kv_width;
                kept_k[dst.clone()].copy_from_slice(&k_all[src.clone()]);
                kept_v[dst].copy_from_slice(&v_all[src]);
            }
        }

        // Restore overwritten ring slots first, then write the compacted accepted path.
        if self.is_sliding {
            let k_mut = self.k_cache.as_slice_mut::<u16>();
            let v_mut = self.v_cache.as_slice_mut::<u16>();
            for offset in 0..block_len {
                let slot = (prefix_len + offset) % self.capacity;
                let dst = slot * kv_width..(slot + 1) * kv_width;
                let src = offset * kv_width..(offset + 1) * kv_width;
                k_mut[dst.clone()].copy_from_slice(&self.ring_backup_k[src.clone()]);
                v_mut[dst].copy_from_slice(&self.ring_backup_v[src]);
            }
        }
        for step in 0..accepted_nodes.len() {
            let phys = self.phys_slot(prefix_len + step);
            let dst = phys * kv_width..(phys + 1) * kv_width;
            let src = step * kv_width..(step + 1) * kv_width;
            self.k_cache.as_slice_mut::<u16>()[dst.clone()].copy_from_slice(&kept_k[src.clone()]);
            self.v_cache.as_slice_mut::<u16>()[dst].copy_from_slice(&kept_v[src]);
        }
    }

    pub fn abort_speculative(&mut self, prefix_len: usize, block_len: usize) {
        for slot in 0..4 {
            self.conv_states[slot]
                .as_slice_mut::<f32>()
                .copy_from_slice(&self.conv_backup[slot]);
        }
        if !self.is_sliding {
            return;
        }
        let kv_width = self.n_kv * self.head_dim;
        let k_mut = self.k_cache.as_slice_mut::<u16>();
        let v_mut = self.v_cache.as_slice_mut::<u16>();
        for offset in 0..block_len {
            let slot = (prefix_len + offset) % self.capacity;
            let dst = slot * kv_width..(slot + 1) * kv_width;
            let src = offset * kv_width..(offset + 1) * kv_width;
            k_mut[dst.clone()].copy_from_slice(&self.ring_backup_k[src.clone()]);
            v_mut[dst].copy_from_slice(&self.ring_backup_v[src]);
        }
    }

    fn phys_slot(&self, logical_pos: usize) -> usize {
        if self.is_sliding {
            logical_pos % self.capacity
        } else {
            logical_pos
        }
    }

    fn snapshot(&self, seq_len: usize) -> VisitSnapshot {
        let kv_width = self.n_kv * self.head_dim;
        let stored_rows = if self.is_sliding {
            seq_len.min(self.capacity)
        } else {
            seq_len
        };
        let rows = if self.is_sliding && seq_len >= self.capacity {
            self.capacity
        } else {
            stored_rows
        };
        let keys = self.k_cache.as_slice::<u16>()[..rows * kv_width].to_vec();
        let vals = self.v_cache.as_slice::<u16>()[..rows * kv_width].to_vec();
        let conv = [
            self.conv_states[0].as_slice::<f32>().to_vec(),
            self.conv_states[1].as_slice::<f32>().to_vec(),
            self.conv_states[2].as_slice::<f32>().to_vec(),
            self.conv_states[3].as_slice::<f32>().to_vec(),
        ];
        VisitSnapshot { keys, vals, conv }
    }

    fn restore(&mut self, snap: &VisitSnapshot) {
        self.k_cache.as_slice_mut::<u16>()[..snap.keys.len()].copy_from_slice(&snap.keys);
        self.v_cache.as_slice_mut::<u16>()[..snap.vals.len()].copy_from_slice(&snap.vals);
        for slot in 0..4 {
            self.conv_states[slot]
                .as_slice_mut::<f32>()
                .copy_from_slice(&snap.conv[slot]);
        }
    }
}

pub struct ModelCache {
    pub visits: Vec<VisitCache>,
    pub seq_len: usize,
    pub max_kv_size: usize,
}

impl ModelCache {
    pub fn new(ctx: &MetalContext, config: &TextConfig, max_kv_size: usize) -> Result<Self, Error> {
        let visits = config
            .layer_visits()
            .into_iter()
            .map(|layer_idx| VisitCache::new(ctx, config, layer_idx, max_kv_size))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            visits,
            seq_len: 0,
            max_kv_size,
        })
    }

    pub fn clear(&mut self) {
        for visit in &mut self.visits {
            visit.clear();
        }
        self.seq_len = 0;
    }

    pub fn begin_speculative(&mut self, block_len: usize) {
        let prefix = self.seq_len;
        for visit in &mut self.visits {
            visit.begin_speculative(prefix, block_len);
        }
    }

    pub fn commit_speculative_path(&mut self, block_len: usize, accepted_nodes: &[usize]) {
        let prefix = self.seq_len;
        for visit in &mut self.visits {
            visit.commit_speculative_path(prefix, block_len, accepted_nodes);
        }
        self.seq_len += accepted_nodes.len();
    }

    pub fn abort_speculative(&mut self, block_len: usize) {
        let prefix = self.seq_len;
        for visit in &mut self.visits {
            visit.abort_speculative(prefix, block_len);
        }
    }

    pub fn snapshot(&self, tokens: &[u32]) -> CacheSnapshot {
        let visits: Vec<VisitSnapshot> = self
            .visits
            .iter()
            .map(|visit| visit.snapshot(self.seq_len))
            .collect();
        let bytes = visits.iter().map(VisitSnapshot::bytes).sum();
        CacheSnapshot {
            tokens: tokens.to_vec(),
            seq_len: self.seq_len,
            visits,
            bytes,
        }
    }

    pub fn restore(&mut self, snap: &CacheSnapshot) {
        for (visit, saved) in self.visits.iter_mut().zip(&snap.visits) {
            visit.restore(saved);
        }
        self.seq_len = snap.seq_len;
    }
}

struct VisitSnapshot {
    keys: Vec<u16>,
    vals: Vec<u16>,
    conv: [Vec<f32>; 4],
}

impl VisitSnapshot {
    fn bytes(&self) -> usize {
        (self.keys.len() + self.vals.len()) * 2
            + self.conv.iter().map(|buf| buf.len() * 4).sum::<usize>()
    }
}

pub struct CacheSnapshot {
    pub tokens: Vec<u32>,
    pub seq_len: usize,
    visits: Vec<VisitSnapshot>,
    pub bytes: usize,
}

struct TenantEntry {
    tenant: String,
    snapshot: CacheSnapshot,
}

/// In-memory tenant-isolated Prefix Cache (APC) matching Hughie's privacy &
/// short-suffix policies: snapshots live only in RAM, never on disk.
pub struct PrefixCache {
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    entries: VecDeque<TenantEntry>,
}

impl PrefixCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            used_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Restores the longest exact cached prefix strictly shorter than `prompt`
    /// for `tenant` (so at least one token always runs through the model).
    pub fn restore_best(&mut self, tenant: &str, prompt: &[u32], cache: &mut ModelCache) -> usize {
        let mut best_idx = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let saved = &entry.snapshot.tokens;
            if entry.tenant == tenant
                && saved.len() < prompt.len()
                && saved.len() > best_len
                && prompt.starts_with(saved)
            {
                best_len = saved.len();
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            cache.clear();
            return 0;
        };
        let entry = self.entries.remove(idx).expect("valid index");
        cache.restore(&entry.snapshot);
        self.entries.push_back(entry);
        best_len
    }

    /// Stores a checkpoint unless `should_skip_short_suffix` applies.
    pub fn insert(&mut self, tenant: &str, snapshot: CacheSnapshot) {
        if self.max_entries == 0 || snapshot.bytes > self.max_bytes {
            return;
        }
        // Replace an identical prefix for the same tenant rather than duplicating.
        if let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.tenant == tenant && entry.snapshot.tokens == snapshot.tokens)
            && let Some(old) = self.entries.remove(pos)
        {
            self.used_bytes = self.used_bytes.saturating_sub(old.snapshot.bytes);
        }
        while self.entries.len() >= self.max_entries
            || self.used_bytes + snapshot.bytes > self.max_bytes
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.snapshot.bytes);
        }
        self.used_bytes += snapshot.bytes;
        self.entries.push_back(TenantEntry {
            tenant: tenant.to_owned(),
            snapshot,
        });
    }

    pub fn should_skip_short_suffix(cached_prefix: usize, total_prompt: usize) -> bool {
        cached_prefix > 0 && total_prompt.saturating_sub(cached_prefix) <= SHORT_SUFFIX_TOKENS
    }
}
