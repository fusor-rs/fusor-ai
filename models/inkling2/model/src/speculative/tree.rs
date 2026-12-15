//! MoE-aware compact speculative verification trees and EVICT prefix-closed
//! dynamic tree builder.

use crate::cache::MAX_SPEC_NODES;
use crate::config::TextConfig;
use std::collections::HashMap;

const DEFAULT_ZIPF_RATIO: f64 = 0.56;
const EMA_ALPHA: f64 = 0.20;
const NVFP4_BYTES_PER_WT: f64 = 4.5 / 8.0;
const MXFP8_BYTES_PER_WT: f64 = 8.25 / 8.0;
const DENSE_BYTES_PER_WT: f64 = 2.0;
const DSPARK_DRAFT_GB: f64 = 0.90;
const ZERO_DRAFT_GB: f64 = 0.005;
const BATCHED_LM_HEAD_GB: f64 = 0.50;
const KV_ESTIMATE_GB: f64 = 1.85;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftOverhead {
    Zero,
    Dspark,
}

#[derive(Clone, Debug)]
pub struct MoeCostModel {
    num_experts: usize,
    top_k: usize,
    fixed_gb: f64,
    moe_gb_per_expert: f64,
    draft_gb: f64,
    zipf_ratio: f64,
}

impl MoeCostModel {
    pub fn for_config(config: &TextConfig, overhead: DraftOverhead) -> Self {
        let visits = config.layer_visits();
        let total_visits = visits.len();
        let hidden = config.hidden_size as f64;
        let q_dim = (config.num_attention_heads * config.head_dim) as f64;
        let kv_dim = (config.num_key_value_heads * config.head_dim) as f64;
        let rel_dim = (config.num_attention_heads * config.d_rel) as f64;
        let dense_params = (q_dim * 3.0 + kv_dim * 2.0 + rel_dim) * hidden;
        let dense_gb = total_visits as f64 * dense_params * DENSE_BYTES_PER_WT / 1e9;

        let mxfp8_threshold = (config.num_hidden_layers * 3) / 4;
        let mxfp8_visits = visits
            .iter()
            .filter(|&&layer| layer >= mxfp8_threshold)
            .count();
        let nvfp4_visits = total_visits.saturating_sub(mxfp8_visits);
        let expert_params = 3.0 * config.intermediate_size as f64 * hidden;
        let moe_gb_per_expert = (nvfp4_visits as f64 * expert_params * NVFP4_BYTES_PER_WT
            + mxfp8_visits as f64 * expert_params * MXFP8_BYTES_PER_WT)
            / 1e9;

        let draft_gb = match overhead {
            DraftOverhead::Zero => ZERO_DRAFT_GB,
            DraftOverhead::Dspark => DSPARK_DRAFT_GB,
        };
        Self {
            num_experts: config.n_routed_experts.max(1),
            top_k: config.num_experts_per_tok.max(1),
            fixed_gb: dense_gb + BATCHED_LM_HEAD_GB + KV_ESTIMATE_GB,
            moe_gb_per_expert,
            draft_gb,
            zipf_ratio: DEFAULT_ZIPF_RATIO,
        }
    }

    pub fn expected_unique_experts(&self, batch_m: usize) -> f64 {
        let experts = self.num_experts as f64;
        let top_k = self.top_k as f64;
        if batch_m <= 1 {
            return top_k.min(experts);
        }
        let miss = (1.0 - (top_k / experts).min(1.0)).powi(batch_m as i32);
        let uniform = experts * (1.0 - miss);
        let extra = (uniform - top_k).max(0.0);
        (top_k + extra * self.zipf_ratio).clamp(top_k, experts)
    }

    pub fn step_cost(&self, batch_m: usize) -> f64 {
        let moe = self.moe_gb_per_expert * self.expected_unique_experts(batch_m);
        self.draft_gb + self.fixed_gb + moe
    }

    pub fn observe_unique_experts(&mut self, batch_m: usize, observed_unique: usize) {
        if batch_m <= 1 {
            return;
        }
        let experts = self.num_experts as f64;
        let top_k = self.top_k as f64;
        let miss = (1.0 - (top_k / experts).min(1.0)).powi(batch_m as i32);
        let uniform_extra = (experts * (1.0 - miss) - top_k).max(1e-6);
        let observed_extra = (observed_unique as f64 - top_k).max(0.0);
        let sample_ratio = (observed_extra / uniform_extra).clamp(0.35, 1.0);
        self.zipf_ratio = (1.0 - EMA_ALPHA) * self.zipf_ratio + EMA_ALPHA * sample_ratio;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CandidateNode {
    pub token: u32,
    pub parent_cand: Option<usize>,
    pub survival_prob: f32,
}

#[derive(Clone, Debug)]
pub struct TreeNode {
    pub token: u32,
    pub parent: i32,
    pub depth: u32,
    pub mask: u64,
}

#[derive(Clone, Debug)]
pub struct SpeculativeTree {
    pub nodes: Vec<TreeNode>,
}

impl SpeculativeTree {
    pub fn linear(root_token: u32, draft: &[u32]) -> Self {
        let mut tree = Self::with_root(root_token);
        let mut parent = 0usize;
        for &tok in draft.iter().take(MAX_SPEC_NODES - 1) {
            parent = tree.add_child(parent, tok);
        }
        tree
    }

    pub fn branched(root_token: u32, primary: &[u32], alt_first: Option<u32>) -> Self {
        let mut tree = Self::with_root(root_token);
        let mut parent = 0usize;
        for &tok in primary.iter().take(MAX_SPEC_NODES - 2) {
            parent = tree.add_child(parent, tok);
        }
        if let Some(alt) = alt_first
            && primary.first().copied() != Some(alt)
            && tree.nodes.len() < MAX_SPEC_NODES
        {
            tree.add_child(0, alt);
        }
        tree
    }

    pub fn with_root(root_token: u32) -> Self {
        Self {
            nodes: vec![TreeNode {
                token: root_token,
                parent: -1,
                depth: 0,
                mask: 1,
            }],
        }
    }

    pub fn add_child(&mut self, parent: usize, token: u32) -> usize {
        assert!(
            self.nodes.len() < MAX_SPEC_NODES,
            "speculative tree exceeds MAX_SPEC_NODES"
        );
        let idx = self.nodes.len();
        let parent_node = &self.nodes[parent];
        let node = TreeNode {
            token,
            parent: parent as i32,
            depth: parent_node.depth + 1,
            mask: parent_node.mask | (1u64 << idx),
        };
        self.nodes.push(node);
        idx
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.nodes.iter().map(|node| node.token).collect()
    }

    pub fn parents(&self) -> Vec<i32> {
        self.nodes.iter().map(|node| node.parent).collect()
    }

    pub fn masks(&self) -> Vec<u64> {
        self.nodes.iter().map(|node| node.mask).collect()
    }

    pub fn positions(&self, prefix_len: usize) -> Vec<u32> {
        self.nodes
            .iter()
            .map(|node| (prefix_len + node.depth as usize) as u32)
            .collect()
    }

    pub fn children_of(&self, parent: usize) -> Vec<usize> {
        let target = parent as i32;
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, node)| (node.parent == target).then_some(idx))
            .collect()
    }

    pub fn is_linear(&self) -> bool {
        self.nodes
            .iter()
            .enumerate()
            .all(|(idx, node)| node.parent == idx as i32 - 1)
    }

    /// Primary draft child token for each node (or `u32::MAX` for leaves) to pre-seed
    /// batched Exact Cauchy-Schwarz `lm_head` thresholds.
    pub fn draft_hints(&self) -> Vec<u32> {
        let mut hints: Vec<Option<u32>> = vec![None; self.nodes.len()];
        for node in self.nodes.iter().skip(1) {
            let parent = node.parent as usize;
            if hints[parent].is_none() {
                hints[parent] = Some(node.token);
            }
        }
        hints
            .into_iter()
            .map(|hint| hint.unwrap_or(u32::MAX))
            .collect()
    }
}

pub fn push_linear_candidates(
    candidates: &mut Vec<CandidateNode>,
    tokens: &[u32],
    per_token_prob: f32,
) {
    let prob = per_token_prob.clamp(0.0, 1.0);
    let mut parent = None;
    let mut survival = 1.0f32;
    for &tok in tokens {
        survival *= prob;
        let idx = candidates.len();
        candidates.push(CandidateNode {
            token: tok,
            parent_cand: parent,
            survival_prob: survival,
        });
        parent = Some(idx);
    }
}

struct RankedCandidate {
    orig_idx: usize,
    parent_orig: Option<usize>,
    token: u32,
    depth: u32,
    prob: f32,
}

/// Builds the EVICT MoE-cost-optimal prefix-closed tree maximizing
/// `(1 + sum_{v in T} P(v)) / cost_model.step_cost(|T|)`.
pub fn build_evict_tree(
    root_token: u32,
    candidates: &[CandidateNode],
    cost_model: &MoeCostModel,
    max_nodes: usize,
) -> SpeculativeTree {
    let cap = max_nodes.clamp(1, MAX_SPEC_NODES);
    if cap == 1 || candidates.is_empty() {
        return SpeculativeTree::with_root(root_token);
    }
    let ranked = normalize_and_rank_candidates(candidates);
    let limit = (1 + ranked.len()).min(cap);
    let mut best_m = 1usize;
    let mut best_tps = 1.0 / cost_model.step_cost(1);
    let mut expected_tokens = 1.0f64;

    for (pos, cand) in ranked.iter().take(limit - 1).enumerate() {
        expected_tokens += f64::from(cand.prob);
        let batch_m = pos + 2;
        let tps = expected_tokens / cost_model.step_cost(batch_m);
        if tps > best_tps {
            best_tps = tps;
            best_m = batch_m;
        }
    }
    materialize_prefix_tree(root_token, &ranked[..best_m - 1])
}

fn normalize_and_rank_candidates(candidates: &[CandidateNode]) -> Vec<RankedCandidate> {
    let mut depths = vec![1u32; candidates.len()];
    let mut probs = vec![0.0f32; candidates.len()];
    let mut canonical = vec![0usize; candidates.len()];
    let mut dedup: HashMap<(Option<usize>, u32), usize> = HashMap::new();
    let mut kept = Vec::with_capacity(candidates.len());

    for (idx, cand) in candidates.iter().enumerate() {
        let mapped_parent = cand
            .parent_cand
            .filter(|&parent| parent < idx)
            .map(|parent| canonical[parent]);
        let (depth, parent_prob) = match mapped_parent {
            Some(parent) => (depths[parent] + 1, probs[parent]),
            None => (1, 1.0),
        };
        let clamped_prob = cand.survival_prob.clamp(0.0, parent_prob);
        depths[idx] = depth;
        probs[idx] = clamped_prob;
        let key = (mapped_parent, cand.token);
        if let Some(&existing) = dedup.get(&key) {
            canonical[idx] = existing;
            if clamped_prob > probs[existing] {
                probs[existing] = clamped_prob;
            }
            continue;
        }
        canonical[idx] = idx;
        dedup.insert(key, idx);
        kept.push((idx, mapped_parent, cand.token, depth));
    }

    let mut ranked: Vec<RankedCandidate> = kept
        .into_iter()
        .map(|(orig_idx, parent_orig, token, depth)| RankedCandidate {
            orig_idx,
            parent_orig,
            token,
            depth,
            prob: probs[orig_idx],
        })
        .collect();
    ranked.sort_by(|left, right| {
        right
            .prob
            .total_cmp(&left.prob)
            .then(left.depth.cmp(&right.depth))
            .then(left.orig_idx.cmp(&right.orig_idx))
    });
    ranked
}

fn materialize_prefix_tree(root_token: u32, selected: &[RankedCandidate]) -> SpeculativeTree {
    let mut tree = SpeculativeTree::with_root(root_token);
    let mut orig_to_tree: HashMap<usize, usize> = HashMap::with_capacity(selected.len());
    let mut remaining: Vec<&RankedCandidate> = selected.iter().collect();

    while !remaining.is_empty() {
        let mut next_round = Vec::new();
        let mut progressed = false;
        for cand in remaining {
            let parent_tree = match cand.parent_orig {
                None => Some(0usize),
                Some(parent_orig) => orig_to_tree.get(&parent_orig).copied(),
            };
            if let Some(parent_idx) = parent_tree {
                let node_idx = tree.add_child(parent_idx, cand.token);
                orig_to_tree.insert(cand.orig_idx, node_idx);
                progressed = true;
            } else {
                next_round.push(cand);
            }
        }
        if !progressed {
            break;
        }
        remaining = next_round;
    }
    tree
}
