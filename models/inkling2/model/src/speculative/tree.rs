//! MoE-aware compact speculative verification trees.
//!
//! Each tree node carries:
//! - `token`: the input token fed to the model at this node
//! - `parent`: `-1` for the root (already-accepted last token), or `0..idx`
//! - `depth`: distance from root (`0` for root)
//! - `tree_mask`: bitmask over `0..nodes.len()` where bit `j` is 1 iff node `j`
//!   is an ancestor of this node (inclusive of self).
//!
//! Because Inkling's `fused_short_conv` / `fused_dynamic_short_conv` walk
//! `tree_parents` and `flash_attn_relbias_sink` applies `tree_masks`, a single
//! target forward pass verifies an entire branching tree in parallel, then
//! `ModelCache::commit_speculative_path` compacts the winning branch in place.

use crate::cache::MAX_SPEC_NODES;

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
    /// Builds a linear chain `[root, draft[0], draft[1], ...]`.
    pub fn linear(root_token: u32, draft: &[u32]) -> Self {
        let mut tree = Self::with_root(root_token);
        let mut parent = 0usize;
        for &tok in draft.iter().take(MAX_SPEC_NODES - 1) {
            parent = tree.add_child(parent, tok);
        }
        tree
    }

    /// Builds a compact MoE-aware branching tree (width 2 at depth 1, primary
    /// spine + runner-up branch) staying strictly within `MAX_SPEC_NODES`.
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
}
