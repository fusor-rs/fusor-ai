//! Hybrid 100%-exact speculative decoding engine for Inkling 2 Mini.
//!
//! Combines:
//! 1. O(1) online + static Suffix Automaton (SAM) and zero-cost lookahead pool.
//! 2. Quantized DSpark folded Markov head with Coupled Gumbel-Max sampling.
//! 3. EVICT MoE-cost-aware dynamic tree construction in a single target pass.
//! 4. Batched draft-seeded Exact Cauchy-Schwarz `lm_head` verification.

pub mod dspark;
pub mod dspark_model;
mod dspark_ops;
pub mod suffix;
pub mod tree;

use crate::Error;
use crate::cache::{MAX_SPEC_NODES, ModelCache};
use crate::engine::{Engine, ForwardRequest};
use crate::lm_head::SamplingSpec;
use dspark::DraftRequest;
use dspark_model::{DSparkCache, DSparkModel};
use suffix::SuffixDrafter;
use tree::{
    CandidateNode, DraftOverhead, MoeCostModel, SpeculativeTree, build_evict_tree,
    push_linear_candidates,
};

pub struct DSparkSession<'a> {
    pub model: &'a DSparkModel,
    pub cache: &'a mut DSparkCache,
}

#[derive(Clone, Copy, Debug)]
pub struct DecodeSampling {
    pub temperature: f32,
    pub seed: u64,
    pub max_spec_depth: usize,
}

#[derive(Clone, Debug, Default)]
pub struct SpeculativeStats {
    pub rounds: usize,
    pub emitted_tokens: usize,
    pub bonus_accepted: usize,
    pub suffix_rounds: usize,
    pub tree_rounds: usize,
    pub gpu_seconds: f64,
}

impl SpeculativeStats {
    pub fn tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.emitted_tokens as f64 / self.rounds as f64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    None,
    Suffix,
    Dspark,
}

#[derive(Clone, Debug)]
pub struct StepOutcome {
    pub emitted: Vec<u32>,
    pub draft_kind: DraftKind,
    pub is_tree: bool,
    pub block_len: usize,
    pub draft_gpu_s: f64,
    pub verify_fwd_gpu_s: f64,
    pub lm_head_gpu_s: f64,
    pub stage_gpu_s: f64,
    pub lm_cands: usize,
    pub lm_fallback: bool,
}

impl StepOutcome {
    pub fn total_gpu_s(&self) -> f64 {
        self.draft_gpu_s + self.verify_fwd_gpu_s + self.lm_head_gpu_s + self.stage_gpu_s
    }
}

struct VerifyTiming {
    fwd_gpu_s: f64,
    lm_gpu_s: f64,
    stage_gpu_s: f64,
    lm_cands: usize,
    lm_fallback: bool,
}

/// Verifies a speculative tree in ONE target GPU pass + ONE batched Exact
/// Cauchy-Schwarz `lm_head` scan and commits the exact accepted path.
pub fn verify_speculative_tree(
    engine: &mut Engine,
    cache: &mut ModelCache,
    tree: &SpeculativeTree,
    sampling: DecodeSampling,
) -> Result<(Vec<u32>, f64), Error> {
    let (emitted, timing) = verify_tree_inner(engine, cache, tree, sampling, (None, None))?;
    Ok((
        emitted,
        timing.fwd_gpu_s + timing.lm_gpu_s + timing.stage_gpu_s,
    ))
}

fn verify_tree_inner(
    engine: &mut Engine,
    cache: &mut ModelCache,
    tree: &SpeculativeTree,
    sampling: DecodeSampling,
    state: (Option<&mut SuffixDrafter>, Option<&mut DSparkSession<'_>>),
) -> Result<(Vec<u32>, VerifyTiming), Error> {
    let (drafter, dspark) = state;
    let block_len = tree.nodes.len();
    let prefix_len = cache.seq_len;
    let tokens = tree.tokens();
    let positions = tree.positions(prefix_len);
    let parents = tree.parents();
    let masks = tree.masks();
    let draft_hints = tree.draft_hints();
    let linear = tree.is_linear();
    let capture_visits: &[usize] = dspark
        .as_deref()
        .map_or(&[], |session| session.model.target_layer_ids());

    cache.begin_speculative(block_len);
    let spec = SamplingSpec {
        softcap: engine.text_config().final_logit_softcapping,
        temperature: sampling.temperature,
        seed: sampling.seed,
        position: prefix_len as u32,
    };
    let (sampled_rows, fused_gpu_s) = engine.forward_and_sample_batch_exact(
        &ForwardRequest {
            tokens: &tokens,
            positions: (!linear).then_some(positions.as_slice()),
            tree_parents: (!linear).then_some(parents.as_slice()),
            tree_masks: (!linear).then_some(masks.as_slice()),
            record_spec_hist: true,
            capture_visits,
        },
        cache,
        (Some(&draft_hints), &positions, spec),
    )?;
    let (lm_cands, lm_fallback) = engine.last_lm_head_stats();

    let (accepted_nodes, emitted) = walk_accepted_path(tree, &sampled_rows);
    if let Some(pool) = drafter {
        harvest_rejected_siblings(pool, tree, &accepted_nodes, &sampled_rows);
    }
    cache.commit_speculative_path(block_len, &accepted_nodes);
    let mut stage_gpu_s = 0.0;
    if let Some(session) = dspark {
        stage_gpu_s =
            session
                .model
                .stage_accepted_taps(session.cache, engine, block_len, &accepted_nodes)?;
    }
    Ok((
        emitted,
        VerifyTiming {
            fwd_gpu_s: fused_gpu_s,
            lm_gpu_s: 0.0,
            stage_gpu_s,
            lm_cands,
            lm_fallback,
        },
    ))
}

fn walk_accepted_path(
    tree: &SpeculativeTree,
    sampled_rows: &[(u32, f32)],
) -> (Vec<usize>, Vec<u32>) {
    let mut accepted_nodes = vec![0usize];
    let mut emitted = Vec::new();
    let mut current = 0usize;

    loop {
        let sampled_tok = sampled_rows[current].0;
        emitted.push(sampled_tok);
        let next_match = tree
            .children_of(current)
            .into_iter()
            .find(|&child| tree.nodes[child].token == sampled_tok);
        let Some(matched_child) = next_match else {
            break;
        };
        accepted_nodes.push(matched_child);
        current = matched_child;
    }
    (accepted_nodes, emitted)
}

fn harvest_rejected_siblings(
    drafter: &mut SuffixDrafter,
    tree: &SpeculativeTree,
    accepted_nodes: &[usize],
    sampled_rows: &[(u32, f32)],
) {
    let mut path_tokens = Vec::with_capacity(accepted_nodes.len() + 1);
    for (step, &node_idx) in accepted_nodes.iter().enumerate() {
        path_tokens.push(tree.nodes[node_idx].token);
        let chosen_child = accepted_nodes.get(step + 1).copied();
        for child in tree.children_of(node_idx) {
            if Some(child) == chosen_child {
                continue;
            }
            path_tokens.push(tree.nodes[child].token);
            drafter.record_lookahead(&path_tokens, sampled_rows[child].0);
            path_tokens.pop();
        }
    }
}

/// Runs a hybrid speculative step: O(1) SAM suffix lookup + lookahead pool +
/// Coupled Gumbel-Max DSpark + EVICT MoE-optimal tree verification, falling
/// back to single-token decode when EVICT selects `M = 1`.
pub fn step_hybrid_speculative(
    engine: &mut Engine,
    cache: &mut ModelCache,
    drafter: &mut SuffixDrafter,
    last_token: u32,
    sampling: DecodeSampling,
) -> Result<(Vec<u32>, bool, bool, f64), Error> {
    let out =
        step_hybrid_speculative_with_dspark(engine, cache, drafter, None, (last_token, sampling))?;
    let total = out.total_gpu_s();
    Ok((
        out.emitted,
        out.draft_kind == DraftKind::Suffix,
        out.is_tree,
        total,
    ))
}

/// Runs a hybrid speculative step using SAM suffix lookup + optional 3-layer
/// GPU DSpark drafter + EVICT MoE-optimal tree verification.
pub fn step_hybrid_speculative_with_dspark(
    engine: &mut Engine,
    cache: &mut ModelCache,
    drafter: &mut SuffixDrafter,
    mut dspark: Option<&mut DSparkSession<'_>>,
    input: (u32, DecodeSampling),
) -> Result<StepOutcome, Error> {
    let (last_token, sampling) = input;
    let prefix_len = cache.seq_len;
    if sampling.max_spec_depth > 0
        && let Some((tree, used_suffix, draft_gpu_s)) = propose_hybrid_tree(
            engine,
            drafter,
            dspark.as_deref_mut(),
            (last_token, prefix_len),
            sampling,
        )?
    {
        let block_len = tree.nodes.len();
        let is_tree = !tree.is_linear();
        let (emitted, timing) =
            verify_tree_inner(engine, cache, &tree, sampling, (Some(drafter), dspark))?;
        drafter.extend(&emitted);
        let draft_kind = if used_suffix {
            DraftKind::Suffix
        } else {
            DraftKind::Dspark
        };
        return Ok(StepOutcome {
            emitted,
            draft_kind,
            is_tree,
            block_len,
            draft_gpu_s,
            verify_fwd_gpu_s: timing.fwd_gpu_s,
            lm_head_gpu_s: timing.lm_gpu_s,
            stage_gpu_s: timing.stage_gpu_s,
            lm_cands: timing.lm_cands,
            lm_fallback: timing.lm_fallback,
        });
    }
    step_single_token(engine, cache, drafter, dspark, (last_token, sampling))
}

fn step_single_token(
    engine: &mut Engine,
    cache: &mut ModelCache,
    drafter: &mut SuffixDrafter,
    dspark: Option<&mut DSparkSession<'_>>,
    input: (u32, DecodeSampling),
) -> Result<StepOutcome, Error> {
    let (last_token, sampling) = input;
    let prefix_len = cache.seq_len;
    let capture_visits: &[usize] = dspark
        .as_deref()
        .map_or(&[], |session| session.model.target_layer_ids());
    let pos = [prefix_len as u32];
    let spec = SamplingSpec {
        softcap: engine.text_config().final_logit_softcapping,
        temperature: sampling.temperature,
        seed: sampling.seed,
        position: prefix_len as u32,
    };
    let (sampled_rows, fused_gpu_s) = engine.forward_and_sample_batch_exact(
        &ForwardRequest {
            tokens: &[last_token],
            positions: None,
            tree_parents: None,
            tree_masks: None,
            record_spec_hist: false,
            capture_visits,
        },
        cache,
        (None, &pos, spec),
    )?;
    let token = sampled_rows[0].0;
    let (lm_cands, lm_fallback) = engine.last_lm_head_stats();
    let mut stage_gpu_s = 0.0;
    if let Some(session) = dspark {
        stage_gpu_s = session
            .model
            .stage_accepted_taps(session.cache, engine, 1, &[0])?;
    }
    drafter.push(token);
    Ok(StepOutcome {
        emitted: vec![token],
        draft_kind: DraftKind::None,
        is_tree: false,
        block_len: 1,
        draft_gpu_s: 0.0,
        verify_fwd_gpu_s: fused_gpu_s,
        lm_head_gpu_s: 0.0,
        stage_gpu_s,
        lm_cands,
        lm_fallback,
    })
}

fn propose_hybrid_tree(
    engine: &Engine,
    drafter: &SuffixDrafter,
    dspark: Option<&mut DSparkSession<'_>>,
    cursor: (u32, usize),
    sampling: DecodeSampling,
) -> Result<Option<(SpeculativeTree, bool, f64)>, Error> {
    let (last_token, prefix_len) = cursor;
    let max_nodes = (sampling.max_spec_depth + 1).min(MAX_SPEC_NODES);
    let sam_hit = drafter.draft_match(sampling.max_spec_depth);

    if let Some(matched) = &sam_hit
        && matched.is_high_confidence()
    {
        let mut cands = Vec::with_capacity(matched.tokens.len());
        push_linear_candidates(&mut cands, &matched.tokens, matched.per_token_prob());
        let cost = MoeCostModel::for_config(engine.text_config(), DraftOverhead::Zero);
        let tree = build_evict_tree(last_token, &cands, &cost, max_nodes);
        return Ok((tree.nodes.len() > 1).then_some((tree, true, 0.0)));
    }

    let draft_req = DraftRequest {
        last_token,
        max_depth: sampling.max_spec_depth,
        sampling: SamplingSpec {
            softcap: engine.text_config().final_logit_softcapping,
            temperature: sampling.temperature,
            seed: sampling.seed,
            position: prefix_len as u32,
        },
    };
    if let Some(session) = dspark
        && session.cache.has_context()
    {
        let (proposal, draft_gpu_s) =
            session
                .model
                .draft_block(session.cache, engine, draft_req)?;
        let tree = build_dspark_evict_tree(
            engine,
            last_token,
            proposal.candidates,
            sam_hit.as_ref(),
            max_nodes,
        );
        return Ok((tree.nodes.len() > 1).then_some((tree, false, draft_gpu_s)));
    }

    if let Some(legacy_dspark) = &engine.weights.dspark {
        let proposal = legacy_dspark.propose_draft(&engine.ctx, draft_req)?;
        let tree = build_dspark_evict_tree(
            engine,
            last_token,
            proposal.candidates,
            sam_hit.as_ref(),
            max_nodes,
        );
        return Ok((tree.nodes.len() > 1).then_some((tree, false, 0.0)));
    }

    let Some(matched) = sam_hit else {
        return Ok(None);
    };
    let mut cands = Vec::with_capacity(matched.tokens.len());
    push_linear_candidates(&mut cands, &matched.tokens, matched.per_token_prob());
    let cost = MoeCostModel::for_config(engine.text_config(), DraftOverhead::Zero);
    let tree = build_evict_tree(last_token, &cands, &cost, max_nodes);
    Ok((tree.nodes.len() > 1).then_some((tree, true, 0.0)))
}

fn build_dspark_evict_tree(
    engine: &Engine,
    last_token: u32,
    mut cands: Vec<CandidateNode>,
    sam_hit: Option<&suffix::SuffixMatch>,
    max_nodes: usize,
) -> SpeculativeTree {
    if let Some(matched) = sam_hit {
        push_linear_candidates(&mut cands, &matched.tokens, matched.per_token_prob());
    }
    let cost = MoeCostModel::for_config(engine.text_config(), DraftOverhead::Dspark);
    build_evict_tree(last_token, &cands, &cost, max_nodes)
}

#[cfg(test)]
mod tests {
    use super::dspark::DraftRequest;
    use super::suffix::{DraftSource, SuffixDrafter};
    use super::tree::{
        CandidateNode, DraftOverhead, MoeCostModel, SpeculativeTree, build_evict_tree,
        push_linear_candidates,
    };
    use super::{DecodeSampling, verify_speculative_tree};
    use crate::cache::ModelCache;
    use crate::config::{LoopConfig, ModelConfig, MtpConfig, TextConfig};
    use crate::engine::{Engine, ForwardRequest};
    use crate::float16::f32_to_f16;
    use crate::gpu::MetalContext;
    use crate::lm_head::{SamplingSpec, gumbel_noise, softcap_f32};
    use crate::weights::{DSparkWeights, ModelWeights, build_synthetic_host_model};

    fn test_config() -> ModelConfig {
        ModelConfig {
            model_type: "inkling2_loop".to_owned(),
            eos_token_id: 500,
            text_config: TextConfig {
                hidden_size: 64,
                num_hidden_layers: 6,
                vocab_size: 512,
                unpadded_vocab_size: Some(504),
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 32,
                d_rel: 16,
                rel_extent: 32,
                log_scaling_n_floor: Some(8.0),
                log_scaling_alpha: 0.1,
                rms_norm_eps: 1e-6,
                use_value_norm_no_gamma: true,
                qk_l2_clip_threshold: 22.627_417,
                rel_l2_clip_threshold: 8.0,
                local_layer_ids: vec![0, 2, 4],
                sconv_kernel_size: 4,
                final_logit_softcapping: 30.0,
                sliding_window_size: 16,
                n_layers_per_attn_res_block: 2,
                attn_res_normalize_values: true,
                n_routed_experts: 16,
                num_experts_per_tok: 4,
                intermediate_size: 64,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 4.0,
                loop_config: Some(LoopConfig {
                    core_start: 2,
                    core_end: 4,
                    num_passes: 3,
                    gate_rank: 16,
                    is_varloop: false,
                }),
                model_max_length: 128,
            },
            mtp_config: None,
        }
    }

    fn linear_req(tokens: &[u32]) -> ForwardRequest<'_> {
        ForwardRequest {
            tokens,
            positions: None,
            tree_parents: None,
            tree_masks: None,
            record_spec_hist: false,
            capture_visits: &[],
        }
    }

    fn run_plain_decode(
        engine: &mut Engine,
        config: &ModelConfig,
        prompt: &[u32],
        steps: usize,
        sampling: DecodeSampling,
    ) -> (Vec<u32>, ModelCache) {
        let mut cache = ModelCache::new(&engine.ctx, &config.text_config, 128).unwrap();
        for chunk in prompt[..prompt.len() - 1].chunks(16) {
            engine
                .forward_block(&linear_req(chunk), &mut cache)
                .unwrap();
        }
        let mut out_tokens = Vec::with_capacity(steps);
        let mut cur_tok = *prompt.last().unwrap();
        for _ in 0..steps {
            let pos = cache.seq_len as u32;
            engine
                .forward_block(&linear_req(&[cur_tok]), &mut cache)
                .unwrap();
            cur_tok = engine
                .sample_row_exact(
                    0,
                    SamplingSpec {
                        softcap: config.text_config.final_logit_softcapping,
                        temperature: sampling.temperature,
                        seed: sampling.seed,
                        position: pos,
                    },
                )
                .unwrap()
                .token;
            out_tokens.push(cur_tok);
        }
        (out_tokens, cache)
    }

    #[test]
    fn suffix_drafter_finds_arbitrary_length_sam_static_and_lookahead() {
        let mut prompt: Vec<u32> = (10..22).collect();
        prompt.extend_from_slice(&[99, 100, 101, 102]);
        prompt.extend(10..20);
        let drafter = SuffixDrafter::from_prompt(&prompt);
        let hit = drafter.draft_match(6).unwrap();
        assert_eq!(hit.match_len, 10);
        assert_eq!(hit.source, DraftSource::DynamicSam);
        assert_eq!(hit.tokens, vec![20, 21, 99, 100, 101, 102]);

        let static_corpus = [301u32, 302, 303, 304, 305, 306];
        let mut static_drafter =
            SuffixDrafter::from_prompt(&[301, 302, 303]).with_static_corpus(&static_corpus);
        let stat_hit = static_drafter.draft_match(4).unwrap();
        assert_eq!(stat_hit.source, DraftSource::StaticSam);
        assert_eq!(stat_hit.tokens, vec![304, 305, 306]);

        static_drafter.extend(&[410, 411, 412]);
        static_drafter.record_lookahead(&[410, 411, 412], 413);
        static_drafter.record_lookahead(&[411, 412, 413], 414);
        let pool_hit = static_drafter.draft_match(4).unwrap();
        assert_eq!(pool_hit.source, DraftSource::LookaheadPool);
        assert_eq!(pool_hit.tokens, vec![413, 414]);
    }

    #[test]
    fn evict_tree_adapts_budget_to_entropy_and_bimodal_forks() {
        let config = ModelConfig::inkling_2_mini();
        let cost = MoeCostModel::for_config(&config.text_config, DraftOverhead::Zero);

        let mut flat = Vec::new();
        push_linear_candidates(&mut flat, &[1, 2, 3, 4, 5, 6, 7, 8], 0.25);
        let flat_tree = build_evict_tree(0, &flat, &cost, 16);
        assert!(flat_tree.nodes.len() <= 2, "entropy spike should shrink M*");

        let mut high = Vec::new();
        push_linear_candidates(&mut high, &(1..=20).collect::<Vec<u32>>(), 0.96);
        let high_tree = build_evict_tree(0, &high, &cost, 24);
        assert!(
            high_tree.nodes.len() >= 12,
            "high-alpha SAM should expand M*"
        );

        let fork = vec![
            CandidateNode {
                token: 10,
                parent_cand: None,
                survival_prob: 0.48,
            },
            CandidateNode {
                token: 11,
                parent_cand: Some(0),
                survival_prob: 0.46,
            },
            CandidateNode {
                token: 12,
                parent_cand: Some(1),
                survival_prob: 0.44,
            },
            CandidateNode {
                token: 20,
                parent_cand: None,
                survival_prob: 0.42,
            },
            CandidateNode {
                token: 21,
                parent_cand: Some(3),
                survival_prob: 0.40,
            },
        ];
        let fork_tree = build_evict_tree(0, &fork, &cost, 8);
        assert!(!fork_tree.is_linear(), "bimodal fork must branch at root");
        assert_eq!(fork_tree.children_of(0).len(), 2);
    }

    #[test]
    fn speculative_tree_verification_matches_plain_autoregressive_token_for_token() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let config = test_config();
        let host = build_synthetic_host_model(config.clone(), 4242);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();

        let prompt = [3u32, 11, 29, 7];
        let sampling = DecodeSampling {
            temperature: 0.0,
            seed: 0,
            max_spec_depth: 4,
        };
        let (baseline, _) = run_plain_decode(&mut engine, &config, &prompt, 6, sampling);

        let mut spec_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        engine
            .forward_block(&linear_req(&prompt[..prompt.len() - 1]), &mut spec_cache)
            .unwrap();

        let mut tree = SpeculativeTree::with_root(*prompt.last().unwrap());
        let wrong_child = tree.add_child(0, (baseline[0] + 1) % 500);
        tree.add_child(wrong_child, 123);
        let right_child = tree.add_child(0, baseline[0]);
        tree.add_child(right_child, baseline[1]);
        tree.add_child(right_child, (baseline[1] + 5) % 500);

        let (round1, _) =
            verify_speculative_tree(&mut engine, &mut spec_cache, &tree, sampling).unwrap();
        assert_eq!(round1, baseline[0..3]);
        assert_eq!(spec_cache.seq_len, prompt.len() + 2);

        let lin_tree =
            SpeculativeTree::linear(baseline[2], &[baseline[3], (baseline[4] + 3) % 500, 99]);
        let (round2, _) =
            verify_speculative_tree(&mut engine, &mut spec_cache, &lin_tree, sampling).unwrap();
        assert_eq!(round2, baseline[3..5]);
    }

    #[test]
    fn coupled_gumbel_speculative_matches_plain_autoregressive_bit_exact() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let config = test_config();
        let host = build_synthetic_host_model(config.clone(), 7331);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();
        let prompt = [5u32, 19, 41, 88];

        for temp in [0.7f32, 1.0f32] {
            let sampling = DecodeSampling {
                temperature: temp,
                seed: 987_654_321,
                max_spec_depth: 5,
            };
            let (baseline, _) = run_plain_decode(&mut engine, &config, &prompt, 8, sampling);

            let mut spec_cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
            engine
                .forward_block(&linear_req(&prompt[..prompt.len() - 1]), &mut spec_cache)
                .unwrap();

            let mut tree = SpeculativeTree::with_root(*prompt.last().unwrap());
            tree.add_child(0, (baseline[0] + 7) % 500);
            let node1 = tree.add_child(0, baseline[0]);
            let node2 = tree.add_child(node1, baseline[1]);
            tree.add_child(node2, baseline[2]);
            tree.add_child(node1, (baseline[1] + 9) % 500);

            let (round1, _) =
                verify_speculative_tree(&mut engine, &mut spec_cache, &tree, sampling).unwrap();
            assert_eq!(round1, baseline[0..4]);

            let lin = SpeculativeTree::linear(
                baseline[3],
                &[baseline[4], baseline[5], (baseline[6] + 11) % 500, 17],
            );
            let (round2, _) =
                verify_speculative_tree(&mut engine, &mut spec_cache, &lin, sampling).unwrap();
            assert_eq!(round2, baseline[4..7]);
        }
    }

    #[test]
    fn evict_tree_and_sam_sliding_ring_wraparound_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let config = test_config();
        let host = build_synthetic_host_model(config.clone(), 5150);
        let weights = ModelWeights::from_host(&ctx, &host).unwrap();
        let mut engine = Engine::new(ctx, weights, 32).unwrap();

        // Prompt len 76 + 10 generated = 86 > sliding ring capacity (16 + 64 = 80).
        let prompt: Vec<u32> = (1..=76).map(|val| (val * 23) % 490).collect();
        let sampling = DecodeSampling {
            temperature: 0.0,
            seed: 0,
            max_spec_depth: 6,
        };
        let (baseline, ref_cache) = run_plain_decode(&mut engine, &config, &prompt, 10, sampling);

        let mut spec_cache = ModelCache::new(&engine.ctx, &config.text_config, 128).unwrap();
        for chunk in prompt[..prompt.len() - 1].chunks(16) {
            engine
                .forward_block(&linear_req(chunk), &mut spec_cache)
                .unwrap();
        }

        let mut emitted_all = Vec::new();
        let mut cur_tok = *prompt.last().unwrap();
        let rounds: [Vec<u32>; 4] = [
            vec![baseline[0], baseline[1], (baseline[2] + 3) % 490, 44],
            vec![(baseline[3] + 5) % 490, 77],
            vec![baseline[4], baseline[5], baseline[6], baseline[7]],
            vec![(baseline[9] + 2) % 490, 91],
        ];
        for (round_idx, draft) in rounds.iter().enumerate() {
            let tree = if round_idx == 2 {
                let mut branched = SpeculativeTree::linear(cur_tok, draft);
                branched.add_child(0, (draft[0] + 13) % 490);
                branched
            } else {
                SpeculativeTree::linear(cur_tok, draft)
            };
            let (step_out, _) =
                verify_speculative_tree(&mut engine, &mut spec_cache, &tree, sampling).unwrap();
            emitted_all.extend_from_slice(&step_out);
            cur_tok = *step_out.last().unwrap();
        }
        assert_eq!(emitted_all, baseline);
        assert_cache_parity(
            &spec_cache,
            &ref_cache,
            config.text_config.sliding_window_size,
        );
    }

    fn assert_cache_parity(spec_cache: &ModelCache, ref_cache: &ModelCache, window: usize) {
        assert_eq!(spec_cache.seq_len, ref_cache.seq_len);
        for (spec_v, ref_v) in spec_cache.visits.iter().zip(&ref_cache.visits) {
            let kv_width = spec_v.n_kv * spec_v.head_dim;
            let start = if spec_v.is_sliding {
                spec_cache.seq_len.saturating_sub(window)
            } else {
                0
            };
            for pos in start..spec_cache.seq_len {
                let slot = if spec_v.is_sliding {
                    pos % spec_v.capacity
                } else {
                    pos
                };
                let span = slot * kv_width..(slot + 1) * kv_width;
                assert_bf16_close(
                    &spec_v.k_cache.as_slice::<u16>()[span.clone()],
                    &ref_v.k_cache.as_slice::<u16>()[span.clone()],
                    "k_cache",
                );
                assert_bf16_close(
                    &spec_v.v_cache.as_slice::<u16>()[span.clone()],
                    &ref_v.v_cache.as_slice::<u16>()[span],
                    "v_cache",
                );
            }
            for slot in 0..4 {
                let max_diff = spec_v.conv_states[slot]
                    .as_slice::<f32>()
                    .iter()
                    .zip(ref_v.conv_states[slot].as_slice::<f32>())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-3,
                    "conv_states[{slot}] diverged by {max_diff}"
                );
            }
        }
    }

    fn assert_bf16_close(left: &[u16], right: &[u16], label: &str) {
        let max_diff = left
            .iter()
            .zip(right)
            .map(|(&lhs, &rhs)| {
                (crate::float16::bf16_to_f32(lhs) - crate::float16::bf16_to_f32(rhs)).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-2, "{label} diverged by {max_diff}");
    }

    fn build_test_dspark(
        ctx: &MetalContext,
        vocab: usize,
        rank: usize,
        tokens: (u32, u32, u32),
    ) -> DSparkWeights {
        let (last_tok, target_tok, next_tok) = tokens;
        let mut markov_w1 = vec![0.0f32; vocab * rank];
        markov_w1[last_tok as usize * rank] = 1.0;
        markov_w1[target_tok as usize * rank + 1] = 1.0;

        // Q4_0 bytes: 0x88 = (0, 0), 0x8F puts +7 on col 0, 0xF8 puts +7 on col 1.
        let mut q4_w = vec![0x88u8; vocab * (rank / 2)];
        q4_w[target_tok as usize * (rank / 2)] = 0x8F;
        q4_w[next_tok as usize * (rank / 2)] = 0xF8;
        let q4_s = vec![f32_to_f16(1.0); vocab * (rank / 32)];
        let bias = vec![0.0f32; vocab];

        DSparkWeights {
            config: MtpConfig {
                hidden_size: 64,
                num_hidden_layers: 1,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                head_dim: 32,
                intermediate_size: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0],
                sliding_window_size: 16,
                block_size: 4,
                markov_rank: rank,
                target_layer_ids: vec![1],
            },
            fuse_weight: vec![1.0],
            mask_embed: vec![0.0; 64],
            markov_w1,
            fold_q4_weights: ctx.upload_slice(&q4_w).unwrap(),
            fold_q4_scales: ctx.upload_slice(&q4_s).unwrap(),
            fold_bias: ctx.upload_slice(&bias).unwrap(),
        }
    }

    #[test]
    fn dspark_markov_coupled_gumbel_drafts_valid_tokens_within_vocab() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 256usize;
        let (last_tok, target_tok, next_tok) = (7u32, 200u32, 175u32);
        let dspark = build_test_dspark(&ctx, vocab, 32, (last_tok, target_tok, next_tok));

        let greedy = dspark
            .propose_draft(
                &ctx,
                DraftRequest {
                    last_token: last_tok,
                    max_depth: 2,
                    sampling: SamplingSpec {
                        softcap: 30.0,
                        temperature: 0.0,
                        seed: 0,
                        position: 10,
                    },
                },
            )
            .unwrap();
        assert_eq!(greedy.primary, vec![target_tok, next_tok]);

        let spec = SamplingSpec {
            softcap: 30.0,
            temperature: 1.0,
            seed: 42,
            position: 10,
        };
        let coupled = dspark
            .propose_draft(
                &ctx,
                DraftRequest {
                    last_token: last_tok,
                    max_depth: 1,
                    sampling: spec,
                },
            )
            .unwrap();
        let expected_tok = (0..vocab as u32)
            .max_by(|&left, &right| {
                let score_of = |tok: u32| {
                    let raw = if tok == target_tok { 7.0 } else { 0.0 };
                    softcap_f32(raw, spec.softcap) / spec.temperature
                        + gumbel_noise(spec.seed, spec.position, tok)
                };
                score_of(left).total_cmp(&score_of(right))
            })
            .unwrap();
        assert_eq!(coupled.primary[0], expected_tok);
    }
}
