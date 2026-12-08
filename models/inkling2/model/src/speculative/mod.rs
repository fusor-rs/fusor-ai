//! Hybrid 100%-exact speculative decoding engine for Inkling 2 Mini.
//!
//! Combines:
//! 1. Zero-cost CPU Suffix-Lookup drafting (tool calls, JSON, repeated spans).
//! 2. Confidence-gated quantized DSpark drafting (when `mtp.safetensors` is present).
//! 3. Compact MoE-aware Speculative Tree Verification in a single target pass.
//! 4. Exact Cauchy-Schwarz `lm_head` sampling with position-seeded Gumbel-max
//!    so every accepted token is mathematically identical to plain autoregressive
//!    decoding (100% intelligence-preserving!).

pub mod dspark;
pub mod suffix;
pub mod tree;

use crate::Error;
use crate::cache::ModelCache;
use crate::engine::{Engine, ForwardRequest};
use crate::lm_head::SamplingSpec;
use suffix::SuffixDrafter;
use tree::SpeculativeTree;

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

/// Verifies a speculative tree in ONE target GPU pass and commits the exact
/// accepted path transactionally into `cache`.
///
/// Guarantees bit-exact token equivalence with plain autoregressive decoding
/// for both greedy (`temperature == 0`) and position-seeded Gumbel-max sampling!
pub fn verify_speculative_tree(
    engine: &mut Engine,
    cache: &mut ModelCache,
    tree: &SpeculativeTree,
    sampling: DecodeSampling,
) -> Result<(Vec<u32>, f64), Error> {
    let block_len = tree.nodes.len();
    let prefix_len = cache.seq_len;
    let tokens = tree.tokens();
    let positions = tree.positions(prefix_len);
    let parents = tree.parents();
    let masks = tree.masks();
    let linear = tree.is_linear();

    cache.begin_speculative(block_len);
    let out = engine.forward_block(
        &ForwardRequest {
            tokens: &tokens,
            positions: (!linear).then_some(positions.as_slice()),
            tree_parents: (!linear).then_some(parents.as_slice()),
            tree_masks: (!linear).then_some(masks.as_slice()),
            record_spec_hist: true,
            capture_visits: &[],
        },
        cache,
    )?;

    let softcap = engine.text_config().final_logit_softcapping;
    let mut accepted_nodes = vec![0usize];
    let mut emitted = Vec::new();
    let mut current = 0usize;

    loop {
        let pos = (prefix_len + tree.nodes[current].depth as usize) as u32;
        let sampled = engine.sample_row_exact(
            current,
            SamplingSpec {
                softcap,
                temperature: sampling.temperature,
                seed: sampling.seed,
                position: pos,
            },
        )?;
        emitted.push(sampled.token);

        let next_match = tree
            .children_of(current)
            .into_iter()
            .find(|&child| tree.nodes[child].token == sampled.token);
        let Some(matched_child) = next_match else {
            break;
        };
        accepted_nodes.push(matched_child);
        current = matched_child;
    }

    cache.commit_speculative_path(block_len, &accepted_nodes);
    Ok((emitted, out.gpu_seconds))
}

/// Runs a full hybrid speculative generation step starting from `last_token`,
/// picking Suffix-Lookup first, then confidence-gated DSpark tree drafting
/// (when `mtp.safetensors` is loaded and `last_taps` are supplied), and falling
/// back to single-token decode.
pub fn step_hybrid_speculative(
    engine: &mut Engine,
    cache: &mut ModelCache,
    drafter: &mut SuffixDrafter,
    last_token: u32,
    sampling: DecodeSampling,
) -> Result<(Vec<u32>, bool, bool, f64), Error> {
    if sampling.max_spec_depth > 0 {
        let suffix_draft = drafter.draft(sampling.max_spec_depth);
        if !suffix_draft.is_empty() {
            let tree = SpeculativeTree::linear(last_token, &suffix_draft);
            let (emitted, gpu_s) = verify_speculative_tree(engine, cache, &tree, sampling)?;
            drafter.extend(&emitted);
            return Ok((emitted, true, false, gpu_s));
        }
        if let Some(dspark) = &engine.weights.dspark {
            let hidden = engine.text_config().hidden_size;
            let tap_row = engine.arena.final_normed.as_slice::<u16>()[..hidden].to_vec();
            let proposal = dspark.propose_draft(
                &engine.ctx,
                &[tap_row.as_slice()],
                hidden,
                sampling.max_spec_depth,
            )?;
            let tree = SpeculativeTree::branched(last_token, &proposal.primary, proposal.alt_first);
            let is_tree = !tree.is_linear();
            let (emitted, gpu_s) = verify_speculative_tree(engine, cache, &tree, sampling)?;
            drafter.extend(&emitted);
            return Ok((emitted, false, is_tree, gpu_s));
        }
    }

    let prefix_len = cache.seq_len;
    let out = engine.forward_block(
        &ForwardRequest {
            tokens: &[last_token],
            positions: None,
            tree_parents: None,
            tree_masks: None,
            record_spec_hist: false,
            capture_visits: &[],
        },
        cache,
    )?;
    let sampled = engine.sample_row_exact(
        0,
        SamplingSpec {
            softcap: engine.text_config().final_logit_softcapping,
            temperature: sampling.temperature,
            seed: sampling.seed,
            position: prefix_len as u32,
        },
    )?;
    drafter.push(sampled.token);
    Ok((vec![sampled.token], false, false, out.gpu_seconds))
}

#[cfg(test)]
mod tests {
    use super::suffix::SuffixDrafter;
    use super::tree::SpeculativeTree;
    use super::{DecodeSampling, verify_speculative_tree};
    use crate::cache::ModelCache;
    use crate::config::{LoopConfig, ModelConfig, TextConfig};
    use crate::engine::{Engine, ForwardRequest};
    use crate::gpu::MetalContext;
    use crate::lm_head::SamplingSpec;
    use crate::weights::{ModelWeights, build_synthetic_host_model};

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

    #[test]
    fn suffix_drafter_finds_exact_repeated_continuation() {
        let prompt = [10u32, 20, 30, 40, 50, 60, 70, 10, 20, 30];
        let drafter = SuffixDrafter::from_prompt(&prompt);
        assert_eq!(drafter.draft(4), vec![40, 50, 60, 70]);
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
    ) -> Vec<u32> {
        let mut cache = ModelCache::new(&engine.ctx, &config.text_config, 64).unwrap();
        engine
            .forward_block(&linear_req(&prompt[..prompt.len() - 1]), &mut cache)
            .unwrap();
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
        out_tokens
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
        let baseline = run_plain_decode(&mut engine, &config, &prompt, 6, sampling);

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

        let pos = spec_cache.seq_len as u32;
        engine
            .forward_block(&linear_req(&[baseline[4]]), &mut spec_cache)
            .unwrap();
        let final_tok = engine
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
        assert_eq!(final_tok, baseline[5]);
    }
}
