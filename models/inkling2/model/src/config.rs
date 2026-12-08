use crate::Error;
use serde::Deserialize;
use std::fs;
use std::path::Path;

pub const DEFAULT_CORE_START: usize = 6;
pub const DEFAULT_CORE_END: usize = 18;
pub const DEFAULT_NUM_PASSES: usize = 3;
pub const DEFAULT_BLOCK_LAYERS: usize = 6;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 200_006;
pub const DEFAULT_PAD_TOKEN_ID: u32 = 199_999;

#[derive(Clone, Debug, Deserialize)]
pub struct ModelConfig {
    pub model_type: String,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    pub text_config: TextConfig,
    #[serde(default)]
    pub mtp_config: Option<MtpConfig>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: Option<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    pub log_scaling_n_floor: Option<f32>,
    #[serde(default = "default_log_alpha")]
    pub log_scaling_alpha: f32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    #[serde(default = "default_qk_clip")]
    pub qk_l2_clip_threshold: f32,
    #[serde(default = "default_rel_clip")]
    pub rel_l2_clip_threshold: f32,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "default_sconv_kernel")]
    pub sconv_kernel_size: usize,
    #[serde(default = "default_final_softcap")]
    pub final_logit_softcapping: f32,
    #[serde(default = "default_sliding_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_block_layers")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_mlp_gate_cap")]
    pub mlp_gate_softcap: f32,
    #[serde(default = "default_mlp_up_cap")]
    pub mlp_up_softcap: f32,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default)]
    pub loop_config: Option<LoopConfig>,
    #[serde(default = "default_max_len")]
    pub model_max_length: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "default_sliding_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_markov_rank")]
    pub markov_rank: usize,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
}

impl ModelConfig {
    pub fn load(folder: &Path) -> Result<Self, Error> {
        let path = folder.join("config.json");
        let text = fs::read_to_string(&path).map_err(|source| Error::io(&path, source))?;
        let config: Self =
            serde_json::from_str(&text).map_err(|source| Error::json(&path, source))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), Error> {
        let text = &self.text_config;
        if text.hidden_size == 0 || !text.hidden_size.is_multiple_of(32) {
            return Err(Error::Config(
                "hidden_size must be a positive multiple of 32".to_owned(),
            ));
        }
        if text.head_dim == 0 || text.head_dim > 128 || !text.head_dim.is_multiple_of(32) {
            return Err(Error::Config(
                "head_dim must be a multiple of 32 up to 128".to_owned(),
            ));
        }
        if text.num_attention_heads == 0
            || text.num_key_value_heads == 0
            || !text
                .num_attention_heads
                .is_multiple_of(text.num_key_value_heads)
        {
            return Err(Error::Config(
                "num_attention_heads must be divisible by num_key_value_heads".to_owned(),
            ));
        }
        if let Some(looped) = &text.loop_config {
            let valid = looped.core_start < looped.core_end
                && looped.core_end <= text.num_hidden_layers
                && looped.num_passes >= 1
                && !looped.is_varloop;
            if !valid {
                return Err(Error::Config(format!("invalid loop_config: {looped:?}")));
            }
        }
        Ok(())
    }

    /// Official Inkling 2 Mini dimensions (24 physical layers, 48 visits, 26.4B total).
    pub fn inkling_2_mini() -> Self {
        let global = [5, 11, 17, 23];
        let local: Vec<usize> = (0..24).filter(|layer| !global.contains(layer)).collect();
        Self {
            model_type: "inkling2_loop".to_owned(),
            eos_token_id: DEFAULT_EOS_TOKEN_ID,
            text_config: TextConfig {
                hidden_size: 2304,
                num_hidden_layers: 24,
                vocab_size: 201_024,
                unpadded_vocab_size: Some(200_058),
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                d_rel: 16,
                rel_extent: 1024,
                log_scaling_n_floor: Some(8192.0),
                log_scaling_alpha: 0.1,
                rms_norm_eps: 1e-6,
                use_value_norm_no_gamma: true,
                qk_l2_clip_threshold: 22.627_417,
                rel_l2_clip_threshold: 8.0,
                local_layer_ids: local,
                sconv_kernel_size: 4,
                final_logit_softcapping: 30.0,
                sliding_window_size: 1024,
                n_layers_per_attn_res_block: DEFAULT_BLOCK_LAYERS,
                attn_res_normalize_values: true,
                n_routed_experts: 128,
                num_experts_per_tok: 8,
                intermediate_size: 1152,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 8.0,
                loop_config: Some(LoopConfig {
                    core_start: DEFAULT_CORE_START,
                    core_end: DEFAULT_CORE_END,
                    num_passes: DEFAULT_NUM_PASSES,
                    gate_rank: 64,
                    is_varloop: false,
                }),
                model_max_length: 1_048_576,
            },
            mtp_config: Some(MtpConfig {
                hidden_size: 2304,
                num_hidden_layers: 3,
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                intermediate_size: 9216,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0, 2],
                sliding_window_size: 1024,
                block_size: 8,
                markov_rank: 256,
                target_layer_ids: vec![5, 23, 41, 48],
            }),
        }
    }
}

impl TextConfig {
    pub fn unpadded_vocab(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    pub fn is_sliding(&self, layer_idx: usize) -> bool {
        if !self.local_layer_ids.is_empty() {
            return self.local_layer_ids.contains(&layer_idx);
        }
        !(layer_idx + 1).is_multiple_of(self.n_layers_per_attn_res_block)
    }

    pub fn layer_visits(&self) -> Vec<usize> {
        let Some(looped) = &self.loop_config else {
            return (0..self.num_hidden_layers).collect();
        };
        let mut visits = Vec::with_capacity(
            looped.core_start
                + (looped.core_end - looped.core_start) * looped.num_passes
                + (self.num_hidden_layers - looped.core_end),
        );
        visits.extend(0..looped.core_start);
        for _ in 0..looped.num_passes {
            visits.extend(looped.core_start..looped.core_end);
        }
        visits.extend(looped.core_end..self.num_hidden_layers);
        visits
    }

    pub fn is_core_layer(&self, layer_idx: usize) -> bool {
        self.loop_config
            .as_ref()
            .is_some_and(|looped| (looped.core_start..looped.core_end).contains(&layer_idx))
    }
}

fn default_eos_token_id() -> u32 {
    DEFAULT_EOS_TOKEN_ID
}
fn default_d_rel() -> usize {
    16
}
fn default_rel_extent() -> usize {
    1024
}
fn default_log_alpha() -> f32 {
    0.1
}
fn default_rms_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_qk_clip() -> f32 {
    22.627_417
}
fn default_rel_clip() -> f32 {
    8.0
}
fn default_sconv_kernel() -> usize {
    4
}
fn default_final_softcap() -> f32 {
    30.0
}
fn default_sliding_window() -> usize {
    1024
}
fn default_block_layers() -> usize {
    DEFAULT_BLOCK_LAYERS
}
fn default_mlp_gate_cap() -> f32 {
    4.0
}
fn default_mlp_up_cap() -> f32 {
    25.0
}
fn default_route_scale() -> f32 {
    8.0
}
fn default_max_len() -> usize {
    1_048_576
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_block_size() -> usize {
    8
}
fn default_markov_rank() -> usize {
    256
}
