//! The two small JSON files that describe a model: its shape, and how its
//! authors recommend picking tokens.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// `config.json`: the sizes of everything in the model.
///
/// The values in brackets are Qwen3-0.6B's.
#[derive(Deserialize)]
pub struct Config {
    model_type: String,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    /// Older files keep the RoPE base here...
    #[serde(default)]
    rope_theta: Option<f32>,
    /// ...and newer ones keep it in here.
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,

    /// How many different tokens there are. [151936]
    pub vocab_size: usize,
    /// Length of the vector that represents one token. [1024]
    pub hidden_size: usize,
    /// Length of the wider vector inside the feed-forward step. [3072]
    pub intermediate_size: usize,
    /// How many layers the vector passes through. [28]
    #[serde(rename = "num_hidden_layers")]
    pub layers: usize,
    /// How many separate questions attention asks per layer. [16]
    #[serde(rename = "num_attention_heads")]
    pub heads: usize,
    /// How many sets of keys and values answer them. [8]
    #[serde(rename = "num_key_value_heads")]
    pub kv_heads: usize,
    /// Length of one query, key or value vector. [128]
    pub head_dim: usize,
    /// Keeps normalisation from dividing by zero. [0.000001]
    #[serde(rename = "rms_norm_eps")]
    pub norm_eps: f32,
    /// The longest text the model can handle, in tokens. [40960]
    #[serde(rename = "max_position_embeddings")]
    pub max_positions: usize,
    /// Whether the token table doubles as the output table. [true]
    #[serde(rename = "tie_word_embeddings")]
    pub tied_embeddings: bool,
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_type: String,
    rope_theta: f32,
}

impl Config {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let config: Self = read_json(&model_dir.join("config.json"))?;
        config.check()?;
        Ok(config)
    }

    /// The base of RoPE's rotation speeds. [1000000]
    pub fn rope_theta(&self) -> Result<f32> {
        self.rope_theta
            .or(self.rope_parameters.as_ref().map(|rope| rope.rope_theta))
            .context("config.json has no rope_theta")
    }

    /// Refuses models this engine would run without an error, but wrongly.
    fn check(&self) -> Result<()> {
        ensure!(
            self.model_type == "qwen3",
            "only Qwen3 models are supported, and this is {}",
            self.model_type
        );
        ensure!(self.hidden_act == "silu", "unsupported hidden_act");
        ensure!(!self.attention_bias, "attention_bias is not supported");
        ensure!(!self.use_sliding_window, "sliding window is not supported");
        ensure!(
            self.rope_scaling.is_none()
                && self
                    .rope_parameters
                    .as_ref()
                    .is_none_or(|rope| rope.rope_type == "default"),
            "RoPE scaling is not supported"
        );
        ensure!(
            self.kv_heads > 0 && self.heads.is_multiple_of(self.kv_heads),
            "{} heads cannot share {} key/value heads evenly",
            self.heads,
            self.kv_heads
        );
        ensure!(self.head_dim.is_multiple_of(2), "head_dim must be even");
        Ok(())
    }
}

/// `generation_config.json`: recommended sampling settings.
#[derive(Deserialize)]
pub struct GenerationConfig {
    /// Tokens that mean "I have finished".
    #[serde(rename = "eos_token_id")]
    pub stop_tokens: Vec<u32>,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl GenerationConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        read_json(&model_dir.join("generation_config.json"))
    }
}

pub(crate) fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}
