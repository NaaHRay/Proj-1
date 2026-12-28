//! The Qwen3 model itself.
//!
//! One vector per token, `hidden`, travels through the model. Each layer adds
//! to it twice: once with what attention found in earlier tokens, and once with
//! what the feed-forward step made of that. At the end, `hidden` is compared
//! with every token in the vocabulary to score what should come next.

use std::path::Path;

use anyhow::{Result, ensure};

use crate::cache::{KvCache, LayerCache};
use crate::config::Config;
use crate::ops::{Matrix, add, add_scaled, dot, rms_norm, silu, softmax};
use crate::rope::{Rope, Rotation};
use crate::safetensors::SafeTensors;

pub struct Model {
    pub config: Config,
    rope: Rope,
    /// One row per token: the vector that token starts out as.
    embed_tokens: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// One row per token, to score `hidden` against. `None` if the model uses
    /// `embed_tokens` for this too.
    lm_head: Option<Matrix>,
}

struct Layer {
    input_norm: Vec<f32>,
    attention: Attention,
    post_attention_norm: Vec<f32>,
    feed_forward: FeedForward,
}

struct Attention {
    q_proj: Matrix,
    k_proj: Matrix,
    v_proj: Matrix,
    o_proj: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct FeedForward {
    gate_proj: Matrix,
    up_proj: Matrix,
    down_proj: Matrix,
}

/// Receives the name and value of each intermediate result, using Hugging
/// Face's names. This is how the test rig sees inside the model.
pub type Probe<'a> = &'a mut dyn FnMut(&str, &[f32]);

impl Model {
    /// Loads `config.json` and `model.safetensors` from a model's folder.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let config = Config::load(model_dir)?;
        let weights = Weights(SafeTensors::open(&model_dir.join("model.safetensors"))?);

        let hidden = config.hidden_size;
        let layers = (0..config.layers)
            .map(|index| Layer::load(&weights, &config, index))
            .collect::<Result<_>>()?;
        let lm_head = if config.tied_embeddings {
            None
        } else {
            Some(weights.matrix("lm_head", config.vocab_size, hidden)?)
        };
        Ok(Self {
            rope: Rope::new(config.head_dim, config.rope_theta()?),
            embed_tokens: weights.matrix("model.embed_tokens", config.vocab_size, hidden)?,
            layers,
            norm: weights.vector("model.norm", hidden)?,
            lm_head,
            config,
        })
    }

    /// Runs one token through every layer and stores it in `cache`. Returns the
    /// final `hidden`; pass it to [`Model::logits`] to score the next token.
    pub fn forward(&self, token: u32, cache: &mut KvCache) -> Vec<f32> {
        self.forward_probed(token, cache, &mut |_, _| {})
    }

    /// [`Model::forward`], also reporting every intermediate result.
    pub fn forward_probed(&self, token: u32, cache: &mut KvCache, probe: Probe) -> Vec<f32> {
        let rotation = self.rope.at(cache.len());
        let mut hidden = self.embed_tokens.row(token as usize).to_vec();
        probe("model.embed_tokens", &hidden);

        for (index, layer) in self.layers.iter().enumerate() {
            let name = format!("model.layers.{index}");
            let mut probe = |part: &str, value: &[f32]| probe(&format!("{name}{part}"), value);
            layer.forward(
                &mut hidden,
                &rotation,
                &mut cache.layers[index],
                &self.config,
                &mut probe,
            );
        }
        cache.token_done();

        let hidden = rms_norm(&hidden, &self.norm, self.config.norm_eps);
        probe("model.norm", &hidden);
        hidden
    }

    /// Scores every token in the vocabulary as the next one. Higher is likelier.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.lm_head
            .as_ref()
            .unwrap_or(&self.embed_tokens)
            .mul(hidden)
    }
}

impl Layer {
    fn load(weights: &Weights, config: &Config, index: usize) -> Result<Self> {
        let name = |part: &str| format!("model.layers.{index}.{part}");
        let matrix = |part, rows, cols| weights.matrix(&name(part), rows, cols);
        let vector = |part, len| weights.vector(&name(part), len);

        let hidden = config.hidden_size;
        let wide = config.intermediate_size;
        let queries = config.heads * config.head_dim;
        let keys = config.kv_heads * config.head_dim;
        Ok(Self {
            input_norm: vector("input_layernorm", hidden)?,
            attention: Attention {
                q_proj: matrix("self_attn.q_proj", queries, hidden)?,
                k_proj: matrix("self_attn.k_proj", keys, hidden)?,
                v_proj: matrix("self_attn.v_proj", keys, hidden)?,
                o_proj: matrix("self_attn.o_proj", hidden, queries)?,
                q_norm: vector("self_attn.q_norm", config.head_dim)?,
                k_norm: vector("self_attn.k_norm", config.head_dim)?,
            },
            post_attention_norm: vector("post_attention_layernorm", hidden)?,
            feed_forward: FeedForward {
                gate_proj: matrix("mlp.gate_proj", wide, hidden)?,
                up_proj: matrix("mlp.up_proj", wide, hidden)?,
                down_proj: matrix("mlp.down_proj", hidden, wide)?,
            },
        })
    }

    fn forward(
        &self,
        hidden: &mut [f32],
        rotation: &Rotation,
        cache: &mut LayerCache,
        config: &Config,
        probe: Probe,
    ) {
        let normed = rms_norm(hidden, &self.input_norm, config.norm_eps);
        probe(".input_layernorm", &normed);
        let found = self
            .attention
            .forward(&normed, rotation, cache, config, probe);
        add(hidden, &found);

        let normed = rms_norm(hidden, &self.post_attention_norm, config.norm_eps);
        probe(".post_attention_layernorm", &normed);
        let thought = self.feed_forward.forward(&normed);
        probe(".mlp.down_proj", &thought);
        add(hidden, &thought);
        probe("", hidden);
    }
}

impl Attention {
    /// "Which earlier tokens matter here, and what do they say?"
    ///
    /// The current token makes queries (what am I looking for?). Every token has
    /// keys (what do I offer?) and values (what do I say?). Each head compares
    /// its query with all the keys, and mixes the values in proportion.
    fn forward(
        &self,
        x: &[f32],
        rotation: &Rotation,
        cache: &mut LayerCache,
        config: &Config,
        probe: Probe,
    ) -> Vec<f32> {
        let dim = config.head_dim;
        let normed_heads = |projected: Vec<f32>, weight: &[f32]| -> Vec<f32> {
            projected
                .chunks_exact(dim)
                .flat_map(|head| rms_norm(head, weight, config.norm_eps))
                .collect()
        };
        let mut queries = normed_heads(self.q_proj.mul(x), &self.q_norm);
        let mut keys = normed_heads(self.k_proj.mul(x), &self.k_norm);
        let values = self.v_proj.mul(x);
        probe(".self_attn.q_norm", &queries);
        probe(".self_attn.k_norm", &keys);
        probe(".self_attn.v_proj", &values);

        // Mark the position in queries and keys only: position decides who gets
        // listened to, not what they say.
        for head in queries.chunks_exact_mut(dim) {
            rotation.apply(head);
        }
        for head in keys.chunks_exact_mut(dim) {
            rotation.apply(head);
        }
        cache.keys.extend(keys);
        cache.values.extend(values);

        // Neighbouring query heads share one key/value head, to save memory.
        let queries_per_kv_head = config.heads / config.kv_heads;
        // Longer vectors give bigger dot products; this evens that out.
        let scale = 1.0 / (dim as f32).sqrt();
        let token_width = config.kv_heads * dim;

        let mut output = vec![0.0; queries.len()];
        for (head, (query, output)) in queries
            .chunks_exact(dim)
            .zip(output.chunks_exact_mut(dim))
            .enumerate()
        {
            let start = head / queries_per_kv_head * dim;
            let this_head = start..start + dim;

            // The cache holds this token and earlier ones, never later ones, so
            // the "causal mask" that other implementations need is automatic.
            let mut shares: Vec<f32> = cache
                .keys
                .chunks_exact(token_width)
                .map(|token| dot(query, &token[this_head.clone()]) * scale)
                .collect();
            softmax(&mut shares);
            for (share, token) in shares.iter().zip(cache.values.chunks_exact(token_width)) {
                add_scaled(output, &token[this_head.clone()], *share);
            }
        }

        let output = self.o_proj.mul(&output);
        probe(".self_attn.o_proj", &output);
        output
    }
}

impl FeedForward {
    /// "What follows from that?" Widens the vector, lets `gate` decide how much
    /// of each entry in `up` gets through, and narrows it again.
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let gate = self.gate_proj.mul(x);
        let up = self.up_proj.mul(x);
        let gated: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        self.down_proj.mul(&gated)
    }
}

/// The weights file, with a shape check on everything read from it.
struct Weights(SafeTensors);

impl Weights {
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        let data = self.read(name, &[rows, cols])?;
        Ok(Matrix { cols, data })
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.read(name, &[len])
    }

    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.0.floats(&format!("{name}.weight"))?;
        ensure!(
            tensor.shape == shape,
            "{name}: config.json implies shape {shape:?}, but the file has {:?}",
            tensor.shape
        );
        Ok(tensor.data)
    }
}
