//! The KV cache: what attention remembers about earlier tokens.
//!
//! A token's key and value never change once computed, because tokens only look
//! backwards. Keeping them means each new token costs one pass, instead of
//! running the whole text again.

use crate::config::Config;

pub struct KvCache {
    /// Numbers per token in each list below: `kv_heads * head_dim`.
    width: usize,
    /// How many tokens are remembered.
    len: usize,
    pub(crate) layers: Vec<LayerCache>,
}

/// One layer's keys and values. Token 0's come first, then token 1's, and so
/// on; within a token, head 0's come first.
#[derive(Default)]
pub(crate) struct LayerCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl KvCache {
    pub fn new(config: &Config) -> Self {
        Self {
            width: config.kv_heads * config.head_dim,
            len: 0,
            layers: (0..config.layers).map(|_| LayerCache::default()).collect(),
        }
    }

    /// How many tokens are remembered, which is also the next token's position.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Called once every layer has stored its keys and values for a token.
    pub(crate) fn token_done(&mut self) {
        self.len += 1;
        debug_assert!(
            self.layers
                .iter()
                .all(|layer| layer.keys.len() == self.len * self.width)
        );
    }

    /// Forgets everything after the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        for layer in &mut self.layers {
            layer.keys.truncate(self.len * self.width);
            layer.values.truncate(self.len * self.width);
        }
    }
}
