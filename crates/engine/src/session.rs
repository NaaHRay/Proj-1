//! One ongoing text: the model, plus its memory of what came before.

use anyhow::{Result, ensure};

use crate::cache::KvCache;
use crate::model::Model;

pub struct Session<'a> {
    model: &'a Model,
    cache: KvCache,
    /// The tokens in `cache`, in order.
    tokens: Vec<u32>,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model) -> Self {
        Self {
            cache: KvCache::new(&model.config),
            model,
            tokens: Vec::new(),
        }
    }

    /// Makes `prompt` the whole text so far, and scores what comes next.
    ///
    /// If it starts the same way as the current text, that part is not computed
    /// again. In a chat, this means only the newest messages cost time.
    pub fn read(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        ensure!(!prompt.is_empty(), "the prompt is empty");
        let same = self
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(old, new)| old == new)
            .count();
        // Always run the last token, because its result is what gets scored.
        let keep = same.min(prompt.len() - 1);
        self.cache.truncate(keep);
        self.tokens.truncate(keep);

        let mut hidden = Vec::new();
        for token in &prompt[keep..] {
            hidden = self.step(*token)?;
        }
        Ok(self.model.logits(&hidden))
    }

    /// Adds one token to the text, and scores what comes next.
    pub fn write(&mut self, token: u32) -> Result<Vec<f32>> {
        let hidden = self.step(token)?;
        Ok(self.model.logits(&hidden))
    }

    /// How many more tokens fit.
    pub fn space_left(&self) -> usize {
        self.model.config.max_positions - self.tokens.len()
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(
            self.space_left() > 0,
            "the text is longer than the {} tokens this model can handle",
            self.model.config.max_positions
        );
        ensure!(
            (token as usize) < self.model.config.vocab_size,
            "token {token} is outside the model's vocabulary"
        );
        self.tokens.push(token);
        Ok(self.model.forward(token, &mut self.cache))
    }
}
