//! One ongoing text: the model, plus its memory of what came before.

use anyhow::{Result, ensure};

use crate::cache::KvCache;
use crate::model::Model;

/// A model that is ready to run, on whatever hardware.
pub trait LanguageModel {
    /// The longest text it can handle, in tokens.
    fn max_positions(&self) -> usize;
    fn vocab_size(&self) -> usize;
    /// Runs one token. The model remembers the tokens at earlier positions, and
    /// forgets any at this position or later.
    fn run(&mut self, token: u32, position: usize) -> Result<()>;
    /// Scores every token as the one to follow the last one that was run.
    fn logits(&mut self) -> Result<Vec<f32>>;
}

/// The reference engine as a [`LanguageModel`].
pub struct CpuModel<'a> {
    model: &'a Model,
    cache: KvCache,
    hidden: Vec<f32>,
}

impl<'a> CpuModel<'a> {
    pub fn new(model: &'a Model) -> Self {
        Self {
            model,
            cache: KvCache::new(&model.config),
            hidden: Vec::new(),
        }
    }
}

impl LanguageModel for CpuModel<'_> {
    fn max_positions(&self) -> usize {
        self.model.config.max_positions
    }

    fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }

    fn run(&mut self, token: u32, position: usize) -> Result<()> {
        self.cache.truncate(position);
        self.hidden = self.model.forward(token, &mut self.cache);
        Ok(())
    }

    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.model.logits(&self.hidden))
    }
}

pub struct Session<'a> {
    model: Box<dyn LanguageModel + 'a>,
    /// The tokens the model remembers, in order.
    tokens: Vec<u32>,
}

impl<'a> Session<'a> {
    pub fn new(model: impl LanguageModel + 'a) -> Self {
        Self {
            model: Box::new(model),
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
        self.tokens.truncate(keep);
        for token in &prompt[keep..] {
            self.step(*token)?;
        }
        self.model.logits()
    }

    /// Adds one token to the text, and scores what comes next.
    pub fn write(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step(token)?;
        self.model.logits()
    }

    /// How many more tokens fit.
    pub fn space_left(&self) -> usize {
        self.model.max_positions() - self.tokens.len()
    }

    fn step(&mut self, token: u32) -> Result<()> {
        ensure!(
            self.space_left() > 0,
            "the text is longer than the {} tokens this model can handle",
            self.model.max_positions()
        );
        ensure!(
            (token as usize) < self.model.vocab_size(),
            "token {token} is outside the model's vocabulary"
        );
        self.model.run(token, self.tokens.len())?;
        self.tokens.push(token);
        Ok(())
    }
}
