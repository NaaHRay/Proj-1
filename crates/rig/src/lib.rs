//! The test rig: checks everything else.
//!
//! `scripts/reference.py` runs a model with Hugging Face's implementation and
//! saves what it did. The functions here run ours and compare, for the
//! reference engine and the compiled model alike. [`fuzz`] checks the compiler
//! on random programs.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use device::model::CompiledModel;
use engine::cache::KvCache;
use engine::model::Model;
use engine::safetensors::SafeTensors;
use engine::sampler::best;
use engine::session::{LanguageModel, Session};
use engine::tokenizer::Tokenizer;
use serde::Deserialize;

pub mod fuzz;
pub mod proof;
pub mod steps;

/// How well one intermediate result matches.
pub struct Match {
    /// Hugging Face's name for it, such as `model.layers.3.mlp.down_proj`.
    pub name: String,
    /// The worst error at any token, relative to the size of the correct
    /// answer: 0.01 means 1% off.
    pub error: f32,
}

/// Every intermediate result of one run.
#[derive(Default)]
pub struct Trace {
    /// The names, in the order they were computed.
    order: Vec<String>,
    /// For each name, one entry per token.
    results: BTreeMap<String, Vec<Vec<f32>>>,
}

impl Trace {
    fn record(&mut self, name: &str, value: &[f32]) {
        if !self.results.contains_key(name) {
            self.order.push(name.to_owned());
        }
        let results = self.results.entry(name.to_owned()).or_default();
        results.push(value.to_vec());
    }
}

/// Runs the reference engine on these tokens.
pub fn trace_engine(model: &Model, tokens: &[u32]) -> Trace {
    let mut trace = Trace::default();
    let mut cache = KvCache::new(&model.config);
    for token in tokens {
        let mut record = |name: &str, value: &[f32]| trace.record(name, value);
        let hidden = model.forward_probed(*token, &mut cache, &mut record);
        trace.record("lm_head", &model.logits(&hidden));
    }
    trace
}

/// Runs a compiled model on these tokens. Load it with `probe` on.
pub fn trace_compiled(model: &mut CompiledModel, tokens: &[u32]) -> Result<Trace> {
    let mut trace = Trace::default();
    for (position, token) in tokens.iter().enumerate() {
        model.run(*token, position)?;
        for name in model.outputs() {
            trace.record(&name, &model.read(&name)?);
        }
    }
    Ok(trace)
}

/// Compares every intermediate result, in the order they are computed. The
/// first one with a large error is where a bug is.
///
/// The trace may cover only the first few tokens of the reference.
pub fn compare_layers(trace: &Trace, reference: &SafeTensors) -> Result<Vec<Match>> {
    // A result we forgot to report must not look like one that matched.
    let compared: HashSet<&str> = trace.order.iter().map(String::as_str).collect();
    let missing = reference
        .names()
        .find(|name| !["input_ids", "generated"].contains(name) && !compared.contains(name));
    ensure!(missing.is_none(), "our model never reported {missing:?}");

    let tokens = reference.tokens("input_ids")?.len();
    let compare = |name: &String| {
        let theirs = reference.floats(name)?.data;
        let error =
            worst_error(&trace.results[name], &theirs, tokens).with_context(|| name.clone())?;
        let name = name.clone();
        Ok(Match { name, error })
    };
    trace.order.iter().map(compare).collect()
}

/// `ours` has one entry per token; `theirs` has one list for all `tokens`.
fn worst_error(ours: &[Vec<f32>], theirs: &[f32], tokens: usize) -> Result<f32> {
    let width = ours[0].len();
    ensure!(
        theirs.len() == tokens * width && ours.len() <= tokens,
        "sizes differ: {width} and {} per token",
        theirs.len() / tokens
    );
    let mut worst = 0.0f32;
    for (ours, theirs) in ours.iter().zip(theirs.chunks_exact(width)) {
        let length =
            |values: &mut dyn Iterator<Item = f32>| values.map(|v| v * v).sum::<f32>().sqrt();
        let difference = length(&mut ours.iter().zip(theirs).map(|(o, t)| o - t));
        let error = difference / length(&mut theirs.iter().copied());
        // NaN would lose every comparison and go unnoticed, so count it as infinite.
        worst = worst.max(if error.is_nan() { f32::INFINITY } else { error });
    }
    Ok(worst)
}

/// Continues the reference prompt, always taking the likeliest token. Returns
/// our tokens and Hugging Face's.
pub fn compare_generation(
    model: impl LanguageModel,
    reference: &SafeTensors,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let theirs = reference.tokens("generated")?;
    let mut session = Session::new(model);
    let mut logits = session.read(&reference.tokens("input_ids")?)?;
    let mut ours = Vec::new();
    for _ in &theirs {
        let token = best(&logits);
        ours.push(token);
        logits = session.write(token)?;
    }
    Ok((ours, theirs))
}

/// A text and the tokens Hugging Face turns it into.
#[derive(Deserialize)]
pub struct TokenCase {
    pub text: String,
    pub tokens: Vec<u32>,
}

pub fn load_token_cases(path: &Path) -> Result<Vec<TokenCase>> {
    let json =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(serde_json::from_str(&json)?)
}

/// The cases our tokenizer gets wrong.
pub fn wrong_tokens<'a>(tokenizer: &Tokenizer, cases: &'a [TokenCase]) -> Vec<&'a TokenCase> {
    cases
        .iter()
        .filter(|case| tokenizer.encode(&case.text) != case.tokens)
        .collect()
}
