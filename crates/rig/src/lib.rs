//! The test rig: checks the engine against Hugging Face's implementation.
//!
//! `scripts/reference.py` runs the same model there and saves what it did. The
//! functions here run ours and compare.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use engine::cache::KvCache;
use engine::model::Model;
use engine::safetensors::SafeTensors;
use engine::sampler::best;
use engine::session::Session;
use engine::tokenizer::Tokenizer;
use serde::Deserialize;

/// How well one intermediate result matches.
pub struct Match {
    /// Hugging Face's name for it, such as `model.layers.3.mlp.down_proj`.
    pub name: String,
    /// The worst error at any token, relative to the size of the correct
    /// answer: 0.01 means 1% off.
    pub error: f32,
}

/// Compares every intermediate result, in the order they are computed. The
/// first one with a large error is where a bug is.
pub fn compare_layers(model: &Model, reference: &SafeTensors) -> Result<Vec<Match>> {
    let mut order = Vec::new();
    let mut ours: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    let mut record = |name: &str, value: &[f32]| {
        if !ours.contains_key(name) {
            order.push(name.to_owned());
        }
        ours.entry(name.to_owned())
            .or_default()
            .push(value.to_vec());
    };
    let mut cache = KvCache::new(&model.config);
    for token in reference.tokens("input_ids")? {
        let hidden = model.forward_probed(token, &mut cache, &mut record);
        record("lm_head", &model.logits(&hidden));
    }

    // A result we forgot to report must not look like one that matched.
    let compared: HashSet<&str> = order.iter().map(String::as_str).collect();
    let missing = reference
        .names()
        .find(|name| !["input_ids", "generated"].contains(name) && !compared.contains(name));
    ensure!(missing.is_none(), "the engine never reported {missing:?}");

    order
        .into_iter()
        .map(|name| {
            let error = worst_error(&ours[&name], &reference.floats(&name)?.data)
                .with_context(|| name.clone())?;
            Ok(Match { name, error })
        })
        .collect()
}

/// `ours` has one entry per token; `theirs` has the same numbers in one list.
fn worst_error(ours: &[Vec<f32>], theirs: &[f32]) -> Result<f32> {
    let width = ours[0].len();
    ensure!(
        theirs.len() == ours.len() * width,
        "sizes differ: {} and {}",
        ours.len() * width,
        theirs.len()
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
pub fn compare_generation(model: &Model, reference: &SafeTensors) -> Result<(Vec<u32>, Vec<u32>)> {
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
