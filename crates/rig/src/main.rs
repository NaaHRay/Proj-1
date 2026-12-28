//! Checks the engine against a reference made by `scripts/reference.py`.

use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Parser;
use engine::model::Model;
use engine::safetensors::SafeTensors;
use engine::tokenizer::Tokenizer;

/// Check the engine against Hugging Face's results
#[derive(Parser)]
struct Args {
    /// The model's folder
    #[arg(short, long)]
    model: PathBuf,
    /// The folder scripts/reference.py wrote
    #[arg(short, long)]
    reference: PathBuf,
    /// The largest relative error that still counts as a match
    #[arg(long, default_value_t = 1e-4)]
    tolerance: f32,
    /// Print every intermediate result, not just a summary
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let cases = rig::load_token_cases(&args.reference.join("tokens.json"))?;
    let wrong = rig::wrong_tokens(&Tokenizer::load(&args.model)?, &cases);
    if let Some(case) = wrong.first() {
        println!("first wrong text: {:?}", case.text);
    }
    println!(
        "tokenizer: {} of {} texts match",
        cases.len() - wrong.len(),
        cases.len()
    );

    let model = Model::load(&args.model)?;
    let reference = SafeTensors::open(&args.reference.join("trace.safetensors"))?;
    let matches = rig::compare_layers(&model, &reference)?;
    if args.verbose {
        for result in &matches {
            println!("  {:<48} {:.1e}", result.name, result.error);
        }
    }
    let drift = matches.iter().find(|result| result.error > args.tolerance);
    match drift {
        Some(result) => println!(
            "layers: {} drifts first, by {:.1e}",
            result.name, result.error
        ),
        None => {
            let worst = matches.iter().max_by(|a, b| a.error.total_cmp(&b.error));
            let worst = worst.expect("a model has at least one result");
            println!(
                "layers: all {} results match; the worst is {}, off by {:.1e}",
                matches.len(),
                worst.name,
                worst.error
            );
        }
    }

    let (ours, theirs) = rig::compare_generation(&model, &reference)?;
    let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    println!(
        "generation: the first {same} of {} tokens match",
        theirs.len()
    );

    ensure!(
        wrong.is_empty() && drift.is_none() && ours == theirs,
        "the engine does not match the reference"
    );
    Ok(())
}
