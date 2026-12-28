//! Checks the engine, the compiler and the devices.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
use compiler::program::{Program, compile};
use compiler::{ptx, qwen3};
use device::model::CompiledModel;
use engine::config::Config;
use engine::model::Model;
use engine::safetensors::SafeTensors;
use engine::session::CpuModel;
use engine::tokenizer::Tokenizer;
use rig::proof::Work;

/// Check the engine and the compiler
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare the reference engine with Hugging Face
    Engine(Compare),
    /// Compare the compiled model with Hugging Face
    Compiled {
        #[command(flatten)]
        compare: Compare,
        /// Where to run it: simulator, cuda, cuda-ptxas or runtime
        #[arg(short, long)]
        device: String,
        /// Only compare the first few tokens, and generate no text. For large
        /// models on the simulator, which is slow
        #[arg(long)]
        tokens: Option<usize>,
    },
    /// Run random programs, and compare the results bit by bit
    Fuzz {
        /// Where to run them: simulator, cuda, cuda-ptxas or runtime
        #[arg(short, long)]
        device: String,
        #[arg(long, default_value_t = 10_000)]
        count: u64,
        /// The number of the first program
        #[arg(long, default_value_t = 0)]
        first: u64,
    },
    /// Check a device one small step at a time. Start here with a new card
    Steps {
        /// What to check: simulator, cuda, cuda-ptxas or runtime
        #[arg(short, long, default_value = "runtime")]
        device: String,
        /// At the end, crash a kernel on purpose to see the crash report
        #[arg(long)]
        crash: bool,
    },
    /// Run the same machine code through CUDA and through our own runtime, and
    /// check that every bit of every result is the same
    Proof {
        /// How many random programs to run
        #[arg(long, default_value_t = 1000)]
        count: u64,
        /// The folder of a model to run as well
        #[arg(short, long)]
        model: Option<PathBuf>,
        /// The two devices to compare
        #[arg(long, num_args = 2, default_values = ["cuda-ptxas", "runtime"])]
        devices: Vec<String>,
    },
    /// Half of a proof. The proof command calls this itself
    #[command(hide = true)]
    Record {
        #[arg(long)]
        device: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        count: u64,
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Show what the compiler makes of a model
    Show {
        /// The model's folder; only config.json is needed
        #[arg(short, long)]
        model: PathBuf,
        /// Print the PTX code, ready for ptxas, instead of a summary
        #[arg(long)]
        ptx: bool,
    },
}

#[derive(Args)]
struct Compare {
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
    match Cli::parse().command {
        Command::Engine(compare) => check_engine(&compare),
        Command::Compiled {
            compare,
            device,
            tokens,
        } => check_compiled(&compare, &device, tokens),
        Command::Fuzz {
            device,
            count,
            first,
        } => fuzz(&device, first, count),
        Command::Steps { device, crash } => rig::steps::run(&device, crash),
        Command::Proof {
            count,
            model,
            devices,
        } => {
            let model = model.as_deref();
            let work = Work {
                programs: count,
                model,
            };
            rig::proof::run([&devices[0], &devices[1]], &work)
        }
        Command::Record {
            device,
            file,
            count,
            model,
        } => {
            let model = model.as_deref();
            let work = Work {
                programs: count,
                model,
            };
            rig::proof::record(&device, &file, &work)
        }
        Command::Show { model, ptx } => show(&model, ptx),
    }
}

fn check_engine(compare: &Compare) -> Result<()> {
    let cases = rig::load_token_cases(&compare.reference.join("tokens.json"))?;
    let wrong = rig::wrong_tokens(&Tokenizer::load(&compare.model)?, &cases);
    if let Some(case) = wrong.first() {
        println!("first wrong text: {:?}", case.text);
    }
    println!(
        "tokenizer: {} of {} texts match",
        cases.len() - wrong.len(),
        cases.len()
    );

    let model = Model::load(&compare.model)?;
    let reference = compare.trace()?;
    let trace = rig::trace_engine(&model, &reference.tokens("input_ids")?);
    let layers = compare.check_layers(&trace, &reference)?;
    let text = check_text(rig::compare_generation(CpuModel::new(&model), &reference)?);
    ensure!(
        wrong.is_empty() && layers && text,
        "the engine does not match the reference"
    );
    Ok(())
}

fn check_compiled(compare: &Compare, device: &str, tokens: Option<usize>) -> Result<()> {
    let reference = compare.trace()?;
    let mut input = reference.tokens("input_ids")?;
    // Just enough room for the whole text.
    let capacity = input.len() + reference.tokens("generated")?.len();
    let load = |probe| CompiledModel::load(&compare.model, device::open(device)?, capacity, probe);

    input.truncate(tokens.unwrap_or(input.len()));
    ensure!(!input.is_empty(), "nothing to compare");
    let trace = rig::trace_compiled(&mut load(true)?, &input)?;
    let layers = compare.check_layers(&trace, &reference)?;
    let text = match tokens {
        // Without probes, this is the program that is meant for real use.
        None => check_text(rig::compare_generation(load(false)?, &reference)?),
        Some(_) => true,
    };
    ensure!(
        layers && text,
        "the compiled model does not match the reference"
    );
    Ok(())
}

impl Compare {
    fn trace(&self) -> Result<SafeTensors> {
        SafeTensors::open(&self.reference.join("trace.safetensors"))
    }

    /// Prints how well the intermediate results match. True if they all do.
    fn check_layers(&self, trace: &rig::Trace, reference: &SafeTensors) -> Result<bool> {
        let matches = rig::compare_layers(trace, reference)?;
        if self.verbose {
            for result in &matches {
                println!("  {:<48} {:.1e}", result.name, result.error);
            }
        }
        if let Some(drift) = matches.iter().find(|result| result.error > self.tolerance) {
            println!(
                "layers: {} drifts first, by {:.1e}",
                drift.name, drift.error
            );
            return Ok(false);
        }
        let worst = matches.iter().max_by(|a, b| a.error.total_cmp(&b.error));
        let worst = worst.expect("a model has at least one result");
        println!(
            "layers: all {} results match; the worst is {}, off by {:.1e}",
            matches.len(),
            worst.name,
            worst.error
        );
        Ok(true)
    }
}

/// Prints how much of the text matches. True if all of it does.
fn check_text((ours, theirs): (Vec<u32>, Vec<u32>)) -> bool {
    let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    println!(
        "generation: the first {same} of {} tokens match",
        theirs.len()
    );
    ours == theirs
}

fn fuzz(device: &str, first: u64, count: u64) -> Result<()> {
    let mut device = device::open(device)?;
    let started = Instant::now();
    for seed in first..first + count {
        device = rig::fuzz::check(seed, device)?;
    }
    println!(
        "all {count} random programs agree, bit for bit ({:.0} s)",
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

fn show(model: &Path, ptx: bool) -> Result<()> {
    let program = compile(&qwen3::graph(&Config::load(model)?, 4096, false));
    if ptx {
        print!("{}", ptx::module(&program.functions));
    } else {
        summarise(&program);
    }
    Ok(())
}

fn summarise(program: &Program) {
    for (index, function) in program.functions.iter().enumerate() {
        let uses = program.launches.iter().filter(|l| l.function == index);
        println!(
            "{}, launched {} times per token:",
            function.name,
            uses.count()
        );
        for line in function.comment.lines() {
            println!("    {line}");
        }
    }
    println!(
        "\n{} different kernels, {} launches per token, {} KB for intermediate results",
        program.functions.len(),
        program.launches.len(),
        program.shared_bytes / 1000
    );
}
