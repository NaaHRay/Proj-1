//! Talk to a model in the terminal.

use std::io::{BufRead, Write, stderr, stdin, stdout};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use clap::Parser;
use device::model::CompiledModel;
use engine::chat::{Message, prompt};
use engine::config::GenerationConfig;
use engine::model::Model;
use engine::sampler::Sampler;
use engine::session::{CpuModel, Session};
use engine::tokenizer::Tokenizer;

/// Talk to a Qwen3 model.
#[derive(Parser)]
struct Args {
    /// Folder with config.json, tokenizer.json and model.safetensors
    #[arg(short, long)]
    model: PathBuf,
    /// Where to run it: cpu is the reference engine. The compiled model runs on
    /// cuda, runtime (our own, without CUDA) or simulator
    #[arg(short, long, default_value = "cpu")]
    device: String,
    /// The longest conversation a compiled model has room for, in tokens
    #[arg(long, default_value_t = 4096)]
    capacity: usize,
    /// Answer this one message and exit, instead of starting a conversation
    #[arg(short, long)]
    prompt: Option<String>,
    /// Instructions for how the model should behave
    #[arg(short, long)]
    system: Option<String>,
    /// Let the model reason before it answers: better, but much slower
    #[arg(long)]
    think: bool,
    /// The longest reply, in tokens
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// 0 always picks the likeliest token [default: the model's own setting]
    #[arg(long)]
    temperature: Option<f32>,
    /// Repeat a run exactly by giving the same number [default: random]
    #[arg(long)]
    seed: Option<u64>,
}

struct Chat<'a> {
    tokenizer: &'a Tokenizer,
    session: Session<'a>,
    sampler: Sampler,
    stop_tokens: Vec<u32>,
    messages: Vec<Message>,
    think: bool,
    max_tokens: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    let tokenizer = Tokenizer::load(&args.model)?;
    let defaults = GenerationConfig::load(&args.model)?;
    let model;
    let session = if args.device == "cpu" {
        model = Model::load(&args.model)?;
        Session::new(CpuModel::new(&model))
    } else {
        let device = device::open(&args.device)?;
        let probe = false;
        Session::new(CompiledModel::load(
            &args.model,
            device,
            args.capacity,
            probe,
        )?)
    };
    eprintln!("[loaded in {:.1} s]", started.elapsed().as_secs_f32());

    let seed = match args.seed {
        Some(seed) => seed,
        None => SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64,
    };
    let mut chat = Chat {
        tokenizer: &tokenizer,
        session,
        sampler: Sampler::new(
            args.temperature.unwrap_or(defaults.temperature),
            defaults.top_k,
            defaults.top_p,
            seed,
        ),
        stop_tokens: defaults.stop_tokens,
        messages: args.system.map(Message::System).into_iter().collect(),
        think: args.think,
        max_tokens: args.max_tokens,
    };

    if let Some(text) = args.prompt {
        return chat.reply_to(text);
    }
    eprintln!("Type a message and press Enter. Ctrl-D quits.");
    let mut lines = stdin().lock().lines();
    loop {
        eprint!("\n> ");
        stderr().flush()?;
        match lines.next().transpose()? {
            None => return Ok(()),
            Some(line) if line.trim().is_empty() => {}
            Some(line) => chat.reply_to(line)?,
        }
    }
}

impl Chat<'_> {
    /// Adds a message to the conversation and prints the reply as it is written.
    fn reply_to(&mut self, text: String) -> Result<()> {
        self.messages.push(Message::User(text));
        let prompt = prompt(self.tokenizer, &self.messages, self.think)?;

        let started = Instant::now();
        let mut logits = self.session.read(&prompt)?;
        let read_time = started.elapsed().as_secs_f32();

        let started = Instant::now();
        let mut reply = Vec::new();
        let mut written = 0;
        while written < self.max_tokens {
            let token = self.sampler.pick(&logits);
            if self.stop_tokens.contains(&token) {
                break;
            }
            let bytes = self.tokenizer.decode(token);
            reply.extend(bytes);
            stdout().write_all(bytes)?;
            stdout().flush()?;
            written += 1;
            if self.session.space_left() == 0 {
                break;
            }
            logits = self.session.write(token)?;
        }
        println!();
        eprintln!(
            "[first token after {read_time:.1} s, then {written} tokens at {:.1} per second]",
            written as f32 / started.elapsed().as_secs_f32()
        );

        let reply = String::from_utf8_lossy(&reply).into_owned();
        self.messages.push(Message::Assistant(reply));
        Ok(())
    }
}
