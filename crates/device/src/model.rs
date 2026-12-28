//! A language model, compiled and running on a [`Device`].

use std::path::Path;

use anyhow::Result;
use compiler::program::compile;
use compiler::qwen3::{self, LOGITS, ROPE_COS, ROPE_SIN};
use engine::config::Config;
use engine::rope::Rope;
use engine::safetensors::SafeTensors;
use engine::session::LanguageModel;

use crate::Device;
use crate::runner::Runner;

pub struct CompiledModel {
    runner: Runner,
    rope: Rope,
    vocab_size: usize,
    /// How many tokens the last step had.
    len: usize,
}

impl CompiledModel {
    /// Compiles a Qwen3 model for texts of up to `capacity` tokens, and copies
    /// its weights to the device. For `probe`, see [`qwen3::graph`].
    pub fn load(
        model_dir: &Path,
        device: Box<dyn Device>,
        capacity: usize,
        probe: bool,
    ) -> Result<Self> {
        let config = Config::load(model_dir)?;
        let capacity = capacity.min(config.max_positions);
        let program = compile(&qwen3::graph(&config, capacity, probe));
        let mut runner = Runner::new(device, program)?;
        // The other inputs come from the model's file.
        let weights: Vec<String> = runner
            .inputs()
            .filter(|name| ![ROPE_COS, ROPE_SIN].contains(name))
            .map(str::to_owned)
            .collect();
        let file = SafeTensors::open(&model_dir.join("model.safetensors"))?;
        for name in weights {
            runner.write(&name, &file.floats(&name)?.data)?;
        }
        Ok(Self {
            runner,
            rope: Rope::new(config.head_dim, config.rope_theta()?),
            vocab_size: config.vocab_size,
            len: 0,
        })
    }

    /// Reads any of the program's outputs after a step.
    pub fn read(&mut self, name: &str) -> Result<Vec<f32>> {
        self.runner.read(name, self.len)
    }

    /// The names of the program's outputs.
    pub fn outputs(&self) -> Vec<String> {
        let outputs = self.runner.program().outputs.iter();
        outputs.map(|(name, _)| name.clone()).collect()
    }
}

impl LanguageModel for CompiledModel {
    fn max_positions(&self) -> usize {
        self.runner.program().capacity
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn run(&mut self, token: u32, position: usize) -> Result<()> {
        let rotation = self.rope.at(position);
        let (cos, sin) = qwen3::rope_inputs(&rotation.cos, &rotation.sin);
        self.runner.write(ROPE_COS, &cos)?;
        self.runner.write(ROPE_SIN, &sin)?;
        self.len = position + 1;
        self.runner.step(token, self.len)
    }

    fn logits(&mut self) -> Result<Vec<f32>> {
        self.read(LOGITS)
    }
}
