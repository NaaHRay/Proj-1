//! Drives a [`Device`] through a compiled program.

use std::collections::BTreeSet;

use anyhow::{Context, Result, ensure};
use compiler::fuse::BufferId;
use compiler::graph::{count, in_use};
use compiler::program::{Place, Program};

use crate::{Argument, Device};

pub struct Runner {
    device: Box<dyn Device>,
    program: Program,
    /// Where each of the program's buffers is on the device.
    addresses: Vec<u64>,
    /// Inputs that have not been filled in yet.
    missing: BTreeSet<String>,
}

impl Runner {
    /// Loads the program and sets memory aside for it.
    pub fn new(mut device: Box<dyn Device>, program: Program) -> Result<Self> {
        device.reset()?;
        device.load(&program.functions)?;
        let shared = match program.shared_bytes {
            0 => 0,
            bytes => device.allocate(bytes)?,
        };
        let mut addresses = Vec::new();
        let mut missing = BTreeSet::new();
        for (index, buffer) in program.buffers.iter().enumerate() {
            addresses.push(match &buffer.place {
                Place::Shared(offset) => shared + *offset as u64,
                Place::Input(name) => {
                    missing.insert(name.clone());
                    device.allocate(program.bytes(BufferId(index)))?
                }
                Place::Memory(_) => device.allocate(program.bytes(BufferId(index)))?,
            });
        }
        Ok(Self {
            device,
            program,
            addresses,
            missing,
        })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    /// The names of everything that must be filled in before the first step.
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        let buffers = self.program.buffers.iter();
        buffers.filter_map(|buffer| match &buffer.place {
            Place::Input(name) => Some(name.as_str()),
            _ => None,
        })
    }

    /// Fills in an input. It keeps its value until it is written again.
    pub fn write(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let is_it = |place: &Place| matches!(place, Place::Input(other) if other == name);
        let mut buffers = self.program.buffers.iter();
        let index = buffers
            .position(|buffer| is_it(&buffer.place))
            .with_context(|| format!("the program has no input {name}"))?;
        let entries = count(&self.program.buffers[index].shape, self.program.capacity);
        ensure!(
            data.len() == entries,
            "{name} has {entries} entries, not {}",
            data.len()
        );
        self.device.write(self.addresses[index], data)?;
        self.missing.remove(name);
        Ok(())
    }

    /// Runs one step: `token` is the newest token, and `len` the number of
    /// tokens including it.
    pub fn step(&mut self, token: u32, len: usize) -> Result<()> {
        ensure!(
            self.missing.is_empty(),
            "never filled in: {:?}",
            self.missing
        );
        ensure!((1..=self.program.capacity).contains(&len), "{len} tokens");
        for launch in &self.program.launches {
            let threads = count(&launch.grid, len) as u32;
            let buffers = launch.buffers.iter();
            let arguments: Vec<Argument> = buffers
                .map(|buffer| Argument::Address(self.addresses[buffer.0]))
                .chain([token, len as u32, threads].map(Argument::Int))
                .collect();
            self.device.launch(launch.function, &arguments, threads)?;
        }
        Ok(())
    }

    /// Reads an output of the last step, which had `len` tokens.
    pub fn read(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        let mut outputs = self.program.outputs.iter();
        let (_, buffer) = outputs
            .find(|(other, _)| other == name)
            .with_context(|| format!("the program has no output {name}"))?;
        let shape = &self.program.buffers[buffer.0].shape;
        let mut data = vec![0.0; count(shape, self.program.capacity)];
        self.device.read(self.addresses[buffer.0], &mut data)?;
        Ok(in_use(data, shape, self.program.capacity, len))
    }

    /// Gives the device back, for use with another program.
    pub fn into_device(self) -> Box<dyn Device> {
        self.device
    }
}
