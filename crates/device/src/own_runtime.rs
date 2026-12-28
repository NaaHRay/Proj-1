//! Runs kernels on an NVIDIA card through this project's own runtime.
//!
//! The runtime can launch kernels and nothing else. It cannot copy numbers to
//! the card and back, which would need another part of the card with its own
//! rules. But a kernel can see both the card's memory and the computer's. So
//! copying is done by a kernel too, through a "window" that both sides see.

use anyhow::{Context, Result, ensure};
use compiler::ptx::{BLOCK, Function};
use runtime::{Kernel, Memory, Runtime};

use crate::{Argument, Device, ptxas, small_kernels};

/// How many numbers are copied at a time.
const WINDOW: usize = 1 << 18;

pub struct OwnRuntime {
    runtime: Runtime,
    window: Memory,
    copy: Kernel,
    kernels: Vec<Kernel>,
    /// The loaded kernels' code, and all other memory in use.
    allocations: Vec<Memory>,
}

impl OwnRuntime {
    /// Opens the first card of the right kind. `report` hears about every step
    /// before it happens.
    pub fn open(report: &mut dyn FnMut(&str)) -> Result<Self> {
        // First, because if this fails there is no need to bother the card.
        let copy = ptxas::assemble(&[small_kernels::copy()])?;
        let mut runtime = Runtime::open(report)?;
        let window = runtime.allocate_shared(WINDOW * size_of::<f32>())?;
        let (copy, _stays) = runtime.load(&copy)?;
        let [copy] = copy.try_into().expect("there is one kernel in this file");
        eprintln!("[using {} through our own runtime]", runtime.card_name());
        Ok(Self {
            runtime,
            window,
            copy,
            kernels: Vec::new(),
            allocations: Vec::new(),
        })
    }

    fn copy(&mut self, to: u64, from: u64, count: usize) -> Result<()> {
        let count = count as u32;
        let arguments = [to, from].map(Argument::Address).into_iter();
        let arguments: Vec<_> = arguments.chain([0, 0, count].map(Argument::Int)).collect();
        launch(&mut self.runtime, &self.copy, &arguments, count)?;
        self.runtime.finish()
    }
}

impl Device for OwnRuntime {
    fn load(&mut self, functions: &[Function]) -> Result<()> {
        self.kernels.clear();
        let (kernels, code) = self.runtime.load(&ptxas::assemble(functions)?)?;
        self.allocations.push(code);
        // `ptxas` stores them in an order of its own.
        for function in functions {
            let kernel = kernels.iter().find(|kernel| kernel.name() == function.name);
            let kernel = kernel.with_context(|| format!("ptxas lost {}", function.name))?;
            self.kernels.push(kernel.clone());
        }
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<u64> {
        let memory = self.runtime.allocate(bytes)?;
        let address = memory.address;
        self.allocations.push(memory);
        Ok(address)
    }

    fn write(&mut self, address: u64, data: &[f32]) -> Result<()> {
        // Something launched earlier may still need the old contents, but the
        // card takes care of that: it runs one launch after the other.
        for (index, part) in data.chunks(WINDOW).enumerate() {
            // SAFETY: the window has room for `WINDOW` numbers, and `copy` below
            // waits until the card is done with it.
            unsafe {
                let window = self.window.pointer().cast::<f32>();
                window.copy_from_nonoverlapping(part.as_ptr(), part.len());
            }
            let to = address + (index * WINDOW * size_of::<f32>()) as u64;
            self.copy(to, self.window.address, part.len())?;
        }
        Ok(())
    }

    fn read(&mut self, address: u64, data: &mut [f32]) -> Result<()> {
        for (index, part) in data.chunks_mut(WINDOW).enumerate() {
            let from = address + (index * WINDOW * size_of::<f32>()) as u64;
            self.copy(self.window.address, from, part.len())?;
            // SAFETY: as above.
            unsafe {
                let window = self.window.pointer().cast::<f32>();
                window.copy_to_nonoverlapping(part.as_mut_ptr(), part.len());
            }
        }
        Ok(())
    }

    fn launch(&mut self, function: usize, arguments: &[Argument], threads: u32) -> Result<()> {
        launch(
            &mut self.runtime,
            &self.kernels[function],
            arguments,
            threads,
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.kernels.clear();
        for memory in std::mem::take(&mut self.allocations) {
            self.runtime.free(memory)?;
        }
        Ok(())
    }
}

fn launch(
    runtime: &mut Runtime,
    kernel: &Kernel,
    arguments: &[Argument],
    threads: u32,
) -> Result<()> {
    ensure!(threads > 0, "a launch needs at least one thread");
    runtime.launch(kernel, &pack(arguments), threads.div_ceil(BLOCK), BLOCK)
}

/// Lays the arguments out as the kernel expects them: one after the other, but
/// each at a multiple of its own size.
fn pack(arguments: &[Argument]) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut add = |value: &[u8]| {
        bytes.resize(bytes.len().next_multiple_of(value.len()), 0);
        bytes.extend(value);
    };
    for argument in arguments {
        match argument {
            Argument::Address(address) => add(&address.to_le_bytes()),
            Argument::Int(value) => add(&value.to_le_bytes()),
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_start_at_a_multiple_of_their_size() {
        let bytes = pack(&[Argument::Int(1), Argument::Address(2), Argument::Int(3)]);
        let expected = [1, 0, 2, 0, 3].map(u32::to_le_bytes).concat();
        assert_eq!(bytes, expected);
    }
}
