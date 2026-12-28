//! Runs compiled programs.
//!
//! A [`Device`] is anything that can hold memory and launch kernels:
//!
//! - [`simulator`] runs the PTX instructions on the CPU, slowly but strictly
//! - [`cuda`] runs them on an NVIDIA card, through NVIDIA's CUDA library
//! - [`own_runtime`] runs them on an NVIDIA card without that library
//!
//! [`runner`] drives any of them, and [`model`] uses that to run a language
//! model.

use anyhow::Result;
use compiler::ptx::Function;

pub mod cuda;
pub mod model;
pub mod own_runtime;
pub mod ptxas;
pub mod runner;
pub mod simulator;
pub mod small_kernels;

/// Something a kernel is launched with, in the order the kernel lists them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Argument {
    Address(u64),
    Int(u32),
}

pub trait Device {
    /// Makes these programs ready to launch. They replace any earlier ones.
    fn load(&mut self, functions: &[Function]) -> Result<()>;

    /// Sets memory aside and gives its address. The contents are undefined.
    fn allocate(&mut self, bytes: usize) -> Result<u64>;

    fn write(&mut self, address: u64, data: &[f32]) -> Result<()>;

    /// Waits for all launched kernels, then copies `data.len()` numbers back.
    fn read(&mut self, address: u64, data: &mut [f32]) -> Result<()>;

    /// Starts program number `function`. It sees the results of all launches
    /// before it, but may still be running when this returns.
    fn launch(&mut self, function: usize, arguments: &[Argument], threads: u32) -> Result<()>;

    /// Frees all memory and programs.
    fn reset(&mut self) -> Result<()>;
}

/// What `--device` can be.
pub const NAMES: &str = "simulator, cuda, cuda-ptxas or runtime";

/// Opens a device by the name used on the command line.
///
/// `cuda` lets CUDA turn PTX into machine code. `cuda-ptxas` gives it the same
/// machine code that our own runtime gets.
pub fn open(name: &str) -> Result<Box<dyn Device>> {
    match name {
        "simulator" => Ok(Box::new(simulator::Simulator::default())),
        "cuda" => Ok(Box::new(cuda::Cuda::open(false)?)),
        "cuda-ptxas" => Ok(Box::new(cuda::Cuda::open(true)?)),
        "runtime" => Ok(Box::new(own_runtime::OwnRuntime::open(&mut |_| {})?)),
        _ => anyhow::bail!("unknown device {name:?}; use {NAMES}"),
    }
}
