//! Checks the compiler on random programs.
//!
//! Each program runs in all three of the compiler's languages. The results must
//! be identical, down to the last bit.

use anyhow::{Context, Result, bail};
use compiler::fuse::fuse;
use compiler::graph::in_use;
use compiler::graph_eval::Values;
use compiler::program::compile;
use compiler::{graph_eval, kernel_eval, random};
use device::Device;
use device::runner::Runner;
use engine::rng::Rng;

/// Makes the random program for this seed and runs it everywhere. Gives the
/// device back if all results agree, or else explains who disagrees.
pub fn check(seed: u64, device: Box<dyn Device>) -> Result<Box<dyn Device>> {
    check_seed(seed, device).with_context(|| format!("random program {seed}"))
}

fn check_seed(seed: u64, device: Box<dyn Device>) -> Result<Box<dyn Device>> {
    let (graph, inputs) = random::graph(seed);
    let tokens = random::token_limit(&graph);

    let mut memory = Values::new();
    let schedule = fuse(&graph);
    let mut buffers = kernel_eval::buffers(&schedule, &inputs);
    let mut runner = Runner::new(device, compile(&graph))?;
    let used: Vec<String> = runner.inputs().map(str::to_owned).collect();
    for name in used {
        runner.write(&name, &inputs[&name])?;
    }

    let mut rng = Rng::new(seed);
    for len in 1..=graph.capacity {
        let token = rng.below(tokens);
        let correct = graph_eval::run(&graph, &inputs, &mut memory, token, len);
        kernel_eval::run(&schedule, &mut buffers, token, len);
        runner.step(token as u32, len)?;

        for (name, buffer) in &schedule.outputs {
            let shape = &schedule.buffers[buffer.0].shape;
            let kernels = in_use(buffers[buffer.0].clone(), shape, graph.capacity, len);
            compare(&correct[name], &kernels)
                .with_context(|| format!("fusion broke {name} at step {len}"))?;
            compare(&correct[name], &runner.read(name, len)?)
                .with_context(|| format!("the GPU code broke {name} at step {len}"))?;
        }
    }
    Ok(runner.into_device())
}

fn compare(correct: &[f32], ours: &[f32]) -> Result<()> {
    if correct.len() != ours.len() {
        bail!("{} entries instead of {}", ours.len(), correct.len());
    }
    // There are many bit patterns for NaN, and which one comes out is not
    // specified, so all of them count as equal.
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    let mut pairs = correct.iter().zip(ours);
    match pairs.position(|(a, b)| !same(*a, *b)) {
        Some(at) => bail!("entry {at} is {:?} instead of {:?}", ours[at], correct[at]),
        None => Ok(()),
    }
}
