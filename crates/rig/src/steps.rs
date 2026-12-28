//! Checks a device one small step at a time.
//!
//! Every step is announced before it starts. So if the computer freezes, the
//! last line on the screen says which step did it.

use anyhow::{Context, Result, ensure};
use device::own_runtime::OwnRuntime;
use device::{Argument, Device, small_kernels};

pub fn run(name: &str, crash: bool) -> Result<()> {
    let mut device: Box<dyn Device> = match name {
        "runtime" => Box::new(OwnRuntime::open(&mut say)?),
        _ => device::open(name)?,
    };
    check(device.as_mut())?;
    if crash {
        check_crash(device.as_mut())?;
    }
    println!("all steps passed");
    Ok(())
}

fn say(step: &str) {
    println!("- {step}");
}

/// Numbers that differ from each other and between rounds.
fn numbers(count: usize, round: u32) -> Vec<f32> {
    let number = |index: usize| {
        (index as u32)
            .wrapping_mul(2_654_435_761)
            .rotate_left(round)
    };
    // Some of these are NaN. Copying must not change their bits either.
    (0..count)
        .map(|index| f32::from_bits(number(index)))
        .collect()
}

pub fn check(device: &mut dyn Device) -> Result<()> {
    say("launching a first kernel, to copy one number to the card and back");
    let small = device.allocate(4)?;
    round_trip(device, small, 1, 0)?;

    say("copying 3 million numbers to the card and back");
    let count = 3_000_000;
    let large = device.allocate(count * 4)?;
    round_trip(device, large, count, 1)?;

    say("doing it again with other numbers, to see if old ones are left over");
    for round in 2..6 {
        round_trip(device, large, count, round)?;
    }

    // More than fit in the queue at once, so this also checks what happens at
    // its end.
    let launches = 5000;
    say(&format!(
        "adding 1 to a number {launches} times, each time in a new launch"
    ));
    device.load(&[small_kernels::add_one()])?;
    device.write(small, &[0.0])?;
    for _ in 0..launches {
        add_one(device, small)?;
    }
    let mut result = [0.0];
    device.read(small, &mut result)?;
    ensure!(
        result[0] == launches as f32,
        "the result is {} instead of {launches}, so launches do not wait for each other",
        result[0]
    );

    say("giving all memory back, and starting over");
    device.reset()?;
    let small = device.allocate(4)?;
    round_trip(device, small, 1, 6)
}

fn round_trip(device: &mut dyn Device, address: u64, count: usize, round: u32) -> Result<()> {
    let sent = numbers(count, round);
    let mut received = vec![0.0; count];
    device.write(address, &sent)?;
    device.read(address, &mut received)?;
    let different = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
    match sent.iter().zip(&received).position(different) {
        None => Ok(()),
        Some(at) => anyhow::bail!(
            "number {at} came back as {:#010x} instead of {:#010x}",
            received[at].to_bits(),
            sent[at].to_bits()
        ),
    }
}

fn add_one(device: &mut dyn Device, address: u64) -> Result<()> {
    let arguments = [
        Argument::Address(address),
        Argument::Int(0),
        Argument::Int(0),
        Argument::Int(1),
    ];
    device.launch(0, &arguments, 1)
}

/// Crashes a kernel on purpose, and shows the report.
fn check_crash(device: &mut dyn Device) -> Result<()> {
    say("crashing a kernel on purpose, by giving it a bad address");
    device.load(&[small_kernels::add_one()])?;
    let last = device.allocate(4096)?;
    let outcome = add_one(device, last + (1 << 20)).and_then(|()| device.read(last, &mut [0.0]));
    let report = outcome.err().context("the kernel did not crash")?;
    println!("\nThis is what a crash looks like:\n\n{report:#}\n");
    Ok(())
}
