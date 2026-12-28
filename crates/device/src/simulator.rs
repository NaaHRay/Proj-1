//! A pretend GPU: runs PTX instructions one by one on the CPU.
//!
//! It is thousands of times slower than a card, but it needs no card, and it is
//! stricter. Reading outside a buffer gives an error that names the kernel and
//! the thread, where a real GPU would stop with little explanation.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use anyhow::{Context, Result, bail, ensure};
use compiler::ptx::{BLOCK, Function, Instruction, IntOp, Operand, Register, Special, Test, Type};
use rayon::prelude::*;

use crate::{Argument, Device};

/// An address is the allocation's number, starting from 1, followed by this
/// many bits that say how far into it. Allocations are so far apart that
/// running off the end of one never lands in the next.
const OFFSET_BITS: u32 = 40;

#[derive(Default)]
pub struct Simulator {
    programs: Vec<Program>,
    /// Memory is atomic because, as on a GPU, all threads can touch all of it.
    allocations: Vec<Vec<AtomicU32>>,
}

struct Program {
    function: Function,
    /// Where in the body each label is.
    labels: Vec<usize>,
}

impl Device for Simulator {
    fn load(&mut self, functions: &[Function]) -> Result<()> {
        let program = |function: &Function| {
            let mut labels = Vec::new();
            for (at, instruction) in function.body.iter().enumerate() {
                if let Instruction::Label(label) = instruction {
                    labels.resize(labels.len().max(label.0 + 1), usize::MAX);
                    labels[label.0] = at;
                }
            }
            let function = function.clone();
            Program { function, labels }
        };
        self.programs = functions.iter().map(program).collect();
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<u64> {
        // NaN spreads through everything computed from it, so using memory that
        // was never written will show.
        let empty = || AtomicU32::new(f32::NAN.to_bits());
        let entries = bytes.div_ceil(size_of::<f32>());
        self.allocations
            .push((0..entries).map(|_| empty()).collect());
        Ok((self.allocations.len() as u64) << OFFSET_BITS)
    }

    fn write(&mut self, address: u64, data: &[f32]) -> Result<()> {
        for (cell, value) in self.cells(address, data.len())?.iter().zip(data) {
            cell.store(value.to_bits(), Relaxed);
        }
        Ok(())
    }

    fn read(&mut self, address: u64, data: &mut [f32]) -> Result<()> {
        for (cell, value) in self.cells(address, data.len())?.iter().zip(data) {
            *value = f32::from_bits(cell.load(Relaxed));
        }
        Ok(())
    }

    fn launch(&mut self, function: usize, arguments: &[Argument], threads: u32) -> Result<()> {
        let program = &self.programs[function];
        let expected = program.function.parameters().count();
        ensure!(arguments.len() == expected, "wrong number of arguments");
        // Like a card, only run whole blocks. The kernel itself has to notice
        // which threads are not needed.
        let total = threads.next_multiple_of(BLOCK);
        (0..total).into_par_iter().try_for_each(|number| {
            Thread::new(self, program, arguments, number)
                .run()
                .with_context(|| format!("thread {number} of {}", program.function.name))
        })
    }

    fn reset(&mut self) -> Result<()> {
        *self = Self::default();
        Ok(())
    }
}

impl Simulator {
    /// The memory for `count` numbers starting at `address`.
    fn cells(&self, address: u64, count: usize) -> Result<&[AtomicU32]> {
        let allocation = (address >> OFFSET_BITS) as usize;
        let offset = (address & ((1 << OFFSET_BITS) - 1)) as usize;
        let cells = allocation
            .checked_sub(1)
            .and_then(|index| self.allocations.get(index))
            .context("this address is not in any buffer")?;
        ensure!(
            offset.is_multiple_of(4),
            "this address is between two numbers"
        );
        cells
            .get(offset / 4..offset / 4 + count)
            .with_context(|| format!("{offset} bytes is past the end of the buffer"))
    }
}

struct Thread<'a> {
    memory: &'a Simulator,
    program: &'a Program,
    arguments: &'a [Argument],
    number: u32,
    // The registers, by type.
    ints: Vec<i32>,
    floats: Vec<f32>,
    addresses: Vec<u64>,
    bools: Vec<bool>,
}

impl<'a> Thread<'a> {
    fn new(
        memory: &'a Simulator,
        program: &'a Program,
        arguments: &'a [Argument],
        number: u32,
    ) -> Self {
        let count = |ty| {
            let place = Type::ALL.iter().position(|other| *other == ty);
            program.function.registers[place.expect("ALL has every type")]
        };
        Self {
            memory,
            program,
            arguments,
            number,
            ints: vec![0; count(Type::Int)],
            floats: vec![0.0; count(Type::Float)],
            addresses: vec![0; count(Type::Address)],
            bools: vec![false; count(Type::Bool)],
        }
    }

    fn run(&mut self) -> Result<()> {
        let program = self.program;
        let mut at = 0;
        loop {
            match program.function.body[at] {
                Instruction::Parameter { to, from } => {
                    let place = program.function.parameters().position(|p| p == from);
                    match self.arguments[place.context("no such parameter")?] {
                        Argument::Address(address) if to.ty == Type::Address => {
                            self.addresses[to.index] = address;
                        }
                        Argument::Int(value) if to.ty == Type::Int => {
                            self.set_int(to, value as i32)
                        }
                        argument => bail!("{argument:?} does not fit in {to}"),
                    }
                }
                Instruction::Special { to, from } => {
                    let value = match from {
                        Special::Block => self.number / BLOCK,
                        Special::ThreadInBlock => self.number % BLOCK,
                    };
                    self.set_int(to, value as i32);
                }
                Instruction::Move { to, from } => match to.ty {
                    Type::Float => self.floats[to.index] = self.float(from),
                    _ => self.set_int(to, self.int(from)),
                },
                Instruction::Int { op, to, a, b } => {
                    let (a, b) = (self.int(a), self.int(b));
                    let result = match op {
                        IntOp::Add => a.wrapping_add(b),
                        IntOp::Multiply => a.wrapping_mul(b),
                        IntOp::Divide | IntOp::Remainder => {
                            ensure!(a >= 0 && b > 0, "{a} divided by {b}");
                            if op == IntOp::Divide { a / b } else { a % b }
                        }
                        IntOp::ShiftLeft => a << b,
                        IntOp::ShiftRight => a >> b,
                    };
                    self.set_int(to, result);
                }
                Instruction::Float { op, to, a, b } => {
                    self.floats[to.index] = op.apply(self.float(a), self.float(b));
                }
                Instruction::Negate { to, x } => self.floats[to.index] = -self.float(x),
                Instruction::SquareRoot { to, x } => {
                    self.floats[to.index] = self.float(x).sqrt();
                }
                Instruction::MultiplyAdd { to, a, b, c } => {
                    self.floats[to.index] = self.float(a).mul_add(self.float(b), self.float(c));
                }
                Instruction::Round { to, x } => {
                    self.set_int(to, self.float(x).round_ties_even() as i32);
                }
                Instruction::ToFloat { to, x } => self.floats[to.index] = self.int(x) as f32,
                Instruction::FromBits { to, x } => {
                    self.floats[to.index] = f32::from_bits(self.int(x) as u32);
                }
                Instruction::Address { to, base, index } => {
                    let offset = self.int(index) as i64 * 4;
                    let base = self.addresses[base.index];
                    self.addresses[to.index] = base.wrapping_add_signed(offset);
                }
                Instruction::Load { to, address } => {
                    let cell = &self.memory.cells(self.addresses[address.index], 1)?[0];
                    self.floats[to.index] = f32::from_bits(cell.load(Relaxed));
                }
                Instruction::Store { address, from } => {
                    let cell = &self.memory.cells(self.addresses[address.index], 1)?[0];
                    cell.store(self.float(from).to_bits(), Relaxed);
                }
                Instruction::Compare { to, ty, test, a, b } => {
                    self.bools[to.index] = match ty {
                        Type::Float => compare(test, self.float(a), self.float(b)),
                        _ => compare(test, self.int(a), self.int(b)),
                    };
                }
                Instruction::Choose {
                    to,
                    condition,
                    then,
                    otherwise,
                } => {
                    let chosen = if self.bools[condition.index] {
                        then
                    } else {
                        otherwise
                    };
                    self.floats[to.index] = self.float(chosen);
                }
                Instruction::Label(_) => {}
                Instruction::Jump { to, condition } => {
                    if self.bools[condition.index] {
                        at = program.labels[to.0];
                    }
                }
                Instruction::Return => return Ok(()),
            }
            at += 1;
        }
    }

    fn set_int(&mut self, to: Register, value: i32) {
        self.ints[to.index] = value;
    }

    fn int(&self, operand: Operand) -> i32 {
        match operand {
            Operand::Register(register) if register.ty == Type::Int => self.ints[register.index],
            Operand::Int(value) => value,
            _ => panic!("{operand} is not a whole number"),
        }
    }

    fn float(&self, operand: Operand) -> f32 {
        match operand {
            Operand::Register(register) if register.ty == Type::Float => {
                self.floats[register.index]
            }
            Operand::Float(value) => value,
            _ => panic!("{operand} is not an f32"),
        }
    }
}

fn compare<T: PartialOrd>(test: Test, a: T, b: T) -> bool {
    match test {
        Test::Less => a < b,
        Test::Greater => a > b,
        Test::GreaterOrEqual => a >= b,
    }
}
