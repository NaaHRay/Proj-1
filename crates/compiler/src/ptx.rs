//! The third language: PTX, NVIDIA's assembly language for GPUs.
//!
//! Each [`Instruction`] prints as exactly one line of PTX. NVIDIA's `ptxas`
//! tool, or the driver, turns that text into the card's real machine code.
//!
//! PTX programs keep their numbers in registers, of which there are as many as
//! you like. Their names start with their type: `%f3` is an f32, `%r3` a 32-bit
//! whole number, `%rd3` a 64-bit address and `%p3` a yes or no.
//!
//! The reference is NVIDIA's "PTX ISA" manual.

use std::fmt::{self, Display, Formatter};

use crate::scalar::Binary;

/// How many threads run together as one block. The card hands out work in
/// blocks; 128 is how many threads one of its processors can advance at once.
pub const BLOCK: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// A 32-bit whole number.
    Int,
    Float,
    Address,
    Bool,
}

impl Type {
    pub const ALL: [Type; 4] = [Type::Int, Type::Float, Type::Address, Type::Bool];

    fn prefix(self) -> &'static str {
        match self {
            Type::Int => "%r",
            Type::Float => "%f",
            Type::Address => "%rd",
            Type::Bool => "%p",
        }
    }

    fn ptx(self) -> &'static str {
        match self {
            Type::Int => ".b32",
            Type::Float => ".f32",
            Type::Address => ".b64",
            Type::Bool => ".pred",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Register {
    pub ty: Type,
    pub index: usize,
}

/// Something an instruction can read: a register, or a number written in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operand {
    Register(Register),
    Int(i32),
    Float(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntOp {
    Add,
    Multiply,
    /// Both numbers must not be negative.
    Divide,
    /// Both numbers must not be negative.
    Remainder,
    ShiftLeft,
    ShiftRight,
}

/// How a thread finds out which one it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    /// The number of this thread's block.
    Block,
    /// This thread's number within its block.
    ThreadInBlock,
}

/// Numbers every kernel receives, besides the addresses of its buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter {
    Buffer(usize),
    Token,
    Len,
    /// How many threads have work to do. The last block may have spare ones.
    Threads,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    Less,
    Greater,
    GreaterOrEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(pub usize);

/// In every instruction, `to` is where the result goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Instruction {
    Parameter {
        to: Register,
        from: Parameter,
    },
    Special {
        to: Register,
        from: Special,
    },
    Move {
        to: Register,
        from: Operand,
    },

    Int {
        op: IntOp,
        to: Register,
        a: Operand,
        b: Operand,
    },

    Float {
        op: Binary,
        to: Register,
        a: Operand,
        b: Operand,
    },
    Negate {
        to: Register,
        x: Operand,
    },
    SquareRoot {
        to: Register,
        x: Operand,
    },
    /// `a * b + c`, rounded once at the end.
    MultiplyAdd {
        to: Register,
        a: Operand,
        b: Operand,
        c: Operand,
    },

    /// f32 to the nearest whole number. NaN becomes 0.
    Round {
        to: Register,
        x: Operand,
    },
    /// Whole number to f32.
    ToFloat {
        to: Register,
        x: Operand,
    },
    /// The f32 whose bits are this whole number.
    FromBits {
        to: Register,
        x: Operand,
    },

    /// The address of entry `index` in a buffer of f32s starting at `base`.
    Address {
        to: Register,
        base: Register,
        index: Operand,
    },
    Load {
        to: Register,
        address: Register,
    },
    Store {
        address: Register,
        from: Operand,
    },

    /// Compares two numbers of the same type. Any comparison with NaN fails.
    Compare {
        to: Register,
        ty: Type,
        test: Test,
        a: Operand,
        b: Operand,
    },
    /// `then` if `condition` holds, or else `otherwise`. Both are f32s.
    Choose {
        to: Register,
        condition: Register,
        then: Operand,
        otherwise: Operand,
    },

    Label(Label),
    Jump {
        to: Label,
        condition: Register,
    },
    Return,
}

/// One GPU program.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    /// What it computes, for whoever reads the PTX.
    pub comment: String,
    /// How many buffers it uses, including the target.
    pub buffers: usize,
    /// How many registers of each type it uses, in the order of [`Type::ALL`].
    pub registers: [usize; 4],
    pub body: Vec<Instruction>,
}

impl Function {
    /// What it must be launched with, in order.
    pub fn parameters(&self) -> impl Iterator<Item = Parameter> {
        (0..self.buffers).map(Parameter::Buffer).chain([
            Parameter::Token,
            Parameter::Len,
            Parameter::Threads,
        ])
    }
}

/// The complete text of a PTX file containing these programs.
pub fn module(functions: &[Function]) -> String {
    // sm_89 is the RTX 4070's generation, and 7.8 the first PTX version for it.
    let mut text = ".version 7.8\n.target sm_89\n.address_size 64\n".to_owned();
    for function in functions {
        text.push_str(&format!("\n{function}"));
    }
    text
}

impl Display for Function {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        for line in self.comment.lines() {
            writeln!(f, "// {line}")?;
        }
        let parameters: Vec<String> = self
            .parameters()
            .map(|parameter| match parameter {
                Parameter::Buffer(_) => format!("    .param .u64 {parameter}"),
                _ => format!("    .param .u32 {parameter}"),
            })
            .collect();
        writeln!(f, ".visible .entry {}(", self.name)?;
        writeln!(f, "{}\n) {{", parameters.join(",\n"))?;
        for (ty, count) in Type::ALL.into_iter().zip(self.registers) {
            if count > 0 {
                writeln!(f, "    .reg {} {}<{count}>;", ty.ptx(), ty.prefix())?;
            }
        }
        for instruction in &self.body {
            match instruction {
                Instruction::Label(label) => writeln!(f, "{label}:")?,
                _ => writeln!(f, "    {instruction}")?,
            }
        }
        writeln!(f, "}}")
    }
}

impl Display for Instruction {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        use Instruction::*;
        match self {
            Parameter { to, from } => {
                let ty = if to.ty == Type::Address { "u64" } else { "u32" };
                write!(f, "ld.param.{ty} {to}, [{from}];")
            }
            Special { to, from } => write!(f, "mov.u32 {to}, {from};"),
            Move { to, from } => match to.ty {
                Type::Float => write!(f, "mov.f32 {to}, {from};"),
                _ => write!(f, "mov.b32 {to}, {from};"),
            },
            Int { op, to, a, b } => {
                let op = match op {
                    IntOp::Add => "add.s32",
                    IntOp::Multiply => "mul.lo.s32",
                    IntOp::Divide => "div.u32",
                    IntOp::Remainder => "rem.u32",
                    IntOp::ShiftLeft => "shl.b32",
                    IntOp::ShiftRight => "shr.s32",
                };
                write!(f, "{op} {to}, {a}, {b};")
            }
            Float { op, to, a, b } => {
                // ".rn" is normal rounding. Spelling it out also forbids ptxas
                // to join a multiplication and an addition into one step, which
                // would round differently from the CPU.
                let op = match op {
                    Binary::Add => "add.rn.f32",
                    Binary::Subtract => "sub.rn.f32",
                    Binary::Multiply => "mul.rn.f32",
                    Binary::Divide => "div.rn.f32",
                    Binary::Max => "max.f32",
                };
                write!(f, "{op} {to}, {a}, {b};")
            }
            Negate { to, x } => write!(f, "neg.f32 {to}, {x};"),
            SquareRoot { to, x } => write!(f, "sqrt.rn.f32 {to}, {x};"),
            MultiplyAdd { to, a, b, c } => write!(f, "fma.rn.f32 {to}, {a}, {b}, {c};"),
            Round { to, x } => write!(f, "cvt.rni.s32.f32 {to}, {x};"),
            ToFloat { to, x } => write!(f, "cvt.rn.f32.s32 {to}, {x};"),
            FromBits { to, x } => write!(f, "mov.b32 {to}, {x};"),
            Address { to, base, index } => write!(f, "mad.wide.s32 {to}, {index}, 4, {base};"),
            Load { to, address } => write!(f, "ld.global.f32 {to}, [{address}];"),
            Store { address, from } => write!(f, "st.global.f32 [{address}], {from};"),
            Compare { to, ty, test, a, b } => {
                let test = match test {
                    Test::Less => "lt",
                    Test::Greater => "gt",
                    Test::GreaterOrEqual => "ge",
                };
                let ty = if *ty == Type::Float { "f32" } else { "s32" };
                write!(f, "setp.{test}.{ty} {to}, {a}, {b};")
            }
            Choose {
                to,
                condition,
                then,
                otherwise,
            } => write!(f, "selp.f32 {to}, {then}, {otherwise}, {condition};"),
            Label(label) => write!(f, "{label}:"),
            Jump { to, condition } => write!(f, "@{condition} bra {to};"),
            Return => write!(f, "ret;"),
        }
    }
}

impl Display for Register {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}{}", self.ty.prefix(), self.index)
    }
}

impl Display for Operand {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Operand::Register(register) => write!(f, "{register}"),
            Operand::Int(value) => write!(f, "{value}"),
            // PTX's way to write an f32 without losing a digit: its bits.
            Operand::Float(value) => write!(f, "0f{:08X}", value.to_bits()),
        }
    }
}

impl Display for Parameter {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Parameter::Buffer(index) => write!(f, "buffer{index}"),
            Parameter::Token => write!(f, "token"),
            Parameter::Len => write!(f, "len"),
            Parameter::Threads => write!(f, "threads"),
        }
    }
}

impl Display for Special {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Special::Block => write!(f, "%ctaid.x"),
            Special::ThreadInBlock => write!(f, "%tid.x"),
        }
    }
}

impl Display for Label {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "$L{}", self.0)
    }
}
