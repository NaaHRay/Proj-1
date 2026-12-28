//! Two tiny kernels, written by hand.

use compiler::ptx::{
    BLOCK, Function, Instruction, IntOp, Label, Operand, Parameter, Register, Special, Test, Type,
};

/// Copies numbers from the second buffer to the first, one per thread.
///
/// The bits stay exactly the same, whatever they stand for.
pub fn copy() -> Function {
    let (to, from) = (address(0), address(1));
    let body = vec![
        Instruction::Load {
            to: VALUE,
            address: from,
        },
        Instruction::Store {
            address: to,
            from: Operand::Register(VALUE),
        },
    ];
    one_per_thread("copy", "buffer0[i] = buffer1[i]", 2, body)
}

/// Adds 1 to every number in a buffer.
pub fn add_one() -> Function {
    let body = vec![
        Instruction::Load {
            to: VALUE,
            address: address(0),
        },
        Instruction::Float {
            op: compiler::scalar::Binary::Add,
            to: VALUE,
            a: Operand::Register(VALUE),
            b: Operand::Float(1.0),
        },
        Instruction::Store {
            address: address(0),
            from: Operand::Register(VALUE),
        },
    ];
    one_per_thread("add_one", "buffer0[i] = buffer0[i] + 1", 1, body)
}

const VALUE: Register = Register {
    ty: Type::Float,
    index: 0,
};

/// The register with the address of this thread's entry in a buffer.
fn address(buffer: usize) -> Register {
    Register {
        ty: Type::Address,
        index: buffer,
    }
}

/// A kernel where thread number `i` runs `body` for entry `i` of each buffer.
fn one_per_thread(name: &str, comment: &str, buffers: usize, body: Vec<Instruction>) -> Function {
    let int = |index| Register {
        ty: Type::Int,
        index,
    };
    let (thread, within, threads) = (int(0), int(1), int(2));
    let spare = Register {
        ty: Type::Bool,
        index: 0,
    };
    let end = Label(0);

    // thread = block * BLOCK + number within the block
    let mut all = vec![
        Instruction::Special {
            to: thread,
            from: Special::Block,
        },
        Instruction::Special {
            to: within,
            from: Special::ThreadInBlock,
        },
        Instruction::Int {
            op: IntOp::Multiply,
            to: thread,
            a: Operand::Register(thread),
            b: Operand::Int(BLOCK as i32),
        },
        Instruction::Int {
            op: IntOp::Add,
            to: thread,
            a: Operand::Register(thread),
            b: Operand::Register(within),
        },
        // The last block may have more threads than there is work.
        Instruction::Parameter {
            to: threads,
            from: Parameter::Threads,
        },
        Instruction::Compare {
            to: spare,
            ty: Type::Int,
            test: Test::GreaterOrEqual,
            a: Operand::Register(thread),
            b: Operand::Register(threads),
        },
        Instruction::Jump {
            to: end,
            condition: spare,
        },
    ];
    for buffer in 0..buffers {
        let entry = address(buffer);
        all.push(Instruction::Parameter {
            to: entry,
            from: Parameter::Buffer(buffer),
        });
        all.push(Instruction::Address {
            to: entry,
            base: entry,
            index: Operand::Register(thread),
        });
    }
    all.extend(body);
    all.extend([Instruction::Label(end), Instruction::Return]);
    Function {
        name: name.to_owned(),
        comment: comment.to_owned(),
        buffers,
        // In the order of `Type::ALL`: ints, floats, addresses, bools.
        registers: [3, 1, buffers, 1],
        body: all,
    }
}
