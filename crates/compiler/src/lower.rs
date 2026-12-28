//! From a kernel's formula to the instructions that compute it.
//!
//! Every program has the same outline:
//!
//! ```text
//! work out which thread this is; stop if there is nothing left for it
//! turn the thread's number into loop variables
//! compute the formula, with a loop for every fold
//! store the result
//! ```
//!
//! The one refinement is about loops. Anything in a loop that is the same every
//! time round is computed once, before the loop starts.
//!
//! Loops are never inside other loops: `fuse` gives a fold that is needed
//! inside another one a kernel of its own.

use std::collections::{BTreeSet, HashMap};

use crate::expr::{Axis, Expr, Id, Node};
use crate::graph::Size;
use crate::kernel::{Kernel, TARGET};
use crate::ptx::{
    BLOCK, Function, Instruction, IntOp, Label, Operand, Parameter, Register, Special, Test, Type,
};
use crate::scalar::{
    Binary, EXP_HIGHEST, EXP_INVERSE_LN2, EXP_LN2_HIGH, EXP_LN2_LOW, EXP_LOWEST, EXP_SERIES, Fold,
    Unary,
};

pub fn lower(kernel: &Kernel, name: &str) -> Function {
    let mut writer = Writer {
        expr: kernel.expr.clone(),
        body: Vec::new(),
        registers: [0; 4],
        labels: 0,
        done: HashMap::new(),
        current_loop: None,
        buffers: Vec::new(),
        len: None,
    };
    writer.kernel(kernel);
    Function {
        name: name.to_owned(),
        comment: kernel.to_string(),
        buffers: kernel.buffers,
        registers: writer.registers,
        body: writer.body,
    }
}

struct Writer {
    expr: Expr,
    body: Vec<Instruction>,
    /// How many registers of each type are in use, in the order of `Type::ALL`.
    registers: [usize; 4],
    labels: usize,
    /// Nodes that have been computed, and where the result is.
    done: HashMap<Id, Operand>,
    /// The variable of the loop we are inside of, if any.
    current_loop: Option<Axis>,
    /// The start address of each buffer.
    buffers: Vec<Register>,
    len: Option<Operand>,
}

impl Writer {
    fn kernel(&mut self, kernel: &Kernel) {
        for buffer in 0..kernel.buffers {
            let from = Parameter::Buffer(buffer);
            let to = self.emit(Type::Address, |to| Instruction::Parameter { to, from });
            self.buffers.push(to);
        }

        // Which thread is this? Block 2's thread 5 is number 2 * 128 + 5.
        let block = self.special(Special::Block);
        let within = self.special(Special::ThreadInBlock);
        let first = self.int(IntOp::Multiply, block, Operand::Int(BLOCK as i32));
        let thread = self.int(IntOp::Add, first, within);
        let threads = self.parameter(Parameter::Threads);
        let end = self.new_label();
        self.jump_if(end, Test::GreaterOrEqual, thread, threads);

        // Its number becomes loop variables the way seconds become a time: the
        // last variable is what is left after dividing by its size, and so on.
        let mut rest = thread;
        for (place, axis) in kernel.grid.iter().enumerate().rev() {
            let value = if place == 0 {
                rest
            } else {
                let size = self.size(self.expr.axes[axis.0]);
                let value = self.int(IntOp::Remainder, rest, size);
                rest = self.int(IntOp::Divide, rest, size);
                value
            };
            let id = self.expr.push(Node::Axis(*axis));
            self.done.insert(id, value);
        }

        let value = self.value(kernel.value);
        let index = self.value(kernel.index);
        let address = self.address(TARGET, index);
        self.body.push(Instruction::Store {
            address,
            from: value,
        });
        self.body.push(Instruction::Label(end));
        self.body.push(Instruction::Return);
    }

    /// Computes a node, unless that was done already.
    fn value(&mut self, id: Id) -> Operand {
        if let Some(operand) = self.done.get(&id) {
            return *operand;
        }
        let operand = match self.expr.node(id).clone() {
            Node::Axis(axis) => panic!("{axis:?} is used outside its loop"),
            Node::Token => self.parameter(Parameter::Token),
            Node::Len => self.len(),
            Node::Linear { terms, constant } => self.linear(&terms, constant),
            Node::Quotient(x, by) => {
                let x = self.value(x);
                self.int(IntOp::Divide, x, whole(by))
            }
            Node::Remainder(x, by) => {
                let x = self.value(x);
                self.int(IntOp::Remainder, x, whole(by))
            }

            Node::Number(bits) => Operand::Float(f32::from_bits(bits)),
            Node::Load { buffer, index } => {
                let index = self.value(index);
                let address = self.address(buffer, index);
                self.float(|to| Instruction::Load { to, address })
            }
            Node::Unary(op, x) => {
                let x = self.value(x);
                match op {
                    Unary::Negate => self.float(|to| Instruction::Negate { to, x }),
                    Unary::SquareRoot => self.float(|to| Instruction::SquareRoot { to, x }),
                    Unary::Exp => self.exp(x),
                }
            }
            Node::Binary(op, a, b) => {
                let a = self.value(a);
                let b = self.value(b);
                self.float(|to| Instruction::Float { op, to, a, b })
            }
            Node::Fold { fold, axis, value } => self.fold(fold, axis, value),
        };
        self.done.insert(id, operand);
        operand
    }

    /// Writes a loop:
    ///
    /// ```text
    /// result = start; i = 0
    /// again:
    ///     result = result + value(i)
    ///     i = i + 1
    ///     if i < size, go to again
    /// ```
    fn fold(&mut self, fold: Fold, axis: Axis, value: Id) -> Operand {
        assert!(self.current_loop.is_none(), "a loop inside a loop");
        self.compute_fixed_parts(value, axis);
        let size = self.size(self.expr.axes[axis.0]);

        let result = self.emit(Type::Float, |to| Instruction::Move {
            to,
            from: Operand::Float(fold.start()),
        });
        let i = self.emit(Type::Int, |to| Instruction::Move {
            to,
            from: Operand::Int(0),
        });
        let again = self.new_label();
        self.body.push(Instruction::Label(again));

        let id = self.expr.push(Node::Axis(axis));
        self.done.insert(id, Operand::Register(i));
        self.current_loop = Some(axis);
        let value = self.value(value);
        self.body.push(Instruction::Float {
            op: fold.step(),
            to: result,
            a: Operand::Register(result),
            b: value,
        });
        self.body.push(Instruction::Int {
            op: IntOp::Add,
            to: i,
            a: Operand::Register(i),
            b: Operand::Int(1),
        });
        self.jump_if(again, Test::Less, Operand::Register(i), size);
        self.current_loop = None;
        Operand::Register(result)
    }

    /// Computes everything inside `id` that does not depend on `axis`.
    fn compute_fixed_parts(&mut self, id: Id, axis: Axis) {
        if !self.variables(id).contains(&axis) {
            self.value(id);
            return;
        }
        match self.expr.node(id).clone() {
            Node::Linear { terms, constant } => {
                for (term, _) in &terms {
                    self.compute_fixed_parts(*term, axis);
                }
                let (fixed, _) = self.separate(&terms, constant, axis);
                self.value(fixed);
            }
            node => {
                for input in inputs(&node) {
                    self.compute_fixed_parts(input, axis);
                }
            }
        }
    }

    /// Adds up `terms` and `constant`.
    fn linear(&mut self, terms: &[(Id, i64)], constant: i64) -> Operand {
        // In a loop, start from the part that was computed before it.
        let varies = |writer: &Self, axis| {
            let mut terms = terms.iter();
            terms.any(|(id, _)| writer.variables(*id).contains(&axis))
        };
        let (mut total, terms) = match self.current_loop {
            Some(axis) if varies(self, axis) => {
                let (fixed, varying) = self.separate(terms, constant, axis);
                (self.value(fixed), varying)
            }
            _ => (whole(constant), terms.to_vec()),
        };
        for (id, factor) in terms {
            let mut term = self.value(id);
            if factor != 1 {
                term = self.int(IntOp::Multiply, term, whole(factor));
            }
            total = match total {
                Operand::Int(0) => term,
                _ => self.int(IntOp::Add, term, total),
            };
        }
        total
    }

    /// Separates a sum into a node with everything that does not depend on
    /// `axis`, and the terms that do.
    fn separate(&mut self, terms: &[(Id, i64)], constant: i64, axis: Axis) -> (Id, Vec<(Id, i64)>) {
        let (varying, fixed): (Vec<_>, Vec<_>) = terms
            .iter()
            .partition(|(id, _)| self.variables(*id).contains(&axis));
        (self.expr.linear(fixed, constant), varying)
    }

    /// The loop variables a node depends on.
    fn variables(&self, id: Id) -> BTreeSet<Axis> {
        let node = self.expr.node(id);
        let mut variables: BTreeSet<Axis> = inputs(node)
            .into_iter()
            .flat_map(|input| self.variables(input))
            .collect();
        match node {
            Node::Axis(axis) => {
                variables.insert(*axis);
            }
            // Outside a fold, its variable does not exist.
            Node::Fold { axis, .. } => {
                variables.remove(axis);
            }
            _ => {}
        }
        variables
    }

    /// The same steps as `scalar::exp`, which explains them.
    fn exp(&mut self, x: Operand) -> Operand {
        let limit = |writer: &mut Self, x, test, limit| {
            let limit = Operand::Float(limit);
            let condition = writer.compare(Type::Float, test, x, limit);
            writer.float(|to| Instruction::Choose {
                to,
                condition,
                then: limit,
                otherwise: x,
            })
        };
        let x = limit(self, x, Test::Greater, EXP_HIGHEST);
        let x = limit(self, x, Test::Less, EXP_LOWEST);

        let scaled = self.float(|to| Instruction::Float {
            op: Binary::Multiply,
            to,
            a: x,
            b: Operand::Float(EXP_INVERSE_LN2),
        });
        let n = self.emit(Type::Int, |to| Instruction::Round { to, x: scaled });
        let n = Operand::Register(n);
        let n_float = self.float(|to| Instruction::ToFloat { to, x: n });
        let r = self.multiply_add(n_float, Operand::Float(-EXP_LN2_HIGH), x);
        let r = self.multiply_add(n_float, Operand::Float(-EXP_LN2_LOW), r);

        let mut sum = Operand::Float(EXP_SERIES[0]);
        for term in &EXP_SERIES[1..] {
            sum = self.multiply_add(sum, r, Operand::Float(*term));
        }

        let half = self.int(IntOp::ShiftRight, n, Operand::Int(1));
        let minus_half = self.int(IntOp::Multiply, half, Operand::Int(-1));
        let other_half = self.int(IntOp::Add, n, minus_half);
        for power in [half, other_half] {
            let exponent = self.int(IntOp::Add, power, Operand::Int(127));
            let bits = self.int(IntOp::ShiftLeft, exponent, Operand::Int(23));
            let factor = self.float(|to| Instruction::FromBits { to, x: bits });
            sum = self.float(|to| Instruction::Float {
                op: Binary::Multiply,
                to,
                a: sum,
                b: factor,
            });
        }
        sum
    }

    // Helpers that write one or two instructions each.

    /// Writes an instruction whose result goes to a new register.
    fn emit(&mut self, ty: Type, instruction: impl FnOnce(Register) -> Instruction) -> Register {
        let place = Type::ALL.iter().position(|other| *other == ty);
        let count = &mut self.registers[place.expect("ALL has every type")];
        let to = Register { ty, index: *count };
        *count += 1;
        self.body.push(instruction(to));
        to
    }

    fn float(&mut self, instruction: impl FnOnce(Register) -> Instruction) -> Operand {
        Operand::Register(self.emit(Type::Float, instruction))
    }

    fn int(&mut self, op: IntOp, a: Operand, b: Operand) -> Operand {
        Operand::Register(self.emit(Type::Int, |to| Instruction::Int { op, to, a, b }))
    }

    fn multiply_add(&mut self, a: Operand, b: Operand, c: Operand) -> Operand {
        self.float(|to| Instruction::MultiplyAdd { to, a, b, c })
    }

    fn special(&mut self, from: Special) -> Operand {
        Operand::Register(self.emit(Type::Int, |to| Instruction::Special { to, from }))
    }

    fn parameter(&mut self, from: Parameter) -> Operand {
        Operand::Register(self.emit(Type::Int, |to| Instruction::Parameter { to, from }))
    }

    fn address(&mut self, buffer: usize, index: Operand) -> Register {
        let base = self.buffers[buffer];
        self.emit(Type::Address, |to| Instruction::Address { to, base, index })
    }

    fn compare(&mut self, ty: Type, test: Test, a: Operand, b: Operand) -> Register {
        self.emit(Type::Bool, |to| Instruction::Compare { to, ty, test, a, b })
    }

    /// Jumps if the comparison between two whole numbers holds.
    fn jump_if(&mut self, to: Label, test: Test, a: Operand, b: Operand) {
        let condition = self.compare(Type::Int, test, a, b);
        self.body.push(Instruction::Jump { to, condition });
    }

    fn new_label(&mut self) -> Label {
        self.labels += 1;
        Label(self.labels - 1)
    }

    fn size(&mut self, size: Size) -> Operand {
        match size {
            Size::Fixed(size) => whole(size as i64),
            Size::Len => self.len(),
        }
    }

    fn len(&mut self) -> Operand {
        if let Some(len) = self.len {
            return len;
        }
        let len = self.parameter(Parameter::Len);
        self.len = Some(len);
        len
    }
}

/// The nodes a node is computed from.
fn inputs(node: &Node) -> Vec<Id> {
    match node {
        Node::Axis(_) | Node::Token | Node::Len | Node::Number(_) => vec![],
        Node::Linear { terms, .. } => terms.iter().map(|(id, _)| *id).collect(),
        Node::Quotient(x, _) | Node::Remainder(x, _) | Node::Unary(_, x) => vec![*x],
        Node::Load { index, .. } => vec![*index],
        Node::Binary(_, a, b) => vec![*a, *b],
        Node::Fold { value, .. } => vec![*value],
    }
}

fn whole(value: i64) -> Operand {
    Operand::Int(i32::try_from(value).expect("kernels count in 32 bits"))
}
