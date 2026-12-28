//! The second language: what one thread does.
//!
//! A kernel is a program that many GPU threads run at once. Each thread
//! computes one entry of the result. The kernel's `grid` says how many threads
//! there are: one for every combination of its loop variables.
//!
//! Kernels print as readable formulas. Multiplying a table by a vector is:
//!
//! ```text
//! for i in 0..3072:
//!     a[i] = sum(j in 0..1024: b[1024*i + j] * c[j])
//! ```

use std::fmt;

use crate::expr::{Axis, Expr, Id, Node};
use crate::graph::Size;
use crate::scalar::{Binary, Fold, Unary};

/// The buffer every kernel writes to. The others are only read.
pub const TARGET: usize = 0;

#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub expr: Expr,
    /// The variables that differ between threads. The last one changes fastest.
    pub grid: Vec<Axis>,
    /// How many buffers it uses, including the target.
    pub buffers: usize,
    /// Which entry of the target this thread computes.
    pub index: Id,
    /// The number to store there.
    pub value: Id,
}

impl Kernel {
    pub fn grid_sizes(&self) -> Vec<Size> {
        self.grid
            .iter()
            .map(|axis| self.expr.axes[axis.0])
            .collect()
    }

    fn text(&self, id: Id) -> String {
        let text = |id: &Id| self.text(*id);
        match self.expr.node(id) {
            Node::Axis(axis) => axis_name(*axis),
            Node::Token => "token".to_owned(),
            Node::Len => "len".to_owned(),
            Node::Linear { terms, constant } => {
                let mut parts: Vec<String> = terms
                    .iter()
                    .map(|(id, factor)| match factor {
                        1 => text(id),
                        _ => format!("{factor}*{}", text(id)),
                    })
                    .collect();
                if *constant != 0 || parts.is_empty() {
                    parts.push(constant.to_string());
                }
                parts.join(" + ").replace("+ -", "- ")
            }
            Node::Quotient(x, by) => format!("({} / {by})", self.bracketed(*x)),
            Node::Remainder(x, by) => format!("({} % {by})", self.bracketed(*x)),
            Node::Number(bits) => format!("{:?}", f32::from_bits(*bits)),
            Node::Load { buffer, index } => format!("{}[{}]", buffer_name(*buffer), text(index)),
            Node::Unary(op, x) => match op {
                Unary::Negate => format!("-{}", text(x)),
                Unary::SquareRoot => format!("sqrt({})", text(x)),
                Unary::Exp => format!("exp({})", text(x)),
            },
            Node::Binary(op, a, b) => match op {
                Binary::Add => format!("({} + {})", text(a), text(b)),
                Binary::Subtract => format!("({} - {})", text(a), text(b)),
                Binary::Multiply => format!("{} * {}", text(a), text(b)),
                Binary::Divide => format!("({} / {})", text(a), text(b)),
                Binary::Max => format!("max({}, {})", text(a), text(b)),
            },
            Node::Fold { fold, axis, value } => {
                let name = match fold {
                    Fold::Sum => "sum",
                    Fold::Max => "max",
                };
                format!("{name}({}: {})", self.range(*axis), text(value))
            }
        }
    }

    /// Puts brackets around a sum, so that what follows applies to all of it.
    fn bracketed(&self, id: Id) -> String {
        match self.expr.node(id) {
            Node::Linear { .. } => format!("({})", self.text(id)),
            _ => self.text(id),
        }
    }

    fn range(&self, axis: Axis) -> String {
        let end = match self.expr.axes[axis.0] {
            Size::Fixed(size) => size.to_string(),
            Size::Len => "len".to_owned(),
        };
        format!("{} in 0..{end}", axis_name(axis))
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let ranges: Vec<String> = self.grid.iter().map(|axis| self.range(*axis)).collect();
        if !ranges.is_empty() {
            write!(f, "for {}:\n    ", ranges.join(", "))?;
        }
        let target = buffer_name(TARGET);
        write!(
            f,
            "{target}[{}] = {}",
            self.text(self.index),
            self.text(self.value)
        )
    }
}

/// a, b, ... h, then b8, b9, ...
fn buffer_name(buffer: usize) -> String {
    match buffer {
        0..8 => char::from(b'a' + buffer as u8).to_string(),
        _ => format!("b{buffer}"),
    }
}

/// i, j, ... z, then i18, i19, ...
fn axis_name(axis: Axis) -> String {
    match axis.0 {
        0..18 => char::from(b'i' + axis.0 as u8).to_string(),
        n => format!("i{n}"),
    }
}
