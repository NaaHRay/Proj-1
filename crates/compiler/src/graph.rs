//! The first language: whole tensors.
//!
//! A graph is a list of tensors, each computed from earlier ones. It says what
//! to compute and nothing about how. The operations come in three kinds:
//!
//! - arithmetic on matching entries (`add`, `exp`, ...)
//! - folding the last axis away (`sum`, `largest`)
//! - moving entries around without changing them (`expand`, `split`, ...)
//!
//! There is no matrix multiplication, because the three kinds can express it:
//! expand the vector to the table's shape, multiply, then sum.
//!
//! A graph describes one step: running one token through the model. Two things
//! differ between steps, the *token* and *Len*, the number of tokens so far
//! including this one.
//!
//! Mistakes such as mismatched shapes are bugs in the code that builds the
//! graph, so they panic, with a message that points at the offending call.

use crate::scalar::{Binary, Fold, Unary};

/// The length of one axis of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Size {
    Fixed(usize),
    /// The number of tokens so far. It grows by one every step.
    Len,
}

impl Size {
    /// The actual length when there are `len` tokens.
    pub fn at(self, len: usize) -> usize {
        match self {
            Size::Fixed(size) => size,
            Size::Len => len,
        }
    }
}

pub type Shape = Vec<Size>;

/// How many entries `shape` has when there are `len` tokens.
pub fn count(shape: &[Size], len: usize) -> usize {
    shape.iter().map(|size| size.at(len)).product()
}

/// Buffers have room for the longest possible Len. Given a whole buffer, this
/// picks out the entries that are in use when there are `len` tokens.
pub fn in_use(mut data: Vec<f32>, shape: &[Size], capacity: usize, len: usize) -> Vec<f32> {
    // Close the gaps one axis at a time, starting with the last: of every
    // `room` blocks, keep the first `size`.
    let mut block = 1;
    for axis in shape.iter().rev() {
        let (size, room) = (axis.at(len), axis.at(capacity));
        if size < room {
            let rows = data.chunks_exact(block * room);
            data = rows.flat_map(|row| &row[..block * size]).copied().collect();
        }
        block *= size;
    }
    data
}

/// Refers to a tensor in a [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tensor(pub(crate) usize);

#[derive(Clone, Debug)]
pub enum Op {
    /// Numbers from outside: the model's weights, or something that is new
    /// every step.
    Input(String),
    /// The same number everywhere.
    Constant(f32),

    Unary(Unary, Tensor),
    /// Both tensors must have the same shape; use `Expand` first if not.
    Binary(Binary, Tensor, Tensor),
    /// Combines the numbers along the last axis, which disappears.
    Fold(Fold, Tensor),

    /// Adds a new axis at this position, repeating the tensor along it.
    Expand(Tensor, usize),
    /// Reorders the axes: axis `i` of the result is axis `order[i]` here.
    Permute(Tensor, Vec<usize>),
    /// Cuts one axis into rows of `inner`, making it two axes.
    Split {
        from: Tensor,
        axis: usize,
        inner: usize,
    },
    /// Undoes `Split`: joins `axis` with the one after it.
    Merge(Tensor, usize),
    /// Reverses the order along an axis.
    Flip(Tensor, usize),

    /// The row of a table that belongs to the current token.
    TokenRow(Tensor),
    /// Adds a row to a list that is remembered between steps, and gives the
    /// whole list, one row per token so far. This is the KV cache.
    Remember {
        name: String,
        row: Tensor,
    },
}

pub struct Node {
    pub op: Op,
    pub shape: Shape,
}

pub struct Graph {
    /// The most tokens there can be. Memory is set aside for this many.
    pub capacity: usize,
    pub nodes: Vec<Node>,
    /// The results the caller wants, by name.
    pub outputs: Vec<(String, Tensor)>,
}

impl Graph {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            capacity,
            nodes: Vec::new(),
            outputs: Vec::new(),
        }
    }

    pub fn node(&self, tensor: Tensor) -> &Node {
        &self.nodes[tensor.0]
    }

    pub fn shape(&self, tensor: Tensor) -> &[Size] {
        &self.node(tensor).shape
    }

    /// Asks for a tensor to be readable afterwards, under this name.
    pub fn output(&mut self, name: &str, tensor: Tensor) {
        assert!(self.outputs.iter().all(|(other, _)| other != name));
        self.outputs.push((name.to_owned(), tensor));
    }

    /// Numbers from outside. Asking for the same name again gives the same
    /// tensor, which is how two parts of a model share a table.
    #[track_caller]
    pub fn input(&mut self, name: &str, shape: &[usize]) -> Tensor {
        let shape: Shape = shape.iter().map(|size| Size::Fixed(*size)).collect();
        let existing = self
            .nodes
            .iter()
            .position(|node| matches!(&node.op, Op::Input(other) if other == name));
        if let Some(index) = existing {
            assert_eq!(self.nodes[index].shape, shape, "input {name}");
            return Tensor(index);
        }
        self.push(Op::Input(name.to_owned()), shape)
    }

    pub fn constant(&mut self, value: f32, shape: &[Size]) -> Tensor {
        self.push(Op::Constant(value), shape.to_vec())
    }

    pub fn unary(&mut self, op: Unary, x: Tensor) -> Tensor {
        self.push(Op::Unary(op, x), self.shape(x).to_vec())
    }

    #[track_caller]
    pub fn binary(&mut self, op: Binary, a: Tensor, b: Tensor) -> Tensor {
        assert_eq!(self.shape(a), self.shape(b), "{op:?} needs equal shapes");
        self.push(Op::Binary(op, a, b), self.shape(a).to_vec())
    }

    #[track_caller]
    pub fn fold(&mut self, fold: Fold, x: Tensor) -> Tensor {
        let (_, rest) = self.shape(x).split_last().expect("an axis to fold");
        let shape = rest.to_vec();
        self.push(Op::Fold(fold, x), shape)
    }

    pub fn expand(&mut self, x: Tensor, axis: usize, size: Size) -> Tensor {
        let mut shape = self.shape(x).to_vec();
        shape.insert(axis, size);
        self.push(Op::Expand(x, axis), shape)
    }

    #[track_caller]
    pub fn permute(&mut self, x: Tensor, order: &[usize]) -> Tensor {
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.into_iter().eq(0..self.shape(x).len()),
            "{order:?} must name every axis once"
        );
        let shape = order.iter().map(|axis| self.shape(x)[*axis]).collect();
        self.push(Op::Permute(x, order.to_vec()), shape)
    }

    #[track_caller]
    pub fn split(&mut self, x: Tensor, axis: usize, inner: usize) -> Tensor {
        let mut shape = self.shape(x).to_vec();
        let size = fixed(shape[axis]);
        assert!(size.is_multiple_of(inner), "{size} into rows of {inner}");
        shape[axis] = Size::Fixed(size / inner);
        shape.insert(axis + 1, Size::Fixed(inner));
        let from = x;
        self.push(Op::Split { from, axis, inner }, shape)
    }

    #[track_caller]
    pub fn merge(&mut self, x: Tensor, axis: usize) -> Tensor {
        let mut shape = self.shape(x).to_vec();
        let inner = fixed(shape.remove(axis + 1));
        shape[axis] = Size::Fixed(fixed(shape[axis]) * inner);
        self.push(Op::Merge(x, axis), shape)
    }

    #[track_caller]
    pub fn flip(&mut self, x: Tensor, axis: usize) -> Tensor {
        assert!(axis < self.shape(x).len());
        self.push(Op::Flip(x, axis), self.shape(x).to_vec())
    }

    #[track_caller]
    pub fn token_row(&mut self, table: Tensor) -> Tensor {
        let (_, row) = self.shape(table).split_first().expect("a table");
        let shape = row.to_vec();
        self.push(Op::TokenRow(table), shape)
    }

    #[track_caller]
    pub fn remember(&mut self, name: &str, row: Tensor) -> Tensor {
        let taken = |node: &Node| matches!(&node.op, Op::Remember { name: n, .. } if n == name);
        assert!(!self.nodes.iter().any(taken), "{name} already exists");
        // Earlier rows are never written again, so they cannot grow either.
        assert!(!self.shape(row).contains(&Size::Len), "a row must be fixed");
        let mut shape = vec![Size::Len];
        shape.extend(self.shape(row));
        let name = name.to_owned();
        self.push(Op::Remember { name, row }, shape)
    }

    // Shorthands, so that models read like formulas.

    #[track_caller]
    pub fn add(&mut self, a: Tensor, b: Tensor) -> Tensor {
        self.binary(Binary::Add, a, b)
    }

    #[track_caller]
    pub fn subtract(&mut self, a: Tensor, b: Tensor) -> Tensor {
        self.binary(Binary::Subtract, a, b)
    }

    #[track_caller]
    pub fn multiply(&mut self, a: Tensor, b: Tensor) -> Tensor {
        self.binary(Binary::Multiply, a, b)
    }

    #[track_caller]
    pub fn divide(&mut self, a: Tensor, b: Tensor) -> Tensor {
        self.binary(Binary::Divide, a, b)
    }

    pub fn multiply_by(&mut self, x: Tensor, factor: f32) -> Tensor {
        let shape = self.shape(x).to_vec();
        let factor = self.constant(factor, &shape);
        self.multiply(x, factor)
    }

    pub fn negate(&mut self, x: Tensor) -> Tensor {
        self.unary(Unary::Negate, x)
    }

    pub fn exp(&mut self, x: Tensor) -> Tensor {
        self.unary(Unary::Exp, x)
    }

    #[track_caller]
    pub fn sum(&mut self, x: Tensor) -> Tensor {
        self.fold(Fold::Sum, x)
    }

    #[track_caller]
    pub fn largest(&mut self, x: Tensor) -> Tensor {
        self.fold(Fold::Max, x)
    }

    fn push(&mut self, op: Op, shape: Shape) -> Tensor {
        self.nodes.push(Node { op, shape });
        Tensor(self.nodes.len() - 1)
    }
}

/// The size of an axis that must not depend on the number of tokens.
#[track_caller]
fn fixed(size: Size) -> usize {
    match size {
        Size::Fixed(size) => size,
        Size::Len => panic!("a Len axis cannot be split or merged"),
    }
}
