//! From graph to kernels: deciding what to compute together.
//!
//! The simple way is one kernel per operation, each writing its result to
//! memory for the next one to read. But memory is the slowest part of a GPU.
//! *Fusion* joins operations into one kernel, so that intermediate results stay
//! inside the thread. Multiplying a table by a vector would otherwise write a
//! product as big as the table, only to add it all up again.
//!
//! It takes two steps. First decide which tensors get a buffer in memory; see
//! [`choose_buffers`]. Then write one kernel for each of those, by starting at
//! its result and substituting formulas backwards until reaching something that
//! is already in memory.

use std::collections::HashMap;

use crate::expr::{Expr, Id, Node};
use crate::graph::{Graph, Op, Shape, Size, Tensor};
use crate::kernel::{Kernel, TARGET};

/// Refers to a [`Buffer`] in a [`Schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(pub usize);

pub struct Buffer {
    pub kind: BufferKind,
    pub shape: Shape,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BufferKind {
    /// Filled in from outside.
    Input(String),
    /// Kept between steps.
    Memory(String),
    /// Only needed during a step.
    Temporary,
}

/// One kernel, and the buffers to run it on. The first is the target.
pub struct Launch {
    pub kernel: Kernel,
    pub buffers: Vec<BufferId>,
}

/// What to run, in order.
pub struct Schedule {
    pub capacity: usize,
    pub buffers: Vec<Buffer>,
    pub launches: Vec<Launch>,
    /// Where each of the graph's outputs ends up.
    pub outputs: Vec<(String, BufferId)>,
}

pub fn fuse(graph: &Graph) -> Schedule {
    let stored = choose_buffers(graph);

    let mut buffers = Vec::new();
    let mut buffer_of = HashMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        let kind = match &node.op {
            Op::Input(name) => BufferKind::Input(name.clone()),
            Op::Remember { name, .. } => BufferKind::Memory(name.clone()),
            _ => BufferKind::Temporary,
        };
        if stored[index] {
            let entries = crate::graph::count(&node.shape, graph.capacity);
            assert!(entries <= i32::MAX as usize, "kernels count in 32 bits");
            buffer_of.insert(Tensor(index), BufferId(buffers.len()));
            buffers.push(Buffer {
                kind,
                shape: node.shape.clone(),
            });
        }
    }

    let launches = (0..graph.nodes.len())
        .map(Tensor)
        .filter(|tensor| buffer_of.contains_key(tensor))
        .filter(|tensor| !matches!(graph.node(*tensor).op, Op::Input(_)))
        .map(|tensor| write_kernel(graph, &buffer_of, tensor))
        .collect();
    let outputs = graph.outputs.iter();
    Schedule {
        capacity: graph.capacity,
        launches,
        outputs: outputs
            .map(|(name, tensor)| (name.clone(), buffer_of[tensor]))
            .collect(),
        buffers,
    }
}

/// Decides which tensors are written to memory. The rest are recomputed inside
/// every kernel that uses them, so they must be cheap to compute there.
///
/// A computed tensor is stored if
///
/// - it is an output or part of the KV cache, or
/// - it is used more than once, or
/// - it is a fold whose result would be needed repeatedly by one kernel. That
///   would run the whole loop again each time.
///
/// Inputs are in memory already. Moving entries is free, so a moved tensor is
/// never stored for its own sake, and its uses count as uses of the original.
fn choose_buffers(graph: &Graph) -> Vec<bool> {
    let mut stored = vec![false; graph.nodes.len()];
    let mut uses = vec![0; graph.nodes.len()];
    let mut repeated = vec![false; graph.nodes.len()];
    for (_, tensor) in &graph.outputs {
        stored[tensor.0] = true;
    }

    // From the results back to the inputs, so that everything about how a
    // tensor is used is known by the time we reach it.
    for index in (0..graph.nodes.len()).rev() {
        let wanted = stored[index] || uses[index] > 0;
        if !wanted {
            continue; // Nothing needs it, so it is never computed at all.
        }
        let op = &graph.nodes[index].op;
        stored[index] |= match op {
            Op::Input(_) | Op::Remember { .. } => true,
            Op::Unary(..) | Op::Binary(..) => uses[index] > 1,
            Op::Fold(..) => uses[index] > 1 || repeated[index],
            _ => false,
        };

        // A stored tensor is computed once by a kernel of its own. Otherwise
        // its inputs are used wherever it is used, as often as it is.
        let (times, mut again) = if stored[index] {
            (1, false)
        } else {
            (uses[index], repeated[index])
        };
        again |= matches!(op, Op::Expand(..) | Op::Fold(..));
        for input in inputs(op) {
            uses[input.0] += times;
            repeated[input.0] |= again;
        }
    }
    stored
}

/// The tensors an operation is computed from.
fn inputs(op: &Op) -> Vec<Tensor> {
    match op {
        Op::Input(_) | Op::Constant(_) => vec![],
        Op::Binary(_, a, b) => vec![*a, *b],
        Op::Unary(_, x)
        | Op::Fold(_, x)
        | Op::Expand(x, _)
        | Op::Permute(x, _)
        | Op::Split { from: x, .. }
        | Op::Merge(x, _)
        | Op::Flip(x, _)
        | Op::TokenRow(x)
        | Op::Remember { row: x, .. } => vec![*x],
    }
}

/// Writes the kernel that computes `target`.
fn write_kernel(graph: &Graph, buffer_of: &HashMap<Tensor, BufferId>, target: Tensor) -> Launch {
    let mut writer = Writer {
        graph,
        buffer_of,
        expr: Expr::new(graph.capacity),
        buffers: vec![buffer_of[&target]],
        done: HashMap::new(),
    };

    // Remembering computes only the newest row, and stores it after the others.
    let (computed, first_index) = match graph.node(target).op {
        Op::Remember { row, .. } => {
            let row_size = crate::graph::count(graph.shape(row), graph.capacity) as i64;
            let len = writer.expr.push(Node::Len);
            let index = writer.expr.linear(vec![(len, row_size)], -row_size);
            (row, index)
        }
        _ => (target, writer.expr.whole(0)),
    };

    let grid: Vec<_> = graph
        .shape(computed)
        .iter()
        .map(|size| writer.expr.new_axis(*size))
        .collect();
    let at: Vec<Id> = grid
        .iter()
        .map(|axis| writer.expr.push(Node::Axis(*axis)))
        .collect();
    let within = writer.flat_index(graph.shape(computed), &at);
    let index = writer.expr.multiply_add(within, 1, first_index);
    let value = if computed == target {
        writer.compute(computed, &at)
    } else {
        writer.value(computed, &at)
    };
    Launch {
        kernel: Kernel {
            grid,
            buffers: writer.buffers.len(),
            index,
            value,
            expr: writer.expr,
        },
        buffers: writer.buffers,
    }
}

struct Writer<'a> {
    graph: &'a Graph,
    buffer_of: &'a HashMap<Tensor, BufferId>,
    expr: Expr,
    /// The buffers this kernel uses so far. Its formulas refer to them by their
    /// place in this list, so that equal kernels on other buffers look equal.
    buffers: Vec<BufferId>,
    /// Entries that already have a formula.
    done: HashMap<(Tensor, Vec<Id>), Id>,
}

impl Writer<'_> {
    /// A formula for entry `at` of `tensor`.
    fn value(&mut self, tensor: Tensor, at: &[Id]) -> Id {
        let key = (tensor, at.to_vec());
        if let Some(id) = self.done.get(&key) {
            return *id;
        }
        let id = match self.buffer_of.get(&tensor) {
            Some(buffer) => self.load(tensor, *buffer, at),
            None => self.compute(tensor, at),
        };
        self.done.insert(key, id);
        id
    }

    /// Reads the entry from memory.
    fn load(&mut self, tensor: Tensor, buffer: BufferId, at: &[Id]) -> Id {
        // The target is not looked for: reading it back would be a mistake.
        let known = self.buffers[TARGET + 1..].iter().position(|b| *b == buffer);
        let buffer = match known {
            Some(place) => place + TARGET + 1,
            None => {
                self.buffers.push(buffer);
                self.buffers.len() - 1
            }
        };
        let index = self.flat_index(self.graph.shape(tensor), at);
        self.expr.push(Node::Load { buffer, index })
    }

    /// Works the entry out from the inputs of the operation.
    fn compute(&mut self, tensor: Tensor, at: &[Id]) -> Id {
        let graph = self.graph;
        let mut at = at.to_vec();
        match &graph.node(tensor).op {
            Op::Constant(value) => self.expr.number(*value),
            Op::Unary(op, x) => {
                let x = self.value(*x, &at);
                self.expr.push(Node::Unary(*op, x))
            }
            Op::Binary(op, a, b) => {
                let a = self.value(*a, &at);
                let b = self.value(*b, &at);
                self.expr.push(Node::Binary(*op, a, b))
            }
            Op::Fold(fold, x) => {
                let size = *graph.shape(*x).last().expect("an axis to fold");
                let axis = self.expr.new_axis(size);
                at.push(self.expr.push(Node::Axis(axis)));
                let value = self.value(*x, &at);
                self.expr.push(Node::Fold {
                    fold: *fold,
                    axis,
                    value,
                })
            }
            // The rest only move entries: work out where this one came from.
            Op::Expand(x, axis) => {
                at.remove(*axis);
                self.value(*x, &at)
            }
            Op::Permute(x, order) => {
                let to = at.clone();
                for (axis, from_axis) in order.iter().enumerate() {
                    at[*from_axis] = to[axis];
                }
                self.value(*x, &at)
            }
            Op::Split { from, axis, inner } => {
                let within = at.remove(axis + 1);
                at[*axis] = self.expr.multiply_add(at[*axis], *inner as i64, within);
                self.value(*from, &at)
            }
            Op::Merge(x, axis) => {
                let inner = graph.shape(*x)[axis + 1].at(graph.capacity) as i64;
                let (outer, within) = self.expr.divide(at[*axis], inner);
                at[*axis] = outer;
                at.insert(axis + 1, within);
                self.value(*x, &at)
            }
            Op::Flip(x, axis) => {
                let last = match graph.shape(*x)[*axis] {
                    Size::Fixed(size) => self.expr.whole(size as i64 - 1),
                    Size::Len => {
                        let len = self.expr.push(Node::Len);
                        self.expr.linear(vec![(len, 1)], -1)
                    }
                };
                at[*axis] = self.expr.multiply_add(at[*axis], -1, last);
                self.value(*x, &at)
            }
            Op::TokenRow(table) => {
                at.insert(0, self.expr.push(Node::Token));
                self.value(*table, &at)
            }
            Op::Input(_) | Op::Remember { .. } => unreachable!("always has a buffer"),
        }
    }

    /// Where entry `at` is in memory: row after row, with room for the largest
    /// possible Len so that nothing moves when Len grows.
    fn flat_index(&mut self, shape: &[Size], at: &[Id]) -> Id {
        let mut index = self.expr.whole(0);
        for (size, at) in shape.iter().zip(at) {
            let size = size.at(self.graph.capacity) as i64;
            index = self.expr.multiply_add(index, size, *at);
        }
        index
    }
}
