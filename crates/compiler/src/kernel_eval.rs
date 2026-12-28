//! Runs kernels directly, one thread after another.
//!
//! Comparing this with `graph_eval` checks the fusion step on its own, before
//! any GPU instructions exist.

use crate::expr::{Expr, Id, Node};
use crate::fuse::{BufferKind, Schedule};
use crate::graph::count;
use crate::graph_eval::Values;
use crate::kernel::TARGET;

/// Every buffer's contents, at its largest size.
pub type Buffers = Vec<Vec<f32>>;

/// Sets up the buffers, with the inputs filled in and the rest NaN, so that
/// reading something that was never written shows up.
pub fn buffers(schedule: &Schedule, inputs: &Values) -> Buffers {
    let new = |buffer: &crate::fuse::Buffer| match &buffer.kind {
        BufferKind::Input(name) => inputs[name].clone(),
        _ => vec![f32::NAN; count(&buffer.shape, schedule.capacity)],
    };
    schedule.buffers.iter().map(new).collect()
}

/// Runs one step.
pub fn run(schedule: &Schedule, buffers: &mut Buffers, token: usize, len: usize) {
    for launch in &schedule.launches {
        let kernel = &launch.kernel;
        let sizes: Vec<usize> = kernel.grid_sizes().iter().map(|s| s.at(len)).collect();
        let threads: usize = sizes.iter().product();
        let stores: Vec<(usize, f32)> = (0..threads)
            .map(|thread| {
                let mut run = Thread {
                    expr: &kernel.expr,
                    loads: launch.buffers.iter().map(|id| &buffers[id.0][..]).collect(),
                    axes: vec![0; kernel.expr.axes.len()],
                    token,
                    len,
                };
                let mut rest = thread;
                for (axis, size) in kernel.grid.iter().zip(&sizes).rev() {
                    run.axes[axis.0] = rest % size;
                    rest /= size;
                }
                (run.whole(kernel.index) as usize, run.number(kernel.value))
            })
            .collect();
        for (index, value) in stores {
            buffers[launch.buffers[TARGET].0][index] = value;
        }
    }
}

struct Thread<'a> {
    expr: &'a Expr,
    loads: Vec<&'a [f32]>,
    /// The current value of every loop variable.
    axes: Vec<usize>,
    token: usize,
    len: usize,
}

impl Thread<'_> {
    fn whole(&self, id: Id) -> i64 {
        match self.expr.node(id) {
            Node::Axis(axis) => self.axes[axis.0] as i64,
            Node::Token => self.token as i64,
            Node::Len => self.len as i64,
            Node::Linear { terms, constant } => {
                let terms = terms.iter().map(|(id, factor)| self.whole(*id) * factor);
                terms.sum::<i64>() + constant
            }
            Node::Quotient(x, by) => self.whole(*x) / by,
            Node::Remainder(x, by) => self.whole(*x) % by,
            node => panic!("{node:?} is not a whole number"),
        }
    }

    fn number(&mut self, id: Id) -> f32 {
        let expr = self.expr;
        match expr.node(id) {
            Node::Number(bits) => f32::from_bits(*bits),
            Node::Load { buffer, index } => self.loads[*buffer][self.whole(*index) as usize],
            Node::Unary(op, x) => op.apply(self.number(*x)),
            Node::Binary(op, a, b) => op.apply(self.number(*a), self.number(*b)),
            Node::Fold { fold, axis, value } => {
                let mut result = fold.start();
                for i in 0..expr.axes[axis.0].at(self.len) {
                    self.axes[axis.0] = i;
                    result = fold.step().apply(result, self.number(*value));
                }
                result
            }
            node => panic!("{node:?} is not an f32"),
        }
    }
}
