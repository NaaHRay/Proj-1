//! Runs a graph directly, one tensor after another.
//!
//! This is the simplest possible reading of what a graph means, so it is the
//! judge when the compiled version disagrees.

use std::collections::HashMap;

use crate::graph::{Graph, Op, Shape, Tensor, count};

/// Tensors by name. Entries are stored row by row, without gaps.
pub type Values = HashMap<String, Vec<f32>>;

/// Runs one step and returns the outputs. `memory` holds what `remember` keeps
/// between steps; start with an empty one.
pub fn run(
    graph: &Graph,
    inputs: &Values,
    memory: &mut Values,
    token: usize,
    len: usize,
) -> Values {
    let mut done: Vec<Vec<f32>> = Vec::new();
    for node in &graph.nodes {
        let result = match &node.op {
            Op::Input(name) => inputs[name].clone(),
            Op::Constant(value) => vec![*value; count(&node.shape, len)],
            Op::Unary(op, x) => done[x.0].iter().map(|x| op.apply(*x)).collect(),
            Op::Binary(op, a, b) => {
                let pairs = done[a.0].iter().zip(&done[b.0]);
                pairs.map(|(a, b)| op.apply(*a, *b)).collect()
            }
            Op::Fold(fold, x) => {
                let row = graph.shape(*x).last().expect("an axis to fold").at(len);
                done[x.0]
                    .chunks_exact(row)
                    .map(|row| {
                        row.iter()
                            .fold(fold.start(), |a, b| fold.step().apply(a, *b))
                    })
                    .collect()
            }
            Op::TokenRow(table) => {
                let row = count(&node.shape, len);
                done[table.0][token * row..][..row].to_vec()
            }
            Op::Remember { name, row } => {
                let row = &done[row.0];
                let list = memory.entry(name.clone()).or_default();
                assert!(list.len() >= (len - 1) * row.len(), "a step was skipped");
                list.truncate((len - 1) * row.len());
                list.extend(row);
                list.clone()
            }
            Op::Expand(x, _)
            | Op::Permute(x, _)
            | Op::Split { from: x, .. }
            | Op::Merge(x, _)
            | Op::Flip(x, _) => move_entries(graph, &node.op, &node.shape, *x, &done[x.0], len),
        };
        assert_eq!(result.len(), count(&node.shape, len), "{:?}", node.op);
        done.push(result);
    }

    let outputs = graph.outputs.iter();
    outputs
        .map(|(name, tensor)| (name.clone(), done[tensor.0].clone()))
        .collect()
}

/// Fills in the result of an operation that only moves entries, by working out
/// where each one came from.
fn move_entries(
    graph: &Graph,
    op: &Op,
    shape: &Shape,
    from: Tensor,
    data: &[f32],
    len: usize,
) -> Vec<f32> {
    let sizes: Vec<usize> = shape.iter().map(|size| size.at(len)).collect();
    let from_sizes: Vec<usize> = graph.shape(from).iter().map(|s| s.at(len)).collect();
    let entries = count(shape, len);
    (0..entries)
        .map(|entry| {
            let mut at = position(entry, &sizes);
            match op {
                Op::Expand(_, axis) => {
                    at.remove(*axis);
                }
                Op::Permute(_, order) => {
                    let to = at.clone();
                    for (axis, from_axis) in order.iter().enumerate() {
                        at[*from_axis] = to[axis];
                    }
                }
                Op::Split { axis, inner, .. } => {
                    let within = at.remove(axis + 1);
                    at[*axis] = at[*axis] * inner + within;
                }
                Op::Merge(_, axis) => {
                    let inner = from_sizes[axis + 1];
                    at.insert(axis + 1, at[*axis] % inner);
                    at[*axis] /= inner;
                }
                Op::Flip(_, axis) => at[*axis] = from_sizes[*axis] - 1 - at[*axis],
                _ => unreachable!("not a movement"),
            }
            let index = at
                .iter()
                .zip(&from_sizes)
                .fold(0, |i, (a, size)| i * size + a);
            data[index]
        })
        .collect()
}

/// Turns "entry number 7" into "row 1, column 3".
fn position(mut entry: usize, sizes: &[usize]) -> Vec<usize> {
    let mut at = vec![0; sizes.len()];
    for (at, size) in at.iter_mut().zip(sizes).rev() {
        *at = entry % size;
        entry /= size;
    }
    at
}
