//! Makes random graphs, to test the compiler on programs nobody would think of.

use engine::rng::Rng;

use crate::graph::{Graph, Op, Size, Tensor, count};
use crate::graph_eval::Values;
use crate::scalar::{Binary, Fold, Unary};

/// Tensors never get larger than this, to keep tests fast.
const LARGEST: usize = 600;

/// A random graph and numbers to run it on. The same seed gives the same ones.
pub fn graph(seed: u64) -> (Graph, Values) {
    let mut rng = Rng::new(seed);
    let mut graph = Graph::new(1 + rng.below(5));
    let mut tensors = Vec::new();
    for _ in 0..1 + rng.below(3) {
        tensors.push(new_input(&mut graph, &mut rng));
    }
    for _ in 0..1 + rng.below(20) {
        // Prefer recent tensors, so that long chains form.
        let recent = tensors.len().min(4);
        let from = if rng.below(3) == 0 {
            tensors.len()
        } else {
            recent
        };
        let x = tensors[tensors.len() - 1 - rng.below(from)];
        if let Some(result) = random_op(&mut graph, &mut rng, &tensors, x) {
            tensors.push(result);
        }
    }

    graph.output("last", tensors[tensors.len() - 1]);
    for index in 0..rng.below(3) {
        let tensor = tensors[rng.below(tensors.len())];
        graph.output(&format!("extra{index}"), tensor);
    }

    let mut inputs = Values::new();
    for node in &graph.nodes {
        if let Op::Input(name) = &node.op {
            let entries = count(&node.shape, graph.capacity);
            let values = (0..entries).map(|_| random_number(&mut rng)).collect();
            inputs.insert(name.clone(), values);
        }
    }
    (graph, inputs)
}

/// How many rows the smallest table that `token_row` reads from has: the
/// highest token that is safe to use, plus one.
pub fn token_limit(graph: &Graph) -> usize {
    let tables = graph.nodes.iter().filter_map(|node| match node.op {
        Op::TokenRow(table) => Some(graph.shape(table)[0].at(1)),
        _ => None,
    });
    tables.min().unwrap_or(1)
}

fn new_input(graph: &mut Graph, rng: &mut Rng) -> Tensor {
    let shape: Vec<usize> = (0..rng.below(4)).map(|_| random_size(rng)).collect();
    let name = format!("input{}", graph.nodes.len());
    graph.input(&name, &shape)
}

fn random_size(rng: &mut Rng) -> usize {
    [1, 2, 3, 4, 6, 8][rng.below(6)]
}

/// Applies a random operation to `x`, or gives `None` if it does not fit.
fn random_op(graph: &mut Graph, rng: &mut Rng, tensors: &[Tensor], x: Tensor) -> Option<Tensor> {
    let shape = graph.shape(x).to_vec();
    let axes = shape.len();
    let axis = if axes > 0 { rng.below(axes) } else { 0 };
    let entries = count(&shape, graph.capacity);
    Some(match rng.below(14) {
        0 => {
            let op = [Unary::Negate, Unary::SquareRoot, Unary::Exp][rng.below(3)];
            graph.unary(op, x)
        }
        1..=4 => {
            let ops = [
                Binary::Add,
                Binary::Subtract,
                Binary::Multiply,
                Binary::Divide,
                Binary::Max,
            ];
            let same_shape = |t: &&Tensor| graph.shape(**t) == shape;
            let others: Vec<Tensor> = tensors.iter().filter(same_shape).copied().collect();
            let other = if rng.below(4) == 0 {
                graph.constant(random_number(rng), &shape)
            } else {
                others[rng.below(others.len())]
            };
            graph.binary(ops[rng.below(5)], x, other)
        }
        5 | 6 if axes > 0 => graph.fold([Fold::Sum, Fold::Max][rng.below(2)], x),
        7 | 8 => {
            let size = match rng.below(4) {
                0 => Size::Len,
                _ => Size::Fixed(random_size(rng)),
            };
            if entries * size.at(graph.capacity) > LARGEST {
                return None;
            }
            graph.expand(x, rng.below(axes + 1), size)
        }
        9 if axes > 1 => {
            let mut order: Vec<usize> = (0..axes).collect();
            for i in (1..axes).rev() {
                order.swap(i, rng.below(i + 1));
            }
            graph.permute(x, &order)
        }
        10 if axes > 0 => {
            let Size::Fixed(size) = shape[axis] else {
                return None;
            };
            let divisors: Vec<usize> = (1..=size).filter(|d| size.is_multiple_of(*d)).collect();
            graph.split(x, axis, divisors[rng.below(divisors.len())])
        }
        11 if axis + 1 < axes && !shape[axis..axis + 2].contains(&Size::Len) => {
            graph.merge(x, axis)
        }
        12 if axes > 0 => graph.flip(x, axis),
        13 if rng.below(2) == 0 => {
            if shape.contains(&Size::Len) || entries * graph.capacity > LARGEST {
                return None;
            }
            graph.remember(&format!("memory{}", graph.nodes.len()), x)
        }
        13 if axes > 0 && shape[0] != Size::Len => graph.token_row(x),
        _ => return None,
    })
}

/// Mostly ordinary numbers, and now and then one that causes trouble.
fn random_number(rng: &mut Rng) -> f32 {
    match rng.below(40) {
        0 => 0.0,
        1 => -0.0,
        2 => 1e30,
        3 => -1e-30,
        4 => 1e-42, // Too small to be stored with full precision.
        5 => f32::INFINITY,
        6 => f32::NAN,
        _ => (rng.next_f32() - 0.5) * 8.0,
    }
}
