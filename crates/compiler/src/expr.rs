//! The formulas inside a kernel.
//!
//! A formula is a web of nodes, each referring to earlier ones by number.
//! Identical nodes are stored once, so equal formulas have equal numbers and
//! nothing is computed twice.
//!
//! There are two sorts: whole-number formulas, which say *where* in memory to
//! look, and `f32` formulas, which say *what* to compute. Moving entries around
//! in the graph becomes arithmetic on the first sort, and [`Expr`] simplifies
//! it on the spot. That is why `split` and `merge` usually cost nothing.

use std::collections::HashMap;

use crate::graph::Size;
use crate::scalar::{Binary, Fold, Unary};

/// Refers to a node in an [`Expr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub(crate) usize);

/// Refers to a loop variable, which counts from 0 up to its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Axis(pub(crate) usize);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    // Whole numbers.
    Axis(Axis),
    /// The current token.
    Token,
    /// The number of tokens so far, including the current one.
    Len,
    /// `constant` plus each term times its factor. Every sum and product of
    /// whole numbers is kept in this one form, which makes simplifying easy.
    Linear {
        terms: Vec<(Id, i64)>,
        constant: i64,
    },
    /// Division by a fixed number, rounded down.
    Quotient(Id, i64),
    /// What that division leaves over.
    Remainder(Id, i64),

    // f32 numbers.
    /// A fixed number, as its bits, because f32 itself cannot be hashed.
    Number(u32),
    /// Entry `index` of one of the kernel's buffers.
    Load {
        buffer: usize,
        index: Id,
    },
    Unary(Unary, Id),
    Binary(Binary, Id, Id),
    /// Runs `value` for every position along `axis`, and combines the results.
    Fold {
        fold: Fold,
        axis: Axis,
        value: Id,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    nodes: Vec<Node>,
    ids: HashMap<Node, Id>,
    /// The size of every axis.
    pub axes: Vec<Size>,
    /// The largest value of Len.
    capacity: usize,
}

impl Expr {
    pub fn new(capacity: usize) -> Self {
        Self {
            nodes: Vec::new(),
            ids: HashMap::new(),
            axes: Vec::new(),
            capacity,
        }
    }

    pub fn node(&self, id: Id) -> &Node {
        &self.nodes[id.0]
    }

    /// Adds a node, or finds the identical one that is already there.
    pub fn push(&mut self, node: Node) -> Id {
        if let Some(id) = self.ids.get(&node) {
            return *id;
        }
        let id = Id(self.nodes.len());
        self.nodes.push(node.clone());
        self.ids.insert(node, id);
        id
    }

    pub fn new_axis(&mut self, size: Size) -> Axis {
        self.axes.push(size);
        Axis(self.axes.len() - 1)
    }

    pub fn number(&mut self, value: f32) -> Id {
        self.push(Node::Number(value.to_bits()))
    }

    pub fn whole(&mut self, value: i64) -> Id {
        self.linear(Vec::new(), value)
    }

    /// `x * factor + y`.
    pub fn multiply_add(&mut self, x: Id, factor: i64, y: Id) -> Id {
        let (x_terms, x_constant) = self.as_linear(x);
        let (mut terms, constant) = self.as_linear(y);
        terms.extend(x_terms.into_iter().map(|(id, f)| (id, f * factor)));
        self.linear(terms, constant + x_constant * factor)
    }

    /// Adds up `terms` and `constant`, in the simplest form it can find.
    pub fn linear(&mut self, terms: Vec<(Id, i64)>, constant: i64) -> Id {
        // Collect equal terms, in a fixed order.
        let mut collected: Vec<(Id, i64)> = Vec::new();
        for (id, factor) in terms {
            match collected.iter_mut().find(|(other, _)| *other == id) {
                Some((_, total)) => *total += factor,
                None => collected.push((id, factor)),
            }
        }
        collected.retain(|(_, factor)| *factor != 0);
        collected.sort_unstable();

        // Dividing and then putting the parts back together changes nothing:
        // (x / d) * d + x % d is x. This undoes a `merge` followed by a store
        // in the original layout.
        if let Some((quotient, remainder)) = self.find_split(&collected) {
            let factor = collected[remainder].1;
            let Node::Remainder(whole, _) = *self.node(collected[remainder].0) else {
                unreachable!("find_split returns a remainder");
            };
            let (whole_terms, whole_constant) = self.as_linear(whole);
            let mut index = 0;
            collected.retain(|_| {
                index += 1;
                index - 1 != quotient && index - 1 != remainder
            });
            collected.extend(whole_terms.into_iter().map(|(id, f)| (id, f * factor)));
            return self.linear(collected, constant + whole_constant * factor);
        }

        match collected[..] {
            [(only, 1)] if constant == 0 => only,
            _ => self.push(Node::Linear {
                terms: collected,
                constant,
            }),
        }
    }

    /// Finds a quotient and a remainder that belong together, by position.
    fn find_split(&self, terms: &[(Id, i64)]) -> Option<(usize, usize)> {
        terms.iter().enumerate().find_map(|(r, (id, factor))| {
            let Node::Remainder(whole, by) = *self.node(*id) else {
                return None;
            };
            let q = terms.iter().position(|(other, other_factor)| {
                *self.node(*other) == Node::Quotient(whole, by) && *other_factor == factor * by
            })?;
            Some((q, r))
        })
    }

    /// `x / by` rounded down, and what is left over. `x` is never negative.
    pub fn divide(&mut self, x: Id, by: i64) -> (Id, Id) {
        let (terms, constant) = self.as_linear(x);
        // Terms that `by` divides evenly can be taken out: (12*i + j) / 4 is
        // 3*i + j/4.
        let (even, rest): (Vec<_>, Vec<_>) = terms.into_iter().partition(|(_, f)| f % by == 0);
        let even: Vec<_> = even.into_iter().map(|(id, f)| (id, f / by)).collect();
        let rest = self.linear(rest, constant.rem_euclid(by));
        let (lowest, highest) = self.range(rest);

        if lowest < 0 {
            // Taking terms out is only right if the rest is not negative.
            let quotient = self.push(Node::Quotient(x, by));
            let remainder = self.push(Node::Remainder(x, by));
            return (quotient, remainder);
        }
        let mut quotient = even;
        let mut remainder = rest;
        if highest >= by {
            quotient.push((self.push(Node::Quotient(rest, by)), 1));
            remainder = self.push(Node::Remainder(rest, by));
        }
        let quotient = self.linear(quotient, constant.div_euclid(by));
        (quotient, remainder)
    }

    /// The lowest and highest value a whole-number formula can have.
    fn range(&self, id: Id) -> (i64, i64) {
        match self.node(id) {
            Node::Axis(axis) => (0, self.axes[axis.0].at(self.capacity) as i64 - 1),
            Node::Token => (0, i32::MAX as i64),
            Node::Len => (1, self.capacity as i64),
            Node::Quotient(x, by) => (0, self.range(*x).1 / by),
            Node::Remainder(_, by) => (0, by - 1),
            Node::Linear { terms, constant } => {
                let mut total = (*constant, *constant);
                for (id, factor) in terms {
                    let (low, high) = self.range(*id);
                    total.0 += (low * factor).min(high * factor);
                    total.1 += (low * factor).max(high * factor);
                }
                total
            }
            node => panic!("{node:?} is not a whole number"),
        }
    }

    /// Any whole-number formula as terms and a constant.
    fn as_linear(&self, id: Id) -> (Vec<(Id, i64)>, i64) {
        match self.node(id) {
            Node::Linear { terms, constant } => (terms.clone(), *constant),
            _ => (vec![(id, 1)], 0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axes<const N: usize>(expr: &mut Expr, sizes: [usize; N]) -> [Id; N] {
        sizes.map(|size| {
            let axis = expr.new_axis(Size::Fixed(size));
            expr.push(Node::Axis(axis))
        })
    }

    #[test]
    fn splitting_undoes_merging() {
        let mut expr = Expr::new(1);
        let [i, j] = axes(&mut expr, [5, 4]);
        let merged = expr.multiply_add(i, 4, j);
        assert_eq!(expr.divide(merged, 4), (i, j));
    }

    #[test]
    fn merging_undoes_splitting_even_twice() {
        let mut expr = Expr::new(1);
        let [i] = axes(&mut expr, [60]);
        let (rows, column) = expr.divide(i, 4);
        let (block, row) = expr.divide(rows, 3);
        let back = expr.multiply_add(block, 3, row);
        let back = expr.multiply_add(back, 4, column);
        assert_eq!(back, i);
    }

    #[test]
    fn division_notices_when_only_the_last_value_carries() {
        let mut expr = Expr::new(1);
        let [i] = axes(&mut expr, [4]);
        // (i + 1) / 4 is 0 for every i but the last.
        let one = expr.whole(1);
        let x = expr.multiply_add(i, 1, one);
        let (quotient, remainder) = expr.divide(x, 4);
        assert_eq!(*expr.node(quotient), Node::Quotient(x, 4));
        assert_eq!(*expr.node(remainder), Node::Remainder(x, 4));
    }

    #[test]
    fn division_keeps_what_it_cannot_simplify() {
        let mut expr = Expr::new(1);
        let [i, j] = axes(&mut expr, [5, 7]);
        // (8*i + j + 9) / 4 is 2*i + 2 + (j + 1) / 4.
        let nine = expr.whole(9);
        let x = expr.multiply_add(i, 8, j);
        let x = expr.multiply_add(x, 1, nine);
        let (quotient, remainder) = expr.divide(x, 4);
        let one = expr.whole(1);
        let rest = expr.multiply_add(j, 1, one);
        assert_eq!(*expr.node(remainder), Node::Remainder(rest, 4));
        let inner = expr.push(Node::Quotient(rest, 4));
        assert_eq!(quotient, expr.linear(vec![(i, 2), (inner, 1)], 2));
    }
}
