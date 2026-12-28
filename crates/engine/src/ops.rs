//! The handful of maths operations a Qwen3 model is made of.

use rayon::prelude::*;

/// A table of numbers, stored one row after another.
pub struct Matrix {
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn row(&self, index: usize) -> &[f32] {
        &self.data[index * self.cols..][..self.cols]
    }

    /// Matrix × vector: entry `i` of the result is row `i` · `x`.
    ///
    /// Nearly all the running time is spent here. The rows are independent, so
    /// they are shared out between the CPU's cores.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.data
            .par_chunks_exact(self.cols)
            .with_min_len(64) // Below this, handing out work costs more than it saves.
            .map(|row| dot(row, x))
            .collect()
    }
}

/// Dot product: multiply matching entries and add everything up.
///
/// It keeps 16 running sums instead of one. Floating-point addition gives
/// slightly different answers in a different order, so the compiler may not
/// reorder a single sum; 16 separate ones it can compute side by side.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let (a_blocks, a_rest) = a.as_chunks::<16>();
    let (b_blocks, b_rest) = b.as_chunks::<16>();

    let mut sums = [0.0; 16];
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// `target += source`, entry by entry.
pub fn add(target: &mut [f32], source: &[f32]) {
    add_scaled(target, source, 1.0);
}

/// `target += source * scale`, entry by entry.
pub fn add_scaled(target: &mut [f32], source: &[f32], scale: f32) {
    assert_eq!(target.len(), source.len());
    for (t, s) in target.iter_mut().zip(source) {
        *t += s * scale;
    }
}

/// RMSNorm: rescales `x` so its typical entry has size 1, then multiplies each
/// entry by a learned weight. It stops numbers growing from layer to layer.
///
/// RMS is "root mean square": square everything, average, take the root.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    let mean_square = dot(x, x) / x.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    x.iter().zip(weight).map(|(x, w)| x * scale * w).collect()
}

/// Softmax: turns scores into positive shares that add up to 1. A score that
/// is 1 higher gets a share about 2.7 times bigger.
pub fn softmax(scores: &mut [f32]) {
    // Subtracting the largest score cancels out in the division below. It is
    // there because e^89 is already too big for an f32.
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        total += *score;
    }
    for score in scores.iter_mut() {
        *score /= total;
    }
}

/// SiLU: a smooth switch. Large inputs pass through, very negative ones
/// become 0. Without a bend like this, stacked layers would collapse into one.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_covers_blocks_and_remainder() {
        for len in [0, 1, 15, 16, 17, 100] {
            let x: Vec<f32> = (0..len).map(|i| i as f32).collect();
            let expected: usize = (0..len).map(|i| i * i).sum();
            assert_eq!(dot(&x, &x), expected as f32, "length {len}");
        }
    }

    #[test]
    fn matrix_times_vector() {
        let matrix = Matrix {
            cols: 3,
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };
        assert_eq!(matrix.mul(&[1.0, 0.0, -1.0]), [-2.0, -2.0]);
        assert_eq!(matrix.row(1), [4.0, 5.0, 6.0]);
    }

    #[test]
    fn softmax_survives_huge_scores() {
        let mut scores = [1000.0, 1000.0, -1000.0];
        softmax(&mut scores);
        assert_eq!(scores, [0.5, 0.5, 0.0]);
    }
}
