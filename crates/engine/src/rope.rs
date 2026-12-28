//! RoPE (rotary position embedding): how attention knows the word order.
//!
//! Attention compares vectors with a dot product, which cannot tell "dog bites
//! man" from "man bites dog". So before comparing, RoPE treats each vector as a
//! set of 2-D arrows and turns every arrow by an angle that grows with the
//! token's position. The dot product of two turned arrows depends on the
//! difference between their angles, and so on how far apart the tokens are.
//!
//! The arrows turn at different speeds, like the hands of a clock: fast ones
//! separate neighbours, slow ones separate distant tokens.

pub struct Rope {
    /// How far each arrow turns per position, in radians.
    speeds: Vec<f32>,
}

/// The turns for one position, ready to apply to any number of vectors.
pub struct Rotation {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl Rope {
    /// `theta` sets the range of speeds, from 1 down to almost 1/`theta`.
    pub fn new(head_dim: usize, theta: f32) -> Self {
        let speeds = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0 / theta.powf(i as f32 / head_dim as f32))
            .collect();
        Self { speeds }
    }

    pub fn at(&self, position: usize) -> Rotation {
        let angles = self.speeds.iter().map(|speed| position as f32 * speed);
        let (sin, cos) = angles.map(f32::sin_cos).unzip();
        Rotation { cos, sin }
    }
}

impl Rotation {
    /// Turns every arrow in `vector`. Arrow `i` has its x in the first half of
    /// the vector and its y at the same place in the second half.
    pub fn apply(&self, vector: &mut [f32]) {
        let (xs, ys) = vector.split_at_mut(self.cos.len());
        for (i, (x, y)) in xs.iter_mut().zip(ys).enumerate() {
            let (cos, sin) = (self.cos[i], self.sin[i]);
            (*x, *y) = (*x * cos - *y * sin, *x * sin + *y * cos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::dot;

    #[test]
    fn only_distance_matters() {
        let rope = Rope::new(4, 10_000.0);
        let score = |query_at: usize, key_at: usize| {
            let (mut query, mut key) = ([1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 1.5]);
            rope.at(query_at).apply(&mut query);
            rope.at(key_at).apply(&mut key);
            dot(&query, &key)
        };
        assert!((score(5, 2) - score(105, 102)).abs() < 1e-3);
        assert!((score(5, 2) - score(5, 3)).abs() > 0.1);
    }
}
