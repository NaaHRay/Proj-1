//! The operations on single numbers. All three languages share them.
//!
//! Each one is defined exactly, to the last bit, and is something the GPU can
//! do exactly too. That is what makes it possible to demand identical results
//! from the CPU and the GPU, instead of "close enough".

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Negate,
    SquareRoot,
    /// e to the power of x.
    Exp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Max,
}

/// Ways to combine a row of numbers into one, from first to last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fold {
    Sum,
    Max,
}

impl Unary {
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Unary::Negate => -x,
            Unary::SquareRoot => x.sqrt(),
            Unary::Exp => exp(x),
        }
    }
}

impl Binary {
    pub fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Binary::Add => a + b,
            Binary::Subtract => a - b,
            Binary::Multiply => a * b,
            Binary::Divide => a / b,
            Binary::Max => max(a, b),
        }
    }
}

impl Fold {
    /// The result for an empty row, which every fold starts from.
    pub fn start(self) -> f32 {
        match self {
            Fold::Sum => 0.0,
            Fold::Max => f32::NEG_INFINITY,
        }
    }

    /// How the next number is taken in.
    pub fn step(self) -> Binary {
        match self {
            Fold::Sum => Binary::Add,
            Fold::Max => Binary::Max,
        }
    }
}

/// The GPU's `max.f32`: ignores a NaN if the other number is not one, and
/// counts +0 as larger than -0. Rust's own `max` leaves the zeros open.
fn max(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        if a.is_sign_negative() { b } else { a }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Beyond these, e^x is infinity or zero anyway.
pub const EXP_HIGHEST: f32 = 89.0;
pub const EXP_LOWEST: f32 = -104.0;
/// 1 / ln 2.
pub const EXP_INVERSE_LN2: f32 = std::f32::consts::LOG2_E;
/// ln 2 in two parts, because one f32 cannot hold enough digits of it. The
/// first part has so few digits that multiplying it by a small whole number is
/// exact.
pub const EXP_LN2_HIGH: f32 = 0.693_359_4;
pub const EXP_LN2_LOW: f32 = -2.121_944_4e-4;
/// 1/7!, 1/6!, ... 1/1!, 1/0!.
pub const EXP_SERIES: [f32; 8] = [
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    1.0 / 2.0,
    1.0,
    1.0,
];

/// e to the power of `x`, built from operations that are exact on every chip.
///
/// The GPU has its own `ex2` instruction, but its last few bits are whatever
/// NVIDIA made them, so the CPU could never check them. `lower.rs` writes out
/// these same steps as GPU instructions.
///
/// The trick is to write x as n·ln 2 + r, with n a whole number. Then
/// e^x = 2^n · e^r, where r is so small that a short series is enough, and
/// multiplying by 2^n only changes the number's exponent bits.
pub fn exp(x: f32) -> f32 {
    // Written so that NaN, for which every comparison is false, stays NaN.
    let x = if x > EXP_HIGHEST { EXP_HIGHEST } else { x };
    let x = if x < EXP_LOWEST { EXP_LOWEST } else { x };

    let n = (x * EXP_INVERSE_LN2).round_ties_even() as i32;
    let r = (n as f32).mul_add(-EXP_LN2_HIGH, x);
    let r = (n as f32).mul_add(-EXP_LN2_LOW, r);

    // 1 + r + r²/2! + r³/3! + ..., from the last term inwards.
    let mut sum = EXP_SERIES[0];
    for term in &EXP_SERIES[1..] {
        sum = sum.mul_add(r, *term);
    }

    // 2^n itself may be too large or too small for an f32 when the final result
    // is not, so multiply by it in two halves.
    let half = n >> 1;
    sum * power_of_two(half) * power_of_two(n - half)
}

/// 2^n, by writing n straight into the exponent bits of an f32.
fn power_of_two(n: i32) -> f32 {
    f32::from_bits(((n + 127) << 23) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate() {
        for i in -8700..8870 {
            let x = i as f32 / 100.0;
            let correct = (x as f64).exp();
            let error = (exp(x) as f64 - correct).abs() / correct;
            assert!(error < 1.5e-7, "exp({x}) is off by {error:e}");
        }
    }

    #[test]
    fn exp_handles_extremes() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp(1e30), f32::INFINITY);
        assert!(exp(f32::NAN).is_nan());
        // Too small for a normal f32, but not zero yet.
        assert!(exp(-100.0) > 0.0);
    }
}
