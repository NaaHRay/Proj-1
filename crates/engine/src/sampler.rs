//! Picks the next token from the model's scores.

use crate::ops::softmax;

pub struct Sampler {
    /// 0 always takes the best token. Higher values take more risks.
    pub temperature: f32,
    /// Only consider this many of the best tokens.
    pub top_k: usize,
    /// Then only the best ones whose probabilities add up to this much.
    pub top_p: f32,
    rng: Rng,
}

impl Sampler {
    /// The same `seed` makes the same choices.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            rng: Rng(seed),
        }
    }

    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            return best(logits);
        }

        // The `top_k` best tokens, best first.
        let mut tokens: Vec<u32> = (0..logits.len() as u32).collect();
        let by_score = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        let keep = self.top_k.clamp(1, tokens.len());
        tokens.select_nth_unstable_by(keep - 1, by_score);
        tokens.truncate(keep);
        tokens.sort_unstable_by(by_score);

        // Dividing by a small temperature stretches the gaps between scores,
        // which makes the favourites win more often.
        let mut shares: Vec<f32> = tokens
            .iter()
            .map(|token| logits[*token as usize] / self.temperature)
            .collect();
        softmax(&mut shares);

        // Keep tokens until they add up to top_p, including the one that gets there.
        let mut total = 0.0;
        let mut kept = 0;
        while kept < shares.len() && (kept == 0 || total < self.top_p) {
            total += shares[kept];
            kept += 1;
        }

        // Lay the shares end to end and see where a random point lands.
        let mut point = self.rng.next() * total;
        for (token, share) in tokens.iter().zip(&shares[..kept]) {
            point -= share;
            if point < 0.0 {
                return *token;
            }
        }
        tokens[kept - 1] // Only reached through rounding.
    }
}

/// The highest-scoring token; the first one if several tie.
pub fn best(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (token, score) in logits.iter().enumerate() {
        if *score > logits[best] {
            best = token;
        }
    }
    best as u32
}

/// SplitMix64, a tiny random number generator. Good enough for picking words,
/// not for anything secret.
struct Rng(u64);

impl Rng {
    /// A random number from 0 up to, but not including, 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // An f32 holds 24 bits exactly, so use the top 24.
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often each of three tokens is picked, out of 10,000.
    fn counts(mut sampler: Sampler) -> [u32; 3] {
        // Probabilities 0.6, 0.3 and 0.1.
        let logits = [0.3f32.ln(), 0.6f32.ln(), 0.1f32.ln()];
        let mut counts = [0; 3];
        for _ in 0..10_000 {
            counts[sampler.pick(&logits) as usize] += 1;
        }
        counts
    }

    #[test]
    fn follows_the_probabilities() {
        let [a, b, c] = counts(Sampler::new(1.0, 3, 1.0, 1));
        assert!(a.abs_diff(3000) < 200 && b.abs_diff(6000) < 200 && c.abs_diff(1000) < 200);
    }

    #[test]
    fn limits_exclude_unlikely_tokens() {
        assert_eq!(counts(Sampler::new(0.0, 3, 1.0, 1)), [0, 10_000, 0]);
        assert_eq!(counts(Sampler::new(1.0, 1, 1.0, 1)), [0, 10_000, 0]);
        assert_eq!(counts(Sampler::new(1.0, 3, 0.5, 1)), [0, 10_000, 0]);
        let [a, _, c] = counts(Sampler::new(1.0, 3, 0.8, 1));
        assert!(a > 0 && c == 0);
    }
}
