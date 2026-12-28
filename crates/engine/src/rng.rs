//! SplitMix64, a tiny random number generator. Good enough for picking words
//! and making test data, not for anything secret.

pub struct Rng(u64);

impl Rng {
    /// The same seed always gives the same numbers.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A random number from 0 up to, but not including, 1.
    pub fn next_f32(&mut self) -> f32 {
        // An f32 holds 24 bits exactly, so use the top 24.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A random whole number from 0 up to, but not including, `limit`.
    pub fn below(&mut self, limit: usize) -> usize {
        assert!(limit > 0);
        (self.next_u64() % limit as u64) as usize
    }
}
