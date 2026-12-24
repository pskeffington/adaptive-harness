use sha2::{Digest, Sha256};

/// Cross-language deterministic SplitMix64 PRNG matching `python_ref/reference_math.py`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn from_domain(parts: &[&str]) -> Self {
        let joined = parts.join("\x1f");
        let digest = Sha256::digest(joined.as_bytes());
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&digest[..8]);
        Self::new(u64::from_be_bytes(buf))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform open interval (0, 1): `((u >> 11) + 0.5) / 2^53`.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        let u53 = self.next_u64() >> 11;
        ((u53 as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Deterministic single-draw Box-Muller standard normal matching Python reference.
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        r * theta.cos()
    }

    pub fn normal_vec(&mut self, dim: usize) -> Vec<f64> {
        (0..dim).map(|_| self.next_standard_normal()).collect()
    }
}
