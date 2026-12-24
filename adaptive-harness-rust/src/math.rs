use crate::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEFAULT_CHOLESKY_JITTER: f64 = 1e-12;

#[derive(Debug, Error, PartialEq)]
pub enum MathError {
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("invalid discount factor {0}; expected (0.0, 1.0]")]
    InvalidDiscount(f64),
    #[error("non-finite floating point input encountered")]
    NonFiniteInput,
}

pub fn cholesky_spd(a: &[f64], n: usize, jitter: f64) -> Result<Vec<f64>, MathError> {
    if a.len() != n * n {
        return Err(MathError::DimensionMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(MathError::NonFiniteInput);
    }
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0f64;
            for k in 0..j {
                sum += l[i * n + k] * l[j * n + k];
            }
            let sym_ij = 0.5 * (a[i * n + j] + a[j * n + i]);
            if i == j {
                let mut diag = sym_ij - sum;
                if diag <= jitter {
                    diag = jitter;
                }
                l[i * n + j] = diag.sqrt();
            } else {
                l[i * n + j] = (sym_ij - sum) / l[j * n + j];
            }
        }
    }
    Ok(l)
}

pub fn solve_cholesky(l: &[f64], rhs: &[f64], n: usize) -> Result<Vec<f64>, MathError> {
    if l.len() != n * n || rhs.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: n,
            actual: rhs.len(),
        });
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = 0.0f64;
        for k in 0..i {
            sum += l[i * n + k] * y[k];
        }
        y[i] = (rhs[i] - sum) / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = 0.0f64;
        for k in (i + 1)..n {
            sum += l[k * n + i] * x[k];
        }
        x[i] = (y[i] - sum) / l[i * n + i];
    }
    Ok(x)
}

pub fn solve_upper_from_lower(l: &[f64], z: &[f64], n: usize) -> Result<Vec<f64>, MathError> {
    if l.len() != n * n || z.len() != n {
        return Err(MathError::DimensionMismatch {
            expected: n,
            actual: z.len(),
        });
    }
    let mut v = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = 0.0f64;
        for k in (i + 1)..n {
            sum += l[k * n + i] * v[k];
        }
        v[i] = (z[i] - sum) / l[i * n + i];
    }
    Ok(v)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearPosterior {
    pub dim: usize,
    pub prior_lambda: f64,
    pub prior_mean_bias: f64,
    pub obs_precision: f64,
    pub n_eff: f64,
    pub precision: Vec<f64>,
    pub rhs: Vec<f64>,
}

impl LinearPosterior {
    pub fn new(dim: usize, prior_lambda: f64, prior_mean_bias: f64, obs_precision: f64) -> Self {
        let mut precision = vec![0.0f64; dim * dim];
        for i in 0..dim {
            precision[i * dim + i] = prior_lambda;
        }
        let mut rhs = vec![0.0f64; dim];
        if dim > 0 {
            rhs[0] = prior_lambda * prior_mean_bias;
        }
        Self {
            dim,
            prior_lambda,
            prior_mean_bias,
            obs_precision,
            n_eff: 0.0,
            precision,
            rhs,
        }
    }

    pub fn transition_observation(
        &mut self,
        x: &[f64],
        w_old: f64,
        y_old: f64,
        w_new: f64,
        y_new: f64,
    ) -> Result<(), MathError> {
        if x.len() != self.dim {
            return Err(MathError::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite())
            || ![w_old, y_old, w_new, y_new].iter().all(|v| v.is_finite())
        {
            return Err(MathError::NonFiniteInput);
        }
        let dw = w_new - w_old;
        let dyw = w_new * y_new - w_old * y_old;
        if dw.abs() > 0.0 {
            let scale = self.obs_precision * dw;
            for i in 0..self.dim {
                let xi = x[i];
                for j in 0..self.dim {
                    self.precision[i * self.dim + j] += scale * xi * x[j];
                }
            }
            self.n_eff = (self.n_eff + dw).max(0.0);
        }
        if dyw.abs() > 0.0 {
            let rscale = self.obs_precision * dyw;
            for i in 0..self.dim {
                self.rhs[i] += rscale * x[i];
            }
        }
        Ok(())
    }

    pub fn apply_discount(&mut self, gamma: f64) -> Result<(), MathError> {
        if !gamma.is_finite() || gamma <= 0.0 || gamma > 1.0 {
            return Err(MathError::InvalidDiscount(gamma));
        }
        for i in 0..self.dim {
            for j in 0..self.dim {
                let p0 = if i == j { self.prior_lambda } else { 0.0 };
                let idx = i * self.dim + j;
                self.precision[idx] = p0 + gamma * (self.precision[idx] - p0);
            }
            let b0 = if i == 0 {
                self.prior_lambda * self.prior_mean_bias
            } else {
                0.0
            };
            self.rhs[i] = b0 + gamma * (self.rhs[i] - b0);
        }
        self.n_eff *= gamma;
        Ok(())
    }

    pub fn cholesky_factor(&self) -> Result<Vec<f64>, MathError> {
        cholesky_spd(&self.precision, self.dim, DEFAULT_CHOLESKY_JITTER)
    }

    pub fn mean(&self) -> Result<Vec<f64>, MathError> {
        let l = self.cholesky_factor()?;
        solve_cholesky(&l, &self.rhs, self.dim)
    }

    pub fn predictive_mean_and_std(&self, x: &[f64]) -> Result<(f64, f64), MathError> {
        if x.len() != self.dim {
            return Err(MathError::DimensionMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }
        let l = self.cholesky_factor()?;
        let mu = solve_cholesky(&l, &self.rhs, self.dim)?;
        let mean_pred: f64 = mu.iter().zip(x.iter()).map(|(m, xi)| m * xi).sum();

        let mut u = vec![0.0f64; self.dim];
        for i in 0..self.dim {
            let mut sum = 0.0f64;
            for k in 0..i {
                sum += l[i * self.dim + k] * u[k];
            }
            u[i] = (x[i] - sum) / l[i * self.dim + i];
        }
        let var: f64 = u.iter().map(|v| v * v).sum();
        Ok((mean_pred, var.max(0.0).sqrt()))
    }

    pub fn sample_theta(&self, rng: &mut SplitMix64) -> Result<Vec<f64>, MathError> {
        let l = self.cholesky_factor()?;
        let mu = solve_cholesky(&l, &self.rhs, self.dim)?;
        let z = rng.normal_vec(self.dim);
        let delta = solve_upper_from_lower(&l, &z, self.dim)?;
        Ok(mu.into_iter().zip(delta).map(|(m, d)| m + d).collect())
    }
}
