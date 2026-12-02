//! Distribution-level guardrail metrics for language-model evaluation:
//! the SOL double-sliced distance and the representation-space MMD.
//!
//! * **SOL** (Kumbong... Kornhardt et al., *SOL: Measuring Gaps between
//!   Text Distributions by Double Sliced Wasserstein Metrics*,
//!   arXiv:2610.06513): each sequence is the empirical measure of its
//!   hidden states under a fixed (frozen) transformer, and text
//!   distributions — measures over those sequence-measures — are
//!   compared by the **double-sliced Wasserstein** distance of Piening
//!   & Beinert (arXiv:2509.22138, ICLR 2026). The two levels of slicing:
//!   1. a classical slice over the unit sphere: a direction `θ`
//!      projects every token state to `⟨h, θ⟩`, and each sequence's
//!      projected measure is identified with its **quantile function**
//!      (the 1-D Wasserstein isometry into `L²([0,1])`), discretized
//!      on a common grid so sequences of different lengths compare;
//!   2. a functional slice over the meta-measure: Gaussian-process
//!      functionals `g` on `[0,1]` push each sequence to the scalar
//!      `⟨g, q⟩_{L²}`, and the 1-D Wasserstein between the pushed
//!      scalar distributions is the absolute mean difference.
//!
//!   SOL(P, Q) is the expectation over `θ` and `g` — estimated by
//!   seeded Monte-Carlo (deterministic under Philox). SOL is a metric
//!   when the frozen extractor is injective (the paper's theorem).
//! * **Representation-space MMD** (Drobyshevskiy et al., *Representation-
//!   Space MMD for Diffusion Language Models*, arXiv:2610.06648): the
//!   maximum mean discrepancy between generated and reference token
//!   feature distributions in a frozen feature space — contextual
//!   features at individual token positions, multiple observations per
//!   sequence (the paper's estimator) — with a Gaussian RBF kernel and
//!   the median cross-pair squared-distance bandwidth heuristic.
//!
//! Estimator conventions (the paper PDFs/HTML were unavailable at
//! access time; the construction follows the fetched abstracts of both
//! papers, and every free choice below is a documented hyperparameter
//! of this implementation, not a claim about the papers): the quantile
//! grid levels `(j + 0.5)/grid`, the squared-exponential GP kernel with
//! `gp_lengthscale`, the uniform `1/grid` discretization of the `L²`
//! inner products, unnormalized GP functionals, and the biased MMD
//! estimator. Determinism: fixed iteration order, `f64` accumulation.

use crate::rng::Philox;
use crate::{ensure, Result};

/// Upper bound on the hidden dimension accepted by [`sol_distance`].
pub const SOL_MAX_DIM: usize = 4096;
/// Upper bound on the quantile grid size.
pub const SOL_MAX_GRID: usize = 1024;
/// Upper bound on the direction / GP sample counts.
pub const SOL_MAX_SAMPLES: usize = 256;
/// Upper bound on the sequences per side.
pub const SOL_MAX_SEQUENCES: usize = 4096;
/// Upper bound on the tokens per sequence.
pub const SOL_MAX_TOKENS: usize = 65536;
/// Upper bound on the feature count per side in [`mmd_rbf`].
pub const MMD_MAX_FEATURES: usize = 1 << 18;
/// Upper bound on the feature dimension in [`mmd_rbf`].
pub const MMD_MAX_DIM: usize = 4096;

/// Parameters of the SOL estimator (all seeded-deterministic).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolParams {
    /// Monte-Carlo directions `θ` on the unit sphere (level-1 slices).
    pub directions: usize,
    /// Monte-Carlo GP functionals `g` (level-2 slices, shared across
    /// directions — the estimator's `g` is independent of `θ`).
    pub gp_samples: usize,
    /// The common quantile grid size (each sequence embeds to this many
    /// values per direction).
    pub grid: usize,
    /// Squared-exponential GP lengthscale on `[0, 1]`.
    pub gp_lengthscale: f64,
}

impl Default for SolParams {
    fn default() -> Self {
        SolParams {
            directions: 16,
            gp_samples: 16,
            grid: 64,
            gp_lengthscale: 0.25,
        }
    }
}

impl SolParams {
    /// Validates the parameter ranges.
    ///
    /// # Errors
    /// [`crate::Error::OutOfRange`] / [`crate::Error::InvalidArgument`]
    /// on bad ranges.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.directions >= 1 && self.directions <= SOL_MAX_SAMPLES,
            OutOfRange,
            "SolParams: directions must be in [1, {SOL_MAX_SAMPLES}] (got {})",
            self.directions
        );
        ensure!(
            self.gp_samples >= 1 && self.gp_samples <= SOL_MAX_SAMPLES,
            OutOfRange,
            "SolParams: gp_samples must be in [1, {SOL_MAX_SAMPLES}] (got {})",
            self.gp_samples
        );
        ensure!(
            self.grid >= 1 && self.grid <= SOL_MAX_GRID,
            OutOfRange,
            "SolParams: grid must be in [1, {SOL_MAX_GRID}] (got {})",
            self.grid
        );
        ensure!(
            self.gp_lengthscale.is_finite() && self.gp_lengthscale > 0.0,
            InvalidArgument,
            "SolParams: gp_lengthscale must be finite and > 0"
        );
        Ok(())
    }
}

/// The empirical quantile function of one sequence's projected hidden
/// states, resampled on the common grid: `out[j]` is the interpolated
/// value at quantile level `(j + 0.5)/grid`. `projections` must already
/// be sorted ascending (one value per token).
pub fn quantile_grid(projections_sorted: &[f32], grid: usize, out: &mut Vec<f64>) {
    let n = projections_sorted.len();
    out.clear();
    out.reserve(grid);
    if n == 0 {
        out.resize(grid, 0.0);
        return;
    }
    for j in 0..grid {
        // Level in (0, 1); the empirical quantile interpolates between
        // the sorted values at the neighboring ranks.
        let level = (j as f64 + 0.5) / grid as f64;
        let pos = level * n as f64 - 0.5;
        let lo = pos.floor().clamp(0.0, (n - 1) as f64) as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - lo as f64;
        let a = projections_sorted[lo] as f64;
        let b = projections_sorted[hi] as f64;
        out.push(a + (b - a) * frac.clamp(0.0, 1.0));
    }
}

/// Samples `count` GP functionals discretized on the grid: a
/// squared-exponential kernel `K(t, t') = exp(-(t-t')²/(2ℓ²))` on the
/// `grid` quantile levels, Cholesky-factorized, driven by Philox
/// standard normals (deterministic order).
fn sample_gp_functionals(params: &SolParams, rng: &mut Philox, out: &mut Vec<Vec<f64>>) {
    let k = params.grid;
    let ell2 = 2.0 * params.gp_lengthscale * params.gp_lengthscale;
    // Kernel matrix + Cholesky (k x k; k <= SOL_MAX_GRID = 1024).
    // The SE kernel is near-singular at fine grids (neighboring
    // correlations -> 1), so the factorization carries the standard GP
    // ridge jitter on the diagonal (keeps the Cholesky stable without
    // changing the functional distribution meaningfully).
    const GP_JITTER: f64 = 1e-6;
    let mut cov = vec![0.0f64; k * k];
    for i in 0..k {
        let ti = i as f64 / k as f64;
        for j in 0..k {
            let tj = j as f64 / k as f64;
            let d = ti - tj;
            cov[i * k + j] = (-d * d / ell2).exp();
        }
        cov[i * k + i] += GP_JITTER;
    }
    let mut chol = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = cov[i * k + j];
            for l in 0..j {
                sum -= chol[i * k + l] * chol[j * k + l];
            }
            if i == j {
                chol[i * k + j] = sum.max(1e-12).sqrt();
            } else {
                chol[i * k + j] = sum / chol[j * k + j];
            }
        }
    }
    out.clear();
    out.reserve(params.gp_samples);
    for _ in 0..params.gp_samples {
        let mut z = vec![0.0f32; k];
        rng.fill_normal(&mut z);
        let mut g = vec![0.0f64; k];
        for i in 0..k {
            let mut acc = 0.0f64;
            for j in 0..=i {
                acc += chol[i * k + j] * z[j] as f64;
            }
            g[i] = acc;
        }
        out.push(g);
    }
}

/// Samples `count` unit directions in `dim` dimensions from Philox
/// standard normals (rejection-free normalization).
fn sample_directions(dim: usize, count: usize, rng: &mut Philox, out: &mut Vec<Vec<f64>>) {
    out.clear();
    out.reserve(count);
    for _ in 0..count {
        let mut z = vec![0.0f32; dim];
        rng.fill_normal(&mut z);
        let norm: f64 = z
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let theta: Vec<f64> = if norm > 0.0 {
            z.iter().map(|&v| v as f64 / norm).collect()
        } else {
            let mut t = vec![0.0f64; dim];
            t[0] = 1.0;
            t
        };
        out.push(theta);
    }
}

/// The SOL core over fixed slices — public for goldens: computes the
/// double-sliced estimate with the given directions `thetas` (each a
/// unit vector of the hidden dimension) and GP functionals `gs` (each a
/// grid-sized vector). The per-side per-direction means over sequences
/// are taken inside the functional inner product (an exact algebraic
/// commutation that collapses the estimator to two centroid vectors
/// per direction — the optimization this module is shaped around).
///
/// Each sequence is a slice of token hidden states (`[tokens][dim]`).
///
/// # Errors
/// [`crate::Error::DimensionMismatch`] / [`crate::Error::OutOfRange`]
/// on bad shapes.
pub fn sol_distance_with_functionals(
    a: &[&[Vec<f32>]],
    b: &[&[Vec<f32>]],
    params: &SolParams,
    thetas: &[Vec<f64>],
    gs: &[Vec<f64>],
) -> Result<f64> {
    params.validate()?;
    validate_sequences(a)?;
    validate_sequences(b)?;
    ensure!(
        !thetas.is_empty() && !gs.is_empty(),
        InvalidArgument,
        "SOL: at least one direction and one GP functional are required"
    );
    let dim = a
        .first()
        .and_then(|s| s.first())
        .map(|t| t.len())
        .unwrap_or(0);
    for (side, seqs) in [("a", a), ("b", b)] {
        for s in seqs {
            for t in s.iter() {
                ensure!(
                    t.len() == dim,
                    DimensionMismatch,
                    "SOL: side {side} has a token state of width {} (expected {dim})",
                    t.len()
                );
            }
        }
    }
    for (i, theta) in thetas.iter().enumerate() {
        ensure!(
            theta.len() == dim,
            DimensionMismatch,
            "SOL: direction {i} has width {} (expected the hidden dim {dim})",
            theta.len()
        );
    }
    for (i, g) in gs.iter().enumerate() {
        ensure!(
            g.len() == params.grid,
            DimensionMismatch,
            "SOL: GP functional {i} has width {} (expected the grid {})",
            g.len(),
            params.grid
        );
    }

    let grid = params.grid;
    let mut proj: Vec<f64> = Vec::new();
    let mut qa: Vec<f64> = Vec::new();
    let mut qb: Vec<f64> = Vec::new();
    let mut centroid_a = vec![0.0f64; grid];
    let mut centroid_b = vec![0.0f64; grid];
    let mut total = 0.0f64;
    let mut terms = 0u64;

    for theta in thetas {
        centroid_a.iter_mut().for_each(|v| *v = 0.0);
        centroid_b.iter_mut().for_each(|v| *v = 0.0);
        // Per-direction quantile embeddings -> centroids.
        for (side, seqs, centroid) in [(0, a, &mut centroid_a), (1, b, &mut centroid_b)] {
            for s in seqs {
                proj.clear();
                for t in s.iter() {
                    let mut p = 0.0f64;
                    for (h, &th) in t.iter().zip(theta.iter()) {
                        p += *h as f64 * th;
                    }
                    proj.push(p);
                }
                proj.sort_by(|x, y| x.partial_cmp(y).expect("finite projections"));
                let q = if side == 0 { &mut qa } else { &mut qb };
                quantile_grid_by(&proj, grid, q);
                for (c, &v) in centroid.iter_mut().zip(q.iter()) {
                    *c += v;
                }
            }
            let m = seqs.len().max(1) as f64;
            for c in centroid.iter_mut() {
                *c /= m;
            }
        }
        // GP functionals over the two centroids (level-2 slices).
        for g in gs {
            let mut ma = 0.0f64;
            let mut mb = 0.0f64;
            for j in 0..grid {
                ma += g[j] * centroid_a[j];
                mb += g[j] * centroid_b[j];
            }
            ma /= grid as f64;
            mb /= grid as f64;
            total += (ma - mb).abs();
            terms += 1;
        }
    }
    Ok(total / terms.max(1) as f64)
}

/// [`quantile_grid`] over `f64` projections (the sorting wrapper).
fn quantile_grid_by(projections_sorted: &[f64], grid: usize, out: &mut Vec<f64>) {
    let conv: Vec<f32> = projections_sorted.iter().map(|&v| v as f32).collect();
    quantile_grid(&conv, grid, out);
}

/// Validates one side of a SOL comparison.
fn validate_sequences(seqs: &[&[Vec<f32>]]) -> Result<()> {
    ensure!(
        !seqs.is_empty() && seqs.len() <= SOL_MAX_SEQUENCES,
        OutOfRange,
        "SOL: 1..={SOL_MAX_SEQUENCES} sequences per side (got {})",
        seqs.len()
    );
    for (i, s) in seqs.iter().enumerate() {
        ensure!(
            !s.is_empty() && s.len() <= SOL_MAX_TOKENS,
            OutOfRange,
            "SOL: sequence {i} has {} tokens (expected 1..={SOL_MAX_TOKENS})",
            s.len()
        );
        for (j, t) in s.iter().enumerate() {
            ensure!(
                !t.is_empty() && t.len() <= SOL_MAX_DIM,
                OutOfRange,
                "SOL: sequence {i} token {j} has width {} (expected 1..={SOL_MAX_DIM})",
                t.len()
            );
        }
    }
    Ok(())
}

/// The seeded SOL estimator: samples `params.directions` unit directions
/// and `params.gp_samples` GP functionals from `rng` (deterministic)
/// and evaluates [`sol_distance_with_functionals`].
///
/// # Errors
/// As [`sol_distance_with_functionals`].
pub fn sol_distance(
    a: &[&[Vec<f32>]],
    b: &[&[Vec<f32>]],
    params: &SolParams,
    rng: &mut Philox,
) -> Result<f64> {
    params.validate()?;
    validate_sequences(a)?;
    validate_sequences(b)?;
    let dim = a
        .first()
        .and_then(|s| s.first())
        .map(|t| t.len())
        .unwrap_or(0);
    let mut thetas = Vec::new();
    sample_directions(dim, params.directions, rng, &mut thetas);
    let mut gs = Vec::new();
    sample_gp_functionals(params, rng, &mut gs);
    sol_distance_with_functionals(a, b, params, &thetas, &gs)
}

/// The representation-space MMD (Drobyshevskiy et al., arXiv:2610.06648)
/// between two token-feature samples in a frozen feature space: the
/// biased maximum mean discrepancy estimator with a Gaussian RBF kernel
/// `k(x, y) = exp(-||x-y||² / b)` and the median squared-distance
/// bandwidth `b` over the cross pairs (deterministic: fixed order,
/// `f64` accumulation). Identical samples give exactly `0`.
///
/// Each side is a flat sample of contextual features
/// (`[observations][dim]`, the paper's multiple observations per
/// sequence pooled).
///
/// # Errors
/// [`crate::Error::OutOfRange`] / [`crate::Error::DimensionMismatch`]
/// on bad shapes; [`crate::Error::Numerical`] on non-finite features.
pub fn mmd_rbf(a: &[&[f32]], b: &[&[f32]]) -> Result<f64> {
    ensure!(
        !a.is_empty() && a.len() <= MMD_MAX_FEATURES,
        OutOfRange,
        "MMD: 1..={MMD_MAX_FEATURES} observations on side a (got {})",
        a.len()
    );
    ensure!(
        !b.is_empty() && b.len() <= MMD_MAX_FEATURES,
        OutOfRange,
        "MMD: 1..={MMD_MAX_FEATURES} observations on side b (got {})",
        b.len()
    );
    let dim = a[0].len();
    ensure!(
        (1..=MMD_MAX_DIM).contains(&dim),
        OutOfRange,
        "MMD: feature dim must be in [1, {MMD_MAX_DIM}] (got {dim})"
    );
    for (side, s) in [("a", a), ("b", b)] {
        for (i, t) in s.iter().enumerate() {
            ensure!(
                t.len() == dim,
                DimensionMismatch,
                "MMD: side {side} observation {i} has width {} (expected {dim})",
                t.len()
            );
            ensure!(
                t.iter().all(|v| v.is_finite()),
                Numerical,
                "MMD: side {side} observation {i} has non-finite features"
            );
        }
    }

    // Squared distances (cross pairs first for the bandwidth).
    let sq = |x: &[f32], y: &[f32]| -> f64 {
        let mut s = 0.0f64;
        for (p, q) in x.iter().zip(y.iter()) {
            let d = *p as f64 - *q as f64;
            s += d * d;
        }
        s
    };
    let mut cross: Vec<f64> = Vec::with_capacity(a.len() * b.len());
    for x in a {
        for y in b {
            cross.push(sq(x, y));
        }
    }
    let mut sorted = cross.clone();
    sorted.sort_by(|p, q| p.partial_cmp(q).expect("finite distances"));
    let bandwidth = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        // Even count: the mean of the two middle elements.
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    };
    if bandwidth <= 0.0 {
        // All cross pairs coincide: identical point clouds -> MMD 0
        // (every kernel value is 1 and cancels; guard the division).
        let _ = cross;
        return Ok(0.0);
    }
    let k = |d2: f64| -> f64 { (-d2 / bandwidth).exp() };

    let mut aa = 0.0f64;
    for x in a {
        for y in a {
            aa += k(sq(x, y));
        }
    }
    aa /= (a.len() * a.len()) as f64;
    let mut bb = 0.0f64;
    for x in b {
        for y in b {
            bb += k(sq(x, y));
        }
    }
    bb /= (b.len() * b.len()) as f64;
    let mut ab = 0.0f64;
    for d2 in cross {
        ab += k(d2);
    }
    ab /= (a.len() * b.len()) as f64;
    Ok(aa + bb - 2.0 * ab)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed golden, all slices fixed:
    /// `dim = 1`, `θ = [1]`, grid `k = 2`, `g = [1, 1]`;
    /// A = one sequence, tokens {0, 1}; B = one sequence, tokens {2, 3}.
    /// Quantiles of A at levels 0.25/0.75: [0.25, 0.75]; B: [2.25, 2.75].
    /// Centroids equal those. `⟨g, c⟩/k`: A -> 0.5, B -> 2.5.
    /// SOL = |0.5 - 2.5| = 2.0.
    #[test]
    fn sol_hand_computed_shift() {
        let params = SolParams {
            directions: 1,
            gp_samples: 1,
            grid: 2,
            gp_lengthscale: 0.25,
        };
        let a: Vec<Vec<f32>> = vec![vec![0.0], vec![1.0]];
        let b: Vec<Vec<f32>> = vec![vec![2.0], vec![3.0]];
        let thetas = vec![vec![1.0f64]];
        let gs = vec![vec![1.0f64, 1.0]];
        let d = sol_distance_with_functionals(&[&a], &[&b], &params, &thetas, &gs).unwrap();
        assert!((d - 2.0).abs() < 1e-12, "got {d}");
    }

    /// A mean-zero functional is blind to a pure constant shift (the
    /// quantile functions both translate by the same amount, and the
    /// odd functional integrates the shift to zero) — a structural
    /// property of the estimator, pinned exactly.
    #[test]
    fn sol_mean_zero_functional_ignores_constant_shift() {
        let params = SolParams {
            directions: 1,
            gp_samples: 1,
            grid: 2,
            gp_lengthscale: 0.25,
        };
        let a: Vec<Vec<f32>> = vec![vec![0.0], vec![1.0]];
        let b: Vec<Vec<f32>> = vec![vec![10.0], vec![11.0]];
        let thetas = vec![vec![1.0f64]];
        let gs = vec![vec![1.0f64, -1.0]];
        let d = sol_distance_with_functionals(&[&a], &[&b], &params, &thetas, &gs).unwrap();
        assert!(d.abs() < 1e-12, "got {d}");
    }

    #[test]
    fn sol_identical_samples_are_zero_and_symmetric() {
        let params = SolParams {
            directions: 4,
            gp_samples: 4,
            grid: 8,
            gp_lengthscale: 0.3,
        };
        let mut rng = Philox::new(0x501, 1);
        let mk = |seed: u64, n: usize, len: usize, dim: usize| -> Vec<Vec<Vec<f32>>> {
            let mut r = Philox::new(seed, 7);
            (0..n)
                .map(|_| {
                    let mut s = Vec::with_capacity(len);
                    for _ in 0..len {
                        let mut t = vec![0.0f32; dim];
                        r.fill_normal(&mut t);
                        s.push(t);
                    }
                    s
                })
                .collect()
        };
        let a = mk(1, 3, 5, 4);
        let b = mk(2, 3, 5, 4);
        let refs_a: Vec<&[Vec<f32>]> = a.iter().map(|s| s.as_slice()).collect();
        let refs_b: Vec<&[Vec<f32>]> = b.iter().map(|s| s.as_slice()).collect();

        // Identical samples: exactly zero for any slices.
        let d = sol_distance(&refs_a, &refs_a, &params, &mut rng).unwrap();
        assert!(d.abs() < 1e-12, "identical samples gave {d}");

        // Symmetric under argument swap (same seeded slices).
        let mut r1 = Philox::new(0xAB, 1);
        let mut r2 = Philox::new(0xAB, 1);
        let d1 = sol_distance(&refs_a, &refs_b, &params, &mut r1).unwrap();
        let d2 = sol_distance(&refs_b, &refs_a, &params, &mut r2).unwrap();
        assert!((d1 - d2).abs() < 1e-12, "asymmetric: {d1} vs {d2}");
        assert!(d1 > 0.0, "different samples should be apart, got {d1}");
    }

    #[test]
    fn sol_monotone_in_shift() {
        let params = SolParams {
            directions: 8,
            gp_samples: 4,
            grid: 16,
            gp_lengthscale: 0.25,
        };
        let base: Vec<Vec<f32>> = (0..4)
            .map(|i| vec![i as f32 * 0.25, (i % 2) as f32 - 0.5, 0.1 * i as f32])
            .collect();
        let mut shifted = base.clone();
        for t in shifted.iter_mut() {
            t[0] += 5.0;
        }
        let mut shifted_more = base.clone();
        for t in shifted_more.iter_mut() {
            t[0] += 20.0;
        }
        let rb: Vec<&[Vec<f32>]> = [base.as_slice()].to_vec();
        let rs: Vec<&[Vec<f32>]> = [shifted.as_slice()].to_vec();
        let rm: Vec<&[Vec<f32>]> = [shifted_more.as_slice()].to_vec();
        let mut rng = Philox::new(0x531, 1);
        let d_small = sol_distance(&rb, &rs, &params, &mut rng).unwrap();
        let mut rng2 = Philox::new(0x531, 1);
        let d_big = sol_distance(&rb, &rm, &params, &mut rng2).unwrap();
        assert!(
            d_big > d_small,
            "SOL must grow with the shift (small {d_small}, big {d_big})"
        );
    }

    #[test]
    fn sol_rejects_bad_shapes() {
        let params = SolParams::default();
        let a: Vec<Vec<f32>> = vec![vec![0.0, 1.0], vec![1.0, 2.0]];
        let b_bad: Vec<Vec<f32>> = vec![vec![0.0, 1.0, 2.0]];
        let thetas = vec![vec![1.0f64, 0.0]];
        let gs = vec![vec![0.5f64; params.grid]];
        assert!(sol_distance_with_functionals(&[&a], &[&b_bad], &params, &thetas, &gs).is_err());
        // Wrong direction width.
        let thetas_bad = vec![vec![1.0f64]];
        assert!(sol_distance_with_functionals(&[&a], &[&a], &params, &thetas_bad, &gs).is_err());
        // Wrong GP width.
        let gs_bad = vec![vec![0.5f64; params.grid + 1]];
        assert!(sol_distance_with_functionals(&[&a], &[&a], &params, &thetas, &gs_bad).is_err());
        // Empty side.
        assert!(sol_distance_with_functionals(&[], &[&a], &params, &thetas, &gs).is_err());
    }

    /// Hand-computed MMD: `a = {[0], [1]}`, `b = {[3], [4]}` in dim 1.
    /// Cross squared distances: (0,3)=9, (0,4)=16, (1,3)=4, (1,4)=9 ->
    /// sorted [4, 9, 9, 16], median (even count, mean of middles) = 9.
    /// Kernels: aa/bb pairs: 0, 1, 1, 0; cross: e^{-1}, e^{-16/9},
    /// e^{-4/9}, e^{-1}. aa = (2 + 2e^{-1/9})/4, bb = aa, ab =
    /// (2e^{-1} + e^{-16/9} + e^{-4/9})/4.
    #[test]
    fn mmd_hand_computed() {
        let a: Vec<Vec<f32>> = vec![vec![0.0], vec![1.0]];
        let b: Vec<Vec<f32>> = vec![vec![3.0], vec![4.0]];
        let ra: Vec<&[f32]> = a.iter().map(|s| s.as_slice()).collect();
        let rb: Vec<&[f32]> = b.iter().map(|s| s.as_slice()).collect();
        let got = mmd_rbf(&ra, &rb).unwrap();
        let k = |d2: f64| (-d2 / 9.0).exp();
        let aa = (k(0.0) + k(1.0) + k(1.0) + k(0.0)) / 4.0;
        let bb = aa;
        let ab = (k(9.0) + k(16.0) + k(4.0) + k(9.0)) / 4.0;
        let want = aa + bb - 2.0 * ab;
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        assert!(got > 0.0);
    }

    #[test]
    fn mmd_identical_is_zero_and_symmetric() {
        let mk = |seed: u64| -> Vec<Vec<f32>> {
            let mut r = Philox::new(seed, 3);
            (0..6).map(|_| vec![r.normal_f32(); 3]).collect()
        };
        let a = mk(5);
        let b = mk(6);
        let ra: Vec<&[f32]> = a.iter().map(|s| s.as_slice()).collect();
        let rb: Vec<&[f32]> = b.iter().map(|s| s.as_slice()).collect();
        assert!(mmd_rbf(&ra, &ra).unwrap().abs() < 1e-12);
        assert!(mmd_rbf(&rb, &rb).unwrap().abs() < 1e-12);
        let d1 = mmd_rbf(&ra, &rb).unwrap();
        let d2 = mmd_rbf(&rb, &ra).unwrap();
        assert!((d1 - d2).abs() < 1e-12);
        assert!(d1 > 0.0);
    }

    #[test]
    fn mmd_coincident_clouds_short_circuit_to_zero() {
        let a: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![1.0, 2.0]];
        let ra: Vec<&[f32]> = a.iter().map(|s| s.as_slice()).collect();
        assert!(mmd_rbf(&ra, &ra).unwrap().abs() < 1e-12);
    }

    #[test]
    fn mmd_rejects_bad_shapes() {
        let a: Vec<Vec<f32>> = vec![vec![0.0, 1.0]];
        let bad_dim: Vec<Vec<f32>> = vec![vec![0.0]];
        let ra: Vec<&[f32]> = a.iter().map(|s| s.as_slice()).collect();
        let rb: Vec<&[f32]> = bad_dim.iter().map(|s| s.as_slice()).collect();
        assert!(mmd_rbf(&ra, &rb).is_err());
        assert!(mmd_rbf(&[], &ra).is_err());
    }

    #[test]
    fn quantile_grid_interpolates() {
        // Sorted [0, 1, 2, 3]; grid 4 -> levels 0.125, 0.375, 0.625,
        // 0.875 -> pos = level*4 - 0.5 = 0, 1, 2, 3 -> exact values.
        let mut out = Vec::new();
        quantile_grid(&[0.0, 1.0, 2.0, 3.0], 4, &mut out);
        assert_eq!(out, vec![0.0, 1.0, 2.0, 3.0]);
        // Grid 2 -> levels 0.25, 0.75 -> pos 0.5, 2.5 -> 0.5, 2.5.
        quantile_grid(&[0.0, 1.0, 2.0, 3.0], 2, &mut out);
        assert_eq!(out, vec![0.5, 2.5]);
        // Single token: constant quantile function.
        quantile_grid(&[7.0], 3, &mut out);
        assert_eq!(out, vec![7.0, 7.0, 7.0]);
    }

    #[test]
    fn params_validation() {
        assert!(SolParams::default().validate().is_ok());
        assert!(SolParams {
            directions: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(SolParams {
            grid: SOL_MAX_GRID + 1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(SolParams {
            gp_lengthscale: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
    }
}
