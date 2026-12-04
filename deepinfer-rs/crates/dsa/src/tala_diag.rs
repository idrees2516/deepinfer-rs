//! The TALA pretraining diagnostics (arXiv:2611.39694 §3.1) and the
//! §3.3 attention identities.
//!
//! **Memory-reuse diagnostic** — the instrument that *discovered* TALA:
//! a looped Transformer trained with per-(layer, head, reader)
//! learnable mixtures over the causally available KV banks
//! (recursion `r` may read only banks `s <= r`), under a
//! differentiable storage penalty. The paper's finding: under storage
//! pressure (`λ = 0.04`) the effective bank count drops 3.412 → 2.512
//! with the first-recursion bank absorbing most reads while
//! intermediate banks stay useful — the motivation for the shared
//! base + compact stage split. This module is the complete forward
//! machinery (mixture weights, scale-adjusted usage, soft-union
//! retention, the storage penalty); the gradient descent that moves
//! the logits lives in a trainer.
//!
//! **Attention identities** (§3.3 / A.1) — the exact algebra the
//! additive base + stage parameterization implies, exposed as pure
//! functions and pinned by tests:
//!
//! * stage keys are a query-dependent exponential reweighting of the
//!   base retrieval distribution (Eq. 16):
//!   `p_F(j) = p_B(j)·exp(δ_j) / E_{p_B}[exp(δ)]`;
//! * the output difference decomposes into retrieval refinement plus
//!   content refinement (Eq. 17):
//!   `O_F − O_B = (A_F − A_B)·V_B + A_F·ΔV`;
//! * the unmasked stage-key score matrix has rank `<= d_S` (Eq. 23).

use deepinfer_core::{ensure, Error, Result};

use crate::tala::TalaConfig;

/// Lower bound on magnitudes/epsilons (numerical guards).
const EPS: f32 = 1e-8;

/// Upper bound on recursions the diagnostic machinery accepts (DoS
/// guard; the paper's operating point is 4).
pub const MAX_DIAG_RECURSIONS: usize = 64;

/// Upper bound on heads.
pub const MAX_DIAG_HEADS: usize = 256;

/// The learnable cross-recursion mixture weights of one (layer, head)
/// pair (paper §3.1 "Learning cross-recursion memory reuse", Eq. 4–5):
/// per reader `r`, per causally available writer `s <= r`, separate
/// logits for the key and value mixtures, softmax-normalized over the
/// available banks (temperature `τ = 1`, zero-initialized logits —
/// uniform weights). The weights are shared across token positions.
#[derive(Debug, Clone, PartialEq)]
pub struct BankMixture {
    recursions: usize,
    /// `logits_k[r * R + s]` — the key-mixture logits, `s <= r`.
    logits_k: Vec<f32>,
    /// `logits_v[r * R + s]` — the value-mixture logits.
    logits_v: Vec<f32>,
}

impl BankMixture {
    /// Zero-initialized logits (uniform mixtures) for `R` recursions.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `recursions` is outside
    /// `[1, MAX_DIAG_RECURSIONS]`.
    pub fn new(recursions: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_DIAG_RECURSIONS).contains(&recursions),
            OutOfRange,
            "bank mixture recursions must be in [1, {MAX_DIAG_RECURSIONS}] (got {recursions})"
        );
        Ok(BankMixture {
            recursions,
            logits_k: vec![0.0; recursions * recursions],
            logits_v: vec![0.0; recursions * recursions],
        })
    }

    /// The recursion count `R`.
    pub fn recursions(&self) -> usize {
        self.recursions
    }

    /// A mutable handle on one mixture logit — the trainer's gradient
    /// step lands here. `(x, reader, writer)` with
    /// `x in {"k", "v"}`, `writer <= reader`.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on a bad index or an illegal
    /// (non-causal) `(reader, writer)` pair.
    pub fn logit_mut(&mut self, x: char, reader: usize, writer: usize) -> Result<&mut f32> {
        ensure!(
            reader < self.recursions && writer <= reader,
            OutOfRange,
            "bank mixture index (reader {reader}, writer {writer}) out of the causal \
             range (reader < {}, writer <= reader)",
            self.recursions
        );
        let buf = match x {
            'k' => &mut self.logits_k,
            'v' => &mut self.logits_v,
            other => {
                return Err(Error::invalid(format!(
                    "bank mixture side must be 'k' or 'v' (got {other:?})"
                )))
            }
        };
        Ok(&mut buf[reader * self.recursions + writer])
    }

    /// The softmax mixture weights of reader `r` over its causally
    /// available banks (Eq. 5): `α_{r,s} = exp(θ_{r,s}) /
    /// Σ_{t<=r} exp(θ_{r,t})`, returned as `[R]` (entries `s > r` are
    /// zero — banks not yet written are unreadable).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on a bad reader index.
    pub fn alpha(&self, x: char, reader: usize) -> Result<Vec<f32>> {
        ensure!(reader < self.recursions, OutOfRange,
            "bank mixture reader {reader} beyond recursions {}", self.recursions);
        let buf = match x {
            'k' => &self.logits_k,
            'v' => &self.logits_v,
            other => {
                return Err(Error::invalid(format!(
                    "bank mixture side must be 'k' or 'v' (got {other:?})"
                )))
            }
        };
        let mut out = vec![0.0f32; self.recursions];
        let mut sum = 0.0f32;
        for s in 0..=reader {
            let e = buf[reader * self.recursions + s].exp();
            out[s] = e;
            sum += e;
        }
        ensure!(sum > 0.0, Numerical, "bank mixture softmax underflowed");
        for v in out.iter_mut().take(reader + 1) {
            *v /= sum;
        }
        Ok(out)
    }
}

/// The exponential-moving-average RMS magnitudes of the `R` banks of
/// one (layer, head) pair, per side (paper Eq. 6's `m_s`): the
/// scale-adjustment that keeps the usage coefficients from being
/// confounded by representation magnitudes.
#[derive(Debug, Clone, PartialEq)]
pub struct BankMagnitudes {
    /// `k[r]` — the key-bank EMA magnitudes.
    pub k: Vec<f32>,
    /// `v[r]` — the value-bank EMA magnitudes.
    pub v: Vec<f32>,
    /// The EMA decay (`beta`), applied as `m ← beta·m + (1-beta)·obs`.
    pub beta: f32,
}

impl BankMagnitudes {
    /// Zero-initialized magnitudes with the given EMA decay.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `recursions` is out of bounds or
    /// `beta` is outside `(0, 1)`.
    pub fn new(recursions: usize, beta: f32) -> Result<Self> {
        ensure!(
            (1..=MAX_DIAG_RECURSIONS).contains(&recursions),
            OutOfRange,
            "bank magnitudes recursions must be in [1, {MAX_DIAG_RECURSIONS}] (got {recursions})"
        );
        ensure!(
            beta > 0.0 && beta < 1.0,
            OutOfRange,
            "bank magnitude EMA beta must be in (0, 1) (got {beta})"
        );
        Ok(BankMagnitudes {
            k: vec![0.0; recursions],
            v: vec![0.0; recursions],
            beta,
        })
    }

    /// Records one observed RMS magnitude pair for bank `s`.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on a bad bank index or a non-finite
    /// observation.
    pub fn record(&mut self, side: char, bank: usize, rms: f32) -> Result<()> {
        let buf = match side {
            'k' => &mut self.k,
            'v' => &mut self.v,
            other => {
                return Err(Error::invalid(format!(
                    "bank magnitude side must be 'k' or 'v' (got {other:?})"
                )))
            }
        };
        ensure!(
            bank < buf.len(),
            OutOfRange,
            "bank magnitude bank {bank} beyond recursions {}",
            buf.len()
        );
        ensure!(rms.is_finite() && rms >= 0.0, Numerical,
            "bank magnitude observation must be finite and non-negative (got {rms})");
        buf[bank] = self.beta * buf[bank] + (1.0 - self.beta) * rms;
        Ok(())
    }
}

/// The scale-adjusted usage coefficients of reader `r` (paper Eq. 6):
/// `ρ_{r,s} = α_{r,s}·sg(m_s + ε) / (Σ_t α_{r,t}·sg(m_t + ε) + ε)` —
/// mixture weights corrected by bank magnitudes (the stop-gradient is
/// a training-time concern; at evaluation the values are used as-is).
///
/// Returns `[R]` (entries `s > r` are zero).
///
/// # Errors
/// Propagates [`BankMixture::alpha`]; [`Error::Numerical`] when the
/// magnitude vector has the wrong length.
pub fn usage_coefficients(
    alpha: &[f32],
    magnitudes: &[f32],
    reader: usize,
) -> Result<Vec<f32>> {
    ensure!(
        magnitudes.len() == alpha.len(),
        DimensionMismatch,
        "usage coefficients: {} magnitudes for {} mixture weights",
        magnitudes.len(),
        alpha.len()
    );
    let mut out = vec![0.0f32; alpha.len()];
    let mut denom = EPS;
    for s in 0..=reader {
        denom += alpha[s] * (magnitudes[s] + EPS);
    }
    for s in 0..=reader {
        out[s] = alpha[s] * (magnitudes[s] + EPS) / denom;
    }
    Ok(out)
}

/// The soft-union usage of bank `s` across all its eligible readers
/// (paper Eq. 7): `u_s = 1 − ∏_{r=s}^{R} (1−ρ^K_{r,s})(1−ρ^V_{r,s})` —
/// a differentiable relaxation of the logical OR (a bank is needed if
/// at least one reader uses its keys or values), bounded by 1
/// regardless of the number of readers.
///
/// `rho_k[r]` / `rho_v[r]` are the per-reader usage vectors
/// (`[R]` each, zero beyond each reader's causal frontier).
///
/// # Errors
/// [`Error::DimensionMismatch`] on length mismatches.
pub fn soft_union_usage(rho_k: &[Vec<f32>], rho_v: &[Vec<f32>], bank: usize) -> Result<f32> {
    ensure!(
        rho_k.len() == rho_v.len() && !rho_k.is_empty(),
        DimensionMismatch,
        "soft union: {} key-usage rows vs {} value-usage rows",
        rho_k.len(),
        rho_v.len()
    );
    let r_total = rho_k.len();
    ensure!(bank < r_total, OutOfRange,
        "soft union bank {bank} beyond recursions {r_total}");
    let mut non_usage = 1.0f32;
    for r in bank..r_total {
        let rk = rho_k[r].get(bank).copied().unwrap_or(0.0);
        let rv = rho_v[r].get(bank).copied().unwrap_or(0.0);
        non_usage *= (1.0 - rk).max(0.0) * (1.0 - rv).max(0.0);
    }
    Ok(1.0 - non_usage)
}

/// The soft bank-count proxy `B̂_soft` of one (layer, head) pair
/// (paper Eq. 8's inner sum): `Σ_s u_s` over the `R` banks. The
/// whole-diagnostic value averages this over layers and heads — see
/// [`DiagnosticState::soft_bank_count`].
pub fn soft_bank_count_one(mixture: &BankMixture, magnitudes: &BankMagnitudes) -> Result<f32> {
    let r_total = mixture.recursions();
    ensure!(
        magnitudes.k.len() == r_total && magnitudes.v.len() == r_total,
        DimensionMismatch,
        "soft bank count: magnitude vectors of {} keys / {} values for {r_total} recursions",
        magnitudes.k.len(),
        magnitudes.v.len()
    );
    let mut rho_k = Vec::with_capacity(r_total);
    let mut rho_v = Vec::with_capacity(r_total);
    for r in 0..r_total {
        rho_k.push(usage_coefficients(&mixture.alpha('k', r)?, &magnitudes.k, r)?);
        rho_v.push(usage_coefficients(&mixture.alpha('v', r)?, &magnitudes.v, r)?);
    }
    let mut sum = 0.0f32;
    for s in 0..r_total {
        sum += soft_union_usage(&rho_k, &rho_v, s)?;
    }
    Ok(sum)
}

/// The normalized storage penalty (paper Eq. 9):
/// `λ · (B̂_soft − 1) / (R − 1)` — added to the next-token-prediction
/// loss during pretraining. `0` when `R == 1` (nothing to share).
///
/// # Errors
/// [`Error::OutOfRange`] on a negative `lambda`.
pub fn storage_penalty(soft_bank_count: f32, recursions: usize, lambda: f32) -> Result<f64> {
    ensure!(
        lambda >= 0.0,
        OutOfRange,
        "storage penalty lambda must be >= 0 (got {lambda})"
    );
    if recursions <= 1 {
        return Ok(0.0);
    }
    Ok(lambda as f64 * (soft_bank_count as f64 - 1.0) / (recursions as f64 - 1.0))
}

/// The whole-diagnostic state over `L` layers × `n_h` heads: the
/// per-(layer, head) mixtures and bank-magnitude EMAs, evaluated into
/// the paper's headline numbers (the soft bank count and the storage
/// penalty).
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticState {
    /// `[L][n_h]` mixture states.
    pub mixtures: Vec<Vec<BankMixture>>,
    /// `[L][n_h]` magnitude EMAs.
    pub magnitudes: Vec<Vec<BankMagnitudes>>,
    recursions: usize,
}

impl DiagnosticState {
    /// Zero-initialized state (uniform mixtures) for the geometry.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] from the per-(layer, head) constructors.
    pub fn new(num_layers: usize, num_heads: usize, recursions: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_DIAG_RECURSIONS).contains(&recursions),
            OutOfRange,
            "diagnostic recursions must be in [1, {MAX_DIAG_RECURSIONS}] (got {recursions})"
        );
        ensure!(
            (1..=crate::tala::MAX_LAYERS).contains(&num_layers),
            OutOfRange,
            "diagnostic layers must be in [1, {}] (got {num_layers})",
            crate::tala::MAX_LAYERS
        );
        ensure!(
            (1..=MAX_DIAG_HEADS).contains(&num_heads),
            OutOfRange,
            "diagnostic heads must be in [1, {MAX_DIAG_HEADS}] (got {num_heads})"
        );
        let mut mixtures = Vec::with_capacity(num_layers);
        let mut magnitudes = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut row_m = Vec::with_capacity(num_heads);
            let mut row_g = Vec::with_capacity(num_heads);
            for _ in 0..num_heads {
                row_m.push(BankMixture::new(recursions)?);
                row_g.push(BankMagnitudes::new(recursions, 0.99)?);
            }
            mixtures.push(row_m);
            magnitudes.push(row_g);
        }
        Ok(DiagnosticState {
            mixtures,
            magnitudes,
            recursions,
        })
    }

    /// The recursions count.
    pub fn recursions(&self) -> usize {
        self.recursions
    }

    /// The diagnostic geometry from a TALA config.
    ///
    /// # Errors
    /// Propagates [`DiagnosticState::new`].
    pub fn from_config(cfg: &TalaConfig) -> Result<Self> {
        Self::new(cfg.num_layers, cfg.num_heads, cfg.recursions)
    }

    /// The soft bank count `B̂_soft` averaged over layers and heads
    /// (paper Eq. 8) — the effective number of retained banks.
    ///
    /// # Errors
    /// Propagates the per-pair evaluation.
    pub fn soft_bank_count(&self) -> Result<f64> {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for (row_m, row_g) in self.mixtures.iter().zip(&self.magnitudes) {
            for (m, g) in row_m.iter().zip(row_g) {
                sum += soft_bank_count_one(m, g)? as f64;
                n += 1;
            }
        }
        ensure!(n > 0, Internal, "diagnostic state has no pairs");
        Ok(sum / n as f64)
    }

    /// The normalized storage penalty at pressure `λ` (Eq. 9) over
    /// the current state.
    ///
    /// # Errors
    /// Propagates [`storage_penalty`] and [`Self::soft_bank_count`].
    pub fn storage_penalty(&self, lambda: f32) -> Result<f64> {
        storage_penalty(self.soft_bank_count()? as f32, self.recursions, lambda)
    }
}

// ---------------------------------------------------------------------------
// §3.3 attention identities (pure functions + verification).
// ---------------------------------------------------------------------------

/// The stage-key score corrections `δ_j` (paper §3.3, pre-Eq. 16):
/// `δ_j = q^C · Δk_j / √d_a`, where `Δk_j` is the decoded stage key.
/// `q` and `delta_k` are one head's content query / stage-key vectors.
pub fn stage_key_correction(q: &[f32], delta_k: &[f32], score_dim: usize) -> f32 {
    debug_assert_eq!(q.len(), delta_k.len());
    q.iter().zip(delta_k).map(|(a, b)| a * b).sum::<f32>()
        / (score_dim as f32).sqrt()
}

/// The stage-key reweighting identity (paper Eq. 16): given the
/// base-only attention distribution `p_b` over candidates and the
/// stage corrections `delta`, returns
/// `p_F(j) = p_B(j)·exp(δ_j) / E_{p_B}[exp(δ)]` — the query-dependent
/// exponential reweighting of the base retrieval.
///
/// # Errors
/// [`Error::DimensionMismatch`] on length mismatch;
/// [`Error::Numerical`] on a negative base mass.
pub fn reweighted_distribution(p_b: &[f32], delta: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        p_b.len() == delta.len(),
        DimensionMismatch,
        "reweighting: {} base masses vs {} corrections",
        p_b.len(),
        delta.len()
    );
    ensure!(
        p_b.iter().all(|p| p.is_finite()),
        Numerical,
        "reweighting: base distribution has non-finite entries"
    );
    let e: Vec<f32> = delta.iter().map(|d| d.exp()).collect();
    let expect: f32 = p_b.iter().zip(&e).map(|(p, x)| p * x).sum();
    ensure!(
        expect > 0.0,
        Numerical,
        "reweighting: base expectation underflowed"
    );
    Ok(p_b.iter().zip(&e).map(|(p, x)| p * x / expect).collect())
}

/// The output-difference decomposition (paper Eq. 17):
/// `O_F − O_B = (A_F − A_B)·V_B + A_F·ΔV` — retrieval refinement plus
/// content refinement. Given the base-only and full attention weight
/// matrices (`a_b`, `a_f`, `[n_q, n_kv]`), the base values and the
/// stage value corrections (`[n_kv, d]`), writes the two terms of the
/// decomposition and their sum into `out_retrieval`, `out_content`
/// and `out_total` (`[n_q, d]`, pre-allocated).
///
/// # Errors
/// [`Error::DimensionMismatch`] on shape mismatches.
pub fn decompose_output_difference(
    a_b: &[f32],
    a_f: &[f32],
    v_b: &[f32],
    delta_v: &[f32],
    n_q: usize,
    n_kv: usize,
    d: usize,
    out_retrieval: &mut [f32],
    out_content: &mut [f32],
    out_total: &mut [f32],
) -> Result<()> {
    let expect_a = n_q.checked_mul(n_kv).filter(|v| *v > 0).ok_or_else(|| {
        Error::CapacityExceeded(format!("decomposition: {n_q} x {n_kv} overflows"))
    })?;
    let expect_v = n_kv.checked_mul(d).filter(|v| *v > 0).ok_or_else(|| {
        Error::CapacityExceeded(format!("decomposition: {n_kv} x {d} overflows"))
    })?;
    ensure!(
        a_b.len() == expect_a && a_f.len() == expect_a,
        DimensionMismatch,
        "decomposition: attention matrices have {}/{} elems, expected {expect_a}",
        a_b.len(),
        a_f.len()
    );
    ensure!(
        v_b.len() == expect_v && delta_v.len() == expect_v,
        DimensionMismatch,
        "decomposition: value matrices have {}/{} elems, expected {expect_v}",
        v_b.len(),
        delta_v.len()
    );
    for buf in [
        out_retrieval as &[f32],
        out_content as &[f32],
        out_total as &[f32],
    ] {
        ensure!(
            buf.len() == n_q * d,
            DimensionMismatch,
            "decomposition: out buffer has {} elems, expected {}",
            buf.len(),
            n_q * d
        );
    }
    for i in 0..n_q {
        for c in 0..d {
            // (A_F − A_B) V_B
            let mut retrieval = 0.0f32;
            // A_F ΔV
            let mut content = 0.0f32;
            for j in 0..n_kv {
                let diff = a_f[i * n_kv + j] - a_b[i * n_kv + j];
                retrieval += diff * v_b[j * d + c];
                content += a_f[i * n_kv + j] * delta_v[j * d + c];
            }
            out_retrieval[i * d + c] = retrieval;
            out_content[i * d + c] = content;
            out_total[i * d + c] = retrieval + content;
        }
    }
    Ok(())
}

/// The unmasked stage-key score matrix (paper Eq. 23):
/// `ΔA = Q^C · U_S^K · S^T / √d_a`, rank `<= d_S`. Inputs: `q`
/// (`[n_q, dh]`, one head's content queries), `u`
/// (`[dh, d_S]`, the head-specific stage-key decoder), `s`
/// (`[n_k, d_S]`, source stage latents).
///
/// # Errors
/// [`Error::DimensionMismatch`] on shape mismatches.
pub fn stage_score_matrix(
    q: &[f32],
    u: &[f32],
    s: &[f32],
    n_q: usize,
    dh: usize,
    n_k: usize,
    d_s: usize,
    score_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        q.len() == n_q * dh,
        DimensionMismatch,
        "stage score: q has {} elems, expected {n_q} x {dh}",
        q.len()
    );
    ensure!(
        u.len() == dh * d_s,
        DimensionMismatch,
        "stage score: u has {} elems, expected {dh} x {d_s}",
        u.len()
    );
    ensure!(
        s.len() == n_k * d_s,
        DimensionMismatch,
        "stage score: s has {} elems, expected {n_k} x {d_s}",
        s.len()
    );
    ensure!(
        out.len() == n_q * n_k,
        DimensionMismatch,
        "stage score: out has {} elems, expected {n_q} x {n_k}",
        out.len()
    );
    let inv = 1.0 / (score_dim as f32).sqrt();
    // Q·U first — [n_q, d_S], then × S^T; the two-step form IS the
    // rank bound: rank(Q·U·S^T) <= d_S by construction (A.1
    // "Stage-key score rank").
    let mut qu = vec![0.0f32; n_q * d_s];
    for i in 0..n_q {
        for r in 0..d_s {
            let mut acc = 0.0f32;
            for c in 0..dh {
                acc += q[i * dh + c] * u[c * d_s + r];
            }
            qu[i * d_s + r] = acc;
        }
    }
    for i in 0..n_q {
        for j in 0..n_k {
            out[i * n_k + j] = dot_rows(&qu[i * d_s..(i + 1) * d_s], &s[j * d_s..(j + 1) * d_s])
                * inv;
        }
    }
    Ok(())
}

/// Plain dot (the crate's `math::dot`, re-used for clarity in the
/// identity helpers).
fn dot_rows(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_mixture_is_uniform_and_causal() {
        let m = BankMixture::new(4).unwrap();
        for r in 0..4 {
            let a = m.alpha('k', r).unwrap();
            for s in 0..4 {
                if s <= r {
                    assert!((a[s] - 1.0 / (r + 1) as f32).abs() < 1e-6, "r={r} s={s}: {}", a[s]);
                } else {
                    assert_eq!(a[s], 0.0, "non-causal bank {s} readable by reader {r}");
                }
            }
        }
        // Logit mutation shifts the mixture.
        let mut m = BankMixture::new(2).unwrap();
        *m.logit_mut('k', 1, 0).unwrap() = 5.0;
        let a = m.alpha('k', 1).unwrap();
        assert!(a[0] > 0.9, "reader 1 should favor bank 0: {a:?}");
        // Illegal writes are rejected.
        assert!(m.logit_mut('k', 0, 1).is_err());
        assert!(m.logit_mut('x', 0, 0).is_err());
    }

    #[test]
    fn analytic_soft_bank_count_uniform_equal_magnitudes() {
        // Uniform mixtures + equal magnitudes at R=4:
        // rho_{r,s} = 1/r; u_s = 1 - prod_{r>=s} (1-1/r)^2;
        // sum = 1 + 15/16 + 3/4 + 7/16 = 3.125.
        let m = BankMixture::new(4).unwrap();
        let mut g = BankMagnitudes::new(4, 0.99).unwrap();
        for bank in 0..4 {
            g.record('k', bank, 1.0).unwrap();
            g.record('v', bank, 1.0).unwrap();
        }
        let count = soft_bank_count_one(&m, &g).unwrap();
        assert!((count - 3.125).abs() < 1e-3, "{count}");
        // The paper's no-pressure trained model sits at 3.412 and the
        // pressured one at 2.512 (both with all four banks retained);
        // the analytic uniform anchor 3.125 sits between them.
        assert!(count > 2.512 && count < 3.412);
    }

    #[test]
    fn magnitude_scaling_reweights_usage() {
        // Two banks, uniform alpha, bank 0 ten times larger:
        // rho_0 / rho_1 = 10.
        let alpha = [0.5f32, 0.5, 0.0];
        let mag = [10.0f32, 1.0, 1.0];
        let rho = usage_coefficients(&alpha, &mag, 1).unwrap();
        assert!((rho[0] / rho[1] - 10.0).abs() < 1e-3);
        assert_eq!(rho[2], 0.0);
    }

    #[test]
    fn soft_union_is_bounded_and_bimonotone() {
        // Single full-use reader: u = 1.
        let rk = vec![vec![1.0f32, 0.0], vec![0.0, 0.0]];
        let rv = vec![vec![0.0f32, 0.0], vec![0.0, 0.0]];
        assert!((soft_union_usage(&rk, &rv, 0).unwrap() - 1.0).abs() < 1e-6);
        // No use: u = 0.
        let rk0 = vec![vec![0.0f32, 0.0]; 2];
        let rv0 = vec![vec![0.0f32, 0.0]; 2];
        assert!((soft_union_usage(&rk0, &rv0, 0).unwrap() - 0.0).abs() < 1e-6);
        // More readers never reduce usage (soft OR).
        let rk_half = vec![vec![0.5f32, 0.0]; 2];
        let rv_zero = vec![vec![0.0f32, 0.0]; 2];
        let u_one = soft_union_usage(&rk_half[..1], &rv_zero[..1], 0).unwrap();
        let u_two = soft_union_usage(&rk_half, &rv_zero, 0).unwrap();
        assert!(u_two >= u_one);
        assert!(u_two <= 1.0);
    }

    #[test]
    fn storage_penalty_normalizes_and_vanishes_at_r1() {
        // Eq. 9 at B=3.125, R=4, lambda=0.04: 0.04 * 2.125 / 3 — the
        // f32-literal precision is part of the comparison.
        let p = storage_penalty(3.125, 4, 0.04).unwrap();
        let expect = (0.04f32 * (3.125f32 - 1.0) / 3.0f32) as f64;
        assert!((p - expect).abs() < 1e-8, "{p} vs {expect}");
        assert_eq!(storage_penalty(3.0, 1, 0.04).unwrap(), 0.0);
        assert!(storage_penalty(3.0, 4, -0.1).is_err());
    }

    #[test]
    fn diagnostic_state_averages_over_layers_and_heads() {
        let mut state = DiagnosticState::new(2, 3, 4).unwrap();
        assert_eq!(state.recursions(), 4);
        // Equal bank magnitudes everywhere (a trained steady state):
        // the analytic uniform anchor 3.125.
        for row in state.magnitudes.iter_mut() {
            for g in row.iter_mut() {
                for bank in 0..4 {
                    g.record('k', bank, 1.0).unwrap();
                    g.record('v', bank, 1.0).unwrap();
                }
            }
        }
        let count = state.soft_bank_count().unwrap();
        assert!((count - 3.125).abs() < 1e-3, "{count}");
        // Push bank 0 to dominate everywhere: effective count → 1.
        for row in state.mixtures.iter_mut() {
            for m in row.iter_mut() {
                for r in 0..4 {
                    *m.logit_mut('k', r, 0).unwrap() = 10.0;
                    *m.logit_mut('v', r, 0).unwrap() = 10.0;
                }
            }
        }
        let pressed = state.soft_bank_count().unwrap();
        assert!(pressed < 1.5, "storage pressure should collapse the count: {pressed}");
        // The penalty at lambda = 0.04 follows Eq. 9.
        let p = state.storage_penalty(0.04).unwrap();
        assert!(p < (0.04f32 * 0.5f32 / 3.0f32) as f64 + 1e-9);
        assert_eq!(state.mixtures.len(), 2);
        assert_eq!(state.mixtures[0].len(), 3);
    }

    // ---- §3.3 identity tests (exact algebra) ----

    #[test]
    fn stage_reweighting_identity_holds_exactly() {
        // Base distribution + corrections → p_F; verified against a
        // direct softmax over base scores + delta.
        let base_scores = [0.2f32, -0.5, 1.0, 0.0];
        let delta = [0.1f32, 0.3, -0.2, 0.05];
        // p_B: softmax over base scores.
        let max = base_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let pb: Vec<f32> = {
            let e: Vec<f32> = base_scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.iter().map(|x| x / sum).collect()
        };
        // p_F: softmax over base + delta scores.
        let full: Vec<f32> = {
            let s: Vec<f32> = base_scores
                .iter()
                .zip(&delta)
                .map(|(b, d)| b + d)
                .collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.iter().map(|x| x / sum).collect()
        };
        let via_identity = reweighted_distribution(&pb, &delta).unwrap();
        for (a, b) in via_identity.iter().zip(&full) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!((via_identity.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn output_decomposition_identity_holds_exactly() {
        // Random-ish A_B, A_F, V_B, ΔV; the decomposition must equal
        // A_F(V_B+ΔV) − A_B·V_B exactly.
        let (n_q, n_kv, d) = (3usize, 5, 4);
        let mut seed = 7u32;
        let mut rnd = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((seed >> 8) & 0xffff) as f32 / 65_536.0 - 0.5
                })
                .collect()
        };
        let a_b = rnd(n_q * n_kv);
        let a_f = rnd(n_q * n_kv);
        let v_b = rnd(n_kv * d);
        let dv = rnd(n_kv * d);
        let mut retrieval = vec![0.0f32; n_q * d];
        let mut content = vec![0.0f32; n_q * d];
        let mut total = vec![0.0f32; n_q * d];
        decompose_output_difference(
            &a_b, &a_f, &v_b, &dv, n_q, n_kv, d, &mut retrieval, &mut content, &mut total,
        )
        .unwrap();
        // Direct: O_F - O_B = A_F (V_B + ΔV) - A_B V_B.
        for i in 0..n_q {
            for c in 0..d {
                let mut of = 0.0f32;
                let mut ob = 0.0f32;
                for j in 0..n_kv {
                    of += a_f[i * n_kv + j] * (v_b[j * d + c] + dv[j * d + c]);
                    ob += a_b[i * n_kv + j] * v_b[j * d + c];
                }
                let diff = of - ob;
                assert!(
                    (total[i * d + c] - diff).abs() < 1e-4,
                    "({i},{c}): {} vs {diff}",
                    total[i * d + c]
                );
            }
        }
    }

    #[test]
    fn stage_score_matrix_matches_direct_and_rank_bounded() {
        // ΔA via the two-step (Q·U)·S^T equals the direct triple
        // product, and lies in a <= d_S-dimensional row space of S^T:
        // every row of ΔA is a linear combination of the d_S stage
        // rows — verified by reconstructing rows from the QU basis.
        let (n_q, dh, n_k, d_s) = (4usize, 6, 5, 3);
        let mut seed = 13u32;
        let rnd = |seed: &mut u32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((*seed >> 8) & 0xffff) as f32 / 65_536.0 - 0.5
                })
                .collect()
        };
        let q = rnd(&mut seed, n_q * dh);
        let u = rnd(&mut seed, dh * d_s);
        let s = rnd(&mut seed, n_k * d_s);
        let mut out = vec![0.0f32; n_q * n_k];
        stage_score_matrix(&q, &u, &s, n_q, dh, n_k, d_s, dh, &mut out).unwrap();
        // Direct triple product for entry (0, 0).
        let mut direct = 0.0f32;
        for c in 0..dh {
            for r in 0..d_s {
                direct += q[c] * u[c * d_s + r] * s[r];
            }
        }
        direct /= (dh as f32).sqrt();
        assert!((out[0] - direct).abs() < 1e-4, "{} vs {direct}", out[0]);
        // Rank bound: every row of ΔA lies in the column space of S —
        // ΔA = (Q·U)·S^T, so row i of ΔA is a combination of the d_S
        // columns of S. Solve the (d_S × d_S) normal equations over the
        // column basis and check the residual is negligible.
        for i in 0..n_q {
            let target = &out[i * n_k..(i + 1) * n_k];
            // G[r1][r2] = <S[:, r1], S[:, r2]> over the n_k positions.
            let mut gram = vec![0.0f32; d_s * d_s];
            for a in 0..d_s * d_s {
                let r1 = a / d_s;
                let r2 = a % d_s;
                gram[a] = (0..n_k).map(|j| s[j * d_s + r1] * s[j * d_s + r2]).sum();
            }
            let mut rhs = vec![0.0f32; d_s];
            for (r, g) in rhs.iter_mut().enumerate() {
                *g = (0..n_k).map(|j| s[j * d_s + r] * target[j]).sum();
            }
            // Gaussian elimination (tiny, deterministic).
            let mut aug = vec![0.0f32; d_s * (d_s + 1)];
            for r in 0..d_s {
                aug[r * (d_s + 1)..r * (d_s + 1) + d_s].copy_from_slice(&gram[r * d_s..(r + 1) * d_s]);
                aug[r * (d_s + 1) + d_s] = rhs[r];
            }
            for col in 0..d_s {
                let mut piv = col;
                for r in col + 1..d_s {
                    if aug[r * (d_s + 1) + col].abs() > aug[piv * (d_s + 1) + col].abs() {
                        piv = r;
                    }
                }
                for c in 0..=d_s {
                    aug.swap(col * (d_s + 1) + c, piv * (d_s + 1) + c);
                }
                let pv = aug[col * (d_s + 1) + col];
                if pv.abs() < 1e-9 {
                    continue;
                }
                for r in 0..d_s {
                    if r == col {
                        continue;
                    }
                    let f = aug[r * (d_s + 1) + col] / pv;
                    for c in col..=d_s {
                        aug[r * (d_s + 1) + c] -= f * aug[col * (d_s + 1) + c];
                    }
                }
            }
            let mut coef = vec![0.0f32; d_s];
            for r in 0..d_s {
                let pv = aug[r * (d_s + 1) + r];
                if pv.abs() > 1e-9 {
                    coef[r] = aug[r * (d_s + 1) + d_s] / pv;
                }
            }
            // Residual: target - Σ coef_r · S_r must vanish (rank bound).
            for j in 0..n_k {
                let mut model = 0.0f32;
                for r in 0..d_s {
                    model += coef[r] * s[j * d_s + r];
                }
                assert!(
                    (target[j] - model).abs() < 1e-3,
                    "row {i} pos {j}: {} vs {model} (rank > d_S?)",
                    target[j]
                );
            }
        }
    }

    #[test]
    fn stage_key_correction_scales_by_score_dim() {
        let q = [1.0f32, 2.0, 3.0];
        let dk = [0.5f32, -0.5, 0.5];
        // dot = 0.5 - 1.0 + 1.5 = 1.0; / sqrt(3 + 32 = 35).
        let d = stage_key_correction(&q, &dk, 35);
        assert!((d - 1.0 / 35.0f32.sqrt()).abs() < 1e-6, "{d}");
    }
}
