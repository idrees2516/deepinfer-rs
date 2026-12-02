//! The energy telemetry lane (E1 of the energy/loop program,
//! `docs/RESEARCH-LOOPED-EBM.md` §4): the [`EnergyHead`] trait, the
//! canonical NLL energy, and the host half of the per-pass scalar ring.
//!
//! **Energy head.** An energy head scores one model pass — the row over
//! the next token plus the committed token — with a scalar. The
//! canonical zero-training energy is the **negative log-likelihood**
//! ([`NllEnergy`]): `energy = −ln softmax(row)[token] = logsumexp(row)
//! − row[token]`, the sequence-level energy the language model itself
//! assigns (EDLM, Xu et al., arXiv:2410.21357, merges exactly this class
//! of sequence-level energies with diffusion decoding; the EBM-lens
//! statement of verifier-BoN that E3 reranks with). Learned heads plug
//! in behind the same trait.
//!
//! **Scalar ring.** The device-side per-pass energy buffer of the
//! reference design is read back asynchronously into a host ring (the
//! P0-1 slim-readback pattern — never a per-scalar sync). On the CPU
//! golden path the energies are computed host-side, so
//! [`ScalarRing`] **is** the ring: a fixed-capacity window with
//! cumulative `sum`/`count` (the recent-window statistics the E2
//! `HaltingPolicy::Convergence` and the L4 loop governor will consume;
//! until then it is telemetry — energies feed only metrics and prof
//! spans, never token decisions, so every golden output is unchanged).
//!
//! Determinism: fixed iteration order, `f64` accumulation, and energies
//! are pure functions of the exposed pass rows.

use crate::{ensure, Result};

/// Upper bound on the [`ScalarRing`] capacity (DoS guard).
pub const RING_MAX_CAPACITY: usize = 65536;

/// One energy head: scores a model pass — `logits` is the row over the
/// next token, `token` the token actually committed (the EBM-lens
/// `E(sequence)` in its per-pass form).
pub trait EnergyHead {
    /// The energy of the pass, in nats. Lower = the model assigns the
    /// committed continuation more mass.
    ///
    /// # Errors
    /// Shape/value violations per implementation.
    fn energy(&self, logits: &[f32], token: u32) -> Result<f64>;
}

/// The canonical zero-training energy head: the negative log-likelihood
/// of the committed token under the row — `logsumexp(row) −
/// row[token]`, one stabilizing max pass plus one exp-sum pass over the
/// vocabulary (the whole per-token overhead of the lane).
#[derive(Debug, Clone, Copy, Default)]
pub struct NllEnergy;

impl EnergyHead for NllEnergy {
    fn energy(&self, logits: &[f32], token: u32) -> Result<f64> {
        ensure!(
            !logits.is_empty(),
            InvalidArgument,
            "energy: the pass row is empty"
        );
        ensure!(
            (token as usize) < logits.len(),
            OutOfRange,
            "energy: token {token} is outside the row ({})",
            logits.len()
        );
        // Stabilizing max (NaN- and inf-safe: non-finite entries never
        // win the max unless the row is fully non-finite).
        let mut m = f32::NEG_INFINITY;
        for &v in logits {
            if v > m && v.is_finite() {
                m = v;
            }
        }
        if !m.is_finite() {
            // A fully non-finite row carries no energy information.
            return Ok(0.0);
        }
        let mut z = 0.0f64;
        for &v in logits {
            if v.is_finite() {
                z += ((v - m) as f64).exp();
            }
        }
        if z <= 0.0 {
            return Ok(0.0);
        }
        let lse = m as f64 + z.ln();
        let l_tok = logits[token as usize] as f64;
        Ok(lse - l_tok)
    }
}

/// A fixed-capacity scalar ring: the host half of the per-pass energy
/// readback lane. The window keeps the most recent `capacity` values
/// (for the convergence policies of E2/L4); `sum`/`count` accumulate
/// over the whole lifetime (for the telemetry means).
#[derive(Debug)]
pub struct ScalarRing {
    buf: Vec<f64>,
    head: usize,
    len: usize,
    /// Sum over all recorded values (insertion order, `f64`).
    sum: f64,
    /// Number of recorded values.
    count: u64,
}

impl ScalarRing {
    /// A ring with the given window capacity.
    ///
    /// # Errors
    /// [`crate::Error::OutOfRange`] when `capacity` exceeds
    /// [`RING_MAX_CAPACITY`].
    pub fn new(capacity: usize) -> Result<ScalarRing> {
        ensure!(
            (1..=RING_MAX_CAPACITY).contains(&capacity),
            OutOfRange,
            "ScalarRing: capacity must be in [1, {RING_MAX_CAPACITY}] (got {capacity})"
        );
        Ok(ScalarRing {
            buf: vec![0.0; capacity],
            head: 0,
            len: 0,
            sum: 0.0,
            count: 0,
        })
    }

    /// Records one value.
    pub fn record(&mut self, v: f64) {
        if self.buf.is_empty() {
            return;
        }
        self.buf[self.head] = v;
        self.head = (self.head + 1) % self.buf.len();
        self.len = self.len.saturating_add(1).min(self.buf.len());
        self.sum += v;
        self.count += 1;
    }

    /// The number of recorded values (lifetime).
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The sum over all recorded values (lifetime, insertion order).
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// The mean over all recorded values (0 when empty).
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }

    /// The mean over the recent window (the last `capacity` values;
    /// 0 when empty).
    pub fn window_mean(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            self.buf.iter().take(self.len).sum::<f64>() / self.len as f64
        }
    }

    /// The most recently recorded value (`None` when empty).
    pub fn last(&self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let idx = (self.head + self.buf.len() - 1) % self.buf.len();
        Some(self.buf[idx])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-computed: `row = [0, ln 2]` → softmax = [1/3, 2/3]; the
    /// energy of token 1 is `−ln(2/3) = ln(3/2)`; of token 0,
    /// `−ln(1/3) = ln 3`.
    #[test]
    fn nll_energy_hand_computed() {
        let row = vec![0.0f32, 2.0f32.ln()];
        // The row holds the f32-rounded ln 2, so the hand values match
        // to f32-row precision (about 1e-8), not f64-exact.
        let e1 = NllEnergy.energy(&row, 1).unwrap();
        let e0 = NllEnergy.energy(&row, 0).unwrap();
        assert!((e1 - (3.0f64 / 2.0).ln()).abs() < 1e-6, "got {e1}");
        assert!((e0 - 3.0f64.ln()).abs() < 1e-6, "got {e0}");
        assert!(e1 < e0, "the likelier token has the lower energy");
    }

    /// Greedy fast path identity: the energy of the argmax token is
    /// `logsumexp(row) − max(row) = ln Σ exp(l − m)` — exactly the
    /// `−ln(confidence)` of the argmax's softmax mass.
    #[test]
    fn nll_energy_of_argmax_is_minus_log_confidence() {
        let row = vec![1.0f32, 3.0, -1.0, 0.5];
        let z = 0.0f64.exp() + (-2.0f64).exp() + (-4.0f64).exp() + (-2.5f64).exp();
        let want = z.ln();
        let got = NllEnergy.energy(&row, 1).unwrap();
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
    }

    #[test]
    fn nll_energy_rejects_bad_shapes_and_handles_degenerate_rows() {
        let row = vec![1.0f32, 2.0];
        assert!(NllEnergy.energy(&row, 2).is_err());
        assert!(NllEnergy.energy(&[], 0).is_err());
        // Fully non-finite rows carry no energy information: 0.
        assert_eq!(
            NllEnergy.energy(&[f32::NEG_INFINITY, f32::NAN], 0).unwrap(),
            0.0
        );
        // A mix: non-finite entries are skipped, finite ones carry.
        let e = NllEnergy.energy(&[f32::NEG_INFINITY, 0.0], 1).unwrap();
        assert_eq!(e, 0.0);
    }

    #[test]
    fn ring_window_and_totals() {
        let mut r = ScalarRing::new(2).unwrap();
        assert_eq!(r.last(), None);
        assert_eq!(r.mean(), 0.0);
        assert_eq!(r.window_mean(), 0.0);
        r.record(1.0);
        r.record(2.0);
        assert_eq!(r.count(), 2);
        assert_eq!(r.sum(), 3.0);
        assert_eq!(r.mean(), 1.5);
        assert_eq!(r.window_mean(), 1.5);
        assert_eq!(r.last(), Some(2.0));
        // The window keeps the freshest two; the totals keep everything.
        r.record(6.0);
        assert_eq!(r.count(), 3);
        assert_eq!(r.sum(), 9.0);
        assert_eq!(r.mean(), 3.0);
        assert_eq!(r.window_mean(), 4.0);
        assert_eq!(r.last(), Some(6.0));
    }

    #[test]
    fn ring_capacity_bounds() {
        assert!(ScalarRing::new(0).is_err());
        assert!(ScalarRing::new(RING_MAX_CAPACITY + 1).is_err());
        assert!(ScalarRing::new(RING_MAX_CAPACITY).is_ok());
    }
}
