//! The MSA2 indexer lookahead feeder (§2.1 Eq. 6, `m = 2`).
//!
//! To move index scoring and offloaded KV-block transfers off the
//! decoding critical path, MSA2 computes the block selection for layer
//! `n` at layer `n − m` (lookahead `m = 2`). The Index Branch input is
//!
//! ```text
//! x^I_n = RMSNorm_n(x'_{n-m})   for n ≥ m,
//!       = RMSNorm_n(x_n)        for n < m   (own attention input),
//! ```
//!
//! where `x'_k` is the residual stream of layer `k` **after its
//! attention block and before its MoE block** (a scheduling window of
//! two MoE blocks and one attention block to overlap indexer
//! computation with expert-parallel communication and asynchronous KV
//! prefetch, §3.3.2 Figure 11), and `RMSNorm_n` is the attention-input
//! normalization of layer `n`.
//!
//! Modeling note: Eq. 6 prints the `n < m` arm as `RMSNorm_n(x'_n)`,
//! but §2.1's text resolves it — "the first `m` layers use their own
//! attention inputs without lookahead", and §3.3.5: "the first two
//! layers select blocks from their own inputs on the critical path" —
//! so this port uses the layer's own attention input `x_n` (available
//! before the layer's attention, breaking the would-be circular
//! dependency on `x'_n`).
//!
//! [`LookaheadFeeder`] holds the last `m` observed pre-MoE residuals
//! in **call order** (layers run ascending within a decode step, so
//! the oldest entry at layer `n` is exactly `x'_{n-m}` — verified by
//! the recorded layer ids) and maps them to per-layer index inputs
//! under the target layer's `RMSNorm_n` gains.

use deepinfer_core::norm::rmsnorm;
use deepinfer_core::{ensure, Result};
use std::collections::VecDeque;

/// The per-request lookahead ring: observes pre-MoE residuals
/// `x'_n` and produces per-layer index inputs `x^I_n`.
#[derive(Debug, Clone, PartialEq)]
pub struct LookaheadFeeder {
    lookahead: usize,
    /// The last `lookahead` observed `(layer, x'_layer)` pairs, oldest
    /// first (call order).
    ring: VecDeque<(usize, Vec<f32>)>,
}

impl LookaheadFeeder {
    /// An empty feeder with lookahead `m >= 1`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on `lookahead == 0`.
    pub fn new(lookahead: usize) -> Result<Self> {
        ensure!(
            lookahead >= 1,
            InvalidArgument,
            "lookahead must be >= 1 (M4: 2)"
        );
        Ok(LookaheadFeeder {
            lookahead,
            ring: VecDeque::new(),
        })
    }

    /// The configured lookahead `m`.
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// Observes the pre-MoE residual `x'_layer` (the residual after
    /// layer `layer`'s attention block, before its MoE block) — call
    /// once per layer, in ascending layer order within each decode
    /// step (see [`LookaheadFeeder::index_input`] for the
    /// verified-by-construction ring semantics).
    ///
    /// The residual may be multi-row (a prefill observes `[n,
    /// hidden]` rows; a decode step observes one row), but every
    /// observation **currently in the ring** must share the same
    /// length — a mid-phase width change is rejected (the ring's
    /// entries are consumed as same-width rows). Phase boundaries
    /// switch widths; call [`LookaheadFeeder::clear`] between them
    /// (the serving seam clears at the prefill→decode boundary).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::DimensionMismatch`] on an empty
    /// residual or a width disagreement with the ring.
    pub fn observe(&mut self, layer: usize, x_prime: &[f32]) -> Result<()> {
        ensure!(
            !x_prime.is_empty(),
            DimensionMismatch,
            "x'_{} is empty",
            layer
        );
        if let Some((_, oldest)) = self.ring.front() {
            ensure!(
                x_prime.len() == oldest.len(),
                DimensionMismatch,
                "x'_{} has {} elements but the ring's width is {} \
                 (clear() between phases; mid-phase width changes are rejected)",
                layer,
                x_prime.len(),
                oldest.len()
            );
        }
        self.ring.push_back((layer, x_prime.to_vec()));
        while self.ring.len() > self.lookahead {
            self.ring.pop_front();
        }
        Ok(())
    }

    /// Drops every ring entry — the phase-boundary reset (the
    /// serving seam clears between prefill's `[n, hidden]`
    /// observations and decode's `[hidden]` rows; the prefill
    /// entries are never consumed by the decode loop, which plans
    /// every pending layer from the current step's observations).
    pub fn clear(&mut self) {
        self.ring.clear();
    }

    /// Produces the index input of layer `n` under the layer's
    /// attention-input normalization gains `norm_w`
    /// (`RMSNorm_n`): the `n − m` pre-MoE residual for `n ≥ m` (the
    /// ring entry with layer id `n − m`), or the layer's own
    /// attention input `own_x_n` for `n < m`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] when the ring does
    /// not hold `x'_{n-m}`; [`deepinfer_core::Error::DimensionMismatch`]
    /// on an `own_x_n`/`norm_w` length disagreement.
    pub fn index_input(
        &self,
        n: usize,
        own_x_n: Option<&[f32]>,
        norm_w: &[f32],
    ) -> Result<Vec<f32>> {
        ensure!(!norm_w.is_empty(), DimensionMismatch, "norm_w is empty");
        if n >= self.lookahead {
            let src_layer = n - self.lookahead;
            let x = self
                .ring
                .iter()
                .find(|(l, _)| *l == src_layer)
                .map(|(_, x)| x)
                .ok_or_else(|| {
                    deepinfer_core::Error::InvalidArgument(format!(
                        "x'_{src_layer} (needed by layer {n} at lookahead {}) is not in the ring; observe it first",
                        self.lookahead
                    ))
                })?;
            // Per-row RMSNorm (a prefill observes [n, hidden] rows; a
            // decode step one row of the same width).
            ensure!(
                !x.is_empty() && x.len() % norm_w.len() == 0,
                DimensionMismatch,
                "x'_{src_layer} has {} elements, not a positive multiple of the norm width {}",
                x.len(),
                norm_w.len()
            );
            let mut out = x.clone();
            for row in out.chunks_exact_mut(norm_w.len()) {
                rmsnorm(row, norm_w, crate::NORM_EPS);
            }
            Ok(out)
        } else {
            let own = own_x_n.ok_or_else(|| {
                deepinfer_core::Error::InvalidArgument(format!(
                    "layer {n} < lookahead {} needs its own attention input",
                    self.lookahead
                ))
            })?;
            ensure!(
                own.len() == norm_w.len(),
                DimensionMismatch,
                "own_x_{n} has {} elements, norm_w has {}",
                own.len(),
                norm_w.len()
            );
            let mut out = own.to_vec();
            rmsnorm(&mut out, norm_w, crate::NORM_EPS);
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::random_vec;
    use deepinfer_core::rng::Philox;

    #[test]
    fn eq6_mapping_owns_first_m_then_looks_back() {
        let m = 2;
        let mut f = LookaheadFeeder::new(m).unwrap();
        let mut rng = Philox::new(0x100, 3);
        let w0 = random_vec(&mut rng, 5, 1.0);
        let w2 = random_vec(&mut rng, 5, 1.0);
        let x0 = random_vec(&mut rng, 5, 1.0);

        // n < m: the layer's own attention input, normed by layer n's
        // gains.
        let own = f.index_input(0, Some(&x0), &w0).unwrap();
        let mut expect = x0.clone();
        rmsnorm(&mut expect, &w0, crate::NORM_EPS);
        assert_eq!(own, expect);

        // Nothing observed yet: layer 2 needs x'_0 -> error.
        assert!(f.index_input(2, None, &w2).is_err());

        // After layer 0's attention: observe x'_0.
        f.observe(0, &x0).unwrap();
        let from_lookahead = f.index_input(2, None, &w2).unwrap();
        let mut expect = x0.clone();
        rmsnorm(&mut expect, &w2, crate::NORM_EPS);
        assert_eq!(from_lookahead, expect, "layer 2 norms x'_0 with w_2");

        // After layer 1: layer 3 reads x'_1 while layer 2 still reads
        // x'_0 (both resident in the m-slot ring).
        let x1 = random_vec(&mut rng, 5, 1.0);
        let w3 = random_vec(&mut rng, 5, 1.0);
        f.observe(1, &x1).unwrap();
        let mut expect2 = x1.clone();
        rmsnorm(&mut expect2, &w3, crate::NORM_EPS);
        assert_eq!(f.index_input(3, None, &w3).unwrap(), expect2);
        assert_eq!(f.index_input(2, None, &w2).unwrap(), from_lookahead);

        // The ring holds only m entries: observing layer 2 evicts
        // x'_0, so layer 2's lookup fails while layer 4 (needing
        // x'_2) succeeds.
        let x2 = random_vec(&mut rng, 5, 1.0);
        f.observe(2, &x2).unwrap();
        assert!(f.index_input(2, None, &w2).is_err());
        let w4 = random_vec(&mut rng, 5, 1.0);
        let mut expect4 = x2.clone();
        rmsnorm(&mut expect4, &w4, crate::NORM_EPS);
        assert_eq!(f.index_input(4, None, &w4).unwrap(), expect4);
    }

    #[test]
    fn clear_resets_the_phase_boundary() {
        // Prefill-width observations ([n, hidden] rows), then the
        // decode-width phase ([hidden] rows): the clear between them
        // is what makes the width switch legal, and the ring then
        // holds only the new-phase entries.
        let mut f = LookaheadFeeder::new(2).unwrap();
        f.observe(0, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        f.observe(1, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        assert!(
            f.observe(2, &[1.0, 2.0]).is_err(),
            "a mid-phase width change is rejected"
        );
        f.clear();
        f.observe(0, &[1.0, 2.0]).unwrap();
        // Layer 2 reads the NEW x'_0: a 2-element row under the 2-wide
        // norm gains (not the cleared 4-element prefill row).
        let out = f.index_input(2, None, &[1.0, 1.0]).unwrap();
        assert_eq!(out.len(), 2);
        // And the prefill entries are gone: layer 3 needs x'_1.
        assert!(f.index_input(3, None, &[1.0, 1.0]).is_err());
    }

    #[test]
    fn rejects_malformed_observations() {
        let mut f = LookaheadFeeder::new(2).unwrap();
        assert!(f.observe(0, &[]).is_err());
        f.observe(0, &[1.0, 2.0]).unwrap();
        // Width change rejected.
        assert!(f.observe(1, &[1.0]).is_err());
        // n < m without an own input is an error.
        assert!(LookaheadFeeder::new(2)
            .unwrap()
            .index_input(1, None, &[1.0])
            .is_err());
        // Lookahead must be >= 1.
        assert!(LookaheadFeeder::new(0).is_err());
        // A layer not in the ring is rejected: observe layers 0 and
        // 1, then ask layer 4 (needs x'_2, absent).
        let mut g = LookaheadFeeder::new(2).unwrap();
        g.observe(0, &[1.0, 2.0]).unwrap();
        g.observe(1, &[3.0, 4.0]).unwrap();
        assert!(g.index_input(4, None, &[1.0, 1.0]).is_err());
        assert!(g.index_input(2, None, &[1.0, 1.0]).is_ok());
        assert!(g.index_input(3, None, &[1.0, 1.0]).is_ok());
    }
}
