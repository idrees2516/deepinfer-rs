//! P-EAGLE-class parallel drafting (A4, arXiv:2602.01469).
//!
//! The sequential NEXTN chain ([`crate::NextNetDraft`]'s
//! [`crate::DraftModel::draft_step`] is inherently one-token-at-a-time) is
//! the drafter-side bottleneck P-EAGLE removes: a **learnable shared
//! hidden state** proposes `k` tokens in **one** pass. [`ParallelDraftHead`]
//! ports the shape on the existing MTP weights:
//!
//! * the shared trunk is exactly [`crate::MtpWeights::forward_shared`]
//!   (`eh_proj` + shared norm + the one shared block — the same shared
//!   state the chain drafter conditions on);
//! * `k` parallel per-position token heads (each the depth norm + a
//!   `[vocab, hidden]` head, the module's own head generalized) read the
//!   shared state and each produce one future position's logits.
//!
//! The honest invariant: parallel drafts are *less conditioned* — every
//! head sees only the anchor, not the previous drafts — so per-token
//! acceptance typically drops versus the chain; the win is fewer
//! sequential drafter passes. Greedy parity holds **per draft source**
//! (spec(ON) == spec(OFF) for the same drafter), never cross-drafter.
//! Verification needs no change: `verify_greedy` / `verify_stochastic`
//! already consume arbitrary draft-row sets.

use deepinfer_core::math::{argmax, softmax_inplace};
use deepinfer_core::norm::rmsnorm;
use deepinfer_core::prop::random_matrix;
use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Error, Result};

use crate::config::{MtpConfig, MAX_DRAFT_LEN};
use crate::weights::{clamped_dims, matvec, MtpWeights, MTP_RMS_EPS};

/// Upper bound on the parallel head count (one head per drafted position;
/// the engine's draft-length bound is `MAX_DRAFT_LEN`).
pub const MAX_PARALLEL_HEADS: usize = MAX_DRAFT_LEN;

/// P-EAGLE-class parallel draft head: one shared trunk (the MTP module
/// before its head) plus `k` per-position token heads.
#[derive(Clone)]
pub struct ParallelDraftHead {
    config: MtpConfig,
    /// The shared trunk (`eh_proj` / `shared_norm` / `block` are used;
    /// the trunk's own `head` is bypassed — each position reads its own
    /// head instead).
    pub trunk: MtpWeights,
    /// Shared embedding table `[vocab, hidden]` (row `t` embeds token `t`).
    pub embedding: Vec<f32>,
    /// Per-position token heads, head `j` drafting position `anchor + 1 +
    /// j`; each `[vocab, hidden]`.
    pub heads: Vec<Vec<f32>>,
}

impl ParallelDraftHead {
    /// Deterministic random initialization for tests/reference runs.
    /// The stored [`MtpConfig`] reflects the clamped actual dimensions;
    /// `k` is clamped into `[1, MAX_PARALLEL_HEADS]`.
    pub fn from_config(cfg: &MtpConfig, k: usize, rng: &mut Philox) -> ParallelDraftHead {
        let (hidden, vocab) = clamped_dims(cfg);
        let k = k.clamp(1, MAX_PARALLEL_HEADS);
        let trunk = MtpWeights::from_config(cfg, rng);
        // The per-position heads replace the trunk's single head; the
        // generator is consumed in the fixed order trunk -> embedding
        // -> heads, so identical (seed, stream) pairs always produce
        // bit-identical weights.
        ParallelDraftHead {
            config: MtpConfig {
                hidden,
                vocab,
                draft_len: cfg.draft_len.clamp(1, MAX_DRAFT_LEN),
            },
            embedding: random_matrix(rng, vocab, hidden, 0.02),
            heads: (0..k)
                .map(|_| random_matrix(rng, vocab, hidden, 0.02))
                .collect(),
            trunk,
        }
    }

    /// Proposes `k` tokens after `(anchor_token, hidden)` in **one**
    /// forward pass: the shared trunk runs once, then every per-position
    /// head reads the shared state. Returns exactly `heads.len()` tokens
    /// (position `anchor + 1 + j` from head `j`), each the greedy argmax
    /// with its softmax confidence — the same [`crate::DraftToken`]
    /// shape the chain and block drafters produce.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] on
    /// out-of-vocabulary anchors; [`Error::DimensionMismatch`] on shape
    /// disagreements; [`Error::Numerical`] on non-finite logits.
    pub fn propose_k(
        &self,
        anchor_token: u32,
        hidden: &[f32],
    ) -> Result<Vec<crate::draft::DraftToken>> {
        let cfg = &self.config;
        ensure!(
            hidden.len() == cfg.hidden,
            DimensionMismatch,
            "propose_k: hidden state length {} does not match the draft config ({})",
            hidden.len(),
            cfg.hidden
        );
        ensure!(
            (anchor_token as usize) < cfg.vocab,
            OutOfRange,
            "propose_k: token {anchor_token} is outside the draft vocabulary ({})",
            cfg.vocab
        );
        let product = cfg
            .vocab
            .checked_mul(cfg.hidden)
            .ok_or_else(|| Error::DimensionMismatch("propose_k: vocab*hidden overflows".into()))?;
        ensure!(
            self.embedding.len() == product,
            DimensionMismatch,
            "propose_k: embedding has {} floats, expected vocab*hidden = {product}",
            self.embedding.len()
        );
        ensure!(
            !self.heads.is_empty(),
            DimensionMismatch,
            "propose_k: the parallel head has no per-position heads"
        );
        for (j, head) in self.heads.iter().enumerate() {
            ensure!(
                head.len() == product,
                DimensionMismatch,
                "propose_k: head {j} has {} floats, expected vocab*hidden = {product}",
                head.len()
            );
        }

        // One shared-trunk pass for the whole block.
        let start = anchor_token as usize * cfg.hidden;
        let emb = &self.embedding[start..start + cfg.hidden];
        let shared = self.trunk.forward_shared(hidden, emb)?;

        let mut out = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            let mut hdepth = shared.clone();
            rmsnorm(&mut hdepth, &self.trunk.depth_norm, MTP_RMS_EPS);
            let logits = matvec(head, &hdepth, cfg.vocab, cfg.hidden)?;
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                Numerical,
                "propose_k: parallel head produced non-finite logits"
            );
            let idx = argmax(&logits).ok_or_else(|| {
                Error::Internal("propose_k: parallel head produced empty logits".into())
            })?;
            let mut probs = logits.clone();
            softmax_inplace(&mut probs);
            out.push(crate::draft::DraftToken {
                token: idx as u32,
                confidence: probs[idx],
                logits,
            });
        }
        Ok(out)
    }
}

impl crate::draft::DraftModel for ParallelDraftHead {
    /// The chain-mode fallback: head 0 drafting one position (the
    /// least-conditioned single-step proposal).
    fn draft_step(&mut self, last_token: u32, hidden: &[f32]) -> Result<crate::draft::DraftToken> {
        let mut all = self.propose_k(last_token, hidden)?;
        ensure!(!all.is_empty(), Internal, "propose_k returned no tokens");
        Ok(all.remove(0))
    }

    /// The real one-pass proposal: `k` tokens from the shared state. `k`
    /// must not exceed the head count (the heads are the checkpoint's
    /// position budget).
    fn draft_parallel(
        &mut self,
        anchor_token: u32,
        anchor_hidden: &[f32],
        k: usize,
    ) -> Result<Vec<crate::draft::DraftToken>> {
        ensure!(
            k >= 1 && k <= self.heads.len(),
            InvalidArgument,
            "draft_parallel: k must be in [1, {}] (got {k})",
            self.heads.len()
        );
        let mut out = self.propose_k(anchor_token, anchor_hidden)?;
        out.truncate(k);
        Ok(out)
    }

    fn config(&self) -> &MtpConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft::DraftModel;
    use crate::NextNetDraft;

    fn cfg() -> MtpConfig {
        MtpConfig {
            hidden: 8,
            vocab: 12,
            draft_len: 4,
        }
    }

    #[test]
    fn one_pass_proposes_k_valid_deterministic_tokens() {
        let mut rng = Philox::new(0xEAA1, 7);
        let head = ParallelDraftHead::from_config(&cfg(), 4, &mut rng);
        let h: Vec<f32> = (0..8).map(|i| (i as f32) * 0.2 - 0.7).collect();
        let a = head.propose_k(3, &h).unwrap();
        let b = head.propose_k(3, &h).unwrap();
        assert_eq!(a.len(), 4);
        assert_eq!(b.len(), 4);
        for (j, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.token, y.token, "head {j} must be deterministic");
            assert_eq!(x.logits, y.logits);
            assert!((x.token as usize) < 12);
            assert!(x.confidence > 0.0 && x.confidence <= 1.0 + 1e-5);
            assert!(x.logits.iter().all(|v| v.is_finite()));
            // Token == argmax (ties -> lowest id).
            assert_eq!(x.token as usize, argmax(&x.logits).unwrap());
        }
        // One shared-trunk pass, k distinct heads: at least one head
        // disagrees with another (independent heads, random init).
        assert!(
            a.iter()
                .map(|d| d.token)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                > 1
                || a.iter()
                    .zip(a.iter().skip(1))
                    .any(|(x, y)| x.logits != y.logits),
            "per-position heads must differ"
        );
        // Validation.
        assert!(head.propose_k(12, &h).is_err()); // token == vocab
        assert!(head.propose_k(3, &h[..7]).is_err()); // hidden len
    }

    #[test]
    fn trait_default_impl_preserves_chain_semantics() {
        // The default `draft_parallel` on the NEXTN chain drafter is
        // exactly k chained draft_step calls from the anchor — the
        // P-EAGLE-compatibility golden every existing drafter relies on.
        let mut rng = Philox::new(0xEAA2, 3);
        let mut chain: NextNetDraft = NextNetDraft::from_config(&cfg(), &mut rng);
        let h: Vec<f32> = (0..8).map(|i| (i as f32) * 0.15 - 0.5).collect();
        let got = DraftModel::draft_parallel(&mut chain, 5, &h, 4).unwrap();
        // Manual chain from the same anchor hidden state (the offline
        // DSpark drafting contract: every step conditions on the anchor
        // hidden + the last proposed token).
        let mut want = Vec::new();
        let mut last = 5u32;
        for _ in 0..4 {
            let d = chain.draft_step(last, &h).unwrap();
            last = d.token;
            want.push(d);
        }
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.token, w.token);
            assert_eq!(g.confidence, w.confidence);
            assert_eq!(g.logits, w.logits);
        }
        // k bounds.
        assert!(DraftModel::draft_parallel(&mut chain, 5, &h, 0).is_err());
    }

    #[test]
    fn parallel_trait_impl_and_k_bounds() {
        let mut rng = Philox::new(0xEAA3, 5);
        let mut head = ParallelDraftHead::from_config(&cfg(), 3, &mut rng);
        let h = vec![0.1f32; 8];
        let out = DraftModel::draft_parallel(&mut head, 2, &h, 2).unwrap();
        assert_eq!(out.len(), 2);
        // Narrowing k truncates the one-pass proposal.
        let full = head.propose_k(2, &h).unwrap();
        assert_eq!(out[0].token, full[0].token);
        assert_eq!(out[1].token, full[1].token);
        // Widening past the head count is rejected.
        assert!(DraftModel::draft_parallel(&mut head, 2, &h, 4).is_err());
        // The chain-mode fallback drafts from head 0.
        let step = head.draft_step(2, &h).unwrap();
        assert_eq!(step.token, full[0].token);
        assert_eq!(head.config().vocab, 12);
    }

    #[test]
    fn from_config_clamps_head_count() {
        let mut rng = Philox::new(0xEAA4, 1);
        let head = ParallelDraftHead::from_config(&cfg(), 0, &mut rng);
        assert_eq!(head.heads.len(), 1); // clamped to 1
        let head = ParallelDraftHead::from_config(&cfg(), MAX_PARALLEL_HEADS + 4, &mut rng);
        assert_eq!(head.heads.len(), MAX_PARALLEL_HEADS);
    }
}
