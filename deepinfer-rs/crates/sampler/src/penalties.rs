//! OpenAI-style sampling penalties and logit bias (the host reference).
//!
//! The pipeline filters (`temperature` / `top-k` / `top-p` / `min-p`) are
//! pure functions of one logits row; the penalties are **not** — they
//! depend on the request's full prompt+output token history. This module
//! owns that history and rewrites the logits row **before** the
//! [`crate::pipeline::Sampler`] runs:
//!
//! `logit_bias -> repetition -> presence -> frequency`
//!
//! (bias first, the OpenAI order; then the multiplicative HuggingFace
//! repetition penalty; then the two additive OpenAI penalties). Every
//! transformation is per-element scalar arithmetic over the same `f32`
//! values in token-id order, so the result is a pure function of
//! `(logits, params, history)` — batch-invariant by construction, exactly
//! like the sampler itself.
//!
//! The engine applies the tracker on the host logits path; the device
//! sampling path (which never materializes logits on the host) routes
//! penalized requests through that host path — the same split grammar
//! masks use. A device-side penalty kernel is the tracked follow-up
//! (see `docs/NEXT-UPGRADES.md`).

use std::collections::HashMap;

use crate::params::SamplingParams;

/// Per-request token history for the sampling penalties.
///
/// Counts cover the prompt **and** every emitted output token (the vLLM
/// default); a speculative-decoding rollback truncates the history so
/// rejected tails stop being penalized — deterministically, because the
/// history is rebuilt from the truncated token list (never decremented).
#[derive(Debug, Clone)]
pub struct PenaltyTracker {
    /// Full token history (prompt followed by output tokens).
    history: Vec<u32>,
    /// `history` histogram: token id -> occurrence count.
    counts: HashMap<u32, u32>,
}

impl PenaltyTracker {
    /// A fresh tracker (no history). `vocab` is reserved for size
    /// hinting only.
    pub fn new(_vocab: usize) -> PenaltyTracker {
        PenaltyTracker {
            history: Vec::new(),
            counts: HashMap::new(),
        }
    }

    /// Records the request's prompt (call once, before generation).
    pub fn observe_prompt(&mut self, prompt: &[u32]) {
        for &t in prompt {
            self.observe(t);
        }
    }

    /// Records one emitted (or accepted) output token.
    pub fn observe(&mut self, tok: u32) {
        self.history.push(tok);
        *self.counts.entry(tok).or_insert(0) += 1;
    }

    /// Truncates the history to its first `len` tokens (a
    /// speculative-decoding rollback) and rebuilds the histogram —
    /// rejection is exact, never incremental.
    pub fn rollback_to(&mut self, len: usize) {
        let len = len.min(self.history.len());
        self.history.truncate(len);
        let mut counts = HashMap::with_capacity(self.counts.len());
        for &t in &self.history {
            *counts.entry(t).or_insert(0) += 1;
        }
        self.counts = counts;
    }

    /// The number of recorded tokens (prompt + output).
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Whether no token is recorded yet.
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// Occurrences of `tok` in the history (0 when unseen).
    pub fn count(&self, tok: u32) -> u32 {
        self.counts.get(&tok).copied().unwrap_or(0)
    }

    /// Applies `params`' penalties and logit bias to `logits` in place,
    /// in the fixed documented order. Tokens the request never emitted
    /// are untouched. Idempotent per (logits, params, history) pair.
    pub fn apply(&self, params: &SamplingParams, logits: &mut [f32]) {
        // 1. logit_bias (OpenAI order: bias the raw logits first).
        for &(id, bias) in &params.logit_bias {
            let i = id as usize;
            if i < logits.len() {
                logits[i] += bias;
            }
        }
        let seen = |i: usize| self.counts.get(&(i as u32)).copied().unwrap_or(0);
        // 2. HuggingFace repetition penalty (multiplicative; 1.0 = off).
        let rp = params.repetition_penalty;
        if rp != 1.0 {
            for (i, lg) in logits.iter_mut().enumerate() {
                if seen(i) > 0 {
                    *lg = if *lg > 0.0 { *lg / rp } else { *lg * rp };
                }
            }
        }
        // 3. OpenAI presence penalty (flat, once per seen token).
        let pp = params.presence_penalty;
        if pp != 0.0 {
            for (i, lg) in logits.iter_mut().enumerate() {
                if seen(i) > 0 {
                    *lg -= pp;
                }
            }
        }
        // 4. OpenAI frequency penalty (linear in the occurrence count).
        let fp = params.frequency_penalty;
        if fp != 0.0 {
            for (i, lg) in logits.iter_mut().enumerate() {
                let n = seen(i);
                if n > 0 {
                    *lg -= fp * n as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> SamplingParams {
        SamplingParams::default()
    }

    #[test]
    fn empty_tracker_is_identity() {
        let mut lg = vec![1.0, -2.0, 3.5, 0.0];
        let before = lg.clone();
        PenaltyTracker::new(4).apply(&params(), &mut lg);
        assert_eq!(lg, before);
    }

    #[test]
    fn logit_bias_applies_first() {
        let mut lg = vec![1.0f32; 4];
        let p = SamplingParams {
            logit_bias: vec![(1, 2.0), (3, -0.5)],
            ..params()
        };
        PenaltyTracker::new(4).apply(&p, &mut lg);
        assert_eq!(lg, vec![1.0, 3.0, 1.0, 0.5]);
        // Out-of-range ids are skipped (validation rejects them anyway).
        let p = SamplingParams {
            logit_bias: vec![(99, 5.0), (0, 1.0)],
            ..params()
        };
        let mut lg = vec![0.0f32; 2];
        PenaltyTracker::new(2).apply(&p, &mut lg);
        assert_eq!(lg, vec![1.0, 0.0]);
    }

    #[test]
    fn presence_and_frequency_math() {
        let mut t = PenaltyTracker::new(8);
        t.observe_prompt(&[0, 1, 1]); // token 1 seen twice
        t.observe(2);
        let p = SamplingParams {
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..params()
        };
        let mut lg = vec![1.0f32; 4];
        t.apply(&p, &mut lg);
        // unseen: 1.0; token0 (1x): 1.0 - 0.5 - 0.25;
        // token1 (2x): 1.0 - 0.5 - 0.5; token2 (1x): 1.0 - 0.5 - 0.25.
        assert_eq!(lg, vec![0.25, 0.0, 0.25, 1.0]);
    }

    #[test]
    fn repetition_penalty_sign_rule() {
        let mut t = PenaltyTracker::new(4);
        t.observe_prompt(&[0, 1]);
        let p = SamplingParams {
            repetition_penalty: 2.0,
            ..params()
        };
        let mut lg = vec![4.0f32, -4.0, 5.0, -5.0];
        t.apply(&p, &mut lg);
        // positive seen -> divide; negative seen -> multiply; unseen raw.
        assert_eq!(lg, vec![2.0, -8.0, 5.0, -5.0]);
    }

    #[test]
    fn combined_order_is_fixed() {
        // bias, then repetition, then presence/frequency — one hand case.
        let mut t = PenaltyTracker::new(4);
        t.observe_prompt(&[0]);
        let p = SamplingParams {
            logit_bias: vec![(0, 1.0)],
            repetition_penalty: 2.0,
            presence_penalty: 1.0,
            frequency_penalty: 1.0,
            ..params()
        };
        let mut lg = vec![3.0f32, 0.0, 0.0, 0.0];
        t.apply(&p, &mut lg);
        // 3 + 1 (bias) = 4; seen -> /2 = 2; -1 presence -1 frequency = 0.
        assert_eq!(lg[0], 0.0f32);
        assert_eq!(lg[1], 0.0);
    }

    #[test]
    fn rollback_truncates_exactly() {
        let mut t = PenaltyTracker::new(8);
        t.observe_prompt(&[0, 1, 2]);
        t.observe(3);
        assert_eq!(t.len(), 4);
        assert_eq!(t.count(3), 1);
        t.rollback_to(3); // drop the speculative token 3
        assert_eq!(t.len(), 3);
        assert_eq!(t.count(3), 0);
        assert_eq!(t.count(2), 1);
        // Counts fully rebuilt from the truncated history.
        t.rollback_to(1);
        assert_eq!(t.count(1), 0);
        assert_eq!(t.count(0), 1);
        assert!(t.len() == 1);
    }

    #[test]
    fn deterministic_across_runs() {
        let mut t = PenaltyTracker::new(64);
        t.observe_prompt(&(0..32).map(|i| (i * 7) % 13).collect::<Vec<_>>());
        let p = SamplingParams {
            presence_penalty: 0.3,
            frequency_penalty: 0.2,
            repetition_penalty: 1.1,
            logit_bias: vec![(5, 0.75), (9, -0.25)],
            ..params()
        };
        let raw: Vec<f32> = (0..64).map(|i| ((i * 13) as f32 * 0.37) - 1.5).collect();
        let mut a = raw.clone();
        let mut b = raw.clone();
        t.apply(&p, &mut a);
        t.apply(&p, &mut b);
        assert_eq!(a, b);
        // Bit-identical to a freshly rebuilt tracker with the same history.
        let mut t2 = PenaltyTracker::new(64);
        t2.observe_prompt(&(0..32).map(|i| (i * 7) % 13).collect::<Vec<_>>());
        let mut c = raw;
        t2.apply(&p, &mut c);
        assert_eq!(b, c);
    }
}
