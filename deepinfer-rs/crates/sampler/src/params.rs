//! Sampling parameters — the DeepInfer `SamplingParams` contract.
//!
//! Mirrors the parameter set of DeepInfer's deterministic sampling layer
//! (upstream README: "deterministic sampling" / "batch-invariant
//! inference"): vLLM-style `temperature` / `top_p` / `top_k` / `min_p`
//! filters plus a per-sequence `seq_seed` that seeds a Philox stream keyed
//! by the sequence id (see [`crate::pipeline::Sampler::seq_rng`]).
//! `so_args` carries a structured-output constraint; the grammar itself
//! lives in `deepinfer-grammar`, which defines its own copy of
//! [`SchemaType`] / [`StructuredOutputArgs`] — the runtime converts
//! between the two so the crates stay decoupled (no dependency cycle).
//!
//! Two parameter groups are *not* applied by [`crate::pipeline::Sampler`]
//! itself because they depend on the request's token history, which the
//! sampler never sees:
//!
//! * the OpenAI-style penalties (`presence_penalty`,
//!   `frequency_penalty`, `repetition_penalty`) and `logit_bias`, applied
//!   by [`crate::penalties::PenaltyTracker`] **before** the sampling
//!   pipeline;
//! * the `logprobs` / `top_logprobs` routing flags, consumed by the
//!   serving engine to pick the host-side distribution path (see
//!   [`crate::pipeline::Sampler::sample_with_info`]).

use deepinfer_core::{ensure, Result};

/// The grammar formalism of a structured-output constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaType {
    /// Regular expression (full-match semantics).
    Regex,
    /// JSON Schema document.
    Json,
    /// xgrammar-style EBNF grammar.
    Ebnf,
}

/// A structured-output (grammar) constraint passed alongside the sampler.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredOutputArgs {
    /// Which formalism `schema` is written in.
    pub schema_type: SchemaType,
    /// The grammar source (regex pattern, JSON Schema text, or EBNF text).
    pub schema: String,
}

/// Deterministic sampling parameters for one request.
///
/// Defaults: `temperature` 1.0, `top_p` 1.0 (off), `top_k` 0 (off),
/// `min_p` 0.0 (off), `seq_seed` `None`, `so_args` `None`,
/// `max_tokens` 64, all penalties off (`presence_penalty` 0,
/// `frequency_penalty` 0, `repetition_penalty` 1.0, `logit_bias`
/// empty), `logprobs` off, `top_logprobs` 0 — i.e. plain temperature-1
/// categorical sampling.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Softmax temperature. `0` — or any magnitude below
    /// [`crate::pipeline::GREEDY_TEMPERATURE_EPS`] — selects greedy
    /// argmax decoding (ties → lowest token id, no RNG consumed). Must be
    /// finite and `>= 0`.
    pub temperature: f32,
    /// Nucleus (top-p) cutoff: keep the smallest descending-probability
    /// prefix whose cumulative mass is `>= top_p`. `1` disables the
    /// filter. Must lie in `(0, 1]`.
    pub top_p: f32,
    /// Top-k cutoff: keep the `k` highest-probability tokens (ties →
    /// lower token id). `0` disables the filter. Must not exceed the
    /// vocabulary size.
    pub top_k: usize,
    /// Min-p cutoff: drop tokens whose probability is below
    /// `min_p * max_prob`. `0` disables the filter. Must lie in `[0, 1]`.
    pub min_p: f32,
    /// Per-sequence seed for the deterministic Philox stream. `None`
    /// derives a stable seed from the sequence id (see
    /// [`crate::pipeline::Sampler::seq_rng`]).
    pub seq_seed: Option<u64>,
    /// Optional structured-output (grammar) constraint; the sampler only
    /// validates that it is well-formed, the runtime turns it into a
    /// [`deepinfer_core::mask::TokenMask`].
    pub so_args: Option<StructuredOutputArgs>,
    /// Maximum number of tokens to generate for the request (`>= 1`).
    pub max_tokens: usize,
    /// OpenAI presence penalty, applied by
    /// [`crate::penalties::PenaltyTracker`]: any token seen at least once
    /// in the request's prompt+output history has its logit reduced by
    /// this amount. `0` disables. Must lie in `[-2.0, 2.0]`.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty, applied by
    /// [`crate::penalties::PenaltyTracker`]: a token seen `n` times in
    /// the request's history has its logit reduced by
    /// `frequency_penalty * n`. `0` disables. Must lie in `[-2.0, 2.0]`.
    pub frequency_penalty: f32,
    /// HuggingFace-style repetition penalty, applied by
    /// [`crate::penalties::PenaltyTracker`]: a seen token's logit is
    /// divided by this value when positive and multiplied by it when
    /// negative. `1.0` disables. Must lie in `(0.0, 2.0]`.
    pub repetition_penalty: f32,
    /// Sparse logit bias `{token id -> bias}` applied by
    /// [`crate::penalties::PenaltyTracker`] **before** the penalties (the
    /// OpenAI order). Empty disables. Ids must be `< vocab`, biases
    /// finite (the server additionally caps the magnitude at 100).
    pub logit_bias: Vec<(u32, f32)>,
    /// Routing flag: the serving engine reports per-token log
    /// probabilities (see
    /// [`crate::pipeline::Sampler::sample_with_info`]). The sampling
    /// pipeline itself ignores it. Defaults to `false`.
    pub logprobs: bool,
    /// How many runner-up tokens accompany each `logprobs` entry (0 = none;
    /// OpenAI caps this at 20). Requires `logprobs = true`.
    pub top_logprobs: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seq_seed: None,
            so_args: None,
            max_tokens: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: Vec::new(),
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

impl SamplingParams {
    /// Validates parameter ranges against a vocabulary of size `vocab`.
    ///
    /// Rejects: non-positive vocab; non-finite or negative `temperature`;
    /// `top_p` outside `(0, 1]`; `top_k > vocab`; `min_p` outside `[0, 1]`;
    /// `max_tokens < 1`; an empty (whitespace-only) structured-output
    /// schema; `presence_penalty` / `frequency_penalty` outside
    /// `[-2.0, 2.0]`; `repetition_penalty` outside `(0.0, 2.0]`;
    /// `logit_bias` ids `>= vocab`, non-finite biases or more than 300
    /// entries; `top_logprobs > 20` or `> 0` without `logprobs`.
    pub fn validate(&self, vocab: usize) -> Result<()> {
        ensure!(
            vocab >= 1,
            InvalidArgument,
            "validate: vocabulary size must be >= 1 (got {vocab})"
        );
        let t = self.temperature;
        ensure!(
            t.is_finite(),
            OutOfRange,
            "validate: temperature must be finite (got {t})"
        );
        ensure!(
            t >= 0.0,
            OutOfRange,
            "validate: temperature must be >= 0 (got {t}); 0 selects greedy decoding"
        );
        let p = self.top_p;
        ensure!(
            p.is_finite() && p > 0.0 && p <= 1.0,
            OutOfRange,
            "validate: top_p must lie in (0, 1] (got {p})"
        );
        ensure!(
            self.top_k <= vocab,
            OutOfRange,
            "validate: top_k ({}) must not exceed the vocabulary size ({vocab})",
            self.top_k
        );
        let m = self.min_p;
        ensure!(
            m.is_finite() && (0.0..=1.0).contains(&m),
            OutOfRange,
            "validate: min_p must lie in [0, 1] (got {m})"
        );
        ensure!(
            self.max_tokens >= 1,
            OutOfRange,
            "validate: max_tokens must be >= 1 (got {})",
            self.max_tokens
        );
        if let Some(so) = &self.so_args {
            ensure!(
                !so.schema.trim().is_empty(),
                InvalidArgument,
                "validate: structured-output schema must be a non-empty string"
            );
        }
        for (name, v) in [
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            ensure!(
                v.is_finite() && (-2.0..=2.0).contains(&v),
                OutOfRange,
                "validate: {name} must lie in [-2.0, 2.0] (got {v})"
            );
        }
        let rp = self.repetition_penalty;
        ensure!(
            rp.is_finite() && rp > 0.0 && rp <= 2.0,
            OutOfRange,
            "validate: repetition_penalty must lie in (0.0, 2.0] (got {rp})"
        );
        ensure!(
            self.logit_bias.len() <= 300,
            InvalidArgument,
            "validate: logit_bias supports at most 300 entries (got {})",
            self.logit_bias.len()
        );
        for &(id, bias) in &self.logit_bias {
            ensure!(
                (id as usize) < vocab,
                OutOfRange,
                "validate: logit_bias token id {id} outside the vocabulary ({vocab})"
            );
            ensure!(
                bias.is_finite(),
                OutOfRange,
                "validate: logit_bias for token {id} must be finite (got {bias})"
            );
        }
        ensure!(
            self.top_logprobs <= 20,
            OutOfRange,
            "validate: top_logprobs must not exceed 20 (got {})",
            self.top_logprobs
        );
        ensure!(
            self.top_logprobs == 0 || self.logprobs,
            InvalidArgument,
            "validate: top_logprobs requires logprobs = true"
        );
        Ok(())
    }

    /// Whether any penalty or bias is configured (i.e. whether a
    /// [`crate::penalties::PenaltyTracker`] would modify the logits).
    pub fn penalties_active(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
            || !self.logit_bias.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_params_match_spec() {
        let p = SamplingParams::default();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.top_k, 0);
        assert_eq!(p.min_p, 0.0);
        assert_eq!(p.seq_seed, None);
        assert_eq!(p.so_args, None);
        assert_eq!(p.max_tokens, 64);
        assert_eq!(p.presence_penalty, 0.0);
        assert_eq!(p.frequency_penalty, 0.0);
        assert_eq!(p.repetition_penalty, 1.0);
        assert!(p.logit_bias.is_empty());
        assert!(!p.logprobs);
        assert_eq!(p.top_logprobs, 0);
        assert!(!p.penalties_active());
        assert!(p.validate(128).is_ok());
    }

    #[test]
    fn validate_accepts_boundary_values() {
        // temperature 0 (greedy), top_p exactly 1 (off), top_k == vocab,
        // min_p 0 and 1 are all legal.
        let p = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 128,
            min_p: 1.0,
            max_tokens: 1,
            ..SamplingParams::default()
        };
        assert!(p.validate(128).is_ok());
        let p = SamplingParams {
            min_p: 0.0,
            top_p: f32::MIN_POSITIVE,
            ..SamplingParams::default()
        };
        assert!(p.validate(128).is_ok());
    }

    #[test]
    fn validate_rejects_bad_params() {
        let base = SamplingParams::default();
        assert!(base.validate(0).is_err(), "empty vocabulary");

        for bad_temp in [-0.5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let p = SamplingParams {
                temperature: bad_temp,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "temperature {bad_temp}");
        }
        for bad_p in [0.0f32, -0.1, 1.5, f32::NAN] {
            let p = SamplingParams {
                top_p: bad_p,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "top_p {bad_p}");
        }
        let p = SamplingParams {
            top_k: 129,
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "top_k > vocab");
        for bad_m in [-0.1f32, 1.5, f32::NAN] {
            let p = SamplingParams {
                min_p: bad_m,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "min_p {bad_m}");
        }
        let p = SamplingParams {
            max_tokens: 0,
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "max_tokens 0");

        let p = SamplingParams {
            so_args: Some(StructuredOutputArgs {
                schema_type: SchemaType::Regex,
                schema: "   ".to_string(),
            }),
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "blank schema");
        let p = SamplingParams {
            so_args: Some(StructuredOutputArgs {
                schema_type: SchemaType::Ebnf,
                schema: "root ::= \"ok\";".to_string(),
            }),
            ..base
        };
        assert!(p.validate(128).is_ok(), "valid schema");
    }

    #[test]
    fn validate_rejects_bad_penalties() {
        let base = SamplingParams::default();
        for bad in [-2.5f32, 2.5, f32::NAN] {
            let p = SamplingParams {
                presence_penalty: bad,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "presence {bad}");
            let p = SamplingParams {
                frequency_penalty: bad,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "frequency {bad}");
        }
        for bad in [0.0f32, -0.5, 2.5, f32::NAN] {
            let p = SamplingParams {
                repetition_penalty: bad,
                ..base.clone()
            };
            assert!(p.validate(128).is_err(), "repetition {bad}");
        }
        // Boundaries are legal.
        for ok in [-2.0f32, 2.0, 0.0] {
            let p = SamplingParams {
                presence_penalty: ok,
                frequency_penalty: ok,
                ..base.clone()
            };
            assert!(p.validate(128).is_ok(), "boundary {ok}");
        }
        let p = SamplingParams {
            repetition_penalty: 2.0,
            ..base.clone()
        };
        assert!(p.validate(128).is_ok());
    }

    #[test]
    fn validate_rejects_bad_logit_bias() {
        let base = SamplingParams::default();
        let p = SamplingParams {
            logit_bias: vec![(200, 1.0)],
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "id >= vocab");
        let p = SamplingParams {
            logit_bias: vec![(5, f32::NAN)],
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "non-finite bias");
        let p = SamplingParams {
            logit_bias: (0..301).map(|i| (i, 0.1)).collect(),
            ..base.clone()
        };
        assert!(p.validate(512).is_err(), "too many entries");
        let p = SamplingParams {
            logit_bias: vec![(5, 3.5), (7, -1.25)],
            ..base.clone()
        };
        assert!(p.validate(128).is_ok());
        assert!(p.penalties_active());
    }

    #[test]
    fn validate_rejects_bad_logprob_flags() {
        let base = SamplingParams::default();
        let p = SamplingParams {
            top_logprobs: 21,
            logprobs: true,
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "top_logprobs > 20");
        let p = SamplingParams {
            top_logprobs: 4,
            ..base.clone()
        };
        assert!(p.validate(128).is_err(), "top_logprobs without logprobs");
        let p = SamplingParams {
            top_logprobs: 4,
            logprobs: true,
            ..base
        };
        assert!(p.validate(128).is_ok());
    }
}
