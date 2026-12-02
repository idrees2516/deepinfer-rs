//! YOCO decoder layout and SWA bounded-replay planning.
//!
//! YOCO ("You Only Cache Once", Sun et al., arXiv:2405.05254) splits the
//! decoder into self-attention layers (each with its own sliding-window
//! KV) and cross-attention layers that read a single encoder-side KV cache
//! — so prefill of the decoder half only needs a bounded suffix of the
//! prompt. The DeepInfer env contract exposes this as
//! `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` (`full` / `compact`) and
//! `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` (V4.1 default 140): in compact
//! mode only the last `keep_tokens` prompt tokens are replayed, and
//! `keep_tokens` must cover the SWA window plus MTP backtracking headroom.
//!
//! The state-cache side of that contract (upstream commit `7008148`,
//! `deepinfer/worker/cache_engine.py`) is ported here as pure sizing
//! policy: the rollback reserve is no longer the raw
//! `DEEPINFER_MAX_BACKTRACKING_TOKENS` value but
//! [`runtime_backtracking_tokens`] ("reserve rollback history for two
//! target rounds and one draft round at the model's maximum width"), the
//! compress ring is sized [`compress_ring_size`] = `ratio + backtracking -
//! 1` (previously `ratio + max(0, env - 1)`), and no SWA layer is dropped
//! while the YOCO truncation mode is off
//! ([`is_dropped_swa_layer`]).

use deepinfer_core::env::{Env, YocoTruncationMode};
use deepinfer_core::{ensure, Error, Result};

/// YOCO decoder layer layout (self- vs cross-attention split).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YocoLayout {
    /// Number of self-attention decoder layers (each keeps its own SWA KV).
    pub self_layers: usize,
    /// Number of cross-attention decoder layers (reading the shared
    /// encoder-side KV cache).
    pub cross_layers: usize,
}

impl YocoLayout {
    /// Total number of decoder layers (saturating — never panics).
    pub fn total(&self) -> usize {
        self.self_layers.saturating_add(self.cross_layers)
    }
}

/// Sliding-window attention configuration for the YOCO decoder half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaConfig {
    /// SWA window size (number of retained key/value rows).
    pub window: usize,
    /// MTP backtracking headroom (draft tokens that may be rolled back).
    ///
    /// This is the *planner's* raw headroom; the state cache's runtime
    /// rollback reserve is **not** the raw
    /// `DEEPINFER_MAX_BACKTRACKING_TOKENS` value — see
    /// [`runtime_backtracking_tokens`] (upstream `7008148`,
    /// `cache_engine.py`).
    pub max_backtrack: usize,
    /// Retained prompt suffix length in compact mode (V4.1 default 140).
    pub keep_tokens: usize,
    /// Prefill truncation mode (`Full` or `Compact`).
    pub mode: YocoTruncationMode,
}

impl SwaConfig {
    /// Builds the config from the DeepInfer environment contract: the
    /// window and backtracking headroom come from the caller, while
    /// `keep_tokens` and the truncation mode are read from `env`
    /// (`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` /
    /// `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE`).
    pub fn from_env(env: &Env, window: usize, max_backtrack: usize) -> SwaConfig {
        SwaConfig {
            window,
            max_backtrack,
            keep_tokens: env.yoco_prefill_keep_tokens,
            mode: env.yoco_prefill_truncation_mode,
        }
    }

    /// Validates the configuration.
    ///
    /// * `window >= 1` and `keep_tokens >= 1` always;
    /// * in `Compact` mode, `keep_tokens >= window + max_backtrack` — the
    ///   replayed suffix must cover the SWA window plus MTP backtracking
    ///   headroom (`Err` otherwise).
    ///
    /// `Full` mode imposes no window/keep relation beyond the two lower
    /// bounds.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.window >= 1,
            InvalidArgument,
            "SWA window must be >= 1 (got {})",
            self.window
        );
        ensure!(
            self.keep_tokens >= 1,
            InvalidArgument,
            "keep_tokens must be >= 1 (got {})",
            self.keep_tokens
        );
        if self.mode == YocoTruncationMode::Compact {
            match self.window.checked_add(self.max_backtrack) {
                Some(need) => {
                    ensure!(
                        self.keep_tokens >= need,
                        InvalidArgument,
                        "compact mode requires keep_tokens ({}) >= window + max_backtrack ({})",
                        self.keep_tokens,
                        need
                    );
                }
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "window ({}) + max_backtrack ({}) overflows usize",
                        self.window, self.max_backtrack
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The runtime rollback reserve, mirroring upstream commit `7008148`
/// (`deepinfer/worker/cache_engine.py`): the state cache reserves
/// `max(business_limit, 3 * max_nextn + 1)` rows of rollback history when
/// MTP/nextn decoding is enabled — upstream's comment: "reserve rollback
/// history for two target rounds and one draft round at the model's
/// maximum width" — and `max(business_limit, 1)` when it is not, so even
/// non-speculative sequences keep one row of rollback headroom.
///
/// The business limit is `DEEPINFER_MAX_BACKTRACKING_TOKENS` (default 0)
/// and `max_nextn` is `DEEPINFER_USE_NEXTN_DECODE` (0 disables MTP);
/// [`runtime_backtracking_tokens_from_env`] derives the reserve from the
/// parsed env contract.
///
/// The arithmetic saturates instead of panicking (the env contract bounds
/// both inputs — nextn to `[0, 64]`, the limit to `[0, 1<<20]` — so
/// saturation is unreachable from the env path).
pub fn runtime_backtracking_tokens(business_limit: usize, max_nextn: usize) -> usize {
    std::cmp::max(
        business_limit,
        if max_nextn > 0 {
            max_nextn.saturating_mul(3).saturating_add(1)
        } else {
            1
        },
    )
}

/// Derives the runtime rollback reserve from the DeepInfer environment
/// contract (upstream `7008148`, `deepinfer/worker/cache_engine.py`):
/// [`Env::max_backtracking_tokens`] is the *business* rollback limit and
/// [`Env::use_nextn_decode`] the model's maximum MTP draft width, combined
/// via [`runtime_backtracking_tokens`]. The reserve is therefore no
/// longer the raw env value: with MTP enabled it floors at
/// `3 * nextn + 1` rows.
///
/// [`Env::max_backtracking_tokens`]: deepinfer_core::env::Env::max_backtracking_tokens
/// [`Env::use_nextn_decode`]: deepinfer_core::env::Env::use_nextn_decode
pub fn runtime_backtracking_tokens_from_env(env: &Env) -> usize {
    runtime_backtracking_tokens(env.max_backtracking_tokens, env.use_nextn_decode)
}

/// The compressed-state ring size, mirroring upstream commit `7008148`
/// (`deepinfer/worker/cache_engine.py`): `ratio + backtracking - 1`
/// (previously `ratio + max(0, env - 1)`), where `backtracking` is the
/// runtime rollback reserve ([`runtime_backtracking_tokens`]) rather than
/// the raw env value.
///
/// The subtraction saturates: a zero-ratio, zero-reserve layout sizes an
/// empty ring, and every real reserve (which is at least 1 by
/// construction) keeps the formula exact.
pub fn compress_ring_size(ratio: usize, backtracking: usize) -> usize {
    ratio.saturating_add(backtracking).saturating_sub(1)
}

/// Whether an SWA layer's state rows may be dropped from the persisted
/// state cache, mirroring upstream commit `7008148`
/// (`deepinfer/worker/cache_engine.py::_is_dropped_swa_layer`): when the
/// YOCO prefill truncation mode is **off** ([`YocoTruncationMode::Full`])
/// no SWA layer is dropped — all SWA state is persisted — and the
/// predicate is `false` for every layer.
///
/// With truncation on ([`YocoTruncationMode::Compact`]) the compress
/// groups of `ratio` consecutive SWA layers persist only each group's
/// head layer (`layer % ratio == 0`); the remaining layers are dropped
/// and recomputed from the ring. A `ratio` of 0 or 1 compresses nothing,
/// so nothing is dropped either.
pub fn is_dropped_swa_layer(layer: usize, ratio: usize, mode: YocoTruncationMode) -> bool {
    if mode == YocoTruncationMode::Full || ratio <= 1 {
        // Truncation disabled: all SWA is persisted (upstream 7008148).
        return false;
    }
    layer % ratio != 0
}

/// Prefill replay plan: which suffix of the prompt must be processed by
/// the YOCO decoder half.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayPlan {
    /// Full prompt length.
    pub full_len: usize,
    /// Index of the first replayed prompt token (`0` in full mode;
    /// `full_len - keep_tokens` in compact mode).
    pub replay_start: usize,
}

impl ReplayPlan {
    /// Number of tokens the decoder half must process
    /// (`full_len - replay_start`, saturating for hand-built plans).
    pub fn replay_len(&self) -> usize {
        self.full_len.saturating_sub(self.replay_start)
    }
}

/// Bounded-replay planner for YOCO prefill.
#[derive(Debug, Clone)]
pub struct BoundedReplayPlanner {
    config: SwaConfig,
}

impl BoundedReplayPlanner {
    /// Creates a planner after validating `config`
    /// ([`SwaConfig::validate`]).
    pub fn new(config: SwaConfig) -> Result<Self> {
        config.validate()?;
        Ok(BoundedReplayPlanner { config })
    }

    /// Plans the decoder-half prefill of a prompt of `prompt_len` tokens.
    ///
    /// * `Full` mode: replay everything (`replay_start = 0`).
    /// * `Compact` mode: replay only `[len - keep_tokens, len)`
    ///   (`replay_start = len.saturating_sub(keep_tokens)`).
    pub fn plan_prefill(&self, prompt_len: usize) -> ReplayPlan {
        let replay_start = match self.config.mode {
            YocoTruncationMode::Full => 0,
            YocoTruncationMode::Compact => prompt_len.saturating_sub(self.config.keep_tokens),
        };
        ReplayPlan {
            full_len: prompt_len,
            replay_start,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::prop;

    fn cfg(window: usize, backtrack: usize, keep: usize, mode: YocoTruncationMode) -> SwaConfig {
        SwaConfig {
            window,
            max_backtrack: backtrack,
            keep_tokens: keep,
            mode,
        }
    }

    #[test]
    fn yoco_layout_total() {
        let y = YocoLayout {
            self_layers: 12,
            cross_layers: 20,
        };
        assert_eq!(y.total(), 32);
        assert_eq!(
            YocoLayout {
                self_layers: 0,
                cross_layers: 0
            }
            .total(),
            0
        );
        // Saturating, never panics.
        assert_eq!(
            YocoLayout {
                self_layers: usize::MAX,
                cross_layers: 1
            }
            .total(),
            usize::MAX
        );
    }

    #[test]
    fn from_env_contract() {
        let d = Env::default();
        assert_eq!(d.yoco_prefill_keep_tokens, 140);
        assert_eq!(d.yoco_prefill_truncation_mode, YocoTruncationMode::Full);
        let c = SwaConfig::from_env(&d, 128, 12);
        assert_eq!(c, cfg(128, 12, 140, YocoTruncationMode::Full));

        let rep = Env::from_lookup(|k| {
            if k == "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE" {
                Some("compact".to_string())
            } else if k == "DEEPINFER_YOCO_PREFILL_KEEP_TOKENS" {
                Some("200".to_string())
            } else {
                None
            }
        });
        let c2 = SwaConfig::from_env(&rep.env, 128, 12);
        assert_eq!(c2, cfg(128, 12, 200, YocoTruncationMode::Compact));
    }

    #[test]
    fn validate_accepts_and_rejects() {
        // Full mode: only the two lower bounds.
        assert!(cfg(128, 12, 1, YocoTruncationMode::Full).validate().is_ok());
        assert!(cfg(10_000, 500, 3, YocoTruncationMode::Full)
            .validate()
            .is_ok());
        // Compact mode: keep >= window + backtrack (boundary inclusive).
        assert!(cfg(128, 12, 140, YocoTruncationMode::Compact)
            .validate()
            .is_ok());
        assert!(cfg(128, 12, 139, YocoTruncationMode::Compact)
            .validate()
            .is_err());
        assert!(cfg(200, 10, 140, YocoTruncationMode::Compact)
            .validate()
            .is_err());
        // Lower bounds.
        assert!(cfg(0, 0, 10, YocoTruncationMode::Full).validate().is_err());
        assert!(cfg(128, 0, 0, YocoTruncationMode::Full).validate().is_err());
        // Overflow of window + backtrack cannot be covered by any keep_tokens.
        assert!(cfg(usize::MAX, 1, usize::MAX, YocoTruncationMode::Compact)
            .validate()
            .is_err());
    }

    #[test]
    fn planner_modes() {
        let full = BoundedReplayPlanner::new(cfg(128, 12, 140, YocoTruncationMode::Full)).unwrap();
        let p = full.plan_prefill(1000);
        assert_eq!(
            (p.full_len, p.replay_start, p.replay_len()),
            (1000, 0, 1000)
        );

        let compact =
            BoundedReplayPlanner::new(cfg(128, 12, 140, YocoTruncationMode::Compact)).unwrap();
        let p = compact.plan_prefill(1000);
        assert_eq!((p.replay_start, p.replay_len()), (860, 140));
        let short = compact.plan_prefill(50);
        assert_eq!((short.replay_start, short.replay_len()), (0, 50));
        let exact = compact.plan_prefill(140);
        assert_eq!((exact.replay_start, exact.replay_len()), (0, 140));
        let empty = compact.plan_prefill(0);
        assert_eq!((empty.replay_start, empty.replay_len()), (0, 0));

        // Invalid configs are rejected at construction.
        assert!(BoundedReplayPlanner::new(cfg(200, 10, 140, YocoTruncationMode::Compact)).is_err());
        assert!(BoundedReplayPlanner::new(cfg(0, 0, 10, YocoTruncationMode::Full)).is_err());
    }

    #[test]
    fn replay_len_saturates_for_hand_built_plans() {
        let p = ReplayPlan {
            full_len: 3,
            replay_start: 10,
        };
        assert_eq!(p.replay_len(), 0); // documented saturation
    }

    #[test]
    fn property_planner_invariants() {
        prop("swa_planner_invariants", 0x51, 120, |_i, rng| {
            let window = rng.uniform_usize(1, 200);
            let max_backtrack = rng.uniform_usize(0, 64);
            let mode = if rng.next_f32() < 0.5 {
                YocoTruncationMode::Full
            } else {
                YocoTruncationMode::Compact
            };
            let keep = rng.uniform_usize(1, 400);
            let c = cfg(window, max_backtrack, keep, mode);
            let prompt_len = rng.uniform_usize(0, 1000);
            match BoundedReplayPlanner::new(c) {
                Ok(p) => {
                    let plan = p.plan_prefill(prompt_len);
                    ensure!(plan.full_len == prompt_len, Internal, "full_len");
                    ensure!(plan.replay_start <= plan.full_len, Internal, "start <= len");
                    match mode {
                        YocoTruncationMode::Full => {
                            ensure!(plan.replay_start == 0, Internal, "full start");
                            ensure!(plan.replay_len() == prompt_len, Internal, "full len");
                        }
                        YocoTruncationMode::Compact => {
                            ensure!(
                                plan.replay_start == prompt_len.saturating_sub(keep),
                                Internal,
                                "compact start"
                            );
                            ensure!(plan.replay_len() <= keep, Internal, "compact len <= keep");
                        }
                    }
                }
                Err(_) => {
                    // Only compact mode with keep < window + backtrack fails
                    // (values here cannot overflow usize).
                    ensure!(mode == YocoTruncationMode::Compact, Internal, "mode");
                    ensure!(keep < window + max_backtrack, Internal, "relation");
                }
            }
            Ok(())
        });
    }

    /// Upstream `7008148` (`tests/worker/test_state_cache_ops.py::
    /// test_model_nextn_state_layout`): nextn=0 → reserve =
    /// `max(business_limit, 1)`; nextn>0 → reserve =
    /// `max(business_limit, 3 * max_nextn + 1)`.
    #[test]
    fn runtime_backtracking_reserve_mirrors_upstream_layout() {
        // nextn = 0 (MTP disabled): the one-row floor wins below it.
        for limit in [0usize, 3, 20] {
            assert_eq!(
                runtime_backtracking_tokens(limit, 0),
                std::cmp::max(limit, 1),
                "limit {limit}"
            );
        }
        // nextn > 0: two target rounds and one draft round at the model's
        // maximum width.
        for limit in [0usize, 3, 20] {
            assert_eq!(
                runtime_backtracking_tokens(limit, 5),
                std::cmp::max(limit, 3 * 5 + 1),
                "limit {limit}"
            );
        }
        assert_eq!(runtime_backtracking_tokens(0, 1), 4);
        assert_eq!(runtime_backtracking_tokens(0, 64), 3 * 64 + 1);
        // A large business limit dominates the MTP floor.
        assert_eq!(runtime_backtracking_tokens(200, 5), 200);
        // Saturating, never panics on pathological inputs.
        assert_eq!(
            runtime_backtracking_tokens(usize::MAX, usize::MAX),
            usize::MAX
        );
    }

    /// The reserve derives from the env contract: the business limit and
    /// the MTP draft width, not the raw env value.
    #[test]
    fn reserve_derives_from_env_contract() {
        // Defaults: business limit 0, nextn width 5 → 3*5+1 = 16.
        assert_eq!(runtime_backtracking_tokens_from_env(&Env::default()), 16);
        let rep = Env::from_lookup(|k| {
            if k == "DEEPINFER_MAX_BACKTRACKING_TOKENS" {
                Some("20".to_string())
            } else if k == "DEEPINFER_USE_NEXTN_DECODE" {
                Some("0".to_string())
            } else {
                None
            }
        });
        assert_eq!(runtime_backtracking_tokens_from_env(&rep.env), 20);
        assert!(rep.warnings.is_empty());
    }

    /// Upstream `7008148`: the compress ring is sized
    /// `ratio + backtracking - 1` (previously `ratio + max(0, env - 1)`),
    /// with `backtracking` the runtime reserve.
    #[test]
    fn compress_ring_size_mirrors_upstream() {
        // ratio 8 + reserve 16 - 1 = 23 (the old formula with the raw env
        // value 0 sized the ring at 8 + 0 = 8).
        assert_eq!(compress_ring_size(8, 16), 23);
        // The minimum reserve (1) keeps the ring at `ratio`.
        assert_eq!(compress_ring_size(4, 1), 4);
        assert_eq!(compress_ring_size(1, 1), 1);
        // Degenerate: an empty layout sizes an empty ring (saturating).
        assert_eq!(compress_ring_size(0, 0), 0);
        // Saturated inputs stay saturated across the subtraction.
        assert_eq!(compress_ring_size(usize::MAX, usize::MAX), usize::MAX - 1);
    }

    /// Upstream `test_model_nextn_state_layout`'s "all positive widths
    /// share one layout size", adapted to our ring sizing: the ring size
    /// is a pure function of `(ratio, reserve)` — every (business limit,
    /// nextn width) pair that derives the same reserve sizes the same
    /// ring, so a pool sized for the maximum width serves every smaller
    /// positive width.
    #[test]
    fn all_positive_widths_share_one_ring_size() {
        let ratio = 16;
        // reserve 16 several ways: MTP floors, business limits, MTP off.
        for (limit, nextn) in [(0usize, 5usize), (15, 5), (16, 5), (16, 1), (16, 0)] {
            let reserve = runtime_backtracking_tokens(limit, nextn);
            assert_eq!(reserve, 16, "({limit}, {nextn})");
            assert_eq!(compress_ring_size(ratio, reserve), 31, "({limit}, {nextn})");
        }
        // The ring depends on both inputs and nothing else: a different
        // ratio or a different reserve sizes a different ring.
        assert_ne!(compress_ring_size(ratio, 16), compress_ring_size(8, 16));
        assert_ne!(compress_ring_size(ratio, 16), compress_ring_size(ratio, 19));
    }

    /// Upstream `7008148` (`_is_dropped_swa_layer`): with the YOCO
    /// truncation mode **off** no SWA layer is dropped — all SWA state is
    /// persisted.
    #[test]
    fn swa_layers_never_dropped_when_truncation_off() {
        for layer in 0..64usize {
            assert!(
                !is_dropped_swa_layer(layer, 4, YocoTruncationMode::Full),
                "layer {layer}"
            );
        }
        // With truncation on, only the non-head layers of each compress
        // group are dropped.
        let dropped: Vec<usize> = (0..8)
            .filter(|&l| is_dropped_swa_layer(l, 4, YocoTruncationMode::Compact))
            .collect();
        assert_eq!(dropped, vec![1, 2, 3, 5, 6, 7]);
        // Degenerate ratios compress nothing, so nothing is dropped.
        for ratio in [0usize, 1] {
            assert!(!is_dropped_swa_layer(3, ratio, YocoTruncationMode::Compact));
        }
    }

    #[test]
    fn property_reserve_and_ring_invariants() {
        prop("swa_backtracking_reserve", 0x700814, 200, |_i, rng| {
            let limit = rng.uniform_usize(0, 300);
            let nextn = rng.uniform_usize(0, 65);
            let reserve = runtime_backtracking_tokens(limit, nextn);
            ensure!(reserve >= limit, Internal, "reserve >= business limit");
            ensure!(reserve >= 1, Internal, "reserve >= 1");
            if nextn > 0 {
                let floor = 3 * nextn + 1;
                ensure!(reserve >= floor, Internal, "mtp floor");
                ensure!(
                    reserve == std::cmp::max(limit, floor),
                    Internal,
                    "exact floor"
                );
            } else {
                ensure!(reserve == std::cmp::max(limit, 1), Internal, "no-mtp floor");
            }
            let ratio = rng.uniform_usize(1, 64);
            ensure!(
                compress_ring_size(ratio, reserve) == ratio + reserve - 1,
                Internal,
                "ring formula"
            );
            ensure!(
                compress_ring_size(ratio, reserve) >= ratio,
                Internal,
                "ring >= ratio"
            );
            // Truncation off persists every SWA layer, unconditionally.
            for layer in [0usize, 1, ratio, ratio + 1] {
                ensure!(
                    !is_dropped_swa_layer(layer, ratio, YocoTruncationMode::Full),
                    Internal,
                    "full mode persists layer {layer}"
                );
            }
            Ok(())
        });
    }
}
