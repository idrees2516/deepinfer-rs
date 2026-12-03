//! CSA2 layer modes: the per-layer read-sparsity policy axis (A1,
//! "cascade sparse attention, generation 2").
//!
//! The 2026 consensus in subquadratic attention is per-layer hybrid mode
//! stacks — Kimi Linear ships 3:1 KDA:MLA, Qwen3-Next 3:1 GDN:full — not
//! one universal sparse mode. [`LayerMode`] elevates the `deepinfer-dsa`
//! cascade (thunder + cascade-conv branches) from a single fixed layer
//! type into a **mode system**: modes are *read-sparsity policies over
//! the same MLA caches*. KV rows are always written (the cross stack and
//! rollback depend on them); a mode changes which rows a layer reads and
//! whether the indexer runs at all.
//!
//! * [`LayerMode::Full`] — dense causal, no indexer, plain `sm_scale`
//!   (the "illusion of state" escape hatch and the induction-head home).
//! * [`LayerMode::Dsa`] — the lightning indexer + top-k selection (the
//!   V3.2 default; `topk` from the plan).
//! * [`LayerMode::Swa`] — pure windowed reads, no indexer.
//! * [`LayerMode::Cascade`] — indexer with the conv branch primary in
//!   the gate blend ([`CASCADE_MIX_EXPONENT`]), reduced k: a long-range
//!   spatial prior.
//! * [`LayerMode::Moba`] — gated block selection (MoBA-style,
//!   arXiv:2502.13189): block-affinity top-k gating. Study mode.
//!
//! The mode **stack** is a checkpoint property (selection statistics and
//! the V3.2 `mscale` are trained in; layers cannot be flipped to `Full`
//! at inference without numerical mismatch), so [`LayerPlan`] parses
//! from `config.json` (`"layer_modes"`, or `"hybrid_ratio"` expanded
//! round-robin Qwen3-Next/Kimi-style, plus `"full_first"`); the
//! inference-time knobs stay the ones DSA actually supports: per-request
//! *narrowing* via [`LayerMode::narrow`] (topk / extrapolation window),
//! with `mscale` adjusting analytically with k.
//!
//! Retention classes (the KV win): a layer's KV rows are dead beyond a
//! computable bound — see [`LayerPlan::retention_bounds`], the §1.2
//! formula (own-read bound, or the last layer's cross-reader bound
//! `cross_attn_window + backtracking`).

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};

/// Upper bound on the plan length (DoS guard; the runtime layer count is
/// separately bounded by its own config validation).
pub const MAX_MODES: usize = 1024;

/// Upper bound on any per-mode parameter (window / topk / blocks / keep),
/// matching the runtime window bound (`MAX_WINDOW`-class).
pub const MAX_MODE_PARAM: usize = 1 << 16;

/// Gate-blend exponent for [`LayerMode::Cascade`] (the conv-primary
/// knob, applied by [`crate::gate_and_combine_exponent`]): raising the
/// two sigmoid gates to `0.5` before the normalized blend flattens the
/// mix toward the equal-weight average, which shifts weight toward the
/// spatial (cascade-conv) branch wherever the thunder gate dominates —
/// the long-range spatial prior that defines the mode. `1.0` is the
/// neutral (bit-identical) blend.
pub const CASCADE_MIX_EXPONENT: f32 = 0.5;

/// Ceiling for gate-blend exponents (the knob stays a *prior*, not a
/// selector replacement).
pub const MAX_MIX_EXPONENT: f32 = 16.0;

/// Per-mode defaults filled in when a `layer_modes` entry omits its
/// parameter suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModeDefaults {
    /// Default `topk` for `dsa`/`cascade` entries (the checkpoint's
    /// `dsa.topk_tokens`).
    pub dsa_topk: usize,
    /// Default window for `swa` entries (the model's `swa_window`).
    pub swa_window: usize,
    /// Default block count for `moba` entries (study mode).
    pub moba_blocks: usize,
    /// Default kept-block count for `moba` entries (study mode).
    pub moba_keep: usize,
}

impl ModeDefaults {
    /// Study-mode MoBA defaults (blocks/keep), documented as modeling
    /// choices: 16 gated blocks, 4 kept.
    pub const MOBA_BLOCKS: usize = 16;
    /// See [`ModeDefaults::MOBA_BLOCKS`].
    pub const MOBA_KEEP: usize = 4;

    /// Defaults from the checkpoint's indexer top-k and the model's SWA
    /// window; the MoBA pair uses the study defaults above.
    pub fn new(dsa_topk: usize, swa_window: usize) -> Self {
        ModeDefaults {
            dsa_topk,
            swa_window,
            moba_blocks: Self::MOBA_BLOCKS,
            moba_keep: Self::MOBA_KEEP,
        }
    }
}

/// One self-decoder layer's read-sparsity policy (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerMode {
    /// Dense causal — no indexer, no selection, plain `sm_scale`.
    Full,
    /// Lightning indexer + top-k selection (the V3.2 default).
    Dsa {
        /// Keys kept per query after the layer's top-k.
        topk: usize,
    },
    /// Pure windowed reads (the trailing `window` positions), no indexer.
    Swa {
        /// Read window in absolute positions.
        window: usize,
    },
    /// Cascade-conv-dominant selection: indexer with the conv branch
    /// primary in the gate blend ([`CASCADE_MIX_EXPONENT`]), reduced k.
    Cascade {
        /// Keys kept per query after the layer's top-k.
        topk: usize,
    },
    /// Gated block selection (MoBA-style) — study mode.
    Moba {
        /// Number of contiguous key blocks the axis is gated over.
        blocks: usize,
        /// Blocks kept per query.
        keep: usize,
    },
}

impl LayerMode {
    /// Stable mode name (also the `layer_modes` parse token).
    pub fn name(&self) -> &'static str {
        match self {
            LayerMode::Full => "full",
            LayerMode::Dsa { .. } => "dsa",
            LayerMode::Swa { .. } => "swa",
            LayerMode::Cascade { .. } => "cascade",
            LayerMode::Moba { .. } => "moba",
        }
    }

    /// Whether the layer runs the lightning indexer (thunder + conv +
    /// gate stages, and the per-layer `indexer_k` accumulation).
    pub fn is_indexed(&self) -> bool {
        matches!(
            self,
            LayerMode::Dsa { .. } | LayerMode::Cascade { .. } | LayerMode::Moba { .. }
        )
    }

    /// The layer's own k for the V3.2 `mscale` correction
    /// (`0.1*ln(k)+1`): `None` for the no-selection modes (they use the
    /// plain `sm_scale` — never apply a global mscale across mixed
    /// modes).
    pub fn mscale_k(&self, total: usize) -> Option<usize> {
        match self {
            LayerMode::Full | LayerMode::Swa { .. } => None,
            LayerMode::Dsa { topk } | LayerMode::Cascade { topk } => Some(*topk),
            LayerMode::Moba { blocks, keep } => {
                let block_len = (*blocks).max(1);
                Some((*keep).min(*blocks) * cdiv(total, block_len))
            }
        }
    }

    /// Parses one `layer_modes` entry: `full` | `dsa[:k]` | `swa[:w]` |
    /// `cascade[:k]` | `moba[:blocks[:keep]]` (aliases: `dense` → full,
    /// `sparse` → dsa, `window` → swa). Missing parameters come from
    /// `defaults`.
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on an unknown mode name or a malformed
    /// parameter; [`Error::OutOfRange`] / [`Error::InvalidArgument`]
    /// bubbling from parameter validation.
    pub fn parse_str(raw: &str, defaults: &ModeDefaults) -> Result<LayerMode> {
        fn num(raw: &str, what: &str) -> Result<usize> {
            let v: u64 = raw.parse().map_err(|_| {
                Error::Checkpoint(format!("layer_modes entry {raw:?}: {what} must be an integer"))
            })?;
            let v = usize::try_from(v)
                .map_err(|_| Error::Checkpoint(format!("layer_modes {what} {v} exceeds usize")))?;
            ensure!(
                (1..=MAX_MODE_PARAM).contains(&v),
                OutOfRange,
                "layer_modes {what} must be in [1, {MAX_MODE_PARAM}] (got {v})"
            );
            Ok(v)
        }
        let mut parts = raw.trim().split(':');
        let name = parts.next().unwrap_or("").to_ascii_lowercase();
        let mode = match name.as_str() {
            "full" | "dense" => LayerMode::Full,
            "dsa" | "sparse" => LayerMode::Dsa {
                topk: match parts.next() {
                    Some(s) => num(s, "topk")?,
                    None => defaults.dsa_topk,
                },
            },
            "swa" | "window" => LayerMode::Swa {
                window: match parts.next() {
                    Some(s) => num(s, "window")?,
                    None => defaults.swa_window,
                },
            },
            "cascade" => LayerMode::Cascade {
                topk: match parts.next() {
                    Some(s) => num(s, "topk")?,
                    None => defaults.dsa_topk,
                },
            },
            "moba" => {
                let blocks = match parts.next() {
                    Some(s) => num(s, "blocks")?,
                    None => defaults.moba_blocks,
                };
                let keep = match parts.next() {
                    Some(s) => num(s, "keep")?,
                    None => defaults.moba_keep,
                };
                LayerMode::Moba { blocks, keep }
            }
            other => {
                return Err(Error::Checkpoint(format!(
                    "layer_modes entry {other:?}: unknown mode (expected \
                     full/dsa/swa/cascade/moba with optional :params)"
                )))
            }
        };
        mode.validate()?;
        Ok(mode)
    }

    /// Intrinsic per-mode validation.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] on a
    /// non-positive or over-large parameter, or `moba` with
    /// `keep > blocks`.
    pub fn validate(&self) -> Result<()> {
        let mut pbuf = [0usize; 2];
        let (name, params): (&str, &[usize]) = match self {
            LayerMode::Full => return Ok(()),
            LayerMode::Dsa { topk } => {
                pbuf[0] = *topk;
                ("dsa", &pbuf[..1])
            }
            LayerMode::Swa { window } => {
                pbuf[0] = *window;
                ("swa", &pbuf[..1])
            }
            LayerMode::Cascade { topk } => {
                pbuf[0] = *topk;
                ("cascade", &pbuf[..1])
            }
            LayerMode::Moba { blocks, keep } => {
                pbuf[0] = *blocks;
                pbuf[1] = *keep;
                ("moba", &pbuf[..2])
            }
        };
        for &v in params {
            ensure!(
                (1..=MAX_MODE_PARAM).contains(&v),
                OutOfRange,
                "layer_mode {name} parameter must be in [1, {MAX_MODE_PARAM}] (got {v})"
            );
        }
        if let LayerMode::Moba { blocks, keep } = self {
            ensure!(
                keep <= blocks,
                InvalidArgument,
                "layer_mode moba: keep ({keep}) must be <= blocks ({blocks})"
            );
        }
        Ok(())
    }

    /// The layer's own-read retention bound (the §1.2 `mode_bound`):
    /// `Some(w)` when the layer only ever reads the trailing `w`
    /// positions, `None` (unbounded) when any cached row stays live.
    /// `Dsa`/`Cascade` are bounded only by the checkpoint's
    /// `extrapolation_window`, when it is set.
    pub fn mode_bound(&self, dsa_extrapolation: Option<usize>) -> Option<usize> {
        match self {
            LayerMode::Full | LayerMode::Moba { .. } => None,
            LayerMode::Dsa { .. } | LayerMode::Cascade { .. } => dsa_extrapolation,
            LayerMode::Swa { window } => Some(*window),
        }
    }

    /// Per-request **narrowing** of the selection width (the SGLang-dsv4
    /// "multi-ratio" serving knob): a `topk` override for the selection
    /// modes — rejected when it widens past the checkpoint's
    /// `checkpoint_topk`. The V3.2 `mscale` needs no separate handling:
    /// the runtime derives it from the mode's own k, so a narrowed k
    /// narrows it analytically.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a widening/invalid `topk`, or the
    /// knob applied to a non-selection mode.
    pub fn narrow(&self, topk: Option<usize>, checkpoint_topk: usize) -> Result<LayerMode> {
        match self {
            LayerMode::Dsa { .. } | LayerMode::Cascade { .. } => {
                let topk = match topk {
                    Some(k) => {
                        ensure!(
                            k >= 1 && k <= checkpoint_topk,
                            InvalidArgument,
                            "topk override {k} outside [1, checkpoint topk {checkpoint_topk}] \
                             (narrowing only)"
                        );
                        k
                    }
                    None => match self {
                        LayerMode::Dsa { topk } | LayerMode::Cascade { topk } => *topk,
                        _ => unreachable!(),
                    },
                };
                Ok(match self {
                    LayerMode::Dsa { .. } => LayerMode::Dsa { topk },
                    LayerMode::Cascade { .. } => LayerMode::Cascade { topk },
                    _ => unreachable!(),
                })
            }
            other => Err(Error::invalid(format!(
                "layer_mode {}: topk narrowing applies to the selection modes \
                 (dsa/cascade) only",
                other.name()
            ))),
        }
    }
}

/// Per-request **narrowing** of the `extrapolation_window` (the second
/// DSA-supported knob; lives on the indexer config, not the mode): a
/// requested `Some(w)` is allowed to *set* the window on an unbounded
/// checkpoint (restricting candidates is always a narrowing) but may
/// only shrink a checkpoint that already carries one.
///
/// # Errors
/// [`Error::InvalidArgument`] on `w < 1` or a widening request.
pub fn narrow_extrapolation(
    checkpoint_window: Option<usize>,
    requested: Option<usize>,
) -> Result<Option<usize>> {
    match requested {
        None => Ok(checkpoint_window),
        Some(w) => {
            ensure!(
                w >= 1,
                InvalidArgument,
                "extrapolation_window override must be >= 1 (got {w})"
            );
            if let Some(cw) = checkpoint_window {
                ensure!(
                    w <= cw,
                    InvalidArgument,
                    "extrapolation_window override {w} exceeds the checkpoint window {cw} \
                     (narrowing only)"
                );
            }
            Ok(Some(w))
        }
    }
}

/// Per-virtual-layer mode plan over the self stack (the CSA2 axis).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    /// One mode per **virtual** self layer (loop stacks included:
    /// `modes.len() == loop_spec.n_virtual(n_self_layers)`).
    pub modes: Vec<LayerMode>,
}

impl LayerPlan {
    /// The default plan: every layer `Dsa { topk }` — bit-identical to
    /// the pre-CSA2 runtime behavior.
    pub fn all_dsa(topk: usize, n_layers: usize) -> Self {
        LayerPlan {
            modes: vec![LayerMode::Dsa { topk }; n_layers],
        }
    }

    /// Parses the plan from a `config.json` document:
    ///
    /// * `"layer_modes"`: array of mode strings (see
    ///   [`LayerMode::parse_str`]);
    /// * else `"hybrid_ratio"`: `"a:b"` (or `[a, b]` / a single integer
    ///   `a`, i.e. `a:1`) expanded round-robin to `a` selection layers
    ///   then `1` full layer, with `"full_first"` (`k`, default 0)
    ///   forcing the first `k` layers full — the Qwen3-Next/Kimi
    ///   3:1-class expansion;
    /// * else the default plan ([`LayerPlan::all_dsa`]).
    ///
    /// The result has exactly `n_layers` entries (round-robin expansion
    /// truncates or cycles as needed: the pattern repeats from
    /// `full_first` on).
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on malformed entries;
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] from
    /// [`LayerPlan::validate`].
    pub fn parse(json: &Json, n_layers: usize, defaults: &ModeDefaults) -> Result<Self> {
        let plan = if let Some(node) = json.get("layer_modes").and_then(Json::as_arr) {
            let mut modes = Vec::with_capacity(node.len());
            for v in node {
                let raw = v.as_str().ok_or_else(|| {
                    Error::Checkpoint("layer_modes entries must be strings".into())
                })?;
                modes.push(LayerMode::parse_str(raw, defaults)?);
            }
            LayerPlan { modes }
        } else if let Some((sparse, dense)) = Self::parse_hybrid_ratio(json)? {
            let full_first = match json.u64_field("full_first") {
                Some(v) => usize::try_from(v)
                    .map_err(|_| Error::Checkpoint("full_first exceeds usize".into()))?,
                None => 0,
            };
            Self::from_hybrid_ratio(sparse, dense, n_layers, full_first, defaults)?
        } else {
            LayerPlan::all_dsa(defaults.dsa_topk, n_layers)
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Parses `"hybrid_ratio"`: `"a:b"` string, `[a, b]` array or a
    /// single integer `a` (meaning `a:1`). `None` when the key is
    /// absent.
    fn parse_hybrid_ratio(json: &Json) -> Result<Option<(usize, usize)>> {
        let parse_pair = |a: u64, b: u64| -> Result<(usize, usize)> {
            let a = usize::try_from(a)
                .map_err(|_| Error::Checkpoint("hybrid_ratio exceeds usize".into()))?;
            let b = usize::try_from(b)
                .map_err(|_| Error::Checkpoint("hybrid_ratio exceeds usize".into()))?;
            ensure!(
                a >= 1 && b >= 1 && a.saturating_add(b) <= MAX_MODES,
                OutOfRange,
                "hybrid_ratio ({a}:{b}) must be positive with a+b <= {MAX_MODES}"
            );
            Ok((a, b))
        };
        if let Some(raw) = json.str_field("hybrid_ratio") {
            let mut it = raw.trim().split(&[':', '/']);
            let a: u64 = it.next().unwrap_or("").trim().parse().map_err(|_| {
                Error::Checkpoint(format!("hybrid_ratio {raw:?}: sparse count must be an integer"))
            })?;
            let b: u64 = match it.next() {
                Some(s) => s.trim().parse().map_err(|_| {
                    Error::Checkpoint(format!(
                        "hybrid_ratio {raw:?}: dense count must be an integer"
                    ))
                })?,
                None => 1,
            };
            if it.next().is_some() {
                return Err(Error::Checkpoint(format!(
                    "hybrid_ratio {raw:?}: expected at most two components (sparse:dense)"
                )));
            }
            return Ok(Some(parse_pair(a, b)?));
        }
        if let Some(arr) = json.get("hybrid_ratio").and_then(Json::as_arr) {
            if arr.len() != 2 {
                return Err(Error::Checkpoint(
                    "hybrid_ratio array must be [sparse, dense]".into(),
                ));
            }
            let a = arr[0].as_u64().ok_or_else(|| {
                Error::Checkpoint("hybrid_ratio[0] must be an integer".into())
            })?;
            let b = arr[1].as_u64().ok_or_else(|| {
                Error::Checkpoint("hybrid_ratio[1] must be an integer".into())
            })?;
            return Ok(Some(parse_pair(a, b)?));
        }
        if let Some(v) = json.u64_field("hybrid_ratio") {
            return Ok(Some(parse_pair(v, 1)?));
        }
        Ok(None)
    }

    /// Round-robin `sparse:dense` expansion with a `full_first` full
    /// prefix: positions `[0, full_first)` are `Full`, then the pattern
    /// `sparse x Dsa { topk }` followed by `1 x Full` repeats (the
    /// Qwen3-Next/Kimi 3:1-class stack).
    pub fn from_hybrid_ratio(
        sparse: usize,
        dense: usize,
        n_layers: usize,
        full_first: usize,
        defaults: &ModeDefaults,
    ) -> Result<Self> {
        ensure!(
            sparse >= 1 && dense >= 1,
            InvalidArgument,
            "hybrid_ratio counts must be >= 1 (got {sparse}:{dense})"
        );
        let mut modes = Vec::with_capacity(n_layers);
        let mut p = 0usize;
        for _ in 0..n_layers {
            if p < full_first {
                modes.push(LayerMode::Full);
            } else if (p - full_first) % (sparse + dense) < sparse {
                modes.push(LayerMode::Dsa {
                    topk: defaults.dsa_topk,
                });
            } else {
                modes.push(LayerMode::Full);
            }
            p += 1;
        }
        let plan = LayerPlan { modes };
        plan.validate()?;
        Ok(plan)
    }

    /// Validates the plan: non-empty, at most [`MAX_MODES`] entries,
    /// every mode intrinsically valid.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`].
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.modes.is_empty(),
            InvalidArgument,
            "layer plan must have at least one mode"
        );
        ensure!(
            self.modes.len() <= MAX_MODES,
            OutOfRange,
            "layer plan has {} modes, bound is {MAX_MODES}",
            self.modes.len()
        );
        for (l, m) in self.modes.iter().enumerate() {
            m.validate()
                .map_err(|e| Error::invalid(format!("layer {l}: {e}")))?;
        }
        Ok(())
    }

    /// The §1.2 retention bounds: per layer, the horizon beyond which its
    /// KV rows are dead —
    ///
    /// ```text
    /// bound(l) = max( mode_bound(l),
    ///                 [l == last] * (cross_attn_window + backtracking) )
    /// ```
    ///
    /// `mode_bound`: `Full`/`Moba` unbounded; `Dsa`/`Cascade` bounded by
    /// the checkpoint's `extrapolation_window` (when set); `Swa` by its
    /// window. The cross-reader term applies only when
    /// `has_cross_layers` (the only cross-stack reader is the **last**
    /// self layer, through `cross_attn_window` dense rows, plus the
    /// runtime rollback reserve `backtracking` — see
    /// `deepinfer_swa::planner::runtime_backtracking_tokens`).
    ///
    /// `None` = unbounded (paged-full retention); `Some(w)` layers may
    /// be ring-backed with `w` rows — the Kimi-Linear-class KV
    /// economics: bounded layers' rows never accumulate.
    pub fn retention_bounds(
        &self,
        dsa_extrapolation: Option<usize>,
        cross_attn_window: usize,
        has_cross_layers: bool,
        backtracking: usize,
    ) -> Vec<Option<usize>> {
        let last = self.modes.len().saturating_sub(1);
        self.modes
            .iter()
            .enumerate()
            .map(|(l, m)| {
                let mut bound = m.mode_bound(dsa_extrapolation);
                if has_cross_layers && l == last {
                    let cross = cross_attn_window.saturating_add(backtracking);
                    bound = Some(match bound {
                        Some(b) => b.max(cross),
                        None => cross,
                    });
                }
                bound
            })
            .collect()
    }
}

/// `a.div_ceil(b)` for `b >= 1`.
fn cdiv(a: usize, b: usize) -> usize {
    assert!(b >= 1);
    (a + b - 1) / b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> ModeDefaults {
        ModeDefaults::new(2048, 128)
    }

    fn json(text: &str) -> Json {
        Json::parse(text).unwrap()
    }

    #[test]
    fn parse_str_modes_and_params() {
        let d = defaults();
        assert_eq!(LayerMode::parse_str("full", &d).unwrap(), LayerMode::Full);
        assert_eq!(LayerMode::parse_str(" dense ", &d).unwrap(), LayerMode::Full);
        assert_eq!(
            LayerMode::parse_str("dsa", &d).unwrap(),
            LayerMode::Dsa { topk: 2048 }
        );
        assert_eq!(
            LayerMode::parse_str("sparse:512", &d).unwrap(),
            LayerMode::Dsa { topk: 512 }
        );
        assert_eq!(
            LayerMode::parse_str("swa", &d).unwrap(),
            LayerMode::Swa { window: 128 }
        );
        assert_eq!(
            LayerMode::parse_str("window:64", &d).unwrap(),
            LayerMode::Swa { window: 64 }
        );
        assert_eq!(
            LayerMode::parse_str("cascade:1024", &d).unwrap(),
            LayerMode::Cascade { topk: 1024 }
        );
        assert_eq!(
            LayerMode::parse_str("moba", &d).unwrap(),
            LayerMode::Moba {
                blocks: 16,
                keep: 4
            }
        );
        assert_eq!(
            LayerMode::parse_str("moba:8:2", &d).unwrap(),
            LayerMode::Moba {
                blocks: 8,
                keep: 2
            }
        );
        assert!(LayerMode::parse_str("nsa", &d).is_err());
        assert!(LayerMode::parse_str("dsa:0", &d).is_err());
        assert!(LayerMode::parse_str("dsa:x", &d).is_err());
        assert!(LayerMode::parse_str("moba:8:9", &d).is_err()); // keep > blocks
    }

    #[test]
    fn parse_layer_modes_array() {
        let plan = LayerPlan::parse(
            &json(r#"{"layer_modes": ["full", "dsa:4", "swa:16", "cascade:4", "moba:4:2"]}"#),
            5,
            &defaults(),
        )
        .unwrap();
        assert_eq!(
            plan.modes,
            vec![
                LayerMode::Full,
                LayerMode::Dsa { topk: 4 },
                LayerMode::Swa { window: 16 },
                LayerMode::Cascade { topk: 4 },
                LayerMode::Moba {
                    blocks: 4,
                    keep: 2
                },
            ]
        );
        // Length mismatch with the layer count is the runtime's check;
        // the parse itself keeps the array verbatim.
        assert_eq!(plan.modes.len(), 5);
    }

    #[test]
    fn parse_hybrid_ratio_expansions() {
        let d = defaults();
        // "3:1" over 8 layers: dsa,dsa,dsa,full x2.
        let plan = LayerPlan::parse(&json(r#"{"hybrid_ratio": "3:1"}"#), 8, &d).unwrap();
        assert_eq!(
            plan.modes,
            vec![
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Full,
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Full,
            ]
        );
        // full_first = 1: the first layer full, the pattern shifted.
        let plan = LayerPlan::parse(
            &json(r#"{"hybrid_ratio": "3:1", "full_first": 1}"#),
            8,
            &d,
        )
        .unwrap();
        assert_eq!(plan.modes[0], LayerMode::Full);
        assert_eq!(plan.modes[1..4], plan.modes[1..4]); // dsa run
        assert!(plan.modes[1..4]
            .iter()
            .all(|m| matches!(m, LayerMode::Dsa { .. })));
        assert_eq!(plan.modes[4], LayerMode::Full);
        // Array and single-integer forms.
        let arr = LayerPlan::parse(&json(r#"{"hybrid_ratio": [2, 1]}"#), 3, &d).unwrap();
        assert_eq!(
            arr.modes,
            vec![
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Full,
            ]
        );
        let single = LayerPlan::parse(&json(r#"{"hybrid_ratio": 2}"#), 3, &d).unwrap();
        assert_eq!(single, arr);
        // Bad ratios.
        assert!(LayerPlan::parse(&json(r#"{"hybrid_ratio": "0:1"}"#), 3, &d).is_err());
        assert!(LayerPlan::parse(&json(r#"{"hybrid_ratio": "1:2:3"}"#), 3, &d).is_err());
        assert!(LayerPlan::parse(&json(r#"{"hybrid_ratio": [1]}"#), 3, &d).is_err());
    }

    #[test]
    fn parse_defaults_to_all_dsa() {
        let d = defaults();
        let plan = LayerPlan::parse(&json("{}"), 2, &d).unwrap();
        assert_eq!(plan, LayerPlan::all_dsa(2048, 2));
        assert!(plan.modes.iter().all(|m| m.is_indexed()));
    }

    #[test]
    fn validate_rejects_empty_and_oversize() {
        assert!(LayerPlan { modes: vec![] }.validate().is_err());
        let big = LayerPlan {
            modes: vec![LayerMode::Full; MAX_MODES + 1],
        };
        assert!(big.validate().is_err());
        let ok = LayerPlan {
            modes: vec![LayerMode::Full, LayerMode::Dsa { topk: 8 }],
        };
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn mscale_k_per_mode() {
        assert_eq!(LayerMode::Full.mscale_k(100), None);
        assert_eq!(LayerMode::Swa { window: 8 }.mscale_k(100), None);
        assert_eq!(LayerMode::Dsa { topk: 512 }.mscale_k(100), Some(512));
        assert_eq!(LayerMode::Cascade { topk: 512 }.mscale_k(100), Some(512));
        // moba: keep <= blocks blocks of ceil(total/blocks) tokens.
        assert_eq!(
            LayerMode::Moba {
                blocks: 4,
                keep: 2
            }
            .mscale_k(100),
            Some(2 * cdiv(100, 4))
        );
        // mscale follows the mode's k analytically (the narrowing
        // contract).
        let narrowed = LayerMode::Dsa { topk: 2048 }.narrow(Some(512), 2048).unwrap();
        assert_eq!(
            crate::select::mscale(narrowed.mscale_k(9999).unwrap()),
            crate::select::mscale(512)
        );
    }

    #[test]
    fn mode_bounds() {
        assert_eq!(LayerMode::Full.mode_bound(Some(8)), None);
        assert_eq!(LayerMode::Moba { blocks: 4, keep: 2 }.mode_bound(Some(8)), None);
        assert_eq!(LayerMode::Dsa { topk: 8 }.mode_bound(Some(8)), Some(8));
        assert_eq!(LayerMode::Dsa { topk: 8 }.mode_bound(None), None);
        assert_eq!(LayerMode::Cascade { topk: 8 }.mode_bound(Some(4)), Some(4));
        assert_eq!(LayerMode::Swa { window: 16 }.mode_bound(None), Some(16));
    }

    #[test]
    fn retention_bounds_table() {
        // 4 layers: full, dsa (unbounded), swa:16, dsa (extrapolation 8).
        let plan = LayerPlan {
            modes: vec![
                LayerMode::Full,
                LayerMode::Dsa { topk: 8 },
                LayerMode::Swa { window: 16 },
                LayerMode::Dsa { topk: 8 },
            ],
        };
        // Without cross layers: own bounds only (Dsa layers bounded by
        // the extrapolation window, Full unbounded).
        assert_eq!(
            plan.retention_bounds(Some(8), 512, false, 7),
            vec![None, Some(8), Some(16), Some(8)]
        );
        // With cross layers: the LAST layer's bound is lifted to
        // max(own, cross_attn_window + backtracking) (extrapolation 8
        // < 512+7).
        assert_eq!(
            plan.retention_bounds(Some(8), 512, true, 7),
            vec![None, Some(8), Some(16), Some(519)]
        );
        // Without extrapolation the own bound is unbounded, but the
        // last layer still carries the cross-reader bound.
        assert_eq!(
            plan.retention_bounds(None, 512, true, 7),
            vec![None, None, Some(16), Some(519)]
        );
        // A wide swa window on the last layer: max(own, cross).
        let plan = LayerPlan {
            modes: vec![LayerMode::Swa { window: 1024 }],
        };
        assert_eq!(
            plan.retention_bounds(None, 512, true, 7),
            vec![Some(1024)]
        );
    }

    #[test]
    fn narrow_rejects_widening() {
        let m = LayerMode::Dsa { topk: 2048 };
        assert_eq!(
            m.narrow(Some(512), 2048).unwrap(),
            LayerMode::Dsa { topk: 512 }
        );
        // No-op narrowing keeps the mode.
        assert_eq!(m.narrow(None, 2048).unwrap(), m);
        // Widening past the checkpoint topk: rejected.
        assert!(m.narrow(Some(4096), 2048).is_err());
        assert!(m.narrow(Some(0), 2048).is_err());
        // The cascade arm narrows like dsa.
        assert_eq!(
            LayerMode::Cascade { topk: 2048 }
                .narrow(Some(256), 2048)
                .unwrap(),
            LayerMode::Cascade { topk: 256 }
        );
        // Non-selection modes reject the knob.
        assert!(LayerMode::Full.narrow(Some(8), 2048).is_err());
        assert!(LayerMode::Swa { window: 8 }.narrow(Some(8), 2048).is_err());
        // The extrapolation-window knob (on the indexer config):
        // setting is allowed on an unbounded checkpoint, shrinking is
        // allowed, widening past a checkpoint window is rejected.
        assert_eq!(narrow_extrapolation(None, Some(1024)).unwrap(), Some(1024));
        assert_eq!(narrow_extrapolation(None, None).unwrap(), None);
        assert_eq!(
            narrow_extrapolation(Some(2048), None).unwrap(),
            Some(2048)
        );
        assert_eq!(
            narrow_extrapolation(Some(2048), Some(512)).unwrap(),
            Some(512)
        );
        assert!(narrow_extrapolation(Some(512), Some(2048)).is_err());
        assert!(narrow_extrapolation(Some(512), Some(0)).is_err());
    }

    #[test]
    fn from_hybrid_ratio_full_first_goldens() {
        let d = defaults();
        let plan = LayerPlan::from_hybrid_ratio(3, 1, 5, 1, &d).unwrap();
        assert_eq!(plan.modes[0], LayerMode::Full);
        assert_eq!(
            plan.modes[1..],
            [
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Dsa { topk: 2048 },
                LayerMode::Full,
            ]
        );
        assert!(LayerPlan::from_hybrid_ratio(0, 1, 5, 0, &d).is_err());
    }
}
