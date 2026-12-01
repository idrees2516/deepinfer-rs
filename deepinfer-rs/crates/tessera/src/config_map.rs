//! Field-for-field configuration bridge from the DeepInfer V4.1-Flash
//! [`ModelConfig`] to the tessera MLA model description (the
//! `tessera-models/src/mla.rs` `Config` — DeepSeek-style decoders with
//! low-rank attention, MoE and indexed keys).
//!
//! Tessera (github.com/kindlingai/tessera) runs *any* model description
//! on *any* hardware by tracing it to a typed graph (the v4 JSON form
//! of `tessera-graph`), lowering the graph to kernel launches
//! (`tessera-lower`, per-backend rule crates for CUDA, ROCm, Metal and
//! the host) and running the plan (`tessera-run` / `tessera-run-device`
//! / the CPU reference `tessera-interp`). The bridge below maps our
//! model's *geometry* into that description family, so our checkpoints
//! can be executed by the tessera backend stack on hardware our
//! cudarc-based native path does not target (AMD GPUs, Apple Metal,
//! plain CPUs).
//!
//! What maps and what does not is recorded per feature by the
//! [`CoverageReport`] the mapping returns — the report is the contract
//! for [`crate::manifest`] (weights binding) and for the standalone
//! bridge (`scripts/tessera-bridge`, which runs the real tessera tracer
//! over the mapped description and emits the graph JSON).
//!
//! Geometry note (why the numbers below are what they are): the
//! tessera MLA description is a DeepSeek-V3-style stack — per head the
//! key width is `nope + rope` and the value width is `head_dim`, with a
//! token-level compressed KV width `latent`. Our V4.1-Flash absorbed
//! form has a single per-head cache row of `head_dim` = 448 latent +
//! 64 interleaved rope, so: `nope = head_dim - rope_dim` (448),
//! `rope = rope_dim` (64), per-head value width `head_dim(V) =
//! head_dim - rope_dim` (448, values come from the latent part only),
//! and the token-level `latent = head_dim - rope_dim` (448). The
//! q-LoRA rank maps directly (`q_latent = q_lora_rank`, 1536).

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};
use deepinfer_runtime::config::ModelConfig;

/// Upper bound on the tessera-side `max_seqs` we accept in
/// [`MapOptions`] (their launch batch bound; generous).
pub const MAX_SEQS: u64 = 1 << 16;

/// Upper bound on the tessera-side `max_context` we accept in
/// [`MapOptions`].
pub const MAX_CONTEXT: u64 = 1 << 22;

/// Tessera launch bounds, taken from the serving configuration rather
/// than the model: how many sequences one launch may span and the
/// largest context the plans are lowered for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapOptions {
    /// Most sequences in one launch (tessera `Stack::max_seqs`).
    pub max_seqs: u64,
    /// Largest context the plans cover (tessera `Stack::max_context`).
    pub max_context: u64,
}

impl Default for MapOptions {
    fn default() -> Self {
        MapOptions {
            max_seqs: 64,
            max_context: 32 * 1024,
        }
    }
}

/// How faithfully one feature of our model is representable in the
/// tessera MLA description today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    /// Same geometry and semantics; binds directly.
    Covered,
    /// Runs on the tessera side with a documented approximation (a
    /// folded weight, a capped analogue, or a parameter fixed at its
    /// closest value).
    Approximated,
    /// Not expressible in the description family yet; the bridge
    /// drops it and the native path keeps owning it. Each entry with
    /// this status names the upstream piece that would close it.
    Pending,
}

/// One line of the mapping report: what was mapped, how, and what to
/// watch out for.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageEntry {
    /// The feature of our model.
    pub what: &'static str,
    /// How faithfully it maps.
    pub status: Coverage,
    /// One-sentence explanation of the mapping or the gap.
    pub note: String,
}

impl CoverageEntry {
    /// `true` when the feature maps without caveats.
    pub fn covered(&self) -> bool {
        matches!(self.status, Coverage::Covered)
    }

    /// The status spelling used in JSON.
    pub fn status_str(&self) -> &'static str {
        match self.status {
            Coverage::Covered => "covered",
            Coverage::Approximated => "approximated",
            Coverage::Pending => "pending",
        }
    }
}

/// The full mapping report for one [`ModelConfig`]: one entry per
/// feature of the YOCO stack, in model order.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageReport {
    /// One entry per mapped feature, in model order.
    pub entries: Vec<CoverageEntry>,
}

impl CoverageReport {
    /// Number of entries with the given status.
    pub fn count(&self, status: Coverage) -> usize {
        self.entries.iter().filter(|e| e.status == status).count()
    }

    /// The report as a JSON array (`[{"what","status","note"}, ...]`).
    pub fn to_json(&self) -> Json {
        Json::Arr(
            self.entries
                .iter()
                .map(|e| {
                    Json::Obj(vec![
                        ("what".to_string(), Json::Str(e.what.to_string())),
                        ("status".to_string(), Json::Str(e.status_str().to_string())),
                        ("note".to_string(), Json::Str(e.note.clone())),
                    ])
                })
                .collect(),
        )
    }
}

/// The tessera MLA model description our [`ModelConfig`] maps onto:
/// a field-for-field mirror of `tessera-models/src/mla.rs::Config`
/// (including its `Stack` sizes and optional lightning `Index`), in
/// the spelling that crate uses, plus the launch bounds.
///
/// This is a *description contract*, not a copy of tessera code: the
/// standalone bridge constructs the real `mla::Config` from this
/// struct's JSON form and runs the real tracer, so any upstream field
/// drift fails the bridge (`scripts/tessera-bridge.sh`) rather than
/// silently misbinding weights.
#[derive(Debug, Clone, PartialEq)]
pub struct TesseraMlaConfig {
    /// Vocabulary rows in the embedding and LM head.
    pub vocab: u64,
    /// Residual-stream width.
    pub hidden: u64,
    /// Decoder layers in the stack (our self-decoder count).
    pub layers: u64,
    /// Attention heads per layer.
    pub heads: u64,
    /// Per-head value width (see the module geometry note).
    pub head_dim: u64,
    /// Per-expert FFN width (a routed expert's gate/up branch width;
    /// `stack.ffn` in tessera).
    pub ffn: u64,
    /// Most sequences in one launch.
    pub max_seqs: u64,
    /// Largest context the lowered plans cover.
    pub max_context: u64,
    /// Leading dense (non-MoE) layers; 0 for our stack.
    pub dense_layers: u64,
    /// Per-head unrotated key width.
    pub nope: u64,
    /// Per-head rotated key width.
    pub rope: u64,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Query-LoRA rank.
    pub q_latent: u64,
    /// Token-level compressed KV width.
    pub latent: u64,
    /// Dense-layer FFN width (unused when `dense_layers == 0`).
    pub dense_ffn: u64,
    /// Routed experts.
    pub experts: u64,
    /// Activated experts per token.
    pub top_k: u64,
    /// Expert routing score scale (1.0: our router renormalizes
    /// bias-free sigmoid scores — see the coverage report).
    pub route_scale: f32,
    /// The lightning-style indexed-keys configuration, when the model
    /// runs one.
    pub index: Option<TesseraIndexConfig>,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Whether the description exposes visual splice ports (never for
    /// our text-only stack).
    pub multimodal: bool,
}

/// The tessera indexed-keys description (their `mla::Index`): which
/// layers run a cheap key-scorer so attention reads only the best
/// keys. Same family as our DSA lightning indexer; the divergences are
/// recorded by the coverage report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TesseraIndexConfig {
    /// Scoring heads.
    pub heads: u64,
    /// Per-head index width.
    pub dim: u64,
    /// Keys kept per query (our `topk_tokens`).
    pub keep: u64,
    /// Past the dense layers, every n-th layer indexes (1: every
    /// layer, matching our per-layer indexers).
    pub every: u64,
    /// Interleaved RoPE pairs on indexer keys.
    pub rope_interleave: bool,
}

impl TesseraMlaConfig {
    /// Validates the mapped description: geometry must be the one the
    /// tessera tracer's `verify` accepts, so failures surface here
    /// with a message naming the field instead of as a bridge crash.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on any zero or inconsistent field.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("vocab", self.vocab),
            ("hidden", self.hidden),
            ("layers", self.layers),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("ffn", self.ffn),
            ("nope", self.nope),
            ("rope", self.rope),
            ("q_latent", self.q_latent),
            ("latent", self.latent),
            ("experts", self.experts),
            ("top_k", self.top_k),
        ] {
            ensure!(v > 0, InvalidArgument, "tessera mla config: {name} is zero");
        }
        // A zero dense-layer count is legitimate (our stack routes
        // every layer); only the layer split is checked.
        ensure!(
            self.dense_layers <= self.layers,
            InvalidArgument,
            "tessera mla config: {dense_layers} dense layers exceed {layers}",
            dense_layers = self.dense_layers,
            layers = self.layers
        );
        ensure!(
            self.top_k <= self.experts,
            InvalidArgument,
            "tessera mla config: {top_k} activated experts exceed {experts}",
            top_k = self.top_k,
            experts = self.experts
        );
        if let Some(ix) = &self.index {
            ensure!(
                ix.heads > 0 && ix.dim > 0 && ix.keep > 0 && ix.every > 0,
                InvalidArgument,
                "tessera mla config: index fields must be positive (heads {}, dim {}, keep {}, every {})",
                ix.heads,
                ix.dim,
                ix.keep,
                ix.every
            );
        }
        ensure!(
            self.route_scale > 0.0 && self.route_scale.is_finite(),
            InvalidArgument,
            "tessera mla config: route_scale must be positive and finite"
        );
        ensure!(
            self.eps > 0.0 && self.eps.is_finite(),
            InvalidArgument,
            "tessera mla config: eps must be positive and finite"
        );
        Ok(())
    }

    /// The description as JSON (the bridge input form; field names
    /// match `mla::Config` where one exists).
    pub fn to_json(&self) -> Json {
        let mut obj = vec![
            ("vocab".to_string(), Json::U64(self.vocab)),
            ("hidden".to_string(), Json::U64(self.hidden)),
            ("layers".to_string(), Json::U64(self.layers)),
            ("heads".to_string(), Json::U64(self.heads)),
            ("head_dim".to_string(), Json::U64(self.head_dim)),
            ("ffn".to_string(), Json::U64(self.ffn)),
            ("max_seqs".to_string(), Json::U64(self.max_seqs)),
            ("max_context".to_string(), Json::U64(self.max_context)),
            ("dense_layers".to_string(), Json::U64(self.dense_layers)),
            ("nope".to_string(), Json::U64(self.nope)),
            ("rope".to_string(), Json::U64(self.rope)),
            (
                "rope_theta".to_string(),
                Json::F64(f64::from(self.rope_theta)),
            ),
            ("q_latent".to_string(), Json::U64(self.q_latent)),
            ("latent".to_string(), Json::U64(self.latent)),
            ("dense_ffn".to_string(), Json::U64(self.dense_ffn)),
            ("experts".to_string(), Json::U64(self.experts)),
            ("top_k".to_string(), Json::U64(self.top_k)),
            (
                "route_scale".to_string(),
                Json::F64(f64::from(self.route_scale)),
            ),
            ("eps".to_string(), Json::F64(f64::from(self.eps))),
            ("multimodal".to_string(), Json::Bool(self.multimodal)),
        ];
        if let Some(ix) = &self.index {
            obj.push((
                "index".to_string(),
                Json::Obj(vec![
                    ("heads".to_string(), Json::U64(ix.heads)),
                    ("dim".to_string(), Json::U64(ix.dim)),
                    ("keep".to_string(), Json::U64(ix.keep)),
                    ("every".to_string(), Json::U64(ix.every)),
                    (
                        "rope_interleave".to_string(),
                        Json::Bool(ix.rope_interleave),
                    ),
                ]),
            ));
        }
        Json::Obj(obj)
    }

    /// Parses the bridge input form. Missing fields are an error — the
    /// form is produced by [`map_model_config`], not written by hand.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed values or a failed
    /// [`TesseraMlaConfig::validate`].
    pub fn from_json(json: &Json) -> Result<TesseraMlaConfig> {
        let u64_field = |name: &str| -> Result<u64> {
            json.u64_field(name)
                .ok_or_else(|| Error::invalid(format!("tessera mla config: missing field {name}")))
        };
        let cfg = TesseraMlaConfig {
            vocab: u64_field("vocab")?,
            hidden: u64_field("hidden")?,
            layers: u64_field("layers")?,
            heads: u64_field("heads")?,
            head_dim: u64_field("head_dim")?,
            ffn: u64_field("ffn")?,
            max_seqs: u64_field("max_seqs")?,
            max_context: u64_field("max_context")?,
            dense_layers: u64_field("dense_layers")?,
            nope: u64_field("nope")?,
            rope: u64_field("rope")?,
            rope_theta: json
                .f64_field("rope_theta")
                .ok_or_else(|| Error::invalid("tessera mla config: missing field rope_theta"))?
                as f32,
            q_latent: u64_field("q_latent")?,
            latent: u64_field("latent")?,
            dense_ffn: u64_field("dense_ffn")?,
            experts: u64_field("experts")?,
            top_k: u64_field("top_k")?,
            route_scale: json
                .f64_field("route_scale")
                .ok_or_else(|| Error::invalid("tessera mla config: missing field route_scale"))?
                as f32,
            index: match json.get("index") {
                Some(ix) => Some(TesseraIndexConfig {
                    heads: ix
                        .u64_field("heads")
                        .ok_or_else(|| Error::invalid("tessera mla config: index.heads"))?,
                    dim: ix
                        .u64_field("dim")
                        .ok_or_else(|| Error::invalid("tessera mla config: index.dim"))?,
                    keep: ix
                        .u64_field("keep")
                        .ok_or_else(|| Error::invalid("tessera mla config: index.keep"))?,
                    every: ix
                        .u64_field("every")
                        .ok_or_else(|| Error::invalid("tessera mla config: index.every"))?,
                    rope_interleave: ix.bool_field("rope_interleave").ok_or_else(|| {
                        Error::invalid("tessera mla config: index.rope_interleave")
                    })?,
                }),
                None => None,
            },
            eps: json
                .f64_field("eps")
                .ok_or_else(|| Error::invalid("tessera mla config: missing field eps"))?
                as f32,
            multimodal: json
                .bool_field("multimodal")
                .ok_or_else(|| Error::invalid("tessera mla config: missing field multimodal"))?,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Maps our [`ModelConfig`] onto the tessera MLA description plus a
/// per-feature coverage report (see the module docs).
///
/// The self-decoder stack maps; the YOCO cross-decoder does not (the
/// description family has no cross-attention-into-earlier-layers
/// form yet), so the mapped layer count is `n_self_layers` and the
/// report records the cross stack as pending.
///
/// # Errors
/// [`Error::InvalidArgument`] when the mapped description fails
/// [`TesseraMlaConfig::validate`] (e.g. a model with `head_dim <=
/// rope_dim`, which has no V3-style key split).
pub fn map_model_config(
    cfg: &ModelConfig,
    opts: &MapOptions,
) -> Result<(TesseraMlaConfig, CoverageReport)> {
    ensure!(
        opts.max_seqs > 0 && opts.max_seqs <= MAX_SEQS,
        InvalidArgument,
        "tessera map: max_seqs {} outside 1..={MAX_SEQS}",
        opts.max_seqs
    );
    ensure!(
        opts.max_context > 0 && opts.max_context <= MAX_CONTEXT,
        InvalidArgument,
        "tessera map: max_context {} outside 1..={MAX_CONTEXT}",
        opts.max_context
    );
    ensure!(
        cfg.rope_dim < cfg.head_dim,
        InvalidArgument,
        "tessera map: rope_dim {} leaves no latent width at head_dim {}",
        cfg.rope_dim,
        cfg.head_dim
    );
    let latent = (cfg.head_dim - cfg.rope_dim) as u64;
    let dsa = &cfg.dsa;
    // Our DSA runs its own indexer in every self layer; the tessera
    // `every` divisor counts MoE layers past the dense prefix.
    let index = Some(TesseraIndexConfig {
        heads: dsa.num_heads as u64,
        dim: dsa.head_dim as u64,
        keep: dsa.topk_tokens as u64,
        every: 1,
        rope_interleave: true,
    });
    let mapped = TesseraMlaConfig {
        vocab: cfg.vocab_size as u64,
        hidden: cfg.hidden_size as u64,
        layers: cfg.n_self_layers as u64,
        heads: cfg.n_heads as u64,
        // Per-head value width: the latent part of the 512-wide
        // absorbed row (values never read the rope part).
        head_dim: latent,
        ffn: cfg.moe.intermediate as u64,
        max_seqs: opts.max_seqs,
        max_context: opts.max_context.min(cfg.max_position_embeddings as u64),
        dense_layers: 0,
        nope: latent,
        rope: cfg.rope_dim as u64,
        rope_theta: cfg.rope_base as f32,
        q_latent: cfg.q_lora_rank as u64,
        latent,
        // Unused with zero dense layers; keep the routed width so the
        // description stays self-consistent.
        dense_ffn: cfg.moe.intermediate as u64,
        experts: cfg.moe.num_routed as u64,
        top_k: cfg.moe.num_activated as u64,
        // Our router renormalizes bias-free sigmoid scores (V3.2
        // noaux-tc semantics); the tessera scale multiplier is 1.0.
        route_scale: 1.0,
        index,
        eps: cfg.rms_eps,
        multimodal: false,
    };
    mapped.validate()?;
    let report = coverage_report(cfg, &mapped);
    Ok((mapped, report))
}

/// The per-feature mapping report (module docs list the divergences).
fn coverage_report(cfg: &ModelConfig, mapped: &TesseraMlaConfig) -> CoverageReport {
    let e =
        |what: &'static str, status: Coverage, note: String| CoverageEntry { what, status, note };
    let entries = vec![
        e(
            "embedding + final norm + lm head",
            Coverage::Covered,
            format!(
                "vocab {} x hidden {} binds directly; tied heads bind the \
                 embedding row matrix to the head",
                mapped.vocab, mapped.hidden
            ),
        ),
        e(
            "MLA input geometry",
            Coverage::Covered,
            format!(
                "q-LoRA rank {} and the token-level compressed width {} map \
                 one-to-one (q_a/q_b/kv_a/kv_norm)",
                mapped.q_latent, mapped.latent
            ),
        ),
        e(
            "MLA per-head key/value split",
            Coverage::Approximated,
            format!(
                "our single {}-wide absorbed row maps to their per-head \
                 key {}+{} and value {} split (same bits, other tiling)",
                cfg.head_dim, mapped.nope, mapped.rope, mapped.head_dim
            ),
        ),
        e(
            "grouped output-LoRA (wv_proj x wo_proj)",
            Coverage::Approximated,
            format!(
                "their single per-head output matrix binds only after an \
                 offline fold of our {} groups of rank {} (see docs/TESSERA.md)",
                cfg.o_groups, cfg.o_lora_rank
            ),
        ),
        e(
            "interleaved RoPE",
            Coverage::Covered,
            format!(
                "rope base {} carried; the traced graph uses Adjacent pairs \
                 (elements 2j/2j+1), the interleaved layout our V4.1 rows \
                 use — pinned by the bridge run over the real tracer",
                cfg.rope_base
            ),
        ),
        e(
            "DSA lightning indexer",
            Coverage::Approximated,
            format!(
                "scoring heads {} x {} and keep {} map; the conv cascade, \
                 lightning-quant blocks and per-block pre-selection have no \
                 description-side form yet (indexed-keys family match, not \
                 exact)",
                cfg.dsa.num_heads, cfg.dsa.head_dim, cfg.dsa.topk_tokens
            ),
        ),
        e(
            "DeepSeekMoE (routed + shared + noaux-tc)",
            Coverage::Approximated,
            format!(
                "{} routed experts, {} activated, {} shared map; group_size \
                 {} > 1 and the selection-only bias semantics are noted for \
                 the weights-prep step",
                cfg.moe.num_routed, cfg.moe.num_activated, cfg.moe.num_shared, cfg.moe.group_size
            ),
        ),
        e(
            "attn_sink",
            Coverage::Pending,
            "their Attend op carries sinks but the MLA description declares \
             none; bind when the description grows a sink field"
                .to_string(),
        ),
        e(
            "YOCO cross-decoder (cross-attn + SWA + MoE)",
            Coverage::Pending,
            format!(
                "the description family is a dense+MoE stack; cross-attention \
                 into the last self layer's cache (window {}) and the SWA ring \
                 (window {}) need a description upstream",
                cfg.cross_attn_window, cfg.swa_window
            ),
        ),
        e(
            "MTP draft module",
            Coverage::Pending,
            "our DSpark verification and MTP rollback stay native; their \
             speculate crate drafts from its own target description"
                .to_string(),
        ),
        e(
            "V4.1 FP8/FP4 KV row formats",
            Coverage::Pending,
            format!(
                "kept-row dtype variants past bf16 (cache format {:?}) wait \
                 for the tessera kept-row dtype support",
                cfg.cache
            ),
        ),
    ];
    CoverageReport { entries }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v41() -> ModelConfig {
        // The empty object parses to the documented V4.1-Flash defaults.
        ModelConfig::from_json(&Json::parse("{}").unwrap()).unwrap()
    }

    #[test]
    fn v41_defaults_map_onto_the_reference_geometry() {
        let (m, report) = map_model_config(&v41(), &MapOptions::default()).unwrap();
        // FlashMLA V4.1: 512-wide rows = 448 latent + 64 rope, q-LoRA
        // 1536, head count from the default config.
        assert_eq!(m.nope, 448);
        assert_eq!(m.rope, 64);
        assert_eq!(m.head_dim, 448);
        assert_eq!(m.latent, 448);
        assert_eq!(m.q_latent, 1536);
        assert_eq!(m.rope_theta, 10000.0);
        assert_eq!(m.dense_layers, 0);
        // Our stack routes every layer; the indexer runs everywhere.
        let ix = m.index.unwrap();
        assert_eq!(ix.heads, v41().dsa.num_heads as u64);
        assert_eq!(ix.dim, 112);
        assert_eq!(ix.keep, 2048);
        assert_eq!(ix.every, 1);
        // The mapped layer count is the self-decoder split.
        assert_eq!(m.layers, v41().n_self_layers as u64);
        // Router: noaux-tc renormalized sigmoid -> scale 1.0.
        assert_eq!(m.route_scale, 1.0);
        // MoE geometry straight through.
        assert_eq!(m.experts, v41().moe.num_routed as u64);
        assert_eq!(m.top_k, v41().moe.num_activated as u64);
        assert_eq!(m.ffn, v41().moe.intermediate as u64);
        // The YOCO cross stack is the pending line, not silently dropped.
        assert!(report
            .entries
            .iter()
            .any(|e| e.what.contains("YOCO") && e.status == Coverage::Pending));
        // Nothing else is pending in the default (bf16) configuration
        // beyond the four named: attn_sink, the YOCO cross stack, MTP
        // and the packed KV row formats.
        assert_eq!(report.count(Coverage::Pending), 4);
    }

    #[test]
    fn json_round_trip() {
        let (m, _) = map_model_config(&v41(), &MapOptions::default()).unwrap();
        let back = TesseraMlaConfig::from_json(&m.to_json()).unwrap();
        assert_eq!(back, m);
        // f32 spellings survive the JSON f64 hop.
        assert_eq!(back.eps, m.eps);
        assert_eq!(back.rope_theta, m.rope_theta);
    }

    #[test]
    fn missing_field_is_an_error() {
        let text = r#"{"vocab": 100}"#;
        let err = TesseraMlaConfig::from_json(&Json::parse(text).unwrap()).unwrap_err();
        assert!(err.to_string().contains("hidden"), "{err}");
    }

    #[test]
    fn zero_geometry_is_rejected() {
        let (mut m, _) = map_model_config(&v41(), &MapOptions::default()).unwrap();
        m.heads = 0;
        assert!(m.validate().is_err());
        // Zero dense layers stay legal (our stack routes every layer).
        m.heads = 2;
        m.dense_layers = 0;
        assert!(m.validate().is_ok());
    }

    #[test]
    fn rope_wider_than_row_has_no_split() {
        let mut cfg = v41();
        cfg.rope_dim = cfg.head_dim;
        let err = map_model_config(&cfg, &MapOptions::default()).unwrap_err();
        assert!(err.to_string().contains("latent width"), "{err}");
    }

    #[test]
    fn options_bounds_are_enforced() {
        for bad in [0u64, MAX_SEQS + 1] {
            let err = map_model_config(
                &v41(),
                &MapOptions {
                    max_seqs: bad,
                    max_context: 1024,
                },
            )
            .unwrap_err();
            assert!(err.to_string().contains("max_seqs"), "{err}");
        }
        let err = map_model_config(
            &v41(),
            &MapOptions {
                max_seqs: 8,
                max_context: MAX_CONTEXT * 2,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("max_context"), "{err}");
    }

    #[test]
    fn max_context_is_capped_by_the_model_positions() {
        // Within the option bounds but past the model's position
        // limit: the mapped bound clamps to the model.
        let (m, _) = map_model_config(
            &v41(),
            &MapOptions {
                max_seqs: 8,
                max_context: 1 << 20,
            },
        )
        .unwrap();
        assert_eq!(m.max_context, v41().max_position_embeddings as u64);
        assert!(m.max_context < (1 << 20));
    }

    #[test]
    fn coverage_report_json_shape() {
        let (_, report) = map_model_config(&v41(), &MapOptions::default()).unwrap();
        let arr = report.to_json();
        let entries = arr.as_arr().unwrap();
        assert_eq!(entries.len(), report.entries.len());
        for (item, entry) in entries.iter().zip(&report.entries) {
            assert_eq!(item.get("what").unwrap().as_str().unwrap(), entry.what);
            assert_eq!(
                item.get("status").unwrap().as_str().unwrap(),
                entry.status_str()
            );
        }
    }
}
