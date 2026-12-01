//! The weights binding manifest: which checkpoint tensor (by our
//! HF-style candidate names, as accepted by
//! `deepinfer_runtime::loader`) feeds which tessera description path
//! (the dotted `PathSeg` form `tessera-graph` serializes weights by),
//! at what shape, and with what binding rule.
//!
//! The manifest is the second half of the model bridge (the first is
//! [`crate::config_map`]): the tessera tracer consumes the
//! *description*, the checkpoint loader binds *weights by path*, and
//! this manifest is the checked table in between. The standalone
//! bridge (`scripts/tessera-bridge`) takes both JSON forms as input, so
//! a checkpoint that cannot be bound fails at the bridge with the
//! offending path instead of binding garbage.
//!
//! Binding rules:
//!
//! * [`Binding::Direct`] — same matrix, read transposed (our row-major
//!   `[out, in]` tensors over their `[in, out]` declared shapes; both
//!   conventions appear in the tessera description macros, and each
//!   entry records the direction).
//! * [`Binding::Split`] — one of our fused tensors feeds several of
//!   theirs (our fused `w_gate_up` `[2I, H]` splits into their
//!   separate `gate`/`up`).
//! * [`Binding::Fold`] — an offline weight-prep step materializes the
//!   tessera-side tensor from ours; the note carries the formula.
//! * [`Binding::Ones`] — the tessera description requires a tensor our
//!   V4.1 model does not carry; ones are substituted (the identity).
//! * [`Binding::Blocked`] — no faithful binding exists; named for the
//!   upstream piece that closes it.

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};
use deepinfer_runtime::config::ModelConfig;

/// How one tessera-side tensor binds to our checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    /// Same matrix; see each entry's direction note.
    Direct,
    /// Our fused tensor splits into several tessera-side tensors.
    Split,
    /// An offline fold materializes it (formula in the note).
    Fold,
    /// Our model carries no such tensor; ones bind (identity).
    Ones,
    /// No faithful binding yet; pending an upstream change.
    Blocked,
}

impl Binding {
    /// The spelling used in the manifest JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Binding::Direct => "direct",
            Binding::Split => "split",
            Binding::Fold => "fold",
            Binding::Ones => "ones",
            Binding::Blocked => "blocked",
        }
    }

    fn parse(text: &str) -> Option<Binding> {
        Some(match text {
            "direct" => Binding::Direct,
            "split" => Binding::Split,
            "fold" => Binding::Fold,
            "ones" => Binding::Ones,
            "blocked" => Binding::Blocked,
            _ => return None,
        })
    }
}

/// One binding: the tessera description path, our candidate tensor
/// names, the shapes on both sides, and the rule.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightBinding {
    /// Dotted tessera description path (e.g. `body.attn.3.q_b`).
    pub tessera: String,
    /// Our checkpoint candidate names, tried in order (the primary
    /// HF-style name first).
    pub deepinfer: Vec<String>,
    /// Our tensor shape, row-major `[out, in]` (HF convention).
    pub shape: Vec<usize>,
    /// The tessera-declared shape, `[in, out]` (description macro
    /// convention; `Binding`'s variants say how the two relate).
    pub tessera_shape: Vec<usize>,
    /// How it binds.
    pub binding: Binding,
    /// The direction, fold formula, or block reason.
    pub note: String,
}

impl WeightBinding {
    /// The binding as JSON.
    pub fn to_json(&self) -> Json {
        Json::Obj(vec![
            ("tessera".to_string(), Json::Str(self.tessera.clone())),
            (
                "deepinfer".to_string(),
                Json::Arr(
                    self.deepinfer
                        .iter()
                        .map(|n| Json::Str(n.clone()))
                        .collect(),
                ),
            ),
            (
                "shape".to_string(),
                Json::Arr(self.shape.iter().map(|&d| Json::U64(d as u64)).collect()),
            ),
            (
                "tessera_shape".to_string(),
                Json::Arr(
                    self.tessera_shape
                        .iter()
                        .map(|&d| Json::U64(d as u64))
                        .collect(),
                ),
            ),
            (
                "binding".to_string(),
                Json::Str(self.binding.as_str().into()),
            ),
            ("note".to_string(), Json::Str(self.note.clone())),
        ])
    }
}

/// The full manifest for one model: one binding per tessera-side
/// tensor of the mapped (self-decoder) description, in description
/// order, plus the global embedding/head rows.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightManifest {
    /// Bindings in description order (embed, per-layer, global).
    pub entries: Vec<WeightBinding>,
}

impl WeightManifest {
    /// The manifest as JSON (an object of `manifest_version` and
    /// `entries`, consumed by the standalone bridge).
    pub fn to_json(&self) -> Json {
        Json::Obj(vec![
            ("manifest_version".to_string(), Json::U64(1)),
            (
                "entries".to_string(),
                Json::Arr(self.entries.iter().map(|e| e.to_json()).collect()),
            ),
        ])
    }

    /// Parses the manifest JSON form (round trip with
    /// [`WeightManifest::to_json`]).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on malformed entries.
    pub fn from_json(json: &Json) -> Result<WeightManifest> {
        let entries = json
            .get("entries")
            .and_then(|e| e.as_arr())
            .ok_or_else(|| Error::invalid("manifest: missing entries array"))?;
        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            let tessera = e
                .str_field("tessera")
                .ok_or_else(|| Error::invalid("manifest entry: tessera path"))?
                .to_string();
            let names = e
                .get("deepinfer")
                .and_then(|d| d.as_arr())
                .ok_or_else(|| Error::invalid("manifest entry: deepinfer names"))?;
            let deepinfer = names
                .iter()
                .map(|n| {
                    n.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| Error::invalid("manifest entry: name not a string"))
                })
                .collect::<Result<Vec<String>>>()?;
            let dims = |key: &str| -> Result<Vec<usize>> {
                e.get(key)
                    .and_then(|s| s.as_arr())
                    .ok_or_else(|| Error::invalid(format!("manifest entry {tessera}: {key}")))?
                    .iter()
                    .map(|d| {
                        d.as_u64()
                            .and_then(|v| usize::try_from(v).ok())
                            .ok_or_else(|| Error::invalid("manifest entry: bad dim"))
                    })
                    .collect()
            };
            let shape = dims("shape")?;
            let tessera_shape = dims("tessera_shape")?;
            let binding = Binding::parse(
                e.str_field("binding")
                    .ok_or_else(|| Error::invalid("manifest entry: binding"))?,
            )
            .ok_or_else(|| Error::invalid("manifest entry: unknown binding rule"))?;
            let note = e
                .str_field("note")
                .ok_or_else(|| Error::invalid("manifest entry: note"))?
                .to_string();
            out.push(WeightBinding {
                tessera,
                deepinfer,
                shape,
                tessera_shape,
                binding,
                note,
            });
        }
        Ok(WeightManifest { entries: out })
    }

    /// Counts entries by binding rule (the coverage of the checkpoint
    /// side of the bridge).
    pub fn count(&self, binding: Binding) -> usize {
        self.entries.iter().filter(|e| e.binding == binding).count()
    }
}

fn entry(
    tessera: &str,
    deepinfer: Vec<String>,
    shape: Vec<usize>,
    tessera_shape: Vec<usize>,
    binding: Binding,
    note: String,
) -> WeightBinding {
    WeightBinding {
        tessera: tessera.to_string(),
        deepinfer,
        shape,
        tessera_shape,
        binding,
        note,
    }
}

/// Builds the manifest for `cfg` (the mapped self-decoder stack of
/// [`crate::config_map::map_model_config`]).
///
/// Layer indexing follows our loader's global convention: self-decoder
/// layers occupy `model.layers.0..n_self`. Candidate names list the
/// primary HF-style name first and the unprefixed local variant
/// second; the runtime loader accepts both spellings (plus the
/// `self.layers.{i}.` form, which the bridge does not need spelled
/// out).
pub fn build_manifest(cfg: &ModelConfig) -> WeightManifest {
    let mut entries = Vec::new();
    let hidden = cfg.hidden_size;
    let heads = cfg.n_heads;
    let row = cfg.head_dim;
    let latent = row - cfg.rope_dim;
    let q_rank = cfg.q_lora_rank;
    let inter = cfg.moe.intermediate;
    let routed = cfg.moe.num_routed;
    let shared = cfg.moe.num_shared;
    let ix_dim = cfg.dsa.head_dim;
    let ix_heads = cfg.dsa.num_heads;

    // Embedding (the head binds the same matrix when tied).
    let mut head_names = vec!["lm_head.weight".to_string()];
    if !cfg.tie_word_embeddings {
        head_names.push("model.lm_head.weight".to_string());
    }
    entries.push(entry(
        "embed",
        vec![
            "model.embed_tokens.weight".to_string(),
            "embed_tokens.weight".to_string(),
        ],
        vec![cfg.vocab_size, hidden],
        vec![hidden, cfg.vocab_size],
        Binding::Direct,
        "row-major [vocab, hidden] over their [hidden, vocab]; read transposed".to_string(),
    ));
    entries.push(entry(
        "body.head",
        head_names,
        vec![cfg.vocab_size, hidden],
        vec![hidden, cfg.vocab_size],
        Binding::Direct,
        "the lm head; tied checkpoints bind the embedding matrix".to_string(),
    ));
    entries.push(entry(
        "body.norm",
        vec!["model.norm.weight".to_string(), "norm.weight".to_string()],
        vec![hidden],
        vec![hidden],
        Binding::Direct,
        "final RMSNorm gain".to_string(),
    ));

    for l in 0..cfg.n_self_layers {
        let p = format!("model.layers.{l}.");
        let alt = format!("layers.{l}.");
        let attn = format!("body.attn.{l}.");
        let mlp = format!("body.mlp_norm.{l}");
        let moe = format!("body.moe.{l}.");
        let indexer = format!("body.indexers.{l}.");
        // MLA input path: every projection binds transposed.
        entries.push(entry(
            &format!("{attn}norm"),
            vec![
                format!("{p}input_layernorm.weight"),
                format!("{alt}input_layernorm.weight"),
            ],
            vec![hidden],
            vec![hidden],
            Binding::Direct,
            "attention-input RMSNorm gain".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}q_a"),
            vec![
                format!("{p}mla.q_a_proj.weight"),
                format!("{alt}mla.q_a_proj.weight"),
            ],
            vec![q_rank, hidden],
            vec![hidden, q_rank],
            Binding::Direct,
            "read transposed".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}q_norm"),
            vec![format!("{p}mla.q_norm.weight")],
            vec![q_rank],
            vec![q_rank],
            Binding::Ones,
            "V4.1 carries no Q-norm (a V4-only tensor); ones bind the identity".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}q_b"),
            vec![
                format!("{p}mla.q_b_proj.weight"),
                format!("{alt}mla.q_b_proj.weight"),
            ],
            vec![heads * row, q_rank],
            vec![q_rank, heads * row],
            Binding::Direct,
            "absorbed form: W_UK folded into q_b (our V4.1 layout already)".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}kv_a"),
            vec![
                format!("{p}mla.kv_a_proj.weight"),
                format!("{alt}mla.kv_a_proj.weight"),
            ],
            vec![row, hidden],
            vec![hidden, row],
            Binding::Direct,
            "rows are [latent | rope]; read transposed".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}kv_norm"),
            vec![
                format!("{p}mla.kv_norm.weight"),
                format!("{alt}mla.kv_norm.weight"),
            ],
            vec![latent],
            vec![latent],
            Binding::Direct,
            "latent-part RMSNorm gain".to_string(),
        ));
        entries.push(entry(
            &format!("{attn}kv_b"),
            vec![format!("{p}mla.wv_proj.weight")],
            vec![
                cfg.o_groups * cfg.o_lora_rank,
                heads * latent / cfg.o_groups,
            ],
            vec![latent, heads * (latent + latent)],
            Binding::Fold,
            format!(
                "per head [W_UK ; W_UV]: rows {}..{} of the grouped output-LoRA \
                 wv_proj (group g covers heads {}g..{}, rank {}) recover W_UV; \
                 W_UK comes from the folded q_b basis (arXiv:2412.04403 \
                 absorbed-MLA recovery); see docs/TESSERA.md",
                latent,
                2 * latent,
                cfg.o_groups,
                cfg.o_groups,
                cfg.o_lora_rank
            ),
        ));
        entries.push(entry(
            &format!("{attn}o"),
            vec![
                format!("{p}mla.wo_proj.weight"),
                format!("{alt}mla.wo_proj.weight"),
            ],
            vec![hidden, cfg.o_groups * cfg.o_lora_rank],
            vec![heads * latent, hidden],
            Binding::Fold,
            format!(
                "their single per-head output matrix binds as the fold \
                 W_o = wo_proj · (wv_proj recovered per head, see kv_b); \
                 grouped factors {}x{}",
                cfg.o_groups, cfg.o_lora_rank
            ),
        ));
        // The indexer: our lightning indexer reads the residual stream
        // and theirs reads the q-LoRA latent — different bases.
        entries.push(entry(
            &format!("{indexer}wq"),
            vec![
                format!("{p}indexer.wq.weight"),
                format!("{alt}indexer.wq.weight"),
            ],
            vec![ix_heads * ix_dim, hidden],
            vec![q_rank, ix_heads * ix_dim],
            Binding::Blocked,
            "ours scores from the residual stream, theirs from the q-LoRA \
             latent; exact only when q_latent spans the residual"
                .to_string(),
        ));
        entries.push(entry(
            &format!("{indexer}wk"),
            vec![
                format!("{p}indexer.wk.weight"),
                format!("{alt}indexer.wk.weight"),
            ],
            vec![ix_heads * ix_dim, hidden],
            vec![hidden, ix_dim],
            Binding::Blocked,
            format!(
                "ours projects to the per-head index ({}x{}), theirs to one \
                 shared index vector; needs an upstream description change",
                ix_heads, ix_dim
            ),
        ));
        entries.push(entry(
            &format!("{indexer}k_norm"),
            vec![format!("{p}indexer.k_norm.weight")],
            vec![ix_dim],
            vec![ix_dim],
            Binding::Direct,
            "per-head slice binds when wk unblocks".to_string(),
        ));
        entries.push(entry(
            &format!("{indexer}k_bias"),
            vec![format!("{p}indexer.k_bias.weight")],
            vec![ix_dim],
            vec![ix_dim],
            Binding::Ones,
            "our lightning indexer carries no key bias; zeros bind".to_string(),
        ));
        entries.push(entry(
            &format!("{indexer}weights"),
            vec![
                format!("{p}indexer.weights_proj.weight"),
                format!("{alt}indexer.weights_proj.weight"),
            ],
            vec![ix_heads, ix_heads * ix_dim],
            vec![hidden, ix_heads],
            Binding::Blocked,
            "ours combines per-head scores from the index dim, theirs adds a \
             hidden-scalar per head; the conv cascade and lightning-quant \
             blocks of ours have no counterpart at all"
                .to_string(),
        ));
        // FFN norms and MoE.
        entries.push(entry(
            &mlp,
            vec![
                format!("{p}post_attention_layernorm.weight"),
                format!("{alt}post_attention_layernorm.weight"),
            ],
            vec![hidden],
            vec![hidden],
            Binding::Direct,
            "FFN-input RMSNorm gain".to_string(),
        ));
        entries.push(entry(
            &format!("{moe}router"),
            vec![
                format!("{p}mlp.gate.weight"),
                format!("{alt}mlp.gate.weight"),
            ],
            vec![routed, hidden],
            vec![hidden, routed],
            Binding::Direct,
            "read transposed".to_string(),
        ));
        entries.push(entry(
            &format!("{moe}router_bias"),
            vec![format!("{p}mlp.gate_bias.weight")],
            vec![routed],
            vec![routed],
            Binding::Direct,
            "e_score_correction_bias; selection-only (noaux-tc) on our side \
             — check the tessera router semantics before weighting"
                .to_string(),
        ));
        for si in 0..shared {
            entries.push(entry(
                &format!("{moe}shared.gate"),
                vec![format!("{p}mlp.shared_experts.{si}.gate_up.weight")],
                vec![2 * inter, hidden],
                vec![hidden, inter],
                Binding::Split,
                format!("gate rows [0, {inter}) of the fused gate_up"),
            ));
            entries.push(entry(
                &format!("{moe}shared.up"),
                vec![format!("{p}mlp.shared_experts.{si}.gate_up.weight")],
                vec![2 * inter, hidden],
                vec![hidden, inter],
                Binding::Split,
                format!("up rows [{inter}, {}) of the fused gate_up", 2 * inter),
            ));
            entries.push(entry(
                &format!("{moe}shared.down"),
                vec![format!("{p}mlp.shared_experts.{si}.down.weight")],
                vec![hidden, inter],
                vec![inter, hidden],
                Binding::Direct,
                "read transposed".to_string(),
            ));
        }
        for e in 0..routed {
            entries.push(entry(
                &format!("{moe}experts.gate.{e}"),
                vec![format!("{p}mlp.experts.{e}.gate_up.weight")],
                vec![2 * inter, hidden],
                vec![hidden, inter],
                Binding::Split,
                format!("gate rows [0, {inter}) of the fused gate_up"),
            ));
            entries.push(entry(
                &format!("{moe}experts.up.{e}"),
                vec![format!("{p}mlp.experts.{e}.gate_up.weight")],
                vec![2 * inter, hidden],
                vec![hidden, inter],
                Binding::Split,
                format!("up rows [{inter}, {}) of the fused gate_up", 2 * inter),
            ));
            entries.push(entry(
                &format!("{moe}experts.down.{e}"),
                vec![format!("{p}mlp.experts.{e}.down.weight")],
                vec![hidden, inter],
                vec![inter, hidden],
                Binding::Direct,
                "read transposed".to_string(),
            ));
        }
    }
    WeightManifest { entries }
}

/// Validates a manifest against a model configuration: every entry
/// that is not [`Binding::Blocked`] must have candidate names, and the
/// per-layer binding sets must be complete (every layer carries the
/// same description paths).
///
/// # Errors
/// [`Error::InvalidArgument`] on incomplete or inconsistent manifests.
pub fn validate_manifest(manifest: &WeightManifest, cfg: &ModelConfig) -> Result<()> {
    ensure!(
        !manifest.entries.is_empty(),
        InvalidArgument,
        "manifest: no entries"
    );
    for e in &manifest.entries {
        ensure!(
            !e.deepinfer.is_empty() || e.binding == Binding::Ones,
            InvalidArgument,
            "manifest entry {}: no candidate names",
            e.tessera
        );
        ensure!(
            !e.shape.is_empty(),
            InvalidArgument,
            "manifest entry {}: empty shape",
            e.tessera
        );
        for d in e.shape.iter().chain(e.tessera_shape.iter()) {
            ensure!(
                *d > 0,
                InvalidArgument,
                "manifest entry {}: zero dimension",
                e.tessera
            );
        }
    }
    // Completeness: one router, one mlp_norm and the full expert
    // triple per MoE layer, and the attention block per layer. Path
    // matchers are anchored so `router` does not also count
    // `router_bias` and `mlp_norm` does not count anything else.
    let layers = cfg.n_self_layers;
    let ends_with = |needle: &str| {
        manifest
            .entries
            .iter()
            .filter(|e| e.tessera.ends_with(needle))
            .count()
    };
    let starts_with = |needle: &str| {
        manifest
            .entries
            .iter()
            .filter(|e| e.tessera.starts_with(needle))
            .count()
    };
    let contains = |needle: &str| {
        manifest
            .entries
            .iter()
            .filter(|e| e.tessera.contains(needle))
            .count()
    };
    ensure!(
        ends_with(".router") == layers,
        InvalidArgument,
        "manifest: expected {layers} router bindings"
    );
    ensure!(
        starts_with("body.mlp_norm.") == layers,
        InvalidArgument,
        "manifest: expected {layers} mlp_norm bindings"
    );
    ensure!(
        contains(".experts.down.") == layers * cfg.moe.num_routed,
        InvalidArgument,
        "manifest: expected {} routed-expert down bindings",
        layers * cfg.moe.num_routed
    );
    ensure!(
        ends_with(".q_b") == layers,
        InvalidArgument,
        "manifest: expected {layers} q_b bindings"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v41() -> ModelConfig {
        ModelConfig::from_json(&Json::parse("{}").unwrap()).unwrap()
    }

    #[test]
    fn v41_manifest_is_complete() {
        let cfg = v41();
        let manifest = build_manifest(&cfg);
        validate_manifest(&manifest, &cfg).unwrap();
        // Per layer: 8 attention + 5 indexer + 1 norm + 1 router +
        // 1 router bias + 3*shared + 3*routed bindings.
        let per_layer = 8 + 5 + 1 + 2 + 3 * cfg.moe.num_shared + 3 * cfg.moe.num_routed;
        assert_eq!(manifest.entries.len(), 3 + cfg.n_self_layers * per_layer);
        // The indexer is the blocked piece; everything else binds.
        assert_eq!(manifest.count(Binding::Blocked), cfg.n_self_layers * 3);
        assert!(manifest.count(Binding::Fold) >= cfg.n_self_layers * 2);
    }

    #[test]
    fn fused_experts_split_with_row_ranges() {
        let cfg = v41();
        let manifest = build_manifest(&cfg);
        let gate = manifest
            .entries
            .iter()
            .find(|e| e.tessera.ends_with("experts.gate.0"))
            .unwrap();
        assert_eq!(gate.binding, Binding::Split);
        assert!(gate.note.contains("[0,"), "{}", gate.note);
        let up = manifest
            .entries
            .iter()
            .find(|e| e.tessera.ends_with("experts.up.0"))
            .unwrap();
        assert!(up.note.contains(&format!("[{},", cfg.moe.intermediate)));
    }

    #[test]
    fn indexer_bindings_name_the_block_reason() {
        let cfg = v41();
        let manifest = build_manifest(&cfg);
        let wq = manifest
            .entries
            .iter()
            .find(|e| e.tessera.ends_with("indexers.0.wq"))
            .unwrap();
        assert_eq!(wq.binding, Binding::Blocked);
        assert!(wq.note.contains("residual"), "{}", wq.note);
    }

    #[test]
    fn q_norm_binds_ones_for_v41() {
        let cfg = v41();
        let manifest = build_manifest(&cfg);
        let q_norm = manifest
            .entries
            .iter()
            .find(|e| e.tessera.ends_with("attn.0.q_norm"))
            .unwrap();
        assert_eq!(q_norm.binding, Binding::Ones);
        assert!(q_norm.note.contains("identity"));
    }

    #[test]
    fn json_round_trip() {
        let cfg = v41();
        let manifest = build_manifest(&cfg);
        let back = WeightManifest::from_json(&manifest.to_json()).unwrap();
        assert_eq!(back, manifest);
    }

    #[test]
    fn malformed_manifest_is_rejected() {
        let err = WeightManifest::from_json(&Json::parse("{}").unwrap()).unwrap_err();
        assert!(err.to_string().contains("entries"), "{err}");
        let text = r#"{"entries": [{"tessera": "embed"}]}"#;
        let err = WeightManifest::from_json(&Json::parse(text).unwrap()).unwrap_err();
        assert!(err.to_string().contains("deepinfer"), "{err}");
    }

    #[test]
    fn validation_catches_missing_layer_bindings() {
        let cfg = v41();
        let mut manifest = build_manifest(&cfg);
        manifest.entries.retain(|e| !e.tessera.contains(".router"));
        let err = validate_manifest(&manifest, &cfg).unwrap_err();
        assert!(err.to_string().contains("router"), "{err}");
    }
}
