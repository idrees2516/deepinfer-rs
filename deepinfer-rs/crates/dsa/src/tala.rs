//! Token-Anchored Latent Attention (TALA, arXiv:2611.39694) — the
//! representation half: configuration, weights, latent writers and the
//! additive KV decode, plus the persistent-storage accounting.
//!
//! TALA breaks the KV-cache bottleneck of looped Transformers by splitting
//! each cached KV latent into two additive components (the paper's
//! Eq. 13–14):
//!
//! * a **base** latent `b = W_B^DKV · h^(0)` derived once from the token's
//!   *initial* representation (`h^(0)`, before any contextual attention),
//!   shared across **all** physical layers and recursions (full-stack
//!   sharing, `G = L`; grouped sharing `G < L` writes one base per group
//!   of `G` consecutive layers from the recursion-1 state at the group's
//!   first layer, Eq. 21–22);
//! * a compact **stage** latent `s_ℓ^(r) = W_ℓ,S^DKV · h_ℓ^(r)` written by
//!   every layer execution (layer `ℓ`, recursion `r`), with uniform widths
//!   across recursions (the §4.6 ablation: uniform `1:1:1:1` beats the
//!   nonuniform `0:2:1:1` allocation).
//!
//! Every reader decodes the pair additively into content keys/values with
//! layer-specific up-projections shared across recursions (the looped
//! weight-tying principle):
//!
//! ```text
//! k_ℓ^C,(r) = W_ℓ,B^UK · b  +  W_ℓ,S^UK · s_ℓ^(r)
//! v_ℓ^C,(r) = W_ℓ,B^UV · b  +  W_ℓ,S^UV · s_ℓ^(r)
//! ```
//!
//! so at a fixed layer the base contribution is identical across
//! recursions while each recursion adds its own stage at every historical
//! position. Positional information rides a decoupled RoPE key of width
//! `d_p = 32` per token per physical layer, shared across heads and
//! recursions (paper A.1).
//!
//! The base-writer variants of paper appendix C.1 are collected here:
//! the token projection (default), the learned token table, and the four
//! context-augmented writers (bigram, width-4 causal conv, gated base,
//! hashed bigram table). The split-base variant (independent key/value
//! bases, C.1 "Base factorization") lays the base out as
//! `[d_BK | d_BV]`.
//!
//! The reader half (full-history attention, the global–local `+SWA`
//! policy, the incremental cache) lives in [`crate::tala_attn`]; the
//! pretraining memory-reuse diagnostic and the §3.3 attention identities
//! live in [`crate::tala_diag`].

use deepinfer_core::json::Json;
use deepinfer_core::math::dot;
use deepinfer_core::norm::rms_mean_square;
use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Error, Result};

use crate::{checked_dim, ensure_finite};

/// Default positional-state width `d_p` (paper A.1: "one width-`d_p=32`
/// positional state per token and physical layer").
pub const DEFAULT_POS_DIM: usize = 32;

/// Default width-4 causal conv kernel for the [`BaseWriter::Conv`]
/// variant (paper C.1: "a width-four causal depthwise filter over the
/// current and three preceding embeddings").
pub const CONV_WRITER_TAPS: usize = 4;

/// Default learned-pair table geometry for the [`BaseWriter::Hash`]
/// variant (paper C.1: "a learned 65,536×64 table", projected to the base
/// width by a learned map).
pub const HASH_TABLE_ROWS: usize = 65_536;
/// Row width of the [`BaseWriter::Hash`] pair table (paper C.1: 64).
pub const HASH_TABLE_COLS: usize = 64;

/// Upper bounds (DoS guards, matching the crate's other mode/config
/// bounds).
pub const MAX_LAYERS: usize = 1024;
/// Upper bound on recursions R.
pub const MAX_RECURSIONS: usize = 64;
/// Upper bound on any latent width.
pub const MAX_LATENT_DIM: usize = 1 << 16;
/// Upper bound on the vocab-sized writer tables.
pub const MAX_VOCAB: usize = 1 << 20;

/// How the shared base latent is constructed from the token (paper §3.2
/// "Token-anchored latent attention" and appendix C.1 "Token tables and
/// direct token readouts" / "Context-augmented base writers").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseWriter {
    /// The paper default: `b = W_B^DKV · h^(0)` — a projection of the
    /// existing input embedding, no additional learned table (§3.2).
    Token,
    /// A learned `vocab × d_B` lookup shared across all layers (C.1
    /// "TALA (learned table)"; the paper reports it trades a lower NLL
    /// for lower downstream averages than the embedding projection).
    TokenTable,
    /// `b = W_B·e_j + W_big·e_{j-1}` — a learned linear projection of
    /// the preceding embedding added to the current-token base (C.1
    /// "TALA (bigram)"); the bigram term is zero at document starts.
    Bigram,
    /// A width-4 causal depthwise filter over the current and three
    /// preceding embeddings, then the base projection (C.1 "TALA
    /// (conv)"); out-of-document embeddings contribute zero.
    Conv,
    /// The mean of the available previous three embeddings projected
    /// into an elementwise `1 + tanh(·)` gate on the current-token base
    /// (C.1 "TALA (gated Base)"; the best-NIAH context writer at
    /// 77.14%); the context vector is zero at document starts.
    Gated,
    /// The ordered (previous, current) token pair mapped to a row of a
    /// learned `HASH_TABLE_ROWS × HASH_TABLE_COLS` table, projected to
    /// the base width and added to the current-token base (C.1 "TALA
    /// (hash)"; the lowest-NLL context writer); a start-of-document
    /// sentinel supplies the previous-token ID at boundaries.
    Hash,
}

impl BaseWriter {
    /// Stable name (the `base_writer` config token).
    pub fn name(&self) -> &'static str {
        match self {
            BaseWriter::Token => "token",
            BaseWriter::TokenTable => "table",
            BaseWriter::Bigram => "bigram",
            BaseWriter::Conv => "conv",
            BaseWriter::Gated => "gated",
            BaseWriter::Hash => "hash",
        }
    }

    /// Parses the `base_writer` config token.
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on an unknown name.
    pub fn parse_str(raw: &str) -> Result<BaseWriter> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "token" | "embedding" => Ok(BaseWriter::Token),
            "table" | "token_table" | "learned_table" => Ok(BaseWriter::TokenTable),
            "bigram" => Ok(BaseWriter::Bigram),
            "conv" => Ok(BaseWriter::Conv),
            "gated" | "gate" => Ok(BaseWriter::Gated),
            "hash" | "hashed" => Ok(BaseWriter::Hash),
            other => Err(Error::Checkpoint(format!(
                "tala base_writer {other:?}: unknown (expected \
                 token/table/bigram/conv/gated/hash)"
            ))),
        }
    }
}

/// TALA configuration (the geometry of the shared-base + stage latent KV
/// representation).
#[derive(Debug, Clone, PartialEq)]
pub struct TalaConfig {
    /// Model hidden size `d` (the `W^DKV`/query input dim).
    pub hidden: usize,
    /// Physical layers `L` (the shared looped stack depth).
    pub num_layers: usize,
    /// Recursions `R` over the shared stack (`1` = conventional
    /// non-loop Transformer, the paper's §4.4 setting).
    pub recursions: usize,
    /// Attention heads `n_h`.
    pub num_heads: usize,
    /// Per-head content dim `d_h` (content key/value width per head).
    pub head_dim: usize,
    /// Base latent width `d_B` (paper default `d_B = 4·d_S`).
    pub base_dim: usize,
    /// Stage latent width `d_S`, uniform across recursions (the §4.6
    /// ablation's winning `1:1:1:1` allocation).
    pub stage_dim: usize,
    /// Positional-state width `d_p` (default 32, paper A.1).
    pub pos_dim: usize,
    /// Base-sharing span `G`: consecutive physical layers per base
    /// group; `G` divides `L`. `G == L` is full-stack sharing (the
    /// paper's best configuration, base from `h^(0)`); `G < L` writes
    /// one base per group from the recursion-1 state at the group's
    /// first layer (Eq. 21).
    pub group_size: usize,
    /// The base-writer variant (full-stack sharing only; grouped bases
    /// always use the plain [`BaseWriter::Token`] projection).
    pub base_writer: BaseWriter,
    /// Split-base variant (C.1 "Base factorization"): `Some((d_BK,
    /// d_BV))` with `d_BK + d_BV == base_dim` projects the token into
    /// independent key and value bases; keys decode only the first
    /// `d_BK` slice and values the remainder (the paper's 432/432 and
    /// 288/576 splits — allocating more to values raises NIAH).
    pub split_base: Option<(usize, usize)>,
    /// Global–local memory policy window `w` (the `+SWA` variant,
    /// §3.2 "Global–local memory"): `Some(w)` restricts recursions
    /// `r > 1` to the first-recursion global history plus their own
    /// trailing `w`-token local window, jointly attended through one
    /// softmax; `None` is the full-history default.
    pub local_window: Option<usize>,
    /// Whether the looped stack applies LPT-style update normalization
    /// to each recursion's state update (the paper's looped models
    /// "adopt update normalization (Monea et al., 2026)").
    pub update_norm: bool,
    /// Vocabulary size (required by the [`BaseWriter::TokenTable`] and
    /// [`BaseWriter::Hash`] writers; 0 = unavailable).
    pub vocab: usize,
}

impl TalaConfig {
    /// The §3.2 sharing-span sweep geometry (paper Figure 3 / Table 5):
    /// `L = 12`, `R = 4`, base/stage 448/112, `d_p = 32`.
    ///
    /// Hidden size / heads are the reference geometry of this port
    /// (the paper fixes only the latent widths and depths for the
    /// sweep): hidden 1024, 16 heads × 64.
    pub fn looped_sweep() -> Self {
        TalaConfig {
            hidden: 1024,
            num_layers: 12,
            recursions: 4,
            num_heads: 16,
            head_dim: 64,
            base_dim: 448,
            stage_dim: 112,
            pos_dim: DEFAULT_POS_DIM,
            group_size: 12,
            base_writer: BaseWriter::Token,
            split_base: None,
            local_window: None,
            update_norm: true,
            vocab: 0,
        }
    }

    /// The fixed-depth looped Transformer configuration of paper Table 6
    /// ("TALA"): `L = 18`, `R = 4`, hidden 1152, 18 heads × 64, base/stage
    /// 704/176 — 1550.222 persistent BF16 bytes per token per layer.
    pub fn fixed_depth_looped() -> Self {
        TalaConfig {
            hidden: 1152,
            num_layers: 18,
            recursions: 4,
            num_heads: 18,
            head_dim: 64,
            base_dim: 704,
            stage_dim: 176,
            pos_dim: DEFAULT_POS_DIM,
            group_size: 18,
            base_writer: BaseWriter::Token,
            split_base: None,
            local_window: None,
            update_norm: true,
            vocab: 0,
        }
    }

    /// The global–local configuration of paper Table 6 ("TALA+SWA"):
    /// base/stage 1088/272, 64-token local window — 947.8889 bytes per
    /// token per layer, 17,062 bytes per token whole-model, 19.51×
    /// compression over vanilla-LT.
    pub fn global_local() -> Self {
        TalaConfig {
            hidden: 1152,
            num_layers: 18,
            recursions: 4,
            num_heads: 18,
            head_dim: 64,
            base_dim: 1088,
            stage_dim: 272,
            pos_dim: DEFAULT_POS_DIM,
            group_size: 18,
            base_writer: BaseWriter::Token,
            split_base: None,
            local_window: Some(64),
            update_norm: true,
            vocab: 0,
        }
    }

    /// The non-loop Transformer configuration of paper Table 3 / C.1
    /// ("TALA", 450M class): `L = 18`, `R = 1`, hidden 1152, 18 heads ×
    /// 64, base/stage 864/216 — 10,656 persistent BF16 bytes per token at
    /// 4K, the cache-matched-MLA-beating operating point.
    pub fn non_loop() -> Self {
        TalaConfig {
            hidden: 1152,
            num_layers: 18,
            recursions: 1,
            num_heads: 18,
            head_dim: 64,
            base_dim: 864,
            stage_dim: 216,
            pos_dim: DEFAULT_POS_DIM,
            group_size: 18,
            base_writer: BaseWriter::Token,
            split_base: None,
            local_window: None,
            update_norm: false,
            vocab: 0,
        }
    }

    /// Whether the config uses full-stack base sharing (`G == L`, the
    /// token-anchored base from `h^(0)`).
    pub fn is_full_stack(&self) -> bool {
        self.group_size == self.num_layers
    }

    /// The key/value decode fan-ins of the base: `(d_BK, d_BV)` —
    /// `(base_dim, base_dim)` when unsplit (both decodes read the
    /// whole base), `(bk, bv)` of a split with `bk + bv == base_dim`
    /// (keys read the first `bk` slice, values the last `bv`).
    pub fn base_dims(&self) -> (usize, usize) {
        self.split_base.unwrap_or((self.base_dim, self.base_dim))
    }

    /// The number of base groups `L / G`.
    pub fn num_groups(&self) -> usize {
        debug_assert!(self.num_layers % self.group_size == 0);
        self.num_layers / self.group_size.max(1)
    }

    /// The group index of layer `ℓ` (0-based `ℓ`): `⌊ℓ / G⌋`.
    pub fn group_of(&self, layer: usize) -> usize {
        layer / self.group_size.max(1)
    }

    /// The per-head attention-score scaling dim `d_a` (content `d_h` plus
    /// the shared positional width `d_p`; the decoupled-RoPE MLA
    /// convention the paper's `δ = q^C·Δk/√d_a` rides on).
    pub fn score_dim(&self) -> usize {
        self.head_dim + self.pos_dim
    }

    /// Validates the geometry.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] on
    /// non-positive dims, bounds violations, a `group_size` that does
    /// not divide `num_layers`, a non-token base writer or split base
    /// under grouped sharing, or a table/hash writer without a vocab.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.hidden >= 1, InvalidArgument, "tala hidden must be >= 1");
        ensure!(
            (1..=MAX_LAYERS).contains(&self.num_layers),
            OutOfRange,
            "tala num_layers must be in [1, {MAX_LAYERS}] (got {})",
            self.num_layers
        );
        ensure!(
            (1..=MAX_RECURSIONS).contains(&self.recursions),
            OutOfRange,
            "tala recursions must be in [1, {MAX_RECURSIONS}] (got {})",
            self.recursions
        );
        ensure!(self.num_heads >= 1, InvalidArgument, "tala num_heads must be >= 1");
        ensure!(self.head_dim >= 1, InvalidArgument, "tala head_dim must be >= 1");
        for (name, v) in [("base_dim", self.base_dim), ("stage_dim", self.stage_dim)] {
            ensure!(
                (1..=MAX_LATENT_DIM).contains(&v),
                OutOfRange,
                "tala {name} must be in [1, {MAX_LATENT_DIM}] (got {v})"
            );
        }
        ensure!(
            (1..=MAX_LATENT_DIM).contains(&self.pos_dim),
            OutOfRange,
            "tala pos_dim must be in [1, {MAX_LATENT_DIM}] (got {})",
            self.pos_dim
        );
        ensure!(
            self.group_size >= 1 && self.group_size <= self.num_layers,
            OutOfRange,
            "tala group_size must be in [1, num_layers={}] (got {})",
            self.num_layers,
            self.group_size
        );
        ensure!(
            self.num_layers % self.group_size == 0,
            InvalidArgument,
            "tala group_size {} must divide num_layers {}",
            self.group_size,
            self.num_layers
        );
        if !self.is_full_stack() {
            ensure!(
                self.base_writer == BaseWriter::Token && self.split_base.is_none(),
                InvalidArgument,
                "grouped base sharing (G={}) supports only the token writer with an \
                 unsplit base (context-augmented writers and split bases are \
                 full-stack variants, paper C.1)",
                self.group_size
            );
        }
        if let Some((bk, bv)) = self.split_base {
            ensure!(
                bk >= 1 && bv >= 1 && bk + bv == self.base_dim,
                InvalidArgument,
                "tala split_base ({bk}, {bv}) must be positive and sum to base_dim \
                 ({})",
                self.base_dim
            );
        }
        if let Some(w) = self.local_window {
            ensure!(w >= 1, InvalidArgument, "tala local_window must be >= 1 (got {w})");
        }
        match self.base_writer {
            BaseWriter::TokenTable => ensure!(
                (1..=MAX_VOCAB).contains(&self.vocab),
                InvalidArgument,
                "tala base_writer=table requires vocab in [1, {MAX_VOCAB}] (got {})",
                self.vocab
            ),
            BaseWriter::Hash => ensure!(
                (1..=MAX_VOCAB).contains(&self.vocab),
                InvalidArgument,
                "tala base_writer=hash requires vocab in [1, {MAX_VOCAB}] (got {})",
                self.vocab
            ),
            _ => {}
        }
        Ok(())
    }

    /// Parses a TALA configuration from a `config.json` subtree (pass
    /// the `"tala"` object, or a root carrying these keys directly).
    ///
    /// Required: `hidden`, `num_layers`, `num_heads`, `head_dim`,
    /// `base_dim`, `stage_dim`. Optional (defaults): `recursions` = 1,
    /// `pos_dim` = 32, `group_size` = `num_layers` (full-stack),
    /// `base_writer` = `"token"`, `split_base` = null, `local_window` =
    /// null, `update_norm` = false, `vocab` = 0.
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on missing/mistyped keys and bad tokens;
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] from
    /// [`TalaConfig::validate`].
    pub fn from_json(json: &Json) -> Result<TalaConfig> {
        let req = |name: &str| -> Result<usize> {
            let v = json.u64_field(name).ok_or_else(|| {
                Error::Checkpoint(format!("tala config: missing required field {name:?}"))
            })?;
            usize::try_from(v)
                .map_err(|_| Error::Checkpoint(format!("tala config: {name} exceeds usize")))
        };
        let opt = |name: &str| -> Result<Option<usize>> {
            match json.u64_field(name) {
                Some(v) => usize::try_from(v)
                    .map(Some)
                    .map_err(|_| Error::Checkpoint(format!("tala config: {name} exceeds usize"))),
                None => Ok(None),
            }
        };
        let num_layers = req("num_layers")?;
        let cfg = TalaConfig {
            hidden: req("hidden")?,
            num_layers,
            recursions: opt("recursions")?.unwrap_or(1),
            num_heads: req("num_heads")?,
            head_dim: req("head_dim")?,
            base_dim: req("base_dim")?,
            stage_dim: req("stage_dim")?,
            pos_dim: opt("pos_dim")?.unwrap_or(DEFAULT_POS_DIM),
            group_size: opt("group_size")?.unwrap_or(num_layers),
            base_writer: match json.str_field("base_writer") {
                Some(s) => BaseWriter::parse_str(s)?,
                None => BaseWriter::Token,
            },
            split_base: match json.get("split_base").and_then(Json::as_arr) {
                Some(arr) => {
                    if arr.len() != 2 {
                        return Err(Error::Checkpoint(
                            "tala config: split_base must be [key_base, value_base]".into(),
                        ));
                    }
                    let pair: Vec<u64> = arr
                        .iter()
                        .map(|v| {
                            v.as_u64().ok_or_else(|| {
                                Error::Checkpoint("tala config: split_base entries must be \
                                                   integers"
                                    .into())
                            })
                        })
                        .collect::<Result<_>>()?;
                    let bk = usize::try_from(pair[0]).map_err(|_| {
                        Error::Checkpoint("tala config: split_base[0] exceeds usize".into())
                    })?;
                    let bv = usize::try_from(pair[1]).map_err(|_| {
                        Error::Checkpoint("tala config: split_base[1] exceeds usize".into())
                    })?;
                    Some((bk, bv))
                }
                None => None,
            },
            local_window: opt("local_window")?,
            update_norm: json.bool_field("update_norm").unwrap_or(false),
            vocab: opt("vocab")?.unwrap_or(0),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// The token-side inputs of a base writer (the context-augmented writers
/// of paper C.1 need the current embedding, up to three preceding
/// embeddings, and the token IDs).
#[derive(Debug, Clone, Copy)]
pub struct TokenContext<'a> {
    /// The current token's ID.
    pub token_id: u32,
    /// The immediately preceding token's ID, or the start-of-document
    /// sentinel [`TokenContext::BOS_SENTINEL`] at boundaries (the
    /// [`BaseWriter::Hash`] variant).
    pub prev_token_id: u32,
    /// The current token's initial representation `h^(0)` — the input
    /// embedding (post input-layernorm, whatever the checkpoint feeds
    /// layer 1).
    pub embedding: &'a [f32],
    /// Up to three preceding embeddings, ordered nearest-first
    /// (`prev[0]` is the immediately previous token's embedding);
    /// unoccupied slots must be empty slices.
    pub prev: [&'a [f32]; 3],
}

impl TokenContext<'_> {
    /// The start-of-document sentinel for `prev_token_id` (paper C.1:
    /// "a start-of-document sentinel supplies the previous-token ID at
    /// boundaries").
    pub const BOS_SENTINEL: u32 = u32::MAX;
}

/// TALA weights (all buffers row-major `[out, in]`, per paper Eq. 13–14
/// and 21; **all projections are shared across recursions** — the looped
/// parameter-tying principle).
#[derive(Debug, Clone, Default)]
pub struct TalaWeights {
    /// Base down-projections, one per group: `base_dkv[g]` is
    /// `[d_B, hidden]` (`W_{g,B}^DKV`); full-stack sharing carries a
    /// single row.
    pub base_dkv: Vec<Vec<f32>>,
    /// Stage down-projections per layer: `stage_dkv[ℓ]` is
    /// `[d_S, hidden]` (`W_{ℓ,S}^DKV`).
    pub stage_dkv: Vec<Vec<f32>>,
    /// Base key up-projections per layer: `base_uk[ℓ]` is
    /// `[n_h·d_h, d_BK]` (`W_{ℓ,B}^UK`; the key-base slice of a split
    /// base).
    pub base_uk: Vec<Vec<f32>>,
    /// Base value up-projections per layer: `base_uv[ℓ]` is
    /// `[n_h·d_h, d_BV]` (`W_{ℓ,B}^UV`; the value-base slice).
    pub base_uv: Vec<Vec<f32>>,
    /// Stage key up-projections per layer: `stage_uk[ℓ]` is
    /// `[n_h·d_h, d_S]` (`W_{ℓ,S}^UK`).
    pub stage_uk: Vec<Vec<f32>>,
    /// Stage value up-projections per layer: `stage_uv[ℓ]` is
    /// `[n_h·d_h, d_S]` (`W_{ℓ,S}^UV`).
    pub stage_uv: Vec<Vec<f32>>,
    /// Content query projections per layer: `q_content[ℓ]` is
    /// `[n_h·d_h, hidden]`.
    pub q_content: Vec<Vec<f32>>,
    /// Positional query projections per layer: `q_pos[ℓ]` is
    /// `[n_h·d_p, hidden]` (per-head RoPE queries).
    pub q_pos: Vec<Vec<f32>>,
    /// The shared positional-key projection per layer: `k_pos[ℓ]` is
    /// `[d_p, hidden]` (`W_ℓ^KR`; one MQA-style rotated key per token
    /// per layer, shared across heads and recursions).
    pub k_pos: Vec<Vec<f32>>,
    /// Output projections per layer: `out_proj[ℓ]` is
    /// `[hidden, n_h·d_h]`.
    pub out_proj: Vec<Vec<f32>>,
    /// [`BaseWriter::TokenTable`]: `[vocab, d_B]` learned lookup shared
    /// across all layers.
    pub table: Vec<f32>,
    /// [`BaseWriter::Bigram`]: `[d_B, hidden]` projection of the
    /// preceding embedding.
    pub bigram_proj: Vec<f32>,
    /// [`BaseWriter::Conv`]: `[hidden, 4]` causal depthwise taps over
    /// the current and three preceding embeddings.
    pub conv_taps: Vec<f32>,
    /// [`BaseWriter::Gated`]: `[d_B, hidden]` projection of the mean of
    /// the available previous three embeddings into the elementwise
    /// `1 + tanh(·)` gate.
    pub gate_proj: Vec<f32>,
    /// [`BaseWriter::Hash`]: `[HASH_TABLE_ROWS, HASH_TABLE_COLS]`
    /// learned pair table.
    pub hash_table: Vec<f32>,
    /// [`BaseWriter::Hash`]: `[d_B, HASH_TABLE_COLS]` projection of a
    /// table row to the base width.
    pub hash_proj: Vec<f32>,
}

impl TalaWeights {
    /// Deterministic random initialization from `rng` — every buffer
    /// uniform in `[-1/√fan_in, 1/√fan_in]`, consumed in the fixed
    /// order `base_dkv`, `stage_dkv`, `base_uk`, `base_uv`, `stage_uk`,
    /// `stage_uv`, `q_content`, `q_pos`, `k_pos`, `out_proj`, then the
    /// active base-writer's buffers, so identical `(seed, stream)`
    /// pairs always produce bit-identical weights.
    ///
    /// Degenerate geometries (checked-dim overflow) yield empty
    /// buffers; the writers then reject them with dimension errors.
    pub fn from_config(cfg: &TalaConfig, rng: &mut Philox) -> Self {
        let mut w = TalaWeights::default();
        let (d_bk, d_bv) = cfg.base_dims();
        let kv = cfg.num_heads * cfg.head_dim;
        let mut ok = true;
        let mut buf = |rows: usize, cols: usize, rng: &mut Philox| -> Vec<f32> {
            if rows == 0 || cols == 0 || rows.checked_mul(cols).is_none() {
                ok = false;
                return Vec::new();
            }
            let mut v = vec![0.0f32; rows * cols];
            let b = 1.0 / (cols as f32).sqrt();
            rng.fill_uniform(&mut v, -b, b);
            v
        };
        let n_groups = cfg.num_groups();
        w.base_dkv = (0..n_groups).map(|_| buf(cfg.base_dim, cfg.hidden, rng)).collect();
        w.stage_dkv = (0..cfg.num_layers).map(|_| buf(cfg.stage_dim, cfg.hidden, rng)).collect();
        w.base_uk = (0..cfg.num_layers).map(|_| buf(kv, d_bk, rng)).collect();
        w.base_uv = (0..cfg.num_layers).map(|_| buf(kv, d_bv, rng)).collect();
        w.stage_uk = (0..cfg.num_layers).map(|_| buf(kv, cfg.stage_dim, rng)).collect();
        w.stage_uv = (0..cfg.num_layers).map(|_| buf(kv, cfg.stage_dim, rng)).collect();
        w.q_content = (0..cfg.num_layers).map(|_| buf(kv, cfg.hidden, rng)).collect();
        w.q_pos = (0..cfg.num_layers).map(|_| buf(cfg.num_heads * cfg.pos_dim, cfg.hidden, rng)).collect();
        w.k_pos = (0..cfg.num_layers).map(|_| buf(cfg.pos_dim, cfg.hidden, rng)).collect();
        w.out_proj = (0..cfg.num_layers).map(|_| buf(cfg.hidden, kv, rng)).collect();
        match cfg.base_writer {
            BaseWriter::Token => {}
            BaseWriter::TokenTable => w.table = buf(cfg.vocab, cfg.base_dim, rng),
            BaseWriter::Bigram => w.bigram_proj = buf(cfg.base_dim, cfg.hidden, rng),
            BaseWriter::Conv => w.conv_taps = buf(cfg.hidden, CONV_WRITER_TAPS, rng),
            BaseWriter::Gated => w.gate_proj = buf(cfg.base_dim, cfg.hidden, rng),
            BaseWriter::Hash => {
                w.hash_table = buf(HASH_TABLE_ROWS, HASH_TABLE_COLS, rng);
                w.hash_proj = buf(cfg.base_dim, HASH_TABLE_COLS, rng);
            }
        }
        if !ok {
            // Overflowed geometry: hand back empties so the writers
            // fail loudly instead of panicking here.
            return TalaWeights::default();
        }
        w
    }

    /// Validates the weight geometry against `cfg` (lengths of every
    /// buffer).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on any wrong-length buffer.
    pub fn validate(&self, cfg: &TalaConfig) -> Result<()> {
        let (d_bk, d_bv) = cfg.base_dims();
        let kv = checked_dim(cfg.num_heads, cfg.head_dim, "kv width")?;
        let n_groups = cfg.num_groups();
        let expect = |what: &str, got: usize, want: usize| -> Result<()> {
            ensure!(
                got == want,
                DimensionMismatch,
                "tala weights {what}: {got} elements, expected {want}"
            );
            Ok(())
        };
        ensure!(
            self.base_dkv.len() == n_groups,
            DimensionMismatch,
            "tala weights base_dkv: {} groups, expected {n_groups}",
            self.base_dkv.len()
        );
        for (g, buf) in self.base_dkv.iter().enumerate() {
            expect(&format!("base_dkv[{g}]"), buf.len(), cfg.base_dim * cfg.hidden)?;
        }
        let per_layer = [
            ("stage_dkv", &self.stage_dkv, cfg.stage_dim * cfg.hidden),
            ("base_uk", &self.base_uk, kv * d_bk),
            ("base_uv", &self.base_uv, kv * d_bv),
            ("stage_uk", &self.stage_uk, kv * cfg.stage_dim),
            ("stage_uv", &self.stage_uv, kv * cfg.stage_dim),
            ("q_content", &self.q_content, kv * cfg.hidden),
            ("q_pos", &self.q_pos, cfg.num_heads * cfg.pos_dim * cfg.hidden),
            ("k_pos", &self.k_pos, cfg.pos_dim * cfg.hidden),
            ("out_proj", &self.out_proj, cfg.hidden * kv),
        ];
        for (name, bufs, len) in per_layer {
            ensure!(
                bufs.len() == cfg.num_layers,
                DimensionMismatch,
                "tala weights {name}: {} layers, expected {}",
                bufs.len(),
                cfg.num_layers
            );
            for (l, buf) in bufs.iter().enumerate() {
                expect(&format!("{name}[{l}]"), buf.len(), len)?;
            }
        }
        match cfg.base_writer {
            BaseWriter::Token => {}
            BaseWriter::TokenTable => {
                expect("table", self.table.len(), cfg.vocab * cfg.base_dim)?;
            }
            BaseWriter::Bigram => {
                expect("bigram_proj", self.bigram_proj.len(), cfg.base_dim * cfg.hidden)?;
            }
            BaseWriter::Conv => {
                expect(
                    "conv_taps",
                    self.conv_taps.len(),
                    cfg.hidden * CONV_WRITER_TAPS,
                )?;
            }
            BaseWriter::Gated => {
                expect("gate_proj", self.gate_proj.len(), cfg.base_dim * cfg.hidden)?;
            }
            BaseWriter::Hash => {
                expect("hash_table", self.hash_table.len(), HASH_TABLE_ROWS * HASH_TABLE_COLS)?;
                expect("hash_proj", self.hash_proj.len(), cfg.base_dim * HASH_TABLE_COLS)?;
            }
        }
        Ok(())
    }
}

/// The token-anchored base latent, full-stack sharing (paper Eq. 13):
/// applies the configured [`BaseWriter`] variant to `ctx` and writes
/// `d_B` values into `out`.
///
/// * [`BaseWriter::Token`]: `b = W_B^DKV · h^(0)`;
/// * [`BaseWriter::TokenTable`]: `b = table[token_id]`;
/// * [`BaseWriter::Bigram`]: `b = W_B·e_j + W_big·e_{j-1}` (zero bigram
///   term when `prev[0]` is empty);
/// * [`BaseWriter::Conv`]: a width-4 causal depthwise filter over
///   `e_{j-3..j}` (out-of-document embeddings zero), then `W_B·filtered`;
/// * [`BaseWriter::Gated`]: `b = (W_B·e_j) ⊙ (1 + tanh(W_g·mean(prev
///   up to 3)))` (gate zero-vector at document starts);
/// * [`BaseWriter::Hash`]: `b = W_B·e_j + W_hash·table[idx(prev, cur)]`
///   with `idx = (prev · 1_000_003 + cur) mod 65_536` (a deterministic
///   compression of the ordered pair into the paper's 65,536-row table;
///   the table is learned, so the specific hash is a modeling choice).
///
/// # Errors
/// [`Error::DimensionMismatch`] on wrong buffer lengths; the caller
/// must guarantee `ctx.embedding.len() == hidden` and matching
/// `prev`/taps geometry.
pub fn write_base(
    w: &TalaWeights,
    cfg: &TalaConfig,
    ctx: &TokenContext<'_>,
    out: &mut [f32],
) -> Result<()> {
    cfg.validate()?;
    w.validate(cfg)?;
    ensure!(
        out.len() == cfg.base_dim,
        DimensionMismatch,
        "tala base out has {} elems, expected base_dim {}",
        out.len(),
        cfg.base_dim
    );
    ensure!(
        ctx.embedding.len() == cfg.hidden,
        DimensionMismatch,
        "tala base embedding has {} elems, expected hidden {}",
        ctx.embedding.len(),
        cfg.hidden
    );
    ensure_finite(ctx.embedding, "tala base embedding")?;
    let dkv = &w.base_dkv[0];
    match cfg.base_writer {
        BaseWriter::Token => project_row(out, dkv, ctx.embedding, cfg.base_dim, cfg.hidden),
        BaseWriter::TokenTable => {
            ensure!(
                (ctx.token_id as usize) < cfg.vocab,
                OutOfRange,
                "tala base token_id {} beyond vocab {}",
                ctx.token_id,
                cfg.vocab
            );
            let row = ctx.token_id as usize * cfg.base_dim;
            out.copy_from_slice(&w.table[row..row + cfg.base_dim]);
        }
        BaseWriter::Bigram => {
            project_row(out, dkv, ctx.embedding, cfg.base_dim, cfg.hidden);
            if let Some(prev) = first_non_empty(&ctx.prev) {
                ensure!(prev.len() == cfg.hidden, DimensionMismatch,
                    "tala base prev embedding has {} elems, expected hidden {}",
                    prev.len(), cfg.hidden);
                for r in 0..cfg.base_dim {
                    out[r] += dot(&w.bigram_proj[r * cfg.hidden..r * cfg.hidden + cfg.hidden], prev);
                }
            }
        }
        BaseWriter::Conv => {
            // Width-4 causal depthwise filter over e_{j-3..j}: tap k taps
            // the embedding k positions back (k = 0 is the current
            // token); out-of-document embeddings contribute zero.
            let mut filtered = vec![0.0f32; cfg.hidden];
            for d in 0..cfg.hidden {
                let mut acc = w.conv_taps[d * CONV_WRITER_TAPS] * ctx.embedding[d];
                for (k, prev) in ctx.prev.iter().enumerate() {
                    if prev.is_empty() {
                        break; // out-of-document: zero contribution
                    }
                    ensure!(prev.len() == cfg.hidden, DimensionMismatch,
                        "tala base prev embedding has {} elems, expected hidden {}",
                        prev.len(), cfg.hidden);
                    acc += w.conv_taps[d * CONV_WRITER_TAPS + k + 1] * prev[d];
                }
                filtered[d] = acc;
            }
            project_row(out, dkv, &filtered, cfg.base_dim, cfg.hidden);
        }
        BaseWriter::Gated => {
            project_row(out, dkv, ctx.embedding, cfg.base_dim, cfg.hidden);
            // Mean of the AVAILABLE previous embeddings (nearest-first in
            // ctx.prev); the zero vector at document starts (tanh(0) = 0
            // leaves the token-only base untouched).
            let n_avail = ctx.prev.iter().filter(|p| !p.is_empty()).count();
            if n_avail > 0 {
                let mut mean = vec![0.0f32; cfg.hidden];
                for prev in ctx.prev.iter().take(n_avail) {
                    ensure!(!prev.is_empty() && prev.len() == cfg.hidden, DimensionMismatch,
                        "tala base prev embeddings must be hidden-sized and contiguous");
                    for d in 0..cfg.hidden {
                        mean[d] += prev[d];
                    }
                }
                let inv = 1.0 / n_avail as f32;
                for d in 0..cfg.hidden {
                    mean[d] *= inv;
                }
                for r in 0..cfg.base_dim {
                    let g = dot(&w.gate_proj[r * cfg.hidden..r * cfg.hidden + cfg.hidden], &mean);
                    out[r] *= 1.0 + g.tanh();
                }
            }
        }
        BaseWriter::Hash => {
            ensure!(
                (ctx.token_id as usize) < cfg.vocab,
                OutOfRange,
                "tala base token_id {} beyond vocab {}",
                ctx.token_id,
                cfg.vocab
            );
            project_row(out, dkv, ctx.embedding, cfg.base_dim, cfg.hidden);
            let prev_id = if ctx.prev_token_id == TokenContext::BOS_SENTINEL {
                TokenContext::BOS_SENTINEL as u64
            } else {
                ctx.prev_token_id as u64
            };
            // Deterministic ordered-pair hash into the 65,536-row table.
            let idx = ((prev_id.wrapping_mul(1_000_003).wrapping_add(ctx.token_id as u64))
                % HASH_TABLE_ROWS as u64) as usize;
            let row = &w.hash_table[idx * HASH_TABLE_COLS..(idx + 1) * HASH_TABLE_COLS];
            for r in 0..cfg.base_dim {
                out[r] += dot(&w.hash_proj[r * HASH_TABLE_COLS..(r + 1) * HASH_TABLE_COLS], row);
            }
        }
    }
    ensure_finite(out, "tala base")?;
    Ok(())
}

/// The grouped base latent (paper Eq. 21): `b_g = W_{g,B}^DKV · h_{ℓ_g}^(1)`
/// — the recursion-1 pre-attention state at the group's first physical
/// layer `ℓ_g = g·G` (0-based group index `g`). Only the plain
/// [`BaseWriter::Token`] projection is defined for grouped sharing (the
/// context-augmented writers are full-stack variants).
///
/// # Errors
/// [`Error::DimensionMismatch`] on wrong lengths;
/// [`Error::InvalidArgument`] when `h` is empty (a group must be written
/// before its layers run).
pub fn write_base_grouped(
    w: &TalaWeights,
    cfg: &TalaConfig,
    group: usize,
    h: &[f32],
    out: &mut [f32],
) -> Result<()> {
    cfg.validate()?;
    w.validate(cfg)?;
    ensure!(
        group < cfg.num_groups(),
        OutOfRange,
        "tala base group {group} beyond num_groups {}",
        cfg.num_groups()
    );
    ensure!(!h.is_empty(), InvalidArgument, "tala grouped base: empty state");
    ensure!(
        out.len() == cfg.base_dim,
        DimensionMismatch,
        "tala base out has {} elems, expected base_dim {}",
        out.len(),
        cfg.base_dim
    );
    // The grouped writer uses the hidden state length as the fan-in
    // (h_{ℓ_g}^{(1)} has the model width).
    ensure!(
        h.len() == cfg.hidden,
        DimensionMismatch,
        "tala grouped base state has {} elems, expected hidden {}",
        h.len(),
        cfg.hidden
    );
    ensure_finite(h, "tala grouped base state")?;
    project_row(out, &w.base_dkv[group], h, cfg.base_dim, cfg.hidden);
    ensure_finite(out, "tala grouped base")?;
    Ok(())
}

/// The stage latent (paper Eq. 10): `s_ℓ^(r) = W_{ℓ,S}^DKV · h_ℓ^(r)` —
/// every layer execution writes its own compact stage from its current
/// hidden state, uniformly sized across recursions.
///
/// # Errors
/// [`Error::DimensionMismatch`] / [`Error::OutOfRange`] on bad
/// geometry; [`Error::Numerical`] on non-finite input.
pub fn write_stage(
    w: &TalaWeights,
    cfg: &TalaConfig,
    layer: usize,
    recursion: usize,
    h: &[f32],
    out: &mut [f32],
) -> Result<()> {
    w.validate(cfg)?;
    ensure!(layer < cfg.num_layers, OutOfRange,
        "tala stage layer {layer} beyond num_layers {}", cfg.num_layers);
    ensure!(recursion < cfg.recursions, OutOfRange,
        "tala stage recursion {recursion} beyond recursions {}", cfg.recursions);
    ensure!(
        out.len() == cfg.stage_dim,
        DimensionMismatch,
        "tala stage out has {} elems, expected stage_dim {}",
        out.len(),
        cfg.stage_dim
    );
    ensure!(
        h.len() == cfg.hidden,
        DimensionMismatch,
        "tala stage state has {} elems, expected hidden {}",
        h.len(),
        cfg.hidden
    );
    ensure_finite(h, "tala stage state")?;
    project_row(out, &w.stage_dkv[layer], h, cfg.stage_dim, cfg.hidden);
    ensure_finite(out, "tala stage")?;
    Ok(())
}

/// The additive content-key decode (paper Eq. 14, key arm):
/// `k = W_{ℓ,B}^UK · b[..d_BK] + W_{ℓ,S}^UK · s` — the shared-base
/// contribution (identical across recursions at a fixed layer) plus the
/// current stage contribution, into `out` (`n_h·d_h` values).
///
/// Split bases: only the key slice `b[..d_BK]` is read.
///
/// # Errors
/// [`Error::DimensionMismatch`] / [`Error::OutOfRange`] on geometry.
pub fn decode_keys(
    w: &TalaWeights,
    cfg: &TalaConfig,
    layer: usize,
    base: &[f32],
    stage: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (d_bk, _) = cfg.base_dims();
    let base_k = &base[..d_bk.min(base.len())];
    decode_additive(w, cfg, layer, base_k, d_bk, stage, &w.stage_uk, &w.base_uk, out, "keys")
}

/// The additive content-value decode (paper Eq. 14, value arm):
/// `v = W_{ℓ,B}^UV · b[d_BK..] + W_{ℓ,S}^UV · s`.
///
/// Split bases: only the value slice `b[d_BK..]` is read.
///
/// # Errors
/// See [`decode_keys`].
pub fn decode_values(
    w: &TalaWeights,
    cfg: &TalaConfig,
    layer: usize,
    base: &[f32],
    stage: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (_, d_bv) = cfg.base_dims();
    let base_v = &base[base.len() - d_bv.min(base.len())..];
    decode_additive(w, cfg, layer, base_v, d_bv, stage, &w.stage_uv, &w.base_uv, out, "values")
}

/// Shared body of the two additive decodes.
fn decode_additive(
    w: &TalaWeights,
    cfg: &TalaConfig,
    layer: usize,
    base: &[f32],
    d_b: usize,
    stage: &[f32],
    stage_u: &[Vec<f32>],
    base_u: &[Vec<f32>],
    out: &mut [f32],
    what: &str,
) -> Result<()> {
    w.validate(cfg)?;
    ensure!(layer < cfg.num_layers, OutOfRange,
        "tala decode layer {layer} beyond num_layers {}", cfg.num_layers);
    let kv = checked_dim(cfg.num_heads, cfg.head_dim, "tala decode kv width")?;
    ensure!(out.len() == kv, DimensionMismatch,
        "tala decode {what} out has {} elems, expected {kv}", out.len());
    ensure!(base.len() == d_b, DimensionMismatch,
        "tala decode {what} base has {} elems, expected exactly {d_b}", base.len());
    ensure!(stage.len() == cfg.stage_dim, DimensionMismatch,
        "tala decode {what} stage has {} elems, expected stage_dim {}",
        stage.len(), cfg.stage_dim);
    ensure_finite(base, "tala decode base")?;
    ensure_finite(stage, "tala decode stage")?;
    let bu = &base_u[layer];
    let su = &stage_u[layer];
    for r in 0..kv {
        let mut acc = 0.0f32;
        if d_b > 0 {
            acc += dot(&bu[r * d_b..r * d_b + d_b], &base[..d_b]);
        }
        acc += dot(&su[r * cfg.stage_dim..(r + 1) * cfg.stage_dim], stage);
        out[r] = acc;
    }
    ensure_finite(out, "tala decode {what}")?;
    Ok(())
}

/// The LPT-style update-normalization scale (paper §4.1: looped models
/// "adopt update normalization (Monea et al., 2026)"): the per-token
/// scale `α = rms(state) / (rms(delta) + eps)` applied as
/// `h ← h + α · Δh`, normalizing each recursion's update magnitude to
/// the current state magnitude.
///
/// Modeling choice (documented): the paper cites update normalization
/// for its looped training stability but does not print the exact form;
/// this RMS-ratio form is the standard LPT-style choice.
pub fn update_norm_scale(delta: &[f32], state: &[f32], eps: f32) -> f32 {
    (rms_mean_square(state).sqrt() / (rms_mean_square(delta).sqrt() + eps)).clamp(0.0, 10.0)
}

/// Persistent KV storage per token under grouped sharing (paper Eq. 15 /
/// A.1 Eq. 22, divided by the sequence length):
/// `M_G(T)/T = η · (L/G · d_B + L·R · d_S + L · d_p)` — the amortized
/// base (one per group), one stage per layer execution, and one
/// positional state per layer (shared across recursions). Full-stack
/// sharing (`G = L`) is the `d_B`-only base term.
pub fn grouped_bytes_per_token(cfg: &TalaConfig, scalar_bytes: usize) -> f64 {
    let l = cfg.num_layers as f64;
    let g = cfg.group_size as f64;
    scalar_bytes as f64
        * ((l / g) * cfg.base_dim as f64
            + l * cfg.recursions as f64 * cfg.stage_dim as f64
            + l * cfg.pos_dim as f64)
}

/// Persistent KV storage per token **per physical layer** under the
/// global–local policy (paper A.1 "Global–local retention"):
/// `η · (d_B/L + d_S + d_p + (R-1) · min(w, T)/T · (2d + d_p))` — the
/// amortized shared base, the recursion-1 global stage, its positional
/// state, and the decoded local keys+values (+ positional) of the `R-1`
/// later recursions within their `w`-token windows. `d` is the full
/// content key (or value) width `n_h · d_h`.
pub fn global_local_bytes_per_token_per_layer(
    cfg: &TalaConfig,
    seq_len: usize,
    d: usize,
    scalar_bytes: usize,
) -> f64 {
    let w = cfg.local_window.unwrap_or(0);
    let min_wt = w.min(seq_len) as f64;
    let t = seq_len.max(1) as f64;
    let l = cfg.num_layers as f64;
    scalar_bytes as f64
        * (cfg.base_dim as f64 / l
            + cfg.stage_dim as f64
            + cfg.pos_dim as f64
            + (cfg.recursions as f64 - 1.0) * (min_wt / t) * (2.0 * d as f64 + cfg.pos_dim as f64))
}

/// The vanilla looped-Transformer baseline (paper Table 6): a full
/// content key and value of width `d` per recursion plus one positional
/// state per layer — `η · (2·R·d + d_p)` bytes per token per layer
/// (the formula reproduces Table 6's 18,496.000 at R = 4, d = 1152,
/// d_p = 32, η = 2).
pub fn vanilla_lt_bytes_per_token_per_layer(
    recursions: usize,
    d: usize,
    pos_dim: usize,
    scalar_bytes: usize,
) -> f64 {
    scalar_bytes as f64
        * (2.0 * recursions as f64 * d as f64 + pos_dim as f64)
}

/// The LT-MLA baseline (paper Table 6): one MLA latent of width `d_c`
/// and one positional state per recursion per layer —
/// `η · R · (d_c + d_p)` (Table 6's 1,536.000 at R = 4, d_c = 160).
pub fn lt_mla_bytes_per_token_per_layer(
    recursions: usize,
    latent_dim: usize,
    pos_dim: usize,
    scalar_bytes: usize,
) -> f64 {
    scalar_bytes as f64 * recursions as f64 * (latent_dim as f64 + pos_dim as f64)
}

/// The LPT-MLA baseline (paper Table 6): the first-recursion latent of
/// width `d_c*` shared across recursions, plus the positional state —
/// `η · (d_c* + d_p)` (Table 6's 1,536.000 at d_c* = 736).
pub fn lpt_mla_bytes_per_token_per_layer(
    latent_dim: usize,
    pos_dim: usize,
    scalar_bytes: usize,
) -> f64 {
    scalar_bytes as f64 * (latent_dim as f64 + pos_dim as f64)
}

/// The whole-model compression ratio of a candidate against a baseline
/// (both whole-model persistent bytes per token): `baseline /
/// candidate` (paper Table 6's "12×" and "19.51×" headlines).
pub fn compression_ratio(baseline: f64, candidate: f64) -> f64 {
    if candidate <= 0.0 {
        f64::INFINITY
    } else {
        baseline / candidate
    }
}

/// `out = W · x` for a row-major `[rows, cols]` weight (the per-row
/// `deepinfer_core::math::dot` form — sequential-`u` accumulation, the
/// crate determinism contract).
fn project_row(out: &mut [f32], w: &[f32], x: &[f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    for r in 0..rows {
        out[r] = dot(&w[r * cols..r * cols + cols], x);
    }
}

/// The first non-empty slice of `prev` (the nearest preceding
/// embedding), if any.
fn first_non_empty<'a>(prev: &[&'a [f32]; 3]) -> Option<&'a [f32]> {
    prev.iter().find(|p| !p.is_empty()).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng() -> Philox {
        Philox::new(11, 7)
    }

    #[test]
    fn presets_validate() {
        for cfg in [
            TalaConfig::looped_sweep(),
            TalaConfig::fixed_depth_looped(),
            TalaConfig::global_local(),
            TalaConfig::non_loop(),
        ] {
            cfg.validate().unwrap();
            // Presets are all full-stack token-anchored.
            assert!(cfg.is_full_stack());
            assert_eq!(cfg.num_groups(), 1);
            assert_eq!(cfg.score_dim(), cfg.head_dim + DEFAULT_POS_DIM);
        }
        assert_eq!(TalaConfig::non_loop().recursions, 1);
        assert_eq!(TalaConfig::global_local().local_window, Some(64));
    }

    #[test]
    fn validate_rejects_bad_geometry() {
        let mut cfg = TalaConfig::non_loop();
        cfg.group_size = 7; // does not divide 18
        assert!(matches!(cfg.validate(), Err(Error::InvalidArgument(_))));
        let mut cfg = TalaConfig::non_loop();
        cfg.recursions = 0;
        assert!(matches!(cfg.validate(), Err(Error::OutOfRange(_))));
        let mut cfg = TalaConfig::non_loop();
        cfg.split_base = Some((100, 100)); // 100+100 != 864
        assert!(matches!(cfg.validate(), Err(Error::InvalidArgument(_))));
        let mut cfg = TalaConfig::looped_sweep();
        cfg.group_size = 6;
        cfg.split_base = Some((224, 224)); // grouped + split
        assert!(matches!(cfg.validate(), Err(Error::InvalidArgument(_))));
        let mut cfg = TalaConfig::non_loop();
        cfg.base_writer = BaseWriter::TokenTable; // no vocab
        assert!(matches!(cfg.validate(), Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn json_round_trip() {
        let text = r#"{
            "hidden": 1152, "num_layers": 18, "recursions": 4,
            "num_heads": 18, "head_dim": 64,
            "base_dim": 704, "stage_dim": 176, "pos_dim": 32,
            "group_size": 18, "base_writer": "token",
            "update_norm": true
        }"#;
        let json = Json::parse(text).unwrap();
        let cfg = TalaConfig::from_json(&json).unwrap();
        assert_eq!(cfg, TalaConfig::fixed_depth_looped());
        // Defaults: recursions 1, full-stack, token writer, no window.
        let json = Json::parse(
            r#"{"hidden": 64, "num_layers": 4, "num_heads": 2, "head_dim": 32,
                "base_dim": 16, "stage_dim": 4}"#,
        )
        .unwrap();
        let cfg = TalaConfig::from_json(&json).unwrap();
        assert_eq!(cfg.recursions, 1);
        assert_eq!(cfg.group_size, 4);
        assert_eq!(cfg.base_writer, BaseWriter::Token);
        assert_eq!(cfg.local_window, None);
        assert!(!cfg.update_norm);
        // Split base parse + validation.
        let json = Json::parse(
            r#"{"hidden": 64, "num_layers": 4, "num_heads": 2, "head_dim": 32,
                "base_dim": 16, "stage_dim": 4, "split_base": [12, 4],
                "base_writer": "hash", "vocab": 1000}"#,
        )
        .unwrap();
        let cfg = TalaConfig::from_json(&json).unwrap();
        assert_eq!(cfg.split_base, Some((12, 4)));
        assert_eq!(cfg.base_writer, BaseWriter::Hash);
        // Missing required field.
        let json = Json::parse(r#"{"hidden": 64}"#).unwrap();
        assert!(matches!(
            TalaConfig::from_json(&json),
            Err(Error::Checkpoint(_))
        ));
    }

    #[test]
    fn weights_from_config_deterministic_and_valid() {
        let cfg = TalaConfig::fixed_depth_looped();
        let mut a = rng();
        let mut b = rng();
        let wa = TalaWeights::from_config(&cfg, &mut a);
        let wb = TalaWeights::from_config(&cfg, &mut b);
        assert_eq!(wa.base_dkv, wb.base_dkv);
        assert_eq!(wa.stage_dkv, wb.stage_dkv);
        assert_eq!(wa.out_proj, wb.out_proj);
        wa.validate(&cfg).unwrap();
        // A different stream differs.
        let mut c = Philox::new(11, 8);
        let wc = TalaWeights::from_config(&cfg, &mut c);
        assert_ne!(wa.base_dkv, wc.base_dkv);
    }

    #[test]
    fn write_base_token_projection() {
        let mut cfg = TalaConfig::non_loop();
        cfg.hidden = 8;
        cfg.num_layers = 2;
        cfg.num_heads = 2;
        cfg.head_dim = 4;
        cfg.base_dim = 6;
        cfg.stage_dim = 3;
        cfg.pos_dim = 4;
        cfg.group_size = 2;
        cfg.validate().unwrap();
        let mut r = rng();
        let w = TalaWeights::from_config(&cfg, &mut r);
        let e = vec![1.0f32; 8];
        let ctx = TokenContext {
            token_id: 3,
            prev_token_id: TokenContext::BOS_SENTINEL,
            embedding: &e,
            prev: [&[], &[], &[]],
        };
        let mut b = vec![0.0f32; 6];
        write_base(&w, &cfg, &ctx, &mut b).unwrap();
        // b = W_B · e with e = ones → column sums.
        for (r_, &v) in b.iter().enumerate() {
            let expect: f32 = w.base_dkv[0][r_ * 8..(r_ + 1) * 8].iter().sum();
            assert!((v - expect).abs() < 1e-5, "row {r_}: {v} vs {expect}");
        }
    }

    #[test]
    fn write_base_gated_conv_bigram_hash_table_all_paths() {
        // One tiny geometry; every writer must produce finite bases and
        // honor the documented context rules.
        fn tiny(writer: BaseWriter) -> (TalaConfig, TalaWeights) {
            let cfg = TalaConfig {
                hidden: 4,
                num_layers: 1,
                recursions: 1,
                num_heads: 1,
                head_dim: 2,
                base_dim: 3,
                stage_dim: 2,
                pos_dim: 2,
                group_size: 1,
                base_writer: writer,
                split_base: None,
                local_window: None,
                update_norm: false,
                vocab: 16,
            };
            cfg.validate().unwrap();
            let w = TalaWeights::from_config(&cfg, &mut rng());
            (cfg, w)
        }
        let e = [1.0f32, 0.5, -0.25, 0.125];
        let p1 = [0.25f32, 0.5, 0.75, 1.0];
        for writer in [
            BaseWriter::Token,
            BaseWriter::TokenTable,
            BaseWriter::Bigram,
            BaseWriter::Conv,
            BaseWriter::Gated,
            BaseWriter::Hash,
        ] {
            let (cfg, w) = tiny(writer);
            // Doc start (no context) ...
            let ctx0 = TokenContext {
                token_id: 2,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: &e,
                prev: [&[], &[], &[]],
            };
            let mut b0 = vec![0.0f32; 3];
            write_base(&w, &cfg, &ctx0, &mut b0).unwrap();
            assert!(b0.iter().all(|v| v.is_finite()), "{writer:?} doc-start");
            if writer == BaseWriter::TokenTable {
                assert_eq!(b0, w.table[2 * 3..3 * 3]);
            }
            // ... and with context.
            let ctx1 = TokenContext {
                token_id: 2,
                prev_token_id: 1,
                embedding: &e,
                prev: [&p1, &[], &[]],
            };
            let mut b1 = vec![0.0f32; 3];
            write_base(&w, &cfg, &ctx1, &mut b1).unwrap();
            assert!(b1.iter().all(|v| v.is_finite()), "{writer:?} in-context");
        }
        // Gated at doc start == token-only base (tanh(0) = 0 gate).
        let (cfg_t, w_t) = tiny(BaseWriter::Token);
        let (cfg_g, w_g) = tiny(BaseWriter::Gated);
        let ctx = TokenContext {
            token_id: 2,
            prev_token_id: 0,
            embedding: &e,
            prev: [&[], &[], &[]],
        };
        let mut bt = vec![0.0f32; 3];
        let mut bg = vec![0.0f32; 3];
        write_base(&w_t, &cfg_t, &ctx, &mut bt).unwrap();
        write_base(&w_g, &cfg_g, &ctx, &mut bg).unwrap();
        // Same DKV draw order → identical token term; gate adds tanh(0)=0.
        assert_eq!(bt, bg);
        // Bigram at doc start == token-only base too.
        let (cfg_b, w_b) = tiny(BaseWriter::Bigram);
        let mut bb = vec![0.0f32; 3];
        write_base(&w_b, &cfg_b, &ctx, &mut bb).unwrap();
        assert_eq!(bt, bb);
        // Hash with a context token differs from the doc-start base.
        let (cfg_h, w_h) = tiny(BaseWriter::Hash);
        let ctx_h = TokenContext {
            token_id: 2,
            prev_token_id: 1,
            embedding: &e,
            prev: [&p1, &[], &[]],
        };
        let mut bh0 = vec![0.0f32; 3];
        let mut bh1 = vec![0.0f32; 3];
        write_base(
            &w_h,
            &cfg_h,
            &TokenContext {
                token_id: 2,
                prev_token_id: TokenContext::BOS_SENTINEL,
                embedding: &e,
                prev: [&[], &[], &[]],
            },
            &mut bh0,
        )
        .unwrap();
        write_base(&w_h, &cfg_h, &ctx_h, &mut bh1).unwrap();
        assert_ne!(bh0, bh1);
    }

    #[test]
    fn decode_is_additive_and_split_aware() {
        let mut cfg = TalaConfig::non_loop();
        cfg.hidden = 6;
        cfg.num_layers = 2;
        cfg.num_heads = 2;
        cfg.head_dim = 3;
        cfg.base_dim = 4;
        cfg.stage_dim = 2;
        cfg.group_size = 2;
        cfg.validate().unwrap();
        let w = TalaWeights::from_config(&cfg, &mut rng());
        let base = [0.1f32, 0.2, 0.3, 0.4];
        let stage = [0.5f32, -0.25];
        let mut k = vec![0.0f32; 6];
        decode_keys(&w, &cfg, 1, &base, &stage, &mut k).unwrap();
        // Recompute row 0 by hand.
        let expect0: f32 = (0..4).map(|c| w.base_uk[1][c] * base[c]).sum::<f32>()
            + (0..2).map(|c| w.stage_uk[1][c] * stage[c]).sum::<f32>();
        assert!((k[0] - expect0).abs() < 1e-5);
        // Zero stage → pure base decode; zero base → pure stage decode.
        let mut k0 = vec![0.0f32; 6];
        decode_keys(&w, &cfg, 1, &base, &[0.0; 2], &mut k0).unwrap();
        for r in 0..6 {
            let pure: f32 = (0..4).map(|c| w.base_uk[1][r * 4 + c] * base[c]).sum();
            assert!((k0[r] - pure).abs() < 1e-5);
        }
        // Split base: keys read b[..bk], values read b[bk..].
        let mut cfgs = cfg.clone();
        cfgs.split_base = Some((3, 1));
        cfgs.validate().unwrap();
        let ws = TalaWeights::from_config(&cfgs, &mut rng());
        let mut ks = vec![0.0f32; 6];
        let mut vs = vec![0.0f32; 6];
        decode_keys(&ws, &cfgs, 0, &base, &stage, &mut ks).unwrap();
        decode_values(&ws, &cfgs, 0, &base, &stage, &mut vs).unwrap();
        let expect_k0: f32 = (0..3).map(|c| ws.base_uk[0][c] * base[c]).sum::<f32>()
            + (0..2).map(|c| ws.stage_uk[0][c] * stage[c]).sum::<f32>();
        assert!((ks[0] - expect_k0).abs() < 1e-5);
        let expect_v0: f32 = ws.base_uv[0][0] * base[3]
            + (0..2).map(|c| ws.stage_uv[0][c] * stage[c]).sum::<f32>();
        assert!((vs[0] - expect_v0).abs() < 1e-5);
    }

    #[test]
    fn grouped_writer_uses_group_projection() {
        let mut cfg = TalaConfig::looped_sweep();
        cfg.group_size = 4; // 12 / 4 = 3 groups
        cfg.validate().unwrap();
        let w = TalaWeights::from_config(&cfg, &mut rng());
        let h = vec![0.5f32; cfg.hidden];
        let mut b = vec![0.0f32; cfg.base_dim];
        write_base_grouped(&w, &cfg, 2, &h, &mut b).unwrap();
        let expect: Vec<f32> = (0..cfg.base_dim)
            .map(|r| {
                w.base_dkv[2][r * cfg.hidden..(r + 1) * cfg.hidden]
                    .iter()
                    .zip(&h)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();
        for (a, b) in b.iter().zip(expect) {
            assert!((a - b).abs() < 1e-4);
        }
        assert!(write_base_grouped(&w, &cfg, 3, &h, &mut b).is_err());
    }

    // ---- Paper-number regressions (Table 5, Table 6, appendix A.1) ----

    #[test]
    fn accounting_span_sweep_matches_table_5() {
        // Table 5: L=12, R=4, d_B=448, d_S=112, d_p=32, BF16 (eta=2);
        // whole-model persistent bytes per token.
        let expected = [
            (1usize, 22272.0),
            (2, 16896.0),
            (4, 14208.0),
            (6, 13312.0),
            (12, 12416.0),
        ];
        for (g, want) in expected {
            let cfg = TalaConfig {
                group_size: g,
                ..TalaConfig::looped_sweep()
            };
            assert_eq!(cfg.num_layers, 12);
            assert_eq!(cfg.recursions, 4);
            let per_token = grouped_bytes_per_token(&cfg, 2);
            assert!(
                (per_token - want).abs() < 1e-6,
                "G={g}: {per_token} vs {want}"
            );
        }
    }

    #[test]
    fn accounting_fixed_depth_matches_table_6() {
        // TALA (L=18, R=4, 704/176, d_p=32): 1550.222 B/token/layer.
        let cfg = TalaConfig::fixed_depth_looped();
        let per_layer = grouped_bytes_per_token(&cfg, 2) / 18.0;
        assert!((per_layer - 1550.222).abs() < 5e-4, "{per_layer}");
        // Whole model: 27,904 B/token; ~12x vs vanilla-LT.
        let whole = per_layer * 18.0;
        assert!((whole - 27_904.0).abs() < 0.01, "{whole}");
        let vanilla_layer =
            vanilla_lt_bytes_per_token_per_layer(4, cfg.num_heads * cfg.head_dim, 32, 2);
        assert!((vanilla_layer - 18_496.0).abs() < 1e-6, "{vanilla_layer}");
        let ratio = compression_ratio(vanilla_layer * 18.0, whole);
        assert!((ratio - 11.93).abs() < 0.01, "{ratio}");
        // LT-MLA (R=4, d_c=160): 1536; LPT-MLA (d_c*=736): 1536.
        assert!((lt_mla_bytes_per_token_per_layer(4, 160, 32, 2) - 1536.0).abs() < 1e-6);
        assert!((lpt_mla_bytes_per_token_per_layer(736, 32, 2) - 1536.0).abs() < 1e-6);
    }

    #[test]
    fn accounting_global_local_matches_appendix_a1() {
        // TALA+SWA (L=18, R=4, 1088/272, w=64, d=1152, d_p=32, T=4096):
        // 947.8889 B/token/layer; 17,062 B/token whole model; 19.51x
        // vs vanilla-LT.
        let cfg = TalaConfig::global_local();
        let d = cfg.num_heads * cfg.head_dim;
        let per_layer = global_local_bytes_per_token_per_layer(&cfg, 4096, d, 2);
        assert!((per_layer - 947.8889).abs() < 5e-5, "{per_layer}");
        let whole = per_layer * 18.0;
        assert!((whole - 17_062.0).abs() < 0.01, "{whole}");
        let vanilla = vanilla_lt_bytes_per_token_per_layer(4, d, 32, 2) * 18.0;
        let ratio = compression_ratio(vanilla, whole);
        assert!((ratio - 19.51).abs() < 0.01, "{ratio}");
        // Local term alone: 219 B/token/layer (paper A.1).
        let local_term: f64 = 2.0 * 3.0 * (64.0 / 4096.0) * (2.0 * 1152.0 + 32.0);
        assert!((local_term - 219.0).abs() < 1e-9, "{local_term}");
        // The window saturates at short T: min(w, T).
        let short = global_local_bytes_per_token_per_layer(&cfg, 32, d, 2);
        assert!(short > per_layer, "short sequences pay the full window");
    }

    #[test]
    fn update_norm_scale_bounded_rms_ratio() {
        let state = [1.0f32, 1.0, 1.0, 1.0];
        let delta = [2.0f32, 2.0, 2.0, 2.0];
        // rms(state)=1, rms(delta)=2 → scale 0.5.
        assert!((update_norm_scale(&delta, &state, 1e-6) - 0.5).abs() < 1e-4);
        let zero = [0.0f32; 4];
        // Zero delta: eps-guarded, scale = rms(state)/eps clamped to 10.
        assert_eq!(update_norm_scale(&zero, &state, 1e-6), 10.0);
    }
}
