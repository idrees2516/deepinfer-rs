//! The DFly2 drafter: block-parallel drafting that **shares the
//! target's sparsity**.
//!
//! Port of DFly2 (Chen et al., *DFly2: Turbocharging Long-Context
//! Speculative Decoding by Sharing the Target's Sparsity*,
//! arXiv:2611.34776; Tencent Hunyuan, trained with the open AngelSpec
//! recipe), together with the DFlash2 output-side extras — the grouped
//! dynamic causal convolution, the bilinear candidate-path selector
//! with its top-k codebook path, the tiered Act-PCA vocab shortlist
//! head, and rejection-sampling verification — as shipped in
//! kindlingai/tessera (`engine/models/dense/src/dflash`,
//! `engine/rules/attention/src/dflash_conv.rs`,
//! `engine/speculate/src/dfly_draft.rs`, `engine/engine/src/batch_dfly.rs`)
//! and served by Neroued/ninfer (`ninfer-serve --spec dflash2` with
//! companion weights). Reported results: τ = 4.12/3.88 accepted
//! tokens (temp 0/1) on DeepSeek-V4.1-Flash, end-to-end speedups of
//! 2.97x/2.36x/3.19x on DeepSeek-V4.1-Flash / GLM-5.3-Flash /
//! Hy4-flash, and +81% serving throughput on 64K SWE workloads.
//!
//! The method (paper §2, as implemented here):
//!
//! * **KV sharing** — each draft layer is paired one-to-one with a
//!   target sparse-attention layer and reads that layer's **cached KV
//!   directly** ([`TargetKv`], a borrowed view). The drafter keeps no
//!   KV of its own — the memory claim is structural: at 32K context
//!   the same pool holds ~1.73x as many requests once the separate
//!   drafter cache (which would add 1.20–1.76x per-token bytes across
//!   the shipped targets) is removed.
//! * **Index sharing** — the draft attends only to positions the
//!   target's indexer selected **one step early**
//!   ([`Selection`]). A selection made one step early covers ~90% of
//!   what the later block tokens select (a same-size sliding window
//!   recovers <20%), so the drafter runs no scoring pass of its own
//!   and each draft token reads at most ~2K keys at any context length
//!   (the [`MAX_DFLY_SELECT_KEYS`] cap).
//! * **Block-parallel drafting with intra-block correction** — one
//!   forward pass proposes the whole block: the anchor token's
//!   embedding plus `k` mask-token noise rows; block position `t`
//!   attends to every shared context key and to the block's own keys
//!   at positions ≤ `t` (the causal in-block mask is the
//!   intra-block correction surface).
//! * **DFlash2 extras** — the grouped dynamic causal convolution
//!   (per-group taps with input-conditioned `base + delta` weights,
//!   fused per (row, tap, group) in tessera's `dflash_conv` kernel),
//!   the bilinear candidate-path selector (rank-r bilinear scores
//!   over a candidate table, top-k paths softmax-mixed back into the
//!   hidden state), and the tiered shortlist head (a low-rank PCA
//!   head shortlists `lo_dim` candidates, the exact head picks among
//!   them — only shortlist candidates can be proposed).
//! * **Rejection-sampling verification**
//!   ([`verify_rejection_sampling`]): accept draft token `t_i` drawn
//!   from `q` with probability `min(1, p(t_i)/q(t_i))`; on the first
//!   rejection resample from `norm(max(p − q, 0))` and stop — the
//!   exact-sampling rule, one Philox draw per step.
//!
//! Fidelity notes (CPU golden, documented divergences):
//! * **Single-head**, like every MTP-family golden in this crate: the
//!   reference is multi-head (Hy4-flash DFly2 ships 5 layers with MLA
//!   geometry); the golden normalizes whole rows, as
//!   [`crate::block`] does for DFlash.
//! * **Rope only on the block path.** The shared context keys are
//!   projections of the target's rope-absorbed cached rows (a second
//!   rotation would double-encode positions); the in-block noise path
//!   uses the drafter's own rotary tables over the contiguous window
//!   `[0, block_len)` (rope is relative, so the window's absolute
//!   offset does not change any score).
//! * **Dynamic conv delta** is recomputed per row as a linear
//!   modulation of the normed input (the fused kernel materializes
//!   the same per-(row, tap, group) `base + delta` modulation in a
//!   pre-pass; the arithmetic matches term for term).
//! * The selector's optional SVD rank (tessera's compressed INT4
//!   codebook) stays f32 here — quantization is a deployment knob,
//!   not semantics; `svd_rank` only switches the score table to the
//!   low-rank form.
//! * The tiered head's deployed compute saving (one PCA matvec over
//!   the vocab plus one exact matvec over the shortlist) is not the
//!   golden's concern: [`crate::draft::DraftToken`] carries the full
//!   head row for the verify lane, while the **pick** obeys the
//!   shortlist (the deployed semantic).
//!
//! Two anchor spaces, deliberately distinct: the **anchor token**
//! (`draft_block`'s `anchor`, a vocabulary id whose embedding anchors
//! the block) and the **anchor position** (each [`Selection`]'s
//! `anchor`, the sequence position the target's indexer selected at —
//! positions index the paired target layer's pool).

use deepinfer_core::math::{argmax, softmax_inplace};
use deepinfer_core::norm::rmsnorm;
use deepinfer_core::prop::random_matrix;
use deepinfer_core::rng::Philox;
use deepinfer_core::rope::{Rope, RopeStyle};
use deepinfer_core::{ensure, Error, Result};

use crate::block::{dot_rows, matvec_into, matvec_rows, silu};
use crate::draft::DraftToken;

/// RMS epsilon of every DFly2 norm (the MTP-family house value).
pub const DFLY_RMS_EPS: f32 = 1e-6;
/// The mask token id whose embedding row is the noise input of every
/// non-anchor draft position (tessera `DflyConfig.mask_token`; the
/// golden default is the same as [`crate::block::BlockKnobs`]'s).
pub const DFLY_DEFAULT_MASK_TOKEN: u32 = 0;
/// Upper bound on drafted tokens per block (mirrors
/// [`crate::block::MAX_BLOCK_LEN`]).
pub const MAX_DFLY_BLOCK_LEN: usize = 256;
/// Upper bound on drafter layers (the shipped Hy4-flash DFly2 has 5;
/// the bound mirrors [`crate::block::MAX_DRAFT_LAYERS`]).
pub const MAX_DFLY_DRAFT_LAYERS: usize = 8;
/// Upper bound on the target's layer count (pairing input).
pub const MAX_DFLY_TARGET_LAYERS: usize = 256;
/// Upper bound on context keys a draft token may read — the paper's
/// "~2K keys" headroom (paper §3: each draft token attends to at most
/// about 2K keys, keeping drafting cost flat at any context length).
pub const MAX_DFLY_SELECT_KEYS: usize = 4096;
/// Upper bound on conv taps (single-digit in every shipped DFlash2
/// config).
pub const MAX_DFLY_CONV_TAPS: usize = 16;
/// Upper bound on conv groups.
pub const MAX_DFLY_CONV_GROUPS: usize = 256;
/// Upper bound on selector candidate-path table rows.
pub const MAX_DFLY_SELECTOR_CANDIDATES: usize = 4096;
/// Upper bound on selector rank / shortlist dims.
pub const MAX_DFLY_SELECTOR_RANK: usize = 512;
/// Upper bound on the target hidden width feeding `fc`.
pub const MAX_DFLY_TARGET_HIDDEN: usize = 8192;
/// Upper bound on the target KV row width.
pub const MAX_DFLY_KV_WIDTH: usize = 2048;
/// Upper bound on vocab (mirrors [`crate::block::MAX_INIT_VOCAB`]).
pub const MAX_DFLY_VOCAB: usize = 1 << 21;
/// Upper bound on drafter hidden width.
pub const MAX_DFLY_HIDDEN: usize = 1024;
/// Rotary position headroom (block rows never exceed
/// [`MAX_DFLY_BLOCK_LEN`] + 1).
const ROPE_MAX_POSITION: usize = 1024;

/// Evenly-spread default pairing of draft layers onto target layers
/// when a checkpoint carries no explicit `target_kv_layers` (the real
/// configs pin explicit lists — tessera's `DflyConfig.target_kv_layers`;
/// this helper mirrors [`crate::block::build_target_layer_ids`]'s
/// spread while keeping every pairing inside the target's sparse
/// body: first to third-to-last, avoiding the embedding-adjacent head
/// and the final norm-adjacent tail).
///
/// The returned list has `num_draft_layers` entries in
/// `1..=num_target_layers - 2`, non-decreasing.
pub fn pair_target_layers(num_target_layers: usize, num_draft_layers: usize) -> Vec<usize> {
    if num_target_layers < 4 {
        // Degenerate targets never ship; fall back to the middle
        // layer rather than nonsense (same contract as
        // `build_target_layer_ids`).
        return vec![num_target_layers / 2; num_draft_layers.max(1)];
    }
    let start = 1.0f64;
    let end = (num_target_layers - 2) as f64;
    if num_draft_layers == 1 {
        return vec![((start + end) / 2.0) as usize];
    }
    let span = end - start;
    (0..num_draft_layers)
        .map(|i| (start + (i as f64 * span) / (num_draft_layers - 1) as f64) as usize)
        .collect()
}

/// Grouped dynamic causal convolution dimensions (DFlash2 layer extra;
/// tessera `dflash_config.conv_kernel_size` / `conv_group_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dfly2Conv {
    /// Causal taps over the block dimension (`0` disables the
    /// branch).
    pub taps: usize,
    /// Channels per conv group (`hidden % group_size == 0`).
    pub group_size: usize,
}

impl Dfly2Conv {
    /// Off (identity — no conv branch).
    pub const OFF: Dfly2Conv = Dfly2Conv {
        taps: 0,
        group_size: 1,
    };

    fn validate(&self, hidden: usize) -> Result<()> {
        ensure!(
            self.taps <= MAX_DFLY_CONV_TAPS,
            OutOfRange,
            "Dfly2Conv: taps must be <= {MAX_DFLY_CONV_TAPS} (got {})",
            self.taps
        );
        ensure!(
            self.group_size >= 1 && self.group_size <= MAX_DFLY_CONV_GROUPS,
            OutOfRange,
            "Dfly2Conv: group_size must be in [1, {MAX_DFLY_CONV_GROUPS}] (got {})",
            self.group_size
        );
        ensure!(
            self.taps == 0 || hidden % self.group_size == 0,
            InvalidArgument,
            "Dfly2Conv: group_size {} must divide hidden {hidden}",
            self.group_size
        );
        Ok(())
    }
}

/// Bilinear candidate-path selector dimensions (DFlash2 output extra;
/// tessera `dflash_config.selector_rank` / `selector_top_k` /
/// `selector_svd_rank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dfly2Selector {
    /// Rank of the bilinear score form `s(x, j) = (P x) · C[j]`.
    pub rank: usize,
    /// Number of candidate paths selected per position.
    pub top_k: usize,
    /// Optional low-rank (codebook-compressed) score table width.
    pub svd_rank: Option<usize>,
}

impl Dfly2Selector {
    /// Off (no selector branch).
    pub const OFF: Dfly2Selector = Dfly2Selector {
        rank: 0,
        top_k: 0,
        svd_rank: None,
    };

    fn validate(&self, candidates: usize) -> Result<()> {
        if *self == Self::OFF {
            return Ok(());
        }
        ensure!(
            self.rank >= 1 && self.rank <= MAX_DFLY_SELECTOR_RANK,
            OutOfRange,
            "Dfly2Selector: rank must be in [1, {MAX_DFLY_SELECTOR_RANK}] (got {})",
            self.rank
        );
        ensure!(
            self.top_k >= 1,
            OutOfRange,
            "Dfly2Selector: top_k must be >= 1 (got {})",
            self.top_k
        );
        ensure!(
            candidates >= self.top_k,
            InvalidArgument,
            "Dfly2Selector: {candidates} candidate paths cannot supply top_k {}",
            self.top_k
        );
        if let Some(s) = self.svd_rank {
            ensure!(
                s >= 1 && s <= self.rank,
                OutOfRange,
                "Dfly2Selector: svd_rank must be in [1, rank={}] (got {s})",
                self.rank
            );
        }
        Ok(())
    }
}

/// Tiered Act-PCA vocab shortlist head dimensions (DFlash2 output
/// extra; tessera `dflash_config.tiered_head.hi_dim` / `lo_dim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dfly2TieredHead {
    /// Rank of the stage-1 PCA head (`head_pca[j] · (pca_basis x)`).
    pub hi_dim: usize,
    /// Shortlist size handed to the stage-2 exact head.
    pub lo_dim: usize,
}

impl Dfly2TieredHead {
    /// Off (plain full head — every DFlash1-style drafter).
    pub const OFF: Dfly2TieredHead = Dfly2TieredHead {
        hi_dim: 0,
        lo_dim: 0,
    };

    fn validate(&self, vocab: usize) -> Result<()> {
        if *self == Self::OFF {
            return Ok(());
        }
        ensure!(
            self.hi_dim >= 1 && self.hi_dim <= MAX_DFLY_SELECTOR_RANK,
            OutOfRange,
            "Dfly2TieredHead: hi_dim must be in [1, {MAX_DFLY_SELECTOR_RANK}] (got {})",
            self.hi_dim
        );
        ensure!(
            self.lo_dim >= 1 && self.lo_dim <= vocab,
            OutOfRange,
            "Dfly2TieredHead: lo_dim must be in [1, vocab={vocab}] (got {})",
            self.lo_dim
        );
        Ok(())
    }
}

/// Configuration of the DFly2 drafter (the checkpoint-side shape).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dfly2Config {
    /// Drafter hidden width (even: rope spans the full width).
    pub hidden: usize,
    /// Vocabulary size (the shared embedding table's row count).
    pub vocab: usize,
    /// Number of drafter layers, each paired with one target
    /// sparse-attention layer.
    pub draft_layers: usize,
    /// Width of one cached target KV row (MLA absorbed geometry).
    pub kv_width: usize,
    /// Width of the target's last-layer hidden state (the `fc` input).
    pub target_hidden: usize,
    /// Grouped dynamic causal conv (DFlash2 extra; `OFF` to disable).
    pub conv: Dfly2Conv,
    /// Bilinear candidate-path selector (`OFF` to disable).
    pub selector: Dfly2Selector,
    /// Tiered shortlist head (`OFF` for the plain full head).
    pub head: Dfly2TieredHead,
    /// Number of candidate paths in the selector table (ignored when
    /// the selector is off).
    pub candidates: usize,
    /// DFly2 KV ring window: `0` = causal (every selected position
    /// visible); `w > 0` drops selected positions older than
    /// `anchor + 1 - w` (tessera `DflyConfig.window`).
    pub window: u64,
    /// Rotary base of the drafter.
    pub rope_base: f64,
}

impl Dfly2Config {
    /// Validates the shape bounds (the golden gate every entry point
    /// re-checks).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] /
    /// [`Error::CapacityExceeded`] on bad shapes.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden >= 2 && self.hidden <= MAX_DFLY_HIDDEN && self.hidden % 2 == 0,
            OutOfRange,
            "Dfly2Config: hidden must be even and in [2, {MAX_DFLY_HIDDEN}] (got {})",
            self.hidden
        );
        ensure!(
            self.vocab >= 1 && self.vocab <= MAX_DFLY_VOCAB,
            OutOfRange,
            "Dfly2Config: vocab must be in [1, {MAX_DFLY_VOCAB}] (got {})",
            self.vocab
        );
        ensure!(
            self.draft_layers >= 1 && self.draft_layers <= MAX_DFLY_DRAFT_LAYERS,
            OutOfRange,
            "Dfly2Config: draft_layers must be in [1, {MAX_DFLY_DRAFT_LAYERS}] (got {})",
            self.draft_layers
        );
        ensure!(
            self.kv_width >= 1 && self.kv_width <= MAX_DFLY_KV_WIDTH,
            OutOfRange,
            "Dfly2Config: kv_width must be in [1, {MAX_DFLY_KV_WIDTH}] (got {})",
            self.kv_width
        );
        ensure!(
            self.target_hidden >= 1 && self.target_hidden <= MAX_DFLY_TARGET_HIDDEN,
            OutOfRange,
            "Dfly2Config: target_hidden must be in [1, {MAX_DFLY_TARGET_HIDDEN}] (got {})",
            self.target_hidden
        );
        ensure!(
            (self.vocab as u64) * (self.hidden as u64) <= 1 << 26,
            CapacityExceeded,
            "Dfly2Config: vocab*hidden too large"
        );
        ensure!(
            self.candidates <= MAX_DFLY_SELECTOR_CANDIDATES,
            OutOfRange,
            "Dfly2Config: candidates must be <= {MAX_DFLY_SELECTOR_CANDIDATES} (got {})",
            self.candidates
        );
        self.conv.validate(self.hidden)?;
        self.selector.validate(self.candidates)?;
        self.head.validate(self.vocab)?;
        Ok(())
    }
}

/// A borrowed view of one target layer's cached KV rows — **KV
/// sharing**: the drafter reads the target's rows in place and never
/// owns or copies KV (the structural memory claim of the paper).
///
/// `rows` is `[n][kv_width]` row-major; `n` is whatever the target
/// cached (the selection decides which rows are actually read).
#[derive(Debug, Clone, Copy)]
pub struct TargetKv<'a> {
    rows: &'a [f32],
    width: usize,
}

impl<'a> TargetKv<'a> {
    /// Wraps `rows` (`[n][width]`) as a shared target KV pool.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] when the buffer is not a positive
    /// multiple of `width`.
    pub fn new(rows: &'a [f32], width: usize) -> Result<Self> {
        ensure!(
            width >= 1,
            InvalidArgument,
            "TargetKv: width must be >= 1 (got {width})"
        );
        ensure!(
            !rows.is_empty() && rows.len() % width == 0,
            DimensionMismatch,
            "TargetKv: {} floats is not a positive multiple of width {width}",
            rows.len()
        );
        Ok(TargetKv { rows, width })
    }

    /// The pool's row count.
    pub fn len(&self) -> usize {
        self.rows.len() / self.width
    }

    /// Always `false` — a pool with zero rows cannot be constructed.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The cached row at index `i` (position `i` of the target's own
    /// history; the selection's absolute positions index this pool).
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `i >= len()`.
    pub fn row(&self, i: usize) -> Result<&'a [f32]> {
        ensure!(
            i < self.len(),
            OutOfRange,
            "TargetKv: row index {i} outside the pool ({})",
            self.len()
        );
        Ok(&self.rows[i * self.width..(i + 1) * self.width])
    }

    /// The row width.
    pub fn width(&self) -> usize {
        self.width
    }
}

/// One target indexer's top-k selection, made **one step early** at
/// the anchor position (index sharing): the draft attends exactly to
/// these positions of the paired target layer's pool. All selections
/// of one draft round share one anchor (the same target decode step).
#[derive(Debug, Clone, Copy)]
pub struct Selection<'a> {
    /// The anchor position the selection was computed at (the target's
    /// decode step before the draft round).
    pub anchor: u32,
    /// Selected positions (any order; duplicates tolerated — the
    /// drafter normalizes to a sorted, deduplicated, window-filtered
    /// list before any accumulation, so the result never depends on
    /// caller ordering).
    pub positions: &'a [u32],
}

/// Normalizes a selection against a pool and window: validates
/// causality (every position ≤ `anchor` and inside the pool), drops
/// positions older than the ring window, sorts ascending, dedupes and
/// caps at [`MAX_DFLY_SELECT_KEYS`] (keeping the **newest** keys when
/// the cap trims — the paper's flat-cost invariant).
///
/// # Errors
/// [`Error::OutOfRange`] on a position past the anchor or pool.
fn normalize_selection(sel: &Selection<'_>, pool_len: usize, window: u64) -> Result<Vec<u32>> {
    ensure!(
        (sel.anchor as usize) < pool_len,
        OutOfRange,
        "dfly2 selection: anchor {} is outside the target pool ({pool_len} rows)",
        sel.anchor
    );
    let mut positions: Vec<u32> = Vec::with_capacity(sel.positions.len());
    for &p in sel.positions {
        ensure!(
            p <= sel.anchor,
            OutOfRange,
            "dfly2 selection: position {p} is past the anchor {} \
             (one-step-early selections are causal)",
            sel.anchor
        );
        ensure!(
            (p as usize) < pool_len,
            OutOfRange,
            "dfly2 selection: position {p} is outside the target pool ({pool_len} rows)"
        );
        positions.push(p);
    }
    positions.sort_unstable();
    positions.dedup();
    if window > 0 {
        let floor = sel.anchor.saturating_add(1).saturating_sub(window as u32);
        positions.retain(|&p| p >= floor);
    }
    if positions.len() > MAX_DFLY_SELECT_KEYS {
        let drop = positions.len() - MAX_DFLY_SELECT_KEYS;
        positions.drain(0..drop);
    }
    Ok(positions)
}

/// One DFly2 drafter layer (single-head golden; see the module docs
/// for the geometry mapping). Row-major weights, every matrix
/// multiplies a column vector (`out = W @ x`).
#[derive(Debug, Clone)]
pub struct Dfly2LayerWeights {
    /// Pre-attention RMSNorm gain `[hidden]`.
    pub attn_norm: Vec<f32>,
    /// Query norm gain `[hidden]` (Qwen3 convention, as DFlash).
    pub q_norm: Vec<f32>,
    /// Key norm gain `[hidden]`.
    pub k_norm: Vec<f32>,
    /// Query projection `[hidden, hidden]` from the normed block row.
    pub wq: Vec<f32>,
    /// Shared-context key projection `[hidden, kv_width]` — reads the
    /// **target's cached row** (already position-encoded; no second
    /// rotation).
    pub wk_ctx: Vec<f32>,
    /// Shared-context value projection `[hidden, kv_width]`.
    pub wv_ctx: Vec<f32>,
    /// In-block noise key projection `[hidden, hidden]`.
    pub wk_noise: Vec<f32>,
    /// In-block noise value projection `[hidden, hidden]`.
    pub wv_noise: Vec<f32>,
    /// Output projection `[hidden, hidden]`.
    pub wo: Vec<f32>,
    /// Conv base weights `[taps, groups]` (per-group tap weights).
    pub conv_base: Vec<f32>,
    /// Conv delta modulation weights `[taps * groups, hidden]` (per
    /// (tap, group) row dot the normed input — the dynamic term).
    pub conv_delta: Vec<f32>,
    /// Pre-MLP RMSNorm gain `[hidden]`.
    pub mlp_norm: Vec<f32>,
    /// Fused SwiGLU gate+up `[2 * intermediate, hidden]`.
    pub w_gate_up: Vec<f32>,
    /// SwiGLU down `[hidden, intermediate]`.
    pub w_down: Vec<f32>,
}

impl Dfly2LayerWeights {
    /// Random weights for a validated config (property tests and the
    /// golden fuzzer; magnitudes from the caller's RNG).
    pub fn random(cfg: &Dfly2Config, rng: &mut Philox) -> Self {
        let h = cfg.hidden;
        let groups = h / cfg.conv.group_size.max(1);
        let taps = cfg.conv.taps;
        Dfly2LayerWeights {
            attn_norm: random_matrix(rng, h, 1, 0.05),
            q_norm: random_matrix(rng, h, 1, 0.05),
            k_norm: random_matrix(rng, h, 1, 0.05),
            wq: random_matrix(rng, h, h, 0.05),
            wk_ctx: random_matrix(rng, h, cfg.kv_width, 0.05),
            wv_ctx: random_matrix(rng, h, cfg.kv_width, 0.05),
            wk_noise: random_matrix(rng, h, h, 0.05),
            wv_noise: random_matrix(rng, h, h, 0.05),
            wo: random_matrix(rng, h, h, 0.05),
            conv_base: random_matrix(rng, taps * groups, 1, 0.05),
            conv_delta: random_matrix(rng, taps * groups, h, 0.05),
            mlp_norm: random_matrix(rng, h, 1, 0.05),
            w_gate_up: random_matrix(rng, 2 * (2 * h), h, 0.02),
            w_down: random_matrix(rng, h, 2 * h, 0.02),
        }
    }

    /// Validates every buffer's shape; returns the MLP intermediate
    /// width.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on any bad shape.
    pub fn validate_shapes(&self, cfg: &Dfly2Config) -> Result<usize> {
        let h = cfg.hidden;
        for (name, v) in [
            ("attn_norm", &self.attn_norm),
            ("q_norm", &self.q_norm),
            ("k_norm", &self.k_norm),
            ("mlp_norm", &self.mlp_norm),
        ] {
            ensure!(
                v.len() == h,
                DimensionMismatch,
                "dfly2 layer: {name} length {} != hidden {h}",
                v.len()
            );
        }
        for (name, m) in [
            ("wq", &self.wq),
            ("wk_noise", &self.wk_noise),
            ("wv_noise", &self.wv_noise),
            ("wo", &self.wo),
        ] {
            ensure!(
                m.len() == h * h,
                DimensionMismatch,
                "dfly2 layer: {name} has {} floats, expected {h}x{h}",
                m.len()
            );
        }
        for (name, m) in [("wk_ctx", &self.wk_ctx), ("wv_ctx", &self.wv_ctx)] {
            ensure!(
                m.len() == h * cfg.kv_width,
                DimensionMismatch,
                "dfly2 layer: {name} has {} floats, expected {h}x{}",
                m.len(),
                cfg.kv_width
            );
        }
        let groups = h / cfg.conv.group_size.max(1);
        let taps = cfg.conv.taps;
        ensure!(
            self.conv_base.len() == taps * groups,
            DimensionMismatch,
            "dfly2 layer: conv_base has {} floats, expected taps*groups = {taps}*{groups}",
            self.conv_base.len()
        );
        ensure!(
            self.conv_delta.len() == taps * groups * h,
            DimensionMismatch,
            "dfly2 layer: conv_delta has {} floats, expected taps*groups*hidden = {taps}*{groups}*{h}",
            self.conv_delta.len()
        );
        ensure!(
            !self.w_down.is_empty() && self.w_down.len() % h == 0,
            DimensionMismatch,
            "dfly2 layer: w_down has {} floats, not a positive multiple of hidden {h}",
            self.w_down.len()
        );
        let gi = self.w_down.len() / h;
        ensure!(
            self.w_gate_up.len() == 2 * gi * h,
            DimensionMismatch,
            "dfly2 layer: w_gate_up has {} floats, expected {}x{h}",
            self.w_gate_up.len(),
            2 * gi
        );
        Ok(gi)
    }
}

/// Full drafter weights (the checkpoint side).
#[derive(Debug, Clone)]
pub struct Dfly2Weights {
    /// Context projection `[hidden, target_hidden]` — the target's
    /// last-layer hidden state (gated injection, paper §2.4).
    pub fc: Vec<f32>,
    /// Post-`fc` RMSNorm gain `[hidden]`.
    pub hidden_norm: Vec<f32>,
    /// Drafter layers (entry `i` pairs with the caller's
    /// `target_kvs[i]`).
    pub layers: Vec<Dfly2LayerWeights>,
    /// Final RMSNorm gain `[hidden]`.
    pub norm: Vec<f32>,
    /// Exact output head `[vocab, hidden]`.
    pub head: Vec<f32>,
    /// Selector query projection `[rank, hidden]` (empty when off).
    pub sel_q: Vec<f32>,
    /// Selector candidate score table `[candidates, rank]` (the
    /// low-rank right factor of the bilinear form).
    pub sel_cand: Vec<f32>,
    /// Optional codebook-compressed score table `[candidates, svd_rank]`.
    pub sel_cand_lo: Vec<f32>,
    /// Selector candidate path embeddings `[candidates, hidden]`
    /// (top-k paths softmax-mixed back into the hidden state).
    pub sel_emb: Vec<f32>,
    /// Tiered stage-1 PCA head `[vocab, hi_dim]` (empty when off).
    pub head_pca: Vec<f32>,
    /// Tiered stage-1 PCA basis `[hi_dim, hidden]`.
    pub pca_basis: Vec<f32>,
}

impl Dfly2Weights {
    /// Random weights for a validated config (golden fuzzer).
    pub fn random(cfg: &Dfly2Config, rng: &mut Philox) -> Self {
        let h = cfg.hidden;
        let sel_on = cfg.selector != Dfly2Selector::OFF;
        let head_on = cfg.head != Dfly2TieredHead::OFF;
        Dfly2Weights {
            fc: random_matrix(rng, h, cfg.target_hidden, 0.05),
            hidden_norm: random_matrix(rng, h, 1, 0.05),
            layers: (0..cfg.draft_layers)
                .map(|_| Dfly2LayerWeights::random(cfg, rng))
                .collect(),
            norm: random_matrix(rng, h, 1, 0.05),
            head: random_matrix(rng, cfg.vocab, h, 0.02),
            sel_q: if sel_on {
                random_matrix(rng, cfg.selector.rank, h, 0.05)
            } else {
                Vec::new()
            },
            sel_cand: if sel_on {
                random_matrix(rng, cfg.candidates, cfg.selector.rank, 0.05)
            } else {
                Vec::new()
            },
            sel_cand_lo: match (sel_on, cfg.selector.svd_rank) {
                (true, Some(s)) => random_matrix(rng, cfg.candidates, s, 0.05),
                _ => Vec::new(),
            },
            sel_emb: if sel_on {
                random_matrix(rng, cfg.candidates, h, 0.05)
            } else {
                Vec::new()
            },
            head_pca: if head_on {
                random_matrix(rng, cfg.vocab, cfg.head.hi_dim, 0.02)
            } else {
                Vec::new()
            },
            pca_basis: if head_on {
                random_matrix(rng, cfg.head.hi_dim, h, 0.05)
            } else {
                Vec::new()
            },
        }
    }

    /// Validates every buffer against `cfg`; returns the MLP
    /// intermediate width of the first layer.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] / [`Error::InvalidArgument`] on
    /// any bad shape.
    pub fn validate_shapes(&self, cfg: &Dfly2Config) -> Result<usize> {
        let h = cfg.hidden;
        ensure!(
            self.fc.len() == h * cfg.target_hidden,
            DimensionMismatch,
            "dfly2 weights: fc has {} floats, expected {h}x{}",
            self.fc.len(),
            cfg.target_hidden
        );
        for (name, v) in [("hidden_norm", &self.hidden_norm), ("norm", &self.norm)] {
            ensure!(
                v.len() == h,
                DimensionMismatch,
                "dfly2 weights: {name} length {} != hidden {h}",
                v.len()
            );
        }
        ensure!(
            self.head.len() == cfg.vocab * h,
            DimensionMismatch,
            "dfly2 weights: head has {} floats, expected vocab*hidden = {}*{h}",
            self.head.len(),
            cfg.vocab
        );
        let mut gi = 0;
        for (i, layer) in self.layers.iter().enumerate() {
            gi = layer
                .validate_shapes(cfg)
                .map_err(|e| Error::DimensionMismatch(format!("dfly2 weights: layer {i}: {e}")))?;
        }
        let sel_on = cfg.selector != Dfly2Selector::OFF;
        if sel_on {
            ensure!(
                self.sel_q.len() == cfg.selector.rank * h,
                DimensionMismatch,
                "dfly2 weights: sel_q has {} floats, expected rank*hidden = {}*{h}",
                self.sel_q.len(),
                cfg.selector.rank
            );
            ensure!(
                self.sel_cand.len() == cfg.candidates * cfg.selector.rank,
                DimensionMismatch,
                "dfly2 weights: sel_cand has {} floats, expected candidates*rank = {}*{}",
                self.sel_cand.len(),
                cfg.candidates,
                cfg.selector.rank
            );
            ensure!(
                self.sel_emb.len() == cfg.candidates * h,
                DimensionMismatch,
                "dfly2 weights: sel_emb has {} floats, expected candidates*hidden = {}*{h}",
                self.sel_emb.len(),
                cfg.candidates
            );
            if let Some(s) = cfg.selector.svd_rank {
                ensure!(
                    self.sel_cand_lo.len() == cfg.candidates * s,
                    DimensionMismatch,
                    "dfly2 weights: sel_cand_lo has {} floats, expected candidates*svd_rank = {}*{s}",
                    self.sel_cand_lo.len(),
                    cfg.candidates
                );
            }
        } else {
            ensure!(
                self.sel_q.is_empty()
                    && self.sel_cand.is_empty()
                    && self.sel_cand_lo.is_empty()
                    && self.sel_emb.is_empty(),
                InvalidArgument,
                "dfly2 weights: selector is off but selector buffers are non-empty"
            );
        }
        let head_on = cfg.head != Dfly2TieredHead::OFF;
        if head_on {
            ensure!(
                self.head_pca.len() == cfg.vocab * cfg.head.hi_dim,
                DimensionMismatch,
                "dfly2 weights: head_pca has {} floats, expected vocab*hi_dim = {}*{}",
                self.head_pca.len(),
                cfg.vocab,
                cfg.head.hi_dim
            );
            ensure!(
                self.pca_basis.len() == cfg.head.hi_dim * h,
                DimensionMismatch,
                "dfly2 weights: pca_basis has {} floats, expected hi_dim*hidden = {}*{h}",
                self.pca_basis.len(),
                cfg.head.hi_dim
            );
        } else {
            ensure!(
                self.head_pca.is_empty() && self.pca_basis.is_empty(),
                InvalidArgument,
                "dfly2 weights: tiered head is off but tiered buffers are non-empty"
            );
        }
        Ok(gi)
    }
}

/// The DFly2 drafter: stateless block-parallel proposal engine. No KV
/// fields exist on this type — sharing the target's caches is the
/// whole point (the compiler enforces the memory claim).
#[derive(Debug, Clone)]
pub struct Dfly2Drafter {
    config: Dfly2Config,
    weights: Dfly2Weights,
    rope: Rope,
}

impl Dfly2Drafter {
    /// Builds a drafter from validated parts.
    ///
    /// # Errors
    /// Propagates [`Dfly2Config::validate`] and
    /// [`Dfly2Weights::validate_shapes`].
    pub fn from_weights(config: Dfly2Config, weights: Dfly2Weights) -> Result<Self> {
        config.validate()?;
        weights.validate_shapes(&config)?;
        let rope = Rope::new(
            config.hidden,
            RopeStyle::HalfSplit,
            config.rope_base,
            None,
            ROPE_MAX_POSITION,
        )
        .map_err(|e| Error::InvalidArgument(format!("dfly2 rope: {e}")))?;
        Ok(Dfly2Drafter {
            config,
            weights,
            rope,
        })
    }

    /// Random drafter for a validated config (property tests).
    ///
    /// # Errors
    /// Propagates [`Dfly2Config::validate`].
    pub fn from_config(config: Dfly2Config, rng: &mut Philox) -> Result<Self> {
        config.validate()?;
        let weights = Dfly2Weights::random(&config, rng);
        Self::from_weights(config, weights)
    }

    /// The drafter's configuration.
    pub fn config(&self) -> &Dfly2Config {
        &self.config
    }

    /// The drafter's weights.
    pub fn weights(&self) -> &Dfly2Weights {
        &self.weights
    }

    /// Drafts a block of `k` tokens in **one forward pass** — the
    /// DFly2 block-parallel primitive on the existing verification
    /// path.
    ///
    /// * `embedding` — the target's shared embedding table
    ///   `[vocab, hidden]`, row-major.
    /// * `anchor` — the last committed token id (its embedding is the
    ///   block's first row; `k` mask-token embeddings follow).
    /// * `anchor_hidden` — the target's **last-layer hidden state** at
    ///   the anchor (the gated injection; length `target_hidden`).
    /// * `target_kvs` — per drafter layer, the **paired target layer's
    ///   cached KV pool** (KV sharing; borrowed, never copied).
    /// * `selections` — per drafter layer, the target indexer's top-k
    ///   selection **one step early** (index sharing); every
    ///   selection's anchor position must be the same (one target
    ///   step) and inside the pools.
    /// * `k` — the number of draft tokens.
    ///
    /// Returns `k` [`DraftToken`]s — argmax picks under the tiered
    /// shortlist rule with full-softmax confidence and the full head
    /// row in `logits` (the existing verify lane consumes them
    /// unchanged).
    ///
    /// # Errors
    /// Shape/parameter violations; non-finite activations.
    pub fn draft_block(
        &self,
        embedding: &[f32],
        anchor: u32,
        anchor_hidden: &[f32],
        target_kvs: &[TargetKv<'_>],
        selections: &[Selection<'_>],
        k: usize,
    ) -> Result<Vec<DraftToken>> {
        let cfg = &self.config;
        let h = cfg.hidden;
        let vocab = cfg.vocab;
        ensure!(
            (1..=MAX_DFLY_BLOCK_LEN).contains(&k),
            OutOfRange,
            "draft_block: k must be in [1, {MAX_DFLY_BLOCK_LEN}] (got {k})"
        );
        ensure!(
            target_kvs.len() == cfg.draft_layers,
            DimensionMismatch,
            "draft_block: {} target KV pools for {} drafter layers \
             (one per layer, KV sharing)",
            target_kvs.len(),
            cfg.draft_layers
        );
        ensure!(
            selections.len() == cfg.draft_layers,
            DimensionMismatch,
            "draft_block: {} selections for {} drafter layers \
             (one per paired target layer)",
            selections.len(),
            cfg.draft_layers
        );
        ensure!(
            anchor_hidden.len() == cfg.target_hidden,
            DimensionMismatch,
            "draft_block: anchor_hidden has {} floats, expected target_hidden {}",
            anchor_hidden.len(),
            cfg.target_hidden
        );
        ensure!(
            embedding.len() == vocab * h,
            DimensionMismatch,
            "draft_block: embedding has {} floats, expected vocab*hidden = {}*{h}",
            embedding.len(),
            vocab
        );
        for (i, kv) in target_kvs.iter().enumerate() {
            ensure!(
                kv.width() == cfg.kv_width,
                DimensionMismatch,
                "draft_block: target_kvs[{i}] width {} != configured kv_width {}",
                kv.width(),
                cfg.kv_width
            );
        }
        // One target step feeds every selection: the anchors agree.
        let round_anchor = selections[0].anchor;
        for (i, sel) in selections.iter().enumerate() {
            ensure!(
                sel.anchor == round_anchor,
                InvalidArgument,
                "draft_block: selections[{i}] anchor {} != selections[0] anchor {} \
                 (one draft round reads one target step)",
                sel.anchor,
                round_anchor
            );
        }

        // ---- block rows: anchor embedding + k mask embeddings ----
        let mask = DFLY_DEFAULT_MASK_TOKEN;
        ensure!(
            (anchor as usize) < vocab && (mask as usize) < vocab,
            OutOfRange,
            "draft_block: anchor {anchor} / mask {mask} outside the vocabulary ({vocab})"
        );
        let b = k + 1;
        let mut x: Vec<f32> = Vec::with_capacity(b * h);
        x.extend_from_slice(&embedding[(anchor as usize) * h..(anchor as usize + 1) * h]);
        for _ in 0..k {
            x.extend_from_slice(&embedding[(mask as usize) * h..(mask as usize + 1) * h]);
        }

        // ---- gated context injection (fc + hidden_norm) ----
        let mut ctx_proj: Vec<f32> = Vec::new();
        matvec_rows(
            &self.weights.fc,
            anchor_hidden,
            h,
            cfg.target_hidden,
            &mut ctx_proj,
        )?;
        rmsnorm(&mut ctx_proj, &self.weights.hidden_norm, DFLY_RMS_EPS);
        for t in 0..b {
            for c in 0..h {
                x[t * h + c] += ctx_proj[c];
            }
        }

        // ---- normalize selections once (index sharing) ----
        let mut selected: Vec<Vec<u32>> = Vec::with_capacity(cfg.draft_layers);
        for (i, sel) in selections.iter().enumerate() {
            selected.push(normalize_selection(sel, target_kvs[i].len(), cfg.window)?);
        }

        // ---- layers ----
        let mut scratch_normed: Vec<f32> = Vec::with_capacity(b * h);
        for (li, layer) in self.weights.layers.iter().enumerate() {
            self.layer_forward(
                layer,
                &mut x,
                &target_kvs[li],
                &selected[li],
                &mut scratch_normed,
            )?;
        }

        // ---- final norm, selector, tiered head ----
        for t in 0..b {
            rmsnorm(&mut x[t * h..(t + 1) * h], &self.weights.norm, DFLY_RMS_EPS);
        }
        if cfg.selector != Dfly2Selector::OFF {
            for t in 0..b {
                self.apply_selector(&mut x[t * h..(t + 1) * h]);
            }
        }

        let mut out = Vec::with_capacity(k);
        for t in 1..=k {
            let row = &x[t * h..(t + 1) * h];
            let mut logits: Vec<f32> = Vec::with_capacity(vocab);
            matvec_rows(&self.weights.head, row, vocab, h, &mut logits)?;
            let pick = self.tiered_pick(row, &logits)?;
            let mut probs = logits.clone();
            softmax_inplace(&mut probs);
            ensure!(
                probs[pick as usize].is_finite(),
                Numerical,
                "draft_block: non-finite confidence at position {t}"
            );
            out.push(DraftToken {
                token: pick,
                confidence: probs[pick as usize],
                logits,
            });
        }
        Ok(out)
    }

    /// One layer forward: dual-source attention (shared target KV +
    /// causal in-block noise), the DFlash2 conv branch, then the
    /// SwiGLU MLP. `x` is the `[block_len, hidden]` block state,
    /// updated in place.
    fn layer_forward(
        &self,
        layer: &Dfly2LayerWeights,
        x: &mut [f32],
        kv: &TargetKv<'_>,
        selected: &[u32],
        normed_out: &mut Vec<f32>,
    ) -> Result<()> {
        let h = self.config.hidden;
        let b = x.len() / h;
        ensure!(
            b * h == x.len(),
            DimensionMismatch,
            "dfly2 layer: block state is not a multiple of hidden {h}"
        );

        // ---- attention sub-block ----
        normed_out.clear();
        normed_out.extend_from_slice(x);
        for i in 0..b {
            rmsnorm(
                &mut normed_out[i * h..(i + 1) * h],
                &layer.attn_norm,
                DFLY_RMS_EPS,
            );
        }

        // Queries from the block rows.
        let mut q: Vec<f32> = Vec::with_capacity(b * h);
        for i in 0..b {
            matvec_rows(&layer.wq, &normed_out[i * h..(i + 1) * h], h, h, &mut q)?;
        }
        for i in 0..b {
            rmsnorm(&mut q[i * h..(i + 1) * h], &layer.q_norm, DFLY_RMS_EPS);
        }
        // Block-position rotary (relative, window [0, b)).
        let q_pos: Vec<u32> = (0..b as u32).collect();
        self.rope.apply(&q_pos, &mut q, h)?;

        // Shared-context keys/values: projections of the target's
        // cached rows at the selected positions (KV sharing — the
        // rows are read in place, never copied into a drafter cache).
        let nk_ctx = selected.len();
        let mut k: Vec<f32> = Vec::with_capacity((nk_ctx + b) * h);
        let mut v: Vec<f32> = Vec::with_capacity((nk_ctx + b) * h);
        for &p in selected {
            let row = kv.row(p as usize)?;
            matvec_rows(&layer.wk_ctx, row, h, self.config.kv_width, &mut k)?;
            matvec_rows(&layer.wv_ctx, row, h, self.config.kv_width, &mut v)?;
        }
        // In-block noise keys/values (the block's own rows, causal).
        for i in 0..b {
            matvec_rows(
                &layer.wk_noise,
                &normed_out[i * h..(i + 1) * h],
                h,
                h,
                &mut k,
            )?;
            matvec_rows(
                &layer.wv_noise,
                &normed_out[i * h..(i + 1) * h],
                h,
                h,
                &mut v,
            )?;
        }
        let k_pos: Vec<u32> = (0..b as u32).collect();
        {
            // Rotate only the freshly appended noise keys.
            let mut k_noise = k.split_off(nk_ctx * h);
            self.rope.apply(&k_pos, &mut k_noise, h)?;
            k.extend_from_slice(&k_noise);
        }
        // k_norm applies to both sources (concatenated order: ctx
        // then noise — fixed, so accumulation order is deterministic).
        for i in 0..nk_ctx + b {
            rmsnorm(&mut k[i * h..(i + 1) * h], &layer.k_norm, DFLY_RMS_EPS);
        }

        // Causal-in-block single-head attention: block row i sees all
        // shared context keys and noise keys at positions <= i
        // (intra-block correction).
        let scale = 1.0f32 / (h as f32).sqrt();
        let mut attn: Vec<f32> = vec![0.0; b * h];
        let mut scores: Vec<f32> = Vec::with_capacity(nk_ctx + b);
        for i in 0..b {
            let qi = &q[i * h..(i + 1) * h];
            scores.clear();
            for j in 0..nk_ctx + b {
                let visible = j < nk_ctx || (j - nk_ctx) <= i;
                let s = if visible {
                    dot_rows(qi, &k[j * h..(j + 1) * h]) * scale
                } else {
                    f32::NEG_INFINITY
                };
                scores.push(s);
            }
            softmax_inplace(&mut scores);
            let out = &mut attn[i * h..(i + 1) * h];
            for (j, w) in scores.iter().enumerate() {
                let vj = &v[j * h..(j + 1) * h];
                for c in 0..h {
                    out[c] += w * vj[c];
                }
            }
        }
        let mut o: Vec<f32> = Vec::new();
        for i in 0..b {
            matvec_into(&layer.wo, &attn[i * h..(i + 1) * h], h, h, &mut o)?;
            for c in 0..h {
                x[i * h + c] += o[c];
            }
        }

        // ---- DFlash2 conv branch (grouped dynamic causal) ----
        if self.config.conv.taps > 0 {
            self.conv_branch(layer, x, normed_out)?;
        }

        // ---- MLP sub-block ----
        let gi = layer
            .validate_shapes(&self.config)
            .map_err(|e| Error::DimensionMismatch(format!("dfly2 layer forward: {e}")))?;
        let mut mnormed: Vec<f32> = Vec::with_capacity(b * h);
        mnormed.extend_from_slice(x);
        for i in 0..b {
            rmsnorm(
                &mut mnormed[i * h..(i + 1) * h],
                &layer.mlp_norm,
                DFLY_RMS_EPS,
            );
        }
        let mut gu: Vec<f32> = Vec::new();
        let mut down: Vec<f32> = Vec::new();
        for i in 0..b {
            matvec_into(
                &layer.w_gate_up,
                &mnormed[i * h..(i + 1) * h],
                2 * gi,
                h,
                &mut gu,
            )?;
            let mut mlp = vec![0.0; gi];
            for g in 0..gi {
                mlp[g] = silu(gu[g]) * gu[gi + g];
            }
            matvec_into(&layer.w_down, &mlp, h, gi, &mut down)?;
            for c in 0..h {
                x[i * h + c] += down[c];
            }
        }
        for &val in x.iter() {
            ensure!(
                val.is_finite(),
                Numerical,
                "dfly2 layer forward produced a non-finite activation"
            );
        }
        Ok(())
    }

    /// The grouped dynamic causal convolution (DFlash2 extra): for
    /// every block row `t` and channel `c` (group `g = c / group_size`),
    /// `y[t][c] += Σ_tap (base[tap][g] + delta_t[tap][g]) · x[t−tap][c]`
    /// with `delta_t` a per-row linear modulation of the normed input —
    /// the same per-(row, tap, group) `base + delta` arithmetic the
    /// fused `dflash_conv` kernel evaluates. Taps past the block start
    /// clamp (a causal prefix window).
    fn conv_branch(&self, layer: &Dfly2LayerWeights, x: &mut [f32], normed: &[f32]) -> Result<()> {
        let h = self.config.hidden;
        let b = x.len() / h;
        let taps = self.config.conv.taps;
        let gs = self.config.conv.group_size;
        let groups = h / gs;
        let mut delta: Vec<f32> = vec![0.0; taps * groups];
        let mut y: Vec<f32> = vec![0.0; b * h];
        for t in 0..b {
            // delta varies per row: the dynamic term.
            delta.clear();
            matvec_rows(
                &layer.conv_delta,
                &normed[t * h..(t + 1) * h],
                taps * groups,
                h,
                &mut delta,
            )?;
            for c in 0..h {
                let g = c / gs;
                let mut acc = 0.0f32;
                for tap in 0..taps.min(t + 1) {
                    let w = layer.conv_base[tap * groups + g] + delta[tap * groups + g];
                    acc += w * x[(t - tap) * h + c];
                }
                y[t * h + c] = acc;
            }
        }
        for (dst, src) in x.iter_mut().zip(y.iter()) {
            *dst += src;
        }
        Ok(())
    }

    /// Applies the bilinear candidate-path selector to one normed row:
    /// rank-r scores `s_j = (P x) · C[j]` (the low-rank table when
    /// `svd_rank` is set), softmax over the top-k candidates, their
    /// embeddings mixed back: `x += Σ_sel softmax(s)_j · E[j]`.
    fn apply_selector(&self, row: &mut [f32]) {
        let cfg = &self.config;
        let h = cfg.hidden;
        let rank = cfg.selector.rank;
        let mut qx: Vec<f32> = Vec::new();
        if matvec_rows(&self.weights.sel_q, row, rank, h, &mut qx).is_err() {
            return; // validated at construction; unreachable
        }
        let table = if cfg.selector.svd_rank.is_some() {
            &self.weights.sel_cand_lo
        } else {
            &self.weights.sel_cand
        };
        let width = table.len() / cfg.candidates;
        let mut scores: Vec<(usize, f32)> = (0..cfg.candidates)
            .map(|j| {
                let cj = &table[j * width..(j + 1) * width];
                let mut s = 0.0f32;
                for (a, b) in qx.iter().zip(cj.iter()) {
                    s += a * b;
                }
                (j, s)
            })
            .collect();
        // Total-order tie-break: score descending, index ascending.
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scores.truncate(cfg.selector.top_k);
        let mut weights: Vec<f32> = scores.iter().map(|s| s.1).collect();
        softmax_inplace(&mut weights);
        for (w, (j, _)) in weights.iter().zip(scores.iter()) {
            let emb = &self.weights.sel_emb[j * h..(j + 1) * h];
            for c in 0..h {
                row[c] += w * emb[c];
            }
        }
    }

    /// The tiered shortlist pick for one position: stage 1 scores the
    /// vocabulary with the low-rank PCA head and keeps the top
    /// `lo_dim` shortlist; stage 2 picks the exact head's argmax among
    /// the shortlist only (the deployed semantic: only shortlist
    /// candidates can be proposed). With the tiered head off, this is
    /// the plain full-head argmax (ties → lowest id, the
    /// [`crate::draft`] contract).
    fn tiered_pick(&self, row: &[f32], full_logits: &[f32]) -> Result<u32> {
        let cfg = &self.config;
        let h = cfg.hidden;
        if cfg.head == Dfly2TieredHead::OFF {
            return argmax(full_logits)
                .map(|i| i as u32)
                .ok_or_else(|| Error::Numerical("dfly2 tiered pick: empty logits".into()));
        }
        // Stage 1: low-rank scores over the whole vocabulary.
        let mut pca_in: Vec<f32> = Vec::new();
        matvec_rows(
            &self.weights.pca_basis,
            row,
            cfg.head.hi_dim,
            h,
            &mut pca_in,
        )?;
        let mut shortlist: Vec<(usize, f32)> = (0..cfg.vocab)
            .map(|j| {
                let row_j = &self.weights.head_pca[j * cfg.head.hi_dim..(j + 1) * cfg.head.hi_dim];
                let mut s = 0.0f32;
                for (a, b) in pca_in.iter().zip(row_j.iter()) {
                    s += a * b;
                }
                (j, s)
            })
            .collect();
        shortlist.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        shortlist.truncate(cfg.head.lo_dim);
        // Stage 2: exact head argmax within the shortlist.
        let mut best: Option<(usize, f32)> = None;
        for (j, _) in &shortlist {
            let score = full_logits[*j];
            if !score.is_finite() {
                continue;
            }
            match best {
                Some((_, bs)) if score.partial_cmp(&bs) != Some(std::cmp::Ordering::Greater) => {}
                _ => best = Some((*j, score)),
            }
        }
        best.map(|(j, _)| j as u32).ok_or_else(|| {
            Error::Numerical("dfly2 tiered pick: shortlist has no finite score".into())
        })
    }
}

/// Rejection-sampling verification (the DFlash2/DFly2 verify rule; the
/// exact-sampling construction of speculative decoding, Levy et al.).
///
/// Per position `i` (in order): draw `u ~ U(0,1)`; accept drafted
/// token `t_i ~ q_i` iff `u < min(1, p_i(t_i)/q_i(t_i))`; on the
/// first rejection draw `t'` from `norm(max(p_i − q_i, 0))` (the
/// residual distribution) as the corrected next token and stop. When
/// every drafted token is accepted, the continuation token is drawn
/// from `p_{k}` (the plain target distribution).
///
/// RNG consumption is pinned: exactly one `next_f32` per accepted
/// position, plus one for the resample or the continuation — the
/// bit-exact contract the serve lane replays.
///
/// `target_logits` must hold exactly `drafts.len() + 1` rows; both
/// `p` and `q` are tempered by `temperature` (finite, ≥ 0; `0` is
/// greedy and consumes **no** draws — the plain
/// [`crate::verify::verify_greedy`] contract).
///
/// # Errors
/// [`Error::OutOfRange`] on a bad temperature;
/// [`Error::InvalidArgument`] on shape violations;
/// [`Error::Numerical`] when a residual distribution degenerates.
pub fn verify_rejection_sampling(
    drafts: &[DraftToken],
    target_logits: &[Vec<f32>],
    rng: &mut Philox,
    temperature: f32,
) -> Result<crate::verify::VerificationOutcome> {
    use crate::verify::VerificationOutcome;
    ensure!(
        temperature.is_finite() && temperature >= 0.0,
        OutOfRange,
        "verify_rejection_sampling: temperature must be finite and >= 0 (got {temperature})"
    );
    if temperature == 0.0 {
        return crate::verify::verify_greedy(drafts, target_logits);
    }
    ensure!(
        target_logits.len() == drafts.len() + 1,
        InvalidArgument,
        "verify_rejection_sampling: {} target rows for {} drafts (need drafts + 1)",
        target_logits.len(),
        drafts.len()
    );
    let vocab = target_logits[0].len();
    ensure!(
        vocab >= 1,
        InvalidArgument,
        "verify_rejection_sampling: empty vocabulary"
    );

    // Tempered probability rows (sequential softmax, house order).
    let temper = |logits: &[f32]| -> Result<Vec<f32>> {
        let mut p: Vec<f32> = Vec::with_capacity(logits.len());
        for &l in logits {
            ensure!(
                l.is_finite(),
                Numerical,
                "verify_rejection_sampling: non-finite logit"
            );
            p.push(l / temperature);
        }
        softmax_inplace(&mut p);
        Ok(p)
    };

    let mut accepted = 0usize;
    let next_token;
    for (i, draft) in drafts.iter().enumerate() {
        let p = temper(&target_logits[i])?;
        let q = temper(&draft.logits)?;
        let t = draft.token as usize;
        ensure!(
            t < vocab,
            OutOfRange,
            "verify_rejection_sampling: draft token {t} outside the vocabulary ({vocab})"
        );
        let accept = if q[t] > 0.0 {
            let ratio = if p[t] >= q[t] { 1.0 } else { p[t] / q[t] };
            rng.next_f32() < ratio
        } else {
            // The drafter's proposal mass is zero where it proposed —
            // impossible under a real sampler; reject conservatively
            // (no draw consumed).
            false
        };
        if accept {
            accepted += 1;
            continue;
        }
        // Residual resample: norm(max(p - q, 0)).
        let residual: Vec<f32> = p
            .iter()
            .zip(q.iter())
            .map(|(&pi, &qi)| (pi - qi).max(0.0))
            .collect();
        let mass: f32 = residual.iter().sum();
        ensure!(
            mass > 0.0,
            Numerical,
            "verify_rejection_sampling: residual distribution has zero mass at position {i}"
        );
        next_token = sample_categorical(&residual, mass, rng)?;
        return Ok(VerificationOutcome {
            accepted,
            next_token,
            target_logits: target_logits.to_vec(),
        });
    }
    // All drafted tokens accepted: continuation from the target row.
    let p = temper(&target_logits[drafts.len()])?;
    let mass: f32 = p.iter().sum();
    next_token = sample_categorical(&p, mass, rng)?;
    Ok(VerificationOutcome {
        accepted,
        next_token,
        target_logits: target_logits.to_vec(),
    })
}

/// One categorical draw via inverse CDF — exactly one `next_f32`
/// (fixed accumulation order left to right, ties to the lowest id).
fn sample_categorical(weights: &[f32], mass: f32, rng: &mut Philox) -> Result<u32> {
    ensure!(
        mass.is_finite() && mass > 0.0,
        Numerical,
        "sample_categorical: distribution mass {mass} is not positive"
    );
    let u = rng.next_f32() * mass;
    let mut acc = 0.0f32;
    for (i, w) in weights.iter().enumerate() {
        acc += w;
        if u < acc {
            return Ok(i as u32);
        }
    }
    // Floating-point tail: the last positive weight wins.
    Ok(weights.iter().rposition(|&w| w > 0.0).unwrap_or(0) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::{assert_close_slice, prop};

    /// Anchor position inside every pool (pool 0 has 40 rows).
    const ANCHOR_POS: u32 = 38;
    /// Anchor token id inside the toy vocabulary (32 rows).
    const ANCHOR_TOKEN: u32 = 7;

    fn toy_config() -> Dfly2Config {
        Dfly2Config {
            hidden: 16,
            vocab: 32,
            draft_layers: 2,
            kv_width: 24,
            target_hidden: 16,
            conv: Dfly2Conv {
                taps: 3,
                group_size: 4,
            },
            selector: Dfly2Selector {
                rank: 4,
                top_k: 2,
                svd_rank: None,
            },
            head: Dfly2TieredHead {
                hi_dim: 4,
                lo_dim: 8,
            },
            candidates: 6,
            window: 0,
            rope_base: 10_000.0,
        }
    }

    struct Toy {
        drafter: Dfly2Drafter,
        embedding: Vec<f32>,
        anchor_hidden: Vec<f32>,
        pools: Vec<Vec<f32>>,
        selections: Vec<Vec<u32>>,
    }

    fn toy_setup(seed: u64) -> Toy {
        let mut rng = Philox::new(seed, 0);
        let cfg = toy_config();
        let drafter = Dfly2Drafter::from_config(cfg, &mut rng).unwrap();
        let embedding = random_matrix(&mut rng, cfg.vocab, cfg.hidden, 0.1);
        let anchor_hidden = random_matrix(&mut rng, cfg.target_hidden, 1, 0.1);
        let pools: Vec<Vec<f32>> = (0..cfg.draft_layers)
            .map(|l| random_matrix(&mut rng, 40 + l * 5, cfg.kv_width, 0.1))
            .collect();
        // One step early at ANCHOR_POS: unsorted with duplicates on
        // purpose (normalization must not leak caller order).
        let selections: Vec<Vec<u32>> = (0..cfg.draft_layers)
            .map(|l| {
                let n = 40 + l * 5;
                let mut s = vec![
                    ANCHOR_POS,
                    (n / 2) as u32,
                    3,
                    (n / 2) as u32,
                    ANCHOR_POS - 1,
                ];
                s.retain(|&p| (p as usize) < n);
                s
            })
            .collect();
        Toy {
            drafter,
            embedding,
            anchor_hidden,
            pools,
            selections,
        }
    }

    fn draft_with(t: &Toy, k: usize) -> Result<Vec<DraftToken>> {
        let kvs: Vec<TargetKv<'_>> = t
            .pools
            .iter()
            .map(|p| TargetKv::new(p, t.drafter.config().kv_width).unwrap())
            .collect();
        let sels: Vec<Selection<'_>> = t
            .selections
            .iter()
            .map(|s| Selection {
                anchor: ANCHOR_POS,
                positions: s,
            })
            .collect();
        t.drafter
            .draft_block(&t.embedding, ANCHOR_TOKEN, &t.anchor_hidden, &kvs, &sels, k)
    }

    #[test]
    fn config_bounds() {
        let mut cfg = toy_config();
        assert!(cfg.validate().is_ok());
        cfg.hidden = 15; // odd
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.conv.group_size = 5; // 16 % 5 != 0
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.conv.taps = MAX_DFLY_CONV_TAPS + 1;
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.selector.top_k = 0;
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.head.lo_dim = 0;
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.head.lo_dim = cfg.vocab + 1;
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.candidates = 1; // < top_k (2)
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.kv_width = 0;
        assert!(cfg.validate().is_err());
        cfg = toy_config();
        cfg.conv = Dfly2Conv::OFF; // disabled conv skips the divide rule
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn pairing_spreads_and_bounds() {
        let p = pair_target_layers(28, 5);
        assert_eq!(p.len(), 5);
        assert!(p.iter().all(|&l| (1..=26).contains(&l)));
        let mut sorted = p.clone();
        sorted.sort_unstable();
        assert_eq!(p, sorted, "even spread is non-decreasing");
        assert_eq!(pair_target_layers(9, 1).len(), 1);
        let degenerate = pair_target_layers(2, 3);
        assert_eq!(degenerate, vec![1, 1, 1]);
    }

    #[test]
    fn shared_kv_no_copy_is_bit_identical() {
        // Same seed → same drafter, pools and selections; the borrowed
        // view must behave exactly like drafting from a fresh copy of
        // every pool (no-copy reading is pure).
        let a = toy_setup(0xDF1);
        let b = toy_setup(0xDF1);
        let da = draft_with(&a, 4).unwrap();
        let db = draft_with(&b, 4).unwrap();
        assert_eq!(da.len(), db.len());
        for (x, y) in da.iter().zip(db.iter()) {
            assert_eq!(x.token, y.token);
            assert_eq!(x.confidence.to_bits(), y.confidence.to_bits());
            assert_eq!(x.logits, y.logits);
        }
    }

    #[test]
    fn selection_order_invariance_and_causality() {
        let t = toy_setup(0xDF2);
        let a = draft_with(&t, 3).unwrap();
        // Reverse every selection: same draft bits (order must not
        // leak through normalization).
        let mut reversed = toy_setup(0xDF2);
        reversed.selections = t
            .selections
            .iter()
            .map(|s| {
                let mut r = s.clone();
                r.reverse();
                r
            })
            .collect();
        let b = draft_with(&reversed, 3).unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.logits, y.logits, "selection order must not matter");
        }
        // A position past the anchor is rejected (one-step-early
        // selections are causal).
        let mut future = t.clone();
        future.selections[0].push(39); // > ANCHOR_POS 38
        assert!(draft_with(&future, 3).is_err());
        // An anchor outside the pool is rejected.
        assert!(normalize_selection(
            &Selection {
                anchor: 40,
                positions: &[]
            },
            40,
            0
        )
        .is_err());
    }

    #[test]
    fn window_filters_old_positions() {
        let sel = Selection {
            anchor: 41,
            positions: &[41, 40, 20, 3],
        };
        let kept = normalize_selection(&sel, 64, 8).unwrap();
        assert_eq!(kept, vec![40, 41], "window 8 at anchor 41 keeps >= 34");
        let causal = normalize_selection(&sel, 64, 0).unwrap();
        assert_eq!(causal, vec![3, 20, 40, 41]);
        // Dropping ancient rows changes the draft: same weights, two
        // windows, pools whose ancient rows are a distinctive pattern.
        let t = toy_setup(0xDF3);
        let mut cfg_w = *t.drafter.config();
        cfg_w.window = 8; // at ANCHOR_POS 38 keeps >= 31
        let windowed = Dfly2Drafter::from_weights(cfg_w, t.drafter.weights().clone()).unwrap();
        let ancient: Vec<Vec<f32>> = t
            .pools
            .iter()
            .map(|p| {
                p.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        if i < 31 {
                            0.7 - 1.4 * ((i % 2) as f32)
                        } else {
                            *v
                        }
                    })
                    .collect()
            })
            .collect();
        // Give the windowed drafter the same pools via a shared borrow.
        let kvs: Vec<TargetKv<'_>> = ancient
            .iter()
            .map(|p| TargetKv::new(p, t.drafter.config().kv_width).unwrap())
            .collect();
        let sels: Vec<Selection<'_>> = t
            .selections
            .iter()
            .map(|s| Selection {
                anchor: ANCHOR_POS,
                positions: s,
            })
            .collect();
        let causal_drafts = t
            .drafter
            .draft_block(&t.embedding, ANCHOR_TOKEN, &t.anchor_hidden, &kvs, &sels, 3)
            .unwrap();
        let windowed_drafts = windowed
            .draft_block(&t.embedding, ANCHOR_TOKEN, &t.anchor_hidden, &kvs, &sels, 3)
            .unwrap();
        assert!(
            causal_drafts
                .iter()
                .zip(windowed_drafts.iter())
                .any(|(x, y)| x.logits != y.logits),
            "dropping the ancient rows must change the draft"
        );
        // Both remain deterministic.
        let again = t
            .drafter
            .draft_block(&t.embedding, ANCHOR_TOKEN, &t.anchor_hidden, &kvs, &sels, 3)
            .unwrap();
        for (x, y) in causal_drafts.iter().zip(again.iter()) {
            assert_eq!(x.logits, y.logits);
        }
    }

    #[test]
    fn stateless_determinism() {
        let t = toy_setup(0xDF4);
        let a = draft_with(&t, 5).unwrap();
        let b = draft_with(&t, 5).unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.token, y.token);
            assert_eq!(x.confidence.to_bits(), y.confidence.to_bits());
            assert_eq!(x.logits, y.logits);
        }
    }

    #[test]
    fn conv_causality_and_golden() {
        let cfg = toy_config();
        let mut rng = Philox::new(0xC0, 1);
        let layer = Dfly2LayerWeights::random(&cfg, &mut rng);
        let h = cfg.hidden;
        let x: Vec<f32> = random_matrix(&mut rng, 6, h, 0.1);
        let normed: Vec<f32> = x.clone();
        let drafter = Dfly2Drafter::from_config(cfg, &mut rng).unwrap();
        let y_all: Vec<f32>;
        {
            let mut xx = x.clone();
            drafter.conv_branch(&layer, &mut xx, &normed).unwrap();
            y_all = xx;
        } // Perturb the last row; prefix conv outputs must be identical.
        let last = x.len() - h;
        let mut x2 = x.clone();
        for v in x2[last..].iter_mut() {
            *v += 0.5;
        }
        let normed2 = x2.clone();
        {
            let mut xx = x2.clone();
            drafter.conv_branch(&layer, &mut xx, &normed2).unwrap();
            for t in 0..5 {
                assert_eq!(
                    &y_all[t * h..(t + 1) * h],
                    &xx[t * h..(t + 1) * h],
                    "conv row {t} must not see later rows"
                );
            }
        }
        // Golden arithmetic: taps=1, one group covering the whole
        // width, one row: conv(x)[0][c] = (base + delta) * x[0][c]
        // with delta = W_delta · x = [1, 0] · [x0, -x0] = x0.
        let base = 2.0f32;
        let mut layer_g = layer.clone();
        layer_g.conv_base = vec![base];
        layer_g.conv_delta = vec![1.0, 0.0]; // [taps*groups=1, hidden=2]
        let x0 = 3.0f32;
        let w = base + x0; // 2 + 1*x0
        let expect_a = x0 + w * x0;
        let expect_b = -x0 + w * (-x0);
        let cfg1 = Dfly2Config {
            hidden: 2,
            vocab: 4,
            draft_layers: 1,
            kv_width: 2,
            target_hidden: 2,
            conv: Dfly2Conv {
                taps: 1,
                group_size: 2,
            },
            selector: Dfly2Selector::OFF,
            head: Dfly2TieredHead::OFF,
            candidates: 0,
            window: 0,
            rope_base: 10_000.0,
        };
        let mut xr = vec![x0, -x0];
        let normed_g = xr.clone();
        let drafter1 = Dfly2Drafter::from_config(cfg1, &mut rng).unwrap();
        drafter1.conv_branch(&layer_g, &mut xr, &normed_g).unwrap();
        assert_close_slice(
            &xr,
            &[expect_a, expect_b],
            1e-6,
            "golden 1-tap 1-group conv",
        );
    }

    #[test]
    fn selector_golden_topk() {
        // Hand-set tables: rank 1, P x = x[0], candidate scores are
        // fixed multiples of x[0]; only the top-2 paths mix back.
        let mut rng = Philox::new(0x50, 3);
        let cfg = Dfly2Config {
            hidden: 4,
            vocab: 8,
            draft_layers: 1,
            kv_width: 2,
            target_hidden: 4,
            conv: Dfly2Conv::OFF,
            selector: Dfly2Selector {
                rank: 1,
                top_k: 2,
                svd_rank: None,
            },
            head: Dfly2TieredHead::OFF,
            candidates: 6,
            window: 0,
            rope_base: 10_000.0,
        };
        let mut w = Dfly2Weights::random(&cfg, &mut rng);
        w.sel_q = vec![1.0, 0.0, 0.0, 0.0]; // (P x) = x[0]
        w.sel_cand = vec![4.0, 3.0, 2.0, 1.0, 0.0, -1.0];
        let mut emb = vec![0.0; 6 * 4];
        emb[0] = 1.0; // E0 = +e0
        emb[4 + 1] = -1.0; // E1 = -e1
        w.sel_emb = emb; // E2..E5 zero: outside the top-2 anyway
        let d = Dfly2Drafter::from_weights(cfg, w).unwrap();
        let x0 = 1.5f32;
        let mut row = vec![x0, 0.2, -0.3, 0.7];
        d.apply_selector(&mut row);
        // scores = [6, 4.5, ...]; softmax over the top-2.
        let e = (-1.5f64).exp();
        let z = 1.0 + e;
        let w0 = (1.0 / z) as f32;
        let w1 = (e / z) as f32;
        let expect = [x0 + w0, 0.2 - w1, -0.3, 0.7];
        assert_close_slice(&row, &expect, 1e-6, "golden top-2 selector mix");
        // Determinism.
        let mut row2 = vec![x0, 0.2, -0.3, 0.7];
        d.apply_selector(&mut row2);
        assert_eq!(row, row2);
    }

    #[test]
    fn tiered_head_matches_full_head_when_pca_is_exact() {
        // head_pca @ pca_basis == head exactly (rank h): the tiered
        // pick must equal the plain argmax.
        let mut rng = Philox::new(0x7E, 2);
        let mut cfg = toy_config();
        cfg.head = Dfly2TieredHead {
            hi_dim: 16,
            lo_dim: 32,
        }; // hi=hidden, lo=vocab
        cfg.selector = Dfly2Selector::OFF;
        let h = cfg.hidden;
        let mut w = Dfly2Weights::random(&cfg, &mut rng);
        // pca_basis = identity, head_pca = head → stage-1 == exact.
        let mut m = vec![0.0; h * h];
        for i in 0..h {
            m[i * h + i] = 1.0;
        }
        w.pca_basis = m;
        w.head_pca = w.head.clone();
        let d = Dfly2Drafter::from_weights(cfg, w).unwrap();
        let row: Vec<f32> = random_matrix(&mut rng, h, 1, 0.3);
        let mut logits: Vec<f32> = Vec::new();
        matvec_rows(&d.weights().head, &row, d.config().vocab, h, &mut logits).unwrap();
        let pick = d.tiered_pick(&row, &logits).unwrap();
        let am = argmax(&logits).unwrap();
        assert_eq!(pick as usize, am);
    }

    #[test]
    fn tiered_pick_stays_inside_shortlist() {
        // A broken basis that ranks the true argmax out of the
        // shortlist: the pick must still be a shortlist member (the
        // deployed semantic).
        let mut rng = Philox::new(0x7F, 5);
        let mut cfg = toy_config();
        cfg.head = Dfly2TieredHead {
            hi_dim: 2,
            lo_dim: 3,
        };
        cfg.selector = Dfly2Selector::OFF;
        let h = cfg.hidden;
        let mut w = Dfly2Weights::random(&cfg, &mut rng);
        // Basis maps everything onto the first two head columns: the
        // stage-1 ranking ignores most of the head.
        w.pca_basis = random_matrix(&mut rng, 2, h, 0.5);
        w.head_pca = random_matrix(&mut rng, cfg.vocab, 2, 0.5);
        let d = Dfly2Drafter::from_weights(cfg, w).unwrap();
        let row: Vec<f32> = random_matrix(&mut rng, h, 1, 0.3);
        let mut logits: Vec<f32> = Vec::new();
        matvec_rows(&d.weights().head, &row, d.config().vocab, h, &mut logits).unwrap();
        // Stage-1 shortlist (recomputed by the same arithmetic).
        let mut pca_in: Vec<f32> = Vec::new();
        matvec_rows(&d.weights().pca_basis, &row, 2, h, &mut pca_in).unwrap();
        let mut scores: Vec<(usize, f32)> = (0..d.config().vocab)
            .map(|j| {
                let r = &d.weights().head_pca[j * 2..(j + 1) * 2];
                (pca_in[0] * r[0] + pca_in[1] * r[1], j)
            })
            .map(|(s, j)| (j, s))
            .collect();
        scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scores.truncate(3);
        let shortlist: Vec<usize> = scores.iter().map(|s| s.0).collect();
        let pick = d.tiered_pick(&row, &logits).unwrap() as usize;
        assert!(
            shortlist.contains(&pick),
            "pick {pick} must be inside the shortlist {shortlist:?}"
        );
    }

    #[test]
    fn verify_rejection_sampling_edges() {
        // p == q → always accept everything.
        let mut rng = Philox::new(0x4711, 0);
        let logits = vec![
            vec![1.0, 2.0, 0.5],
            vec![0.5, 1.0, 2.0],
            vec![2.0, 0.5, 1.0],
        ];
        let drafts: Vec<DraftToken> = logits[..2]
            .iter()
            .map(|l| {
                let mut p = l.clone();
                softmax_inplace(&mut p);
                let i = argmax(l).unwrap();
                DraftToken {
                    token: i as u32,
                    confidence: p[i],
                    logits: l.clone(),
                }
            })
            .collect();
        let out = verify_rejection_sampling(&drafts, &logits, &mut rng, 1.0).unwrap();
        assert_eq!(out.accepted, 2, "p == q accepts all");
        // Zero target mass on the drafted token → reject there.
        let mut bad = drafts.clone();
        bad[1].token = 0;
        bad[1].logits = vec![1.0, 0.0, 0.0]; // q concentrates on 0
        let mut target2 = logits.clone();
        target2[1] = vec![-100.0, 5.0, 5.0]; // p(0) ~ 0
        let out2 = verify_rejection_sampling(&bad, &target2, &mut rng, 1.0).unwrap();
        assert_eq!(out2.accepted, 1, "p(t)=0 rejects at the position");
        assert!(
            out2.next_token == 1 || out2.next_token == 2,
            "residual resample picks a positive-mass token (got {})",
            out2.next_token
        );
        // Greedy temperature consumes no draws and equals greedy.
        let out3 = verify_rejection_sampling(&drafts, &logits, &mut rng, 0.0).unwrap();
        let greedy = crate::verify::verify_greedy(&drafts, &logits).unwrap();
        assert_eq!(out3.accepted, greedy.accepted);
        assert_eq!(out3.next_token, greedy.next_token);
    }

    #[test]
    fn verify_rejection_sampling_distribution() {
        // Small vocab: the accepted+resampled stream's empirical
        // marginal must match p (the exact-sampling identity) — loose
        // bounds, fixed seed, no flakes.
        let mut rng = Philox::new(0xD15, 7);
        let p_logits = [0.2f32, 0.9, 0.4, 0.1];
        let q_logits = [0.5f32, 0.3, 0.4, 0.2];
        let mut pm = p_logits;
        softmax_inplace(&mut pm);
        let mut qm = q_logits;
        softmax_inplace(&mut qm);
        let mut counts = [0usize; 4];
        let rounds = 4000;
        for _ in 0..rounds {
            // One draft token drawn from q.
            let tq = sample_categorical(&qm, qm.iter().sum::<f32>(), &mut rng).unwrap();
            let draft = DraftToken {
                token: tq,
                confidence: qm[tq as usize],
                logits: q_logits.to_vec(),
            };
            let out = verify_rejection_sampling(
                &[draft],
                &[p_logits.to_vec(), p_logits.to_vec()],
                &mut rng,
                1.0,
            )
            .unwrap();
            // The committed FIRST token: the accepted draft itself,
            // or the residual resample on rejection — its marginal
            // is exactly p (the exact-sampling identity).
            let first = if out.accepted == 1 {
                tq
            } else {
                out.next_token
            };
            counts[first as usize] += 1;
        }
        for (v, count) in counts.iter().enumerate() {
            let emp = *count as f32 / rounds as f32;
            let want = pm[v];
            assert!(
                (emp - want).abs() < 0.05,
                "marginal {v}: empirical {emp} vs target {want}"
            );
        }
    }

    #[test]
    fn round_trip_through_greedy_verify() {
        // DFly2 drafts are consumed by the existing verify path
        // unchanged (the DFlash1 round-trip contract).
        let t = toy_setup(0x0F);
        let drafts = draft_with(&t, 3).unwrap();
        assert_eq!(drafts.len(), 3);
        let mut rng = Philox::new(1, 0);
        let target_logits: Vec<Vec<f32>> = (0..4)
            .map(|_| random_matrix(&mut rng, 32, 1, 0.3))
            .collect();
        let out = crate::verify::verify_greedy(&drafts, &target_logits).unwrap();
        assert!(out.accepted <= 3);
    }

    #[test]
    fn max_select_keys_cap_keeps_newest() {
        let positions: Vec<u32> = (0..=5000u32).collect();
        let sel = Selection {
            anchor: 5000,
            positions: &positions,
        };
        let kept = normalize_selection(&sel, 5001, 0).unwrap();
        assert_eq!(kept.len(), MAX_DFLY_SELECT_KEYS);
        assert_eq!(*kept.last().unwrap(), 5000, "newest keys are kept");
    }

    impl Clone for Toy {
        fn clone(&self) -> Self {
            Toy {
                drafter: self.drafter.clone(),
                embedding: self.embedding.clone(),
                anchor_hidden: self.anchor_hidden.clone(),
                pools: self.pools.clone(),
                selections: self.selections.clone(),
            }
        }
    }

    #[test]
    fn prop_dfly2_invariants() {
        use deepinfer_core::{Error, Result};
        prop(
            "dfly2_invariants",
            0x000D_F12A,
            32,
            |_i, rng| -> Result<()> {
                let bad = |what: &str| Err(Error::Internal(format!("dfly2 prop: {what}")));
                // Random small geometry (validated), random pools and
                // selections; drafting must be finite, deterministic and
                // k-bounded.
                let r = rng.next_u64_from_two();
                let hidden = (4 * (1 + r % 3)) as usize;
                let vocab = (8 + rng.next_u64_from_two() % 24) as usize;
                let layers = (1 + rng.next_u64_from_two() % 2) as usize;
                let kv_width = (2 * (1 + rng.next_u64_from_two() % 6)) as usize;
                let conv_taps = (rng.next_u64_from_two() % 4) as usize;
                let group_size = if hidden % 4 == 0 && rng.next_u64_from_two() % 2 == 0 {
                    4
                } else {
                    1
                };
                let cand = (3 + rng.next_u64_from_two() % 3) as usize;
                let cfg = Dfly2Config {
                    hidden,
                    vocab,
                    draft_layers: layers,
                    kv_width,
                    target_hidden: hidden,
                    conv: Dfly2Conv {
                        taps: conv_taps,
                        group_size,
                    },
                    selector: if rng.next_u64_from_two() % 2 == 0 {
                        Dfly2Selector {
                            rank: 2,
                            top_k: 1 + (rng.next_u64_from_two() % 2) as usize,
                            svd_rank: if rng.next_u64_from_two() % 2 == 0 {
                                Some(1)
                            } else {
                                None
                            },
                        }
                    } else {
                        Dfly2Selector::OFF
                    },
                    head: if rng.next_u64_from_two() % 2 == 0 {
                        Dfly2TieredHead {
                            hi_dim: 2,
                            lo_dim: 3,
                        }
                    } else {
                        Dfly2TieredHead::OFF
                    },
                    candidates: cand,
                    window: 0,
                    rope_base: 10_000.0,
                };
                cfg.validate().unwrap();
                let drafter = Dfly2Drafter::from_config(cfg, rng)?;
                let embedding = random_matrix(rng, cfg.vocab, cfg.hidden, 0.1);
                let anchor_hidden = random_matrix(rng, cfg.target_hidden, 1, 0.1);
                let rows = 16 + (rng.next_u64_from_two() % 8) as usize;
                let pools: Vec<Vec<f32>> = (0..cfg.draft_layers)
                    .map(|_| random_matrix(rng, rows, cfg.kv_width, 0.1))
                    .collect();
                let anchor_pos = (rows - 1) as u32;
                let selections: Vec<Vec<u32>> = (0..cfg.draft_layers)
                    .map(|_| {
                        let n = 1 + (rng.next_u64_from_two() % 6) as usize;
                        (0..n)
                            .map(|_| (rng.next_u64_from_two() % (anchor_pos as u64 + 1)) as u32)
                            .collect::<Vec<u32>>()
                    })
                    .collect();
                let anchor_token = (rng.next_u64_from_two() % vocab as u64) as u32;
                let k = (1 + rng.next_u64_from_two() % 4) as usize;
                let run = |pools: &[Vec<f32>]| -> Result<Vec<DraftToken>> {
                    let kvs: Vec<TargetKv<'_>> = pools
                        .iter()
                        .map(|p| TargetKv::new(p, cfg.kv_width).unwrap())
                        .collect();
                    let sels: Vec<Selection<'_>> = selections
                        .iter()
                        .map(|s| Selection {
                            anchor: anchor_pos,
                            positions: s,
                        })
                        .collect();
                    drafter.draft_block(&embedding, anchor_token, &anchor_hidden, &kvs, &sels, k)
                };
                let a = run(&pools)?;
                let b = run(&pools)?;
                if a.len() != k {
                    return bad("draft length");
                }
                for (x, y) in a.iter().zip(b.iter()) {
                    if x.token != y.token || x.logits != y.logits {
                        return bad("determinism");
                    }
                    if !(x.confidence.is_finite() && x.confidence > 0.0) {
                        return bad("confidence");
                    }
                    if (x.token as usize) >= cfg.vocab {
                        return bad("token range");
                    }
                }
                Ok(())
            },
        );
    }
}
