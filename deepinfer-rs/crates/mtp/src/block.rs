//! The DFlash block-diffusion drafter: parallel draft blocks on the
//! existing verification path.
//!
//! Port of the DFlash drafter (Chen et al., *DFlash: Block Diffusion for
//! Flash Speculative Decoding*, arXiv:2602.06036; reference
//! implementation `z-lab/dflash` `dflash/model.py`, `dflash_generate`).
//! DFlash replaces the sequential draft chain with a **block diffusion
//! model that proposes a whole block of `k` draft tokens in one forward
//! pass**, conditioned on (a) context features extracted from the
//! target's hidden states and (b) noise inputs — the token embedding of
//! the committed anchor followed by `k` mask-token embeddings. The
//! drafted block is then verified through **exactly the same
//! prefix-match acceptance rule** the DSpark chain path uses
//! (`verify_greedy` over `[anchor row, verification rows]`), which is the
//! reference's `(block[1:] == argmax(rows[:-1])).cumprod()` acceptance —
//! see the round-trip test at the bottom of this module.
//!
//! Structure of one drafter layer (the reference's `Qwen3DFlashDecoderLayer`,
//! single-head CPU golden form, as in [`crate::weights::MtpBlockWeights`):
//!
//! * pre-attention RMSNorm (`attn_norm`), then query/key/value
//!   projections. The **keys and values are dual-source**: `K = [K_ctx ;
//!   K_noise]` where `K_ctx` projects the (already extracted and
//!   projected) context feature rows and `K_noise` projects the noise
//!   rows — the reference's `torch.cat([k_ctx, k_noise])`. Attention is
//!   **bidirectional** over the concatenated context + noise window (the
//!   reference passes no attention mask on this path), with per-row
//!   `q_norm`/`k_norm` gains applied after the projections (Qwen3
//!   convention) and rotary embeddings over the contiguous position
//!   window `[0, ctx_len + block_len)` (rope is relative, so the
//!   window's absolute offset — the reference's
//!   `position_ids[start - ctx_len : start + verify_size]` — does not
//!   change any score).
//! * pre-MLP RMSNorm (`mlp_norm`) and the SwiGLU MLP, both pre-norm
//!   residual like the house MTP block.
//!
//! The context feature is the reference's `extract_context_feature`:
//! the selected target layers' hidden states at a position concatenated
//! into one row ([`build_target_layer_ids`] is the ported selection
//! rule), then projected by `fc` and normalized by `hidden_norm`. The
//! serve path feeds the single-layer anchor feature ([`SpecAnchor`]'s
//! residual hidden state); the loader therefore accepts drafter
//! checkpoints whose `fc` input width is exactly one hidden width.
//!
//! Output logits are `head @ x * output_multiplier` with optional
//! soft-capping (the reference's `compute_logits`), `argmax` picks with
//! ties to the lowest id and full-softmax confidence — the same
//! [`crate::draft::DraftToken`] semantics the DSpark scheduler and
//! `predicted_accept_rates` consume.
//!
//! Fidelity notes (documented divergences from the reference):
//! * **Stateless per round.** The reference keeps the drafter's own KV
//!   cache across rounds (`past_key_values_draft`, cropped to the
//!   committed length); this port re-conditions on the anchor context
//!   each round, which changes nothing about the acceptance semantics —
//!   the part this engine's golden contracts pin — and is the same
//!   statelessness the DSpark chain drafter serves with. The cross-round
//!   draft KV cache rides the per-request drafter-state lane (with
//!   rollback) planned with the L2 per-pass planes.
//! * **Single head.** As with the MTP module, the CPU golden reference
//!   is single-head over the full hidden width (the reference is
//!   multi-head Qwen3); `q_norm`/`k_norm` therefore normalize whole rows.
//! * The DFlash-2 extras (grouped dynamic convolutions, the candidate
//!   selector with its top-k codebook path and rejection-sampling
//!   verification) are deliberately not ported: DFlash-2 is a
//!   quality/speed upgrade on top of the same block-diffusion drafting
//!   primitive D1 ports, and its stochastic verification needs the
//!   `draft_probs`/`draft_indices` plumbing of the sampling lane.
//! * The drafter shares the target's embedding table (the reference's
//!   `_raw_input_embeddings`) and may share the target's output head
//!   (the reference always uses `_output_head(target)`): the loader ties
//!   `head` to the model's `lm_head` when the checkpoint carries no
//!   drafter head.

use deepinfer_core::math::{argmax, dot, softmax_inplace};
use deepinfer_core::norm::rmsnorm;
use deepinfer_core::prop::random_matrix;
use deepinfer_core::rng::Philox;
use deepinfer_core::rope::{Rope, RopeStyle};
use deepinfer_core::{ensure, Error, Result};

use crate::draft::DraftToken;
use crate::weights::matvec;

/// RMSNorm epsilon of the DFlash drafter block (Qwen3 `rms_norm_eps`;
/// the house MTP module's `1e-4` is the DeepSeek-V4.1 value).
pub const BLOCK_RMS_EPS: f32 = 1e-6;
/// Maximum draft tokens per block accepted by [`BlockDrafter::draft_block`].
pub const MAX_BLOCK_LEN: usize = 256;
/// Maximum context rows accepted by [`BlockDrafter::draft_block`].
pub const MAX_CONTEXT_ROWS: usize = 256;
/// Maximum drafter layers accepted by [`BlockDrafterConfig::validate`].
pub const MAX_DRAFT_LAYERS: usize = 8;
/// Maximum context layers (the `fc` input width in hidden widths)
/// accepted by [`BlockDrafterConfig::validate`].
pub const MAX_CONTEXT_LAYERS: usize = 8;
/// Hard bound on `hidden` accepted by the random initializer.
pub const MAX_INIT_HIDDEN: usize = 1024;
/// Hard bound on `vocab` accepted by the random initializer.
pub const MAX_INIT_VOCAB: usize = 1 << 21;
/// Hard bound on the number of floats of any single randomly
/// initialized matrix.
pub const MAX_INIT_MATRIX_FLOATS: usize = 1 << 22;

/// Python's `round` (round-half-to-even) — the rounding of the reference
/// `build_target_layer_ids`, pinned by the golden table below
/// (`(7, 3) -> [1, 2, 4]`: `1 + 3/2 = 2.5` rounds to 2, not 3).
fn round_half_even(x: f64) -> f64 {
    let floor = x.floor();
    let frac = x - floor;
    if frac > 0.5 || (frac == 0.5 && floor % 2.0 != 0.0) {
        floor + 1.0
    } else {
        floor
    }
}

/// The reference's target-layer selection (`z-lab/dflash`
/// `build_target_layer_ids`): which target layers' hidden states form
/// the drafter's context feature. One draft layer conditions on the
/// middle target layer; several draft layers spread evenly over the
/// interior `[1, num_target_layers - 3]` (Python-round, half-to-even).
pub fn build_target_layer_ids(num_target_layers: usize, num_draft_layers: usize) -> Vec<usize> {
    if num_draft_layers == 1 {
        return vec![num_target_layers / 2];
    }
    if num_target_layers < 4 {
        // `end = num_target_layers - 3` undercuts `start = 1`: the
        // reference never runs this shape (its checkpoints are >= 7
        // layers). Return the middle layer rather than nonsense.
        return vec![num_target_layers / 2; num_draft_layers];
    }
    let start = 1.0f64;
    let end = (num_target_layers - 3) as f64;
    let span = end - start;
    (0..num_draft_layers)
        .map(|i| {
            round_half_even(start + (i as f64 * span) / (num_draft_layers - 1) as f64) as usize
        })
        .collect()
}

/// Drafter-side runtime knobs (`dflash_config` in the reference
/// checkpoint; the defaults are exact no-ops).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockKnobs {
    /// Scale on the noise token embeddings (reference
    /// `input_embedding_scale`, default 1.0).
    pub input_embedding_scale: f32,
    /// Multiplier on the output logits (reference `output_multiplier`,
    /// default 1.0).
    pub output_multiplier: f32,
    /// Optional logit soft-cap `tanh(logits / t) * t` (reference
    /// `final_logit_softcapping`, default none).
    pub softcap: Option<f32>,
    /// The mask token id whose embedding row is the noise input of every
    /// non-anchor draft position (reference `mask_token_id`).
    pub mask_token: u32,
    /// Rotary base of the drafter (reference `rope_theta`, default
    /// 10 000).
    pub rope_base: f64,
}

impl Default for BlockKnobs {
    fn default() -> Self {
        BlockKnobs {
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
            softcap: None,
            mask_token: 0,
            rope_base: 10_000.0,
        }
    }
}

/// Configuration of the block-diffusion drafter (the checkpoint-side
/// shape; the draft length is a serve-time argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDrafterConfig {
    /// Drafter hidden width (must be even: rope spans the full
    /// single-head width).
    pub hidden: usize,
    /// Vocabulary size (the shared embedding table's row count).
    pub vocab: usize,
    /// Number of drafter layers.
    pub draft_layers: usize,
    /// Number of target layers whose features form one context row
    /// (the `fc` input width, in hidden widths).
    pub context_layers: usize,
}

impl BlockDrafterConfig {
    /// Validates the shape bounds.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] on bad shapes.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden >= 2 && self.hidden <= MAX_INIT_HIDDEN && self.hidden % 2 == 0,
            OutOfRange,
            "BlockDrafterConfig: hidden must be even and in [2, {MAX_INIT_HIDDEN}] (got {})",
            self.hidden
        );
        ensure!(
            self.vocab >= 1 && self.vocab <= MAX_INIT_VOCAB,
            OutOfRange,
            "BlockDrafterConfig: vocab must be in [1, {MAX_INIT_VOCAB}] (got {})",
            self.vocab
        );
        ensure!(
            self.draft_layers >= 1 && self.draft_layers <= MAX_DRAFT_LAYERS,
            OutOfRange,
            "BlockDrafterConfig: draft_layers must be in [1, {MAX_DRAFT_LAYERS}] (got {})",
            self.draft_layers
        );
        ensure!(
            self.context_layers >= 1 && self.context_layers <= MAX_CONTEXT_LAYERS,
            OutOfRange,
            "BlockDrafterConfig: context_layers must be in [1, {MAX_CONTEXT_LAYERS}] (got {})",
            self.context_layers
        );
        ensure!(
            (self.vocab as u64) * (self.hidden as u64) <= 1 << 26,
            CapacityExceeded,
            "BlockDrafterConfig: vocab*hidden too large"
        );
        Ok(())
    }
}

/// One drafter layer: dual-source bidirectional attention + SwiGLU MLP
/// (see the module docs). Row-major weights, every matrix multiplies a
/// column vector (`out = W @ x`).
#[derive(Debug, Clone)]
pub struct BlockLayerWeights {
    /// Pre-attention RMSNorm gain `[hidden]`.
    pub attn_norm: Vec<f32>,
    /// Query-row RMSNorm gain `[hidden]` (Qwen3 `q_norm`).
    pub q_norm: Vec<f32>,
    /// Key-row RMSNorm gain `[hidden]` (Qwen3 `k_norm`, applied to the
    /// concatenated context+noise keys).
    pub k_norm: Vec<f32>,
    /// Query projection `[hidden, hidden]`.
    pub wq: Vec<f32>,
    /// Key projection `[hidden, hidden]`.
    pub wk: Vec<f32>,
    /// Value projection `[hidden, hidden]`.
    pub wv: Vec<f32>,
    /// Attention output projection `[hidden, hidden]`.
    pub wo: Vec<f32>,
    /// Pre-MLP RMSNorm gain `[hidden]`.
    pub mlp_norm: Vec<f32>,
    /// SwiGLU gate+up projection `[2 * intermediate, hidden]`.
    pub w_gate_up: Vec<f32>,
    /// MLP down projection `[hidden, intermediate]`.
    pub w_down: Vec<f32>,
}

impl BlockLayerWeights {
    /// Random initialization for tests/reference runs (entries uniform
    /// in `[-0.02, 0.02]`, unit norm gains).
    pub fn random(hidden: usize, rng: &mut Philox) -> BlockLayerWeights {
        BlockLayerWeights {
            attn_norm: vec![1.0; hidden],
            q_norm: vec![1.0; hidden],
            k_norm: vec![1.0; hidden],
            wq: random_matrix(rng, hidden, hidden, 0.02),
            wk: random_matrix(rng, hidden, hidden, 0.02),
            wv: random_matrix(rng, hidden, hidden, 0.02),
            wo: random_matrix(rng, hidden, hidden, 0.02),
            mlp_norm: vec![1.0; hidden],
            w_gate_up: random_matrix(rng, 2 * hidden, hidden, 0.02),
            w_down: random_matrix(rng, hidden, hidden, 0.02),
        }
    }

    /// Validates the field shapes against hidden width `h`, returning
    /// the SwiGLU intermediate width implied by `w_down`.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on any wrong shape.
    pub fn validate_shapes(&self, h: usize) -> Result<usize> {
        for (name, v) in [
            ("attn_norm", &self.attn_norm),
            ("q_norm", &self.q_norm),
            ("k_norm", &self.k_norm),
            ("mlp_norm", &self.mlp_norm),
        ] {
            ensure!(
                v.len() == h,
                DimensionMismatch,
                "block layer: {name} length {} != hidden {h}",
                v.len()
            );
        }
        for (name, m) in [
            ("wq", &self.wq),
            ("wk", &self.wk),
            ("wv", &self.wv),
            ("wo", &self.wo),
        ] {
            ensure!(
                m.len() == h * h,
                DimensionMismatch,
                "block layer: {name} has {} floats, expected {h}x{h}",
                m.len()
            );
        }
        ensure!(
            !self.w_down.is_empty() && self.w_down.len() % h == 0,
            DimensionMismatch,
            "block layer: w_down has {} floats, not a positive multiple of hidden {h}",
            self.w_down.len()
        );
        let gi = self.w_down.len() / h;
        ensure!(
            self.w_gate_up.len() == 2 * gi * h,
            DimensionMismatch,
            "block layer: w_gate_up has {} floats, expected {}x{h}",
            self.w_gate_up.len(),
            2 * gi
        );
        Ok(gi)
    }

    /// One layer forward: `x` is the `[block_len, hidden]` noise state
    /// (updated in place), `ctx` the `[ctx_len, hidden]` projected
    /// context feature, `rope` the drafter's rotary tables with the
    /// context occupying positions `[0, ctx_len)` and the block
    /// `[ctx_len, ctx_len + block_len)`.
    ///
    /// # Errors
    /// Shape mismatches; non-finite accumulation.
    fn forward(&self, x: &mut [f32], ctx: &[f32], rope: &Rope, s: &mut BlockScratch) -> Result<()> {
        let h = self.attn_norm.len();
        let gi = self.validate_shapes(h)?;
        ensure!(
            !x.is_empty() && x.len() % h == 0,
            DimensionMismatch,
            "block layer: noise state has {} floats, not a positive multiple of hidden {h}",
            x.len()
        );
        let b = x.len() / h;
        let ctx_len = if ctx.is_empty() { 0 } else { ctx.len() / h };
        ensure!(
            ctx_len * h == ctx.len(),
            DimensionMismatch,
            "block layer: context length {} is not a multiple of hidden {h}",
            ctx.len()
        );

        // ---- attention sub-block (pre-norm, dual-source) ----
        s.normed.clear();
        s.normed.extend_from_slice(x);
        for i in 0..b {
            rmsnorm(
                &mut s.normed[i * h..(i + 1) * h],
                &self.attn_norm,
                BLOCK_RMS_EPS,
            );
        }

        // Queries from the noise rows (then q_norm, Qwen3 `q_norm`).
        s.q.clear();
        for i in 0..b {
            matvec_rows(&self.wq, &s.normed[i * h..(i + 1) * h], h, h, &mut s.q)?;
        }
        for i in 0..b {
            rmsnorm(&mut s.q[i * h..(i + 1) * h], &self.q_norm, BLOCK_RMS_EPS);
        }

        // Keys/values: [context ; noise] — the reference's
        // `cat([k_ctx, k_noise])` with the context projected from the
        // already-extracted feature rows.
        s.k.clear();
        s.v.clear();
        for i in 0..ctx_len {
            matvec_rows(&self.wk, &ctx[i * h..(i + 1) * h], h, h, &mut s.k)?;
            matvec_rows(&self.wv, &ctx[i * h..(i + 1) * h], h, h, &mut s.v)?;
        }
        for i in 0..b {
            matvec_rows(&self.wk, &s.normed[i * h..(i + 1) * h], h, h, &mut s.k)?;
            matvec_rows(&self.wv, &s.normed[i * h..(i + 1) * h], h, h, &mut s.v)?;
        }
        // k_norm applies to the concatenated keys (reference order).
        for i in 0..ctx_len + b {
            rmsnorm(&mut s.k[i * h..(i + 1) * h], &self.k_norm, BLOCK_RMS_EPS);
        }

        // Rotary: the context keeps `[0, ctx_len)`, the block takes
        // `[ctx_len, ctx_len + b)` — one contiguous window, so all
        // score differences match the reference's absolute positions.
        s.k_pos.clear();
        s.k_pos.extend(0..(ctx_len + b) as u32);
        s.q_pos.clear();
        s.q_pos.extend((ctx_len as u32)..(ctx_len + b) as u32);
        rope.apply(&s.k_pos, &mut s.k, h)?;
        rope.apply(&s.q_pos, &mut s.q, h)?;

        // Bidirectional single-head attention over all keys.
        let scale = 1.0f32 / (h as f32).sqrt();
        s.attn.clear();
        s.attn.resize(b * h, 0.0);
        let nk = ctx_len + b;
        for i in 0..b {
            let qi = &s.q[i * h..(i + 1) * h];
            s.scores.clear();
            for j in 0..nk {
                s.scores
                    .push(dot_rows(qi, &s.k[j * h..(j + 1) * h]) * scale);
            }
            softmax_inplace(&mut s.scores);
            let out = &mut s.attn[i * h..(i + 1) * h];
            for (j, w) in s.scores.iter().enumerate() {
                let vj = &s.v[j * h..(j + 1) * h];
                for c in 0..h {
                    out[c] += w * vj[c];
                }
            }
        }
        for i in 0..b {
            s.o.clear();
            matvec_into(&self.wo, &s.attn[i * h..(i + 1) * h], h, h, &mut s.o)?;
            for c in 0..h {
                x[i * h + c] += s.o[c];
            }
        }

        // ---- MLP sub-block (pre-norm SwiGLU) ----
        s.mnormed.clear();
        s.mnormed.extend_from_slice(x);
        for i in 0..b {
            rmsnorm(
                &mut s.mnormed[i * h..(i + 1) * h],
                &self.mlp_norm,
                BLOCK_RMS_EPS,
            );
        }
        for i in 0..b {
            s.gu.clear();
            matvec_into(
                &self.w_gate_up,
                &s.mnormed[i * h..(i + 1) * h],
                2 * gi,
                h,
                &mut s.gu,
            )?;
            s.mlp.clear();
            s.mlp.resize(gi, 0.0);
            for g in 0..gi {
                s.mlp[g] = silu(s.gu[g]) * s.gu[gi + g];
            }
            s.down.clear();
            matvec_into(&self.w_down, &s.mlp, h, gi, &mut s.down)?;
            for c in 0..h {
                x[i * h + c] += s.down[c];
            }
        }
        for &val in x.iter() {
            ensure!(
                val.is_finite(),
                Numerical,
                "block layer forward produced a non-finite activation"
            );
        }
        Ok(())
    }
}

/// Reusable scratch buffers of the block-drafter forward — one warm set
/// per drafter, zero allocations per layer call after the first round
/// (the profiling lane of `examples/block_bench` pins the win).
#[derive(Default)]
pub struct BlockScratch {
    /// Pre-attention normed noise rows.
    normed: Vec<f32>,
    /// Rotated query rows.
    q: Vec<f32>,
    /// Concatenated (rotated) key rows.
    k: Vec<f32>,
    /// Concatenated value rows.
    v: Vec<f32>,
    /// Attention output rows.
    attn: Vec<f32>,
    /// O-projection of one row.
    o: Vec<f32>,
    /// Pre-MLP normed rows.
    mnormed: Vec<f32>,
    /// SwiGLU gate+up of one row.
    gu: Vec<f32>,
    /// SwiGLU inner activations of one row.
    mlp: Vec<f32>,
    /// Down projection of one row.
    down: Vec<f32>,
    /// Attention scores of one query row.
    scores: Vec<f32>,
    /// Key rotary positions.
    k_pos: Vec<u32>,
    /// Query rotary positions.
    q_pos: Vec<u32>,
}

/// SiLU activation (`x * sigmoid(x)`).
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Row-major matrix–vector product appending into `out` — the same
/// sequential per-row accumulation as [`matvec`] (bit-identical
/// results), with zero allocation once `out` is warm.
pub(crate) fn matvec_rows(
    w: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    ensure!(
        w.len() == rows * cols,
        DimensionMismatch,
        "matvec_rows: weight buffer has {} floats, expected {rows}x{cols}",
        w.len()
    );
    ensure!(
        x.len() == cols,
        DimensionMismatch,
        "matvec_rows: input length {} does not match column count {cols}",
        x.len()
    );
    out.reserve(rows);
    for r in 0..rows {
        out.push(dot(&w[r * cols..(r + 1) * cols], x));
    }
    Ok(())
}

/// [`matvec_rows`] overwriting `out` (the single-row projections).
pub(crate) fn matvec_into(
    w: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    out.clear();
    matvec_rows(w, x, rows, cols, out)
}

/// `(argmax, softmax mass of the argmax)` in one pass — bit-identical
/// to `softmax_inplace(logits)[argmax(logits)]` (the max entry is
/// `exp(0) = 1`, so its mass is exactly `1 / Σ exp(l - m)` accumulated
/// in the same ascending order), without materializing the full
/// probability row.
fn argmax_confidence(logits: &[f32]) -> Option<(usize, f32)> {
    let idx = argmax(logits)?;
    let m = logits[idx];
    if !m.is_finite() {
        return Some((idx, 0.0));
    }
    let mut z = 0.0f32;
    for &v in logits.iter() {
        z += (v - m).exp();
    }
    Some((idx, if z > 0.0 { 1.0 / z } else { 0.0 }))
}

/// Sequential-f32 dot product of two equal-length rows (fixed order ⇒
/// deterministic), matching [`deepinfer_core::math`] conventions.
pub(crate) fn dot_rows(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

/// Weights of the whole drafter: `fc` (context projection), the drafter
/// layers, the final norm and the output head.
#[derive(Debug, Clone)]
pub struct BlockDrafterWeights {
    /// Context projection `[hidden, context_layers * hidden]` (the
    /// reference `fc`, input = the concatenated target-layer features).
    pub fc: Vec<f32>,
    /// Post-`fc` RMSNorm gain `[hidden]` (reference `hidden_norm`).
    pub hidden_norm: Vec<f32>,
    /// Drafter layers.
    pub layers: Vec<BlockLayerWeights>,
    /// Final RMSNorm gain `[hidden]` (reference `norm`).
    pub norm: Vec<f32>,
    /// Output head `[vocab, hidden]` — the target's `lm_head` when the
    /// checkpoint ties it (the reference always uses the target's).
    pub head: Vec<f32>,
}

impl BlockDrafterWeights {
    /// Validates the shapes against `hidden` / `vocab`, returning the
    /// context-layer count implied by `fc`.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] / [`Error::InvalidArgument`] on bad
    /// shapes.
    pub fn validate_shapes(&self, hidden: usize, vocab: usize) -> Result<usize> {
        ensure!(hidden >= 2, InvalidArgument, "drafter: hidden must be >= 2");
        ensure!(
            self.fc.len() % (hidden * hidden) == 0 && !self.fc.is_empty(),
            DimensionMismatch,
            "drafter: fc has {} floats, not a positive multiple of hidden*hidden ({})",
            self.fc.len(),
            hidden * hidden
        );
        let context_layers = self.fc.len() / (hidden * hidden);
        ensure!(
            context_layers <= MAX_CONTEXT_LAYERS,
            OutOfRange,
            "drafter: fc implies {context_layers} context layers, max {MAX_CONTEXT_LAYERS}"
        );
        for (name, v) in [("hidden_norm", &self.hidden_norm), ("norm", &self.norm)] {
            ensure!(
                v.len() == hidden,
                DimensionMismatch,
                "drafter: {name} length {} != hidden {hidden}",
                v.len()
            );
        }
        ensure!(
            !self.layers.is_empty(),
            InvalidArgument,
            "drafter: at least one layer is required"
        );
        for (l, layer) in self.layers.iter().enumerate() {
            layer
                .validate_shapes(hidden)
                .map_err(|e| Error::DimensionMismatch(format!("drafter layer {l}: {e}")))?;
        }
        ensure!(
            self.head.len() == vocab * hidden,
            DimensionMismatch,
            "drafter: head has {} floats, expected vocab*hidden = {}",
            self.head.len(),
            vocab * hidden
        );
        Ok(context_layers)
    }

    /// Random initialization for tests/reference runs.
    pub fn random(cfg: &BlockDrafterConfig, rng: &mut Philox) -> BlockDrafterWeights {
        BlockDrafterWeights {
            fc: random_matrix(rng, cfg.hidden, cfg.context_layers * cfg.hidden, 0.02),
            hidden_norm: vec![1.0; cfg.hidden],
            layers: (0..cfg.draft_layers)
                .map(|_| BlockLayerWeights::random(cfg.hidden, rng))
                .collect(),
            norm: vec![1.0; cfg.hidden],
            head: random_matrix(rng, cfg.vocab, cfg.hidden, 0.02),
        }
    }
}

/// The block-diffusion drafter: weights + knobs + rotary tables.
#[derive(Debug, Clone)]
pub struct BlockDrafter {
    /// The drafter weights.
    pub weights: BlockDrafterWeights,
    /// Runtime knobs (defaults are exact no-ops).
    pub knobs: BlockKnobs,
    config: BlockDrafterConfig,
    rope: Rope,
}

impl BlockDrafter {
    /// Random initialization for tests/reference runs. Dimensions are
    /// validated first (`hidden` must be even — rope spans the full
    /// single-head width).
    ///
    /// # Errors
    /// Invalid shapes ([`BlockDrafterConfig::validate`]).
    pub fn from_config(
        cfg: &BlockDrafterConfig,
        knobs: BlockKnobs,
        rng: &mut Philox,
    ) -> Result<BlockDrafter> {
        cfg.validate()?;
        let rope = Rope::new(
            cfg.hidden,
            RopeStyle::HalfSplit,
            knobs.rope_base,
            None,
            4096,
        )?;
        Ok(BlockDrafter {
            weights: BlockDrafterWeights::random(cfg, rng),
            knobs,
            config: *cfg,
            rope,
        })
    }

    /// Builds a drafter from loaded weights and knobs, validating the
    /// shapes against `hidden`/`vocab`.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] / [`Error::InvalidArgument`] /
    /// [`Error::OutOfRange`] on bad shapes or knob values.
    pub fn from_weights(
        weights: BlockDrafterWeights,
        knobs: BlockKnobs,
        hidden: usize,
        vocab: usize,
    ) -> Result<BlockDrafter> {
        let context_layers = weights.validate_shapes(hidden, vocab)?;
        ensure!(
            (knobs.mask_token as usize) < vocab || vocab == 0,
            OutOfRange,
            "drafter: mask token {} is outside the vocabulary ({vocab})",
            knobs.mask_token
        );
        if let Some(t) = knobs.softcap {
            ensure!(t > 0.0, InvalidArgument, "drafter: softcap must be > 0");
        }
        ensure!(
            knobs.input_embedding_scale.is_finite() && knobs.output_multiplier.is_finite(),
            InvalidArgument,
            "drafter: knob scales must be finite"
        );
        let rope = Rope::new(hidden, RopeStyle::HalfSplit, knobs.rope_base, None, 4096)?;
        Ok(BlockDrafter {
            weights,
            knobs,
            config: BlockDrafterConfig {
                hidden,
                vocab,
                draft_layers: 0, // informational; the weights carry the truth
                context_layers,
            },
            rope,
        })
    }

    /// The drafter's configuration (draft_layers is the constructor
    /// argument for random init; loaded drafters report 0 and carry the
    /// layers in their weights).
    pub fn config(&self) -> &BlockDrafterConfig {
        &self.config
    }

    /// The context feature row of one position: the selected target
    /// layers' hidden states concatenated (`extract_context_feature`).
    pub fn context_feature(layers: &[&[f32]]) -> Vec<f32> {
        let mut out = Vec::new();
        for l in layers {
            out.extend_from_slice(l);
        }
        out
    }

    /// Drafts a block of `k` tokens in **one forward pass** — the DFlash
    /// parallel drafting primitive.
    ///
    /// * `embedding` — the target's shared embedding table
    ///   (`[vocab, hidden]`, row-major).
    /// * `anchor` — the last committed token; its embedding is the
    ///   noise input of the block's first position.
    /// * `context_rows` — the projected-context **inputs**: one row per
    ///   context position, each the concatenation of the selected
    ///   target layers' features at that position (see
    ///   [`BlockDrafter::context_feature`]); the serve path passes the
    ///   single anchor-feature row. Each row's length must equal
    ///   `context_layers * hidden`.
    /// * `k` — the number of draft tokens (the block is `k + 1`
    ///   positions: anchor + `k` mask positions).
    ///
    /// Returns `k` [`DraftToken`]s — argmax picks with full-softmax
    /// confidence, the same semantics as the DSpark chain drafter, so
    /// the existing verification path consumes them unchanged.
    ///
    /// # Errors
    /// Shape/parameter violations; non-finite logits.
    pub fn draft_block(
        &self,
        embedding: &[f32],
        anchor: u32,
        context_rows: &[&[f32]],
        k: usize,
    ) -> Result<Vec<DraftToken>> {
        let h = self.config.hidden;
        let vocab = self.config.vocab;
        ensure!(
            (1..=MAX_BLOCK_LEN).contains(&k),
            OutOfRange,
            "draft_block: k must be in [1, {MAX_BLOCK_LEN}] (got {k})"
        );
        ensure!(
            !context_rows.is_empty() && context_rows.len() <= MAX_CONTEXT_ROWS,
            OutOfRange,
            "draft_block: context needs 1..={MAX_CONTEXT_ROWS} rows (got {})",
            context_rows.len()
        );
        ensure!(
            embedding.len() == vocab * h,
            DimensionMismatch,
            "draft_block: embedding has {} floats, expected vocab*hidden = {}",
            embedding.len(),
            vocab * h
        );
        ensure!(
            (anchor as usize) < vocab,
            OutOfRange,
            "draft_block: anchor {anchor} is outside the vocabulary ({vocab})"
        );
        let mask = self.knobs.mask_token;
        ensure!(
            (mask as usize) < vocab,
            OutOfRange,
            "draft_block: mask token {mask} is outside the vocabulary ({vocab})"
        );
        let ctx_width = self.config.context_layers * h;
        for (r, row) in context_rows.iter().enumerate() {
            ensure!(
                row.len() == ctx_width,
                DimensionMismatch,
                "draft_block: context row {r} has {} floats, expected context_layers*hidden = {ctx_width}",
                row.len()
            );
        }

        // 1. Noise inputs: the anchor embedding followed by k mask
        //    embeddings, scaled (reference `_raw_input_embeddings`).
        let b = k + 1;
        let scale = self.knobs.input_embedding_scale;
        let mut x = Vec::with_capacity(b * h);
        for &tok in &[anchor, mask] {
            let start = tok as usize * h;
            x.extend(embedding[start..start + h].iter().map(|v| v * scale));
        }
        for _ in 1..k {
            let start = mask as usize * h;
            x.extend(embedding[start..start + h].iter().map(|v| v * scale));
        }

        // 2. Context: fc -> hidden_norm, per row.
        let ctx_len = context_rows.len();
        let mut ctx = Vec::with_capacity(ctx_len * h);
        for row in context_rows {
            let mut proj = matvec(&self.weights.fc, row, h, ctx_width)?;
            rmsnorm(&mut proj, &self.weights.hidden_norm, BLOCK_RMS_EPS);
            ctx.extend_from_slice(&proj);
        }

        // 3. Drafter layers (one shared scratch set — see BlockScratch).
        let mut scratch = BlockScratch::default();
        for layer in &self.weights.layers {
            layer.forward(&mut x, &ctx, &self.rope, &mut scratch)?;
        }

        // 4. Final norm, head, logits knobs — the anchor position (0)
        //    is skipped, exactly the reference's `[:, 1 - verify_size:]`.
        let mut out = Vec::with_capacity(k);
        for i in 1..b {
            let mut row = x[i * h..(i + 1) * h].to_vec();
            rmsnorm(&mut row, &self.weights.norm, BLOCK_RMS_EPS);
            let mut logits = matvec(&self.weights.head, &row, vocab, h)?;
            let m = self.knobs.output_multiplier;
            for v in logits.iter_mut() {
                *v *= m;
            }
            if let Some(t) = self.knobs.softcap {
                for v in logits.iter_mut() {
                    *v = (*v / t).tanh() * t;
                }
            }
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                Numerical,
                "draft_block: non-finite logits at draft position {}",
                i - 1
            );
            let Some((idx, conf)) = argmax_confidence(&logits) else {
                return Err(Error::Internal("draft_block: empty logits".into()));
            };
            out.push(DraftToken {
                token: idx as u32,
                confidence: conf,
                logits,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden table generated from the reference formula
    /// (`z-lab/dflash` `build_target_layer_ids`, Python `round` =
    /// half-to-even): the `(7, 3)` and `(27, 5)` rows pin the
    /// half-to-even cases (2.5 -> 2, 7.5 -> 8... 12.5 -> 12).
    #[test]
    fn target_layer_ids_match_reference() {
        let cases: &[(usize, usize, &[usize])] = &[
            (28, 1, &[14]),
            (28, 2, &[1, 25]),
            (28, 3, &[1, 13, 25]),
            (28, 4, &[1, 9, 17, 25]),
            (61, 4, &[1, 20, 39, 58]),
            (32, 8, &[1, 5, 9, 13, 17, 21, 25, 29]),
            (7, 3, &[1, 2, 4]),
            (9, 3, &[1, 4, 6]),
            (16, 2, &[1, 13]),
            (
                64,
                16,
                &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61],
            ),
            (29, 3, &[1, 14, 26]),
            (27, 5, &[1, 7, 12, 18, 24]),
        ];
        for &(nt, nd, want) in cases {
            assert_eq!(
                build_target_layer_ids(nt, nd),
                want,
                "build_target_layer_ids({nt}, {nd})"
            );
        }
    }

    #[test]
    fn round_half_even_matches_python() {
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(-2.5), -2.0);
        assert_eq!(round_half_even(1.4), 1.0);
        assert_eq!(round_half_even(1.6), 2.0);
        assert_eq!(round_half_even(12.5), 12.0);
    }

    fn tiny() -> BlockDrafter {
        let cfg = BlockDrafterConfig {
            hidden: 8,
            vocab: 32,
            draft_layers: 2,
            context_layers: 1,
        };
        let mut rng = Philox::new(0xDF1A5, 1);
        BlockDrafter::from_config(&cfg, BlockKnobs::default(), &mut rng).unwrap()
    }

    #[test]
    fn draft_block_deterministic_and_structural() {
        let d = tiny();
        let h = d.config().hidden;
        let vocab = d.config().vocab;
        let embedding = random_matrix(&mut Philox::new(7, 1), vocab, h, 0.05);
        let ctx = [vec![0.1f32; h]];
        let ctx_rows: Vec<&[f32]> = ctx.iter().map(|r| r.as_slice()).collect();

        let a = d.draft_block(&embedding, 3, &ctx_rows, 5).unwrap();
        let b = d.draft_block(&embedding, 3, &ctx_rows, 5).unwrap();
        assert_eq!(a.len(), 5);
        for (da, db) in a.iter().zip(b.iter()) {
            // Same inputs -> bit-identical outputs (sequential f32).
            assert_eq!(da.token, db.token);
            assert_eq!(da.confidence, db.confidence);
            assert_eq!(da.logits, db.logits);
            assert!((da.token as usize) < vocab);
            assert!(da.confidence > 0.0 && da.confidence <= 1.0 + 1e-5);
            assert!(da.logits.iter().all(|v| v.is_finite()));
        }

        // k is honored.
        assert_eq!(d.draft_block(&embedding, 3, &ctx_rows, 1).unwrap().len(), 1);
        assert_eq!(d.draft_block(&embedding, 3, &ctx_rows, 9).unwrap().len(), 9);

        // Parameter violations.
        assert!(d.draft_block(&embedding, 3, &ctx_rows, 0).is_err());
        assert!(d
            .draft_block(&embedding, 3, &ctx_rows, MAX_BLOCK_LEN + 1)
            .is_err());
        assert!(d
            .draft_block(&embedding, vocab as u32, &ctx_rows, 4)
            .is_err());
        assert!(d.draft_block(&embedding, 3, &[], 4).is_err());
        let bad = [vec![0.0f32; h + 1]];
        let bad_rows: Vec<&[f32]> = bad.iter().map(|r| r.as_slice()).collect();
        assert!(d.draft_block(&embedding, 3, &bad_rows, 4).is_err());
    }

    #[test]
    fn mask_token_validation() {
        let knobs = BlockKnobs {
            mask_token: 999,
            ..Default::default()
        };
        let cfg = BlockDrafterConfig {
            hidden: 8,
            vocab: 32,
            draft_layers: 1,
            context_layers: 1,
        };
        let mut rng = Philox::new(1, 1);
        let d = BlockDrafter::from_config(&cfg, knobs, &mut rng).unwrap();
        let embedding = random_matrix(&mut Philox::new(2, 1), 32, 8, 0.05);
        let ctx = [vec![0.0f32; 8]];
        let ctx_rows: Vec<&[f32]> = ctx.iter().map(|r| r.as_slice()).collect();
        assert!(d.draft_block(&embedding, 3, &ctx_rows, 4).is_err());
    }

    /// Dual-source attention, hand-computed on a 2-wide hidden with the
    /// independent scalar math of the reference: identity projections,
    /// unit norms, zero MLP, one context row, block = anchor + 1 mask.
    /// With rope base 1e4 and dim 2 the single inverse frequency is
    /// `base^0 = 1`, so position `p` rotates the pair by `p` radians —
    /// recomputed here with `std::f64` trig, independently of the
    /// rope table.
    #[test]
    fn dual_source_attention_hand_computed() {
        let h = 2usize;
        let layer = BlockLayerWeights {
            attn_norm: vec![1.0; h],
            q_norm: vec![1.0; h],
            k_norm: vec![1.0; h],
            wq: identity(h),
            wk: identity(h),
            wv: identity(h),
            wo: identity(h),
            mlp_norm: vec![1.0; h],
            w_gate_up: vec![0.0; 2 * h * h],
            w_down: vec![0.0; h * h],
        };
        let rope = Rope::new(h, RopeStyle::HalfSplit, 10_000.0, None, 64).unwrap();

        // x = anchor [1, 0], mask [0, 1]; ctx = [[0.6, 0.8]].
        let mut x = vec![1.0f32, 0.0, 0.0, 1.0];
        let ctx = vec![0.6f32, 0.8];

        // Expected: independent scalar walk of the reference chain.
        //   normed = x / rms(x)                    (attn_norm, identity)
        //   q = normed / rms(normed)               (identity wq, q_norm)
        //   k = [ctx / rms(ctx) ; normed / rms(normed)]  (identity wk,
        //        k_norm; context keys project the RAW context rows)
        //   v = [ctx ; normed]                     (identity wv, no norm)
        //   rope: position p rotates by p radians  (HalfSplit, freq 1)
        //   scores: q_i . k_j / sqrt(2); softmax; out_i = sum w_j v_j
        //   x += out                               (identity wo, zero MLP)
        let mut expected = x.clone();
        {
            let norm2 = |a: f64, b: f64| -> (f64, f64) {
                let r = rms2(a, b);
                (a / r, b / r)
            };
            let rot = |p: f64, (a, b): (f64, f64)| -> (f64, f64) {
                let (c, s) = (p.cos(), p.sin());
                (a * c - b * s, a * s + b * c)
            };
            let normed_a = norm2(1.0, 0.0);
            let normed_m = norm2(0.0, 1.0);
            // Queries: q_norm on top of the projection, then rope at
            // their positions (1 = anchor, 2 = mask).
            let q_a = rot(1.0, norm2(normed_a.0, normed_a.1));
            let q_m = rot(2.0, norm2(normed_m.0, normed_m.1));
            // Keys: k_norm on the projected rows, then rope (positions
            // 0 = context, 1 = anchor, 2 = mask).
            let k_ctx = rot(0.0, norm2(0.6, 0.8));
            let k_a = rot(1.0, norm2(normed_a.0, normed_a.1));
            let k_m = rot(2.0, norm2(normed_m.0, normed_m.1));
            // Values: raw context row, normed noise rows (no rope).
            let vals = [(0.6f64, 0.8), normed_a, normed_m];
            let keys = [k_ctx, k_a, k_m];
            let dot2 = |a: (f64, f64), b: (f64, f64)| a.0 * b.0 + a.1 * b.1;
            let scale = 1.0f64 / 2.0f64.sqrt();
            for (i, q) in [q_a, q_m].iter().enumerate() {
                let mut scores: Vec<f32> =
                    keys.iter().map(|k| (dot2(*q, *k) * scale) as f32).collect();
                softmax_inplace(&mut scores);
                let mut out = (0.0f32, 0.0f32);
                for (j, w) in scores.iter().enumerate() {
                    out.0 += *w * vals[j].0 as f32;
                    out.1 += *w * vals[j].1 as f32;
                }
                expected[i * 2] += out.0;
                expected[i * 2 + 1] += out.1;
            }
        }

        let mut scratch = BlockScratch::default();
        layer.forward(&mut x, &ctx, &rope, &mut scratch).unwrap();
        for (got, want) in x.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 1e-5,
                "attention mismatch: got {got}, want {want}"
            );
        }
    }

    /// The DFlash acceptance rule is the existing verify path: the
    /// reference's
    /// `(block[1:] == argmax(rows[:-1])).cumprod(1).sum()` acceptance
    /// with bonus `argmax(rows[accepted])` equals
    /// [`crate::verify::verify_greedy`] over `[anchor row, rows..]`.
    #[test]
    fn block_verification_matches_reference_rule() {
        use crate::verify::verify_greedy;

        let vocab = 12usize;
        let spike = |t: u32| -> Vec<f32> {
            let mut r = vec![0.0f32; vocab];
            r[t as usize] = 40.0;
            r
        };
        // Draft block of 5 (from any drafter; tokens are what matters).
        let block: Vec<u32> = vec![3, 3, 7, 1, 9];

        // Case 1: the target agrees on everything and continues with 5.
        // Row layout = the engine's: row 0 is the anchor row (predicts
        // draft 0), row j the target row at draft j-1 (predicts draft j),
        // the last row the bonus source.
        let want: Vec<u32> = vec![3, 3, 7, 1, 9, 5];
        let all_rows: Vec<Vec<f32>> = want.iter().map(|&t| spike(t)).collect();
        let drafts = block
            .iter()
            .map(|&t| crate::draft::DraftToken {
                token: t,
                confidence: 0.5,
                logits: spike(t),
            })
            .collect::<Vec<_>>();
        let out = verify_greedy(&drafts, &all_rows).unwrap();
        assert_eq!(out.accepted, 5);
        assert_eq!(out.next_token, 5);

        // Reference rule, spelled out: draft j is accepted iff it equals
        // argmax(row j); the bonus is argmax(row `accepted`).
        let argmaxes: Vec<u32> = all_rows.iter().map(|r| argmax(r).unwrap() as u32).collect();
        let mut acc = 0usize;
        while acc < block.len() && block[acc] == argmaxes[acc] {
            acc += 1;
        }
        assert_eq!(acc, 5);
        assert_eq!(argmaxes[5], 5);

        // Case 2: rejection at position 2 — the reference's cumprod
        // truncation and the bonus from the rejecting row.
        let mut want: Vec<u32> = vec![3, 3, 7, 1, 9, 5];
        want[2] = 8; // target wants 8 where the block drafted 7.
        let all_rows: Vec<Vec<f32>> = want.iter().map(|&t| spike(t)).collect();
        let out = verify_greedy(&drafts, &all_rows).unwrap();
        assert_eq!(out.accepted, 2);
        assert_eq!(out.next_token, 8);
        let argmaxes: Vec<u32> = all_rows.iter().map(|r| argmax(r).unwrap() as u32).collect();
        let mut acc = 0usize;
        while acc < block.len() && block[acc] == argmaxes[acc] {
            acc += 1;
        }
        assert_eq!(acc, 2);
    }

    fn identity(n: usize) -> Vec<f32> {
        let mut m = vec![0.0f32; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        m
    }

    /// RMS magnitude of a 2-vector, eps included (independent
    /// re-computation of the house `rmsnorm`).
    fn rms2(a: f64, b: f64) -> f64 {
        ((a * a + b * b) / 2.0 + BLOCK_RMS_EPS as f64).sqrt()
    }

    /// The full module round trip: draft a block, verify against a
    /// synthetic all-accepting target, confirm the committed length and
    /// the rollback math (the reference loop's `produced` accounting).
    #[test]
    fn block_round_trip_all_accepting() {
        use crate::verify::{backtrack_steps, verify_greedy};

        let d = tiny();
        let h = d.config().hidden;
        let vocab = d.config().vocab;
        let embedding = random_matrix(&mut Philox::new(11, 1), vocab, h, 0.05);
        let ctx = [vec![0.05f32; h]];
        let ctx_rows: Vec<&[f32]> = ctx.iter().map(|r| r.as_slice()).collect();
        let k = 6;

        let drafts = d.draft_block(&embedding, 2, &ctx_rows, k).unwrap();
        assert_eq!(drafts.len(), k);
        // All-accepting synthetic target in the engine's row layout:
        // row 0 (the anchor row) predicts draft 0, row j predicts
        // draft j, the last row predicts the bonus 7 — `k + 1` rows.
        let mut all: Vec<Vec<f32>> = Vec::with_capacity(k + 1);
        for d2 in &drafts {
            all.push(spike(d2.token, vocab));
        }
        all.push(spike(7, vocab));
        let out = verify_greedy(&drafts, &all).unwrap();
        assert_eq!(out.accepted, k);
        assert_eq!(out.next_token, 7);
        assert_eq!(backtrack_steps(&drafts, &out), 0);
        // The reference's `produced = acceptance_length + 1`.
        assert_eq!(out.accepted + 1, k + 1);
    }

    fn spike(t: u32, vocab: usize) -> Vec<f32> {
        let mut r = vec![0.0f32; vocab];
        r[t as usize] = 40.0;
        r
    }

    #[test]
    fn context_feature_concatenates() {
        let a = vec![1.0f32, 2.0];
        let b = vec![3.0f32, 4.0];
        let f = BlockDrafter::context_feature(&[&a, &b]);
        assert_eq!(f, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn knobs_are_noops_at_defaults() {
        let knobs = BlockKnobs::default();
        assert_eq!(knobs.input_embedding_scale, 1.0);
        assert_eq!(knobs.output_multiplier, 1.0);
        assert_eq!(knobs.softcap, None);
        assert_eq!(knobs.mask_token, 0);
        assert_eq!(knobs.rope_base, 10_000.0);
    }
}
