//! Per-layer incremental DSA indexer key state (the A2-incremental path).
//!
//! The classic score stage re-derives the whole key-side state on every
//! call: the per-(token, head) RMSNorm, the lightning quantization of
//! every complete block and the cascade conv features of every row — all
//! of which are immutable once a key row exists. This module materializes
//! each form exactly once, at append time:
//!
//! * **`normed`** — the per-(token, head) RMSNormed key rows (the thunder
//!   state; the trailing incomplete `quant_block` block stays here in
//!   f32, exactly like the per-call semantics);
//! * **`quantized`** — the lightning-quantized complete blocks (frozen
//!   at block completion: the E8M0 scale comes from the block's amax,
//!   which cannot change once the block is complete);
//! * **`cfeat`** — the conv-branch feature rows, post gated-RMSNorm;
//! * **`raw`** — the RAW projected rows (the conv window's source),
//!   kept whole so truncation to any prefix followed by re-appends
//!   reproduces the per-call features bit-exactly.
//!
//! Every value is bit-identical to the per-call derivation (the same
//! operations in the same per-element order), so
//! [`crate::indexer_scores_prepared`] equals [`crate::indexer_scores`]
//! on the same rows — the per-step cost drops from
//! `O(rows · index_dim)` re-derivation to an `O(index_dim)` append plus
//! the inherent `O(rows · index_dim)` scoring.

use deepinfer_core::norm::rms_mean_square;
use deepinfer_core::{ensure, Result};

use crate::{checked_dim, ensure_finite, sigmoid, NORM_EPS};

/// The four materialized key-state buffers — the plain snapshot/restore
/// form of [`IndexerKeyState`] (the P/D wire codec moves exactly these
/// blobs; the semantic rebuild happens at restore, with the model
/// configuration in hand).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IndexerKeyParts {
    /// `[rows][index_dim]` — the RAW projected rows.
    pub raw: Vec<f32>,
    /// `[rows][index_dim]` — per-(token, head) RMSNormed rows.
    pub normed: Vec<f32>,
    /// `[complete_rows][index_dim]` — lightning-quantized complete
    /// blocks (a row prefix).
    pub quantized: Vec<f32>,
    /// `[rows][index_dim]` — conv-branch features, post gated-RMSNorm.
    pub cfeat: Vec<f32>,
}

/// E4M3 quantization target range (mirrors `thunder`).
const E4M3_MAX: f32 = 448.0;

/// The incremental key state of one DSA indexer layer.
///
/// Appends are `O(index_dim)`; [`IndexerKeyState::truncate`] is the exact
/// rollback primitive (rows are only ever dropped from the tail, and a
/// block is quantized only once all its rows exist — truncation past a
/// completed boundary simply drops quantized rows).
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerKeyState {
    /// `[rows][index_dim]` — per-(token, head) RMSNormed key rows.
    normed: Vec<f32>,
    /// `[complete_rows][index_dim]` — lightning-quantized complete
    /// blocks (a prefix of the rows).
    quantized: Vec<f32>,
    /// `[rows][index_dim]` — conv-branch features, post gated-RMSNorm.
    cfeat: Vec<f32>,
    /// `[rows][index_dim]` — the RAW projected rows (the conv window's
    /// source; kept whole so a truncate to ANY prefix followed by
    /// re-appends reproduces the per-call features bit-exactly).
    raw: Vec<f32>,
    num_heads: usize,
    head_dim: usize,
    quant_block: usize,
    max_kernel: usize,
}

impl IndexerKeyState {
    /// Creates an empty state for an indexer geometry.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on non-positive
    /// parameters.
    pub fn new(num_heads: usize, head_dim: usize, quant_block: usize, max_kernel: usize) -> Result<Self> {
        ensure!(
            num_heads >= 1,
            InvalidArgument,
            "num_heads must be >= 1 (got {num_heads})"
        );
        ensure!(
            head_dim >= 1,
            InvalidArgument,
            "head_dim must be >= 1 (got {head_dim})"
        );
        ensure!(
            quant_block >= 1,
            InvalidArgument,
            "quant_block must be >= 1 (got {quant_block})"
        );
        Ok(IndexerKeyState {
            normed: Vec::new(),
            quantized: Vec::new(),
            cfeat: Vec::new(),
            raw: Vec::new(),
            num_heads,
            head_dim,
            quant_block,
            max_kernel,
        })
    }

    /// Number of key rows held.
    pub fn rows(&self) -> usize {
        self.normed.len() / (self.num_heads * self.head_dim)
    }

    /// Number of rows covered by complete (quantized) blocks.
    pub fn quantized_rows(&self) -> usize {
        self.quantized.len() / (self.num_heads * self.head_dim)
    }

    /// The RMSNormed rows (`[rows][index_dim]`; the thunder state).
    pub fn normed(&self) -> &[f32] {
        &self.normed
    }

    /// The lightning-quantized complete-block rows (a row prefix).
    pub fn quantized(&self) -> &[f32] {
        &self.quantized
    }

    /// The conv-branch feature rows, post gated-RMSNorm.
    pub fn cfeat(&self) -> &[f32] {
        &self.cfeat
    }

    /// Appends one key row (the RAW projected indexer vector,
    /// `[index_dim]`), deriving every cached form exactly once:
    /// per-(token, head) RMSNorm, the conv features over the raw window,
    /// the gated RMSNorm of the feature row, and — when the new row
    /// completes a `quant_block` block — the block's lightning
    /// quantization.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::DimensionMismatch`] on a row-length
    /// disagreement; [`deepinfer_core::Error::Numerical`] on non-finite
    /// inputs; [`deepinfer_core::Error::CapacityExceeded`] on overflow.
    pub fn append(&mut self, k_proj_row: &[f32], kernels: &[Vec<f32>], gain: &[f32]) -> Result<()> {
        let index_dim = self.num_heads * self.head_dim;
        ensure!(
            k_proj_row.len() == index_dim,
            DimensionMismatch,
            "key row has {} elements, expected index_dim = {index_dim}",
            k_proj_row.len()
        );
        ensure!(
            gain.len() == index_dim,
            DimensionMismatch,
            "gain has {} entries, expected index_dim = {index_dim}",
            gain.len()
        );
        ensure_finite(k_proj_row, "k_proj_row")?;

        // 1. Per-(token, head) RMSNorm of the new row (thunder state).
        let normed_start = self.normed.len();
        self.normed.extend_from_slice(k_proj_row);
        for h in 0..self.num_heads {
            let s = &mut self.normed[normed_start + h * self.head_dim
                ..normed_start + (h + 1) * self.head_dim];
            let inv = 1.0 / (rms_mean_square(s) + NORM_EPS).sqrt();
            for v in s.iter_mut() {
                *v *= inv;
            }
        }

        // 2. Conv features of the new row over the raw window (the same
        //    cascade-major, tap, dim accumulation order as the per-call
        //    loop; tap 0 is the new row itself, tap t the raw row t back),
        //    then the gated RMSNorm.
        let mut feat = vec![0.0f32; index_dim];
        let rows_before = self.raw.len() / index_dim;
        for kw in kernels {
            for (t, &wt) in kw.iter().enumerate() {
                if t > rows_before {
                    break; // causal: k[j - t] does not exist
                }
                // Row j - t: the new row itself at t == 0, else the raw
                // row t back.
                let src: &[f32] = if t == 0 {
                    k_proj_row
                } else {
                    &self.raw[self.raw.len() - t * index_dim
                        ..self.raw.len() - (t - 1) * index_dim]
                };
                for (f, &sv) in feat.iter_mut().zip(src.iter()) {
                    *f += wt * sv;
                }
            }
        }
        let g = sigmoid(deepinfer_core::math::dot(&feat, gain));
        let inv = 1.0 / (rms_mean_square(&feat) + NORM_EPS).sqrt();
        self.cfeat.extend(feat.iter().map(|v| v * g * inv));

        // 3. The raw row is kept whole (exact rollback: features of any
        //    re-appended row read the same raw window again).
        self.raw.extend_from_slice(k_proj_row);

        // 4. Lightning quantization when the new row completes a block.
        let rows = self.rows();
        if rows % self.quant_block == 0 {
            let start = (rows - self.quant_block) * index_dim;
            let blk = &self.normed[start..rows * index_dim];
            let mut amax = 0.0f32;
            for &v in blk.iter() {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let ratio = amax / E4M3_MAX;
            if ratio > 0.0 {
                let scale = deepinfer_core::format::e8m0_to_f32(
                    deepinfer_core::format::f32_to_e8m0(ratio, deepinfer_core::format::E8M0Round::Ceil)?,
                );
                for &v in blk.iter() {
                    self.quantized.push(
                        deepinfer_core::format::e4m3_to_f32(
                            deepinfer_core::format::f32_to_e4m3_rne(v / scale, true),
                        ) * scale,
                    );
                }
            } else {
                self.quantized.extend(std::iter::repeat(0.0f32).take(blk.len()));
            }
        }
        Ok(())
    }

    /// The exact rollback primitive: drops the newest rows beyond `rows`
    /// from every cached form (the quantized prefix only ever shrinks
    /// past a completed-block boundary, never mid-block, so the remaining
    /// state is bit-identical to a cold append of the same rows).
    /// `Vec::truncate`-clamped: a `rows` count beyond what is held is a
    /// no-op (non-indexed layers hold no rows while the sequence
    /// grows).
    pub fn truncate(&mut self, rows: usize) {
        if rows >= self.rows() {
            return;
        }
        let index_dim = self.num_heads * self.head_dim;
        let complete = (rows / self.quant_block) * self.quant_block;
        self.normed.truncate(rows * index_dim);
        self.quantized.truncate(complete * index_dim);
        self.cfeat.truncate(rows * index_dim);
        self.raw.truncate(rows * index_dim);
    }

    /// The snapshot form (the four buffers; clone-able, wire-encodable).
    pub fn parts(&self) -> IndexerKeyParts {
        IndexerKeyParts {
            raw: self.raw.clone(),
            normed: self.normed.clone(),
            quantized: self.quantized.clone(),
            cfeat: self.cfeat.clone(),
        }
    }

    /// Rebuilds a state from its cached parts (the snapshot/restore path).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on shape disagreement
    /// between the parts or with the geometry.
    pub fn from_parts(
        raw: Vec<f32>,
        normed: Vec<f32>,
        quantized: Vec<f32>,
        cfeat: Vec<f32>,
        num_heads: usize,
        head_dim: usize,
        quant_block: usize,
        max_kernel: usize,
    ) -> Result<Self> {
        let index_dim = checked_dim(num_heads, head_dim, "index dim")?;
        let rows = normed.len() / index_dim;
        ensure!(
            normed.len() == rows * index_dim,
            InvalidArgument,
            "normed length {} is not a multiple of index_dim {index_dim}",
            normed.len()
        );
        ensure!(
            raw.len() == normed.len(),
            InvalidArgument,
            "raw length {} disagrees with normed length {}",
            raw.len(),
            normed.len()
        );
        ensure!(
            cfeat.len() == normed.len(),
            InvalidArgument,
            "cfeat length {} disagrees with normed length {}",
            cfeat.len(),
            normed.len()
        );
        let complete = (rows / quant_block) * quant_block;
        ensure!(
            quantized.len() == complete * index_dim,
            InvalidArgument,
            "quantized length {} != complete-block rows {complete} x index_dim {index_dim}",
            quantized.len()
        );
        Ok(IndexerKeyState {
            normed,
            quantized,
            cfeat,
            raw,
            num_heads,
            head_dim,
            quant_block,
            max_kernel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        indexer_scores, indexer_scores_prepared, LightningIndexerConfig, LightningIndexerWeights,
    };
    use deepinfer_core::prop::random_vec;
    use deepinfer_core::rng::Philox;

    fn cfg() -> LightningIndexerConfig {
        LightningIndexerConfig {
            hidden_size: 16,
            num_heads: 4,
            head_dim: 6,
            block_size: 8,
            topk_tokens: 10,
            preselect_per_block: 3,
            quant_block: 5,
            conv_kernels: vec![3, 5],
            extrapolation_window: Some(12),
        }
    }

    #[test]
    fn prepared_scores_match_classic_bitwise() {
        // The incremental golden: append the rows token-by-token, score
        // through the prepared path, and compare bit-exact against the
        // classic per-call derivation at EVERY prefix length (including
        // mid-block, block-boundary and decode shapes), for the neutral
        // and the cascade blend.
        let cfg = cfg();
        for seed in [0x51A7u64, 0x51A8, 0x51A9] {
            let mut rng = Philox::new(seed, 3);
            let w = LightningIndexerWeights::from_config(&cfg, &mut rng);
            let gain = crate::conv_norm_gain_from_wk(&w.wk, cfg.num_heads * cfg.head_dim, cfg.hidden_size);
            let s_q = 2usize;
            let s_kv = 13usize;
            let qh = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
            let kh = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
            let index_dim = cfg.num_heads * cfg.head_dim;
            let mut st = IndexerKeyState::new(
                cfg.num_heads,
                cfg.head_dim,
                cfg.quant_block,
                cfg.conv_kernels.iter().copied().max().unwrap_or(1),
            )
            .unwrap();
            for t in 0..s_kv {
                let row = &kh[t * cfg.hidden_size..(t + 1) * cfg.hidden_size];
                let mut one = Vec::new();
                crate::project_k_rows_append(&w.wk, row, 1, cfg.hidden_size, index_dim, &mut one)
                    .unwrap();
                st.append(&one, &w.conv_weights, &gain).unwrap();
                for mix in [1.0f32, crate::CASCADE_MIX_EXPONENT] {
                    let n = s_q.min(t + 1);
                    let qh_n = &qh[..n * cfg.hidden_size];
                    let kh_n = &kh[..(t + 1) * cfg.hidden_size];
                    let classic =
                        indexer_scores(&w, &cfg, qh_n, kh_n, n, t + 1, mix).unwrap();
                    let fast =
                        indexer_scores_prepared(&w, &cfg, qh_n, &st, n, mix).unwrap();
                    assert_eq!(
                        classic, fast,
                        "seed {seed:#x}, rows {}, mix {mix}",
                        t + 1
                    );
                }
            }
        }
    }

    #[test]
    fn truncate_is_exact_rollback() {
        // Rolling back to any prefix and re-appending the same rows must
        // reproduce the identical state (the quantized prefix only ever
        // shrinks past a completed-block boundary).
        let cfg = cfg();
        let mut rng = Philox::new(0x51AB, 3);
        let w = LightningIndexerWeights::from_config(&cfg, &mut rng);
        let gain = crate::conv_norm_gain_from_wk(&w.wk, cfg.num_heads * cfg.head_dim, cfg.hidden_size);
        let index_dim = cfg.num_heads * cfg.head_dim;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut kh = Vec::new();
        for _ in 0..12 {
            let r = random_vec(&mut rng, cfg.hidden_size, 1.0);
            kh.extend_from_slice(&r);
        }
        for t in 0..12 {
            let mut one = Vec::new();
            crate::project_k_rows_append(
                &w.wk,
                &kh[t * cfg.hidden_size..(t + 1) * cfg.hidden_size],
                1,
                cfg.hidden_size,
                index_dim,
                &mut one,
            )
            .unwrap();
            rows.push(one);
        }
        let build = |n: usize| -> IndexerKeyState {
            let mut st = IndexerKeyState::new(
                cfg.num_heads,
                cfg.head_dim,
                cfg.quant_block,
                cfg.conv_kernels.iter().copied().max().unwrap_or(1),
            )
            .unwrap();
            for r in &rows[..n] {
                st.append(r, &w.conv_weights, &gain).unwrap();
            }
            st
        };
        let full = build(12);
        for keep in [0usize, 1, 4, 5, 6, 10, 11, 12] {
            let mut st = full.clone();
            st.truncate(keep);
            assert_eq!(st.rows(), keep);
            assert_eq!(st, build(keep), "rollback to {keep} rows must be exact");
        }
        // Beyond the held count: a clamped no-op (Vec::truncate).
        let mut st = full.clone();
        st.truncate(13);
        assert_eq!(st, full);
    }

    #[test]
    fn from_parts_validates_shapes() {
        let cfg = cfg();
        let id = cfg.num_heads * cfg.head_dim;
        // normed not a multiple of the index dim: rejected.
        assert!(IndexerKeyState::from_parts(
            vec![0.0f32; 3 * id + 1],
            vec![0.0f32; 3 * id + 1],
            vec![],
            vec![0.0f32; 3 * id],
            cfg.num_heads,
            cfg.head_dim,
            cfg.quant_block,
            5,
        )
        .is_err());
        // cfeat length disagrees: rejected.
        assert!(IndexerKeyState::from_parts(
            vec![0.0f32; 3 * id],
            vec![0.0f32; 3 * id],
            vec![],
            vec![0.0f32; 2 * id],
            cfg.num_heads,
            cfg.head_dim,
            cfg.quant_block,
            5,
        )
        .is_err());
        // 3 rows at quant_block 5 -> 0 complete blocks; an empty
        // quantized prefix is the valid shape.
        let st = IndexerKeyState::from_parts(
            vec![0.0f32; 3 * id],
            vec![0.0f32; 3 * id],
            vec![],
            vec![0.0f32; 3 * id],
            cfg.num_heads,
            cfg.head_dim,
            cfg.quant_block,
            5,
        )
        .unwrap();
        assert_eq!(st.rows(), 3);
        assert_eq!(st.quantized_rows(), 0);
        // 6 rows -> 1 complete block of 5; a mismatched quantized
        // prefix is rejected.
        assert!(IndexerKeyState::from_parts(
            vec![0.0f32; 6 * id],
            vec![0.0f32; 6 * id],
            vec![0.0f32; 5 * id + 1],
            vec![0.0f32; 6 * id],
            cfg.num_heads,
            cfg.head_dim,
            cfg.quant_block,
            5,
        )
        .is_err());
    }
}
