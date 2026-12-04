//! The MSA2 compressed multi-head Index Branch (§2.1, Eq. 3–5).
//!
//! Eq. 3 projects the indexer input into `H_I = 16` RoPE'd, per-head
//! RMSNormed index query heads of `d_I = 128` and a single index key
//! head of the same dim (RoPE on 64 of the 128 dims for both). Eq. 4
//! pools each window of `W = 4` consecutive index keys *within a
//! document* into one representative key through a softmax over the
//! learned per-layer query `q̂` — a 4× reduction of both indexer
//! computation and index-key storage (four compressed keys per
//! 16-token block). Eq. 5 scores each candidate block by the maximum
//! scaled dot product over index heads and the block's windows:
//!
//! `score(i, b) = max_h max_{W ⊆ B_b} ⟨q^I_{h,i}, k̄^I_W⟩ / √d_I`
//!
//! ## Determinism contract
//!
//! The pooled key of a window is recomputed from its member keys in
//! ascending row order whenever membership grows (a partial window at
//! the tail of its document), and frozen once the window is full or
//! its document has ended — so incremental appends, a cold rebuild
//! from the same rows, and any truncate-then-reappend sequence all
//! produce bit-identical compressed keys. Scoring iterates windows in
//! ascending order and heads in ascending order under an
//! order-independent `max`, so the score matrix is bit-deterministic.
//! The `1/√d_I` scale of Eq. 4/5 is the PRECOMPUTED reciprocal
//! (`s = ⟨q, k⟩ · (1/√d_I)`) — the canonical pinned form (a literal
//! division is not bit-identical to the reciprocal product).
//!
//! ## Modeling notes
//!
//! * The reference keeps the RAW rotated key rows (`keys`) so that
//!   [`IndexKeyState::truncate`] is an exact rollback primitive; the
//!   DEPLOYED cache stores only the 4×-compressed keys (the
//!   `128/4 = 32` B/token/layer term of the storage accounting).
//! * A window's block is the block containing its FIRST member key
//!   (Eq. 5's `W ⊆ B_b` is exact for the paper's aligned
//!   `W=4 divides B_k=16` layout; document tails may start windows
//!   off the alignment, and the first-key rule keeps the assignment
//!   total and deterministic).

use crate::config::Msa2Config;
use crate::weights::Msa2Weights;
use crate::{checked_dim, ensure_finite, project_xwt, NORM_EPS};
use deepinfer_core::norm::rms_mean_square;
use deepinfer_core::rope::Rope;
use deepinfer_core::{ensure, Result};

/// One compression window: up to `W` consecutive index keys of one
/// document pooled into the representative key `k̄^I_W` (Eq. 4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// First member row (absolute key position).
    pub start: usize,
    /// Member count (≤ `compress_window`; a trailing window of a
    /// document may hold fewer).
    pub members: usize,
    /// The window's document id.
    pub doc: u64,
}

/// The incremental index-key state of one MSA2 layer: every rotated
/// index key row plus the compressed-window cache the score stage
/// reads.
///
/// The per-layer compression query `q̂` (Eq. 4) is owned by the state —
/// it is a layer constant. Appends are `O(d_I)` amortized (one
/// pooled-key recompute over the current tail window);
/// [`IndexKeyState::truncate`] is the exact rollback primitive.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexKeyState {
    /// `[rows][d_I]` — rotated index key rows `k^I_j` (Eq. 3).
    keys: Vec<f32>,
    /// Per-row document ids (windows never cross a document boundary).
    docs: Vec<u64>,
    /// Compression windows, in ascending `start` order.
    windows: Vec<Window>,
    /// `[n_windows][d_I]` — the pooled representative keys (Eq. 4).
    pooled: Vec<f32>,
    /// The layer's compression query `q̂` (Eq. 4).
    qhat: Vec<f32>,
    d_index: usize,
    compress_window: usize,
}

impl IndexKeyState {
    /// An empty state for an indexer geometry, owning the layer's
    /// compression query `q̂`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a non-positive
    /// `d_index`/`compress_window`;
    /// [`deepinfer_core::Error::DimensionMismatch`] when `qhat` does
    /// not have `d_index` elements.
    pub fn new(d_index: usize, compress_window: usize, qhat: &[f32]) -> Result<Self> {
        ensure!(d_index >= 1, InvalidArgument, "d_index must be >= 1");
        ensure!(
            compress_window >= 1,
            InvalidArgument,
            "compress_window must be >= 1"
        );
        ensure!(
            qhat.len() == d_index,
            DimensionMismatch,
            "qhat has {} elements, expected d_index = {d_index}",
            qhat.len()
        );
        Ok(IndexKeyState {
            keys: Vec::new(),
            docs: Vec::new(),
            windows: Vec::new(),
            pooled: Vec::new(),
            qhat: qhat.to_vec(),
            d_index,
            compress_window,
        })
    }

    /// Number of index-key rows held.
    pub fn rows(&self) -> usize {
        self.docs.len()
    }

    /// The compression windows (ascending).
    pub fn windows(&self) -> &[Window] {
        &self.windows
    }

    /// The pooled representative keys, flat `[n_windows][d_index]`.
    pub fn pooled(&self) -> &[f32] {
        &self.pooled
    }

    /// The rotated key rows, flat `[rows][d_index]`.
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    /// The layer's compression query `q̂`.
    pub fn qhat(&self) -> &[f32] {
        &self.qhat
    }

    /// Appends one rotated index-key row (the Eq. 3 form — see
    /// [`index_key_rows`]) belonging to document `doc`, maintaining
    /// the compressed-window cache (Eq. 4).
    ///
    /// A window never crosses a document boundary: a doc change forces
    /// a new window; a window fills at `compress_window` members; the
    /// trailing window of a document re-pools as it grows.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::DimensionMismatch`] on a row-length
    /// disagreement; [`deepinfer_core::Error::Numerical`] on
    /// non-finite rows or a degenerate softmax (all-`-inf` logits).
    pub fn append(&mut self, k_row: &[f32], doc: u64) -> Result<()> {
        ensure!(
            k_row.len() == self.d_index,
            DimensionMismatch,
            "index key row has {} elements, expected d_index = {}",
            k_row.len(),
            self.d_index
        );
        ensure_finite(k_row, "index key row")?;
        let row = self.docs.len();
        self.keys.extend_from_slice(k_row);
        self.docs.push(doc);

        let same_doc = self.windows.last().map(|w| w.doc) == Some(doc);
        let open = self
            .windows
            .last()
            .map(|w| w.members < self.compress_window)
            .unwrap_or(false);
        if same_doc && open {
            // Grow the tail window of the same document.
            let w = self.windows.last_mut().expect("checked open");
            w.members += 1;
        } else {
            self.windows.push(Window {
                start: row,
                members: 1,
                doc,
            });
            self.pooled
                .extend(std::iter::repeat_n(0.0f32, self.d_index));
        }
        let idx = self.windows.len() - 1;
        let start = self.windows[idx].start;
        let members = self.windows[idx].members;
        self.repool(idx, start, members)?;
        Ok(())
    }

    /// Recomputes window `idx`'s pooled key (Eq. 4): member logits
    /// `⟨q̂, k_l⟩/√d_I`, softmax over members (ascending), weighted sum.
    fn repool(&mut self, idx: usize, start: usize, members: usize) -> Result<()> {
        let di = self.d_index;
        let scale = 1.0 / (di as f32).sqrt();
        // Logits over the member rows, ascending.
        let mut logits = Vec::with_capacity(members);
        for l in 0..members {
            let row = &self.keys[(start + l) * di..(start + l + 1) * di];
            logits.push(deepinfer_core::math::dot(&self.qhat, row) * scale);
        }
        // Softmax (numerically stable, max over members — ascending).
        let mut m = f32::NEG_INFINITY;
        for &l in logits.iter() {
            if l > m {
                m = l;
            }
        }
        ensure!(
            m.is_finite(),
            Numerical,
            "window {idx}: softmax logits are all -inf (degenerate qhat dot key)"
        );
        let mut denom = 0.0f32;
        for &l in logits.iter() {
            denom += (l - m).exp();
        }
        // Weighted sum over member rows, ascending.
        let out = &mut self.pooled[idx * di..(idx + 1) * di];
        out.iter_mut().for_each(|v| *v = 0.0);
        for l in 0..members {
            let w = (logits[l] - m).exp() / denom;
            let row = &self.keys[(start + l) * di..(start + l + 1) * di];
            for (o, &v) in out.iter_mut().zip(row.iter()) {
                *o += w * v;
            }
        }
        Ok(())
    }

    /// The exact rollback primitive: drops rows beyond `rows` (their
    /// windows with them) and re-pools the window straddling the
    /// boundary over its surviving members — bit-identical to a cold
    /// rebuild of the same rows.
    pub fn truncate(&mut self, rows: usize) {
        if rows >= self.rows() {
            return;
        }
        let di = self.d_index;
        self.keys.truncate(rows * di);
        self.docs.truncate(rows);
        // Drop fully-dropped windows; the boundary window keeps its
        // surviving members.
        let mut n_windows = 0usize;
        for (i, w) in self.windows.iter().enumerate() {
            if w.start < rows {
                n_windows = i + 1;
            }
        }
        self.windows.truncate(n_windows);
        self.pooled.truncate(n_windows * di);
        if let Some(w) = self.windows.last_mut() {
            let survivors = rows.saturating_sub(w.start).min(w.members);
            w.members = survivors;
            let start = w.start;
            // Re-pool over the surviving members (infallible: the
            // same rows pooled identically before).
            if survivors > 0 {
                let _ = self.repool(n_windows - 1, start, survivors);
            }
        }
    }

    /// Batch constructor: appends `k_rows` (`[n][d_index]`, the Eq. 3
    /// rotated form) with per-row document ids — the golden the
    /// incremental appends must reproduce bit-exactly.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::DimensionMismatch`] on shape
    /// disagreement (propagated from [`IndexKeyState::append`]).
    pub fn from_rows(
        k_rows: &[f32],
        docs: &[u64],
        d_index: usize,
        compress_window: usize,
        qhat: &[f32],
    ) -> Result<Self> {
        let mut st = IndexKeyState::new(d_index, compress_window, qhat)?;
        ensure!(
            docs.len() * d_index == k_rows.len(),
            DimensionMismatch,
            "k_rows has {} elements, expected {} rows x d_index {d_index}",
            k_rows.len(),
            docs.len()
        );
        for (r, &doc) in docs.iter().enumerate() {
            st.append(&k_rows[r * d_index..(r + 1) * d_index], doc)?;
        }
        Ok(st)
    }
}

/// Projects hidden rows into the rotated, per-head-normed index QUERY
/// heads (Eq. 3): `[q^I_{1,i}; ...; q^I_{H_I,i}] = RoPE(Norm(W^IQ x))`
/// — per-head RMSNorm over each `d_I` slice, RoPE on the first
/// `index_rotary_dim` dims of each head at the row's position.
///
/// Returns `[s_q][H_I · d_I]`.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape
/// disagreement; [`deepinfer_core::Error::Numerical`] on non-finite
/// values; [`deepinfer_core::Error::OutOfRange`] on a position beyond
/// the rope cache.
pub fn index_query_rows(
    w: &Msa2Weights,
    cfg: &Msa2Config,
    rope: &Rope,
    x_hidden: &[f32],
    s_q: usize,
    positions: &[u32],
) -> Result<Vec<f32>> {
    let (hidden, di, hi) = (cfg.hidden_size, cfg.index_dim, cfg.index_heads);
    let q_len = checked_dim(s_q, hidden, "x_hidden length")?;
    ensure!(
        x_hidden.len() == q_len,
        DimensionMismatch,
        "x_hidden has {} elements, expected s_q*hidden = {q_len}",
        x_hidden.len()
    );
    ensure!(
        positions.len() == s_q,
        DimensionMismatch,
        "positions has {} entries, expected s_q = {s_q}",
        positions.len()
    );
    ensure_finite(x_hidden, "x_hidden")?;
    let wq_len = checked_dim(hi, di, "w_iq rows")?
        .checked_mul(hidden)
        .ok_or_else(|| deepinfer_core::Error::CapacityExceeded("w_iq size".into()))?;
    ensure!(
        w.w_iq.len() == wq_len,
        DimensionMismatch,
        "w_iq has {} elements, expected H_I*d_I*hidden = {wq_len}",
        w.w_iq.len()
    );
    let mut q = vec![0.0f32; checked_dim(s_q, hi * di, "q length")?];
    project_xwt(&mut q, &w.w_iq, x_hidden, s_q, hidden, hi * di);
    // Per-head RMSNorm over each d_I slice.
    for row in q.chunks_exact_mut(hi * di) {
        for h in 0..hi {
            let s = &mut row[h * di..(h + 1) * di];
            let inv = 1.0 / (rms_mean_square(s) + NORM_EPS).sqrt();
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
    }
    // RoPE on the first index_rotary_dim dims of each head.
    for h in 0..hi {
        rope.apply_at(positions, &mut q, hi * di, h * di)?;
    }
    Ok(q)
}

/// Projects hidden rows into the rotated index KEY rows (Eq. 3):
/// `k^I_j = RoPE(Norm(W^IK x_j))` — RMSNorm over the single `d_I`-dim
/// key head, RoPE on the first `index_rotary_dim` dims at position `j`.
///
/// Returns `[n][d_I]`.
///
/// # Errors
/// See [`index_query_rows`] (the shared validation set).
pub fn index_key_rows(
    w: &Msa2Weights,
    cfg: &Msa2Config,
    rope: &Rope,
    x_hidden: &[f32],
    n: usize,
    positions: &[u32],
) -> Result<Vec<f32>> {
    let (hidden, di) = (cfg.hidden_size, cfg.index_dim);
    let k_len = checked_dim(n, hidden, "x_hidden length")?;
    ensure!(
        x_hidden.len() == k_len,
        DimensionMismatch,
        "x_hidden has {} elements, expected n*hidden = {k_len}",
        x_hidden.len()
    );
    ensure!(
        positions.len() == n,
        DimensionMismatch,
        "positions has {} entries, expected n = {n}",
        positions.len()
    );
    ensure_finite(x_hidden, "x_hidden")?;
    let wk_len = checked_dim(di, hidden, "w_ik length")?;
    ensure!(
        w.w_ik.len() == wk_len,
        DimensionMismatch,
        "w_ik has {} elements, expected d_I*hidden = {wk_len}",
        w.w_ik.len()
    );
    let mut k = vec![0.0f32; checked_dim(n, di, "k length")?];
    project_xwt(&mut k, &w.w_ik, x_hidden, n, hidden, di);
    for row in k.chunks_exact_mut(di) {
        let inv = 1.0 / (rms_mean_square(row) + NORM_EPS).sqrt();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    rope.apply_at(positions, &mut k, di, 0)?;
    Ok(k)
}

/// The block-score stage (Eq. 5): for each query, the maximum scaled
/// dot product over index heads and the windows of each block.
///
/// A window is eligible for the query at absolute position `p_i` when
/// its first member row is `≤ p_i` (a window entirely after the query
/// cannot contribute — its keys are all `j > i`). A block with no
/// eligible window carries the `-inf` sentinel and is never selected
/// by [`crate::select_blocks`].
///
/// Returns `[s_q][n_blocks]` with `n_blocks = ceil(rows / B_k)`.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement;
/// [`deepinfer_core::Error::Numerical`] on non-finite inputs;
/// [`deepinfer_core::Error::CapacityExceeded`] on size overflow.
pub fn index_scores(
    w: &Msa2Weights,
    cfg: &Msa2Config,
    rope: &Rope,
    state: &IndexKeyState,
    x_hidden: &[f32],
    s_q: usize,
    query_positions: &[u32],
) -> Result<Vec<f32>> {
    let q = index_query_rows(w, cfg, rope, x_hidden, s_q, query_positions)?;
    scores_over_pooled(cfg, state, &q, s_q, query_positions)
}

/// The score stage over pre-projected query rows and the state's
/// pooled window keys — the decode hot path's inner half.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape
/// disagreement; [`deepinfer_core::Error::CapacityExceeded`] on size
/// overflow.
pub fn scores_over_pooled(
    cfg: &Msa2Config,
    state: &IndexKeyState,
    q: &[f32],
    s_q: usize,
    query_positions: &[u32],
) -> Result<Vec<f32>> {
    let (di, hi) = (cfg.index_dim, cfg.index_heads);
    ensure!(
        q.len() == s_q * hi * di,
        DimensionMismatch,
        "q has {} elements, expected s_q*H_I*d_I = {}",
        q.len(),
        s_q * hi * di
    );
    let rows = state.rows();
    let n_blocks = rows.div_ceil(cfg.block_size);
    let mut out = vec![f32::NEG_INFINITY; checked_dim(s_q, n_blocks, "scores length")?];
    let scale = 1.0 / (di as f32).sqrt();
    let pooled = state.pooled();
    // Query-outer walk: each query's score row and the `H_I` query
    // heads stay hot while the pooled keys stream — the per-(query,
    // block) max over (window, head) is exact and order-free, and the
    // (window, head) visit order per (query, block) is unchanged
    // (windows ascending, heads ascending), so the result is
    // bit-identical to the window-outer walk.
    for (i, &p_i) in query_positions.iter().enumerate().take(s_q) {
        let p_i = p_i as usize;
        let q_row = &q[i * hi * di..(i + 1) * hi * di];
        let out_row = &mut out[i * n_blocks..(i + 1) * n_blocks];
        for (wi, win) in state.windows().iter().enumerate() {
            let block = win.start / cfg.block_size;
            debug_assert!(block < n_blocks);
            if win.start > p_i {
                continue; // window entirely after the query
            }
            let kbar = &pooled[wi * di..(wi + 1) * di];
            let o = &mut out_row[block];
            for h in 0..hi {
                let s = deepinfer_core::math::dot(&q_row[h * di..(h + 1) * di], kbar) * scale;
                if s > *o {
                    *o = s;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::{prop, random_vec};
    use deepinfer_core::rng::Philox;

    fn small_cfg() -> Msa2Config {
        // Small geometry for fast property tests: 2 index heads of 8
        // (rotary 4), blocks of 4, windows of 2.
        Msa2Config {
            hidden_size: 12,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            index_heads: 2,
            index_dim: 8,
            index_rotary_dim: 4,
            block_size: 4,
            topk_blocks: 3,
            compress_window: 2,
            lookahead: 2,
            rope_base: 10000.0,
            rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
            sink_blocks: 1,
            local_blocks: 1,
            max_position: 64,
        }
    }

    fn build(cfg: &Msa2Config, seed: u64) -> (Msa2Weights, Rope, Philox) {
        let mut rng = Philox::new(seed, 3);
        let w = Msa2Weights::from_config(cfg, &mut rng);
        let rope = Rope::new(
            cfg.index_rotary_dim,
            cfg.rope_style,
            cfg.rope_base,
            None,
            cfg.max_position,
        )
        .unwrap();
        (w, rope, rng)
    }

    #[test]
    fn pooled_matches_naive_eq4() {
        // The pooled key of every window equals the naive Eq. 4
        // computation over its member rows.
        let cfg = small_cfg();
        let (w, rope, mut rng) = build(&cfg, 0xA11);
        let n = 10usize;
        let x = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let pos: Vec<u32> = (0..n as u32).collect();
        let k = index_key_rows(&w, &cfg, &rope, &x, n, &pos).unwrap();
        let docs = vec![0u64; n];
        let st = IndexKeyState::from_rows(&k, &docs, cfg.index_dim, cfg.compress_window, &w.qhat)
            .unwrap();

        // Naive: windows at [0,2), [2,4), ... (single doc).
        let di = cfg.index_dim;
        for (wi, win) in st.windows().iter().enumerate() {
            let members = &k[win.start * di..(win.start + win.members) * di];
            let inv = 1.0 / (di as f32).sqrt();
            let mut logits = Vec::new();
            for l in 0..win.members {
                logits
                    .push(deepinfer_core::math::dot(&w.qhat, &members[l * di..(l + 1) * di]) * inv);
            }
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom: f32 = logits.iter().map(|l| (l - m).exp()).sum();
            let mut naive = vec![0.0f32; di];
            for l in 0..win.members {
                let wl = (logits[l] - m).exp() / denom;
                for (o, &v) in naive.iter_mut().zip(&members[l * di..(l + 1) * di]) {
                    *o += wl * v;
                }
            }
            assert_eq!(
                &st.pooled()[wi * di..(wi + 1) * di],
                &naive[..],
                "window {wi}"
            );
        }
        // 10 rows / window 2 -> 5 windows.
        assert_eq!(st.windows().len(), 5);
        assert!(st.windows().iter().all(|w| w.members == 2));
    }

    #[test]
    fn windows_never_cross_documents() {
        let cfg = small_cfg();
        let (w, rope, mut rng) = build(&cfg, 0xA12);
        let n = 9usize;
        let x = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let pos: Vec<u32> = (0..n as u32).collect();
        let k = index_key_rows(&w, &cfg, &rope, &x, n, &pos).unwrap();
        // Docs: 3 rows, then 4 rows, then 2 rows.
        let docs: Vec<u64> = [0, 0, 0, 1, 1, 1, 1, 2, 2].to_vec();
        let mut st = IndexKeyState::new(cfg.index_dim, cfg.compress_window, &w.qhat).unwrap();
        for r in 0..n {
            st.append(&k[r * cfg.index_dim..(r + 1) * cfg.index_dim], docs[r])
                .unwrap();
        }
        // Doc 0: windows [0,2), then the row-2 tail (doc ends at 3).
        // Doc 1: fresh windows [3,5), [5,7). Doc 2: windows [7,9).
        let starts: Vec<(usize, usize, u64)> = st
            .windows()
            .iter()
            .map(|w| (w.start, w.members, w.doc))
            .collect();
        assert_eq!(
            starts,
            vec![(0, 2, 0), (2, 1, 0), (3, 2, 1), (5, 2, 1), (7, 2, 2)]
        );
        // Incremental == batch, bit-exact.
        let batch =
            IndexKeyState::from_rows(&k, &docs, cfg.index_dim, cfg.compress_window, &w.qhat)
                .unwrap();
        assert_eq!(st, batch);
    }

    #[test]
    fn truncate_is_exact_rollback() {
        let cfg = small_cfg();
        let (w, rope, mut rng) = build(&cfg, 0xA13);
        let n = 12usize;
        let x = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let pos: Vec<u32> = (0..n as u32).collect();
        let k = index_key_rows(&w, &cfg, &rope, &x, n, &pos).unwrap();
        let docs: Vec<u64> = (0..n).map(|r| (r / 5) as u64).collect();
        let full = IndexKeyState::from_rows(&k, &docs, cfg.index_dim, cfg.compress_window, &w.qhat)
            .unwrap();
        for keep in [0usize, 1, 2, 3, 5, 6, 7, 10, 11, 12] {
            let mut st = full.clone();
            st.truncate(keep);
            let rebuilt = IndexKeyState::from_rows(
                &k[..keep * cfg.index_dim],
                &docs[..keep],
                cfg.index_dim,
                cfg.compress_window,
                &w.qhat,
            )
            .unwrap();
            assert_eq!(st, rebuilt, "rollback to {keep} rows must be exact");
            assert_eq!(st.rows(), keep);
        }
        let mut st = full.clone();
        st.truncate(13);
        assert_eq!(st, full, "truncate beyond rows is a no-op");
    }

    #[test]
    fn scores_match_naive_eq5_and_mask_future_blocks() {
        let cfg = small_cfg();
        let (w, rope, mut rng) = build(&cfg, 0xA14);
        let n = 13usize;
        let xk = random_vec(&mut rng, n * cfg.hidden_size, 1.0);
        let pos: Vec<u32> = (0..n as u32).collect();
        let k = index_key_rows(&w, &cfg, &rope, &xk, n, &pos).unwrap();
        let docs = vec![0u64; n];
        let st = IndexKeyState::from_rows(&k, &docs, cfg.index_dim, cfg.compress_window, &w.qhat)
            .unwrap();

        let s_q = 3usize;
        // Suffix convention: queries are the last s_q tokens.
        let q_pos: Vec<u32> = (n - s_q..n).map(|p| p as u32).collect();
        let xq = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
        let scores = index_scores(&w, &cfg, &rope, &st, &xq, s_q, &q_pos).unwrap();

        let n_blocks = n.div_ceil(cfg.block_size);
        assert_eq!(scores.len(), s_q * n_blocks);
        let (di, hi) = (cfg.index_dim, cfg.index_heads);
        let q = index_query_rows(&w, &cfg, &rope, &xq, s_q, &q_pos).unwrap();
        for i in 0..s_q {
            for b in 0..n_blocks {
                let mut naive = f32::NEG_INFINITY;
                for (wi, win) in st.windows().iter().enumerate() {
                    if win.start / cfg.block_size != b || win.start > q_pos[i] as usize {
                        continue;
                    }
                    let inv = 1.0 / (di as f32).sqrt();
                    for h in 0..hi {
                        let s = deepinfer_core::math::dot(
                            &q[(i * hi + h) * di..(i * hi + h + 1) * di],
                            &st.pooled()[wi * di..(wi + 1) * di],
                        ) * inv;
                        naive = naive.max(s);
                    }
                }
                assert_eq!(scores[i * n_blocks + b], naive, "query {i} block {b}");
            }
        }
        // The first query (position 10) masks the block whose every
        // window starts after it — block 3 (rows 12..) is fully
        // future (query 0's row, column 3).
        let q0_future = scores[3];
        assert_eq!(q0_future, f32::NEG_INFINITY);
    }

    #[test]
    fn property_incremental_scores_are_prefix_stable() {
        // Appending rows one at a time and scoring the same query
        // suffix at every prefix yields exactly the scores of a cold
        // rebuild at that prefix (bit-identical).
        let cfg = small_cfg();
        prop("m4 incremental scores", 0x5A2, 8, |it, rng| {
            let (w, rope, _) = build(&cfg, 0xB00 + it as u64);
            let n = 9usize;
            let xk = random_vec(rng, n * cfg.hidden_size, 1.0);
            let pos: Vec<u32> = (0..n as u32).collect();
            let k = index_key_rows(&w, &cfg, &rope, &xk, n, &pos)?;
            let docs: Vec<u64> = (0..n).map(|r| (r / 4) as u64).collect();
            let mut st = IndexKeyState::new(cfg.index_dim, cfg.compress_window, &w.qhat)?;
            let xq = random_vec(rng, 2 * cfg.hidden_size, 1.0);
            for t in 1..=n {
                st.append(&k[(t - 1) * cfg.index_dim..t * cfg.index_dim], docs[t - 1])?;
                let rebuilt = IndexKeyState::from_rows(
                    &k[..t * cfg.index_dim],
                    &docs[..t],
                    cfg.index_dim,
                    cfg.compress_window,
                    &w.qhat,
                )?;
                assert_eq!(st, rebuilt);
                // Suffix query on the prefix.
                let s_q = 1usize.min(t);
                let q_pos: Vec<u32> = ((t - s_q)..t).map(|p| p as u32).collect();
                let fast = index_scores(
                    &w,
                    &cfg,
                    &rope,
                    &st,
                    &xq[..s_q * cfg.hidden_size],
                    s_q,
                    &q_pos,
                )?;
                let cold = index_scores(
                    &w,
                    &cfg,
                    &rope,
                    &rebuilt,
                    &xq[..s_q * cfg.hidden_size],
                    s_q,
                    &q_pos,
                )?;
                assert_eq!(fast, cold);
            }
            Ok(())
        });
    }
}
