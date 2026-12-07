//! The MSA2 Main Branch: shared-KV MQA attention (§2.1 Eq. 1–2) and the speculative online-softmax kernel (§3.3.1).
//!
//! ## Shared-KV MQA with rotary-free values (Eq. 1)
//!
//! Every token caches ONE shared vector `c_j ∈ R^{d_h}` per layer (the `W^{IK}` projection; `H_kv = 1`). RoPE rotates the first `d_R = 64` rotary dims, and the **value is the rotary-free tail of the SAME tensor** — `k_j = [R_j c_j^R ; c_j^N]`, `v_j = c_j^N ∈ R^{d_h - d_R}` — so keys and values share a single underlying tensor (the §3.1 shared-KV design) and the attention output inherits no absolute positional information (no VO-RoPE cancellation needed: the paper's §2.1 observation that restricting `v_j` to the 192 non-rotary dims avoids the BF16/FP8 rounding errors of inverse rotation).
//!
//! [`SharedKvCache`] stores the rows with the rotary subspace already rotated at append time (the rotation depends only on the row's absolute position), so `row(j)` IS the key and `row(j)[d_R..]` IS the value — one `d_h`-float row per token per layer.
//!
//! ## Block-sparse attention (Eq. 2)
//!
//! The selection `A_i` (from [`crate::select_blocks`]) is shared across all `H_q` query heads; the Main Branch computes exact softmax attention over `S_i = { j : j ≤ p_i, j ∈ ∪_{b∈A_i} B_b }`: `o^{h,i} = softmax_{j∈S_i}(⟨q^{h,i}, k_j⟩ / √d_h) · v_j`, with queries per-head RMSNormed and partially RoPE'd. The reference ([`selected_attention_reference`]) accumulates in position-ascending order — the canonical, bit-deterministic form.
//!
//! ## Speculative online softmax (§3.3.1)
//!
//! Because TopK emits blocks in descending indexer-score order, the blocks visited first almost always contain the true maximum, so the running softmax reference `m` rarely changes after the first block. [`selected_attention_speculative`] exploits this: `m` is established by the first traversed block holding a causal token, and every later block is accumulated in a SINGLE pass `exp(s − m)` — no per-block max reductions, no output rescaling — falling back to the full online-softmax update (rescale by `exp(m_old − m_new)`) only when a logit violates the assumption. The kernel is bit-deterministic (fixed traversal, fixed arithmetic sequence) and within a tight float tolerance of the reference. The paper reports the trick accelerates the MSA2 kernel by ~10% on its GPU stack, where per-block max reductions and output rescales dominate; on this CPU reference the two-pass reference kernel caches its logits — one dot per (row, head) — so the speculative kernel's violation checks and rescale events measure NET-NEGATIVE (0.85-0.93x at 6-11% fallback; `examples/m4_bench.rs`), and the value of the port is the [`SpeculativeStats`] telemetry: the fallback rate the GPU profile chases. Both kernels walk rows head-innermost — every head's own arithmetic sequence is exactly the sequential form (pure ILP, never reassociation), and one `block_rows` fetch serves all `H_q` heads of a query.

use crate::config::Msa2Config;
use crate::weights::Msa2Weights;
use crate::{checked_dim, ensure_finite, project_xwt, NORM_EPS};
use deepinfer_core::norm::rms_mean_square;
use deepinfer_core::rope::Rope;
use deepinfer_core::{ensure, Result};

/// A source of contiguous shared-KV block rows: `block_rows(b)` is a flat f32 slice `[rows][d_h]` covering block `b`'s tokens (the trailing block may be short). Implemented by the in-HBM [`SharedKvCache`] and by MFlashKV's slot cache (§3.3.2 — attention reads only resident slots, after the prefetch completes).
pub trait KvBlockSource {
    /// The flat `[rows][d_h]` rows of block `b`.
    ///
    /// # Errors
    /// Implementation-defined — e.g. MFlashKV's [`crate::mflashkv::MFlashKV`] errors when the block is not resident.
    fn block_rows(&self, block: u32) -> Result<&[f32]>;
}

/// The per-layer shared-KV cache — one `c_j ∈ R^{d_h}` row per token, the rotary subspace rotated in place at append time (the single underlying tensor of Eq. 1: `row(j)` is `k_j`, `row(j)[d_R..]` is `v_j`).
#[derive(Debug, Clone, PartialEq)]
pub struct SharedKvCache {
    /// `[rows][head_dim]` — rotated shared-KV rows.
    rows: Vec<f32>,
    head_dim: usize,
    rotary_dim: usize,
    block_size: usize,
}

impl SharedKvCache {
    /// An empty cache.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on non-positive dims, `rotary_dim > head_dim` or a non-positive `block_size`.
    pub fn new(head_dim: usize, rotary_dim: usize, block_size: usize) -> Result<Self> {
        ensure!(head_dim >= 1, InvalidArgument, "head_dim must be >= 1");
        ensure!(rotary_dim <= head_dim, InvalidArgument, "rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})");
        ensure!(block_size >= 1, InvalidArgument, "block_size must be >= 1");
        Ok(SharedKvCache { rows: Vec::new(), head_dim, rotary_dim, block_size })
    }

    /// Number of cached tokens.
    pub fn rows(&self) -> usize {
        self.rows.len() / self.head_dim
    }

    /// Appends one **projected, unrotated** `c` row ([`project_c_rows`]'s output), rotating the first `rotary_dim` dims in place at `position` before storing.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::DimensionMismatch`] on a row-length disagreement; [`deepinfer_core::Error::Numerical`] on non-finite rows; [`deepinfer_core::Error::OutOfRange`] on a position beyond the rope cache.
    pub fn append_c_row(&mut self, c: &[f32], position: u32, rope: &Rope) -> Result<()> {
        ensure!(
            c.len() == self.head_dim,
            DimensionMismatch,
            "c row has {} elements, expected head_dim = {}",
            c.len(),
            self.head_dim
        );
        ensure_finite(c, "c row")?;
        let start = self.rows.len();
        self.rows.extend_from_slice(c);
        // Rotate the NEW row's rotary subspace in place at `position`
        // (the rotation depends only on the row's absolute position).
        rope.apply_at(std::slice::from_ref(&position), &mut self.rows[start..], self.head_dim, 0)?;
        // The rotary window is exactly the rope dim; HalfSplit/
        // Interleaved both stay inside it.
        debug_assert!(rope.dim <= self.rotary_dim);
        Ok(())
    }

    /// The key row `k_j` (`[head_dim]`; the value is `k_j[rotary_dim..]` — the shared-tensor read, Eq. 1).
    ///
    /// # Panics
    /// Panics on `j >= rows()` — callers hold the row count.
    pub fn row(&self, j: usize) -> &[f32] {
        &self.rows[j * self.head_dim..(j + 1) * self.head_dim]
    }

    /// The value row `v_j = c_j^N` — the rotary-free tail of the key row (Eq. 1).
    pub fn value_row(&self, j: usize) -> &[f32] {
        &self.row(j)[self.rotary_dim..]
    }

    /// The exact rollback primitive: drops rows beyond `rows`.
    pub fn truncate(&mut self, rows: usize) {
        self.rows.truncate(rows * self.head_dim);
    }

    /// The snapshot form (the rotated rows blob).
    pub fn parts(&self) -> &[f32] {
        &self.rows
    }

    /// Rebuilds from the snapshot form.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a length that is not a multiple of `head_dim`.
    pub fn from_parts(rows: Vec<f32>, head_dim: usize, rotary_dim: usize, block_size: usize) -> Result<Self> {
        ensure!(
            rows.len() % head_dim == 0,
            InvalidArgument,
            "rows blob length {} is not a multiple of head_dim {head_dim}",
            rows.len()
        );
        Ok(SharedKvCache { rows, head_dim, rotary_dim, block_size })
    }
}

impl KvBlockSource for SharedKvCache {
    fn block_rows(&self, block: u32) -> Result<&[f32]> {
        let b = block as usize;
        let start = b * self.block_size * self.head_dim;
        ensure!(start < self.rows.len(), InvalidArgument, "block {block} is beyond the cache ({} rows)", self.rows());
        Ok(&self.rows[start..])
    }
}

/// Projects hidden rows into shared `c` rows (Eq. 1's `c_j`, the `W^{IK}` main projection) — `[n][head_dim]`.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::Numerical`] on non-finite inputs; [`deepinfer_core::Error::CapacityExceeded`] on size overflow.
pub fn project_c_rows(w: &Msa2Weights, cfg: &Msa2Config, x_hidden: &[f32], n: usize) -> Result<Vec<f32>> {
    let (hidden, dh) = (cfg.hidden_size, cfg.kv_heads * cfg.head_dim);
    let x_len = checked_dim(n, hidden, "x_hidden length")?;
    ensure!(
        x_hidden.len() == x_len,
        DimensionMismatch,
        "x_hidden has {} elements, expected n*hidden = {x_len}",
        x_hidden.len()
    );
    ensure_finite(x_hidden, "x_hidden")?;
    let w_len = checked_dim(dh, hidden, "wk_shared length")?;
    ensure!(
        w.wk_shared.len() == w_len,
        DimensionMismatch,
        "wk_shared has {} elements, expected kv_heads*head_dim*hidden = {w_len}",
        w.wk_shared.len()
    );
    let mut c = vec![0.0f32; checked_dim(n, dh, "c length")?];
    project_xwt(&mut c, &w.wk_shared, x_hidden, n, hidden, dh);
    Ok(c)
}

/// Projects hidden rows into the per-head RMSNormed, partially RoPE'd Main-Branch query heads (Eq. 2): `q^{h,i}` — projection, per-head RMSNorm over each `d_h` slice, RoPE on the first `rotary_dim` dims of each head at the row's position.
///
/// Returns `[s_q][H_q · d_h]`.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::Numerical`] on non-finite inputs; [`deepinfer_core::Error::OutOfRange`] on a position beyond the rope cache.
pub fn project_main_queries(
    w: &Msa2Weights,
    cfg: &Msa2Config,
    rope: &Rope,
    x_hidden: &[f32],
    s_q: usize,
    positions: &[u32],
) -> Result<Vec<f32>> {
    let (hidden, dh, hq) = (cfg.hidden_size, cfg.head_dim, cfg.q_heads);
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
    let wq_len = checked_dim(hq, dh, "wq rows")?
        .checked_mul(hidden)
        .ok_or_else(|| deepinfer_core::Error::CapacityExceeded("wq size".into()))?;
    ensure!(
        w.wq.len() == wq_len,
        DimensionMismatch,
        "wq has {} elements, expected H_q*d_h*hidden = {wq_len}",
        w.wq.len()
    );
    let mut q = vec![0.0f32; checked_dim(s_q, hq * dh, "q length")?];
    project_xwt(&mut q, &w.wq, x_hidden, s_q, hidden, hq * dh);
    for row in q.chunks_exact_mut(hq * dh) {
        for h in 0..hq {
            let s = &mut row[h * dh..(h + 1) * dh];
            let inv = 1.0 / (rms_mean_square(s) + NORM_EPS).sqrt();
            for v in s.iter_mut() {
                *v *= inv;
            }
        }
    }
    for h in 0..hq {
        rope.apply_at(positions, &mut q, hq * dh, h * dh)?;
    }
    Ok(q)
}

/// Projects the concatenated head outputs back to the hidden size: `[s_q][hidden]` from `[s_q][H_q·(d_h−d_R)]`.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::CapacityExceeded`] on size overflow.
pub fn project_output(w: &Msa2Weights, cfg: &Msa2Config, head_outs: &[f32], s_q: usize) -> Result<Vec<f32>> {
    let vd = hq_vd(cfg);
    let in_len = checked_dim(s_q, vd, "head_outs length")?;
    ensure!(
        head_outs.len() == in_len,
        DimensionMismatch,
        "head_outs has {} elements, expected s_q*H_q*value_dim = {in_len}",
        head_outs.len()
    );
    ensure!(
        w.wo.len() == cfg.hidden_size * vd,
        DimensionMismatch,
        "wo has {} elements, expected hidden*H_q*value_dim = {}",
        w.wo.len(),
        cfg.hidden_size * vd
    );
    let mut out = vec![0.0f32; checked_dim(s_q, cfg.hidden_size, "out length")?];
    project_xwt(&mut out, &w.wo, head_outs, s_q, vd, cfg.hidden_size);
    Ok(out)
}

fn hq_vd(cfg: &Msa2Config) -> usize {
    cfg.q_heads * (cfg.head_dim - cfg.rotary_dim)
}

/// The causal slice table of one query: the distinct selected blocks with a causal row, ascending, with their causal row counts — built once per query and shared by both kernel passes (one `block_rows` fetch per distinct block per query, not one per head per row: the fetch redundancy was `H_q`-fold in the naive form).
#[derive(Debug)]
struct CausalSlices {
    /// `(block, causal_rows)` — ascending block, `causal_rows >= 1`.
    table: Vec<(u32, usize)>,
    /// Total causal candidate rows (the softmax denominator's span).
    total: usize,
}

fn causal_slices(sel: &[i32], p: usize, cfg: &Msa2Config) -> CausalSlices {
    let mut table = Vec::with_capacity(sel.len());
    let mut total = 0usize;
    for &b in sel {
        if b < 0 {
            continue; // -1 padding
        }
        let b = b as usize;
        let start = b * cfg.block_size;
        if start > p {
            continue; // block entirely after the query
        }
        let end = ((b + 1) * cfg.block_size).min(p + 1);
        table.push((b as u32, end - start));
        total += end - start;
    }
    CausalSlices { table, total }
}

/// The Main-Branch attention over one selection set — the CANONICAL two-pass softmax (max over all of `S_i`, then the weighted sum in position-ascending order): the bit-deterministic golden.
///
/// Implementation form (bit-exact to the naive per-head two-pass — every head's own arithmetic sequence is unchanged; reordering across heads is pure ILP, never reassociation): one causal slice table per query (a single `block_rows` fetch per distinct block per query, shared across all `H_q` heads), pass 1 walks the rows head-innermost gathering per-head logits and maxes, pass 2 walks the same rows head-innermost accumulating each head's output in row-ascending order with the logits cached from pass 1 (the two passes' dots are identical, so caching them halves the dot work).
///
/// `q` is [`project_main_queries`]'s `[s_q][H_q·d_h]`; `selection` is the per-query [`BlockSelection::blocks`]; `positions` are the queries' absolute positions. Returns `[s_q][H_q·(d_h−d_R)]` (the concatenated head outputs, pre-[`project_output`]).
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape disagreement; [`deepinfer_core::Error::Numerical`] on an empty causal set; [`deepinfer_core::Error::CapacityExceeded`] on size overflow.
pub fn selected_attention_reference(
    cfg: &Msa2Config,
    q: &[f32],
    source: &dyn KvBlockSource,
    selection: &[Vec<i32>],
    positions: &[u32],
) -> Result<Vec<f32>> {
    let (dh, hq, vd, rd) = (cfg.head_dim, cfg.q_heads, cfg.head_dim - cfg.rotary_dim, cfg.rotary_dim);
    let s_q = positions.len();
    ensure!(
        selection.len() == s_q,
        DimensionMismatch,
        "selection has {} entries, expected s_q = {s_q}",
        selection.len()
    );
    ensure!(
        q.len() == s_q * hq * dh,
        DimensionMismatch,
        "q has {} elements, expected s_q*H_q*d_h = {}",
        q.len(),
        s_q * hq * dh
    );
    let mut out = vec![0.0f32; checked_dim(s_q, hq * vd, "out length")?];
    let scale = 1.0 / (dh as f32).sqrt();
    // Per-call scratch, reused across queries: the per-head maxes,
    // denominators, and the logits cache (grown to the largest causal
    // span, `[H_q][span]`).
    let mut m = vec![f32::NEG_INFINITY; hq];
    let mut acc_p = vec![0.0f32; hq];
    let mut logits: Vec<f32> = Vec::new();
    for i in 0..s_q {
        let p = positions[i] as usize;
        let slices = causal_slices(&selection[i], p, cfg);
        ensure!(
            slices.total > 0,
            Numerical,
            "query {i}: the causal selected set S_i is empty (no sink/local block covers the query)"
        );
        if logits.len() < hq * slices.total {
            logits.resize(hq * slices.total, 0.0);
        }
        let (span, q_row) = (slices.total, &q[i * hq * dh..(i + 1) * hq * dh]);
        m.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        acc_p.iter_mut().for_each(|v| *v = 0.0);
        // Pass 1: gather the logits (position-ascending) and the
        // per-head maxes — head-innermost (independent dot chains).
        let mut idx = 0usize;
        for &(b, n) in slices.table.iter() {
            let rows = source.block_rows(b).expect("resident block");
            for r in 0..n {
                let row = &rows[r * dh..(r + 1) * dh];
                for h in 0..hq {
                    let s = deepinfer_core::math::dot(&q_row[h * dh..(h + 1) * dh], row) * scale;
                    logits[h * span + idx] = s;
                    if s > m[h] {
                        m[h] = s;
                    }
                }
                idx += 1;
            }
        }
        // Pass 2: exp/accumulate in the same position-ascending
        // order, each head's own sequence exactly the sequential
        // form (`acc_p[h] += p` and `o[d] += p·v` row-ascending).
        let out_row = &mut out[i * hq * vd..(i + 1) * hq * vd];
        idx = 0;
        for &(b, n) in slices.table.iter() {
            let rows = source.block_rows(b).expect("resident block");
            for r in 0..n {
                let row = &rows[r * dh..(r + 1) * dh];
                let row_v = &row[rd..];
                for h in 0..hq {
                    let p_w = (logits[h * span + idx] - m[h]).exp();
                    acc_p[h] += p_w;
                    let o = &mut out_row[h * vd..(h + 1) * vd];
                    for (o, &v) in o.iter_mut().zip(row_v.iter()) {
                        *o += p_w * v;
                    }
                }
                idx += 1;
            }
        }
        for h in 0..hq {
            let d = acc_p[h];
            for o in out_row[h * vd..(h + 1) * vd].iter_mut() {
                *o /= d;
            }
        }
    }
    Ok(out)
}

/// The per-head normalized attention **probabilities** over the causal selected set — the exact two-pass form of [`selected_attention_reference`] with `p_{h,j} = exp(s_{h,j} − m_h) / Σ_u exp(s_{h,u} − m_h)`, position-ascending.
///
/// This is the Main-Branch teacher source of the Index-Branch KL objective (§3.2.2 Eq. 9: the group-averaged teacher `p_h`,j` distills into the student — see [`crate::kl`]): the §4.2.3 fused KL kernel likewise "reconstructs teacher probabilities from the saved normalization statistics". The same causal walk as the reference kernel (one `block_rows` fetch per distinct block, head-innermost dots, each head's own max/accumulate sequence), returning `[s_q]` flat slices of `[H_q · span_i]` (head-major, position-ascending — the span differs per query).
///
/// # Errors
/// See [`selected_attention_reference`] (the shared validation set); [`deepinfer_core::Error::Numerical`] on an empty causal set.
pub fn selected_attention_probs(
    cfg: &Msa2Config,
    q: &[f32],
    source: &dyn KvBlockSource,
    selection: &[Vec<i32>],
    positions: &[u32],
) -> Result<Vec<Vec<f32>>> {
    let (dh, hq) = (cfg.head_dim, cfg.q_heads);
    let s_q = positions.len();
    ensure!(
        selection.len() == s_q,
        DimensionMismatch,
        "selection has {} entries, expected s_q = {s_q}",
        selection.len()
    );
    ensure!(
        q.len() == s_q * hq * dh,
        DimensionMismatch,
        "q has {} elements, expected s_q*H_q*d_h = {}",
        q.len(),
        s_q * hq * dh
    );
    let scale = 1.0 / (dh as f32).sqrt();
    let mut m = vec![f32::NEG_INFINITY; hq];
    let mut acc_p = vec![0.0f32; hq];
    let mut logits: Vec<f32> = Vec::new();
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(s_q);
    for i in 0..s_q {
        let p = positions[i] as usize;
        let slices = causal_slices(&selection[i], p, cfg);
        ensure!(
            slices.total > 0,
            Numerical,
            "query {i}: the causal selected set S_i is empty (no sink/local block covers the query)"
        );
        let (span, q_row) = (slices.total, &q[i * hq * dh..(i + 1) * hq * dh]);
        if logits.len() < hq * span {
            logits.resize(hq * span, 0.0);
        }
        m.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        acc_p.iter_mut().for_each(|v| *v = 0.0);
        // Pass 1: the logits (position-ascending) and per-head maxes.
        let mut idx = 0usize;
        for &(b, n) in slices.table.iter() {
            let rows = source.block_rows(b).expect("resident block");
            for r in 0..n {
                let row = &rows[r * dh..(r + 1) * dh];
                for h in 0..hq {
                    let s = deepinfer_core::math::dot(&q_row[h * dh..(h + 1) * dh], row) * scale;
                    logits[h * span + idx] = s;
                    if s > m[h] {
                        m[h] = s;
                    }
                }
                idx += 1;
            }
        }
        // Pass 2: p = exp(s − m) / acc in the same position-ascending
        // order (the exact reference arithmetic; the reference output
        // kernel divides by acc once at the end — the probabilities
        // share that single division). The logits are cached from
        // pass 1, so no row fetches here.
        let mut probs = vec![0.0f32; hq * span];
        for idx in 0..span {
            for h in 0..hq {
                let p_w = (logits[h * span + idx] - m[h]).exp();
                acc_p[h] += p_w;
                probs[h * span + idx] = p_w;
            }
        }
        for h in 0..hq {
            let d = acc_p[h];
            for p in probs[h * span..(h + 1) * span].iter_mut() {
                *p /= d;
            }
        }
        out.push(probs);
    }
    Ok(out)
}

/// Telemetry of the speculative kernel: how often the "the first block holds the running max" assumption held.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Blocks traversed after the reference was established.
    pub blocks_traversed: u64,
    /// Blocks that violated the assumption (triggered the fallback).
    pub fallback_blocks: u64,
    /// Individual rescale events (a block may rescale more than once).
    pub rescales: u64,
}

impl SpeculativeStats {
    /// The fraction of traversed blocks that fell back to the full online-softmax update.
    pub fn fallback_rate(&self) -> f64 {
        if self.blocks_traversed == 0 {
            0.0
        } else {
            self.fallback_blocks as f64 / self.blocks_traversed as f64
        }
    }
}

/// The Main-Branch attention with the **speculative online softmax** (§3.3.1): blocks are traversed in the selection's descending-score order ([`BlockSelection::order_desc`]); the softmax reference `m` is established by the first traversed block holding a causal token, and every later block accumulates `exp(s − m)` in a single pass — no per-block max reductions, no rescaling — falling back to the full online-softmax update (rescale by `exp(m − m_new)`) only when a logit exceeds `m`.
///
/// Implementation form (bit-exact to the per-head loop version — every head's own arithmetic sequence and the [`SpeculativeStats`] counters are unchanged; the head-innermost row walk is pure ILP): per-head softmax state (`m[h]`, `acc_p[h]`) in L1 arrays, one `block_rows` fetch per block per query shared across all heads, and the establishing block's logits cached (`[rows][H_q]`) so its max pass and accumulate pass do not recompute the dots.
///
/// Bit-deterministic (fixed traversal, fixed arithmetic sequence); within a tight float tolerance of [`selected_attention_reference`] (see the module docs).
///
/// # Errors
/// See [`selected_attention_reference`] (the shared validation set).
pub fn selected_attention_speculative(
    cfg: &Msa2Config,
    q: &[f32],
    source: &dyn KvBlockSource,
    selection: &[Vec<i32>],
    order_desc: &[Vec<i32>],
    positions: &[u32],
    stats: &mut SpeculativeStats,
) -> Result<Vec<f32>> {
    let (dh, hq, vd, rd, bsz) =
        (cfg.head_dim, cfg.q_heads, cfg.head_dim - cfg.rotary_dim, cfg.rotary_dim, cfg.block_size);
    let s_q = positions.len();
    ensure!(
        selection.len() == s_q,
        DimensionMismatch,
        "selection has {} entries, expected s_q = {s_q}",
        selection.len()
    );
    ensure!(
        order_desc.len() == s_q,
        DimensionMismatch,
        "order_desc has {} entries, expected s_q = {s_q}",
        order_desc.len()
    );
    ensure!(
        q.len() == s_q * hq * dh,
        DimensionMismatch,
        "q has {} elements, expected s_q*H_q*d_h = {}",
        q.len(),
        s_q * hq * dh
    );
    let mut out = vec![0.0f32; checked_dim(s_q, hq * vd, "out length")?];
    let scale = 1.0 / (dh as f32).sqrt();
    // Per-call scratch, reused across queries: per-head softmax
    // state, the per-block fallback flags, and the establishing
    // block's cached logits `[block rows][H_q]`.
    let mut m = vec![f32::NEG_INFINITY; hq];
    let mut acc_p = vec![0.0f32; hq];
    let mut fell_back = vec![false; hq];
    let mut est_logits: Vec<f32> = vec![0.0; checked_dim(bsz, hq, "establish logits")?];
    for i in 0..s_q {
        let p = positions[i] as usize;
        let q_row = &q[i * hq * dh..(i + 1) * hq * dh];
        let out_row = &mut out[i * hq * vd..(i + 1) * hq * vd];
        out_row.iter_mut().for_each(|v| *v = 0.0);
        m.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        acc_p.iter_mut().for_each(|v| *v = 0.0);
        let mut established = false;
        for &b in &order_desc[i] {
            if b < 0 {
                continue;
            }
            let b = b as usize;
            let start = b * bsz;
            if start > p {
                continue; // entirely after the query
            }
            let end = ((b + 1) * bsz).min(p + 1);
            let n = end - start;
            let rows = source.block_rows(b as u32)?;
            let rows = &rows[..n * dh];
            if !established {
                // Establishing block: one max reduction per head, then
                // accumulate — the logits are cached so the two
                // passes share the dots. Head-innermost (ILP); each
                // head's own max is order-free exact.
                for r in 0..n {
                    let row = &rows[r * dh..(r + 1) * dh];
                    for h in 0..hq {
                        let s = deepinfer_core::math::dot(&q_row[h * dh..(h + 1) * dh], row) * scale;
                        est_logits[r * hq + h] = s;
                        if s > m[h] {
                            m[h] = s;
                        }
                    }
                }
                for r in 0..n {
                    let row = &rows[r * dh..(r + 1) * dh];
                    let row_v = &row[rd..];
                    for h in 0..hq {
                        let p_w = (est_logits[r * hq + h] - m[h]).exp();
                        acc_p[h] += p_w;
                        let o = &mut out_row[h * vd..(h + 1) * vd];
                        for (o, &v) in o.iter_mut().zip(row_v.iter()) {
                            *o += p_w * v;
                        }
                    }
                }
                established = true;
                continue;
            }
            // Speculative block: single pass per head, lazy violation
            // check — head-innermost (ILP), each head's own update
            // sequence exactly the sequential form.
            fell_back.iter_mut().for_each(|v| *v = false);
            for r in 0..n {
                let row = &rows[r * dh..(r + 1) * dh];
                let row_v = &row[rd..];
                for h in 0..hq {
                    let s = deepinfer_core::math::dot(&q_row[h * dh..(h + 1) * dh], row) * scale;
                    if s > m[h] {
                        // Fallback: the full online-softmax update.
                        let rescale = (m[h] - s).exp();
                        acc_p[h] *= rescale;
                        let o = &mut out_row[h * vd..(h + 1) * vd];
                        for o in o.iter_mut() {
                            *o *= rescale;
                        }
                        m[h] = s;
                        stats.rescales += 1;
                        fell_back[h] = true;
                    }
                    let p_w = (s - m[h]).exp();
                    acc_p[h] += p_w;
                    let o = &mut out_row[h * vd..(h + 1) * vd];
                    for (o, &v) in o.iter_mut().zip(row_v.iter()) {
                        *o += p_w * v;
                    }
                }
            }
            stats.blocks_traversed += hq as u64;
            stats.fallback_blocks += fell_back.iter().filter(|&&f| f).count() as u64;
        }
        ensure!(
            established && acc_p.iter().all(|&a| a > 0.0),
            Numerical,
            "query {i}: the causal selected set S_i is empty (no sink/local block covers the query)"
        );
        for h in 0..hq {
            let d = acc_p[h];
            for o in out_row[h * vd..(h + 1) * vd].iter_mut() {
                *o /= d;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::IndexKeyState;
    use crate::select::select_blocks;
    use deepinfer_core::prop::{assert_close_slice, prop, random_vec};
    use deepinfer_core::rng::Philox;

    fn small_cfg() -> Msa2Config {
        Msa2Config {
            hidden_size: 12,
            q_heads: 3,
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
            hbm_layers: 2,
            rope_base: 10000.0,
            rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
            sink_blocks: 1,
            local_blocks: 1,
            max_position: 128,
        }
    }

    #[test]
    fn shared_kv_row_is_key_and_value_tail() {
        // Eq. 1: row(j) = [R_j c^R; c^N]; value_row(j) = row(j)[d_R..]
        // — the SAME tensor, no inverse rotation anywhere.
        let cfg = small_cfg();
        let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, 64).unwrap();
        let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
        let c = vec![1.0f32; cfg.head_dim];
        cache.append_c_row(&c, 5, &rope).unwrap();
        // The value tail is unrotated (all ones stay ones: a rotation
        // of ones would not stay ones).
        assert_eq!(cache.value_row(0), vec![1.0f32; cfg.value_dim()]);
        // The rotary head did rotate: a constant row's first dims mix.
        let k = cache.row(0);
        assert!(k[..cfg.rotary_dim].iter().any(|&v| v != 1.0));
        // ...and the tail is the shared slice of the key row.
        assert_eq!(&k[cfg.rotary_dim..], cache.value_row(0));
    }

    #[test]
    fn reference_matches_naive_dense_and_sparse_covers_dense() {
        let cfg = small_cfg();
        let mut rng = Philox::new(0xA77, 3);
        let w = Msa2Weights::from_config(&cfg, &mut rng);
        let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
        let s_q = 2usize;
        let s_kv = 9usize;
        let xq = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
        let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
        let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
        let k_pos: Vec<u32> = (0..s_kv as u32).collect();

        let q = project_main_queries(&w, &cfg, &rope, &xq, s_q, &q_pos).unwrap();
        let c = project_c_rows(&w, &cfg, &xk, s_kv).unwrap();
        let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
        for j in 0..s_kv {
            cache.append_c_row(&c[j * cfg.head_dim..(j + 1) * cfg.head_dim], k_pos[j], &rope).unwrap();
        }

        // Short context: every block is selected (k_total = 3 blocks
        // cover 12 >= 9 rows).
        let scores = vec![0.0f32; s_q * 3];
        let sel = select_blocks(&scores, s_q, 3, &cfg, &q_pos).unwrap();
        let selection: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
        let got = selected_attention_reference(&cfg, &q, &cache, &selection, &q_pos).unwrap();

        // Naive dense attention with a causal mask, per (i, h).
        let (dh, hq, vd, rd) = (cfg.head_dim, cfg.q_heads, cfg.value_dim(), cfg.rotary_dim);
        let scale = 1.0 / (dh as f32).sqrt();
        let mut naive = vec![0.0f32; s_q * hq * vd];
        for i in 0..s_q {
            let p = q_pos[i] as usize;
            for h in 0..hq {
                let qh = &q[(i * hq + h) * dh..(i * hq + h + 1) * dh];
                // Logits over j in 0..=p.
                let logits: Vec<f32> = (0..=p).map(|j| deepinfer_core::math::dot(qh, cache.row(j)) * scale).collect();
                let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut acc_p = 0.0f32;
                let o = &mut naive[(i * hq + h) * vd..(i * hq + h + 1) * vd];
                for (j, &l) in logits.iter().enumerate() {
                    let pj = (l - m).exp();
                    acc_p += pj;
                    let v = cache.value_row(j);
                    for (o, &x) in o.iter_mut().zip(v.iter()) {
                        *o += pj * x;
                    }
                }
                for o in o.iter_mut() {
                    *o /= acc_p;
                }
                let _ = rd;
            }
        }
        assert_eq!(got, naive, "sparse-covers-dense must be bit-exact");
    }

    #[test]
    fn speculative_matches_reference_and_reports_fallbacks() {
        let cfg = small_cfg();
        let mut rng = Philox::new(0xA78, 3);
        let w = Msa2Weights::from_config(&cfg, &mut rng);
        let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position).unwrap();
        let s_q = 3usize;
        let s_kv = 40usize; // 10 blocks; k=3 selected of 10
        let xq = random_vec(&mut rng, s_q * cfg.hidden_size, 1.0);
        let xk = random_vec(&mut rng, s_kv * cfg.hidden_size, 1.0);
        let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
        let k_pos: Vec<u32> = (0..s_kv as u32).collect();

        let q = project_main_queries(&w, &cfg, &rope, &xq, s_q, &q_pos).unwrap();
        let c = project_c_rows(&w, &cfg, &xk, s_kv).unwrap();
        let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size).unwrap();
        for j in 0..s_kv {
            cache.append_c_row(&c[j * cfg.head_dim..(j + 1) * cfg.head_dim], k_pos[j], &rope).unwrap();
        }

        // Real indexer scores -> real descending order.
        let ik = crate::indexer::index_key_rows(&w, &cfg, &rope, &xk, s_kv, &k_pos).unwrap();
        let docs = vec![0u64; s_kv];
        let st = IndexKeyState::from_rows(&ik, &docs, cfg.index_dim, cfg.compress_window, &w.qhat).unwrap();
        let scores = crate::indexer::index_scores(&w, &cfg, &rope, &st, &xq, s_q, &q_pos).unwrap();
        let n_blocks = s_kv.div_ceil(cfg.block_size);
        let sel = select_blocks(&scores, s_q, n_blocks, &cfg, &q_pos).unwrap();
        let selection: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
        let order: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();

        let reference = selected_attention_reference(&cfg, &q, &cache, &selection, &q_pos).unwrap();
        let mut stats = SpeculativeStats::default();
        let spec = selected_attention_speculative(&cfg, &q, &cache, &selection, &order, &q_pos, &mut stats).unwrap();
        // The same set, a different (per-block) summation order:
        // tight tolerance, not bit-exact.
        assert_close_slice(&reference, &spec, 2e-5, "speculative vs reference");
        // Bit-deterministic across calls.
        let mut stats2 = SpeculativeStats::default();
        let spec2 = selected_attention_speculative(&cfg, &q, &cache, &selection, &order, &q_pos, &mut stats2).unwrap();
        assert_eq!(spec, spec2);
        assert_eq!(stats, stats2);
        // The traversal is real: more than one block per query.
        assert!(stats.blocks_traversed >= (s_q as u64) * 2);
    }

    #[test]
    fn speculative_fallback_triggers_when_max_is_late() {
        // Hand-built cache where the highest-logit token lives in a
        // LATE block of the traversal order: the fallback must fire.
        let cfg = small_cfg();
        let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, 64).unwrap();
        let (dh, hq) = (cfg.head_dim, cfg.q_heads);
        let mut cache = SharedKvCache::new(dh, cfg.rotary_dim, cfg.block_size).unwrap();
        // q = e_0-ish aligned with every key; keys grow with
        // position so the max logit is the LAST visited block.
        let q = vec![1.0f32 / (dh as f32).sqrt(); hq * dh];
        for j in 0..3 * cfg.block_size {
            let mut row = vec![0.0f32; dh];
            row[0] = (j as f32) * 0.5 + 0.25;
            // Keep the value tail non-zero.
            for v in row[cfg.rotary_dim..].iter_mut() {
                *v = 0.1;
            }
            cache.append_c_row(&row, j as u32, &rope).unwrap();
        }
        // Traversal: sink (block 0) first, then blocks 2, 1 (manual
        // descending order where block 2 holds the max).
        let selection = vec![vec![0, 1, 2]];
        let order = vec![vec![0, 2, 1]];
        let mut stats = SpeculativeStats::default();
        let _ = selected_attention_speculative(
            &cfg,
            &q,
            &cache,
            &selection,
            &order,
            &[3 * cfg.block_size as u32 - 1],
            &mut stats,
        )
        .unwrap();
        assert!(stats.fallback_blocks > 0, "late max must trigger fallback: {stats:?}");
        assert!(stats.rescales > 0);
    }

    #[test]
    fn property_reference_equals_manual_two_pass() {
        let cfg = small_cfg();
        prop("m4 reference two-pass", 0x9A7, 12, |it, rng| {
            let mut rng2 = Philox::new(it as u64 * 7 + 1, 11);
            let w = Msa2Weights::from_config(&cfg, &mut rng2);
            let rope = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position)?;
            let s_q = 1usize + (it as usize) % 3;
            let s_kv = 8usize + (it as usize) % 20;
            let xq = random_vec(rng, s_q * cfg.hidden_size, 1.0);
            let xk = random_vec(rng, s_kv * cfg.hidden_size, 1.0);
            let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
            let k_pos: Vec<u32> = (0..s_kv as u32).collect();
            let q = project_main_queries(&w, &cfg, &rope, &xq, s_q, &q_pos)?;
            let c = project_c_rows(&w, &cfg, &xk, s_kv)?;
            let mut cache = SharedKvCache::new(cfg.head_dim, cfg.rotary_dim, cfg.block_size)?;
            for j in 0..s_kv {
                cache.append_c_row(&c[j * cfg.head_dim..(j + 1) * cfg.head_dim], k_pos[j], &rope)?;
            }
            let ik = crate::indexer::index_key_rows(&w, &cfg, &rope, &xk, s_kv, &k_pos)?;
            let st = IndexKeyState::from_rows(&ik, &vec![0u64; s_kv], cfg.index_dim, cfg.compress_window, &w.qhat)?;
            let scores = crate::indexer::index_scores(&w, &cfg, &rope, &st, &xq, s_q, &q_pos)?;
            let n_blocks = s_kv.div_ceil(cfg.block_size);
            let sel = select_blocks(&scores, s_q, n_blocks, &cfg, &q_pos)?;
            let selection: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
            let order: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();
            let reference = selected_attention_reference(&cfg, &q, &cache, &selection, &q_pos)?;
            let mut stats = SpeculativeStats::default();
            let spec = selected_attention_speculative(&cfg, &q, &cache, &selection, &order, &q_pos, &mut stats)?;
            assert_close_slice(&reference, &spec, 5e-5, "spec vs reference");
            // The full pipeline is composable: output projection
            // shapes.
            let hidden_out = project_output(&w, &cfg, &reference, s_q)?;
            assert_eq!(hidden_out.len(), s_q * cfg.hidden_size);
            Ok(())
        });
    }
}
