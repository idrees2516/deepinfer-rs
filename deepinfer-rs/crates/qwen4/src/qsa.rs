//! QSA — the `full_attention` layers: the lightning indexer with k-pooled
//! keys (blocks of `compress_ratio = 4` cells), top-pool selection with the
//! always-kept tail, and dense GQA over the selected cells.
//!
//! Selection contract (read out of `llama-memory-hybrid-idx` + the graph):
//! pool `p` covers cells `[4p, 4p+4)` of the sequence in position order, its
//! pooled key = mean of the four **raw** indexer keys, RMS-normed
//! (`indexer.k_norm`) and rotated to the pool's **first** member position;
//! a pool is visible to rank `r` iff its last member rank `4p+3 <= r`; the
//! tail is the token's own incomplete group (`(r+1) % 4` cells, including
//! the token's own cell). Attention runs over the union of the top
//! `min(visible, budget/kpool)` pools' cells and the tail cells, with
//! `1/sqrt(256)` scaling and the per-head sigmoid output gate carved out
//! of the split `attn_q` projection.

use deepinfer_core::{ensure, Result};

use crate::config::Qwen4Config;
use crate::rope::{rmsnorm_into, ImRope};
use crate::tier::{gemm_nt_par, Region, WeightTier};

/// One QSA layer's weights.
#[derive(Debug, Clone)]
pub struct QsaWeights {
    /// `[n_embd, 2 * n_head * head_dim]` — per head `[q(256) | gate(256)]`
    /// interleaved (the Qwen3Next single-projection form).
    pub wq: Region,
    /// `[n_embd, n_kv_head * head_dim]`.
    pub wk: Region,
    /// `[n_embd, n_kv_head * head_dim]`.
    pub wv: Region,
    /// `[n_head * head_dim, n_embd]`.
    pub wo: Region,
    /// `[head_dim]` — the q RMSNorm weight.
    pub q_norm: Vec<f32>,
    /// `[head_dim]` — the k RMSNorm weight.
    pub k_norm: Vec<f32>,
    /// `[n_embd, idx_heads * idx_dim]`.
    pub idx_q: Region,
    /// `[n_embd, idx_dim]`.
    pub idx_k: Region,
    /// `[idx_dim]` — the indexer q RMSNorm weight (folded `1+w`).
    pub idx_q_norm: Vec<f32>,
    /// `[idx_dim]` — the indexer k RMSNorm weight (folded `1+w`).
    pub idx_k_norm: Vec<f32>,
}

/// The per-layer QSA cache (attention KV + both indexer key halves).
#[derive(Debug, Clone)]
pub struct QsaCache {
    /// `[cap][n_kv_head * head_dim]` — rotated, normed keys.
    pub k: Vec<f32>,
    /// `[cap][n_kv_head * head_dim]` — values.
    pub v: Vec<f32>,
    /// `[cap][idx_dim]` — raw indexer keys (never normed or rotated).
    pub idx_raw: Vec<f32>,
    /// `[cap][idx_dim]` — pooled keys, stored on each pool's rep (last) cell.
    pub idx_pooled: Vec<f32>,
}

impl QsaCache {
    /// Allocates for `cap` cells.
    #[must_use]
    pub fn new(cfg: &Qwen4Config, cap: usize) -> QsaCache {
        let kv = cfg.n_kv_head * cfg.head_dim;
        QsaCache {
            k: vec![0.0; cap * kv],
            v: vec![0.0; cap * kv],
            idx_raw: vec![0.0; cap * cfg.idx_dim],
            idx_pooled: vec![0.0; cap * cfg.idx_dim],
        }
    }
}

/// Reusable scratch for one QSA layer's chunk forward.
#[derive(Debug, Default)]
pub struct QsaScratch {
    q_full: Vec<f32>,
    k_full: Vec<f32>,
    v_full: Vec<f32>,
    idx_q_full: Vec<f32>,
    idx_k_full: Vec<f32>,
    hbuf: Vec<f32>,
    pool_buf: Vec<f32>,
    scores: Vec<f32>,
    order: Vec<usize>,
    keep: Vec<bool>,
    attn: Vec<f32>,
    probs: Vec<f32>,
    dequant: Vec<f32>,
}

/// Forward one chunk of `T` tokens (token-major `x [T * n_embd]`), starting
/// at absolute position `pos_start`; `out [T * n_embd]` receives the block
/// outputs. `T == 1` runs the decode fast path (GEMV projections).
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier errors; capacity errors on
/// cache overflow.
pub fn forward_chunk(
    tier: &WeightTier,
    w: &QsaWeights,
    cfg: &Qwen4Config,
    cache: &mut QsaCache,
    rope: &ImRope,
    s: &mut QsaScratch,
    x: &[f32],
    pos_start: usize,
    out: &mut [f32],
) -> Result<()> {
    let d = cfg.n_embd;
    let t_count = x.len() / d;
    ensure!(x.len() == t_count * d, DimensionMismatch, "qsa x not a multiple of n_embd");
    ensure!(out.len() == t_count * d, DimensionMismatch, "qsa out {} for {} tokens", out.len(), t_count);
    let end = pos_start + t_count;
    let cap = cache.k.len() / (cfg.n_kv_head * cfg.head_dim);
    ensure!(end <= cap, CapacityExceeded, "qsa positions [{pos_start}, {end}) exceed the context cache {cap}");

    // Phase A — the projections, batched over the chunk.
    let q_out = cfg.n_head * cfg.head_dim * 2;
    let kvw = cfg.n_kv_head * cfg.head_dim;
    let iw = cfg.idx_heads * cfg.idx_dim;
    s.q_full.resize(t_count * q_out, 0.0);
    project(tier, &w.wq, x, t_count, &mut s.q_full, &mut s.dequant)?;
    s.k_full.resize(t_count * kvw, 0.0);
    project(tier, &w.wk, x, t_count, &mut s.k_full, &mut s.dequant)?;
    s.v_full.resize(t_count * kvw, 0.0);
    project(tier, &w.wv, x, t_count, &mut s.v_full, &mut s.dequant)?;
    s.idx_q_full.resize(t_count * iw, 0.0);
    project(tier, &w.idx_q, x, t_count, &mut s.idx_q_full, &mut s.dequant)?;
    s.idx_k_full.resize(t_count * cfg.idx_dim, 0.0);
    project(tier, &w.idx_k, x, t_count, &mut s.idx_k_full, &mut s.dequant)?;

    // Phase B — per-token norms + rope and cache stores.
    let hd = cfg.head_dim;
    let idx_d = cfg.idx_dim;
    let eps = cfg.rms_eps;
    for t in 0..t_count {
        let pos = pos_start + t;
        // q (first half of each head's 512-wide block) — norm + rope.
        for h in 0..cfg.n_head {
            let base = t * q_out + h * hd * 2;
            s.hbuf.resize(hd, 0.0);
            rmsnorm_into(&s.q_full[base..base + hd], &w.q_norm, eps, &mut s.hbuf);
            s.q_full[base..base + hd].copy_from_slice(&s.hbuf);
            rope.rotate(&mut s.q_full[base..base + hd], pos as u64);
        }
        // k per kv head.
        for j in 0..cfg.n_kv_head {
            let base = t * kvw + j * hd;
            s.hbuf.resize(hd, 0.0);
            rmsnorm_into(&s.k_full[base..base + hd], &w.k_norm, eps, &mut s.hbuf);
            s.k_full[base..base + hd].copy_from_slice(&s.hbuf);
            rope.rotate(&mut s.k_full[base..base + hd], pos as u64);
        }
        cache.k[pos * kvw..(pos + 1) * kvw].copy_from_slice(&s.k_full[t * kvw..(t + 1) * kvw]);
        cache.v[pos * kvw..(pos + 1) * kvw].copy_from_slice(&s.v_full[t * kvw..(t + 1) * kvw]);
        // The raw indexer key: no norm, no rope.
        cache.idx_raw[pos * idx_d..(pos + 1) * idx_d].copy_from_slice(&s.idx_k_full[t * idx_d..(t + 1) * idx_d]);
        // The indexer query: per-head norm + rope.
        for h in 0..cfg.idx_heads {
            let base = t * iw + h * idx_d;
            s.hbuf.resize(idx_d, 0.0);
            rmsnorm_into(&s.idx_q_full[base..base + idx_d], &w.idx_q_norm, eps, &mut s.hbuf);
            s.idx_q_full[base..base + idx_d].copy_from_slice(&s.hbuf);
            rope.rotate(&mut s.idx_q_full[base..base + idx_d], pos as u64);
        }
    }

    // Phase C — pools completed inside this chunk: mean of the raw keys,
    // norm, rotate to the pool's first member position, store at the rep.
    let kpool = cfg.kpool;
    let first_new_pool = pos_start / kpool; // pools whose rep < pos_start are done
    let last_pool_end = end / kpool; // pools fully below `end`
    for p in first_new_pool..last_pool_end {
        let rep = p * kpool + kpool - 1;
        s.pool_buf.resize(idx_d, 0.0);
        for m in 0..kpool {
            let cell = p * kpool + m;
            for (a, b) in s.pool_buf.iter_mut().zip(cache.idx_raw[cell * idx_d..(cell + 1) * idx_d].iter()) {
                *a += b;
            }
        }
        let inv = 1.0f32 / kpool as f32;
        for v in &mut s.pool_buf {
            *v *= inv;
        }
        s.hbuf.resize(idx_d, 0.0);
        rmsnorm_into(&s.pool_buf, &w.idx_k_norm, eps, &mut s.hbuf);
        let first_pos = (p * kpool) as u64;
        rope.rotate(&mut s.hbuf, first_pos);
        cache.idx_pooled[rep * idx_d..(rep + 1) * idx_d].copy_from_slice(&s.hbuf);
    }

    // Phase D — per-token selection + attention.
    let kq_scale = 1.0f32 / (hd as f32).sqrt();
    let idx_scale = 1.0f32 / (idx_d as f32).sqrt();
    let n_top_pool = cfg.n_top_pool();
    let kv_group = cfg.n_head / cfg.n_kv_head;
    s.attn.clear();
    s.attn.reserve(t_count * cfg.n_head * hd);
    for t in 0..t_count {
        let r = pos_start + t;
        let n_vis = (r + 1) / kpool;
        let n_top = n_vis.min(n_top_pool);
        // Scores over the visible pools: Σ_h relu(q_h · k_p) · 1/sqrt(128).
        s.scores.clear();
        s.scores.resize(n_vis, 0.0);
        for p in 0..n_vis {
            let rep = p * kpool + kpool - 1;
            let pooled = &cache.idx_pooled[rep * idx_d..(rep + 1) * idx_d];
            let mut acc = 0.0f32;
            for h in 0..cfg.idx_heads {
                let qh = &s.idx_q_full[t * iw + h * idx_d..t * iw + (h + 1) * idx_d];
                let mut dot = 0.0f32;
                for (a, b) in qh.iter().zip(pooled.iter()) {
                    dot += a * b;
                }
                acc += dot.max(0.0);
            }
            s.scores[p] = acc * idx_scale;
        }
        // Top pools, descending, ties to the lower pool id.
        s.order.clear();
        s.order.extend(0..n_vis);
        s.order.sort_by(|&a, &b| {
            s.scores[b].partial_cmp(&s.scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
        });
        s.keep.clear();
        s.keep.resize(r + 1, false);
        for &p in s.order.iter().take(n_top) {
            for m in 0..kpool {
                s.keep[p * kpool + m] = true;
            }
        }
        // The tail: the own incomplete group (including the own cell);
        // a just-completed group contributes no tail cells (the pool
        // path owns them — selected or not, exactly as the reference).
        let n_tail = (r + 1) % kpool;
        if n_tail > 0 {
            for c in (r + 1 - n_tail)..=r {
                s.keep[c] = true;
            }
        }
        // Attention over the kept cells, per head.
        let gate_base = t * q_out + hd;
        for h in 0..cfg.n_head {
            let qh = &s.q_full[t * q_out + h * hd * 2..t * q_out + h * hd * 2 + hd];
            let kvh = h / kv_group;
            // Scores + softmax (max-subtract, f64 sum).
            s.probs.clear();
            s.probs.resize(r + 1, f32::NEG_INFINITY);
            let mut max = f32::NEG_INFINITY;
            for c in 0..=r {
                if !s.keep[c] {
                    continue;
                }
                let kc = &cache.k[c * kvw + kvh * hd..c * kvw + (kvh + 1) * hd];
                let mut dot = 0.0f32;
                for (a, b) in qh.iter().zip(kc.iter()) {
                    dot += a * b;
                }
                let sc = dot * kq_scale;
                s.probs[c] = sc;
                if sc > max {
                    max = sc;
                }
            }
            let mut sum = 0.0f64;
            for c in 0..=r {
                if s.keep[c] {
                    s.probs[c] = (s.probs[c] - max).exp();
                    sum += f64::from(s.probs[c]);
                }
            }
            let inv = 1.0 / sum;
            // out_h = Σ_c w_c v_c (cells ascending, f32 sequential).
            let mut oh = vec![0.0f32; hd];
            for c in 0..=r {
                if !s.keep[c] {
                    continue;
                }
                let w = s.probs[c] * inv as f32;
                let vc = &cache.v[c * kvw + kvh * hd..c * kvw + (kvh + 1) * hd];
                for (o, vv) in oh.iter_mut().zip(vc.iter()) {
                    *o += w * vv;
                }
            }
            // The per-head sigmoid output gate.
            let gate = &s.q_full[gate_base + h * hd * 2..gate_base + h * hd * 2 + hd];
            for (o, g) in oh.iter_mut().zip(gate.iter()) {
                *o *= 1.0 / (1.0 + (-g).exp());
            }
            s.attn.extend_from_slice(&oh);
        }
    }

    // Phase E — the output projection, batched.
    project(tier, &w.wo, &s.attn, t_count, out, &mut s.dequant)?;
    Ok(())
}

/// The projection helper: GEMV per token on the decode path (T == 1), a
/// dequant + parallel NT GEMM on the prefill path.
fn project(
    tier: &WeightTier,
    region: &Region,
    x: &[f32],
    t_count: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) -> Result<()> {
    let in_len = region.in_len;
    ensure!(x.len() == t_count * in_len, DimensionMismatch, "project: x {} for {t_count}x{in_len}", x.len());
    ensure!(
        out.len() == t_count * region.out_len,
        DimensionMismatch,
        "project: out {} for {t_count}x{}",
        out.len(),
        region.out_len
    );
    if region.shard == crate::lamq::store::LAMQ_SHARD {
        if let Some(store) = tier.lamq_model_store() {
            return crate::lamq::exec::project(&store, region.start as usize, x, t_count, out, scratch);
        }
    }
    if t_count == 1 {
        return tier.gemv(region, x, out);
    }
    let need = region.out_len * in_len;
    if scratch.len() != need {
        *scratch = vec![0.0; need];
    }
    tier.dequant_region_par(region, &mut scratch[..])?;
    let y = gemm_nt_par(x, &scratch[..], t_count, region.out_len, in_len)?;
    out.copy_from_slice(&y);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn tail_and_visibility_geometry() {
        // kpool = 4: visibility and tail sizes as the reference derives.
        let kpool = 4usize;
        for r in 0..16usize {
            let n_vis = (r + 1) / kpool;
            let n_tail = (r + 1) % kpool;
            // A completed pool is visible exactly when its rep ≤ r.
            if n_vis > 0 {
                assert!(n_vis * kpool - 1 <= r);
            }
            // The tail is the own incomplete group: it exists only when the
            // group is not complete.
            if n_tail == 0 {
                assert_eq!((r + 1) % kpool, 0);
            } else {
                assert_eq!(n_tail, (r % kpool) + 1);
            }
        }
    }
}
