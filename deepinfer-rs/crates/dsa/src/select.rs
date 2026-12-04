//! DSA top-k token selection and the V3.2 `mscale` constant.
//!
//! DeepSeek Sparse Attention (arXiv:2509.07152) keeps only the
//! `topk_tokens` highest-scoring keys per query. The efficient two-stage
//! selection of the V3.2 config (selection block 64, 8 pre-selected
//! survivors per block, global top-k 2048):
//!
//! 1. split the key positions `[0, s_kv)` into blocks of `block_size`;
//! 2. keep the top `preselect_per_block` entries per block (ties: higher
//!    score, then LOWER position);
//! 3. take the global top `K = min(topk_tokens, s_kv)` over the union of
//!    survivors (same tie rules);
//! 4. return positions sorted ascending, padded with `-1` to exactly `K`
//!    entries per query.
//!
//! Entries with the `-inf` causal-mask sentinel are never selected (they
//! surface as `-1` padding instead), and the context-extrapolation window
//! (`extrapolation_window = Some(w)`) restricts the candidates of query
//! `i` to the last `w` positions ending at `i` (inclusive) before
//! selection.
//!
//! ## Exactness of the two-stage selection
//!
//! The two-stage result equals the true global top-K iff no single block
//! contains more than `preselect_per_block` members of the true top-K. A
//! necessary condition is
//! `preselect_per_block * ceil(s_kv / block_size) >= K`; it becomes
//! (probabilistically) sufficient for uncorrelated scores when the
//! expected number of true-top-K members per block,
//! `K * block_size / s_kv`, sits well below `preselect_per_block`. For the
//! V3.2 defaults (block 64, preselect 8, topk 2048) at
//! `s_kv = 262144` this expectation is `0.5 << 8` and equality holds
//! (verified by a fixed-seed test below); near the boundary
//! (`s_kv = 16384`, expectation 8) the pre-selection is intentionally
//! lossy — the algorithm trades exact top-K for a spatially spread token
//! budget, which is the upstream behaviour.

use crate::config::LightningIndexerConfig;
use crate::mode::LayerMode;
use crate::{checked_dim, ensure_scores_valid};
use deepinfer_core::{ensure, Result};

/// DSA mscale for sparse attention: `0.1 * ln(topk_tokens) + 1`
/// (the V3.2 "msacle" constant used to rescale sparse-attention logits).
///
/// `topk_tokens == 0` yields `-inf` (`ln 0`); callers pass `>= 1`.
pub fn mscale(topk_tokens: usize) -> f32 {
    (0.1 * (topk_tokens as f64).ln() + 1.0) as f32
}

/// Selects the top-k key positions per query from a `[s_q, s_kv]` score
/// matrix, using the two-stage block pre-selection described in the module
/// docs.
///
/// Returns `[s_q, K]` with `K = min(topk_tokens, s_kv)`: per query, the
/// selected positions sorted ascending, padded with `-1` to exactly `K`
/// entries. Scores must be finite or exactly `-inf` (the causal-mask
/// sentinel; masked entries are never selected). When
/// `cfg.extrapolation_window == Some(w)`, the candidate keys of the query
/// at absolute position `p_i = s_kv - s_q + i` are restricted to
/// `[p_i + 1 - w, p_i]`.
///
/// Determinism: ties are broken by the total order
/// `(score desc, position asc)` and the output is position-sorted, so the
/// result is a pure function of the inputs.
pub fn select_top_k(
    scores: &[f32],
    s_q: usize,
    s_kv: usize,
    cfg: &LightningIndexerConfig,
) -> Result<Vec<i32>> {
    let total = checked_dim(s_q, s_kv, "scores length")?;
    ensure!(
        scores.len() == total,
        DimensionMismatch,
        "scores has {} elements, expected s_q*s_kv = {total}",
        scores.len()
    );
    ensure!(
        cfg.block_size >= 1,
        InvalidArgument,
        "block_size must be >= 1 (got {})",
        cfg.block_size
    );
    ensure!(
        cfg.preselect_per_block >= 1,
        InvalidArgument,
        "preselect_per_block must be >= 1 (got {})",
        cfg.preselect_per_block
    );
    ensure!(
        cfg.topk_tokens >= 1,
        InvalidArgument,
        "topk_tokens must be >= 1 (got {})",
        cfg.topk_tokens
    );
    if let Some(w) = cfg.extrapolation_window {
        ensure!(
            w >= 1,
            InvalidArgument,
            "extrapolation_window must be >= 1 (got {w})"
        );
    }
    ensure!(
        s_q <= s_kv,
        DimensionMismatch,
        "s_q ({s_q}) exceeds s_kv ({s_kv}): queries are the suffix of the KV sequence"
    );
    ensure!(
        s_kv <= i32::MAX as usize,
        CapacityExceeded,
        "s_kv ({s_kv}) exceeds i32::MAX; positions are not representable"
    );
    ensure_scores_valid(scores, "scores")?;

    let k_out = cfg.topk_tokens.min(s_kv);
    let mut out = vec![-1i32; checked_dim(s_q, k_out, "selection length")?];
    if k_out == 0 {
        return Ok(out);
    }
    for i in 0..s_q {
        let p = s_kv - s_q + i; // the query's absolute position
        let (lo, hi) = candidate_window(p, s_kv, cfg.extrapolation_window);
        let first_block = lo / cfg.block_size;
        let last_block = hi / cfg.block_size;
        // Scratch buffers reused across blocks and queries: the bounded
        // insertion below keeps the SAME selected sets as the historical
        // collect-sort-truncate (the (score desc, position asc) order is
        // total, so the top-m set is unique) without the per-block
        // allocation and full sort.
        let mut survivors: Vec<(f32, u32)> = Vec::new();
        let mut block_best: Vec<(f32, u32)> = Vec::with_capacity(cfg.preselect_per_block);
        for b in first_block..=last_block {
            let bs = b * cfg.block_size;
            let be = (b + 1).saturating_mul(cfg.block_size).min(s_kv);
            let s = bs.max(lo);
            let e = be.min(hi + 1);
            if s >= e {
                continue;
            }
            block_best.clear();
            let row = &scores[i * s_kv..];
            for j in s..e {
                let sc = row[j];
                if sc.is_finite() {
                    push_bounded(&mut block_best, cfg.preselect_per_block, (sc, j as u32));
                }
            }
            survivors.extend_from_slice(&block_best);
        }
        // Global top-k over the survivors (bounded again — same set as a
        // full sort + truncate), then the position-ascending output row.
        let mut top: Vec<(f32, u32)> = Vec::with_capacity(k_out.min(survivors.len()));
        for &cand in &survivors {
            push_bounded(&mut top, k_out, cand);
        }
        let mut pos: Vec<i32> = top.iter().map(|&(_, j)| j as i32).collect();
        pos.sort_unstable();
        out[i * k_out..i * k_out + pos.len()].copy_from_slice(&pos);
    }
    Ok(out)
}

/// Inserts `cand` into `buf`, kept sorted best-first under the total
/// order `(score desc, position asc)`, bounded to the top `m` — the set
/// the historical `sort_by(..).truncate(m)` produced (the order is
/// total, so the top-m set is unique; this only removes the full sort
/// and the per-call allocation).
fn push_bounded(buf: &mut Vec<(f32, u32)>, m: usize, cand: (f32, u32)) {
    if m == 0 {
        return;
    }
    if buf.len() == m {
        // The worst kept entry is the last; reject candidates that do
        // not beat it (strictly better OR equal-with-lower-position is
        // impossible for an existing pair — positions are unique).
        let worst = &buf[m - 1];
        if !(cand.0.total_cmp(&worst.0) == std::cmp::Ordering::Greater
            || (cand.0 == worst.0 && cand.1 < worst.1))
        {
            return;
        }
        buf.pop();
    }
    // Insertion point: the prefix of entries strictly better than cand.
    let idx = buf.partition_point(|e| {
        e.0.total_cmp(&cand.0) == std::cmp::Ordering::Greater || (e.0 == cand.0 && e.1 < cand.1)
    });
    buf.insert(idx, cand);
}

/// Candidate key range `[lo, hi]` (inclusive) for the query at absolute
/// position `p`: the whole key axis by default, or the last `w`
/// positions ending at `p` (clamped to the sequence start) under context
/// extrapolation.
fn candidate_window(p: usize, s_kv: usize, extrapolation: Option<usize>) -> (usize, usize) {
    let hi = if s_kv == 0 { 0 } else { s_kv - 1 };
    match extrapolation {
        Some(w) => ((p + 1).saturating_sub(w), p.min(hi)),
        None => (0, hi),
    }
}

/// CSA2 layer-mode selection dispatch (A1): the single entry the runtime
/// calls per layer. `scores` is the gate-blended `[s_q, s_kv]` score
/// matrix produced by [`crate::indexer_scores`] (with the `-inf` causal
/// sentinel); it is read by the selection modes only (`Dsa`/`Cascade`/
/// `Moba`) and may be empty for `Full`/`Swa`.
///
/// Per mode:
/// * [`LayerMode::Dsa`] / [`LayerMode::Cascade`] —
///   [`select_top_k`] with the layer's own `topk` (the cascade
///   difference lives in the score stage, not here);
/// * [`LayerMode::Moba`] — [`block_gate_indices`]: block-affinity
///   top-k gating (arXiv:2502.13189);
/// * [`LayerMode::Full`] — the causal identity index set `0..=p_i`
///   per query, padded to `s_kv`;
/// * [`LayerMode::Swa`] — the trailing `window` causal positions per
///   query, padded to `min(window, s_kv)`.
///
/// Queries are the **suffix** of the KV sequence (query `i` sits at
/// absolute position `s_kv - s_q + i`), matching the runtime convention
/// of [`crate::indexer_forward`]. Output shape and determinism contract
/// match [`select_top_k`]: `[s_q, K]`, positions ascending then `-1`
/// padding, ties by `(score desc, position asc)`.
///
/// # Errors
/// Same as [`select_top_k`] plus the Moba validations.
pub fn mode_select(
    mode: &LayerMode,
    scores: &[f32],
    s_q: usize,
    s_kv: usize,
    cfg: &LightningIndexerConfig,
) -> Result<Vec<i32>> {
    match mode {
        LayerMode::Dsa { topk } | LayerMode::Cascade { topk } => {
            let mut layer_cfg = cfg.clone();
            layer_cfg.topk_tokens = *topk;
            select_top_k(scores, s_q, s_kv, &layer_cfg)
        }
        LayerMode::Moba { blocks, keep } => block_gate_indices(scores, s_q, s_kv, *blocks, *keep),
        LayerMode::Full => {
            ensure!(
                s_kv <= i32::MAX as usize,
                CapacityExceeded,
                "s_kv ({s_kv}) exceeds i32::MAX; positions are not representable"
            );
            let mut out = vec![-1i32; checked_dim(s_q, s_kv, "selection length")?];
            for i in 0..s_q {
                let p = s_kv.saturating_sub(s_q) + i;
                let causal = p + 1;
                for (j, o) in out[i * s_kv..i * s_kv + causal].iter_mut().enumerate() {
                    *o = j as i32;
                }
            }
            Ok(out)
        }
        LayerMode::Swa { window } => {
            ensure!(
                s_kv <= i32::MAX as usize,
                CapacityExceeded,
                "s_kv ({s_kv}) exceeds i32::MAX; positions are not representable"
            );
            let k_out = (*window).min(s_kv);
            let mut out = vec![-1i32; checked_dim(s_q, k_out, "selection length")?];
            if k_out == 0 {
                return Ok(out);
            }
            for i in 0..s_q {
                let p = s_kv.saturating_sub(s_q) + i;
                let lo = (p + 1).saturating_sub(*window);
                let n = p + 1 - lo;
                for (j, o) in out[i * k_out..i * k_out + n].iter_mut().enumerate() {
                    *o = (lo + j) as i32;
                }
            }
            Ok(out)
        }
    }
}

/// MoBA-style gated block selection (arXiv:2502.13189, study mode — the
/// [`LayerMode::Moba`] arm of [`mode_select`]): split the key axis into
/// `blocks` contiguous blocks, score each block for a query by the
/// **max** finite blended score of its members (the block affinity; the
/// `-inf` causal sentinel excludes non-causal members), keep the top
/// `keep` blocks (ties: higher score, then lower block index), and select
/// the finite-score members of the kept blocks.
///
/// Output width `K = min(s_kv, keep * ceil(s_kv / blocks))` — an upper
/// bound on one row's selection, padded with `-1` as usual.
///
/// # Errors
/// [`Error::InvalidArgument`] / [`Error::DimensionMismatch`] /
/// [`Error::OutOfRange`] on shape or parameter violations;
/// [`Error::Numerical`] on non-finite-or-`-inf` scores.
pub fn block_gate_indices(
    scores: &[f32],
    s_q: usize,
    s_kv: usize,
    blocks: usize,
    keep: usize,
) -> Result<Vec<i32>> {
    let total = checked_dim(s_q, s_kv, "scores length")?;
    ensure!(
        scores.len() == total,
        DimensionMismatch,
        "scores has {} elements, expected s_q*s_kv = {total}",
        scores.len()
    );
    ensure!(
        blocks >= 1,
        InvalidArgument,
        "blocks must be >= 1 (got {blocks})"
    );
    ensure!(keep >= 1, InvalidArgument, "keep must be >= 1 (got {keep})");
    ensure!(
        keep <= blocks,
        InvalidArgument,
        "keep ({keep}) must be <= blocks ({blocks})"
    );
    ensure!(
        s_kv <= i32::MAX as usize,
        CapacityExceeded,
        "s_kv ({s_kv}) exceeds i32::MAX; positions are not representable"
    );
    ensure_scores_valid(scores, "scores")?;
    let block_len = s_kv.div_ceil(blocks);
    let k_out = (keep.min(blocks) * block_len).min(s_kv);
    let mut out = vec![-1i32; checked_dim(s_q, k_out, "selection length")?];
    if k_out == 0 {
        return Ok(out);
    }
    for i in 0..s_q {
        // Block affinities: max finite member score per block (-inf
        // members never contribute; an all-masked block scores -inf).
        let mut affinity: Vec<(usize, f32)> = (0..blocks)
            .map(|b| {
                let (lo, hi) = (b * block_len, ((b + 1) * block_len).min(s_kv));
                let mut best = f32::NEG_INFINITY;
                for j in lo..hi {
                    let s = scores[i * s_kv + j];
                    if s.is_finite() && s > best {
                        best = s;
                    }
                }
                (b, best)
            })
            .collect();
        affinity.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        affinity.truncate(keep);
        let mut pos: Vec<i32> = Vec::with_capacity(k_out);
        for &(b, _) in &affinity {
            let (lo, hi) = (b * block_len, ((b + 1) * block_len).min(s_kv));
            for j in lo..hi {
                if scores[i * s_kv + j].is_finite() {
                    pos.push(j as i32);
                }
            }
        }
        pos.sort_unstable();
        pos.truncate(k_out);
        out[i * k_out..i * k_out + pos.len()].copy_from_slice(&pos);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::{prop, random_vec};
    use deepinfer_core::rng::Philox;

    /// Reference: full-sort top-K over the finite candidates of one row.
    fn full_sort_topk(scores: &[f32], s_kv: usize, i: usize, k: usize) -> Vec<i32> {
        let mut cands: Vec<(f32, u32)> = (0..s_kv)
            .filter(|&j| scores[i * s_kv + j].is_finite())
            .map(|j| (scores[i * s_kv + j], j as u32))
            .collect();
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cands.truncate(k);
        let mut pos: Vec<i32> = cands.into_iter().map(|(_, j)| j as i32).collect();
        pos.sort_unstable();
        pos
    }

    /// Causally-clipped random scores with the `-inf` sentinel, the shape
    /// every branch of the runtime produces.
    fn causal_scores(rng: &mut Philox, s_q: usize, s_kv: usize) -> Vec<f32> {
        let mut scores = random_vec(rng, s_q * s_kv, 10.0);
        for i in 0..s_q {
            let p = s_kv - s_q + i;
            for j in (p + 1)..s_kv {
                scores[i * s_kv + j] = f32::NEG_INFINITY;
            }
        }
        scores
    }

    #[test]
    fn mode_select_full_is_causal_identity() {
        let cfg = small_cfg(8, 8, 8, None);
        let sel = mode_select(&LayerMode::Full, &[], 3, 6, &cfg).unwrap();
        assert_eq!(sel.len(), 3 * 6);
        // Query i sits at absolute position 6 - 3 + i: causal keys 0..=p.
        assert_eq!(&sel[0..6], &[0, 1, 2, 3, -1, -1]);
        assert_eq!(&sel[6..12], &[0, 1, 2, 3, 4, -1]);
        assert_eq!(&sel[12..18], &[0, 1, 2, 3, 4, 5]);
        // Determinism.
        assert_eq!(mode_select(&LayerMode::Full, &[], 3, 6, &cfg).unwrap(), sel);
    }

    #[test]
    fn mode_select_swa_is_trailing_window() {
        let cfg = small_cfg(8, 8, 8, None);
        let sel = mode_select(&LayerMode::Swa { window: 2 }, &[], 3, 6, &cfg).unwrap();
        assert_eq!(sel.len(), 3 * 2);
        // Query 0 (pos 3): window {2, 3}; query 2 (pos 5): {4, 5}.
        assert_eq!(&sel[0..2], &[2, 3]);
        assert_eq!(&sel[2..4], &[3, 4]);
        assert_eq!(&sel[4..6], &[4, 5]);
        // A window covering the whole sequence is the causal identity.
        let wide = mode_select(&LayerMode::Swa { window: 6 }, &[], 3, 6, &cfg).unwrap();
        let full = mode_select(&LayerMode::Full, &[], 3, 6, &cfg).unwrap();
        assert_eq!(wide, full);
    }

    #[test]
    fn mode_select_dsa_threads_layer_topk() {
        let cfg = small_cfg(8, 8, 8, None);
        let mut rng = Philox::new(0xD0DE, 1);
        let scores = causal_scores(&mut rng, 3, 6);
        let sel = mode_select(&LayerMode::Dsa { topk: 8 }, &scores, 3, 6, &cfg).unwrap();
        let base = select_top_k(&scores, 3, 6, &cfg).unwrap();
        assert_eq!(sel, base);
        // A narrowed layer k selects a subset of the same candidates.
        let narrow = mode_select(&LayerMode::Dsa { topk: 4 }, &scores, 3, 6, &cfg).unwrap();
        assert_eq!(narrow.len(), 3 * 4);
        for i in 0..3 {
            let a: std::collections::BTreeSet<i32> = sel[i * 6..(i + 1) * 6]
                .iter()
                .copied()
                .filter(|v| *v >= 0)
                .collect();
            let b: std::collections::BTreeSet<i32> = narrow[i * 4..(i + 1) * 4]
                .iter()
                .copied()
                .filter(|v| *v >= 0)
                .collect();
            assert!(b.is_subset(&a), "row {i}: narrow must subset the wide k");
        }
    }

    #[test]
    fn block_gating_matches_bruteforce_top_blocks() {
        // 4 blocks of 2 keys, keep 2: the kept blocks are the two with the
        // highest max-finite score; selection = their causal members.
        let mut scores = vec![0.0f32; 3 * 8];
        for (i, row) in scores.chunks_mut(8).enumerate() {
            let p = 8 - 3 + i;
            row[0] = 5.0; // block 0 hot for everyone
            row[1] = 4.0;
            row[4] = 9.0 - i as f32; // block 2 hot
            row[6] = 4.5; // block 3 warm, but below block 0
                          // Assign hot values BEFORE the causal mask so masked entries
                          // stay masked (row[6] must be -inf for query 0).
            for j in (p + 1)..8 {
                row[j] = f32::NEG_INFINITY;
            }
        }
        let sel = block_gate_indices(&scores, 3, 8, 4, 2).unwrap();
        // k_out = min(8, 2 * 2) = 4.
        assert_eq!(sel.len(), 3 * 4);
        // Blocks 2 and 0 are the top-2 affinities for every query.
        for i in 0..3 {
            let p = 8 - 3 + i;
            let row = &sel[i * 4..(i + 1) * 4];
            let mut want: Vec<i32> = [0usize, 1, 4, 5]
                .into_iter()
                .filter(|&j| j <= p)
                .map(|j| j as i32)
                .collect();
            want.resize(4, -1);
            assert_eq!(row, &want[..], "row {i}");
        }
        // Parameter validation.
        assert!(block_gate_indices(&scores, 3, 8, 0, 2).is_err());
        assert!(block_gate_indices(&scores, 3, 8, 4, 0).is_err());
        assert!(block_gate_indices(&scores, 3, 8, 2, 4).is_err());
        assert!(block_gate_indices(&[0.0; 7], 3, 8, 4, 2).is_err());
    }

    #[test]
    fn moba_arm_via_mode_select_is_causal_and_bounded() {
        let cfg = small_cfg(8, 8, 8, None);
        let mut rng = Philox::new(0x50BA, 3);
        let scores = causal_scores(&mut rng, 4, 12);
        let sel = mode_select(
            &LayerMode::Moba { blocks: 3, keep: 2 },
            &scores,
            4,
            12,
            &cfg,
        )
        .unwrap();
        let k_out = 2 * 4;
        assert_eq!(sel.len(), 4 * k_out);
        for i in 0..4 {
            let p = 12 - 4 + i;
            let row = &sel[i * k_out..(i + 1) * k_out];
            let split = row.iter().position(|&v| v == -1).unwrap_or(row.len());
            assert!(row[..split].windows(2).all(|w| w[0] < w[1]));
            for &v in &row[..split] {
                assert!(v >= 0 && (v as usize) < 12);
                assert!((v as usize) <= p, "causal: key {v} for query {i}");
            }
            // All selected keys lie inside kept blocks (block size 4).
            for &v in &row[..split] {
                assert!(scores[i * 12 + v as usize].is_finite());
            }
        }
    }

    #[test]
    fn property_mode_select_invariants() {
        prop("dsa_mode_select_invariants", 0x5E3, 100, |_i, rng| {
            let s_kv = rng.uniform_usize(1, 40);
            let s_q = rng.uniform_usize(1, 5).min(s_kv);
            let scores = causal_scores(rng, s_q, s_kv);
            let cfg = small_cfg(4, 6, 2, None);
            let modes = [
                LayerMode::Full,
                LayerMode::Swa {
                    window: rng.uniform_usize(1, 12),
                },
                LayerMode::Dsa {
                    topk: rng.uniform_usize(1, 6),
                },
                LayerMode::Cascade {
                    topk: rng.uniform_usize(1, 6),
                },
                LayerMode::Moba {
                    blocks: rng.uniform_usize(1, 5),
                    keep: 1,
                },
            ];
            for mode in &modes {
                if let LayerMode::Moba { blocks, .. } = mode {
                    if *blocks < 1 {
                        continue;
                    }
                }
                let sel = mode_select(mode, &scores, s_q, s_kv, &cfg)?;
                let k_out = match mode {
                    LayerMode::Full => s_kv,
                    LayerMode::Swa { window } => (*window).min(s_kv),
                    LayerMode::Dsa { topk } | LayerMode::Cascade { topk } => (*topk).min(s_kv),
                    LayerMode::Moba { blocks, keep } => {
                        let block_len = s_kv.div_ceil(*blocks);
                        ((*keep).min(*blocks) * block_len).min(s_kv)
                    }
                };
                ensure!(sel.len() == s_q * k_out, Internal, "output length");
                for i in 0..s_q {
                    let p = s_kv - s_q + i;
                    let row = &sel[i * k_out..(i + 1) * k_out];
                    let split = row.iter().position(|&v| v == -1).unwrap_or(row.len());
                    ensure!(
                        row[..split].windows(2).all(|w| w[0] < w[1]),
                        Internal,
                        "row {i} not ascending ({mode:?})"
                    );
                    ensure!(row[split..].iter().all(|&v| v == -1), Internal, "pad");
                    for &v in &row[..split] {
                        ensure!(v >= 0 && (v as usize) < s_kv, Internal, "range");
                        ensure!((v as usize) <= p, Internal, "causal {v} > {i}");
                    }
                }
                // Determinism.
                ensure!(
                    mode_select(mode, &scores, s_q, s_kv, &cfg)? == sel,
                    Internal,
                    "non-deterministic ({mode:?})"
                );
            }
            Ok(())
        });
    }

    fn small_cfg(
        block_size: usize,
        topk: usize,
        preselect: usize,
        extrapolation: Option<usize>,
    ) -> LightningIndexerConfig {
        LightningIndexerConfig {
            hidden_size: 8,
            num_heads: 2,
            head_dim: 4,
            block_size,
            topk_tokens: topk,
            preselect_per_block: preselect,
            quant_block: 1024,
            conv_kernels: vec![3],
            extrapolation_window: extrapolation,
        }
    }

    #[test]
    fn mscale_values() {
        // 0.1 * ln(2048) + 1 = 1.7624619...
        assert!(
            (mscale(2048) - 1.762_461_9).abs() < 1e-6,
            "{}",
            mscale(2048)
        );
        assert_eq!(mscale(1), 1.0); // ln(1) = 0
        assert!((mscale(2) - (1.0 + 0.1 * 2f64.ln() as f32)).abs() < 1e-7);
    }

    #[test]
    fn hand_case_two_stage_selection() {
        // blocks of 4, preselect 2, topk 3 over 10 keys.
        let cfg = small_cfg(4, 3, 2, None);
        let scores = [
            5.0f32,
            1.0,
            1.0,
            1.0,
            9.0,
            8.0,
            0.0,
            0.0,
            7.0,
            f32::NEG_INFINITY,
        ];
        let sel = select_top_k(&scores, 1, 10, &cfg).unwrap();
        // Block [0,4): 5@0, 1@1 (ties -> lower positions).
        // Block [4,8): 9@4, 8@5. Block [8,10): 7@8 (-inf never selected).
        // Global top-3: 9@4, 8@5, 7@8.
        assert_eq!(sel, vec![4, 5, 8]);
    }

    #[test]
    fn ties_break_to_lower_positions() {
        let cfg = small_cfg(64, 4, 2, None);
        let scores = [2.0f32; 5];
        let sel = select_top_k(&scores, 1, 5, &cfg).unwrap();
        assert_eq!(sel, vec![0, 1, -1, -1]);
    }

    #[test]
    fn masked_entries_are_padded_not_selected() {
        let cfg = small_cfg(8, 4, 8, None);
        let scores = [1.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY, 3.0];
        let sel = select_top_k(&scores, 1, 4, &cfg).unwrap();
        assert_eq!(sel, vec![0, 3, -1, -1]);
    }

    #[test]
    fn true_topk_when_preselection_is_lossless() {
        // preselect >= block_size: per-block pre-selection keeps everything,
        // so the result is the true top-K even for adversarial placements
        // (all top-K members inside one block).
        let cfg = small_cfg(8, 5, 8, None);
        let mut scores = vec![0.5f32; 32];
        for j in 0..5 {
            scores[j] = 10.0 - j as f32; // top-5 all inside block 0
        }
        scores[20] = 5.9; // 6th-best globally: must NOT displace the top-5
        let sel = select_top_k(&scores, 1, 32, &cfg).unwrap();
        assert_eq!(sel, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn pads_when_survivors_below_k() {
        // V3.2 defaults, s_kv = 128: 2 blocks x 8 survivors = 16 < K = 128.
        let cfg = LightningIndexerConfig::v32_default(8);
        let mut rng = Philox::new(0x5E, 1);
        let scores = random_vec(&mut rng, 128, 10.0);
        let sel = select_top_k(&scores, 1, 128, &cfg).unwrap();
        assert_eq!(sel.len(), 128);
        let valid = sel.iter().filter(|&&v| v != -1).count();
        assert_eq!(valid, 16, "2 blocks x preselect 8");
        // Ascending positions, then -1 padding.
        let split = sel.iter().position(|&v| v == -1).unwrap();
        assert!(sel[..split].windows(2).all(|w| w[0] < w[1]));
        assert!(sel[split..].iter().all(|&v| v == -1));
        assert!(sel[..split].iter().all(|&v| (0..128).contains(&v)));
    }

    #[test]
    fn extrapolation_window_restricts_candidates() {
        let cfg = small_cfg(64, 3, 8, Some(2));
        let mut scores = vec![0.0f32; 36]; // [6, 6]
                                           // Row i: only positions within [i+1-2, i] are candidates.
        for (i, row) in scores.chunks_mut(6).enumerate() {
            row[0] = 100.0; // highest everywhere, must be excluded for windows not covering 0
            row[i] = 60.0;
            if i >= 1 {
                row[i - 1] = 50.0;
            }
        }
        let sel = select_top_k(&scores, 6, 6, &cfg).unwrap();
        assert_eq!(&sel[0..3], &[0, -1, -1]); // window {0}
        assert_eq!(&sel[3..6], &[0, 1, -1]); // window {0, 1}
        assert_eq!(&sel[6..9], &[1, 2, -1]); // window {0, 1, 2}
        assert_eq!(&sel[9..12], &[2, 3, -1]);
        assert_eq!(&sel[12..15], &[3, 4, -1]);
        // Query 5: window {4, 5}; position 0's 100 must not be selected.
        assert_eq!(&sel[15..18], &[4, 5, -1]);
    }

    #[test]
    fn matches_full_sort_on_v32_default_config() {
        // Fixed-seed empirical verification on the default V3.2 config:
        // s_kv = 262144 -> 4096 blocks x 8 = 32768 survivors >= K = 2048,
        // expected true-top-K members per block = 2048*64/262144 = 0.5 << 8,
        // so the two-stage selection equals the full sort.
        let cfg = LightningIndexerConfig::v32_default(8);
        let s_kv = 262_144usize;
        for seed in [0x5EED_0001u64, 0x5EED_0002] {
            let mut rng = Philox::new(seed, 7);
            let scores = random_vec(&mut rng, s_kv, 10.0);
            let sel = select_top_k(&scores, 1, s_kv, &cfg).unwrap();
            assert_eq!(sel.len(), 2048);
            assert!(sel.iter().all(|&v| v != -1));
            let want = full_sort_topk(&scores, s_kv, 0, 2048);
            assert_eq!(sel, want, "seed {seed:#x}");
        }
    }

    #[test]
    fn deterministic() {
        let cfg = small_cfg(4, 5, 2, None);
        let mut rng = Philox::new(0x5E, 2);
        let scores = random_vec(&mut rng, 3 * 16, 5.0);
        let a = select_top_k(&scores, 3, 16, &cfg).unwrap();
        let b = select_top_k(&scores, 3, 16, &cfg).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn validates_inputs() {
        let cfg = small_cfg(4, 4, 2, None);
        assert!(select_top_k(&[0.0; 3], 2, 2, &cfg).is_err()); // len mismatch
        assert!(select_top_k(&[f32::NAN; 4], 1, 4, &cfg).is_err()); // NaN
        let mut inf = vec![0.0f32; 4];
        inf[0] = f32::INFINITY;
        assert!(select_top_k(&inf, 1, 4, &cfg).is_err()); // +inf rejected
        assert!(select_top_k(&[0.0; 4], 1, 4, &small_cfg(0, 4, 2, None)).is_err());
        assert!(select_top_k(&[0.0; 4], 1, 4, &small_cfg(4, 0, 2, None)).is_err());
        assert!(select_top_k(&[0.0; 4], 1, 4, &small_cfg(4, 4, 0, None)).is_err());
        assert!(select_top_k(&[0.0; 4], 1, 4, &small_cfg(4, 4, 2, Some(0))).is_err());
    }

    #[test]
    fn property_matches_full_sort_with_margin() {
        // Scaled config with a comfortable margin: block 8, preselect 6,
        // topk 8, s_kv 512 -> 64 blocks x 6 = 384 survivors >= 8, expected
        // top-K members per block = 8*8/512 = 0.125 << 6.
        prop("dsa_select_matches_full_sort", 0x5E1, 120, |_i, rng| {
            let cfg = small_cfg(8, 8, 6, None);
            let s_kv = 512usize;
            let s_q = 3usize;
            let mut scores = random_vec(rng, s_q * s_kv, 10.0);
            // causal clip (j > i -> -inf), as produced by the score branches
            for i in 0..s_q {
                for j in (i + 1)..s_kv {
                    scores[i * s_kv + j] = f32::NEG_INFINITY;
                }
            }
            let sel = select_top_k(&scores, s_q, s_kv, &cfg)?;
            for i in 0..s_q {
                let want = full_sort_topk(&scores, s_kv, i, 8);
                let mut padded = want.clone();
                padded.resize(8, -1);
                let row = &sel[i * 8..(i + 1) * 8];
                ensure!(row == padded, Internal, "row {i}: {row:?} vs {padded:?}");
            }
            Ok(())
        });
    }

    #[test]
    fn property_output_invariants() {
        prop("dsa_select_invariants", 0x5E2, 120, |_i, rng| {
            let block = rng.uniform_usize(1, 9);
            let preselect = rng.uniform_usize(1, 9);
            let topk = rng.uniform_usize(1, 12);
            let extrapolation = if rng.next_f32() < 0.5 {
                Some(rng.uniform_usize(1, 10))
            } else {
                None
            };
            let cfg = small_cfg(block, topk, preselect, extrapolation);
            let s_q = rng.uniform_usize(1, 5);
            let s_kv = s_q + rng.uniform_usize(0, 55);
            let mut scores = random_vec(rng, s_q * s_kv, 10.0);
            for i in 0..s_q {
                let p = s_kv - s_q + i; // the query's absolute position
                for j in (p + 1)..s_kv {
                    scores[i * s_kv + j] = f32::NEG_INFINITY; // causal clip
                }
            }
            let sel = select_top_k(&scores, s_q, s_kv, &cfg)?;
            let k_out = topk.min(s_kv);
            ensure!(sel.len() == s_q * k_out, Internal, "output length");
            for i in 0..s_q {
                let p_i = s_kv - s_q + i;
                let row = &sel[i * k_out..(i + 1) * k_out];
                let split = row.iter().position(|&v| v == -1).unwrap_or(row.len());
                let (valid, pad) = (&row[..split], &row[split..]);
                ensure!(pad.iter().all(|&v| v == -1), Internal, "pad not all -1");
                ensure!(
                    valid.windows(2).all(|w| w[0] < w[1]),
                    Internal,
                    "row {i} not ascending: {valid:?}"
                );
                for &p in valid {
                    let p = p as usize;
                    ensure!(p < s_kv, Internal, "position {p} out of range");
                    ensure!(p <= p_i, Internal, "causal violation {p} > {p_i}");
                    if let Some(w) = extrapolation {
                        ensure!(p + w > p_i, Internal, "extrapolation violation at {p}");
                    }
                }
                // Determinism: rerun must be identical.
                let again = select_top_k(&scores, s_q, s_kv, &cfg)?;
                ensure!(again == sel, Internal, "non-deterministic");
            }
            Ok(())
        });
    }
}
