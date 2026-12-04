//! MSA2 block selection — the FP16 packed-u32 TopK (§2.1 Eq. 5,
//! §3.1 "KV block size").
//!
//! MSA2 accelerates TopK with FP16 selection scores: at the 1M-token
//! context, 16-token blocks yield 65,536 candidates whose block IDs
//! fit in 16 bits. Each score's **order-preserving 16-bit encoding**
//! is packed together with its block ID into a single 32-bit key, so
//! scores and IDs are compared jointly with native 32-bit
//! comparisons (§3.1).
//!
//! ## The packed key
//!
//! A score is rounded to FP16 (RNE) and mapped to an order-preserving
//! `u16` (sign bit flipped: negatives inverted, positives
//! `| 0x8000`), so **unsigned `u16` order = float order** across
//! `-inf … 0 … 65504 … +inf` (values beyond the FP16 finite range
//! saturate to `+inf`, grouping as ties — broken by block ID). The
//! descending-selection key is
//!
//! `key = (!score_u16 << 16) | block_id`
//!
//! so the **k smallest `u32` keys** are the top-k blocks in
//! descending FP16 score order, ties broken by ascending block ID —
//! a total order over candidates, hence a deterministic selection.
//!
//! ## Forced blocks
//!
//! Per Eq. 5 the first block of the sequence (the sink,
//! `sink_blocks`) and the local blocks of the query
//! (`local_blocks`, the query's own block and the preceding ones)
//! are **always** in `A_i`, inside the `topk_blocks` budget; the
//! TopK fills the remaining slots. `-inf` (causally masked) blocks
//! are never selected by the TopK fill and surface as `-1` padding.
//!
//! The selection is returned twice: `blocks` (ascending block ID —
//! the position-ordered form the reference softmax consumes) and
//! `order_desc` (descending FP16 score — the traversal order the
//! speculative online-softmax kernel consumes, §3.3.1: "TopK emits
//! selected KV blocks in descending order of indexer score").

use crate::config::Msa2Config;
use crate::{checked_dim, ensure_scores_valid};
use deepinfer_core::{ensure, Result};

/// The per-query block selection `A_i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSelection {
    /// Selected block IDs ascending (position-ordered form), padded
    /// with `-1` to exactly `min(topk_blocks, n_blocks)` entries.
    pub blocks: Vec<i32>,
    /// The traversal order: forced blocks (sink, then local —
    /// ascending), then the TopK fill in descending FP16 score,
    /// ties by ascending block ID. Same set as `blocks`.
    pub order_desc: Vec<i32>,
}

/// Maps an FP16 bit pattern to its order-preserving `u16` key
/// (negatives inverted, positives `| 0x8000`).
#[inline]
fn order_preserving(f16_bits: u16) -> u16 {
    if f16_bits & 0x8000 != 0 {
        !f16_bits
    } else {
        f16_bits | 0x8000
    }
}

/// The order-preserving 16-bit encoding of a selection score: the
/// FP16 (RNE) rounding of `score`, mapped so that unsigned `u16`
/// comparisons agree with float comparisons.
///
/// Values beyond the FP16 finite range saturate to `+inf` (they tie;
/// the block ID breaks the tie). `-inf` maps to the minimum key.
#[inline]
pub fn score_to_u16(score: f32) -> u16 {
    order_preserving(deepinfer_core::format::f32_to_f16_rne(score))
}

/// Packs the DESCENDING-selection key: `(!score_u16 << 16) |
/// block_id` — the `k` smallest `u32` keys are the top-k blocks
/// (descending score, ascending block ID on FP16 ties).
#[inline]
pub fn pack_desc(score_u16: u16, block: u32) -> u32 {
    (((!score_u16) as u32) << 16) | (block & 0xFFFF)
}

/// The block-ID half of a packed key.
#[inline]
pub fn unpack_block(key: u32) -> u32 {
    key & 0xFFFF
}

/// The score-key half of a packed key.
#[inline]
pub fn unpack_score_u16(key: u32) -> u16 {
    (!(key >> 16) as u16 as u32) as u16
}

/// Selects the per-query block sets `A_i` from the `[s_q, n_blocks]`
/// score matrix (Eq. 5 scores; `-inf` = causally masked), applying
/// the sink/local forcing and the FP16 packed-u32 TopK.
///
/// Returns one [`BlockSelection`] per query (see the struct docs for
/// the two orderings).
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on shape
/// disagreement; [`deepinfer_core::Error::InvalidArgument`] /
/// [`deepinfer_core::Error::OutOfRange`] on a query position outside
/// `[0, n_blocks·B_k)`; [`deepinfer_core::Error::CapacityExceeded`]
/// when `n_blocks` exceeds the 16-bit block-ID capacity
/// ([`Msa2Config::max_blocks`]) or the sizes overflow;
/// [`deepinfer_core::Error::Numerical`] on `NaN` scores.
pub fn select_blocks(
    scores: &[f32],
    s_q: usize,
    n_blocks: usize,
    cfg: &Msa2Config,
    query_positions: &[u32],
) -> Result<Vec<BlockSelection>> {
    ensure!(
        query_positions.len() == s_q,
        DimensionMismatch,
        "query_positions has {} entries, expected s_q = {s_q}",
        query_positions.len()
    );
    ensure!(
        n_blocks <= cfg.max_blocks(),
        CapacityExceeded,
        "n_blocks ({n_blocks}) exceeds the 16-bit block-ID capacity {} ({} tokens at B_k = {})",
        cfg.max_blocks(),
        cfg.max_blocks() * cfg.block_size,
        cfg.block_size
    );
    let total = checked_dim(s_q, n_blocks, "scores length")?;
    ensure!(
        scores.len() == total,
        DimensionMismatch,
        "scores has {} elements, expected s_q*n_blocks = {total}",
        scores.len()
    );
    let total_tokens = checked_dim(n_blocks, cfg.block_size, "block tokens")?;
    for (i, &p) in query_positions.iter().enumerate() {
        ensure!(
            (p as usize) < total_tokens,
            OutOfRange,
            "query {i} position {p} is outside the block space [0, {total_tokens})"
        );
    }
    ensure_scores_valid(scores, "scores")?;

    let k_total = cfg.topk_blocks.min(n_blocks);
    let mut out = Vec::with_capacity(s_q);
    for i in 0..s_q {
        let p = query_positions[i] as usize;
        let own_block = p / cfg.block_size;
        // Forced blocks: sink (the first blocks of the sequence) and
        // local (the query's own block and the preceding ones),
        // deduplicated, ascending.
        let mut forced: Vec<u32> = Vec::new();
        for b in 0..(cfg.sink_blocks as u32).min(n_blocks as u32) {
            forced.push(b);
        }
        let local_lo = own_block.saturating_sub(cfg.local_blocks - 1);
        for b in local_lo..=own_block {
            if !forced.contains(&(b as u32)) {
                forced.push(b as u32);
            }
        }
        // The TopK fill budget (forced blocks live inside k_total).
        let fill = k_total.saturating_sub(forced.len());

        // Bounded max-heap of the `fill` smallest packed keys over
        // the non-forced, finite-scored candidates.
        let mut heap = std::collections::BinaryHeap::with_capacity(fill.min(64));
        for b in 0..n_blocks {
            if fill == 0 {
                break;
            }
            let bu = b as u32;
            if forced.contains(&bu) {
                continue;
            }
            let s = scores[i * n_blocks + b];
            if s == f32::NEG_INFINITY {
                continue; // causally masked: never selected by the fill
            }
            let key = pack_desc(score_to_u16(s), bu);
            if heap.len() < fill {
                heap.push(key);
            } else if let Some(&top) = heap.peek() {
                if key < top {
                    heap.pop();
                    heap.push(key);
                }
            }
        }
        let mut keys: Vec<u32> = heap.into_vec();
        keys.sort_unstable();
        // The ascending form: forced + fill, sorted ascending, then
        // padded with -1 to exactly k_total entries.
        let mut blocks: Vec<i32> = forced.iter().map(|&b| b as i32).collect();
        blocks.extend(keys.iter().map(|&k| unpack_block(k) as i32));
        blocks.sort_unstable();
        while blocks.len() < k_total {
            blocks.push(-1);
        }
        // The speculative traversal order: forced (ascending), then
        // the fill by descending score.
        let mut order_desc: Vec<i32> = forced.iter().map(|&b| b as i32).collect();
        order_desc.extend(keys.iter().map(|&k| unpack_block(k) as i32));

        debug_assert_eq!(blocks.len(), k_total);
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1] || w[1] == -1));
        out.push(BlockSelection { blocks, order_desc });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::prop;
    use deepinfer_core::rng::Philox;

    fn cfg() -> Msa2Config {
        Msa2Config {
            hidden_size: 8,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            index_heads: 2,
            index_dim: 4,
            index_rotary_dim: 2,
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

    #[test]
    fn score_to_u16_preserves_order() {
        let edges = [
            f32::NEG_INFINITY,
            -65520.0,
            -65504.0,
            -1.0,
            -1e-8,
            -0.0,
            0.0,
            1e-8,
            1.0,
            65504.0,
            65520.0,
            f32::INFINITY,
        ];
        for w in edges.windows(2) {
            assert!(
                score_to_u16(w[0]) <= score_to_u16(w[1]),
                "key({}) <= key({}) failed: {} vs {}",
                w[0],
                w[1],
                score_to_u16(w[0]),
                score_to_u16(w[1])
            );
        }
        // Random pairs: a < b  =>  key(a) < key(b) (strictly, up to
        // FP16 rounding which is monotone).
        let mut rng = Philox::new(0x50C, 5);
        for _ in 0..1000 {
            let a = rng.next_f32() * 100.0 - 50.0;
            let b = a + rng.next_f32() * 10.0;
            if a < b {
                assert!(
                    score_to_u16(a) <= score_to_u16(b),
                    "a={a} b={b}: {} vs {}",
                    score_to_u16(a),
                    score_to_u16(b)
                );
            }
        }
        // -inf maps below every finite score (values beyond the
        // finite FP16 range overflow to ±inf: -65520 rounds to -inf,
        // so the pair compares equal).
        assert!(score_to_u16(f32::NEG_INFINITY) <= score_to_u16(-65520.0));
        assert!(score_to_u16(f32::NEG_INFINITY) < score_to_u16(-65504.0));
        assert!(score_to_u16(f32::NEG_INFINITY) < score_to_u16(0.0));
    }

    #[test]
    fn pack_desc_orders_ties_by_block() {
        // Equal scores: smaller packed key = smaller block ID.
        let a = pack_desc(score_to_u16(1.5), 7);
        let b = pack_desc(score_to_u16(1.5), 3);
        assert!(b < a);
        assert_eq!(unpack_block(a), 7);
        assert_eq!(unpack_block(b), 3);
        assert_eq!(unpack_score_u16(a), score_to_u16(1.5));
        // Higher score -> smaller key.
        let hi = pack_desc(score_to_u16(9.0), 0);
        let lo = pack_desc(score_to_u16(1.0), 65535);
        assert!(hi < lo);
    }

    #[test]
    fn selection_matches_naive_topk_with_forcing() {
        // s_q=2 queries over 10 blocks, k=3, sink=1, local=1.
        let c = cfg();
        let n_blocks = 10usize;
        let scores: Vec<f32> = [
            0.1, 5.0, -2.0, 3.3, 7.7, 0.0, 9.9, -0.5, 2.2, 1.1, // q0 (pos 33)
            4.0, -1.0, 8.8, 2.0, 0.3, 6.6, 1.5, 3.0, -3.0, 5.5, // q1 (pos 38)
        ]
        .to_vec();
        let positions = [33u32, 38u32];
        let sel = select_blocks(&scores, 2, n_blocks, &c, &positions).unwrap();
        assert_eq!(sel.len(), 2);

        // Naive for q0 (pos 33, own block 8): forced = {0, 8}; fill
        // top-1 of the rest by f16 score: block 6 (9.9).
        assert_eq!(sel[0].blocks, vec![0, 6, 8]);
        assert_eq!(sel[0].order_desc, vec![0, 8, 6]);
        // Naive for q1 (pos 38, own block 9): forced = {0, 9}; fill
        // top-1: block 2 (8.8).
        assert_eq!(sel[1].blocks, vec![0, 2, 9]);
        assert_eq!(sel[1].order_desc, vec![0, 9, 2]);
    }

    #[test]
    fn masked_blocks_never_fill_the_budget() {
        let c = cfg();
        let n_blocks = 6usize;
        // Every non-forced block masked; k=3, forced = {0, own}.
        let scores = vec![f32::NEG_INFINITY; 2 * n_blocks];
        let positions = [20u32, 23u32];
        let sel = select_blocks(&scores, 2, n_blocks, &c, &positions).unwrap();
        // q0 (pos 20, own block 5): forced {0,5}, fill 1 -> no
        // eligible -> -1 padding.
        assert_eq!(sel[0].blocks, vec![0, 5, -1]);
        // q1 (pos 23, own block 5): forced {0,5}.
        assert_eq!(sel[1].blocks, vec![0, 5, -1]);
    }

    #[test]
    fn short_context_selects_everything() {
        let c = cfg();
        let n_blocks = 2usize; // fewer blocks than the budget
        let scores = vec![1.0f32, 2.0, 0.5, 3.0];
        let positions = [4u32, 7u32];
        let sel = select_blocks(&scores, 2, n_blocks, &c, &positions).unwrap();
        // Both blocks selected for both queries (k_total = 2).
        assert_eq!(sel[0].blocks, vec![0, 1]);
        assert_eq!(sel[1].blocks, vec![0, 1]);
    }

    #[test]
    fn property_matches_naive_selection() {
        let c = cfg();
        prop("m4 packed topk", 0x70C, 24, |it, rng| {
            let n_blocks = 1 + (it as usize) % 11;
            let s_q = 1 + (it as usize) % 3;
            let k_total = c.topk_blocks.min(n_blocks);
            let mut scores = Vec::with_capacity(s_q * n_blocks);
            for _ in 0..s_q * n_blocks {
                let s = rng.next_f32() * 20.0 - 10.0;
                scores.push(if rng.next_f32() < 0.2 {
                    f32::NEG_INFINITY
                } else {
                    s
                });
            }
            let positions: Vec<u32> = (0..s_q)
                .map(|i| {
                    let span = n_blocks * c.block_size;
                    (span as f32 * (i as f32 + 0.5) / s_q as f32) as u32
                })
                .collect();
            let sel = select_blocks(&scores, s_q, n_blocks, &c, &positions)?;

            for (i, s) in sel.iter().enumerate() {
                let p = positions[i] as usize;
                let own = p / c.block_size;
                // Naive: forced set, then the best remaining by
                // (f16 score desc, block asc).
                let mut forced: Vec<u32> = (0..c.sink_blocks as u32)
                    .chain(own.saturating_sub(c.local_blocks - 1) as u32..=own as u32)
                    .collect();
                forced.sort_unstable();
                forced.dedup();
                let mut cands: Vec<(u16, u32)> = (0..n_blocks as u32)
                    .filter(|&b| !forced.contains(&b))
                    .filter(|&b| scores[i * n_blocks + b as usize] != f32::NEG_INFINITY)
                    .map(|b| (score_to_u16(scores[i * n_blocks + b as usize]), b))
                    .collect();
                // Descending score = ascending !key; ties ascending id.
                cands.sort_by_key(|&(k16, b)| (!k16, b));
                let mut expect: Vec<i32> = forced.iter().map(|&b| b as i32).collect();
                let fill = k_total.saturating_sub(forced.len());
                expect.extend(cands.into_iter().take(fill).map(|(_, b)| b as i32));
                while expect.len() < k_total {
                    expect.push(-1);
                }
                let mut asc = expect.clone();
                asc.sort_unstable();
                assert_eq!(s.blocks, asc, "query {i}: {s:?} vs {asc:?}");
                // Same set in the descending traversal.
                let mut d = s.order_desc.clone();
                d.sort_unstable();
                assert_eq!(d, asc);
            }
            Ok(())
        });
    }

    #[test]
    fn rejects_oversized_and_malformed_inputs() {
        let c = cfg();
        // Block-ID capacity: 65,537 blocks exceeds the u16 space.
        assert!(select_blocks(&[0.0f32; 65_537], 1, 65_537, &c, &[0]).is_err());
        // NaN rejected.
        let mut bad = vec![0.0f32; 4];
        bad[1] = f32::NAN;
        assert!(select_blocks(&bad, 1, 4, &c, &[0]).is_err());
        // Position beyond the block space.
        assert!(select_blocks(&[0.0f32; 4], 1, 4, &c, &[999]).is_err());
        // Length mismatch.
        assert!(select_blocks(&[0.0f32; 5], 1, 4, &c, &[0]).is_err());
        assert!(select_blocks(&[0.0f32; 4], 2, 2, &c, &[0]).is_err());
    }
}
