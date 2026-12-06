//! The writer — question-independent span selection and address construction
//! (§3.2 "Write (top-W)", App. B.2, Eq. 3–4).
//!
//! One write operation per **completed** `C`-token chunk, over the candidate
//! region = the chunk extended with the last `tail_len` tokens of the
//! preceding chunk (their scores and query features kept from their original
//! chunk — App. B.2):
//!
//! 1. **Window** — sliding `window_len`-token windows scored by summed
//!    channel-averaged distinctiveness; the highest-scoring window wins
//!    (ties to the earliest window — the paper does not pin this; the choice
//!    is pinned here and in the crate docs). A region shorter than the
//!    window scores as a single whole-region window.
//! 2. **Sentence** — the sentence containing the window's central token
//!    (`window_len/2` within the window, floor — the even-length choice),
//!    clamped to the region (a note is built only from tokens with features),
//!    expanded with whole adjacent sentences, left first then right, while
//!    the span stays within `B` tokens (App. B.2's sentence rules, including
//!    the contiguous-`B` fallback for an over-budget sentence).
//! 3. **Repeat for `W = 2`** — every sentence overlapping the first note is
//!    excluded (an entire sentence even when only part of it is covered),
//!    which leaves at most two candidate regions on either side; the
//!    highest-scoring window across them seeds the second note, built by the
//!    same procedure **inside that region** — so the two notes of one write
//!    never overlap (notes from different write operations may).
//! 4. **Address** — per layer-head channel, the representative position is
//!    the argmax of the per-channel distinctiveness within the span (Eq. 4;
//!    ties to the smallest position — pinned), and the address is that
//!    position's **compact query**, rounded to BF16 unnormalised (App. B.3).

use deepinfer_core::{ensure, Result};

use crate::bank::{Note, NoteArchive};
use crate::compact::CompactMap;
use crate::config::NoteBankConfig;
use crate::features::WriteFeatures;
use crate::sentence::{expand_span, SentenceBounds};

/// One region token with everything the write operation needs: the absolute
/// position, the original token ID, the channel-averaged distinctiveness,
/// the per-channel distinctiveness, and the compacted per-channel queries.
#[derive(Debug, Clone)]
pub(crate) struct RegionTok {
    /// The token's absolute context position.
    pub pos: u32,
    /// The original token ID.
    pub token: u32,
    /// The channel-averaged distinctiveness `d_t` (window scoring).
    pub d_avg: f32,
    /// `[channels]` — the per-channel distinctiveness (Eq. 4's argmax).
    pub d_ch: Vec<f32>,
    /// `[channels * address_dim]` — the compacted queries (address material).
    pub compacted: Vec<f32>,
}

/// Converts one completed chunk (its features and tokens) into region
/// tokens. `start` is the chunk's absolute start position.
pub(crate) fn region_toks(
    wf: &WriteFeatures,
    tokens: &[u32],
    start: u32,
    channels: usize,
    address_dim: usize,
) -> Result<Vec<RegionTok>> {
    ensure!(
        wf.d_avg.len() == tokens.len(),
        DimensionMismatch,
        "write features cover {} tokens but {} were supplied",
        tokens.len(),
        wf.d_avg.len()
    );
    let mut out = Vec::with_capacity(tokens.len());
    for (t, (&token, &d_avg)) in tokens.iter().zip(wf.d_avg.iter()).enumerate() {
        let d_ch = (0..channels).map(|ch| wf.d_channel[ch][t]).collect();
        let mut compacted = Vec::with_capacity(channels * address_dim);
        for ch in 0..channels {
            compacted.extend_from_slice(&wf.compacted[ch][t * address_dim..(t + 1) * address_dim]);
        }
        out.push(RegionTok { pos: start + t as u32, token, d_avg, d_ch, compacted });
    }
    Ok(out)
}

/// Retains the last `tail_len` region tokens of a completed chunk (their
/// scores and query features are carried into the next write operation
/// unchanged — App. B.2).
pub(crate) fn rolling_tail(chunk: &[RegionTok], tail_len: usize) -> Vec<RegionTok> {
    let keep = tail_len.min(chunk.len());
    chunk[chunk.len() - keep..].to_vec()
}

/// The highest-scoring window over the region-index range `[lo, hi]`
/// (inclusive); ties resolve to the earliest window. Returns
/// `(start_index, length)`.
fn best_window(region: &[RegionTok], lo: usize, hi: usize, window_len: usize) -> (usize, usize) {
    let len = hi - lo + 1;
    let w = window_len.min(len);
    if w == len {
        return (lo, w);
    }
    let mut best_start = lo;
    let mut best_score = f32::NEG_INFINITY;
    for start in lo..=hi + 1 - w {
        let mut score = 0.0f32;
        for tok in &region[start..start + w] {
            score += tok.d_avg;
        }
        if score > best_score {
            best_score = score;
            best_start = start;
        }
    }
    (best_start, w)
}

/// Assembles one note over the absolute span `[s, e]`: the original token
/// IDs plus the per-channel addresses (argmax-distinctiveness position,
/// compact query, BF16 — Eq. 4 with App. B.3's storage).
fn make_note(region: &[RegionTok], s: u32, e: u32, insertion: u32, channels: usize, address_dim: usize) -> Note {
    let toks: Vec<&RegionTok> = region.iter().filter(|t| t.pos >= s && t.pos <= e).collect();
    debug_assert_eq!(toks.len() as u32, e - s + 1, "the span is contiguous inside the region");
    let mut addresses = Vec::with_capacity(channels);
    for ch in 0..channels {
        // The representative position: argmax of the per-channel score,
        // ties to the smallest position (pinned determinism).
        let mut best = 0usize;
        let mut best_d = f32::NEG_INFINITY;
        for (i, t) in toks.iter().enumerate() {
            if t.d_ch[ch] > best_d {
                best_d = t.d_ch[ch];
                best = i;
            }
        }
        let row = &toks[best].compacted[ch * address_dim..(ch + 1) * address_dim];
        addresses.push(CompactMap::to_bf16(row));
    }
    Note { token_ids: toks.iter().map(|t| t.token).collect(), start: s, insertion, addresses }
}

/// One write operation: selects up to `W` notes over the region (the
/// completed chunk extended with the retained tail) and pushes them onto the
/// archive in selection order. Returns the number of notes written.
///
/// # Errors
/// Propagates the archive's capacity guard.
pub(crate) fn write_notes(
    region: &[RegionTok],
    bounds: &SentenceBounds,
    config: &NoteBankConfig,
    archive: &mut NoteArchive,
    insertion_base: u32,
) -> Result<usize> {
    if region.is_empty() {
        return Ok(0);
    }
    let (note, span) = build_note(region, bounds, config, 0, region.len() - 1, insertion_base);
    archive.push(note)?;
    let mut written = 1;
    if config.write_budget > 1 {
        // Exclude every sentence overlapping the first note — an entire
        // sentence even when only part of it is covered (App. B.2).
        let lo = region[0].pos;
        let hi = region[region.len() - 1].pos;
        let excluded: std::collections::BTreeSet<u32> = bounds
            .sentences_in(lo, hi)
            .into_iter()
            .filter(|&(a, b)| a <= span.1 && b >= span.0)
            .flat_map(|(a, b)| a..=b)
            .collect();
        // The remaining positions form at most two contiguous candidate
        // regions, one on each side of the excluded text.
        let mut run: Option<(usize, usize)> = None;
        let mut best: Option<(f32, usize, usize)> = None; // (window score, run lo, run hi)
        for (i, tok) in region.iter().enumerate() {
            if excluded.contains(&tok.pos) {
                if let Some(r) = run.take() {
                    consider_run(region, r.0, r.1, config, &mut best);
                }
            } else if let Some(r) = run.as_mut() {
                r.1 = i;
            } else {
                run = Some((i, i));
            }
        }
        if let Some(r) = run {
            consider_run(region, r.0, r.1, config, &mut best);
        }
        if let Some((_, rlo, rhi)) = best {
            let (note2, _) = build_note(region, bounds, config, rlo, rhi, insertion_base + 1);
            archive.push(note2)?;
            written += 1;
        }
    }
    Ok(written)
}

/// Scores one candidate run (its best window) into the running best —
/// ties resolve to the earliest run (pinned determinism).
fn consider_run(
    region: &[RegionTok],
    lo: usize,
    hi: usize,
    config: &NoteBankConfig,
    best: &mut Option<(f32, usize, usize)>,
) {
    let (start, w) = best_window(region, lo, hi, config.window_len);
    let score: f32 = region[start..start + w].iter().map(|t| t.d_avg).sum();
    match *best {
        Some((bs, _, _)) if score <= bs => {}
        _ => *best = Some((score, lo, hi)),
    }
}

/// Builds one note over the region-index range `[lo, hi]`: the best window,
/// the sentence at its central token, sentence expansion within `B`, and the
/// per-channel address assembly.
fn build_note(
    region: &[RegionTok],
    bounds: &SentenceBounds,
    config: &NoteBankConfig,
    lo: usize,
    hi: usize,
    insertion: u32,
) -> (Note, (u32, u32)) {
    let (w_start, w_len) = best_window(region, lo, hi, config.window_len);
    let window_start_abs = region[w_start].pos;
    let central_abs = region[w_start + w_len / 2].pos;
    let region_lo = region[lo].pos;
    let region_hi = region[hi].pos;
    let (s, e) = bounds.sentence_at(central_abs, region_lo, region_hi);
    let (s, e) = expand_span(bounds, s, e, window_start_abs, region_lo, region_hi, config.note_limit as u32);
    (make_note(region, s, e, insertion, config.channels, config.address_dim), (s, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok_config() -> NoteBankConfig {
        // Small geometry: chunk 8, window 4, tail 3, B = 6, W = 2, dρ = 2,
        // 2 channels, query dim 4.
        NoteBankConfig {
            chunk_size: 8,
            write_budget: 2,
            note_limit: 6,
            window_len: 4,
            tail_len: 3,
            address_dim: 2,
            channels: 2,
            query_dim: 4,
            retrieve_top_r: 2,
            seed: 11,
            max_notes: 64,
        }
    }

    fn rtok(pos: u32, token: u32, d: f32) -> RegionTok {
        RegionTok {
            pos,
            token,
            d_avg: d,
            d_ch: vec![d, 1.0 - d], // channel 0 ascends with d, channel 1 descends
            compacted: vec![(pos as f32) / 8.0, (token as f32) / 8.0, 100.0 + pos as f32, 200.0 + token as f32],
        }
    }

    fn region(dists: &[f32], start: u32) -> Vec<RegionTok> {
        dists.iter().enumerate().map(|(i, &d)| rtok(start + i as u32, 1000 + start + i as u32, d)).collect()
    }

    #[test]
    fn window_picks_the_highest_sum_ties_earliest() {
        let cfg = tok_config();
        let r = region(&[0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1], 0);
        // Best 4-windows sum to 2.0 at starts 2, 3 and 4 — the earliest wins.
        let (start, len) = best_window(&r, 0, 7, 4);
        assert_eq!((start, len), (2, 4));
        // Ties resolve to the earliest window.
        let r = region(&[0.5; 8], 0);
        let (start, _) = best_window(&r, 0, 7, 4);
        assert_eq!(start, 0);
        // A region shorter than the window: one whole-region window.
        let r = region(&[0.5; 3], 0);
        assert_eq!(best_window(&r, 0, 2, 4), (0, 3));
        assert_eq!(cfg.window_len, 4);
    }

    #[test]
    fn one_note_per_write_when_the_span_covers_the_region() {
        let cfg = tok_config();
        // No sentence boundaries: the whole 8-token region is one sentence of
        // length 8 > B = 6 → the contiguous fallback takes 6 tokens from the
        // window start; the entire region is one excluded sentence, so no
        // second candidate run exists.
        let r = region(&[0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1], 0);
        let bounds = SentenceBounds::from_breaks(&[]);
        let mut archive = NoteArchive::new(&cfg);
        let written = write_notes(&r, &bounds, &cfg, &mut archive, 0).unwrap();
        assert_eq!(written, 1);
        let n = &archive.notes()[0];
        // The best window starts at pos 1; the single over-budget sentence
        // (8 > B = 6) clips to 6 tokens from the window start → [1, 6].
        assert_eq!(n.token_ids, vec![1001, 1002, 1003, 1004, 1005, 1006]);
        assert_eq!(n.start, 1);
        assert_eq!(n.insertion, 0);
    }

    #[test]
    fn two_notes_never_overlap_and_respect_the_budget() {
        let cfg = tok_config();
        // Two 4-token sentences (breaks at 3 and 7); distinctive peaks in
        // each; B = 6 keeps each note at its own sentence (expansion of the
        // neighbour would exceed B: 4 + 4 = 8 > 6).
        let r = region(&[0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1], 0);
        let bounds = SentenceBounds::from_breaks(&[3, 7]);
        let mut archive = NoteArchive::new(&cfg);
        let written = write_notes(&r, &bounds, &cfg, &mut archive, 0).unwrap();
        assert_eq!(written, 2);
        let (a, b) = (&archive.notes()[0], &archive.notes()[1]);
        assert!(a.end() < b.start || b.end() < a.start, "notes of one write must not overlap");
        assert!(a.len() <= 6 && b.len() <= 6);
        // All windows tie at 2.0, so the earliest window [0, 4) seeds note 1:
        // central pos 2 → sentence [0, 3] (4 tokens, the neighbour would
        // exceed B = 6); note 2 covers the remaining sentence [4, 7].
        assert_eq!(a.token_ids, vec![1000, 1001, 1002, 1003]);
        assert_eq!(b.token_ids, vec![1004, 1005, 1006, 1007]);
    }

    #[test]
    fn addresses_use_the_argmax_channel_position_and_bf16() {
        let cfg = tok_config();
        let r = region(&[0.1, 0.9, 0.1], 0);
        let bounds = SentenceBounds::from_breaks(&[]);
        let mut archive = NoteArchive::new(&cfg);
        write_notes(&r, &bounds, &cfg, &mut archive, 5).unwrap();
        let n = &archive.notes()[0];
        // Channel 0's scores ascend with d: the representative is the peak
        // (pos 1); channel 1's scores descend: the representative is pos 0
        // (ties to the smallest position). The stored address is the BF16
        // of the compacted rows at those positions (channel-major).
        assert_eq!(n.address(0), CompactMap::to_bf16(&[1.0 / 8.0, 1001.0 / 8.0]));
        assert_eq!(n.address(1), CompactMap::to_bf16(&[100.0, 1200.0]));
        assert_eq!(n.insertion, 5);
    }

    #[test]
    fn rolling_tail_keeps_the_last_tokens_with_their_features() {
        let cfg = tok_config();
        let wf_tokens = 8;
        let mut wf = WriteFeatures {
            d_channel: vec![vec![0.0; wf_tokens]; 2],
            d_avg: vec![0.0; wf_tokens],
            compacted: vec![vec![0.0; wf_tokens * 2]; 2],
        };
        for t in 0..wf_tokens {
            wf.d_avg[t] = t as f32;
            wf.compacted[0][t * 2] = 10.0 + t as f32;
        }
        let tokens: Vec<u32> = (0..wf_tokens as u32).collect();
        let toks = region_toks(&wf, &tokens, 32, 2, 2).unwrap();
        assert_eq!(toks[0].pos, 32);
        let tail = rolling_tail(&toks, cfg.tail_len);
        assert_eq!(tail.len(), 3);
        assert_eq!(tail.iter().map(|t| t.pos).collect::<Vec<_>>(), vec![37, 38, 39]);
        assert_eq!(tail[0].compacted[0], 10.0 + 5.0); // the features travel with the token
        let empty = rolling_tail(&toks, 0);
        assert!(empty.is_empty());
    }

    #[test]
    fn empty_region_writes_nothing() {
        let cfg = tok_config();
        let bounds = SentenceBounds::from_breaks(&[]);
        let mut archive = NoteArchive::new(&cfg);
        assert_eq!(write_notes(&[], &bounds, &cfg, &mut archive, 0).unwrap(), 0);
        assert!(archive.is_empty());
    }
}
