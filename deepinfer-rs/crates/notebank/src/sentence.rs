//! Sentence segmentation and the B-budget span expansion (App. B.2).
//!
//! The paper forms notes over *sentences*: "We split the observed text at
//! sentence-final punctuation and line breaks, and use the sentence
//! containing the selected window's central token as the initial span. We
//! then expand the span by checking the immediately adjacent sentences, first
//! on the left and then on the right. Each sentence is included only if the
//! expanded span remains within the B-token budget. This process repeats
//! until neither side can be added."
//!
//! Tokenizer-agnostic port contract: the caller reports where sentence
//! boundaries fall — a set of absolute positions `p` such that a sentence
//! ends *after* token `p` ([`SentenceBounds`]) — because what counts as
//! sentence-final punctuation is a tokenizer/model concern, not a memory
//! concern. With no reported boundaries the whole region is one sentence,
//! which degenerates to the paper's own over-`B` fallback: a contiguous
//! `B`-token portion starting at the selected window's start.
//!
//! Two deterministic tie-breaks the paper leaves implicit are pinned here
//! (documented in the crate docs): the highest-scoring **window** resolves
//! ties to the earliest position, and the representative **position** argmax
//! resolves ties to the smallest position.

use deepinfer_core::{ensure, Result};
use std::collections::BTreeSet;

/// The sentence boundary set — absolute context positions `p` where a
/// sentence ends after token `p` (so a boundary at the last token of the
/// context simply closes the final sentence).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SentenceBounds {
    /// Sorted, deduplicated boundary positions.
    breaks: BTreeSet<u32>,
}

impl SentenceBounds {
    /// A boundary set from positions (each `p` means: sentence ends after
    /// token `p`). An empty slice means "no boundaries".
    #[must_use]
    pub fn from_breaks(breaks: &[u32]) -> SentenceBounds {
        SentenceBounds { breaks: breaks.iter().copied().collect() }
    }

    /// Reports one more boundary (absolute position — a sentence ends after
    /// token `p`). Accumulates across [`crate::NoteBank::ingest`] calls; a
    /// boundary already reported is a no-op.
    pub fn report(&mut self, p: u32) {
        self.breaks.insert(p);
    }

    /// Reports many boundaries at once.
    pub fn report_all(&mut self, ps: &[u32]) {
        for &p in ps {
            self.breaks.insert(p);
        }
    }

    /// Reports whether a boundary follows position `p`.
    #[must_use]
    pub fn breaks_after(&self, p: u32) -> bool {
        self.breaks.contains(&p)
    }

    /// The `(start, end_inclusive)` run of the sentence containing `pos`,
    /// searched within `[lo, hi]` (the candidate region — sentences may
    /// extend past it, but the writer never expands outside the region it
    /// saw features for, so the search is clamped to `[lo, hi]`).
    ///
    /// Deterministic and `O(span)`.
    #[must_use]
    pub fn sentence_at(&self, pos: u32, lo: u32, hi: u32) -> (u32, u32) {
        let mut start = pos.max(lo);
        while start > lo && !self.breaks_after(start - 1) {
            start -= 1;
        }
        let mut end = pos.min(hi);
        while end < hi && !self.breaks_after(end) {
            end += 1;
        }
        (start, end)
    }

    /// The maximal contiguous sentence runs intersecting `[lo, hi]`, in
    /// document order — the exclusion machinery's view ("This leaves at most
    /// two candidate regions, one on each side of the excluded text").
    #[must_use]
    pub fn sentences_in(&self, lo: u32, hi: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut t = lo;
        while t <= hi {
            let (s, e) = self.sentence_at(t, lo, hi);
            out.push((s, e));
            t = e + 1;
        }
        out
    }
}

/// The over-`B` fallback of App. B.2: "If the initial sentence alone exceeds
/// `B` tokens, we retain a contiguous `B`-token portion starting at the
/// selected window's start, adjusted to the nearest valid position that
/// keeps the portion entirely within the sentence."
///
/// `window_start` is the absolute start of the selected window and
/// `(s, e)` the sentence's `(start, end_inclusive)` range.
#[must_use]
pub fn clip_long_sentence(window_start: u32, s: u32, e: u32, note_limit: u32) -> (u32, u32) {
    let len = e - s + 1;
    if len <= note_limit {
        return (s, e);
    }
    // Start at the window start, clamped to the latest start that keeps the
    // B-token portion inside the sentence (shifted back, never forward past
    // the window start when the window is already inside).
    let max_start = e + 1 - note_limit;
    let start = window_start.min(max_start).max(s);
    (start, start + note_limit - 1)
}

/// Expands the sentence `(s, e)` to the note budget `note_limit` over the
/// region `[lo, hi]` by adding **whole** adjacent sentences — left first,
/// then right, repeating until neither side fits (App. B.2).
///
/// `window_start` (the selected window's start) is only used by the
/// over-`B` initial-sentence fallback. The span never leaves `[lo, hi]` (a
/// note is built only from tokens the writer has features for).
#[must_use]
pub fn expand_span(
    bounds: &SentenceBounds,
    s: u32,
    e: u32,
    window_start: u32,
    lo: u32,
    hi: u32,
    note_limit: u32,
) -> (u32, u32) {
    let (mut start, mut end) = (s, e);
    if end - start + 1 > note_limit {
        // Over-budget initial sentence: the contiguous fallback.
        return clip_long_sentence(window_start, s, e, note_limit);
    }
    let sentences = bounds.sentences_in(lo, hi);
    // Index of the initial sentence within the region's sentence list.
    let idx = sentences.iter().position(|&(a, b)| a == start && b == end);
    let mut left = idx.unwrap_or(0);
    let mut right = idx.map(|i| i + 1).unwrap_or(sentences.len());
    loop {
        let mut grew = false;
        // First on the left … (each check sees the span *after* the previous
        // addition — "the expanded span remains within the B-token budget").
        if left > 0 {
            let (a, b) = sentences[left - 1];
            let add = b - a + 1;
            if end - start + 1 + add <= note_limit {
                start = a;
                left -= 1;
                grew = true;
            }
        }
        // … then on the right.
        if right < sentences.len() {
            let (a, b) = sentences[right];
            let add = b - a + 1;
            if end - start + 1 + add <= note_limit {
                end = b;
                right += 1;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    (start, end)
}

/// Validates that a `SentenceBounds` set used for the positions `[lo, hi]`
/// carries no boundary outside the seen range (a caller bug — boundaries are
/// absolute positions and must be reported for the tokens that exist).
///
/// # Errors
/// [`Error::OutOfRange`](deepinfer_core::Error::OutOfRange) on an
/// out-of-range boundary.
pub fn validate_bounds(bounds: &SentenceBounds, lo: u32, hi: u32) -> Result<()> {
    if let Some(&first) = bounds.breaks.iter().next() {
        ensure!(
            first <= hi && (lo == 0 || first >= lo.saturating_sub(1)),
            OutOfRange,
            "sentence boundary {first} lies outside the seen range [{lo}, {hi}]"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(rs: &[u32]) -> SentenceBounds {
        SentenceBounds::from_breaks(rs)
    }

    #[test]
    fn sentence_at_splits_on_boundaries() {
        let b = bounds(&[4, 9]);
        // Region [0, 14]: sentences [0,4], [5,9], [10,14].
        assert_eq!(b.sentences_in(0, 14), vec![(0, 4), (5, 9), (10, 14)]);
        assert_eq!(b.sentence_at(7, 0, 14), (5, 9));
        assert_eq!(b.sentence_at(0, 0, 14), (0, 4));
        assert_eq!(b.sentence_at(14, 0, 14), (10, 14));
        // Clamped search: a sentence extending past the region edge.
        assert_eq!(b.sentence_at(12, 10, 11), (10, 11));
    }

    #[test]
    fn no_bounds_is_one_sentence() {
        let b = SentenceBounds::from_breaks(&[]);
        assert_eq!(b.sentences_in(0, 63), vec![(0, 63)]);
        assert_eq!(b.sentence_at(30, 0, 63), (0, 63));
    }

    #[test]
    fn expansion_adds_left_then_right_within_budget() {
        // Sentences of length 5 (|s| = 2 + 1 + 2 below); region [0, 29].
        let b = bounds(&[4, 9, 14, 19, 24]);
        let sentences = b.sentences_in(0, 29);
        assert_eq!(sentences, vec![(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29)]);
        // Start from sentence (10,14): B = 16 → left (5,9) fits (5+5=10 ≤
        // 16), right (15,19) fits (10+5=15 ≤ 16); next left (0,4) does not
        // (15+5=20 > 16), next right neither → (5,19).
        assert_eq!(expand_span(&b, 10, 14, 10, 0, 29, 16), (5, 19));
    }

    #[test]
    fn expansion_stops_when_a_side_does_not_fit_and_continues_the_other() {
        let b = bounds(&[4, 9, 14, 19, 24]);
        // Start from (5,9) with B = 10: left (0,4) fits (5+5=10 ≤ 10),
        // right (10,14) does not (10+5=15 > 10) → (0, 9). Neither side fits
        // afterwards.
        assert_eq!(expand_span(&b, 5, 9, 5, 0, 29, 10), (0, 9));
    }

    #[test]
    fn over_budget_sentence_takes_contiguous_window_from_window_start() {
        // One 100-token sentence (no bounds), B = 16, window at 20 → [20, 35].
        assert_eq!(clip_long_sentence(20, 0, 99, 16), (20, 35));
        // Window near the end: shifted back to stay inside the sentence.
        assert_eq!(clip_long_sentence(90, 0, 99, 16), (84, 99));
        // Window at the very end.
        assert_eq!(clip_long_sentence(99, 0, 99, 16), (84, 99));
        // Exactly-B sentence is kept whole.
        assert_eq!(clip_long_sentence(0, 0, 15, 16), (0, 15));
    }

    #[test]
    fn expand_span_delegates_the_long_sentence_fallback() {
        let b = SentenceBounds::from_breaks(&[]);
        // The initial "sentence" is the whole 64-token region with B = 16:
        // the fallback keeps 16 tokens starting at the window start (20).
        assert_eq!(expand_span(&b, 0, 63, 20, 0, 63, 16), (20, 35));
    }

    #[test]
    fn boundary_validation_rejects_future_positions() {
        let b = bounds(&[100]);
        assert!(validate_bounds(&b, 0, 63).is_err());
        assert!(validate_bounds(&bounds(&[63]), 0, 63).is_ok());
    }
}
