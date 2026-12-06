//! The addressing stage — question-conditioned retrieval by native-feature
//! voting (§3.2 "Addressing (top-R)", Eq. 5).
//!
//! The question is processed from a **copy** of the retained inference state
//! (the copy is discarded after retrieval); its compact query features
//! `u^{l,h}_τ = compact(q_τ^{l,h})` score every archived note per channel by
//! the maximum cosine similarity with the note's address (ColBERT-style late
//! interaction):
//!
//! * both sides are BF16-stored; at match time they are cast to FP32 and
//!   ℓ2-normalised before the cosine (App. B.3);
//! * each of the `J` layer-head channels votes for its highest-scoring note
//!   (ties to the smallest note index — pinned);
//! * up to `R` notes with the most votes are retrieved, ties preferring
//!   **earlier-inserted** notes (§3.2 — pinned);
//! * the retrieved notes' token IDs are concatenated in original document
//!   order (by starting position) to form the replay sequence.
//!
//! An empty archive retrieves nothing — zero replay tokens (Alg. 1's
//! `if |NB| > 0` guard).

use deepinfer_core::math::dot;
use deepinfer_core::{ensure, Result};

use crate::bank::NoteArchive;
use crate::compact::CompactMap;
use crate::config::NoteBankConfig;

/// The question-side compact query features of one forward pass over the
/// question, from the retained state copy — `[channels][positions·dρ]`,
/// BF16-rounded exactly like the stored addresses (App. B.3).
#[derive(Debug, Clone, PartialEq)]
pub struct QuestionFeatures {
    /// `[channels][positions * address_dim]` — compacted queries, BF16.
    pub compacted: Vec<Vec<u16>>,
    /// The number of question positions.
    pub positions: usize,
}

impl QuestionFeatures {
    /// `u^{ch}_τ` — the BF16 compact query of one channel and position.
    #[must_use]
    pub fn u(&self, ch: usize, tau: usize, address_dim: usize) -> &[u16] {
        let lo = tau * address_dim;
        &self.compacted[ch][lo..lo + address_dim]
    }

    /// Compacts the question's native features through the fixed map and
    /// rounds to BF16 — the addressing stage's question representation
    /// (`u = compact(q_Q)`, App. B.3: stored BF16 exactly like the note
    /// addresses).
    ///
    /// # Errors
    /// Propagates [`ChunkFeatures::validate`] and
    /// [`CompactMap::compact_into`]; [`Error::DimensionMismatch`] when the
    /// features' geometry disagrees with the configuration.
    pub fn from_native(
        features: &crate::features::ChunkFeatures,
        compact: &CompactMap,
        config: &NoteBankConfig,
    ) -> Result<QuestionFeatures> {
        features.validate(config.channels)?;
        let positions = features.tokens;
        let d_rho = config.address_dim;
        let mut compacted = vec![Vec::with_capacity(positions * d_rho); config.channels];
        for ch in 0..config.channels {
            let mut row = Vec::with_capacity(positions * d_rho);
            for tau in 0..positions {
                let mut buf = vec![0.0f32; d_rho];
                compact.compact_into(features.query(ch, tau), ch, &mut buf)?;
                let bf16 = CompactMap::to_bf16(&buf);
                row.extend_from_slice(&bf16);
            }
            compacted[ch] = row;
        }
        Ok(QuestionFeatures { compacted, positions })
    }
}

/// Rounds one channel's compacted queries (the backbone's native queries
/// passed through [`CompactMap::compact_into`]) into BF16 storage.
///
/// # Errors
/// [`Error::DimensionMismatch`] when the buffer is not `positions · dρ`.
pub fn bf16_compact_queries(compacted: &[f32], positions: usize, address_dim: usize) -> Result<Vec<u16>> {
    ensure!(
        compacted.len() == positions * address_dim,
        DimensionMismatch,
        "compacted query buffer must hold {positions}×{address_dim} (got {})",
        compacted.len()
    );
    Ok(CompactMap::to_bf16(compacted))
}

/// The cosine of two BF16-stored vectors: cast to FP32, ℓ2-normalise, dot
/// (App. B.3's match-time protocol). Zero vectors score 0 (a degenerate
/// address can never win a channel against a non-degenerate one).
#[must_use]
pub fn bf16_cosine(a: &[u16], b: &[u16]) -> f32 {
    let a = CompactMap::from_bf16(a);
    let b = CompactMap::from_bf16(b);
    let na = dot(&a, &a).sqrt();
    let nb = dot(&b, &b).sqrt();
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot(&a, &b) / (na * nb)
}

/// The retrieval result: the chosen note indices (insertion order) and the
/// replay sequence (document order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Retrieval {
    /// The archived notes chosen by the vote, in insertion order.
    pub note_indices: Vec<usize>,
    /// The replay sequence `R` — the chosen notes' token IDs concatenated in
    /// original document order.
    pub replay: Vec<u32>,
}

/// Addresses the archive with the question's features (Eq. 5): per-channel
/// max-cosine scoring, one vote per channel, top-`R` by votes with
/// earlier-inserted preference, document-order replay.
///
/// # Errors
/// [`Error::OutOfRange`] when the question features' geometry disagrees with
/// the configuration, or a note index is out of range (a caller bug).
pub fn address_archive(
    question: &QuestionFeatures,
    archive: &NoteArchive,
    config: &NoteBankConfig,
) -> Result<Retrieval> {
    let channels = config.channels;
    let d_rho = config.address_dim;
    ensure!(
        question.compacted.len() == channels,
        DimensionMismatch,
        "question features must cover {channels} channels (got {})",
        question.compacted.len()
    );
    for (ch, row) in question.compacted.iter().enumerate() {
        ensure!(
            row.len() == question.positions * d_rho,
            DimensionMismatch,
            "question channel {ch} holds {} values, expected {}×{d_rho}",
            row.len(),
            question.positions
        );
    }
    if archive.is_empty() || config.retrieve_top_r == 0 || question.positions == 0 {
        return Ok(Retrieval { note_indices: Vec::new(), replay: Vec::new() });
    }
    // One vote per channel: the argmax-scoring note (ties to the smallest
    // note index).
    let n = archive.len();
    let mut votes = vec![0u32; n];
    for ch in 0..channels {
        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (i, note) in archive.notes().iter().enumerate() {
            let addr = note.address(ch);
            let mut s = f32::NEG_INFINITY;
            for tau in 0..question.positions {
                let u = question.u(ch, tau, d_rho);
                let c = bf16_cosine(u, addr);
                if c > s {
                    s = c;
                }
            }
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        votes[best_i] += 1;
    }
    // Top-R by votes, ties preferring earlier-inserted notes (§3.2): a
    // stable sort on (votes desc, index asc) over the index order.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| votes[b].cmp(&votes[a]).then(a.cmp(&b)));
    order.truncate(config.retrieve_top_r.min(n));
    let mut note_indices = order;
    note_indices.sort_unstable();
    let replay = archive.replay_sequence(&note_indices)?;
    Ok(Retrieval { note_indices, replay })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::Note;

    fn cfg(channels: usize, r: usize) -> NoteBankConfig {
        NoteBankConfig { channels, address_dim: 2, retrieve_top_r: r, ..NoteBankConfig::gdn_default(channels, 8) }
    }

    fn note(start: u32, addr0: &[u16], addr1: &[u16]) -> Note {
        Note {
            token_ids: vec![start + 1, start + 2],
            start,
            insertion: 0,
            addresses: vec![addr0.to_vec(), addr1.to_vec()],
        }
    }

    fn question(ch0: &[u16], ch1: &[u16]) -> QuestionFeatures {
        QuestionFeatures { compacted: vec![ch0.to_vec(), ch1.to_vec()], positions: 1 }
    }

    fn archive_with(notes: Vec<Note>) -> NoteArchive {
        let mut a = NoteArchive::new(&cfg(2, 2));
        for (i, mut n) in notes.into_iter().enumerate() {
            n.insertion = i as u32;
            a.push(n).unwrap();
        }
        a
    }

    fn east(a: f32) -> Vec<u16> {
        CompactMap::to_bf16(&[a, 0.0])
    }
    fn north(a: f32) -> Vec<u16> {
        CompactMap::to_bf16(&[0.0, a])
    }

    #[test]
    fn channels_vote_and_top_r_takes_the_majority() {
        // Note A (start 0) sits east; note B (start 10) sits north.
        // Channel 0's query points east, channel 1's points north: a 1–1
        // tie prefers the earlier-inserted note (A).
        let a = archive_with(vec![note(0, &east(1.0), &north(1.0)), note(10, &north(1.0), &east(1.0))]);
        let q = question(&east(1.0), &north(1.0));
        let r = address_archive(&q, &a, &cfg(2, 1)).unwrap();
        assert_eq!(r.note_indices, vec![0]);
        let r2 = address_archive(&q, &a, &cfg(2, 2)).unwrap();
        assert_eq!(r2.note_indices, vec![0, 1]);
    }

    #[test]
    fn votes_decide_and_ties_prefer_earlier_insertion() {
        // Both channels point north → note B gets 2 votes and wins despite
        // being inserted later.
        let a = archive_with(vec![note(0, &east(1.0), &east(1.0)), note(10, &north(1.0), &north(1.0))]);
        let q = question(&north(1.0), &north(1.0));
        let r = address_archive(&q, &a, &cfg(2, 1)).unwrap();
        assert_eq!(r.note_indices, vec![1]);
        // A 1–1 vote tie prefers the earlier-inserted note (index 0).
        let q = question(&east(1.0), &north(1.0));
        let r = address_archive(&q, &a, &cfg(2, 1)).unwrap();
        assert_eq!(r.note_indices, vec![0]);
    }

    #[test]
    fn replay_is_document_ordered_across_insertions() {
        // Insertion order A(30) B(10) C(20); R = 3 → document order 10,20,30.
        let a = archive_with(vec![
            note(30, &east(1.0), &east(1.0)),
            note(10, &east(1.0), &east(1.0)),
            note(20, &east(1.0), &east(1.0)),
        ]);
        let q = question(&east(1.0), &east(1.0));
        let r = address_archive(&q, &a, &cfg(2, 3)).unwrap();
        assert_eq!(r.note_indices, vec![0, 1, 2]);
        assert_eq!(r.replay, vec![11, 12, 21, 22, 31, 32]);
    }

    #[test]
    fn empty_archive_or_zero_r_or_empty_question_is_a_no_op() {
        let empty = archive_with(vec![]);
        let q = question(&east(1.0), &east(1.0));
        let r = address_archive(&q, &empty, &cfg(2, 2)).unwrap();
        assert!(r.note_indices.is_empty() && r.replay.is_empty());
        let a = archive_with(vec![note(0, &east(1.0), &east(1.0))]);
        let r = address_archive(&q, &a, &cfg(2, 0)).unwrap();
        assert!(r.note_indices.is_empty());
        let q0 = QuestionFeatures { compacted: vec![Vec::new(), Vec::new()], positions: 0 };
        let r = address_archive(&q0, &a, &cfg(2, 2)).unwrap();
        assert!(r.note_indices.is_empty());
    }

    #[test]
    fn cosine_handles_bf16_storage_and_zero_vectors() {
        // Identical directions score 1.
        assert!((bf16_cosine(&east(3.0), &east(7.0)) - 1.0).abs() < 1e-3);
        // Orthogonal directions score 0.
        assert!(bf16_cosine(&east(3.0), &north(3.0)).abs() < 1e-3);
        // A zero vector can never win (degenerate).
        assert_eq!(bf16_cosine(&[0, 0], &north(1.0)), 0.0);
        assert!((bf16_cosine(&east(1.0), &east(-1.0)) + 1.0).abs() < 1e-3);
    }

    #[test]
    fn geometry_mismatches_are_rejected() {
        let a = archive_with(vec![note(0, &east(1.0), &east(1.0))]);
        let bad = QuestionFeatures { compacted: vec![Vec::new()], positions: 1 };
        assert!(address_archive(&bad, &a, &cfg(2, 1)).is_err());
        let bad2 = question(&east(1.0), &east(1.0));
        let mut wrong_cfg = cfg(3, 1); // 3 channels vs 2 in the features
        wrong_cfg.address_dim = 2;
        assert!(address_archive(&bad2, &a, &wrong_cfg).is_err());
    }
}
