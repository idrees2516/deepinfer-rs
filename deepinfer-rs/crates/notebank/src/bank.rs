//! The note archive — the sparse episodic memory (Eq. 2, Eq. 7).
//!
//! Each note holds the **original token IDs** of its span and one compact
//! BF16 address per indexed layer-head channel:
//!
//! * `Storage_NB = O(N_T · (B + J·dρ))` (Eq. 7) — archived text persists
//!   independently of the backbone's state updates;
//! * the address bank is the GPU-resident part (BF16, unnormalised);
//!   the token IDs and span metadata are the CPU-resident part (App. C.7's
//!   split accounting: 24.4 MiB + ~1.0 MiB for the 1M-token GDN run);
//! * insertion order is preserved separately from document order — vote
//!   ties prefer **earlier-inserted** notes (§3.2) while replay concatenates
//!   in **document** order, and within one write operation the two orders can
//!   differ (the second note may sit left of the first).

use deepinfer_core::{ensure, Result};

use crate::config::NoteBankConfig;

/// One archived note: the original token IDs `z_i` of its span, the span's
/// absolute start position, its insertion index, and the per-channel compact
/// addresses `A_i = {ρ_i^{l,h}}` (Eq. 2 / Eq. 4).
#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    /// The span's original token IDs (at most `B` of them).
    pub token_ids: Vec<u32>,
    /// The span's absolute start position in the context (document order).
    pub start: u32,
    /// The archive-wide insertion index (vote-tie preference, §3.2).
    pub insertion: u32,
    /// `[channels][address_dim]` — compact native-query addresses, BF16,
    /// unnormalised (App. B.3).
    pub addresses: Vec<Vec<u16>>,
}

impl Note {
    /// The span's end position (inclusive).
    #[must_use]
    pub fn end(&self) -> u32 {
        self.start + self.token_ids.len() as u32 - 1
    }

    /// The note's length in tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.token_ids.len()
    }

    /// Whether the note is empty (never true for an archived note).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    /// The address of one channel (the BF16 compact query at the channel's
    /// representative position).
    #[must_use]
    pub fn address(&self, channel: usize) -> &[u16] {
        &self.addresses[channel]
    }
}

/// The archive — `NB^T = {(z_i, A_i)}` (Eq. 2), with the capacity guard.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NoteArchive {
    notes: Vec<Note>,
    max_notes: usize,
}

impl NoteArchive {
    /// An empty archive bounded by the configuration's `max_notes`.
    #[must_use]
    pub fn new(config: &NoteBankConfig) -> NoteArchive {
        NoteArchive { notes: Vec::new(), max_notes: config.max_notes }
    }

    /// Pushes a note (the caller is the writer, which owns the insertion
    /// index; the archive enforces only the capacity guard).
    ///
    /// # Errors
    /// [`Error::CapacityExceeded`] when the archive would outgrow
    /// `max_notes` (the DoS guard — the paper's 1M-token GDN run holds
    /// 3 906 notes against this crate's 65 536 default).
    pub fn push(&mut self, note: Note) -> Result<()> {
        ensure!(self.notes.len() < self.max_notes, CapacityExceeded, "note archive is full ({})", self.max_notes);
        self.notes.push(note);
        Ok(())
    }

    /// The archived notes, in insertion order.
    #[must_use]
    pub fn notes(&self) -> &[Note] {
        &self.notes
    }

    /// The number of archived notes `N_T`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.notes.len()
    }

    /// Whether the archive is empty (`R` retrieval of an empty archive is a
    /// no-op — zero replay tokens).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    /// GPU-resident address-bank bytes: `N_T · J · dρ · 2` (BF16,
    /// unnormalised — App. C.7).
    #[must_use]
    pub fn address_bank_bytes(&self, channels: usize, address_dim: usize) -> usize {
        self.notes.len() * channels * address_dim * 2
    }

    /// CPU-resident bytes: the archived token IDs (`Σ|z_i| · 4`) plus the
    /// per-note span metadata (`start` + `insertion`, 8 B per note).
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        self.notes.iter().map(|n| n.token_ids.len() * 4 + 8).sum()
    }

    /// The full persistent storage of the archive — the reference for
    /// Eq. 7's `O(N_T (B + J dρ))` and App. C.7's accounting.
    #[must_use]
    pub fn storage_bytes(&self, channels: usize, address_dim: usize) -> usize {
        self.address_bank_bytes(channels, address_dim) + self.host_bytes()
    }

    /// The replay sequence for a chosen selection of note indices: their
    /// token IDs concatenated in original document order (§3.2 — "determined
    /// by each note's starting token position").
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on an index past the archive end.
    pub fn replay_sequence(&self, indices: &[usize]) -> Result<Vec<u32>> {
        ensure!(indices.iter().all(|&i| i < self.notes.len()), OutOfRange, "note index out of range");
        let mut chosen: Vec<&Note> = indices.iter().map(|&i| &self.notes[i]).collect();
        chosen.sort_unstable_by_key(|n| n.start);
        Ok(chosen.iter().flat_map(|n| n.token_ids.iter().copied()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::Error;

    fn config() -> NoteBankConfig {
        NoteBankConfig { max_notes: 2, ..NoteBankConfig::gdn_default(2, 8) }
    }

    fn note(start: u32, insertion: u32, tokens: &[u32]) -> Note {
        Note {
            token_ids: tokens.to_vec(),
            start,
            insertion,
            addresses: vec![vec![0u16; 2]; 2], // 2 channels, dρ = 2
        }
    }

    #[test]
    fn capacity_guard_fires_at_max_notes() {
        let mut a = NoteArchive::new(&config());
        assert!(a.is_empty());
        assert!(a.push(note(0, 0, &[1, 2])).is_ok());
        assert!(a.push(note(2, 1, &[3, 4])).is_ok());
        assert!(matches!(a.push(note(4, 2, &[5])), Err(Error::CapacityExceeded(_))));
        assert_eq!(a.len(), 2);
    }

    #[test]
    fn replay_concatenates_in_document_order_not_insertion_order() {
        let mut a = NoteArchive::new(&NoteBankConfig { max_notes: 4, ..config() });
        // Insertion order 0,1,2 with document starts 30, 10, 20.
        a.push(note(30, 0, &[31, 32])).unwrap();
        a.push(note(10, 1, &[11, 12])).unwrap();
        a.push(note(20, 2, &[21, 22])).unwrap();
        let seq = a.replay_sequence(&[0, 1, 2]).unwrap();
        assert_eq!(seq, vec![11, 12, 21, 22, 31, 32]);
        assert!(a.replay_sequence(&[3]).is_err());
    }

    #[test]
    fn storage_accounting_matches_eq7_shape() {
        let mut a = NoteArchive::new(&NoteBankConfig { max_notes: 4096, ..config() });
        for i in 0..3_906u32 {
            a.push(note(i * 512, i, &[7u32; 63])).unwrap();
        }
        // GDN 1M-token geometry: J = 192, dρ = 16 → 6 144 B/note of
        // addresses; 63 token IDs (252 B) + 8 B metadata per note.
        let addr = a.address_bank_bytes(192, 16);
        assert_eq!(addr, 3_906 * 192 * 16 * 2);
        // 23 998 464 B ≈ 22.9 MiB — the paper's 24.4 MiB (Fig. 4b) is the
        // same address bank at its own note count plus helper tensors.
        assert_eq!(addr, 23_998_464);
        assert!(addr / (1 << 20) == 22);
        let host = a.host_bytes();
        assert_eq!(host, 3_906 * (63 * 4 + 8));
        assert_eq!(a.storage_bytes(192, 16), addr + host);
    }
}
