//! Configuration — the NoteBank hyperparameters as published (arXiv:2610.15715 App. C.3) plus the house DoS guards.
//!
//! The paper's short-note configuration for the GDN / GDN-2 backbones is
//! [`NoteBankConfig::gdn_default`]: `C = 512`, `W = 2`, `B = 64`, a 48-token
//! salience window and a 32-token rolling tail, with `dρ = 16` addresses per
//! layer-head channel and retrieval budgets `R ∈ {1, 2, 4}`. Mamba-2 uses the
//! same write geometry at `C = 256` ([`NoteBankConfig::mamba2_default`]).
//! The channel count `J = |L × H|` is backbone-derived (192 for the 1.3B GDN,
//! 288 for GDN-2, 48 for Mamba-2, 384 for Qwen3.5-9B whose Gated DeltaNet
//! blocks are the indexed channels), and `d_q` is the backbone's native query
//! dimension.

use deepinfer_core::{ensure, Result};

/// NoteBank hyperparameters (arXiv:2610.15715, App. C.3).
///
/// Every knob is validated by [`NoteBankConfig::validate`]; the writer,
/// archive and retrieval stages all take their limits from here so the
/// configuration is checked once, at construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteBankConfig {
    /// Chunk size `C` — a completed chunk of `C` context tokens triggers one
    /// write operation. A final incomplete chunk is processed by the backbone
    /// but produces no notes (App. B.2).
    pub chunk_size: usize,
    /// Write budget `W` — up to `W` notes per completed chunk. The paper
    /// supports `W ∈ {1, 2}` (App. B.2).
    pub write_budget: usize,
    /// Note length limit `B` — the maximum number of original tokens a note
    /// may span after sentence expansion (App. B.2).
    pub note_limit: usize,
    /// Salience window — the length of the sliding windows scored by summed
    /// token distinctiveness within a candidate region (App. B.2: 48).
    pub window_len: usize,
    /// Rolling tail — the number of trailing tokens of the preceding chunk
    /// that extend the candidate region, keeping their original-chunk scores
    /// (App. B.2: 32).
    pub tail_len: usize,
    /// Address dimension `dρ` — the number of native-query coordinates kept
    /// per layer-head channel by the fixed compact map (App. B.3: 16).
    pub address_dim: usize,
    /// Number of indexed layer-head channels `J = |L × H|` — every recurrent
    /// (layer, head) channel the backbone reports features for.
    pub channels: usize,
    /// The backbone's native query dimension `dk` (per channel).
    pub query_dim: usize,
    /// Retrieval budget `R` — up to `R` notes replayed per question. `R = 0`
    /// disables replay (the archive still grows).
    pub retrieve_top_r: usize,
    /// Philox seed for the compact map's per-channel coordinate selection —
    /// the selection is a fixed, non-trainable feature of the configuration
    /// (App. B.3: "a fixed set of randomly-generated coordinates", identical
    /// across documents and questions).
    pub seed: u64,
    /// DoS guard: the archive refuses to grow past this many notes
    /// ([`Error::CapacityExceeded`](deepinfer_core::Error::CapacityExceeded)).
    /// The paper's 1M-token GDN run holds `W·⌊T/C⌋ = 3 906` notes.
    pub max_notes: usize,
}

/// Default `max_notes` — the DoS-guard ceiling on archive size.
pub const DEFAULT_MAX_NOTES: usize = 65_536;

impl NoteBankConfig {
    /// The published GDN / GDN-2 configuration (App. C.3): `C = 512`, `W = 2`,
    /// `B = 64`, window 48, tail 32, `dρ = 16`, top-2 replay.
    ///
    /// `channels` and `query_dim` are backbone-derived and must be supplied;
    /// the paper's 1.3B GDN uses `J = 192` channels of `dk = 256`.
    #[must_use]
    pub fn gdn_default(channels: usize, query_dim: usize) -> NoteBankConfig {
        NoteBankConfig {
            chunk_size: 512,
            write_budget: 2,
            note_limit: 64,
            window_len: 48,
            tail_len: 32,
            address_dim: 16,
            channels,
            query_dim,
            retrieve_top_r: 2,
            seed: 0x5EED_0001,
            max_notes: DEFAULT_MAX_NOTES,
        }
    }

    /// The published Mamba-2 configuration (App. C.3): identical write
    /// geometry at `C = 256` (Mamba-2 has 48 single-group addressing
    /// channels).
    #[must_use]
    pub fn mamba2_default(channels: usize, query_dim: usize) -> NoteBankConfig {
        NoteBankConfig { chunk_size: 256, ..Self::gdn_default(channels, query_dim) }
    }

    /// Validates the configuration (all invariants the writer, the compact
    /// map and the archive rely on).
    ///
    /// # Errors
    /// [`Error::OutOfRange`](deepinfer_core::Error::OutOfRange) for any
    /// out-of-range hyperparameter; [`Error::InvalidArgument`] when `W` is
    /// outside the paper's supported `{1, 2}` or `dρ` exceeds the native
    /// query dimension.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.chunk_size >= 1, OutOfRange, "chunk_size must be >= 1 (got {})", self.chunk_size);
        ensure!(
            self.write_budget == 1 || self.write_budget == 2,
            InvalidArgument,
            "write_budget must be in {{1, 2}} (App. B.2; got {})",
            self.write_budget
        );
        ensure!(self.note_limit >= 1, OutOfRange, "note_limit must be >= 1 (got {})", self.note_limit);
        ensure!(self.window_len >= 1, OutOfRange, "window_len must be >= 1 (got {})", self.window_len);
        ensure!(
            self.tail_len <= self.chunk_size,
            OutOfRange,
            "tail_len must be <= chunk_size (got {} > {})",
            self.tail_len,
            self.chunk_size
        );
        ensure!(self.address_dim >= 1, OutOfRange, "address_dim must be >= 1 (got {})", self.address_dim);
        ensure!(self.channels >= 1, OutOfRange, "channels must be >= 1 (got {})", self.channels);
        ensure!(self.query_dim >= 1, OutOfRange, "query_dim must be >= 1 (got {})", self.query_dim);
        ensure!(
            self.address_dim <= self.query_dim,
            InvalidArgument,
            "address_dim must be <= query_dim — the compact map selects distinct coordinates (got {} > {})",
            self.address_dim,
            self.query_dim
        );
        ensure!(self.max_notes >= 1, OutOfRange, "max_notes must be >= 1 (got {})", self.max_notes);
        Ok(())
    }

    /// Upper bound on notes after `context_len` context tokens (Eq. 7):
    /// `N_T ≤ W · ⌊T / C⌋`.
    #[must_use]
    pub fn max_notes_for(&self, context_len: usize) -> usize {
        self.write_budget * (context_len / self.chunk_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::Error;

    fn base() -> NoteBankConfig {
        NoteBankConfig::gdn_default(192, 256)
    }

    #[test]
    fn paper_defaults_are_pinned() {
        let c = base();
        assert_eq!(c.chunk_size, 512);
        assert_eq!(c.write_budget, 2);
        assert_eq!(c.note_limit, 64);
        assert_eq!(c.window_len, 48);
        assert_eq!(c.tail_len, 32);
        assert_eq!(c.address_dim, 16);
        assert_eq!(c.channels, 192);
        assert_eq!(c.query_dim, 256);
        assert_eq!(c.retrieve_top_r, 2);
        // The Mamba-2 variant differs only in the chunk size (App. C.3).
        assert_eq!(NoteBankConfig::mamba2_default(48, 128).chunk_size, 256);
        assert!(base().validate().is_ok());
    }

    #[test]
    fn validation_rejects_the_out_of_range() {
        let mut c = base();
        c.write_budget = 3;
        assert!(matches!(c.validate(), Err(Error::InvalidArgument(_))));
        let mut c = base();
        c.address_dim = 257; // > query_dim
        assert!(matches!(c.validate(), Err(Error::InvalidArgument(_))));
        let mut c = base();
        c.chunk_size = 0;
        assert!(matches!(c.validate(), Err(Error::OutOfRange(_))));
        let mut c = base();
        c.tail_len = 513; // > chunk_size
        assert!(matches!(c.validate(), Err(Error::OutOfRange(_))));
    }

    #[test]
    fn note_count_bound_follows_eq7() {
        // Eq. 7: N_T <= W·floor(T/C) — 2·floor(10^6/512) = 3906 notes for a
        // 10^6-token context; 2·floor(2^20/512) = 4096 for 2^20.
        assert_eq!(base().max_notes_for(1_000_000), 3_906);
        assert_eq!(base().max_notes_for(1 << 20), 4_096);
        assert_eq!(base().max_notes_for(511), 0); // no completed chunk
        assert_eq!(base().max_notes_for(512), 2);
    }
}
