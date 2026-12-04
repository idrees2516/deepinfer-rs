//! LSA (Lookahead Sparse Attention) — the A2 seam stub.
//!
//! FlashMemory-DeepSeek-V4 (arXiv:2606.09079) publishes **Lookahead
//! Sparse Attention**: a *neural memory indexer* plus proactive KV fetch
//! for ultra-long context — the indexer scores a learned memory state and
//! returns positions **before** they are paged in. The paper is out; the
//! FlashMLA kernels are not (the 2026.09.30 release carries V4.1 formats
//! and a Blackwell retarget only), so per the `NEXT-UPGRADES.md` P2-12 gate
//! this module is the **shape**, not the port:
//!
//! * the runtime's step-4 call site goes through
//!   [`crate::TopKIndexer`] (A2) — an LSA indexer is one `impl` away;
//! * the proactive paging lands on the
//!   `deepinfer_mla::MlaPagedCache::row_f32_fetch` hook (the fetch seam
//!   where a missing page is produced on demand);
//! * [`NeuralMemoryIndexer`] below pins the paper-cited surface:
//!   a neural memory state advanced by the sequence, scored against a
//!   *lookahead horizon* — positions the runtime will need soon, fetched
//!   before they are read.
//!
//! Landing this requires: (1) FlashMLA LSA kernels, (2) the indexer's
//! checkpoint tensors, (3) a `fetch_hook` implementation that pages KV
//! in from the state cache. Until then every constructor returns
//! [`Error::UnsupportedDType`]-class errors — nothing in the tree
//! constructs one.

use deepinfer_core::{ensure, Result};

/// Upper bound on the lookahead horizon (DoS guard; the paper's operating
/// points sit far below this).
pub const MAX_LOOKAHEAD: usize = 1 << 20;

/// The LSA neural-memory indexer shape (arXiv:2606.09079) — **stub**.
///
/// The real module holds a learned memory state `M` advanced per token
/// and scored against a lookahead horizon; selection returns positions
/// *ahead of* the page-in boundary. Here the state is reserved, every
/// constructor validates and refuses, and the surface exists so the
/// trait object (`impl crate::TopKIndexer for NeuralMemoryIndexer`)
/// lands as a single file once the kernels ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeuralMemoryIndexer {
    /// Lookahead horizon in absolute positions.
    pub lookahead: usize,
}

impl NeuralMemoryIndexer {
    /// Validates the LSA configuration.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `lookahead` is zero or beyond
    /// [`MAX_LOOKAHEAD`].
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.lookahead >= 1 && self.lookahead <= MAX_LOOKAHEAD,
            OutOfRange,
            "lsa lookahead must be in [1, {MAX_LOOKAHEAD}] (got {})",
            self.lookahead
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::Error;

    #[test]
    fn lookahead_validation_is_the_only_live_surface() {
        let ok = NeuralMemoryIndexer { lookahead: 4096 };
        assert!(ok.validate().is_ok());
        // Bounds.
        assert!(matches!(
            NeuralMemoryIndexer { lookahead: 0 }.validate(),
            Err(Error::OutOfRange(_))
        ));
        assert!(matches!(
            NeuralMemoryIndexer {
                lookahead: MAX_LOOKAHEAD + 1
            }
            .validate(),
            Err(Error::OutOfRange(_))
        ));
        // The stub is deterministic plain data (a real memory state will
        // replace this pin without moving the surface).
        assert_eq!(ok.clone(), ok);
    }
}
