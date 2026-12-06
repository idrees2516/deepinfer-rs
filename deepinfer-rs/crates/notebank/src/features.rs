//! Native features and the write-side distinctiveness measure (Eq. 3 / Eq. 8).
//!
//! The backbone hands the writer its native per-channel key and query
//! projections for the tokens it just processed ([`ChunkFeatures`]). The
//! writer derives, **once per token**:
//!
//! * the per-channel distinctiveness `d_t^{l,h} = 1 − ⟨k̂_t^{l,h}, µ̂^{l,h}⟩`
//!   (Eq. 3 with Eq. 8's normalised chunk-mean), where `k̂` is the ℓ2-
//!   normalised native key and `µ̂` the ℓ2-normalised mean of the unit keys
//!   over the chunk that contains `t` — i.e. `1 − cos(key, chunk mean)`, so
//!   mean-aligned (typical) keys score `≈ 0` and orthogonal (distinctive)
//!   keys score `≈ 1`;
//! * the channel-averaged distinctiveness `d_t = (1/J) Σ_{(l,h)} d_t^{l,h}`
//!   used for window scoring;
//! * the compacted query `compact(q_t^{l,h})` (the address material — the
//!   representative-position gather is then a pure lookup).
//!
//! > **Equation-form note.** Plain-text extraction of the PDF renders
//! > Eq. 3's inner product ambiguously; a character-level read of the
//! > typeset glyphs pins it to `1 − ⟨k̂, µ̂⟩` — the same `⟨·,·⟩` delimiters
//! > as Eq. 5's cosine (`⟨û, ρ̂⟩`, the ColBERT late interaction the running
//! > text names), with the operand comma between them and **no** minus
//! > between the operands (the `−` glyph extracts unambiguously elsewhere
//! > in the same equation). This is also the only reading under which
//! > "distinctiveness" and the paper's high archived-gold coverage
//! > (Fig. 5a) are coherent: needles are rare keys, orthogonal to the
//! > chunk-mean direction, and score high.
//!
//! All arithmetic is pinned-order f32 (sequential accumulation in position
//! order), so the same features are bit-identical on every platform — the
//! house determinism contract.

use deepinfer_core::math::dot;
use deepinfer_core::{ensure, Result};

use crate::compact::CompactMap;

/// The native per-channel features of one forward call — the writer's view of
/// the backbone.
///
/// `keys[ch]` / `queries[ch]` are `[tokens][query_dim]` row-major slices
/// (`row = key(ch, t)`), one entry per indexed layer-head channel. The
/// backbone decides *which* channels are indexed (the paper's hybrid Qwen3.5
/// case indexes only the Gated DeltaNet blocks — App. C.1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChunkFeatures {
    /// `[channels][tokens · query_dim]` — native keys.
    pub keys: Vec<Vec<f32>>,
    /// `[channels][tokens · query_dim]` — native queries.
    pub queries: Vec<Vec<f32>>,
    /// The number of tokens each channel row describes.
    pub tokens: usize,
    /// The native query dimension `dk`.
    pub query_dim: usize,
}

impl ChunkFeatures {
    /// Validates the geometry (every channel carries `tokens · query_dim`
    /// finite values).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on a malformed bundle;
    /// [`Error::Numerical`] on non-finite values.
    pub fn validate(&self, channels: usize) -> Result<()> {
        use deepinfer_core::Error;
        ensure!(
            self.keys.len() == channels,
            DimensionMismatch,
            "expected {channels} key channels (got {})",
            self.keys.len()
        );
        ensure!(
            self.queries.len() == channels,
            DimensionMismatch,
            "expected {channels} query channels (got {})",
            self.queries.len()
        );
        ensure!(self.query_dim >= 1, DimensionMismatch, "query_dim must be >= 1");
        let want = self
            .tokens
            .checked_mul(self.query_dim)
            .ok_or_else(|| Error::CapacityExceeded("feature row overflow".into()))?;
        for (name, rows) in [("key", &self.keys), ("query", &self.queries)] {
            for (ch, row) in rows.iter().enumerate() {
                ensure!(
                    row.len() == want,
                    DimensionMismatch,
                    "{name} channel {ch}: expected {want} values (got {})",
                    row.len()
                );
                ensure!(row.iter().all(|x| x.is_finite()), Numerical, "{name} channel {ch} carries a non-finite value");
            }
        }
        Ok(())
    }

    /// `key(ch, t)` — the native key of token `t` on channel `ch`.
    #[must_use]
    pub fn key(&self, ch: usize, t: usize) -> &[f32] {
        let lo = t * self.query_dim;
        &self.keys[ch][lo..lo + self.query_dim]
    }

    /// `query(ch, t)` — the native query of token `t` on channel `ch`.
    #[must_use]
    pub fn query(&self, ch: usize, t: usize) -> &[f32] {
        let lo = t * self.query_dim;
        &self.queries[ch][lo..lo + self.query_dim]
    }
}

/// The per-token, write-side derivations of one chunk: the per-channel
/// distinctiveness scores, the channel average, and the compacted queries.
///
/// Everything a note's address construction needs is materialised here
/// exactly once per token (the rolling tail carries these values across
/// chunk boundaries untouched — App. B.2: "These tokens keep the scores and
/// query features computed in their original chunk").
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WriteFeatures {
    /// `[channels][tokens]` — per-channel distinctiveness `d^{l,h}_t` (Eq. 3).
    pub d_channel: Vec<Vec<f32>>,
    /// `[tokens]` — the channel-averaged distinctiveness used for window
    /// scoring.
    pub d_avg: Vec<f32>,
    /// `[channels][tokens · address_dim]` — compacted native queries
    /// (`compact(q)`, pre-BF16 — the address assembly rounds on store).
    pub compacted: Vec<Vec<f32>>,
}

impl WriteFeatures {
    /// Derives the write features of one **completed** chunk from the
    /// backbone's native features.
    ///
    /// # Errors
    /// Propagates [`ChunkFeatures::validate`] and
    /// [`CompactMap::compact_into`] failures.
    pub fn derive(
        features: &ChunkFeatures,
        compact: &CompactMap,
        channels: usize,
        address_dim: usize,
    ) -> Result<WriteFeatures> {
        features.validate(channels)?;
        let tokens = features.tokens;
        let query_dim = features.query_dim;
        let mut out = WriteFeatures {
            d_channel: vec![vec![0.0; tokens]; channels],
            d_avg: vec![0.0; tokens],
            compacted: vec![vec![0.0; tokens * address_dim]; channels],
        };
        let j_inv = if channels == 0 { 0.0 } else { 1.0 / channels as f32 };
        for ch in 0..channels {
            // ℓ2-normalised chunk mean of the unit keys (Eq. 8): accumulate
            // in position order, then normalise once.
            let mut mu = vec![0.0f32; query_dim];
            for t in 0..tokens {
                let k = features.key(ch, t);
                let norm = dot(k, k).sqrt();
                if norm > 0.0 {
                    for (m, &x) in mu.iter_mut().zip(k.iter()) {
                        *m += x / norm;
                    }
                }
            }
            let mu_norm = dot(&mu, &mu).sqrt();
            if mu_norm > 0.0 {
                for m in &mut mu {
                    *m /= mu_norm;
                }
            }
            // Per-token distinctiveness (Eq. 3: 1 − ⟨k̂_t, µ̂⟩ — the cosine
            // against the chunk-mean direction) and the compacted query.
            for t in 0..tokens {
                let k = features.key(ch, t);
                let norm = dot(k, k).sqrt();
                let cos = if norm > 0.0 { dot(k, &mu) / norm } else { 0.0 };
                let d = 1.0 - cos;
                out.d_channel[ch][t] = d;
                out.d_avg[t] += d * j_inv;
                let q = features.query(ch, t);
                let dst = &mut out.compacted[ch][t * address_dim..(t + 1) * address_dim];
                compact.compact_into(q, ch, dst)?;
            }
        }
        Ok(out)
    }

    /// `d^{ch}_t` (the per-channel score the representative-position argmax
    /// runs over — Eq. 4).
    #[must_use]
    pub fn d_channel_at(&self, ch: usize, t: usize) -> f32 {
        self.d_channel[ch][t]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NoteBankConfig;

    fn two_channel_two_token() -> (ChunkFeatures, CompactMap, NoteBankConfig) {
        // Channel 0 keys: token 0 on the mean direction, token 1 orthogonal.
        // Channel 1 keys: token 0 orthogonal, token 1 on the mean direction.
        let cfg = NoteBankConfig { channels: 2, query_dim: 2, address_dim: 1, ..NoteBankConfig::gdn_default(2, 2) };
        let compact = CompactMap::from_config(&cfg).unwrap();
        let f = ChunkFeatures {
            keys: vec![
                vec![1.0, 0.0, 0.0, 1.0], // ch0: t0 = (1,0), t1 = (0,1)
                vec![0.0, 1.0, 1.0, 0.0], // ch1: t0 = (0,1), t1 = (1,0)
            ],
            queries: vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]],
            tokens: 2,
            query_dim: 2,
        };
        (f, compact, cfg)
    }

    #[test]
    fn distinctiveness_is_one_minus_the_mean_cosine() {
        let (f, compact, _cfg) = two_channel_two_token();
        let w = WriteFeatures::derive(&f, &compact, 2, 1).unwrap();
        // Both channels: unit keys (1,0) and (0,1); the mean of the unit keys
        // is (½,½)/‖(½,½)‖ = (1/√2, 1/√2). Every token's key is at cosine
        // 1/√2 to that mean, so d = 1 − 1/√2 on both channels.
        let expected = 1.0 - 2.0f32.sqrt() / 2.0;
        for ch in 0..2 {
            for t in 0..2 {
                assert!((w.d_channel[ch][t] - expected).abs() < 1e-6, "d[{ch}][{t}] = {}", w.d_channel[ch][t]);
            }
        }
        // The channel average equals each channel (they coincide here).
        for t in 0..2 {
            assert!((w.d_avg[t] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn a_key_opposite_the_mean_is_the_most_distinctive() {
        // One channel, three tokens with unit keys (1,0), (1,0), (−1,0): the
        // mean of the unit keys points at (1,0) after normalisation; the
        // aligned tokens score d = 1 − 1 = 0, the opposite token scores
        // d = 1 − (−1) = 2 — Eq. 3's distinctiveness grows with deviation.
        let cfg = NoteBankConfig { channels: 1, query_dim: 2, address_dim: 1, ..NoteBankConfig::gdn_default(1, 2) };
        let compact = CompactMap::from_config(&cfg).unwrap();
        let f = ChunkFeatures {
            keys: vec![vec![1.0, 0.0, 1.0, 0.0, -1.0, 0.0]],
            queries: vec![vec![0.0; 6]],
            tokens: 3,
            query_dim: 2,
        };
        let w = WriteFeatures::derive(&f, &compact, 1, 1).unwrap();
        assert!((w.d_channel[0][0] - 0.0).abs() < 1e-6);
        assert!((w.d_channel[0][1] - 0.0).abs() < 1e-6);
        assert!((w.d_channel[0][2] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn a_zero_key_is_degenerate_not_panic() {
        // Norm-0 keys: k̂ = 0 and the mean is the zero vector, so the cosine
        // is 0 and d = 1 uniformly (no division by zero, no NaN).
        let cfg = NoteBankConfig { channels: 1, query_dim: 2, address_dim: 1, ..NoteBankConfig::gdn_default(1, 2) };
        let compact = CompactMap::from_config(&cfg).unwrap();
        let f = ChunkFeatures { keys: vec![vec![0.0; 4]], queries: vec![vec![0.0; 4]], tokens: 2, query_dim: 2 };
        let w = WriteFeatures::derive(&f, &compact, 1, 1).unwrap();
        assert!((w.d_channel[0][0] - 1.0).abs() < 1e-6);
        assert!((w.d_avg[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn compacted_queries_are_gathered_per_channel() {
        let (f, compact, _cfg) = two_channel_two_token();
        let w = WriteFeatures::derive(&f, &compact, 2, 1).unwrap();
        // address_dim = 1: the single coordinate of each channel decides.
        let c0 = compact.channel_coords(0)[0] as usize;
        let c1 = compact.channel_coords(1)[0] as usize;
        assert_eq!(w.compacted[0][0], f.query(0, 0)[c0]);
        assert_eq!(w.compacted[1][1], f.query(1, 1)[c1]);
    }

    #[test]
    fn malformed_bundles_are_rejected() {
        let (f, compact, _) = two_channel_two_token();
        let mut bad = f.clone();
        bad.keys[0].pop();
        assert!(WriteFeatures::derive(&bad, &compact, 2, 1).is_err());
        let mut bad = f.clone();
        bad.keys[0][0] = f32::NAN;
        assert!(WriteFeatures::derive(&bad, &compact, 2, 1).is_err());
    }
}
