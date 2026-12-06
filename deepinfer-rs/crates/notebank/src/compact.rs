//! The compact map — the fixed, non-trainable coordinate-selection feature
//! of App. B.3.
//!
//! For each layer-head channel `(l, h)`, `compact` selects an ordered set of
//! `dρ` **distinct** coordinates from the native query dimension `dk`, sampled
//! once from the configuration's Philox seed and kept fixed across documents
//! and questions: `P^{l,h} ∈ {0,1}^{dρ×dk}` with one coordinate per row and
//! no repetition within a channel. Applying the map is a pure gather —
//! `compact(q) = P q ∈ R^{dρ}` — which is why the writer can afford to store
//! pre-compacted query features for the rolling tail (they are exactly the
//! values the addresses are built from).
//!
//! The paper stores projected note addresses in BF16 without normalisation
//! and converts question representations to BF16 as well; at match time both
//! sides are cast back to FP32 and ℓ2-normalised before the cosine (App.
//! B.3). Those conversions live here so every address round-trip goes through
//! one audited pair of functions.

use deepinfer_core::rng::Philox;
use deepinfer_core::{ensure, Result};

use crate::config::NoteBankConfig;

/// The fixed per-channel coordinate-selection compact map (App. B.3).
///
/// Constructed once per configuration; cloning reuses the same selection
/// (the map is immutable data).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactMap {
    /// `[channels][address_dim]` — the selected native-query coordinates, in
    /// sampled order (`coords[ch][j]` is the coordinate of address row `j`).
    coords: Vec<Vec<u32>>,
    /// The native query dimension `dk` (validation only).
    query_dim: usize,
}

impl CompactMap {
    /// Samples the per-channel coordinate selection from the configuration's
    /// seed (one Philox stream per channel; the selection is deterministic
    /// and identical on every platform).
    ///
    /// # Errors
    /// [`Error::OutOfRange`](deepinfer_core::Error::OutOfRange) if
    /// `address_dim > query_dim` (impossible to draw distinct coordinates).
    pub fn from_config(config: &NoteBankConfig) -> Result<CompactMap> {
        Self::new(config.channels, config.query_dim, config.address_dim, config.seed)
    }

    /// Samples `address_dim` distinct coordinates per channel from
    /// `[0, query_dim)` — a partial Fisher–Yates shuffle drawn from
    /// `Philox(seed, stream = channel)`, so channels are independent and the
    /// whole map is a pure function of `(channels, query_dim, address_dim, seed)`.
    ///
    /// # Errors
    /// [`Error::OutOfRange`](deepinfer_core::Error::OutOfRange) if
    /// `address_dim > query_dim`.
    pub fn new(channels: usize, query_dim: usize, address_dim: usize, seed: u64) -> Result<CompactMap> {
        ensure!(
            address_dim <= query_dim,
            OutOfRange,
            "address_dim must be <= query_dim for distinct coordinate selection (got {address_dim} > {query_dim})"
        );
        ensure!(channels >= 1, OutOfRange, "channels must be >= 1 (got {channels})");
        let mut coords = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mut rng = Philox::new(seed, ch as u64);
            // Partial Fisher–Yates over [0, query_dim): the first
            // `address_dim` swap positions give an ordered sample of
            // distinct coordinates.
            let mut pool: Vec<u32> = (0..query_dim as u32).collect();
            for i in 0..address_dim {
                let j = rng.uniform_usize(i, query_dim);
                pool.swap(i, j);
            }
            coords.push(pool[..address_dim].to_vec());
        }
        Ok(CompactMap { coords, query_dim })
    }

    /// The coordinates of one channel, in sampled (address-row) order.
    #[must_use]
    pub fn channel_coords(&self, channel: usize) -> &[u32] {
        &self.coords[channel]
    }

    /// `compact(q)` for one channel — gathers the channel's selected
    /// coordinates from a native query vector of length `query_dim`.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`](deepinfer_core::Error::DimensionMismatch)
    /// if `q` is not `query_dim` long or `out` is not `address_dim` long.
    pub fn compact_into(&self, q: &[f32], channel: usize, out: &mut [f32]) -> Result<()> {
        let coords = &self.coords[channel];
        deepinfer_core::ensure!(
            q.len() == self.query_dim,
            DimensionMismatch,
            "compact expects a native query of length {} (got {})",
            self.query_dim,
            q.len()
        );
        deepinfer_core::ensure!(
            out.len() == coords.len(),
            DimensionMismatch,
            "compact expects an output of length {} (got {})",
            coords.len(),
            out.len()
        );
        for (o, &c) in out.iter_mut().zip(coords.iter()) {
            *o = q[c as usize];
        }
        Ok(())
    }

    /// Convenience form of [`CompactMap::compact_into`] (allocates).
    ///
    /// # Errors
    /// As [`CompactMap::compact_into`].
    pub fn compact(&self, q: &[f32], channel: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0; self.coords[channel].len()];
        self.compact_into(q, channel, &mut out)?;
        Ok(out)
    }

    /// Rounds a compacted vector to BF16 storage (App. B.3: "Projected note
    /// addresses are stored in BF16 without normalisation").
    #[must_use]
    pub fn to_bf16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| deepinfer_core::format::f32_to_bf16_rne(x)).collect()
    }

    /// Casts a BF16-stored vector back to FP32 (match-time; the caller
    /// ℓ2-normalises before the cosine).
    #[must_use]
    pub fn from_bf16(v: &[u16]) -> Vec<f32> {
        v.iter().map(|&b| deepinfer_core::format::bf16_to_f32(b)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_are_distinct_per_channel_and_fixed() {
        let m = CompactMap::new(8, 64, 16, 0xABCD).unwrap();
        for coords in &m.coords {
            assert_eq!(coords.len(), 16);
            let mut sorted = coords.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 16, "coordinates must be distinct within a channel");
            assert!(coords.iter().all(|&c| (c as usize) < 64));
        }
        // Determinism: the same configuration resamples identically.
        let m2 = CompactMap::new(8, 64, 16, 0xABCD).unwrap();
        assert_eq!(m, m2);
        // Channels are independent streams (not all identical rows).
        assert!(m.coords.iter().skip(1).any(|c| c != &m.coords[0]));
    }

    #[test]
    fn compact_is_a_pure_gather() {
        let m = CompactMap::new(1, 8, 3, 7).unwrap();
        let q = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0f32];
        let c = m.compact(&q, 0).unwrap();
        let coords = m.channel_coords(0);
        for (j, &x) in c.iter().enumerate() {
            assert_eq!(x, q[coords[j] as usize]);
        }
        // Dimension checks.
        assert!(matches!(m.compact(&q[..7], 0), Err(deepinfer_core::Error::DimensionMismatch(_))));
    }

    #[test]
    fn bf16_round_trip_matches_core_codecs() {
        let v = [0.25f32, -1.5, 3.0, 1e-8, 0.0];
        let b = CompactMap::to_bf16(&v);
        // Hand-checked encodings: 0.25 = 0x3E80, -1.5 = 0xBFC0, 3.0 =
        // 0x4040, 0.0 = 0x0000 (BF16 storage is the IEEE truncation, RNE).
        assert_eq!(b[0], 0x3E80);
        assert_eq!(b[1], 0xBFC0);
        assert_eq!(b[2], 0x4040);
        assert_eq!(b[4], 0x0000);
        let r = CompactMap::from_bf16(&b);
        for (x, y) in v.iter().zip(r.iter()) {
            let back = deepinfer_core::format::bf16_to_f32(deepinfer_core::format::f32_to_bf16_rne(*x));
            assert_eq!(y, &back);
        }
    }

    #[test]
    fn address_dim_above_query_dim_is_rejected() {
        assert!(CompactMap::new(1, 8, 9, 0).is_err());
    }
}
