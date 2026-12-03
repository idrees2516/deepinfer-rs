//! The KV payload units a prefill worker ships to a decode worker —
//! the page-granular transfer currency of the P/D link (the shape
//! NIXL/Mooncake move between disagg peers, specialized to this
//! engine's two cache layouts).
//!
//! Two variants exist because the two engine families cache KV
//! differently:
//!
//! * [`KvUnit::PagedBlock`] — one `page_tokens` block of the GPU
//!   paged-serve engine: the five pool byte-slices for every self
//!   layer, the `k_sf` scale segment completing inside the block, the
//!   block's tokens (the hash-collision guard) and — for the final
//!   block of a transfer — the SWA-ring snapshot bytes.
//! * [`KvUnit::Snapshot`] — the CPU golden engine's whole-prefix
//!   snapshot: exact f32 KV shadow rows, DSA indexer-key rows and SWA
//!   rings, encoded by `deepinfer-runtime`'s prefix-state wire codec.
//!
//! Both are plain bytes on the wire (little-endian floats), validated
//! against the negotiated [`EngineGeometry`] on decode — a unit that
//! does not match the geometry is a protocol error, never a silent
//! cache corruption.

use deepinfer_core::{ensure, Error, Result};

use crate::codec::{Dec, Enc};
use crate::geometry::EngineGeometry;

/// Cap on one unit's inner byte-vector count (5 pools x 4096 layers is
/// the generous bound; anything beyond is hostile).
const MAX_SECTIONS: usize = 5 * 4096;
/// Cap on one unit's tokens (one block: 64 in production, generous here).
const MAX_BLOCK_TOKENS: usize = 1 << 16;

/// One transferable KV unit.
#[derive(Debug, Clone, PartialEq)]
pub enum KvUnit {
    /// One block of the GPU paged pools.
    PagedBlock {
        /// The block's tokens (the collision guard against the chained
        /// hash keying the radix tree).
        block: Vec<u32>,
        /// Scale bytes completing inside this block.
        k_sf: Vec<u8>,
        /// Pool content, layer-major: `[layer][kind]` with `kind` in
        /// `{kv, k_raw, k_norm, k_u8, feat}` order.
        pools: Vec<Vec<u8>>,
        /// SWA-ring snapshot bytes per cross layer; `Some` only on a
        /// transfer's final block (the restore endpoint).
        rings: Option<Vec<Vec<u8>>>,
    },
    /// A whole-prefix CPU snapshot (runtime-encoded bytes).
    Snapshot {
        /// Snapshot length in tokens.
        len: usize,
        /// The runtime's `encode_prefix_state` payload.
        bytes: Vec<u8>,
    },
}

impl KvUnit {
    /// Encodes the unit.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        match self {
            KvUnit::PagedBlock {
                block,
                k_sf,
                pools,
                rings,
            } => {
                e.u8(0);
                e.u32s(block);
                e.bytes(k_sf);
                e.usize(pools.len());
                for p in pools {
                    e.bytes(p);
                }
                match rings {
                    None => e.u8(0),
                    Some(rs) => {
                        e.u8(1);
                        e.usize(rs.len());
                        for r in rs {
                            e.bytes(r);
                        }
                    }
                }
            }
            KvUnit::Snapshot { len, bytes } => {
                e.u8(1);
                e.usize(*len);
                e.bytes(bytes);
            }
        }
        e.into_vec()
    }

    /// Decodes a unit **and validates it against the negotiated
    /// geometry** (a paged block must carry exactly `5 * layers`
    /// pool sections of `page_tokens * row_bytes` bytes, a snapshot
    /// must be non-empty; deep snapshot validation lives in the
    /// runtime codec that produced the bytes).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on any mismatch;
    /// [`deepinfer_core::Error::CapacityExceeded`] past the caps.
    pub fn decode(buf: &[u8], geom: &EngineGeometry) -> Result<KvUnit> {
        let mut d = Dec::new(buf);
        let unit = match d.u8()? {
            0 => {
                let block = d.u32s(MAX_BLOCK_TOKENS, "block tokens")?;
                let k_sf = d.bytes(1 << 24, "k_sf")?;
                let n_pools = d.usize()?;
                ensure!(
                    n_pools <= MAX_SECTIONS,
                    CapacityExceeded,
                    "paged block pool sections out of range"
                );
                let mut pools = Vec::with_capacity(n_pools);
                for _ in 0..n_pools {
                    pools.push(d.bytes(1 << 30, "pool section")?);
                }
                let rings = match d.u8()? {
                    0 => None,
                    _ => {
                        let n = d.usize()?;
                        ensure!(n <= 4096, CapacityExceeded, "ring sections out of range");
                        let mut rs = Vec::with_capacity(n);
                        for _ in 0..n {
                            rs.push(d.bytes(1 << 30, "ring section")?);
                        }
                        Some(rs)
                    }
                };
                // Geometry validation.
                match geom {
                    EngineGeometry::Paged {
                        page_tokens,
                        layers,
                        row_bytes,
                        ring_bytes,
                        ..
                    } => {
                        ensure!(
                            block.len() == *page_tokens,
                            InvalidArgument,
                            "paged block carries {} tokens, geometry wants {}",
                            block.len(),
                            page_tokens
                        );
                        ensure!(
                            pools.len() == layers * 5,
                            InvalidArgument,
                            "paged block carries {} pool sections, geometry wants {}",
                            pools.len(),
                            layers * 5
                        );
                        for (i, (p, &r)) in pools.iter().zip(row_bytes.iter()).enumerate() {
                            ensure!(
                                p.len() == page_tokens * r,
                                InvalidArgument,
                                "pool section {i} is {} bytes, geometry wants {}",
                                p.len(),
                                page_tokens * r
                            );
                        }
                        if let Some(rs) = &rings {
                            for (i, r) in rs.iter().enumerate() {
                                ensure!(
                                    r.len() == *ring_bytes,
                                    InvalidArgument,
                                    "ring section {i} is {} bytes, geometry wants {}",
                                    r.len(),
                                    ring_bytes
                                );
                            }
                        }
                    }
                    other => {
                        return Err(Error::invalid(format!(
                            "paged block unit against {other:?} geometry"
                        )))
                    }
                }
                KvUnit::PagedBlock {
                    block,
                    k_sf,
                    pools,
                    rings,
                }
            }
            1 => {
                let len = d.usize()?;
                ensure!(len > 0, InvalidArgument, "empty snapshot unit");
                ensure!(len <= 1 << 26, OutOfRange, "snapshot length out of range");
                let bytes = d.bytes(1usize << 31, "snapshot")?;
                match geom {
                    EngineGeometry::Snapshot { .. } => {}
                    other => {
                        return Err(Error::invalid(format!(
                            "snapshot unit against {other:?} geometry"
                        )))
                    }
                }
                KvUnit::Snapshot { len, bytes }
            }
            tag => return Err(Error::invalid(format!("unknown unit tag {tag}"))),
        };
        d.finish()?;
        Ok(unit)
    }

    /// Approximate wire size (metrics + backpressure accounting).
    pub fn wire_bytes(&self) -> usize {
        match self {
            KvUnit::PagedBlock {
                block,
                k_sf,
                pools,
                rings,
            } => {
                1 + 8
                    + block.len() * 4
                    + 8
                    + k_sf.len()
                    + pools.iter().map(|p| 8 + p.len()).sum::<usize>()
                    + rings
                        .as_ref()
                        .map(|rs| 1 + 8 + rs.iter().map(|r| 8 + r.len()).sum::<usize>())
                        .unwrap_or(1)
            }
            KvUnit::Snapshot { bytes, .. } => 1 + 8 + 8 + bytes.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paged_geom() -> EngineGeometry {
        EngineGeometry::Paged {
            page_tokens: 64,
            layers: 2,
            row_bytes: vec![32, 16, 16, 16, 32, 32, 16, 16, 16, 32],
            ring_bytes: 128,
            cross_layers: 1,
        }
    }

    #[test]
    fn paged_block_roundtrip_and_geometry_validation() {
        let g = paged_geom();
        let u = KvUnit::PagedBlock {
            block: vec![7; 64],
            k_sf: vec![1, 2],
            pools: vec![
                vec![9u8; 64 * 32],
                vec![4; 64 * 16],
                vec![4; 64 * 16],
                vec![4; 64 * 16],
                vec![9; 64 * 32],
                vec![8; 64 * 32],
                vec![4; 64 * 16],
                vec![4; 64 * 16],
                vec![4; 64 * 16],
                vec![8; 64 * 32],
            ],
            rings: Some(vec![vec![5u8; 128]]),
        };
        let raw = u.encode();
        assert_eq!(KvUnit::decode(&raw, &g).unwrap(), u);
        assert!(u.wire_bytes() >= raw.len() - 16);
        // A byte flip inside a pool keeps the length: still decodes.
        let mut bad = raw.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        assert!(KvUnit::decode(&bad, &g).is_ok());
        // Wrong token count vs geometry refused.
        let mut wrong = u.clone();
        if let KvUnit::PagedBlock { block, .. } = &mut wrong {
            block.pop();
        }
        assert!(KvUnit::decode(&wrong.encode(), &g).is_err());
        // Snapshot geometry refuses a paged unit.
        let snap_geom = EngineGeometry::Snapshot {
            n_self: 1,
            n_cross: 1,
            head_dim: 4,
            hidden: 8,
            index_dim: 8,
            swa_window: 4,
        };
        assert!(KvUnit::decode(&raw, &snap_geom).is_err());
        // Truncation refused.
        assert!(KvUnit::decode(&raw[..raw.len() / 2], &g).is_err());
    }

    #[test]
    fn snapshot_roundtrip_and_validation() {
        let g = EngineGeometry::Snapshot {
            n_self: 2,
            n_cross: 1,
            head_dim: 4,
            hidden: 8,
            index_dim: 8,
            swa_window: 4,
        };
        let u = KvUnit::Snapshot {
            len: 10,
            bytes: vec![0xab; 64],
        };
        assert_eq!(KvUnit::decode(&u.encode(), &g).unwrap(), u);
        // Zero-length snapshot refused.
        assert!(KvUnit::decode(
            &KvUnit::Snapshot {
                len: 0,
                bytes: vec![]
            }
            .encode(),
            &g
        )
        .is_err());
        // Paged geometry refuses a snapshot.
        assert!(KvUnit::decode(&u.encode(), &paged_geom()).is_err());
        // Unknown tag.
        assert!(KvUnit::decode(&[9], &g).is_err());
    }
}
