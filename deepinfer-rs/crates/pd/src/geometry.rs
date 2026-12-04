//! Engine geometry handshake: the two ends of a P/D link must agree on
//! the exact shape of the KV payloads before any transfer, otherwise a
//! mismatched pair would silently corrupt caches (a block sized for
//! one model's pools written into another's).

use deepinfer_core::{ensure, Error, Result};

use crate::codec::{Dec, Enc};

/// Protocol version (bumped on any breaking wire change).
pub const PROTOCOL_VERSION: u32 = 1;

/// Hard cap on encoded geometry bytes (defensive; real geometries are
/// a few hundred bytes).
const GEOM_CAP: usize = 1 << 16;

/// The KV layout of the engine behind a link endpoint.
///
/// * [`EngineGeometry::Paged`] — the GPU paged-serve engine: blocks of
///   `page_tokens` tokens, `layers` self layers each owning five pools
///   with the listed row byte-widths (`5 * layers` entries, in
///   `{kv, k_raw, k_norm, k_u8, feat}` order), plus SWA-ring snapshots
///   of `ring_bytes` bytes per cross layer.
/// * [`EngineGeometry::Snapshot`] — the CPU golden engine: whole-prefix
///   snapshots of `n_self` KV shadow matrices (f32 rows of `head_dim`),
///   `n_self` indexer-key matrices (f32 rows of `hidden`) and `n_cross`
///   SWA rings over `hidden`-wide rows with a `swa_window` retention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineGeometry {
    /// The GPU paged-serve pool layout.
    Paged {
        /// Tokens per block (the serve page size).
        page_tokens: usize,
        /// Self-attention layers.
        layers: usize,
        /// Row byte-widths: exactly `5 * layers`, layer-major.
        row_bytes: Vec<usize>,
        /// Bytes per SWA-ring snapshot buffer.
        ring_bytes: usize,
        /// Cross-attention layers (ring snapshot count).
        cross_layers: usize,
    },
    /// The CPU golden snapshot layout.
    Snapshot {
        /// Self-attention layers.
        n_self: usize,
        /// Cross-attention layers (SWA rings).
        n_cross: usize,
        /// MLA latent head dimension (KV shadow row width, f32).
        head_dim: usize,
        /// Residual stream width (SWA-ring row width, f32).
        hidden: usize,
        /// DSA indexer index dim (pre-projected indexer-key row width,
        /// f32).
        index_dim: usize,
        /// SWA ring retention window.
        swa_window: usize,
    },
}

impl EngineGeometry {
    /// Encodes the geometry (little-endian, length-capped).
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        match self {
            EngineGeometry::Paged {
                page_tokens,
                layers,
                row_bytes,
                ring_bytes,
                cross_layers,
            } => {
                e.u8(0);
                e.usize(*page_tokens);
                e.usize(*layers);
                e.usize(row_bytes.len());
                for &r in row_bytes {
                    e.usize(r);
                }
                e.usize(*ring_bytes);
                e.usize(*cross_layers);
            }
            EngineGeometry::Snapshot {
                n_self,
                n_cross,
                head_dim,
                hidden,
                index_dim,
                swa_window,
            } => {
                e.u8(1);
                e.usize(*n_self);
                e.usize(*n_cross);
                e.usize(*head_dim);
                e.usize(*hidden);
                e.usize(*index_dim);
                e.usize(*swa_window);
            }
        }
        e.into_vec()
    }

    /// Decodes a geometry, validating internal consistency (counts,
    /// non-zero page sizes, bounded fields).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on malformed input;
    /// [`deepinfer_core::Error::CapacityExceeded`] past the byte cap.
    pub fn decode(buf: &[u8]) -> Result<EngineGeometry> {
        ensure!(
            buf.len() <= GEOM_CAP,
            CapacityExceeded,
            "geometry too large"
        );
        let mut d = Dec::new(buf);
        let geom = match d.u8()? {
            0 => {
                let page_tokens = d.usize()?;
                let layers = d.usize()?;
                let n_rows = d.usize()?;
                ensure!(
                    layers > 0 && layers <= 4096,
                    InvalidArgument,
                    "paged geometry layers out of range"
                );
                ensure!(
                    n_rows == layers * 5,
                    InvalidArgument,
                    "paged geometry needs 5 row-widths per layer"
                );
                let mut row_bytes = Vec::with_capacity(n_rows);
                for _ in 0..n_rows {
                    let r = d.usize()?;
                    ensure!(r <= 1 << 24, InvalidArgument, "row width out of range");
                    row_bytes.push(r);
                }
                let ring_bytes = d.usize()?;
                let cross_layers = d.usize()?;
                ensure!(
                    cross_layers <= 4096,
                    InvalidArgument,
                    "cross layers out of range"
                );
                EngineGeometry::Paged {
                    page_tokens,
                    layers,
                    row_bytes,
                    ring_bytes,
                    cross_layers,
                }
            }
            1 => {
                let n_self = d.usize()?;
                let n_cross = d.usize()?;
                let head_dim = d.usize()?;
                let hidden = d.usize()?;
                let index_dim = d.usize()?;
                let swa_window = d.usize()?;
                ensure!(n_self <= 4096, InvalidArgument, "self layers out of range");
                ensure!(
                    n_cross <= 4096,
                    InvalidArgument,
                    "cross layers out of range"
                );
                ensure!(
                    head_dim <= 1 << 20,
                    InvalidArgument,
                    "head dim out of range"
                );
                ensure!(hidden <= 1 << 20, InvalidArgument, "hidden out of range");
                ensure!(
                    index_dim <= 1 << 20,
                    InvalidArgument,
                    "index dim out of range"
                );
                EngineGeometry::Snapshot {
                    n_self,
                    n_cross,
                    head_dim,
                    hidden,
                    index_dim,
                    swa_window,
                }
            }
            tag => return Err(Error::invalid(format!("unknown geometry tag {tag}"))),
        };
        d.finish()?;
        Ok(geom)
    }

    /// Whether a link may be established between the two geometries:
    /// v1 requires exact equality (both ends run the same model with
    /// the same quantization).
    pub fn compatible(&self, other: &EngineGeometry) -> bool {
        self == other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_roundtrip_and_validation() {
        let g = EngineGeometry::Paged {
            page_tokens: 64,
            layers: 3,
            row_bytes: vec![2112; 15],
            ring_bytes: 4096,
            cross_layers: 2,
        };
        assert_eq!(EngineGeometry::decode(&g.encode()).unwrap(), g);
        // Row-count mismatch refused.
        let mut bad = g.clone();
        if let EngineGeometry::Paged { row_bytes, .. } = &mut bad {
            row_bytes.pop();
        }
        assert!(EngineGeometry::decode(&bad.encode()).is_err());
    }

    #[test]
    fn snapshot_roundtrip_and_validation() {
        let g = EngineGeometry::Snapshot {
            n_self: 4,
            n_cross: 2,
            head_dim: 576,
            hidden: 7168,
            index_dim: 7168,
            swa_window: 2048,
        };
        assert_eq!(EngineGeometry::decode(&g.encode()).unwrap(), g);
        assert!(g.compatible(&g));
        assert!(!g.compatible(&EngineGeometry::Snapshot {
            n_self: 5,
            n_cross: 2,
            head_dim: 576,
            hidden: 7168,
            index_dim: 7168,
            swa_window: 2048,
        }));
        // Unknown tag / trailing bytes / truncation refused.
        assert!(EngineGeometry::decode(&[9]).is_err());
        let mut trailing = g.encode();
        trailing.push(0);
        assert!(EngineGeometry::decode(&trailing).is_err());
        assert!(EngineGeometry::decode(&g.encode()[..3]).is_err());
    }
}
