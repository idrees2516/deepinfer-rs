//! The portable KV hand-off format: the interop encoding that moves
//! prefilled KV cache pages between our paged pools and a tessera
//! decode peer, for heterogeneous prefill/decode (our CUDA prefill,
//! decode on a tessera Metal/ROCm/CPU backend — see
//! [`crate::route::Route::HybridPd`]).
//!
//! Our `deepinfer-pd` wire already streams pages between *our*
//! engines ([`KvUnit`] frames over the P/D link); that wire assumes
//! both sides run the same runtime and its internal row encodings.
//! This module wraps one page in a **self-describing** frame — every
//! section carries its geometry, so a peer that never linked our
//! kernels can still lay the bytes out — and maps the page onto the
//! tessera kept-row geometry (`tessera-kv`: "pages of kept rows",
//! per-layer `[Seqs, Context, ..]` kept tensors, our `kv` pool being
//! the absorbed `latent + rope` rows of width `head_dim`).
//!
//! Layout of one frame (little-endian):
//!
//! ```text
//! "TKV1" u8-version page-tokens token-ids... layer-count
//!   per layer:  pool-count
//!     per pool: kind u8, row-bytes, byte-length, bytes
//!   final-block flag: ring-snapshots... (cross layers, bytes each)
//! ```
//!
//! The `k_raw`/`k_norm`/`k_u8`/`feat` pools are the DSA indexer
//! caches; they ride along for native peers, and the tessera-side
//! descriptor marks them pending (a tessera decode peer today consumes
//! the `kv` pool of each layer; indexed keys wait on an upstream
//! description that runs our indexer — see `docs/TESSERA.md`).

use deepinfer_core::{ensure, Error, Result};
use deepinfer_pd::geometry::EngineGeometry;
use deepinfer_pd::unit::KvUnit;

/// The frame magic (`"TKV1"`).
pub const MAGIC: [u8; 4] = *b"TKV1";

/// The frame format version.
pub const VERSION: u8 = 1;

/// Hard cap on one page's tokens (matches the P/D unit cap).
pub const MAX_PAGE_TOKENS: usize = 1 << 16;

/// Hard cap on the pool sections in one page (`5 * layers` generous
/// bound, as the P/D unit decoder allows).
pub const MAX_POOLS: usize = 5 * 4096;

/// One pool of a page: the byte width of one token's row, and the
/// bytes themselves (`tokens * row_bytes` long).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolSection {
    /// Which pool this section carries.
    pub kind: PoolKind,
    /// Byte width of one token's row.
    pub row_bytes: usize,
    /// The section payload (`page_tokens * row_bytes` bytes).
    pub bytes: Vec<u8>,
}

/// The five per-layer pools of our paged runtime (the P/D geometry
/// order `{kv, k_raw, k_norm, k_u8, feat}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// The absorbed MLA cache rows (`latent + rope`, width
    /// `head_dim`) — the pool a tessera kept-rows peer consumes.
    Kv,
    /// DSA indexer raw keys (`k_raw`).
    KRaw,
    /// DSA indexer normalized keys (`k_norm`).
    KNorm,
    /// DSA indexer u8-quantized keys (`k_u8`).
    KU8,
    /// DSA indexer conv-branch features (`feat`).
    Feat,
}

impl PoolKind {
    /// The frame tag (geometry order).
    pub fn tag(self) -> u8 {
        match self {
            PoolKind::Kv => 0,
            PoolKind::KRaw => 1,
            PoolKind::KNorm => 2,
            PoolKind::KU8 => 3,
            PoolKind::Feat => 4,
        }
    }

    fn from_tag(tag: u8) -> Result<PoolKind> {
        Ok(match tag {
            0 => PoolKind::Kv,
            1 => PoolKind::KRaw,
            2 => PoolKind::KNorm,
            3 => PoolKind::KU8,
            4 => PoolKind::Feat,
            _ => {
                return Err(Error::invalid(format!(
                    "kv handoff: pool tag {tag} outside 0..=4"
                )))
            }
        })
    }

    /// The spelling used in logs and descriptors.
    pub fn as_str(self) -> &'static str {
        match self {
            PoolKind::Kv => "kv",
            PoolKind::KRaw => "k_raw",
            PoolKind::KNorm => "k_norm",
            PoolKind::KU8 => "k_u8",
            PoolKind::Feat => "feat",
        }
    }
}

/// One layer's pools of a hand-off page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerHandoff {
    /// The pools in geometry order; section `i` is pool kind
    /// `PoolKind` number `i` of the layer.
    pub pools: Vec<PoolSection>,
}

/// One self-describing KV page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffPage {
    /// Tokens in the page.
    pub page_tokens: usize,
    /// The page's token ids (the radix collision guard, as in
    /// [`KvUnit::PagedBlock::block`]).
    pub tokens: Vec<u32>,
    /// Per-layer pools, layer-major.
    pub layers: Vec<LayerHandoff>,
    /// Cross-layer SWA ring snapshots; `Some` only on a transfer's
    /// final page (the restore endpoint), as in [`KvUnit`].
    pub rings: Option<Vec<Vec<u8>>>,
}

/// The tessera-side kept-rows geometry a [`HandoffPage`] maps onto:
/// what a tessera decode peer must declare to ingest the pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TesseraKeptDescriptor {
    /// Self-attention layers with kept rows.
    pub layers: usize,
    /// Rows per page (the kept page length).
    pub rows_per_page: usize,
    /// The kept row width **in elements**: the absorbed
    /// `latent + rope` width (our `head_dim`).
    pub row_width: usize,
    /// The kept row width in bytes — the element packing of the row
    /// (1024 for bf16; the V4.1 FlashMLA packed rows: 528 FP8, 288
    /// FP4; see `deepinfer_mla::CacheFormat`).
    pub row_bytes: usize,
    /// How many of the five pools a native peer consumes and a
    /// tessera peer leaves pending (the DSA indexer caches).
    pub pending_pools: Vec<&'static str>,
}

impl TesseraKeptDescriptor {
    /// The descriptor as JSON (one object; consumed by the tessera
    /// side's page ingestion plan).
    pub fn to_json(&self) -> deepinfer_core::json::Json {
        use deepinfer_core::json::Json;
        Json::Obj(vec![
            ("layers".to_string(), Json::U64(self.layers as u64)),
            (
                "rows_per_page".to_string(),
                Json::U64(self.rows_per_page as u64),
            ),
            ("row_width".to_string(), Json::U64(self.row_width as u64)),
            ("row_bytes".to_string(), Json::U64(self.row_bytes as u64)),
            (
                "pending_pools".to_string(),
                Json::Arr(
                    self.pending_pools
                        .iter()
                        .map(|p| Json::Str((*p).to_string()))
                        .collect(),
                ),
            ),
        ])
    }
}

fn write_usize(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u64).to_le_bytes());
}

fn read_usize(cur: &mut std::io::Cursor<&[u8]>) -> Result<usize> {
    use std::io::Read;
    let mut buf = [0u8; 8];
    cur.read_exact(&mut buf)
        .map_err(|e| Error::invalid(format!("kv handoff: truncated usize: {e}")))?;
    usize::try_from(u64::from_le_bytes(buf))
        .map_err(|e| Error::invalid(format!("kv handoff: usize overflows: {e}")))
}

fn read_exact_vec(cur: &mut std::io::Cursor<&[u8]>, len: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut buf = vec![0u8; len];
    cur.read_exact(&mut buf)
        .map_err(|e| Error::invalid(format!("kv handoff: truncated bytes: {e}")))?;
    Ok(buf)
}

impl HandoffPage {
    /// Wraps one [`KvUnit::PagedBlock`] (already validated against
    /// `geom` by the P/D decoder) in the self-describing frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the unit is not a paged block
    /// or its sections disagree with the geometry.
    pub fn from_kv_unit(unit: &KvUnit, geom: &EngineGeometry) -> Result<HandoffPage> {
        let (page_tokens, layers, row_bytes) = match geom {
            EngineGeometry::Paged {
                page_tokens,
                layers,
                row_bytes,
                ..
            } => (*page_tokens, *layers, row_bytes.as_slice()),
            EngineGeometry::Snapshot { .. } => {
                return Err(Error::invalid(
                    "kv handoff: snapshot engines have no pages to wrap",
                ))
            }
        };
        let (tokens, pools, rings) = match unit {
            KvUnit::PagedBlock {
                block,
                k_sf,
                pools,
                rings,
            } => {
                ensure!(
                    k_sf.is_empty(),
                    InvalidArgument,
                    "kv handoff: scale bytes must ride inside the pool sections"
                );
                (block, pools, rings)
            }
            KvUnit::Snapshot { .. } => {
                return Err(Error::invalid(
                    "kv handoff: snapshot units have no pages to wrap",
                ))
            }
        };
        ensure!(
            pools.len() == 5 * layers,
            InvalidArgument,
            "kv handoff: {} pool sections for {layers} layers (want {})",
            pools.len(),
            5 * layers
        );
        ensure!(
            tokens.len() == page_tokens,
            InvalidArgument,
            "kv handoff: {} tokens in a {page_tokens}-token page",
            tokens.len()
        );
        let mut layer_sections = Vec::with_capacity(layers);
        for (l, chunk) in pools.chunks(5).enumerate() {
            let mut pools = Vec::with_capacity(5);
            for (i, bytes) in chunk.iter().enumerate() {
                let row = row_bytes.get(5 * l + i).ok_or_else(|| {
                    Error::invalid(format!("kv handoff: geometry lacks pool {l}.{i}"))
                })?;
                ensure!(
                    bytes.len() == page_tokens * row,
                    InvalidArgument,
                    "kv handoff: pool {} has {} bytes (want {page_tokens} x {row})",
                    PoolKind::from_tag(i as u8)?.as_str(),
                    bytes.len()
                );
                pools.push(PoolSection {
                    kind: PoolKind::from_tag(i as u8)?,
                    row_bytes: *row,
                    bytes: bytes.clone(),
                });
            }
            layer_sections.push(LayerHandoff { pools });
        }
        Ok(HandoffPage {
            page_tokens,
            tokens: tokens.clone(),
            layers: layer_sections,
            rings: rings.clone(),
        })
    }

    /// Unwraps back to a native [`KvUnit`] (validated against
    /// `geom` exactly as the P/D decoder would).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on any geometry disagreement.
    pub fn to_kv_unit(&self, geom: &EngineGeometry) -> Result<KvUnit> {
        let (page_tokens, layers, row_bytes) = match geom {
            EngineGeometry::Paged {
                page_tokens,
                layers,
                row_bytes,
                ..
            } => (*page_tokens, *layers, row_bytes.as_slice()),
            EngineGeometry::Snapshot { .. } => {
                return Err(Error::invalid(
                    "kv handoff: snapshot engines cannot take pages",
                ))
            }
        };
        ensure!(
            self.page_tokens == page_tokens,
            InvalidArgument,
            "kv handoff: page is {} tokens, geometry wants {page_tokens}",
            self.page_tokens
        );
        ensure!(
            self.layers.len() == layers,
            InvalidArgument,
            "kv handoff: {} layers, geometry wants {layers}",
            self.layers.len()
        );
        let mut pools = Vec::with_capacity(5 * layers);
        for (l, layer) in self.layers.iter().enumerate() {
            ensure!(
                layer.pools.len() == 5,
                InvalidArgument,
                "kv handoff: layer {l} carries {} pools (want 5)",
                layer.pools.len()
            );
            for (i, pool) in layer.pools.iter().enumerate() {
                ensure!(
                    pool.kind.tag() == i as u8,
                    InvalidArgument,
                    "kv handoff: layer {l} pool {i} is {} (want {})",
                    pool.kind.as_str(),
                    PoolKind::from_tag(i as u8)?.as_str()
                );
                let row = row_bytes.get(5 * l + i).ok_or_else(|| {
                    Error::invalid(format!("kv handoff: geometry lacks pool {l}.{i}"))
                })?;
                ensure!(
                    pool.row_bytes == *row && pool.bytes.len() == page_tokens * row,
                    InvalidArgument,
                    "kv handoff: layer {l} pool {} is {}B/row, geometry wants {row}B/row",
                    pool.kind.as_str(),
                    pool.row_bytes
                );
                pools.push(pool.bytes.clone());
            }
        }
        Ok(KvUnit::PagedBlock {
            block: self.tokens.clone(),
            k_sf: Vec::new(),
            pools,
            rings: self.rings.clone(),
        })
    }

    /// The tessera-side kept-rows descriptor (see the module docs):
    /// the `kv` pool of each layer is the kept row source. `head_dim`
    /// is the absorbed per-head row width in elements (the model's
    /// `head_dim`, which the byte width alone cannot reveal: the V4.1
    /// packed rows carry scale bytes inside the row).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the pages carry no `kv` pools
    /// (nothing to map).
    pub fn kept_descriptor(&self, head_dim: usize) -> Result<TesseraKeptDescriptor> {
        let Some(first) = self.layers.first() else {
            return Err(Error::invalid("kv handoff: no layers to describe"));
        };
        let kv = first
            .pools
            .iter()
            .find(|p| p.kind == PoolKind::Kv)
            .ok_or_else(|| Error::invalid("kv handoff: layer 0 carries no kv pool"))?;
        ensure!(
            head_dim > 0,
            InvalidArgument,
            "kv handoff: head_dim is zero"
        );
        Ok(TesseraKeptDescriptor {
            layers: self.layers.len(),
            rows_per_page: self.page_tokens,
            row_width: head_dim,
            row_bytes: kv.row_bytes,
            pending_pools: vec!["k_raw", "k_norm", "k_u8", "feat"],
        })
    }

    /// The portable frame bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        write_usize(&mut out, self.page_tokens);
        write_usize(&mut out, self.tokens.len());
        for t in &self.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        write_usize(&mut out, self.layers.len());
        for layer in &self.layers {
            write_usize(&mut out, layer.pools.len());
            for pool in &layer.pools {
                out.push(pool.kind.tag());
                write_usize(&mut out, pool.row_bytes);
                write_usize(&mut out, pool.bytes.len());
                out.extend_from_slice(&pool.bytes);
            }
        }
        match &self.rings {
            None => out.push(0),
            Some(rings) => {
                out.push(1);
                write_usize(&mut out, rings.len());
                for ring in rings {
                    write_usize(&mut out, ring.len());
                    out.extend_from_slice(ring);
                }
            }
        }
        out
    }

    /// Parses the portable frame.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on bad magic/version, truncated
    /// frames, or a frame past the caps.
    pub fn decode(buf: &[u8]) -> Result<HandoffPage> {
        let mut cur = std::io::Cursor::new(buf);
        let mut magic = [0u8; 4];
        {
            use std::io::Read;
            cur.read_exact(&mut magic)
                .map_err(|e| Error::invalid(format!("kv handoff: no magic: {e}")))?;
        }
        ensure!(
            magic == MAGIC,
            InvalidArgument,
            "kv handoff: bad magic {:?}",
            String::from_utf8_lossy(&magic)
        );
        let version = {
            use std::io::Read;
            let mut v = [0u8; 1];
            cur.read_exact(&mut v)
                .map_err(|e| Error::invalid(format!("kv handoff: no version: {e}")))?;
            v[0]
        };
        ensure!(
            version == VERSION,
            InvalidArgument,
            "kv handoff: version {version}, this build reads {VERSION}"
        );
        let page_tokens = read_usize(&mut cur)?;
        ensure!(
            page_tokens > 0 && page_tokens <= MAX_PAGE_TOKENS,
            InvalidArgument,
            "kv handoff: {page_tokens} tokens per page outside 1..={MAX_PAGE_TOKENS}"
        );
        let n_tokens = read_usize(&mut cur)?;
        ensure!(
            n_tokens == page_tokens,
            InvalidArgument,
            "kv handoff: {n_tokens} token ids for a {page_tokens}-token page"
        );
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            let mut b = [0u8; 4];
            {
                use std::io::Read;
                cur.read_exact(&mut b)
                    .map_err(|e| Error::invalid(format!("kv handoff: token ids: {e}")))?;
            }
            tokens.push(u32::from_le_bytes(b));
        }
        let n_layers = read_usize(&mut cur)?;
        ensure!(
            n_layers > 0 && n_layers * 5 <= MAX_POOLS,
            InvalidArgument,
            "kv handoff: {n_layers} layers exceeds the pool cap"
        );
        let mut layers = Vec::with_capacity(n_layers);
        let mut seen = 0usize;
        for _ in 0..n_layers {
            let n_pools = read_usize(&mut cur)?;
            seen += n_pools;
            ensure!(
                seen <= MAX_POOLS,
                InvalidArgument,
                "kv handoff: pool count past the cap"
            );
            ensure!(
                n_pools == 5,
                InvalidArgument,
                "kv handoff: {n_pools} pools in a layer (want 5)"
            );
            let mut pools = Vec::with_capacity(n_pools);
            for _ in 0..n_pools {
                let tag = {
                    use std::io::Read;
                    let mut b = [0u8; 1];
                    cur.read_exact(&mut b)
                        .map_err(|e| Error::invalid(format!("kv handoff: pool tag: {e}")))?;
                    b[0]
                };
                let kind = PoolKind::from_tag(tag)?;
                let row_bytes = read_usize(&mut cur)?;
                let len = read_usize(&mut cur)?;
                ensure!(
                    len == page_tokens * row_bytes,
                    InvalidArgument,
                    "kv handoff: {} section bytes want {page_tokens} x {row_bytes}",
                    len
                );
                let bytes = read_exact_vec(&mut cur, len)?;
                pools.push(PoolSection {
                    kind,
                    row_bytes,
                    bytes,
                });
            }
            layers.push(LayerHandoff { pools });
        }
        let ring_flag = {
            use std::io::Read;
            let mut b = [0u8; 1];
            cur.read_exact(&mut b)
                .map_err(|e| Error::invalid(format!("kv handoff: ring flag: {e}")))?;
            b[0]
        };
        let rings = match ring_flag {
            0 => None,
            1 => {
                let n = read_usize(&mut cur)?;
                let mut rings = Vec::with_capacity(n);
                for _ in 0..n {
                    let len = read_usize(&mut cur)?;
                    rings.push(read_exact_vec(&mut cur, len)?);
                }
                Some(rings)
            }
            other => {
                return Err(Error::invalid(format!(
                    "kv handoff: ring flag {other} outside 0..=1"
                )))
            }
        };
        ensure!(
            cur.position() as usize == buf.len(),
            InvalidArgument,
            "kv handoff: {} trailing bytes",
            buf.len() - cur.position() as usize
        );
        Ok(HandoffPage {
            page_tokens,
            tokens,
            layers,
            rings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-layer, 16-token-page geometry with a 512-element kv pool
    /// (1024B bf16 rows), 448-wide k_raw/k_norm/k_u8 and 448B feat
    /// rows (representative DSA widths at head_dim 512).
    fn geom() -> EngineGeometry {
        EngineGeometry::Paged {
            page_tokens: 16,
            layers: 2,
            row_bytes: vec![1024, 896, 896, 448, 448, 1024, 896, 896, 448, 448],
            ring_bytes: 2048,
            cross_layers: 1,
        }
    }

    fn unit() -> KvUnit {
        let pools: Vec<Vec<u8>> = (0..10)
            .map(|l| {
                let row = [1024, 896, 896, 448, 448][l % 5];
                (0..16 * row).map(|i| (i + l * 7) as u8).collect()
            })
            .collect();
        KvUnit::PagedBlock {
            block: (0..16).map(|i| 1000 + i as u32).collect(),
            k_sf: Vec::new(),
            pools,
            rings: Some(vec![vec![7u8; 2048]]),
        }
    }

    #[test]
    fn wraps_and_unwraps_against_the_geometry() {
        let page = HandoffPage::from_kv_unit(&unit(), &geom()).unwrap();
        let back = page.to_kv_unit(&geom()).unwrap();
        assert_eq!(back, unit());
    }

    #[test]
    fn frame_round_trip() {
        let page = HandoffPage::from_kv_unit(&unit(), &geom()).unwrap();
        let back = HandoffPage::decode(&page.encode()).unwrap();
        assert_eq!(back, page);
    }

    #[test]
    fn descriptor_maps_kept_rows() {
        let page = HandoffPage::from_kv_unit(&unit(), &geom()).unwrap();
        let d = page.kept_descriptor(512).unwrap();
        assert_eq!(d.layers, 2);
        assert_eq!(d.rows_per_page, 16);
        assert_eq!(d.row_width, 512);
        assert_eq!(d.row_bytes, 1024);
        assert_eq!(d.pending_pools, vec!["k_raw", "k_norm", "k_u8", "feat"]);
        let json = d.to_json();
        assert_eq!(json.get("row_width").unwrap().as_u64(), Some(512));
        assert_eq!(json.get("row_bytes").unwrap().as_u64(), Some(1024));
        assert!(page.kept_descriptor(0).is_err());
    }

    #[test]
    fn packed_rows_report_their_packing() {
        // The V4.1 FlashMLA packed rows: 528B FP8 (512 elements + 16
        // scale bytes) and 288B FP4 (512 e2m1 + 32 E4M3 scales). The
        // element width is the model's head_dim, whatever the packing.
        for row_bytes in [1024usize, 528, 288, 512] {
            let mut g = geom();
            if let EngineGeometry::Paged { row_bytes: rb, .. } = &mut g {
                for l in 0..2 {
                    rb[5 * l] = row_bytes;
                }
            }
            let mut u = unit();
            if let KvUnit::PagedBlock { pools, .. } = &mut u {
                for l in 0..2 {
                    pools[5 * l] = vec![0u8; 16 * row_bytes];
                }
            }
            let page = HandoffPage::from_kv_unit(&u, &g).unwrap();
            let d = page.kept_descriptor(512).unwrap();
            assert_eq!(d.row_width, 512, "{row_bytes}B rows");
            assert_eq!(d.row_bytes, row_bytes);
        }
    }

    #[test]
    fn bad_magic_and_version_rejected() {
        let page = HandoffPage::from_kv_unit(&unit(), &geom()).unwrap();
        let mut buf = page.encode();
        buf[0] = b'X';
        assert!(HandoffPage::decode(&buf).is_err());
        let mut buf = page.encode();
        buf[4] = 99;
        assert!(HandoffPage::decode(&buf).is_err());
    }

    #[test]
    fn truncated_and_trailing_bytes_rejected() {
        let page = HandoffPage::from_kv_unit(&unit(), &geom()).unwrap();
        let buf = page.encode();
        assert!(HandoffPage::decode(&buf[..buf.len() - 1]).is_err());
        let mut long = buf.clone();
        long.push(0);
        assert!(HandoffPage::decode(&long).is_err());
    }

    #[test]
    fn geometry_mismatches_rejected() {
        // One pool off by a byte.
        let mut bad = unit();
        if let KvUnit::PagedBlock { pools, .. } = &mut bad {
            pools[0].pop();
        }
        let err = HandoffPage::from_kv_unit(&bad, &geom()).unwrap_err();
        assert!(err.to_string().contains("kv handoff"), "{err}");
        // Wrong pool count.
        let mut short = unit();
        if let KvUnit::PagedBlock { pools, .. } = &mut short {
            pools.truncate(9);
        }
        assert!(HandoffPage::from_kv_unit(&short, &geom()).is_err());
        // Snapshots have no pages.
        let snap = KvUnit::Snapshot {
            len: 4,
            bytes: vec![0; 8],
        };
        assert!(HandoffPage::from_kv_unit(&snap, &geom()).is_err());
        assert!(HandoffPage::from_kv_unit(
            &unit(),
            &EngineGeometry::Snapshot {
                n_self: 1,
                n_cross: 1,
                head_dim: 512,
                hidden: 64,
                index_dim: 16,
                swa_window: 128,
            }
        )
        .is_err());
    }

    #[test]
    fn scale_bytes_are_rejected_for_now() {
        let mut sf = unit();
        if let KvUnit::PagedBlock { k_sf, .. } = &mut sf {
            k_sf.push(1);
        }
        let err = HandoffPage::from_kv_unit(&sf, &geom()).unwrap_err();
        assert!(err.to_string().contains("scale bytes"), "{err}");
    }
}
