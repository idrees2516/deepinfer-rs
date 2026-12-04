//! P/D wire codec for the CPU golden engine's [`PrefixState`] (P2-11:
//! prefill/decode disaggregation).
//!
//! A prefix snapshot is serialized into the little-endian byte form
//! the `deepinfer-pd` protocol's `Snapshot` KV unit carries — the
//! exact f32 KV shadow rows, the DSA indexer-key rows (pre-projected
//! through the layer's `wk` at append time) and the SWA rings
//! (retention window + rows, oldest..newest). The format is
//! self-describing and strictly bounds-checked, so a corrupted or
//! hostile payload fails closed at decode instead of materializing
//! garbage caches; `decode_prefix_state` additionally validates the
//! layer counts and row widths against the model configuration the
//! caller hands in.
//!
//! The GPU paged engine does not use this codec — its transfers are
//! block-granular pool reads/writes (see
//! [`crate::device_model::DeviceModel::serve_pd_export`]), the same
//! shape the host-memory L2 tier spills. This module is the CPU
//! oracle's equivalent, which is what makes the whole disaggregated
//! stack testable end-to-end without a device: a snapshot round
//! through this codec is byte-stable and a restore from it is
//! bit-identical to the original caches.

use deepinfer_core::{ensure, Result};
use deepinfer_swa::SwaRingCache;

use crate::model::PrefixState;

/// Encodes one snapshot: layer counts, then per self layer the KV
/// shadow rows and indexer-key rows, then per cross layer the ring
/// (window, dim, row count, rows).
pub fn encode_prefix_state(snap: &PrefixState) -> Vec<u8> {
    let mut v = Vec::with_capacity(64);
    let put_usize = |v: &mut Vec<u8>, x: usize| {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    };
    put_usize(&mut v, snap.len);
    put_usize(&mut v, snap.kv_shadow.len());
    for rows in &snap.kv_shadow {
        put_usize(&mut v, rows.len());
        for &x in rows {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    put_usize(&mut v, snap.indexer_k.len());
    for parts in &snap.indexer_k {
        // The four materialized key-state buffers per layer (raw,
        // normed, quantized-complete, conv features).
        for blob in [&parts.raw, &parts.normed, &parts.quantized, &parts.cfeat] {
            put_usize(&mut v, blob.len());
            for &x in blob {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    put_usize(&mut v, snap.rings.len());
    for ring in &snap.rings {
        put_usize(&mut v, ring.window());
        put_usize(&mut v, ring.dim());
        let rows = ring.window_rows();
        put_usize(&mut v, rows.len());
        for row in rows {
            for &x in &row {
                v.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    v
}

/// A cursor over the encoded form (bounds-checked reads).
struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl Rd<'_> {
    fn usize(&mut self) -> Result<usize> {
        ensure!(
            self.b.len() >= self.p + 8,
            InvalidArgument,
            "prefix-state wire truncated (usize)"
        );
        let x = u64::from_le_bytes(self.b[self.p..self.p + 8].try_into().expect("8-byte slice"));
        self.p += 8;
        ensure!(x <= 1 << 34, OutOfRange, "prefix-state length out of range");
        Ok(x as usize)
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        ensure!(
            self.b.len() >= self.p + n * 4,
            InvalidArgument,
            "prefix-state wire truncated (rows)"
        );
        let mut v = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            v.push(f32::from_le_bytes(
                self.b[self.p..self.p + 4].try_into().expect("4-byte slice"),
            ));
            self.p += 4;
        }
        Ok(v)
    }
}

/// Decodes a snapshot, validating the shape against the model
/// configuration: `n_self` KV/indexer layer pairs, `n_cross` rings of
/// the configured window and hidden width, and rows consistent with
/// `len` tokens.
///
/// # Errors
/// [`deepinfer_core::Error::InvalidArgument`] on truncation or a
/// shape mismatch; [`deepinfer_core::Error::OutOfRange`] on absurd
/// lengths.
pub fn decode_prefix_state(
    bytes: &[u8],
    n_self: usize,
    n_cross: usize,
    head_dim: usize,
    hidden: usize,
    index_dim: usize,
    swa_window: usize,
) -> Result<PrefixState> {
    let mut r = Rd { b: bytes, p: 0 };
    let len = r.usize()?;
    ensure!(len > 0, InvalidArgument, "empty prefix snapshot");
    let n_kv = r.usize()?;
    ensure!(
        n_kv == n_self,
        InvalidArgument,
        "snapshot carries {n_kv} KV layers, model has {n_self}"
    );
    let mut kv_shadow = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        let n = r.usize()?;
        ensure!(
            n == len * head_dim,
            InvalidArgument,
            "KV shadow rows {n} != len*head_dim {}",
            len * head_dim
        );
        kv_shadow.push(r.f32s(n)?);
    }
    let n_ix = r.usize()?;
    ensure!(
        n_ix == n_self,
        InvalidArgument,
        "snapshot carries {n_ix} indexer layers, model has {n_self}"
    );
    let mut indexer_k = Vec::with_capacity(n_ix);
    for _ in 0..n_ix {
        // Structural checks only (multiples of the index dim, quantized
        // a prefix); the full semantic validation (rows == len, the
        // complete-block relation) happens at restore, with the model
        // configuration in hand.
        let mut blobs: [Vec<f32>; 4] = Default::default();
        for blob in &mut blobs {
            let n = r.usize()?;
            ensure!(
                n % index_dim == 0,
                InvalidArgument,
                "indexer-key blob {n} is not a multiple of index_dim {index_dim}"
            );
            *blob = r.f32s(n)?;
        }
        let [raw, normed, quantized, cfeat] = blobs;
        ensure!(
            quantized.len() <= normed.len()
                && cfeat.len() == normed.len()
                && raw.len() == normed.len(),
            InvalidArgument,
            "indexer-key blob lengths disagree (raw {}, normed {}, quantized {}, cfeat {})",
            raw.len(),
            normed.len(),
            quantized.len(),
            cfeat.len()
        );
        indexer_k.push(deepinfer_dsa::IndexerKeyParts {
            raw,
            normed,
            quantized,
            cfeat,
        });
    }
    let n_rings = r.usize()?;
    ensure!(
        n_rings == n_cross,
        InvalidArgument,
        "snapshot carries {n_rings} rings, model has {n_cross}"
    );
    let mut rings = Vec::with_capacity(n_rings);
    for _ in 0..n_rings {
        let window = r.usize()?;
        let dim = r.usize()?;
        ensure!(
            window == swa_window && dim == hidden,
            InvalidArgument,
            "ring {window}x{dim} != {swa_window}x{hidden}"
        );
        let n_rows = r.usize()?;
        ensure!(
            n_rows <= window,
            InvalidArgument,
            "ring carries {n_rows} rows beyond the window {window}"
        );
        let mut ring = SwaRingCache::new(window, dim);
        for _ in 0..n_rows {
            let row = r.f32s(dim)?;
            ring.push(&row)?;
        }
        rings.push(ring);
    }
    ensure!(
        r.b.len() == r.p,
        InvalidArgument,
        "prefix-state wire has {} trailing bytes",
        r.b.len() - r.p
    );
    Ok(PrefixState {
        len,
        kv_shadow,
        indexer_k,
        rings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    /// Round-trips a snapshot of a live tiny model: prefill, snapshot,
    /// encode/decode, restore into a fresh sequence, and continue —
    /// the continued tokens must match a no-transfer continuation
    /// bit-for-bit (the P/D contract at the CPU oracle).
    #[test]
    fn snapshot_roundtrip_restores_bit_identically() {
        let cfg = ModelConfig::v41_tiny();
        let mut m = crate::model::DeepSeekModel::random_init(&cfg, 2024).unwrap();
        let prompt: Vec<u32> = (0..24).map(|i| 100 + (i * 7) % 50).collect();
        let _ = m.prefill(0, &prompt).unwrap();
        let snap = m.snapshot_prefix(0, prompt.len()).unwrap();

        let bytes = encode_prefix_state(&snap);
        let back = decode_prefix_state(
            &bytes,
            cfg.n_self_layers,
            cfg.n_cross_layers,
            cfg.head_dim,
            cfg.hidden_size,
            cfg.dsa.num_heads * cfg.dsa.head_dim,
            cfg.swa_window,
        )
        .unwrap();
        assert_eq!(back.len, snap.len);
        assert_eq!(back.kv_shadow, snap.kv_shadow);
        assert_eq!(back.indexer_k, snap.indexer_k);
        assert_eq!(back.rings, snap.rings);

        // Restore into a fresh sequence and continue greedily; the
        // continuation must match the original's.
        m.restore_prefix(1, &back).unwrap();
        let mut a_last = prompt.last().copied().unwrap();
        let mut via_transfer = Vec::new();
        for _ in 0..6 {
            let fo = m.decode_out(1, a_last).unwrap();
            let t = fo
                .logits
                .iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap();
            via_transfer.push(t);
            a_last = t;
        }
        let mut b_last = prompt.last().copied().unwrap();
        let mut direct = Vec::new();
        for _ in 0..6 {
            let fo = m.decode_out(0, b_last).unwrap();
            let t = fo
                .logits
                .iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap();
            direct.push(t);
            b_last = t;
        }
        assert_eq!(via_transfer, direct, "transfer continuation matches");
    }

    #[test]
    fn hostile_payloads_fail_closed() {
        let cfg = ModelConfig::v41_tiny();
        let mut m = crate::model::DeepSeekModel::random_init(&cfg, 2024).unwrap();
        let prompt: Vec<u32> = (0..16).map(|i| 7 + i).collect();
        let _ = m.prefill(0, &prompt).unwrap();
        let snap = m.snapshot_prefix(0, prompt.len()).unwrap();
        let bytes = encode_prefix_state(&snap);
        let args = (
            cfg.n_self_layers,
            cfg.n_cross_layers,
            cfg.head_dim,
            cfg.hidden_size,
            cfg.dsa.num_heads * cfg.dsa.head_dim,
            cfg.swa_window,
        );
        // Truncations at every boundary.
        for cut in (0..bytes.len()).step_by(3) {
            assert!(
                decode_prefix_state(
                    &bytes[..cut],
                    args.0,
                    args.1,
                    args.2,
                    args.3,
                    args.4,
                    args.5
                )
                .is_err(),
                "cut at {cut} must fail"
            );
        }
        // Trailing bytes refused.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(
            decode_prefix_state(&trailing, args.0, args.1, args.2, args.3, args.4, args.5).is_err()
        );
        // Wrong layer counts refused.
        assert!(
            decode_prefix_state(&bytes, args.0 + 1, args.1, args.2, args.3, args.4, args.5)
                .is_err()
        );
        assert!(
            decode_prefix_state(&bytes, args.0, args.1 + 1, args.2, args.3, args.4, args.5)
                .is_err()
        );
        // Garbage refused.
        assert!(
            decode_prefix_state(&[0xff; 64], args.0, args.1, args.2, args.3, args.4, args.5)
                .is_err()
        );
    }
}
