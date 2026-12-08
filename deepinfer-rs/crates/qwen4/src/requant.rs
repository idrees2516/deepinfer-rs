//! Requantization tooling: an exact-layout **Q4_K encoder** (the inverse of
//! `deepinfer-strata`'s reference decoder — same 144-byte superblocks, the
//! 12-bit scale/min packing of `scale_min_k4`) and a **GGUF v3 writer**
//! that copies every metadata pair verbatim, so a requantized file keeps
//! the source's contracts (only the tensor types it is asked to shrink
//! change; everything else copies byte-verbatim — no roundtrip for the
//! experts, the Engram table, the embeddings or the norms).
//!
//! The dense-requant pass this powers is the constrained-hardware move: the
//! stock `UD-Q4_K_M` mix keeps the per-layer dense weights at Q8_0/Q5_K
//! (tuned for GPU offload); on an out-of-core CPU the dense sweep must fit
//! the page cache, so the dense tensors drop to Q4_K (~1.75 GB → ~1 GB)
//! while the already-4-bit experts, the IQ4_NL Engram table and the pinned
//! Q6_K lm head stay untouched.

use std::fs::File;
use std::io::Write as _;
use std::path::Path;

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::gguf::{GgufFile, MetaValue};
use deepinfer_strata::quant::GgmlType;

/// f32 → IEEE 754 binary16, round-to-nearest-even (the inverse of
/// strata's `fp16_to_f32`).
#[must_use]
pub fn f32_to_fp16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = i32::from(((bits >> 23) & 0xff) as u8) - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp >= 31 {
        // Overflow / inf / NaN: inf with the sign (NaN maps to inf here —
        // weight scales never are).
        return (sign | 0x7c00) as u16;
    }
    if exp <= 0 {
        // Subnormal half (or zero): renormalize.
        if exp < -10 {
            return sign as u16; // rounds to zero
        }
        let mant = mant | 0x0080_0000;
        let shift = 1 - exp;
        let mut m = mant >> (shift + 13);
        // round to nearest even on the dropped bits
        let dropped = mant & ((1u32 << (shift + 13)).saturating_sub(1));
        let half = 1u32 << (shift + 12);
        if dropped > half || (dropped == half && (m & 1) == 1) {
            m += 1;
        }
        return (sign | m) as u16;
    }
    let mut h = sign | (u32::from(exp as u8) << 10) | (mant >> 13);
    // Round to nearest even.
    let dropped = mant & 0x1fff;
    if dropped > 0x1000 || (dropped == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h as u16
}

/// The Q4_K scale/min packing (the inverse of the decoder's `scale_min_k4`):
/// 8 sub-block pairs in 12 bytes — low 6 bits of `q[j]`/`q[4+j]` carry
/// sub-block `j < 4`'s (sc, m), the top 2 bits carry sub-block `j + 4`'s
/// high bits, and bytes 8..12 carry the (sc, m) nibbles of sub-blocks 4..8.
fn pack_scales_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        q[4 + j] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
    }
    for j in 4..8 {
        q[4 + j] = (sc[j] & 0x0f) | ((m[j] & 0x0f) << 4);
    }
    q
}

/// Quantizes `src` (a multiple of 256 values) into `dst` as Q4_K blocks
/// (`dst.len() == src.len() / 256 * 144`). Per 32-value sub-block:
/// `d1 = (vmax − vmin)/15`, `m1 = −vmin`, represented as
/// `d_super × sc` / `min_super × m` with 6-bit integers, the values as
/// `q = round((v + m1)/d1)`.
///
/// # Errors
/// [`Error::InvalidArgument`] on a length that is not a 256 multiple or a
/// buffer mismatch.
pub fn quantize_row_q4k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    ensure!(src.len() % 256 == 0, InvalidArgument, "Q4_K needs a multiple of 256 values, got {n}", n = src.len());
    ensure!(
        dst.len() == src.len() / 256 * 144,
        InvalidArgument,
        "Q4_K output needs {want} bytes, got {got}",
        want = src.len() / 256 * 144,
        got = dst.len()
    );
    for (sb, chunk) in src.chunks(256).enumerate() {
        let base = sb * 144;
        // Per sub-block (d1, m1).
        let mut d1 = [0.0f32; 8];
        let mut m1 = [0.0f32; 8];
        for (j, sub) in chunk.chunks(32).enumerate() {
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &v in sub {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            d1[j] = (vmax - vmin) / 15.0;
            m1[j] = -vmin;
        }
        // The decode multiplies the fp16 super-scale by the raw 6-bit
        // integer (`d1 = d * sc`), so the super-scale is `max / 63`.
        let dmax = d1.iter().copied().fold(0.0f32, f32::max).max(1e-10) / 63.0;
        let mmax = m1.iter().copied().fold(0.0f32, f32::max).max(1e-10) / 63.0;
        let dsuper = d1.iter().copied().fold(0.0f32, f32::max).max(1e-10);
        let msuper = m1.iter().copied().fold(0.0f32, f32::max).max(1e-10);
        let mut sc = [0u8; 8];
        let mut mi = [0u8; 8];
        for j in 0..8 {
            sc[j] = ((d1[j] / dsuper * 63.0).round() as i32).clamp(0, 63) as u8;
            mi[j] = ((m1[j] / msuper * 63.0).round() as i32).clamp(0, 63) as u8;
        }
        let scales = pack_scales_k4(&sc, &mi);
        dst[base..base + 2].copy_from_slice(&f32_to_fp16(dmax).to_le_bytes());
        dst[base + 2..base + 4].copy_from_slice(&f32_to_fp16(mmax).to_le_bytes());
        dst[base + 4..base + 16].copy_from_slice(&scales);
        // The nibbles: per 64-value group, 32 low nibbles then 32 high.
        let mut q = base + 16;
        for (g, group) in chunk.chunks(64).enumerate() {
            let (ds, ms) = (2 * g, 2 * g + 1);
            let d_lo = dmax * f32::from(sc[ds]);
            let m_lo = mmax * f32::from(mi[ds]);
            let d_hi = dmax * f32::from(sc[ms]);
            let m_hi = mmax * f32::from(mi[ms]);
            let clampq = |v: f32, d: f32, m: f32| -> u8 {
                let q = ((v + m) / d.max(1e-10)).round() as i32;
                q.clamp(0, 15) as u8
            };
            for l in 0..32 {
                let lo = clampq(group[l], d_lo, m_lo);
                let hi = clampq(group[32 + l], d_hi, m_hi);
                dst[q + l] = lo | (hi << 4);
            }
            q += 32;
        }
    }
    Ok(())
}

/// The tensor-name substrings the dense pass shrinks (the per-layer dense
/// weights; never the experts, norms, embeddings, lm head or the table).
pub const DENSE_PATTERNS: &[&str] = &[
    "attn_qkv_gate",
    "ssm_out",
    "ssm_beta_alpha",
    "hc_attn_down_inject",
    "hc_attn_up",
    "hc_ffn_down_inject",
    "hc_ffn_up",
    "output_hc_down",
    "output_hc_up",
    "attn_q.",
    "attn_k.",
    "attn_v.",
    "attn_output",
    "indexer.q_proj",
    "indexer.k_proj",
    "ffn_gate_inp.",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ple_key",
    "ple_value",
];

/// Whether a tensor belongs to the dense pass.
#[must_use]
pub fn is_dense(name: &str) -> bool {
    DENSE_PATTERNS.iter().any(|p| name.contains(p))
}

/// Requantizes one tensor's raw bytes from any dequantizable type to
/// Q4_K. Rows are independent (`ne[0]` values each).
///
/// # Errors
/// Dequant/quant errors; [`Error::InvalidArgument`] on a row length that is
/// not a 256 multiple (the caller should have skipped those).
pub fn requant_tensor_q4k(ty: GgmlType, in_len: u64, rows: u64, src: &[u8]) -> Result<Vec<u8>> {
    ensure!(in_len % 256 == 0, InvalidArgument, "Q4_K rows need 256-multiples, got {in_len}");
    let row = in_len / 256 * 144;
    let mut out = Vec::with_capacity((rows * row) as usize);
    let mut vals = vec![0.0f32; in_len as usize];
    let row_src = ty.row_bytes(in_len)? as usize;
    for r in 0..rows as usize {
        let s = &src[r * row_src..(r + 1) * row_src];
        ty.dequant_row(s, &mut vals, in_len)?;
        let mut block = vec![0u8; row as usize];
        quantize_row_q4k(&vals, &mut block)?;
        out.extend_from_slice(&block);
    }
    Ok(out)
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.push(*x);
        }
        MetaValue::I8(x) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::U16(x) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I16(x) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I32(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*x));
        }
        MetaValue::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(out, s);
        }
        MetaValue::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I64(x) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::F64(x) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Arr(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            // The element type from the first item (empty arrays keep the
            // source's element type only implicitly — such keys are
            // re-emitted as empty string arrays, which the readers accept).
            if let Some(first) = items.first() {
                let et = match first {
                    MetaValue::U8(_) => 0u32,
                    MetaValue::I8(_) => 1,
                    MetaValue::U16(_) => 2,
                    MetaValue::I16(_) => 3,
                    MetaValue::U32(_) => 4,
                    MetaValue::I32(_) => 5,
                    MetaValue::F32(_) => 6,
                    MetaValue::Bool(_) => 7,
                    MetaValue::Str(_) => 8,
                    MetaValue::U64(_) => 10,
                    MetaValue::I64(_) => 11,
                    MetaValue::F64(_) => 12,
                    MetaValue::Arr(_) => 9,
                };
                out.extend_from_slice(&et.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    put_value_element(out, item);
                }
            } else {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&0u64.to_le_bytes());
            }
        }
    }
}

fn put_value_element(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => out.push(*x),
        MetaValue::I8(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(u8::from(*x)),
        MetaValue::Str(s) => put_str(out, s),
        MetaValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Arr(_) => {}
    }
}

/// Requantizes the dense tensors of `src` to Q4_K and copies everything
/// else byte-verbatim into a single-file GGUF at `dst`.
///
/// # Errors
/// I/O errors; dequant/quant errors on the shrunk tensors.
pub fn requant_dense(src: &Path, dst: &Path) -> Result<()> {
    use deepinfer_strata::gguf::shard_paths;
    use std::io::{Read, Seek, SeekFrom};
    let shards = shard_paths(src)?;
    // A split model's tensor list spans every shard; the metadata shard
    // (the first) carries the header keys. The `split.*` keys describe the
    // input split — drop them and emit a single-file model.
    let g = GgufFile::open(&shards[0])?;
    let mut files = Vec::with_capacity(shards.len());
    for p in &shards {
        files.push(File::open(p).map_err(|e| Error::Io(format!("open {}: {e}", p.display())))?);
    }
    let mut head = Vec::new();
    head.extend_from_slice(&0x4655_4747u32.to_le_bytes());
    head.extend_from_slice(&3u32.to_le_bytes());
    let mut total_tensors = 0usize;
    let mut shard_tensors: Vec<Vec<deepinfer_strata::gguf::TensorInfo>> = Vec::new();
    for p in &shards {
        let sg = GgufFile::open(p)?;
        total_tensors += sg.tensors.len();
        shard_tensors.push(sg.tensors.clone());
    }
    let kv_pairs: Vec<&(String, MetaValue)> = g.kv.iter().filter(|(k, _)| !k.starts_with("split.")).collect();
    head.extend_from_slice(&(total_tensors as u64).to_le_bytes());
    head.extend_from_slice(&(kv_pairs.len() as u64).to_le_bytes());
    for (k, v) in &kv_pairs {
        put_str(&mut head, k);
        put_value(&mut head, v);
    }
    // The tensor directory: (name, dims, type, offset) with offsets
    // relative to the data section start.
    struct Entry {
        name: String,
        dims: [u64; 4],
        n_dims: u32,
        ty_id: u32,
        src_shard: usize,
        src_start: u64,
        src_len: u64,
        data: Option<Vec<u8>>, // the requantized bytes (dense only)
    }
    let mut entries = Vec::new();
    for (si, ts) in shard_tensors.iter().enumerate() {
        let g2 = GgufFile::open(&shards[si])?;
        for t in ts {
            let (start, len) = g2.tensor_span(&t.name)?;
            let dense = is_dense(&t.name)
                && t.ty != GgmlType::Q4K
                && t.ty != GgmlType::Q4_0
                && t.ty != GgmlType::Iq4Xs
                && t.ty != GgmlType::Iq4Nl
                && t.ty != GgmlType::Mxfp4
                && t.dims[0] % 256 == 0
                && matches!(
                    t.ty,
                    GgmlType::Q8_0 | GgmlType::Q5K | GgmlType::Q6K | GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32
                );
            let mut data = None;
            if dense {
                let rows = t.dims[1..t.n_dims as usize].iter().copied().product::<u64>();
                let mut raw = vec![0u8; len as usize];
                files[si].seek(SeekFrom::Start(start)).map_err(|e| Error::Io(format!("seek: {e}")))?;
                files[si].read_exact(&mut raw).map_err(|e| Error::Io(format!("read {}: {e}", t.name)))?;
                data = Some(requant_tensor_q4k(t.ty, t.dims[0], rows, &raw)?);
            }
            entries.push(Entry {
                name: t.name.clone(),
                dims: t.dims,
                n_dims: t.n_dims,
                ty_id: if data.is_some() { GgmlType::Q4K.id() } else { t.ty.id() },
                src_shard: si,
                src_start: start,
                src_len: len,
                data,
            });
        }
    }
    let mut dir = Vec::new();
    let mut data_off = 0u64;
    let mut offsets = Vec::new();
    for e in &entries {
        let aligned = data_off.div_ceil(32) * 32;
        offsets.push(aligned);
        data_off = aligned + e.data.as_ref().map_or(e.src_len, |d| d.len() as u64);
    }
    for (e, off) in entries.iter().zip(&offsets) {
        put_str(&mut dir, &e.name);
        dir.extend_from_slice(&e.n_dims.to_le_bytes());
        for d in &e.dims[..e.n_dims as usize] {
            dir.extend_from_slice(&d.to_le_bytes());
        }
        dir.extend_from_slice(&e.ty_id.to_le_bytes());
        dir.extend_from_slice(&off.to_le_bytes());
    }
    let mut out = File::create(dst).map_err(|e| Error::Io(format!("create {}: {e}", dst.display())))?;
    out.write_all(&head).and_then(|_| out.write_all(&dir)).map_err(|e| Error::Io(format!("write header: {e}")))?;
    let mut pos = head.len() as u64 + dir.len() as u64;
    let data_start = pos.div_ceil(32) * 32;
    while pos < data_start {
        out.write_all(&[0u8])?;
        pos += 1;
    }
    let zeros = [0u8; 4096];
    for (e, off) in entries.iter().zip(&offsets) {
        while pos < data_start + off {
            let n = ((data_start + off - pos) as usize).min(4096);
            out.write_all(&zeros[..n])?;
            pos += n as u64;
        }
        match &e.data {
            Some(d) => out.write_all(d).map_err(|err| Error::Io(format!("write {}: {err}", e.name)))?,
            None => {
                // Stream large tensors in 64 MiB windows (the Engram table
                // is 11.5 GB — never buffered whole).
                use std::os::unix::fs::FileExt as _;
                let mut buf = vec![0u8; (64 << 20).min(e.src_len as usize)];
                let mut done = 0u64;
                while done < e.src_len {
                    let n = buf.len().min((e.src_len - done) as usize);
                    files[e.src_shard]
                        .read_exact_at(&mut buf[..n], e.src_start + done)
                        .map_err(|err| Error::Io(format!("read {}: {err}", e.name)))?;
                    out.write_all(&buf[..n]).map_err(|err| Error::Io(format!("write {}: {err}", e.name)))?;
                    done += n as u64;
                }
            }
        }
        pos += e.data.as_ref().map_or(e.src_len, |d| d.len() as u64);
    }
    out.flush().map_err(|e| Error::Io(format!("flush: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_strata::quant::{fp16_to_f32, GgmlType};

    fn lcg(seed: u64) -> impl Iterator<Item = u64> {
        let mut s = seed | 1;
        std::iter::repeat_with(move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        })
    }

    #[test]
    fn fp16_roundtrip_is_close() {
        let mut s = 7u64;
        for _ in 0..4096 {
            s = lcg(s).next().expect("rng");
            let v = ((s as i64 % 2000) as f32) / 100.0 - 10.0;
            let h = f32_to_fp16(v);
            let back = fp16_to_f32(h);
            assert!((back - v).abs() / v.abs().max(1e-3) < 1e-3, "{v} -> {back}");
        }
    }

    #[test]
    fn q4k_roundtrip_error_is_bounded() {
        // Gaussian-ish data through my encoder and strata's decoder.
        let vals: Vec<f32> = lcg(99)
            .take(256 * 16)
            .map(|r| {
                let u1 = (r % 1000) as f32 / 1000.0;
                let u2 = ((r / 1000) % 1000) as f32 / 1000.0;
                (-2.0 * (u1 + 1e-9).ln()).sqrt() * (2.0f32 * std::f32::consts::PI * u2).cos()
            })
            .collect();
        let mut q = vec![0u8; vals.len() / 256 * 144];
        quantize_row_q4k(&vals, &mut q).expect("quantize");
        let mut back = vec![0.0f32; vals.len()];
        GgmlType::Q4K.dequant_row(&q, &mut back, vals.len() as u64).expect("dequant");
        let mut sq = 0.0f64;
        let mut sum = 0.0f64;
        for (a, b) in vals.iter().zip(back.iter()) {
            sq += f64::from((a - b) * (a - b));
            sum += f64::from(a * a);
        }
        let rmse = (sq / sum).sqrt();
        assert!(rmse < 0.08, "Q4_K relative RMSE {rmse} too high");
    }
}
