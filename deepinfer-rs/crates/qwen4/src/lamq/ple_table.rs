//! The compact Layer-1 n-gram table reader (`ple_ngram.bin` +
//! `ple_ngram_index.bin` + `ple_ngram_meta.*`) — 160 million rows in
//! ~6.9 GB, frequency-bucketed: a u8 bucket id per row plus per-block
//! per-bucket prefixes resolve a row id to `(bucket, slot)`; the slot's
//! payload decodes through the same codecs as every other matrix and
//! unrotates with the bucket's ±1 signs. The hottest contiguous bucket
//! prefix pins into RAM under a byte budget; the rest stream via
//! `pread` exactly like the reference reader.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use deepinfer_core::{ensure, Error, Result};

use super::fmt as lf;
use super::st::StFile;

/// One frequency bucket's placement.
pub struct PleBucket {
    /// The format (`mean`, `zero`, `fp16`, a trellis or lm form).
    pub fmt: String,
    /// The bucket's rows.
    pub rows: usize,
    /// Bytes per row.
    pub row_bytes: usize,
    /// The bucket's payload offset in `ple_ngram.bin`.
    pub byte_offset: u64,
    /// Pinned payload (when within the RAM budget).
    pub pinned: Option<Vec<u8>>,
}

/// The reader.
pub struct PleTable {
    bin: File,
    /// The table width.
    pub dim: usize,
    /// Total rows.
    pub num_rows: usize,
    /// Rows per block (4096).
    pub block_rows: usize,
    /// The buckets.
    pub buckets: Vec<PleBucket>,
    /// Per-bucket ±1 signs.
    bucket_s_in: HashMap<usize, Vec<f32>>,
    /// Per-bucket mean vectors (the `mean` format's payload).
    bucket_mean: HashMap<usize, Vec<f32>>,
    /// One u8 bucket id per row.
    bucket_ids: Vec<u8>,
    /// Per-block per-bucket row-count prefixes.
    block_prefix: Vec<u32>,
    /// Distinct buckets.
    n_buckets: usize,
    /// The shared LUTs by format.
    luts: HashMap<String, Vec<f32>>,
    /// Pinned bytes.
    pub pinned_bytes: usize,
    /// Stats.
    pub ram_hits: usize,
    pub disk_reads: usize,
}

impl PleTable {
    /// Opens the table from a pack directory.
    ///
    /// # Errors
    /// IO and parse errors; [`Error::InvalidArgument`] on inconsistent
    /// metadata.
    pub fn open(dir: &Path, luts: HashMap<String, Vec<f32>>, pin_budget: usize) -> Result<PleTable> {
        let meta_path = dir.join("ple_ngram_meta.json");
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| Error::Io(format!("read ple_ngram_meta.json: {e}")))?;
        let meta = super::st::mini_json::from_slice(text.as_bytes())?;
        let num_rows = meta.get("num_rows").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let dim = meta.get("dim").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let block_rows = meta.get("block_rows").and_then(|v| v.as_u64()).unwrap_or(4096) as usize;
        ensure!(num_rows > 0 && dim > 0, InvalidArgument, "ple meta rows/dim");
        let buckets_meta = meta.get("buckets").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let n_buckets = buckets_meta.len();

        // The per-bucket signs and means (~10 KB total).
        let mut bucket_s_in = HashMap::new();
        let mut bucket_mean = HashMap::new();
        let mst = StFile::open(dir.join("ple_ngram_meta.safetensors"))?;
        for name in mst.tensors.keys() {
            let Some((kb_s, kind)) = name.split_once('.') else { continue };
            let Ok(kb) = kb_s[1..].parse::<usize>() else { continue };
            if kind == "s_in" {
                bucket_s_in.insert(kb, mst.read_f32(name)?);
            } else if kind == "mean" {
                bucket_mean.insert(kb, mst.read_f32(name)?);
            }
        }

        // The index: [bucket_ids u8 × num_rows][block_prefix u32 ×
        // blocks × buckets].
        let idx = File::open(dir.join("ple_ngram_index.bin"))
            .map_err(|e| Error::Io(format!("open ple_ngram_index.bin: {e}")))?;
        let idx_len = idx.metadata().map_err(|e| Error::Io(format!("ple index stat: {e}")))?.len() as usize;
        let n_blk = num_rows.div_ceil(block_rows);
        let want = num_rows + n_blk * n_buckets * 4;
        ensure!(idx_len >= want, InvalidArgument, "ple index has {idx_len} bytes, wants {want}");
        let mut idx_buf = vec![0u8; want];
        idx.read_exact_at(&mut idx_buf, 0)
            .map_err(|e| Error::Io(format!("read the ple index: {e}")))?;
        let bucket_ids = idx_buf[..num_rows].to_vec();
        let mut block_prefix = Vec::with_capacity(n_blk * n_buckets);
        for c in idx_buf[num_rows..].chunks_exact(4) {
            block_prefix.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }

        let bin = File::open(dir.join("ple_ngram.bin"))
            .map_err(|e| Error::Io(format!("open ple_ngram.bin: {e}")))?;
        let mut buckets = Vec::with_capacity(n_buckets);
        let mut pinned_bytes = 0usize;
        for (kb, bm) in buckets_meta.iter().enumerate() {
            let fmt = bm.get("fmt").and_then(|v| v.as_str()).unwrap_or("mean").to_string();
            let rows = bm.get("rows").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let row_bytes = bm.get("row_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let byte_offset = bm.get("byte_offset").and_then(|v| v.as_u64()).unwrap_or(0);
            let nbytes = bm.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let nbytes = if nbytes == 0 { rows * row_bytes } else { nbytes };
            let mut pinned = None;
            if fmt != "mean" && fmt != "zero" && nbytes > 0 && pinned_bytes + nbytes <= pin_budget {
                let mut buf = vec![0u8; nbytes];
                if bin.read_exact_at(&mut buf, byte_offset).is_ok() {
                    pinned_bytes += nbytes;
                    pinned = Some(buf);
                }
            }
            buckets.push(PleBucket { fmt, rows, row_bytes, byte_offset, pinned });
        }
        Ok(PleTable {
            bin,
            dim,
            num_rows,
            block_rows,
            buckets,
            bucket_s_in,
            bucket_mean,
            bucket_ids,
            block_prefix,
            n_buckets,
            luts,
            pinned_bytes,
            ram_hits: 0,
            disk_reads: 0,
        })
    }

    /// Looks up `rows` row ids (`rows.len() × dim` values, deduplicated
    /// reads exactly like the reference).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on out-of-range rows; IO errors.
    pub fn lookup(&mut self, rows: &[u64]) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; rows.len() * self.dim];
        let mut wrow = vec![0.0f32; self.dim];
        for (i, &r) in rows.iter().enumerate() {
            let r = usize::try_from(r).map_err(|_| Error::invalid("ple row id"))?;
            ensure!(r < self.num_rows, InvalidArgument, "ple row {r} leaves the {} rows", self.num_rows);
            let bi = r / self.block_rows;
            let kb = self.bucket_ids[r] as usize;
            let base = bi * self.block_rows;
            let prev = self.bucket_ids[base..r].iter().filter(|&&b| b as usize == kb).count();
            let loc = self.block_prefix[bi * self.n_buckets + kb] as usize + prev;
            let bk = &self.buckets[kb];
            match bk.fmt.as_str() {
                "mean" => {
                    let mean = self
                        .bucket_mean
                        .get(&kb)
                        .ok_or_else(|| Error::invalid(format!("ple bucket {kb} has no mean")))?;
                    out[i * self.dim..(i + 1) * self.dim].copy_from_slice(mean);
                    continue;
                }
                "zero" => continue,
                "fp16" => {
                    let off = bk.byte_offset as usize + loc * self.dim * 2;
                    let mut raw = vec![0u8; self.dim * 2];
                    self.read_bin(&mut raw, off)?;
                    for (c, o) in out[i * self.dim..(i + 1) * self.dim].iter_mut().enumerate() {
                        let h = u16::from_le_bytes([raw[c * 2], raw[c * 2 + 1]]);
                        *o = f32::from_bits(u32::from(h) << 16);
                    }
                    continue;
                }
                fmt => {
                    let rb = bk.row_bytes;
                    let codes_len = rb - 2;
                    let off = bk.byte_offset as usize + loc * rb;
                    let raw: Vec<u8> = if let Some(p) = &bk.pinned {
                        self.ram_hits += 1;
                        p[loc * rb..(loc + 1) * rb].to_vec()
                    } else {
                        self.disk_reads += 1;
                        let mut raw = vec![0u8; rb];
                        self.read_bin(&mut raw, off)?;
                        raw
                    };
                    let scale = u16::from_le_bytes([raw[codes_len], raw[codes_len + 1]]);
                    let lut: Vec<f32> = self
                        .luts
                        .get(fmt)
                        .cloned()
                        .ok_or_else(|| Error::invalid(format!("ple bucket fmt {fmt} has no lut")))?;
                    if lf::is_rtr_fmt(fmt) {
                        let lut4096: &[f32; 4096] =
                            lut.as_slice().try_into().map_err(|_| Error::invalid("ple trellis lut"))?;
                        lf::decode_trellis_row(&raw[..codes_len], scale, lut4096, self.dim, fmt, &mut wrow)?;
                    } else {
                        let bits: u32 = fmt
                            .strip_prefix("lm")
                            .and_then(|b| b.parse().ok())
                            .ok_or_else(|| Error::invalid(format!("ple fmt {fmt}")))?;
                        lf::decode_lm_row(&raw[..codes_len], scale, &lut, self.dim, bits, &mut wrow)?;
                    }
                    lf::fwht(&mut wrow)?;
                    if let Some(s) = self.bucket_s_in.get(&kb) {
                        for (v, sv) in wrow.iter_mut().zip(s.iter()) {
                            *v *= sv;
                        }
                    }
                    out[i * self.dim..(i + 1) * self.dim].copy_from_slice(&wrow);
                }
            }
        }
        Ok(out)
    }

    fn read_bin(&self, buf: &mut [u8], off: usize) -> Result<()> {
        self.bin
            .read_exact_at(buf, off as u64)
            .map_err(|e| Error::Io(format!("ple pread at {off}: {e}")))
    }
}
