//! The LAMQ store: the registry of packed tensors the tier serves
//! through **virtual regions** (a `Region` whose `shard` is the LAMQ
//! marker and whose `start` is an index into the store), plus the two
//! bucketed readers — the input embedding (row gather) and the output
//! head (vocab-wide GEMV) — and the cold-expert slabs.
//!
//! Everything is `Arc`-shared and immutable after load: the store is
//! read across the pool's threads.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use deepinfer_core::{ensure, Error, Result};

use super::fmt as lf;
use super::linear::LamqLinear;
use super::st::{mini_json, StFile};

/// The shard id that marks a virtual LAMQ region.
pub const LAMQ_SHARD: usize = usize::MAX;

/// One registered tensor kind.
pub enum LamqTensor {
    /// A packed (or dense-f32) matrix served as a linear.
    Packed(Arc<LamqLinear>),
    /// A plain f32 matrix (routers, gates, small steering weights):
    /// `[m, n]` row-major, with its shape.
    Dense(Arc<Vec<f32>>, usize, usize),
    /// The bucketed embedding (row gather).
    Embed(Arc<LamqEmbed>),
    /// The PLE n-gram table (the bucketed reader).
    Ple(Arc<std::sync::Mutex<super::ple_table::PleTable>>),
    /// The bucketed output head (vocab-wide GEMV).
    Head(Arc<LamqHead>),
}

/// The registry itself.
#[derive(Default)]
pub struct LamqStore {
    /// Index -> tensor.
    pub tensors: Vec<LamqTensor>,
    /// The shared global LUTs by format name.
    pub luts: HashMap<String, Arc<Vec<f32>>>,
    /// The trellis LUTs as fixed 4096 arrays (the hot loop's gather).
    pub lut4096_by_fmt: HashMap<String, [f32; 4096]>,
}

impl LamqStore {
    /// Registers a tensor, returning its index.
    pub fn push(&mut self, t: LamqTensor) -> usize {
        self.tensors.push(t);
        self.tensors.len() - 1
    }

    /// Adds a global LUT (from `luts.safetensors`).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a wrong size.
    pub fn add_lut(&mut self, fmt: &str, values: Vec<f32>) -> Result<()> {
        if lf::is_rtr_fmt(fmt) {
            ensure!(values.len() == 4096, InvalidArgument, "lut {fmt} has {} entries", values.len());
            let mut arr = [0.0f32; 4096];
            arr.copy_from_slice(&values);
            self.lut4096_by_fmt.insert(fmt.to_string(), arr);
        } else {
            let want = fmt
                .strip_prefix("lm")
                .and_then(|b| b.parse::<u32>().ok())
                .map(|b| 1usize << b)
                .unwrap_or(0);
            ensure!(
                values.len() == want,
                InvalidArgument,
                "lut {fmt} has {} entries, want {want}",
                values.len()
            );
        }
        self.luts.insert(fmt.to_string(), Arc::new(values));
        Ok(())
    }

    /// The 4096-entry trellis LUT of a format (when shared).
    #[must_use]
    pub fn trellis_lut(&self, fmt: &str) -> Option<&[f32; 4096]> {
        self.lut4096_by_fmt.get(fmt)
    }
}

// ---------------------------------------------------------------------------
// The bucketed embedding
// ---------------------------------------------------------------------------

/// One embedding bucket.
pub struct EmbedBucket {
    /// The format (`fp16`, a trellis or an lm form).
    pub fmt: String,
    /// Rows in this bucket.
    pub m: usize,
    /// The packed payload (`fp16` carries bf16 rows).
    pub codes: Arc<Vec<u8>>,
    /// Per-row f16 scales.
    pub scales: Arc<Vec<u16>>,
    /// The ±1 signs (the rows are stored rotated; the gather unrotates
    /// them through the inverse transform).
    pub s_in: Arc<Vec<f32>>,
    /// This bucket's LUT when it is not shared.
    pub lut: Option<Arc<Vec<f32>>>,
}

/// The bucketed input embedding (`embed_packed.safetensors` +
/// `embed_meta.json`).
pub struct LamqEmbed {
    /// The embedding width.
    pub dim: usize,
    /// Row id -> bucket.
    pub row_to_bucket: Arc<Vec<u8>>,
    /// Row id -> the row's slot inside its bucket.
    pub row_to_local: Arc<Vec<u32>>,
    /// The buckets.
    pub buckets: Vec<EmbedBucket>,
}

impl LamqEmbed {
    /// Gathers `rows.len()` embedding rows into `out` (row-major,
    /// `rows.len() * dim` values).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an out-of-range row; codec
    /// errors.
    pub fn gather(&self, luts: &HashMap<String, Arc<Vec<f32>>>, rows: &[u64], out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() == rows.len() * self.dim,
            DimensionMismatch,
            "embed gather buffer {} for {} rows",
            out.len(),
            rows.len()
        );
        let mut wrow = vec![0.0f32; self.dim];
        for (i, &r) in rows.iter().enumerate() {
            let r = usize::try_from(r).map_err(|_| Error::invalid("embed row"))?;
            let kb = *self
                .row_to_bucket
                .get(r)
                .ok_or_else(|| Error::invalid(format!("embed row {r} out of range")))? as usize;
            let loc = self.row_to_local[r] as usize;
            let bk = &self.buckets[kb];
            let dst = &mut out[i * self.dim..(i + 1) * self.dim];
            match bk.fmt.as_str() {
                "fp16" => {
                    for (c, o) in dst.iter_mut().enumerate() {
                        let h = u16::from_le_bytes([
                            bk.codes[loc * self.dim * 2 + c * 2],
                            bk.codes[loc * self.dim * 2 + c * 2 + 1],
                        ]);
                        *o = f32::from_bits(u32::from(h) << 16);
                    }
                }
                fmt => {
                    let lut: &[f32] = match &bk.lut {
                        Some(l) => l,
                        None => luts
                            .get(fmt)
                            .ok_or_else(|| Error::invalid(format!("no lut for embedding bucket {fmt}")))?
                            .as_slice(),
                    };
                    if lf::is_rtr_fmt(fmt) {
                        let wpr = lf::rtr_wpr(self.dim, fmt)?;
                        let lut4096: &[f32; 4096] =
                            lut.try_into().map_err(|_| Error::invalid("embedding trellis lut"))?;
                        let bytes = &bk.codes[loc * wpr * 4..(loc + 1) * wpr * 4];
                        lf::decode_trellis_row(bytes, bk.scales[loc], lut4096, self.dim, fmt, &mut wrow)?;
                    } else {
                        let bits: u32 = fmt
                            .strip_prefix("lm")
                            .and_then(|b| b.parse().ok())
                            .ok_or_else(|| Error::invalid(format!("embedding fmt {fmt}")))?;
                        let per = super::linear::lm_row_bytes(self.dim, bits)?;
                        let bytes = &bk.codes[loc * per..(loc + 1) * per];
                        lf::decode_lm_row(bytes, bk.scales[loc], lut, self.dim, bits, &mut wrow)?;
                    }
                    // The rows are stored rotated: unrotate (the inverse
                    // transform = FWHT, then the signs).
                    lf::fwht(&mut wrow)?;
                    for (v, s) in wrow.iter_mut().zip(bk.s_in.iter()) {
                        *v *= s;
                    }
                    dst.copy_from_slice(&wrow);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The bucketed output head
// ---------------------------------------------------------------------------

/// One head bucket.
pub struct HeadBucket {
    /// The format.
    pub fmt: String,
    /// Rows in this bucket.
    pub m: usize,
    /// The vocab row ids this bucket holds (in bucket order).
    pub rows: Arc<Vec<u32>>,
    /// The packed payload.
    pub codes: Arc<Vec<u8>>,
    /// Per-row f16 scales.
    pub scales: Arc<Vec<u16>>,
    /// The input-side ±1 signs (this bucket's rotation).
    pub s_in: Arc<Vec<f32>>,
    /// The bucket's LUT when not shared.
    pub lut: Option<Arc<Vec<f32>>>,
}

/// The bucketed output head (`head_packed.safetensors` +
/// `head_meta.json`): GEMV over the whole vocabulary.
pub struct LamqHead {
    /// The model width.
    pub dim: usize,
    /// The vocabulary.
    pub vocab: usize,
    /// The buckets, in file order.
    pub buckets: Vec<HeadBucket>,
}

impl LamqHead {
    /// `y = x @ Wᵀ` over the whole vocabulary (`y.len() == vocab`).
    ///
    /// # Errors
    /// Codec and shape errors.
    pub fn gemv(&self, luts: &HashMap<String, Arc<Vec<f32>>>, x: &[f32], y: &mut [f32]) -> Result<()> {
        ensure!(x.len() == self.dim && y.len() == self.vocab, DimensionMismatch, "head gemv shapes");
        let mut wrow = vec![0.0f32; self.dim];
        for bk in &self.buckets {
            let lut: &[f32] = match &bk.lut {
                Some(l) => l,
                None => luts
                    .get(&bk.fmt)
                    .ok_or_else(|| Error::invalid(format!("no lut for head bucket {}", bk.fmt)))?
                    .as_slice(),
            };
            // The input rotation is per bucket (fp16 buckets are stored
            // unrotated).
            let mut xr = x.to_vec();
            if bk.fmt != "fp16" {
                lf::rht_in(&mut xr, &bk.s_in)?;
            }
            for r in 0..bk.m {
                if bk.fmt == "fp16" {
                    for (c, o) in wrow.iter_mut().enumerate() {
                        let h = u16::from_le_bytes([
                            bk.codes[r * self.dim * 2 + c * 2],
                            bk.codes[r * self.dim * 2 + c * 2 + 1],
                        ]);
                        *o = f32::from_bits(u32::from(h) << 16);
                    }
                } else if lf::is_rtr_fmt(&bk.fmt) {
                    let wpr = lf::rtr_wpr(self.dim, &bk.fmt)?;
                    let lut4096: &[f32; 4096] =
                        lut.try_into().map_err(|_| Error::invalid("head trellis lut"))?;
                    let bytes = &bk.codes[r * wpr * 4..(r + 1) * wpr * 4];
                    lf::decode_trellis_row(bytes, bk.scales[r], lut4096, self.dim, &bk.fmt, &mut wrow)?;
                } else {
                    let bits: u32 = bk
                        .fmt
                        .strip_prefix("lm")
                        .and_then(|b| b.parse().ok())
                        .ok_or_else(|| Error::invalid(format!("head fmt {}", bk.fmt)))?;
                    let per = super::linear::lm_row_bytes(self.dim, bits)?;
                    let bytes = &bk.codes[r * per..(r + 1) * per];
                    lf::decode_lm_row(bytes, bk.scales[r], lut, self.dim, bits, &mut wrow)?;
                }
                y[bk.rows[r] as usize] = dot_row(&wrow, &xr);
            }
        }
        Ok(())
    }
}

/// The deterministic lane-16 dot (the linear module's kernel, shared).
#[inline]
pub fn dot_row(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut lane = [0.0f32; 16];
    let n16 = n & !15;
    let mut c = 0;
    while c < n16 {
        for t in 0..16 {
            lane[t] += a[c + t] * b[c + t];
        }
        c += 16;
    }
    while c < n {
        lane[(c - n16) & 15] += a[c] * b[c];
        c += 1;
    }
    let mut t = 0.0f32;
    for v in lane {
        t += v;
    }
    t
}

// ---------------------------------------------------------------------------
// Cold experts
// ---------------------------------------------------------------------------

/// One cold expert's raw payload (parsed out of the layer's cold blob).
pub struct ColdExpert {
    /// The gu side's format name.
    pub gu_fmt: String,
    /// The dn side's format name.
    pub dn_fmt: String,
    /// gu codes (`[2I, wpr]` u32 words as bytes).
    pub gu_codes: Arc<Vec<u8>>,
    /// gu per-row f16 scales.
    pub gu_scales: Arc<Vec<u16>>,
    /// gu output signs (`2I` values) when rotated.
    pub gu_s_out: Option<Arc<Vec<f32>>>,
    /// dn codes.
    pub dn_codes: Arc<Vec<u8>>,
    /// dn per-row f16 scales.
    pub dn_scales: Arc<Vec<u16>>,
    /// dn input signs (`I` values).
    pub dn_s_in: Arc<Vec<f32>>,
    /// dn output signs when rotated.
    pub dn_s_out: Option<Arc<Vec<f32>>>,
}

/// The parsed cold-index entry.
struct ColdEntry {
    offset: u64,
    nbytes: usize,
    gu_fmt: String,
    dn_fmt: String,
    parts: Vec<(u8, String, usize)>,
}

/// The cold-expert LRU over the layers' blobs (the reference
/// `ColdExpertBlobStore`).
pub struct ColdStore {
    files: Vec<std::fs::File>,
    index: Vec<HashMap<usize, ColdEntry>>,
    cache: Mutex<ColdCache>,
    budget: usize,
}

struct ColdCache {
    map: HashMap<(usize, usize), Arc<ColdExpert>>,
    lru: Vec<(usize, usize)>,
    bytes: usize,
    hits: usize,
    misses: usize,
}

impl ColdStore {
    /// Opens every layer's cold blob per the layer metas (parsed JSON).
    ///
    /// # Errors
    /// [`Error::Io`] on open failure; [`Error::InvalidArgument`] on a
    /// malformed index.
    pub fn open(dir: &std::path::Path, layer_metas: &[mini_json::Value]) -> Result<ColdStore> {
        let mut files = Vec::new();
        let mut index = Vec::new();
        for m in layer_metas {
            let exp = m.get("experts").and_then(|v| v.as_object());
            let Some(exp) = exp else {
                index.push(HashMap::new());
                continue;
            };
            let Some(cfile) = exp.get("cold_file").and_then(|v| v.as_str()) else {
                index.push(HashMap::new());
                continue;
            };
            let f = std::fs::File::open(dir.join(cfile))
                .map_err(|e| Error::Io(format!("open cold blob {cfile}: {e}")))?;
            files.push(f);
            let mut map = HashMap::new();
            if let Some(ci) = exp.get("cold_index").and_then(|v| v.as_object()) {
                for (eid, entry) in ci {
                    let eid: usize = eid
                        .parse()
                        .map_err(|_| Error::invalid(format!("cold expert id {eid}")))?;
                    let obj = entry.as_object().ok_or_else(|| Error::invalid("cold entry"))?;
                    let offset = obj
                        .get("offset")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| Error::invalid("cold offset"))?;
                    let nbytes = obj
                        .get("nbytes")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| Error::invalid("cold nbytes"))? as usize;
                    let gu_fmt = obj
                        .get("gu_fmt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("rtr2")
                        .to_string();
                    let dn_fmt = obj
                        .get("dn_fmt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("rtr3")
                        .to_string();
                    let mut parts = Vec::new();
                    for p in obj.get("parts").and_then(|v| v.as_array()).unwrap_or(&Vec::new()) {
                        let po = p.as_object().ok_or_else(|| Error::invalid("cold part"))?;
                        parts.push((
                            match po.get("side").and_then(|v| v.as_str()) {
                                Some("gu") => b'g',
                                _ => b'd',
                            },
                            po.get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string(),
                            po.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                        ));
                    }
                    map.insert(eid, ColdEntry { offset, nbytes, gu_fmt, dn_fmt, parts });
                }
            }
            index.push(map);
        }
        Ok(ColdStore {
            files,
            index,
            cache: Mutex::new(ColdCache { map: HashMap::new(), lru: Vec::new(), bytes: 0, hits: 0, misses: 0 }),
            budget: 256 * 1024 * 1024,
        })
    }

    /// Reads one cold expert's payload (LRU cached).
    ///
    /// # Errors
    /// [`Error::Io`] on read failure; [`Error::InvalidArgument`] when
    /// the expert is absent.
    pub fn get(&self, layer: usize, expert: usize) -> Result<Arc<ColdExpert>> {
        {
            let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(p) = c.map.get(&(layer, expert)).cloned() {
                c.hits += 1;
                if let Some(pos) = c.lru.iter().position(|&k| k == (layer, expert)) {
                    c.lru.remove(pos);
                    c.lru.push((layer, expert));
                }
                return Ok(p);
            }
            c.misses += 1;
        }
        let entry = self
            .index
            .get(layer)
            .and_then(|m| m.get(&expert))
            .ok_or_else(|| Error::invalid(format!("cold expert {layer}/{expert} missing")))?;
        let mut raw = vec![0u8; entry.nbytes];
        use std::os::unix::fs::FileExt as _;
        self.files
            .get(layer)
            .ok_or_else(|| Error::invalid(format!("cold blob {layer} missing")))?
            .read_exact_at(&mut raw, entry.offset)
            .map_err(|e| Error::Io(format!("read cold expert {layer}/{expert}: {e}")))?;
        let mut pos = 0usize;
        let mut gu_codes: Option<Vec<u8>> = None;
        let mut gu_scales: Option<Vec<u16>> = None;
        let mut gu_s_out_bits: Option<Vec<u8>> = None;
        let mut dn_codes: Option<Vec<u8>> = None;
        let mut dn_scales: Option<Vec<u16>> = None;
        let mut dn_s_in_bits: Option<Vec<u8>> = None;
        let mut dn_s_out_bits: Option<Vec<u8>> = None;
        for (side, name, nbytes) in &entry.parts {
            let bytes = raw[pos..pos + *nbytes].to_vec();
            pos += *nbytes;
            match (*side, name.as_str()) {
                (b'g', "codes") => gu_codes = Some(bytes),
                (b'g', "scales") => gu_scales = Some(u16_slice(&bytes)),
                (b'g', "s_out_bits") => gu_s_out_bits = Some(bytes),
                (b'd', "codes") => dn_codes = Some(bytes),
                (b'd', "scales") => dn_scales = Some(u16_slice(&bytes)),
                (b'd', "s_in_bits") => dn_s_in_bits = Some(bytes),
                (b'd', "s_out_bits") => dn_s_out_bits = Some(bytes),
                _ => {}
            }
        }
        let ex = Arc::new(ColdExpert {
            gu_fmt: entry.gu_fmt.clone(),
            dn_fmt: entry.dn_fmt.clone(),
            gu_codes: Arc::new(gu_codes.unwrap_or_default()),
            gu_scales: Arc::new(gu_scales.unwrap_or_default()),
            gu_s_out: gu_s_out_bits.map(|b| Arc::new(lf::unpack_signs(&b, b.len() * 8))),
            dn_codes: Arc::new(dn_codes.unwrap_or_default()),
            dn_scales: Arc::new(dn_scales.unwrap_or_default()),
            dn_s_in: Arc::new(
                dn_s_in_bits
                    .as_ref()
                    .map(|b| lf::unpack_signs(b, b.len() * 8))
                    .unwrap_or_default(),
            ),
            dn_s_out: dn_s_out_bits.map(|b| Arc::new(lf::unpack_signs(&b, b.len() * 8))),
        });
        let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        if entry.nbytes <= self.budget {
            c.bytes += entry.nbytes;
            c.map.insert((layer, expert), Arc::clone(&ex));
            c.lru.push((layer, expert));
            while c.bytes > self.budget {
                let Some(v) = c.lru.first().copied() else { break };
                c.lru.remove(0);
                if let Some(p) = c.map.remove(&v) {
                    let held = p.gu_codes.len() + p.gu_scales.len() * 2 + p.dn_codes.len() + p.dn_scales.len() * 2;
                    c.bytes = c.bytes.saturating_sub(held);
                }
            }
        }
        Ok(ex)
    }

    /// Cache stats `(hits, misses, resident bytes)`.
    #[must_use]
    pub fn stats(&self) -> (usize, usize, usize) {
        let c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        (c.hits, c.misses, c.bytes)
    }
}

/// LE u16 view of bytes.
fn u16_slice(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Opens a packed safetensors file (re-export for the loader).
pub fn open_st(path: &std::path::Path) -> Result<StFile> {
    StFile::open(path)
}
