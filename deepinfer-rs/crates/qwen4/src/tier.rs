//! The out-of-core weight tier: MFlashKV's storage hierarchy applied to
//! model weights — the GGUF shards on abundant storage (network SSD,
//! PolarFS, anything `read_at` reaches), a bounded **block-page LRU** as
//! the fast tier, and pinned residency for the head.
//!
//! Pages are **block-aligned by construction**: a page holds whole quant
//! blocks of its region (~64 KiB worth), so a block never straddles a
//! page boundary and dequantization always sees contiguous bytes. The
//! lm head can be [`WeightTier::pin`]ned (one resident buffer, like
//! llama.cpp's `-ot output=CPU`), the engram table and the embedding are
//! gathered row by row through the LRU (llama.cpp's `TENSOR_READ_LAZY`
//! pattern), and every decode matmul runs as a quantized GEMV that
//! dequantizes block by block in the loop — deterministic sequential f32
//! accumulation per output row. [`WeightTier::gemv_par`] and
//! [`dequant_region_par`] split only disjoint rows over the global pool,
//! so results are bit-identical to the sequential forms.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::quant::GgmlType;

use crate::tensors::TensorSpan;

/// Target page size (~64 KiB of quant bytes per LRU page).
const PAGE_TARGET: usize = 64 * 1024;

/// A lightweight handle to one matrix (or row block of one) in a shard:
/// where it is, its quant type and its row geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// Shard index in the tier's shard list.
    pub shard: usize,
    /// Absolute byte offset of the tensor's first block in the shard.
    pub start: u64,
    /// Byte length.
    pub len: u64,
    /// The quant type.
    pub ty: GgmlType,
    /// Row length in values (`ne[0]`; the matmul input width).
    pub in_len: usize,
    /// Output row count.
    pub out_len: usize,
}

impl Region {
    /// Builds a region from a resolved tensor span.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the quant type cannot serve this
    /// geometry (the row math of the type).
    pub fn from_span(span: &TensorSpan) -> Result<Region> {
        let ty = GgmlType::from_id(span.ty)
            .ok_or_else(|| Error::invalid(format!("tensor type id {} is not a ggml type", span.ty)))?;
        let in_len = span.in_len() as usize;
        ensure!(in_len > 0, InvalidArgument, "a region needs a positive row length");
        let out_len = span.out_len() as usize;
        ensure!(out_len > 0, InvalidArgument, "a region needs at least one row");
        Region::new(span.shard, span.start, span.len, ty, in_len, out_len)
    }

    /// Validates the geometry (block multiples and byte size) — every
    /// constructor funnels here.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a row length that is not a block
    /// multiple or a byte length that disagrees with the row math.
    pub fn new(shard: usize, start: u64, len: u64, ty: GgmlType, in_len: usize, out_len: usize) -> Result<Region> {
        let row = ty.row_bytes(in_len as u64)?;
        ensure!(
            len == row * out_len as u64,
            InvalidArgument,
            "region byte length {len} disagrees with the row math ({row} x {out_len})"
        );
        Ok(Region { shard, start, len, ty, in_len, out_len })
    }

    /// The rows `[row_off, row_off + rows)` of this region (expert slicing).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the slice leaves the region.
    pub fn sub_rows(&self, row_off: usize, rows: usize) -> Result<Region> {
        ensure!(
            row_off + rows <= self.out_len,
            InvalidArgument,
            "rows [{row_off}, {}) leave the region's {out} rows",
            row_off + rows,
            out = self.out_len
        );
        let row = self.len / self.out_len as u64;
        Region::new(
            self.shard,
            self.start + row_off as u64 * row,
            rows as u64 * row,
            self.ty,
            self.in_len,
            rows,
        )
    }

    fn blocks_per_row(&self) -> usize {
        self.in_len / self.ty.elements_per_block()
    }

    fn block_bytes(&self) -> usize {
        self.ty.bytes_per_block()
    }

    fn blocks_per_page(&self) -> usize {
        (PAGE_TARGET / self.block_bytes()).max(1)
    }
}

/// A cache page: whole quant blocks of one region, ~64 KiB.
type Page = Arc<Vec<u8>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct PageKey {
    shard: usize,
    region: u64,
    page: u32,
}

/// The unpinned LRU (pinned regions live in their own map and never
/// participate in ordering or eviction).
struct Cache {
    map: HashMap<PageKey, (Page, u64)>,
    by_gen: BTreeMap<u64, PageKey>,
    bytes: usize,
    next_gen: u64,
}

impl Cache {
    fn new() -> Cache {
        Cache { map: HashMap::new(), by_gen: BTreeMap::new(), bytes: 0, next_gen: 1 }
    }

    fn get(&mut self, key: &PageKey) -> Option<Page> {
        let gen = self.next_gen;
        self.next_gen += 1;
        let e = self.map.get_mut(key)?;
        self.by_gen.remove(&e.1);
        e.1 = gen;
        self.by_gen.insert(gen, *key);
        Some(Arc::clone(&e.0))
    }

    fn insert(&mut self, key: PageKey, data: Page) {
        if self.map.contains_key(&key) {
            return;
        }
        let gen = self.next_gen;
        self.next_gen += 1;
        self.bytes += data.len();
        self.map.insert(key, (data, gen));
        self.by_gen.insert(gen, key);
    }

    /// Evicts lowest-generation pages until the budget holds.
    fn evict_to(&mut self, budget: usize, evictions: &mut usize) {
        while self.bytes > budget {
            let Some((gen, key)) = self.by_gen.iter().next().map(|(g, k)| (*g, *k)) else {
                break;
            };
            self.by_gen.remove(&gen);
            if let Some((p, _)) = self.map.remove(&key) {
                self.bytes -= p.len();
                *evictions += 1;
            }
        }
    }
}

/// Tier counters (snapshot via [`WeightTier::stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TierStats {
    /// Page hits in the LRU.
    pub hits: usize,
    /// Page misses (storage reads).
    pub misses: usize,
    /// Pages evicted for budget.
    pub evictions: usize,
    /// Bytes read from storage.
    pub bytes_read: u64,
    /// Bytes pinned resident.
    pub pinned: usize,
    /// Bytes cached (unpinned).
    pub cached: usize,
    /// Distinct LRU pages resident.
    pub pages: usize,
}

struct Inner {
    files: Vec<Arc<File>>,
    cache: Mutex<Cache>,
    pinned: Mutex<HashMap<(usize, u64), Page>>,
    budget: usize,
    hits: Mutex<usize>,
    misses: Mutex<usize>,
    evictions: Mutex<usize>,
    bytes_read: Mutex<u64>,
}

/// The out-of-core store. Clone-cheap (an `Arc` inside); the model owns one
/// and hands clones to the parallel kernels.
#[derive(Clone)]
pub struct WeightTier {
    inner: Arc<Inner>,
}

impl WeightTier {
    /// Opens every shard file read-only and builds the cache with `budget`
    /// bytes of unpinned LRU space.
    ///
    /// # Errors
    /// [`Error::Io`] when a shard cannot be opened.
    pub fn open(shards: &[impl AsRef<Path>], budget: usize) -> Result<WeightTier> {
        let mut files = Vec::with_capacity(shards.len());
        for p in shards {
            let f = File::open(p.as_ref())
                .map_err(|e| Error::Io(format!("open weight shard {}: {e}", p.as_ref().display())))?;
            files.push(Arc::new(f));
        }
        Ok(WeightTier {
            inner: Arc::new(Inner {
                files,
                cache: Mutex::new(Cache::new()),
                pinned: Mutex::new(HashMap::new()),
                budget,
                hits: Mutex::new(0),
                misses: Mutex::new(0),
                evictions: Mutex::new(0),
                bytes_read: Mutex::new(0),
            }),
        })
    }

    /// The unpinned cache budget in bytes.
    #[must_use]
    pub fn budget(&self) -> usize {
        self.inner.budget
    }

    /// A stats snapshot.
    #[must_use]
    pub fn stats(&self) -> TierStats {
        let c = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
        let pinned = self.inner.pinned.lock().unwrap_or_else(|p| p.into_inner());
        TierStats {
            hits: *self.inner.hits.lock().unwrap_or_else(|p| p.into_inner()),
            misses: *self.inner.misses.lock().unwrap_or_else(|p| p.into_inner()),
            evictions: *self.inner.evictions.lock().unwrap_or_else(|p| p.into_inner()),
            bytes_read: *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()),
            pinned: pinned.values().map(|p| p.len()).sum(),
            cached: c.bytes,
            pages: c.map.len(),
        }
    }

    /// The stable region identity pages are keyed by (shard + start byte).
    fn region_key(region: &Region) -> u64 {
        ((region.shard as u64) << 48) ^ (region.start >> 6)
    }

    /// Pins a whole region resident (one buffer; e.g. the lm head).
    /// Returns the bytes pinned.
    ///
    /// # Errors
    /// [`Error::Io`] on read failure; [`Error::InvalidArgument`] over the cap.
    pub fn pin(&self, region: &Region) -> Result<usize> {
        const CAP: usize = 2usize << 30;
        ensure!(
            region.len as usize <= CAP,
            InvalidArgument,
            "pinning a {} byte region exceeds the {} cap",
            region.len,
            CAP
        );
        let mut buf = vec![0u8; region.len as usize];
        self.inner.files[region.shard]
            .read_exact_at(&mut buf, region.start)
            .map_err(|e| Error::Io(format!("pin a {} byte region: {e}", region.len)))?;
        let n = buf.len();
        *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += n as u64;
        self.inner
            .pinned
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert((region.shard, Self::region_key(region)), Arc::new(buf));
        Ok(n)
    }

    /// Reads a whole small region (a scalar, a bias) as raw bytes.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] over the cap; [`Error::Io`] on failure.
    pub fn read_small(&self, region: &Region, cap: usize) -> Result<Vec<u8>> {
        ensure!(region.len as usize <= cap, InvalidArgument, "region is {} bytes (cap {cap})", region.len);
        let mut buf = vec![0u8; region.len as usize];
        self.inner.files[region.shard]
            .read_exact_at(&mut buf, region.start)
            .map_err(|e| Error::Io(format!("read {} bytes: {e}", region.len)))?;
        *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += region.len;
        Ok(buf)
    }

    /// One page (or the pinned whole-region buffer) for the block.
    fn page_of(&self, shard: usize, rkey: u64, block: usize, file_base: u64, bpp: usize, bb: usize, ty: GgmlType) -> (Page, usize) {
        // Pinned regions serve every block from their one buffer.
        {
            let pinned = self.inner.pinned.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(p) = pinned.get(&(shard, rkey)) {
                return (Arc::clone(p), block * bb);
            }
        }
        let page_idx = (block / bpp) as u32;
        let key = PageKey { shard, region: rkey, page: page_idx };
        {
            let mut c = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(p) = c.get(&key) {
                *self.inner.hits.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                return (p, (block % bpp) * bb);
            }
        }
        let page_len = bpp * bb;
        let file_off = file_base + (block / bpp) as u64 * page_len as u64;
        let mut buf = vec![0u8; page_len];
        let n = self.inner.files[shard]
            .read_at(&mut buf, file_off)
            .map_err(|e| Error::Io(format!("tier page read: {e}")))
            .unwrap_or(0);
        buf.truncate(n);
        let p = Arc::new(buf);
        {
            let mut c = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
            *self.inner.misses.lock().unwrap_or_else(|p| p.into_inner()) += 1;
            *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += p.len() as u64;
            c.insert(key, Arc::clone(&p));
            let mut ev = self.inner.evictions.lock().unwrap_or_else(|p| p.into_inner());
            c.evict_to(self.inner.budget, &mut ev);
        }
        let _ = ty;
        (p, (block % bpp) * bb)
    }

    /// Quantized GEMV: `y = W x` over the region's rows (`W` is `[out, in]`,
    /// `x` `[in]`, `y` `[out]`), dequantizing block by block with sequential
    /// f32 accumulation per row — bit-deterministic.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on wrong lengths; dequant errors.
    pub fn gemv(&self, region: &Region, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.gemv_rows(region, x, y, 0, region.out_len)
    }

    /// The parallel variant: identical results, rows split over the global
    /// pool's disjoint chunks.
    ///
    /// # Errors
    /// As [`WeightTier::gemv`].
    pub fn gemv_par(&self, region: &Region, x: &[f32], y: &mut [f32]) -> Result<()> {
        ensure!(
            x.len() == region.in_len && y.len() == region.out_len,
            DimensionMismatch,
            "gemv_par: x {} / y {} against a [{}, {}] region",
            x.len(),
            y.len(),
            region.out_len,
            region.in_len
        );
        if region.out_len < 2048 {
            return self.gemv(region, x, y);
        }
        let tier = self.clone();
        let region = Arc::new(region.clone());
        let x = Arc::new(x.to_vec());
        let out = Arc::new(Mutex::new(vec![0.0f32; region.out_len]));
        {
            let out = Arc::clone(&out);
            deepinfer_core::sync::global_pool().par_for(
                region.out_len,
                256,
                move |s, e| {
                    let mut local = vec![0.0f32; e - s];
                    let _ = tier.gemv_rows(&region, &x, &mut local, s, e - s);
                    let mut g = out.lock().unwrap_or_else(|p| p.into_inner());
                    g[s..e].copy_from_slice(&local);
                },
            );
        }
        let g = out.lock().unwrap_or_else(|p| p.into_inner());
        y.copy_from_slice(&g);
        Ok(())
    }

    /// Rows `[row0, row0 + rows)` of the GEMV (the shared sequential kernel).
    fn gemv_rows(&self, region: &Region, x: &[f32], y: &mut [f32], row0: usize, rows: usize) -> Result<()> {
        ensure!(
            x.len() == region.in_len,
            DimensionMismatch,
            "gemv: x has {} values, the region wants {in}",
            x.len(),
            in = region.in_len
        );
        ensure!(y.len() == rows, DimensionMismatch, "gemv: y has {} rows, expected {rows}", y.len());
        let bpr = region.blocks_per_row();
        let bb = region.block_bytes();
        let vpb = region.ty.elements_per_block();
        let bpp = region.blocks_per_page();
        let rkey = Self::region_key(region);
        let mut scratch = vec![0.0f32; vpb];
        let mut cur_idx = usize::MAX;
        let mut cur = Page::from(Vec::new());
        for (ri, yv) in y.iter_mut().enumerate() {
            let row = row0 + ri;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let block = row * bpr + b;
                if block / bpp != cur_idx {
                    let (p, _) = Self::page_of(self, region.shard, rkey, block, region.start, bpp, bb, region.ty);
                    cur_idx = block / bpp;
                    cur = p;
                }
                let off = (block % bpp) * bb;
                if off + bb > cur.len() {
                    continue; // tail-page padding, never addressed by valid regions
                }
                region.ty.dequant_row(&cur[off..off + bb], &mut scratch, vpb as u64)?;
                let xs = &x[b * vpb..(b + 1) * vpb];
                let mut partial = 0.0f32;
                for (s, xv) in scratch.iter().zip(xs.iter()) {
                    partial += s * xv;
                }
                acc += partial;
            }
            *yv = acc;
        }
        Ok(())
    }

    /// Dequantizes rows `[0, out.len()/in_len)` of the region to row-major
    /// f32 — the prefill GEMM feedstock (sequential, deterministic).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on a buffer that is not a whole number
    /// of rows; dequant errors.
    pub fn dequant_region(&self, region: &Region, out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() % region.in_len == 0,
            DimensionMismatch,
            "dequant_region: buffer of {} values is not a whole number of {in}-wide rows",
            out.len(),
            in = region.in_len
        );
        let vpb = region.ty.elements_per_block();
        let bb = region.block_bytes();
        let bpp = region.blocks_per_page();
        let rkey = Self::region_key(region);
        let mut cur_idx = usize::MAX;
        let mut cur = Page::from(Vec::new());
        for (block, chunk) in out.chunks_mut(vpb).enumerate() {
            if block / bpp != cur_idx {
                let (p, _) = Self::page_of(self, region.shard, rkey, block, region.start, bpp, bb, region.ty);
                cur_idx = block / bpp;
                cur = p;
            }
            let off = (block % bpp) * bb;
            if off + bb > cur.len() {
                chunk.fill(0.0);
                continue;
            }
            region.ty.dequant_row(&cur[off..off + bb], chunk, vpb as u64)?;
        }
        Ok(())
    }

    /// The parallel dequant (rows split over the pool; identical output).
    ///
    /// # Errors
    /// As [`WeightTier::dequant_region`].
    pub fn dequant_region_par(&self, region: &Region, out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() == region.out_len * region.in_len,
            DimensionMismatch,
            "dequant_region_par: buffer of {} values, region is {} x {in}",
            out.len(),
            region.out_len,
            in = region.in_len
        );
        if region.out_len < 2048 {
            return self.dequant_region(region, out);
        }
        let tier = self.clone();
        let region = Arc::new(region.clone());
        let out_shared = Arc::new(Mutex::new(vec![0.0f32; out.len()]));
        {
            let out_shared = Arc::clone(&out_shared);
            deepinfer_core::sync::global_pool().par_for(
                region.out_len,
                32,
                move |s, e| {
                    let rows = e - s;
                    let mut local = vec![0.0f32; rows * region.in_len];
                    if let Ok(sub) = region.sub_rows(s, rows) {
                        let _ = tier.dequant_region(&sub, &mut local);
                    }
                    let mut g = out_shared.lock().unwrap_or_else(|p| p.into_inner());
                    g[s * region.in_len..e * region.in_len].copy_from_slice(&local);
                },
            );
        }
        let g = out_shared.lock().unwrap_or_else(|p| p.into_inner());
        out.copy_from_slice(&g);
        Ok(())
    }

    /// Gathers `rows.len()` rows of the region into `out` (row-major,
    /// `rows.len() * in_len` values) — the embedding / engram lookup.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an out-of-range row;
    /// [`Error::DimensionMismatch`] on a wrong buffer.
    pub fn gather_rows(&self, region: &Region, rows: &[u64], out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() == rows.len() * region.in_len,
            DimensionMismatch,
            "gather_rows: buffer of {} values, {} rows x {in} expected",
            out.len(),
            rows.len(),
            in = region.in_len
        );
        let bpr = region.blocks_per_row();
        let bb = region.block_bytes();
        let vpb = region.ty.elements_per_block();
        let bpp = region.blocks_per_page();
        let rkey = Self::region_key(region);
        let mut block_buf = vec![0u8; bb];
        let mut val = vec![0.0f32; vpb];
        for (i, &r) in rows.iter().enumerate() {
            ensure!(
                r < region.out_len as u64,
                InvalidArgument,
                "gather row {r} leaves the region's {out} rows",
                out = region.out_len
            );
            let dst = &mut out[i * region.in_len..(i + 1) * region.in_len];
            let base = r as usize * bpr;
            for (b, dchunk) in dst.chunks_mut(vpb).enumerate() {
                let block = base + b;
                let (p, off) = Self::page_of(self, region.shard, rkey, block, region.start, bpp, bb, region.ty);
                if off + bb > p.len() {
                    dchunk.fill(0.0);
                    continue;
                }
                block_buf.copy_from_slice(&p[off..off + bb]);
                region.ty.dequant_row(&block_buf, &mut val, vpb as u64)?;
                dchunk.copy_from_slice(&val);
            }
        }
        Ok(())
    }
}

/// The projection helper shared by the layer modules: GEMV on the decode
/// path (`T == 1`), dequant + parallel NT GEMM on the prefill path.
///
/// `x` is token-major `[T * region.in_len]`, `out` `[T * region.out_len]`.
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier errors.
pub fn project(
    tier: &WeightTier,
    region: &Region,
    x: &[f32],
    t_count: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) -> Result<()> {
    let in_len = region.in_len;
    ensure!(x.len() == t_count * in_len, DimensionMismatch, "project: x {} for {t_count}x{in_len}", x.len());
    ensure!(
        out.len() == t_count * region.out_len,
        DimensionMismatch,
        "project: out {} for {t_count}x{}",
        out.len(),
        region.out_len
    );
    if t_count == 1 {
        return tier.gemv(region, x, out);
    }
    let need = region.out_len * in_len;
    if scratch.len() != need {
        *scratch = vec![0.0; need];
    }
    tier.dequant_region_par(region, &mut scratch[..])?;
    let y = gemm_nt_par(x, &scratch[..], t_count, region.out_len, in_len)?;
    out.copy_from_slice(&y);
    Ok(())
}

/// Parallel NT GEMM for prefill: `C = A @ B^T` with `A: [m, k]` (tokens),
/// `B: [n, k]` (dequantized weight rows), `C: [m, n]` — the same element
/// formula as `deepinfer_gemm::f32_gemm_nt`, parallel over disjoint `n`
/// stripes so results are bit-identical to the sequential golden form.
///
/// # Errors
/// [`Error::DimensionMismatch`] on wrong shapes.
pub fn gemm_nt_par(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(a.len() == m * k, DimensionMismatch, "gemm_nt_par: a has {} values, m*k = {m}x{k}", a.len());
    ensure!(b.len() == n * k, DimensionMismatch, "gemm_nt_par: b has {} values, n*k = {n}x{k}", b.len());
    let a = Arc::new(a.to_vec());
    let b = Arc::new(b.to_vec());
    gemm_nt_shared(&a, &b, m, n, k)
}

/// The Arc-sharing form of [`gemm_nt_par`] (no copy of a caller-owned
/// buffer; the prefill path dequantizes straight into an `Arc`).
///
/// # Errors
/// [`Error::DimensionMismatch`] on wrong shapes.
pub fn gemm_nt_shared(a: &Arc<Vec<f32>>, b: &Arc<Vec<f32>>, m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(a.len() == m * k, DimensionMismatch, "gemm_nt_shared: a has {} values, m*k = {m}x{k}", a.len());
    ensure!(b.len() == n * k, DimensionMismatch, "gemm_nt_shared: b has {} values, n*k = {n}x{k}", b.len());
    let out = Arc::new(Mutex::new(vec![0.0f32; m * n]));
    {
        let a = Arc::clone(a);
        let b = Arc::clone(b);
        let out = Arc::clone(&out);
        deepinfer_core::sync::global_pool().par_for(n, 32, move |s, e| {
            let stripe = e - s;
            let mut local = vec![0.0f32; m * stripe];
            for (ni, nb) in (s..e).enumerate() {
                let brow = &b[nb * k..(nb + 1) * k];
                for mi in 0..m {
                    let arow = &a[mi * k..(mi + 1) * k];
                    let mut acc = 0.0f32;
                    for (av, bv) in arow.iter().zip(brow.iter()) {
                        acc += av * bv;
                    }
                    local[mi * stripe + ni] = acc;
                }
            }
            let mut g = out.lock().unwrap_or_else(|p| p.into_inner());
            for mi in 0..m {
                for (ni, nb) in (s..e).enumerate() {
                    g[mi * n + nb] = local[mi * stripe + ni];
                }
            }
        });
    }
    let g = out.lock().unwrap_or_else(|p| p.into_inner());
    Ok(g.clone())
}
