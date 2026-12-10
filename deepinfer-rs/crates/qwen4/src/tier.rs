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
//!
//! Two dedicated caches ride above the page cache, each with its own
//! byte budget, so their traffic never evicts the cyclic dense sweep the
//! CLOCK protects:
//!
//! * The **expert-slab cache** ([`ExpertCache`]): a routed MoE expert as
//!   one resident slab (its whole sub-region, ~1.8 MB) under an LRU byte
//!   budget — read exactly once (sequentially), never through the pages,
//!   so the re-selected working set stays resident and the churn stops
//!   evicting the dense sweep. GEMV reads a slab like a pinned region.
//! * The **row cache** ([`RowCache`]): n-gram table / embedding rows as
//!   single rows (~64 B for an IQ4_NL engram row) — a row gather no
//!   longer pulls a whole 64 KiB page per 64 B row, and hot n-grams hit
//!   RAM.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::quant::GgmlType;

use crate::tensors::TensorSpan;

/// Target page size (~64 KiB of quant bytes per LRU page).
const PAGE_TARGET: usize = 64 * 1024;

/// The largest row a [`RowCache`]d region may have (an IQ4_NL engram row
/// is 64 B, a Q8_0 embedding row ~2 KB; dense matrices are far above and
/// keep the page path).
const ROW_CACHE_MAX: usize = 16 * 1024;

/// The largest row count a [`PrefetchKind::Rows`] task may carry — row
/// tables are gathered a few rows at a time; a whole-region task (the
/// dense layer sweep, the experts) is a matrix read that belongs on the
/// page path no matter how small its rows are.
const ROW_PREFETCH_MAX: usize = 64;

/// The heat sketch halves this many notes after the last halving (an
/// approximate decay so a hot expert cools off when routing shifts).
const EXPERT_HEAT_HALVE: u64 = 1 << 18;

/// The second-chance keep floor: an expert noted at least this many
/// times (i.e. re-selected across tokens — routing locality) survives
/// eviction sweeps while one-touch newcomers leave first.
const HEAT_KEEP_MIN: u8 = 2;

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

    /// The width of one row in bytes.
    #[must_use]
    pub fn row_bytes(&self) -> u64 {
        self.len / self.out_len as u64
    }

    /// Whether single-row gathers of this region should go through the
    /// [`RowCache`] (small rows: the engram table, the embedding).
    #[must_use]
    pub fn row_cacheable(&self) -> bool {
        self.row_bytes() as usize <= ROW_CACHE_MAX && self.out_len > 1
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
        Region::new(self.shard, self.start + row_off as u64 * row, rows as u64 * row, self.ty, self.in_len, rows)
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

/// The exact identity of one region: `(shard, start, len)` — two distinct
/// tensors never share a key (the old `start >> 6` hash collided for
/// tensors 32 bytes apart and aliased their cached pages).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct RegionId {
    shard: usize,
    start: u64,
    len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct PageKey {
    region: RegionId,
    page: u32,
}

/// The unpinned page cache: a **CLOCK / second-chance** replacement —
/// the decode sweep touches every layer's weights once per token (a cyclic
/// access pattern under which an LRU evicts exactly the next-needed
/// page), so pages carry a reference bit that a full sweep keeps set and
/// only transient pages (cold experts, one-off gathers) lose.
struct Cache {
    map: HashMap<PageKey, (Page, bool)>,
    ring: Vec<PageKey>,
    hand: usize,
    bytes: usize,
}

impl Cache {
    fn new() -> Cache {
        Cache { map: HashMap::new(), ring: Vec::new(), hand: 0, bytes: 0 }
    }

    fn get(&mut self, key: &PageKey) -> Option<Page> {
        let e = self.map.get_mut(key)?;
        e.1 = true;
        Some(Arc::clone(&e.0))
    }

    fn insert(&mut self, key: PageKey, data: Page) {
        if self.map.contains_key(&key) {
            return;
        }
        self.bytes += data.len();
        self.map.insert(key, (data, true));
        self.ring.push(key);
    }

    /// Evicts pages whose reference bit is clear (second chance for the
    /// swept working set) until the budget holds.
    fn evict_to(&mut self, budget: usize, evictions: &mut usize) {
        let mut scanned = 0usize;
        let cap = self.ring.len().saturating_mul(2).max(1);
        while self.bytes > budget && scanned < cap {
            if self.ring.is_empty() {
                return;
            }
            if self.hand >= self.ring.len() {
                self.hand = 0;
            }
            let key = self.ring[self.hand];
            let Some(e) = self.map.get_mut(&key) else {
                self.ring.remove(self.hand);
                continue;
            };
            if e.1 {
                e.1 = false;
                self.hand += 1;
                scanned += 1;
                continue;
            }
            if let Some((p, _)) = self.map.remove(&key) {
                self.bytes -= p.len();
                *evictions += 1;
            }
            self.ring.remove(self.hand);
            // The next candidate shifts into `hand` — leave it in place.
        }
    }
}

/// The expert-slab cache: routed MoE experts resident as whole-region
/// slabs under **heat-aware second-chance** replacement. A slab serves
/// GEMV exactly like a pinned region (every block, one buffer), is read
/// exactly once (the prefetch worker prewarms it or the compute admits
/// it on first touch), and its traffic never touches the page cache.
/// Eviction consults the admission sketch: an expert the sketch has seen
/// [`HEAT_KEEP_MIN`] or more times (re-selected — routing locality) is
/// rotated to the back and survives, a one-touch newcomer leaves first —
/// the frequency-aware keep that plain LRU cannot express, so a burst of
/// cold experts cannot flush the hot working set.
struct ExpertCache {
    map: HashMap<RegionId, Page>,
    lru: VecDeque<RegionId>,
    bytes: usize,
    budget: usize,
}

impl ExpertCache {
    fn new() -> ExpertCache {
        ExpertCache { map: HashMap::new(), lru: VecDeque::new(), bytes: 0, budget: 0 }
    }

    fn get(&mut self, id: &RegionId) -> Option<Page> {
        let p = self.map.get(id)?;
        if let Some(pos) = self.lru.iter().position(|x| x == id) {
            self.lru.remove(pos);
            self.lru.push_back(*id);
        }
        Some(Arc::clone(p))
    }

    fn insert(&mut self, id: RegionId, data: Page, evictions: &mut usize, heat: &Heat) {
        let n = data.len();
        if self.budget == 0 || n > self.budget || self.map.contains_key(&id) {
            return;
        }
        self.bytes += n;
        self.lru.push_back(id);
        self.map.insert(id, data);
        if self.bytes > self.budget {
            self.evict_to(self.budget, evictions, heat);
        }
    }

    /// The second-chance sweep: hot (re-selected) entries rotate to the
    /// back and stay; cold entries leave, front first. At most one full
    /// rotation of the ring — the budget is a hard bound, so when every
    /// entry is hot the least-recently-used still leaves.
    fn evict_to(&mut self, budget: usize, evictions: &mut usize, heat: &Heat) {
        let cap = self.lru.len().saturating_mul(2).max(1);
        let mut scanned = 0usize;
        while self.bytes > budget && scanned < cap {
            let Some(front) = self.lru.front().copied() else { return };
            if heat.count_of(&front) >= HEAT_KEEP_MIN {
                self.lru.pop_front();
                self.lru.push_back(front);
                scanned += 1;
                continue;
            }
            self.lru.pop_front();
            if let Some(p) = self.map.remove(&front) {
                self.bytes -= p.len();
                *evictions += 1;
            }
        }
        // Still over (everything hot): the frontmost leaves regardless.
        while self.bytes > budget {
            let Some(v) = self.lru.pop_front() else { return };
            if let Some(p) = self.map.remove(&v) {
                self.bytes -= p.len();
                *evictions += 1;
            }
        }
    }
}

/// The approximate frequency sketch that gates expert admission: notes
/// per region, halved every [`EXPERT_HEAT_HALVE`] notes so heat decays.
struct Heat {
    counts: HashMap<RegionId, u8>,
    notes: u64,
}

impl Heat {
    fn new() -> Heat {
        Heat { counts: HashMap::new(), notes: 0 }
    }

    fn note(&mut self, id: RegionId) {
        let c = self.counts.entry(id).or_insert(0);
        *c = (*c).saturating_add(1);
        self.notes += 1;
        if self.notes >= EXPERT_HEAT_HALVE {
            self.notes = 0;
            self.counts.retain(|_, c| {
                *c /= 2;
                *c > 0
            });
        }
    }

    fn known(&self, id: &RegionId) -> bool {
        self.counts.contains_key(id)
    }

    /// The sketch count of one region (0 when never noted) — the
    /// eviction sweep's keep-or-leave signal.
    fn count_of(&self, id: &RegionId) -> u8 {
        self.counts.get(id).copied().unwrap_or(0)
    }
}

/// The row cache: single rows of small-row regions (the engram n-gram
/// table, the embedding) resident as raw quant bytes — a row gather
/// reads exactly its own bytes from storage, never a whole page.
struct RowCache {
    map: HashMap<(RegionId, u64), Arc<Vec<u8>>>,
    lru: VecDeque<(RegionId, u64)>,
    bytes: usize,
    budget: usize,
}

impl RowCache {
    fn new() -> RowCache {
        RowCache { map: HashMap::new(), lru: VecDeque::new(), bytes: 0, budget: 0 }
    }

    fn get(&mut self, key: (RegionId, u64)) -> Option<Arc<Vec<u8>>> {
        let p = self.map.get(&key)?;
        if let Some(pos) = self.lru.iter().position(|x| *x == key) {
            self.lru.remove(pos);
            self.lru.push_back(key);
        }
        Some(Arc::clone(p))
    }

    fn insert(&mut self, key: (RegionId, u64), data: Arc<Vec<u8>>, evictions: &mut usize) {
        let n = data.len();
        if self.budget == 0 || n > self.budget || self.map.contains_key(&key) {
            return;
        }
        while self.bytes + n > self.budget {
            let Some(v) = self.lru.pop_front() else { return };
            if let Some(p) = self.map.remove(&v) {
                self.bytes -= p.len();
                *evictions += 1;
            }
        }
        self.bytes += n;
        self.lru.push_back(key);
        self.map.insert(key, data);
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
    /// Expert-slab hits.
    pub expert_hits: usize,
    /// Expert-slab misses (a routed expert absent from the slab cache).
    pub expert_misses: usize,
    /// Expert slabs evicted for budget.
    pub expert_evictions: usize,
    /// Bytes of expert slabs resident.
    pub expert_cached: usize,
    /// Row-cache hits.
    pub row_hits: usize,
    /// Row-cache misses.
    pub row_misses: usize,
    /// Rows evicted for budget.
    pub row_evictions: usize,
    /// Bytes of cached rows resident.
    pub row_cached: usize,
}

struct Inner {
    files: Vec<Arc<File>>,
    cache: Mutex<Cache>,
    pinned: Mutex<HashMap<RegionId, Page>>,
    budget: usize,
    hits: Mutex<usize>,
    misses: Mutex<usize>,
    evictions: Mutex<usize>,
    bytes_read: Mutex<u64>,
    /// The expert-slab cache (its own budget, above the page cache).
    expert: Mutex<ExpertCache>,
    /// The expert admission sketch.
    heat: Mutex<Heat>,
    expert_hits: Mutex<usize>,
    expert_misses: Mutex<usize>,
    expert_evictions: Mutex<usize>,
    /// The row cache for small-row regions (engram, embedding).
    rows: Mutex<RowCache>,
    row_hits: Mutex<usize>,
    row_misses: Mutex<usize>,
    row_evictions: Mutex<usize>,
    /// The whole-slab reads in flight (single-flight claims: an expert
    /// is read from storage exactly once no matter who asks first).
    in_flight: Mutex<std::collections::HashSet<RegionId>>,
    /// The async prefetch lane (the MFlashKV read-ahead): a queue of
    /// region reads a background worker warms into the CLOCK cache
    /// while the compute threads crunch the current block.
    prefetch: Mutex<VecDeque<PrefetchTask>>,
    prefetched: Mutex<u64>,
    /// The LAMQ store (virtual regions), when a packed model is loaded.
    lamq: Mutex<Option<Arc<crate::lamq::store::LamqStore>>>,
}

/// What the prefetch worker should warm a task into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefetchKind {
    /// Whole pages through the CLOCK cache (the dense sweep).
    Pages,
    /// Single rows into the row cache (small-row regions).
    Rows,
    /// A whole-region expert slab (admission-checked at execute time).
    Expert,
}

/// One background read task: every page of a region's rows.
#[derive(Debug, Clone)]
struct PrefetchTask {
    id: RegionId,
    ty: GgmlType,
    in_len: usize,
    out_len: usize,
    row_off: usize,
    rows: usize,
    kind: PrefetchKind,
}

/// The out-of-core store. Clone-cheap (an `Arc` inside); the model owns one
/// and hands clones to the parallel kernels.
#[derive(Clone)]
pub struct WeightTier {
    inner: Arc<Inner>,
}

impl WeightTier {
    /// Attaches the LAMQ store (virtual regions dispatch onto it).
    pub fn set_lamq(&self, store: Arc<crate::lamq::store::LamqStore>) {
        *self.inner.lamq.lock().unwrap_or_else(|p| p.into_inner()) = Some(store);
    }

    fn lamq(&self) -> Option<Arc<crate::lamq::store::LamqStore>> {
        self.inner.lamq.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The attached LAMQ store (packed models).
    #[must_use]
    pub fn lamq_model_store(&self) -> Option<Arc<crate::lamq::store::LamqStore>> {
        self.lamq()
    }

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
        let inner = Arc::new(Inner {
            files,
            cache: Mutex::new(Cache::new()),
            pinned: Mutex::new(HashMap::new()),
            budget,
            hits: Mutex::new(0),
            misses: Mutex::new(0),
            evictions: Mutex::new(0),
            bytes_read: Mutex::new(0),
            expert: Mutex::new(ExpertCache::new()),
            heat: Mutex::new(Heat::new()),
            expert_hits: Mutex::new(0),
            expert_misses: Mutex::new(0),
            expert_evictions: Mutex::new(0),
            rows: Mutex::new(RowCache::new()),
            row_hits: Mutex::new(0),
            row_misses: Mutex::new(0),
            row_evictions: Mutex::new(0),
            in_flight: Mutex::new(std::collections::HashSet::new()),
            prefetch: Mutex::new(VecDeque::new()),
            prefetched: Mutex::new(0),
            lamq: Mutex::new(None),
        });
        let weak = Arc::downgrade(&inner);
        std::thread::Builder::new()
            .name("qwen4-prefetch".into())
            .spawn(move || prefetch_worker(weak))
            .map_err(|e| Error::Io(format!("spawn the prefetch worker: {e}")))?;
        Ok(WeightTier { inner })
    }

    /// Enqueues a background read of a region's rows `[row_off, row_off +
    /// rows)` — the prefetch worker warms their pages into the cache.
    /// Values are untouched: the compute path reads exactly the same pages
    /// whether or not they were prefetched. Small-row regions (the engram
    /// table, the embedding) warm the row cache instead of pages.
    pub fn prefetch(&self, region: &Region, row_off: usize, rows: usize) {
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            return; // virtual regions never warm the page cache
        }
        let kind = if region.row_cacheable() && rows <= ROW_PREFETCH_MAX && self.row_budget() > 0 {
            PrefetchKind::Rows
        } else {
            PrefetchKind::Pages
        };
        let task = PrefetchTask {
            id: RegionId { shard: region.shard, start: region.start, len: region.len },
            ty: region.ty,
            in_len: region.in_len,
            out_len: region.out_len,
            row_off,
            rows,
            kind,
        };
        if let Ok(mut q) = self.inner.prefetch.lock() {
            if q.len() < 4096 {
                q.push_back(task);
            }
        }
    }

    /// Notes a routed expert (the admission sketch) and enqueues its whole
    /// sub-region: the worker admits it to the expert-slab cache when the
    /// sketch says it is hot (re-selected), else warms its pages as a
    /// transient under the CLOCK. GEMV then reads either the slab (like a
    /// pinned region) or the warmed pages — identical values either way.
    pub fn prefetch_expert(&self, region: &Region) {
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            return;
        }
        {
            let mut h = self.inner.heat.lock().unwrap_or_else(|p| p.into_inner());
            h.note(RegionId { shard: region.shard, start: region.start, len: region.len });
        }
        let task = PrefetchTask {
            id: RegionId { shard: region.shard, start: region.start, len: region.len },
            ty: region.ty,
            in_len: region.in_len,
            out_len: region.out_len,
            row_off: 0,
            rows: region.out_len,
            kind: PrefetchKind::Expert,
        };
        if let Ok(mut q) = self.inner.prefetch.lock() {
            if q.len() < 4096 {
                q.push_back(task);
            }
        }
    }

    /// The expert-slab cache budget in bytes (0 disables slabs; routed
    /// experts then run entirely through the page cache).
    pub fn set_expert_budget(&self, bytes: usize) {
        let mut ex = self.inner.expert.lock().unwrap_or_else(|p| p.into_inner());
        if bytes < ex.bytes {
            let mut ev = self.inner.expert_evictions.lock().unwrap_or_else(|p| p.into_inner());
            while ex.bytes > bytes {
                let Some(v) = ex.lru.pop_front() else { break };
                if let Some(p) = ex.map.remove(&v) {
                    ex.bytes -= p.len();
                    *ev += 1;
                }
            }
        }
        ex.budget = bytes;
    }

    /// The row-cache budget in bytes (0 disables; row gathers then run
    /// through the page cache).
    pub fn set_row_budget(&self, bytes: usize) {
        let mut rc = self.inner.rows.lock().unwrap_or_else(|p| p.into_inner());
        if bytes < rc.bytes {
            let mut ev = self.inner.row_evictions.lock().unwrap_or_else(|p| p.into_inner());
            while rc.bytes > bytes {
                let Some(v) = rc.lru.pop_front() else { break };
                if let Some(p) = rc.map.remove(&v) {
                    rc.bytes -= p.len();
                    *ev += 1;
                }
            }
        }
        rc.budget = bytes;
    }

    /// The row-cache budget (a region gathers rows only while it is on).
    fn row_budget(&self) -> usize {
        self.inner.rows.lock().unwrap_or_else(|p| p.into_inner()).budget
    }

    /// Pages warmed by the prefetch lane (stats).
    #[must_use]
    pub fn prefetched_pages(&self) -> u64 {
        *self.inner.prefetched.lock().unwrap_or_else(|p| p.into_inner())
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
        let ex = self.inner.expert.lock().unwrap_or_else(|p| p.into_inner());
        let rc = self.inner.rows.lock().unwrap_or_else(|p| p.into_inner());
        TierStats {
            hits: *self.inner.hits.lock().unwrap_or_else(|p| p.into_inner()),
            misses: *self.inner.misses.lock().unwrap_or_else(|p| p.into_inner()),
            evictions: *self.inner.evictions.lock().unwrap_or_else(|p| p.into_inner()),
            bytes_read: *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()),
            pinned: pinned.values().map(|p| p.len()).sum(),
            cached: c.bytes,
            pages: c.map.len(),
            expert_hits: *self.inner.expert_hits.lock().unwrap_or_else(|p| p.into_inner()),
            expert_misses: *self.inner.expert_misses.lock().unwrap_or_else(|p| p.into_inner()),
            expert_evictions: *self.inner.expert_evictions.lock().unwrap_or_else(|p| p.into_inner()),
            expert_cached: ex.bytes,
            row_hits: *self.inner.row_hits.lock().unwrap_or_else(|p| p.into_inner()),
            row_misses: *self.inner.row_misses.lock().unwrap_or_else(|p| p.into_inner()),
            row_evictions: *self.inner.row_evictions.lock().unwrap_or_else(|p| p.into_inner()),
            row_cached: rc.bytes,
        }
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
            .insert(RegionId { shard: region.shard, start: region.start, len: region.len }, Arc::new(buf));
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

    /// One page (or the pinned whole-region buffer) for the block:
    /// `(page, first block the page covers, block count the page covers)`.
    /// A pinned region is one page covering every block.
    fn page_of(
        &self,
        id: RegionId,
        block: usize,
        file_base: u64,
        bpp: usize,
        bb: usize,
        ty: GgmlType,
    ) -> (Page, usize, usize) {
        // Pinned regions serve every block from their one buffer.
        {
            let pinned = self.inner.pinned.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(p) = pinned.get(&id) {
                return (Arc::clone(p), 0, usize::MAX);
            }
        }
        // Routed experts serve from their slab — one sequential read on
        // first touch (whoever arrives first, the prefetch worker or the
        // compute), and expert traffic never touches the page cache.
        {
            let routed = {
                let h = self.inner.heat.lock().unwrap_or_else(|p| p.into_inner());
                h.known(&id)
            };
            if routed {
                if let Some(p) = self.slab_of(&id) {
                    *self.inner.expert_hits.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                    return (p, 0, usize::MAX);
                }
                *self.inner.expert_misses.lock().unwrap_or_else(|p| p.into_inner()) += 1;
            }
        }
        let page_idx = (block / bpp) as u32;
        let key = PageKey { region: id, page: page_idx };
        {
            let mut c = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(p) = c.get(&key) {
                *self.inner.hits.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                return (p, page_idx as usize * bpp, bpp);
            }
        }
        let page_len = bpp * bb;
        let file_off = file_base + (block / bpp) as u64 * page_len as u64;
        let mut buf = vec![0u8; page_len];
        let n = self.inner.files[id.shard]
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
        let covers = bpp.min(p.len() / bb.max(1));
        (p, page_idx as usize * bpp, covers)
    }

    /// The slab of a routed expert: the resident slab if there is one,
    /// else (budget permitting) one whole-region read admitted to the
    /// cache — **single-flighted**: whoever arrives first (the prefetch
    /// worker prewarming ahead of the compute, or the compute itself)
    /// claims the read in `in_flight`, every other waiter polls until the
    /// winner publishes the slab, so an expert is read from storage
    /// exactly once (before the claim, a racing compute thread could
    /// re-read a slab the worker was mid-fetching — measured as ~2x the
    /// bytes on the wire). `None` when the slab budget is off or too
    /// small, or the read fails.
    fn slab_of(&self, id: &RegionId) -> Option<Page> {
        let need = id.len as usize;
        {
            let mut ex = self.inner.expert.lock().unwrap_or_else(|p| p.into_inner());
            if ex.budget == 0 || need > ex.budget {
                return None;
            }
            if let Some(p) = ex.get(id) {
                return Some(p);
            }
        }
        if !self.claim_expert_read(id) {
            // Another thread is fetching this exact slab: poll for its
            // publication (a slab read is ~13 ms), and take the read over
            // only if the claimant released without publishing.
            loop {
                {
                    let mut ex = self.inner.expert.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(p) = ex.get(id) {
                        return Some(p);
                    }
                }
                if self.claim_expert_read(id) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(400));
            }
        }
        let mut buf = vec![0u8; need];
        let ok = self.inner.files[id.shard].read_exact_at(&mut buf, id.start).is_ok();
        self.release_expert_read(id);
        if !ok {
            return None;
        }
        *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += need as u64;
        let p = Page::new(buf);
        {
            // Lock order (everywhere): heat before expert — the sweep's
            // keep-or-leave reads the sketch under both.
            let h = self.inner.heat.lock().unwrap_or_else(|p| p.into_inner());
            let mut ex = self.inner.expert.lock().unwrap_or_else(|p| p.into_inner());
            let mut ev = self.inner.expert_evictions.lock().unwrap_or_else(|p| p.into_inner());
            ex.insert(*id, Arc::clone(&p), &mut ev, &h);
        }
        Some(p)
    }

    /// Claims `id` for a whole-slab read: `true` to the one caller that
    /// wins the claim, `false` when a fetch is already in flight.
    fn claim_expert_read(&self, id: &RegionId) -> bool {
        let mut fl = self.inner.in_flight.lock().unwrap_or_else(|p| p.into_inner());
        fl.insert(*id)
    }

    /// Releases the claim (after the read finished, published or not).
    fn release_expert_read(&self, id: &RegionId) {
        self.inner.in_flight.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
    }

    /// Quantized GEMV: `y = W x` over the region's rows (`W` is `[out, in]`,
    /// `x` `[in]`, `y` `[out]`), dequantizing block by block with sequential
    /// f32 accumulation per row — bit-deterministic.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on wrong lengths; dequant errors.
    pub fn gemv(&self, region: &Region, x: &[f32], y: &mut [f32]) -> Result<()> {
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            if let Some(store) = self.lamq() {
                return crate::lamq::exec::gemv(&store, region.start as usize, x, y);
            }
        }
        self.gemv_rows(region, x, y, 0, region.out_len)
    }

    /// The parallel variant: identical results, rows split over the global
    /// pool's disjoint chunks.
    ///
    /// # Errors
    /// As [`WeightTier::gemv`].
    pub fn gemv_par(&self, region: &Region, x: &[f32], y: &mut [f32]) -> Result<()> {
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            if let Some(store) = self.lamq() {
                return crate::lamq::exec::gemv_par(&store, region.start as usize, x, y);
            }
        }
        ensure!(
            x.len() == region.in_len && y.len() == region.out_len,
            DimensionMismatch,
            "gemv_par: x {} / y {} against a [{}, {}] region",
            x.len(),
            y.len(),
            region.out_len,
            region.in_len
        );
        // Both cores on the decode sweep: the dense projections of one
        // layer (512..2048 rows) dwarf a task's overhead, so the row split
        // (bit-identical by the disjoint-row contract) runs them alongside
        // the prefetch lane's reads. Anything smaller stays sequential.
        if region.out_len < 512 {
            return self.gemv(region, x, y);
        }
        let tier = self.clone();
        let region = Arc::new(region.clone());
        let x = Arc::new(x.to_vec());
        let out = Arc::new(Mutex::new(vec![0.0f32; region.out_len]));
        {
            let out = Arc::clone(&out);
            deepinfer_core::sync::global_pool().par_for(region.out_len, 256, move |s, e| {
                let mut local = vec![0.0f32; e - s];
                let _ = tier.gemv_rows(&region, &x, &mut local, s, e - s);
                let mut g = out.lock().unwrap_or_else(|p| p.into_inner());
                g[s..e].copy_from_slice(&local);
            });
        }
        let g = out.lock().unwrap_or_else(|p| p.into_inner());
        y.copy_from_slice(&g);
        Ok(())
    }
}

/// The machine-code dot: 16 parallel lane accumulators. Chunk boundaries
/// are 16-aligned **global** row positions — the decode GEMV accumulates
/// one call per quant block (every ggml block quant's `elements_per_block`
/// is a multiple of 16: Q4_K/Q5_K/Q6_K 256, Q8_0/IQ4_NL 32) and the
/// prefill GEMM makes one call over the whole row — so both assign every
/// product to the same lane and stay **bit-identical**, while the pure
/// fixed-index loop body lowers to one AVX-512 zmm (or ymm pair) pass per
/// chunk: 16 multiplies and 16 adds, no FMA contraction, strict FP — the
/// same bits on every target.
#[inline]
fn dot_lane16(a: &[f32], b: &[f32], base: usize, lane: &mut [f32; 16]) {
    if base & 15 == 0 {
        dot_lane16_aligned(a, b, lane);
        return;
    }
    // The general (never real-geometry) form: fold each product by its
    // global row position so any caller stays consistent with the
    // aligned form's lane assignment.
    let n = a.len();
    for i in 0..n {
        lane[(base + i) & 15] += a[i] * b[i];
    }
}

/// The fixed-index kernel (the hot path): `a[0]` sits at a 16-aligned row
/// position, so lane `t` receives exactly the products at positions
/// `≡ t (mod 16)`; the tail (n % 16, impossible for the block geometries
/// but kept exact for arbitrary lengths) folds with the same assignment.
#[inline]
fn dot_lane16_aligned(a: &[f32], b: &[f32], lane: &mut [f32; 16]) {
    let n = a.len();
    let n16 = n & !15;
    let mut c = 0;
    while c < n16 {
        for t in 0..16 {
            lane[t] += a[c + t] * b[c + t];
        }
        c += 16;
    }
    while c < n {
        let t = (c - n16) & 15;
        lane[t] += a[c] * b[c];
        c += 1;
    }
}

/// The fixed left-to-right reduction of the lane accumulators (the row
/// total; a strict sequential fold, never a tree, so every target agrees).
#[inline]
fn lane16_total(lane: &[f32; 16]) -> f32 {
    let mut t = 0.0f32;
    for v in lane {
        t += v;
    }
    t
}

impl WeightTier {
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
        let id = RegionId { shard: region.shard, start: region.start, len: region.len };
        let mut scratch = vec![0.0f32; vpb];
        let mut cur_first = usize::MAX;
        let mut cur_count = 0usize;
        let mut cur = Page::from(Vec::new());
        for (ri, yv) in y.iter_mut().enumerate() {
            let row = row0 + ri;
            let mut lane = [0.0f32; 16];
            for b in 0..bpr {
                let block = row * bpr + b;
                if !(cur_first..cur_first.saturating_add(cur_count)).contains(&block) {
                    let (p, first, count) = Self::page_of(self, id, block, region.start, bpp, bb, region.ty);
                    cur_first = first;
                    cur_count = count;
                    cur = p;
                }
                let off = (block - cur_first) * bb;
                if off + bb > cur.len() {
                    continue; // tail-page padding, never addressed by valid regions
                }
                region.ty.dequant_row(&cur[off..off + bb], &mut scratch, vpb as u64)?;
                dot_lane16(&scratch, &x[b * vpb..(b + 1) * vpb], b * vpb, &mut lane);
            }
            *yv = lane16_total(&lane);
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
        self.dequant_rows(region, 0, out)
    }

    /// The row-offset core of the dequant: absolute blocks
    /// `(row_off + r) * bpr + b` keep the parent identity (pages shared
    /// with every other reader of the same region).
    fn dequant_rows(&self, region: &Region, row_off: usize, out: &mut [f32]) -> Result<()> {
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
        let bpr = region.blocks_per_row();
        let id = RegionId { shard: region.shard, start: region.start, len: region.len };
        let base_block = row_off * bpr;
        let mut cur_first = usize::MAX;
        let mut cur_count = 0usize;
        let mut cur = Page::from(Vec::new());
        for (i, chunk) in out.chunks_mut(vpb).enumerate() {
            let block = base_block + i;
            if !(cur_first..cur_first.saturating_add(cur_count)).contains(&block) {
                let (p, first, count) = Self::page_of(self, id, block, region.start, bpp, bb, region.ty);
                cur_first = first;
                cur_count = count;
                cur = p;
            }
            let off = (block - cur_first) * bb;
            if off + bb > cur.len() {
                chunk.fill(0.0);
                continue;
            }
            region.ty.dequant_row(&cur[off..off + bb], chunk, vpb as u64)?;
        }
        Ok(())
    }

    /// The parallel dequant: rows split over the pool, every worker reading
    /// through the **same** region identity (sub-region views would key
    /// duplicate pages and double the cache pressure).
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
        let tier = Arc::new(self.clone());
        let id = Arc::new(RegionId { shard: region.shard, start: region.start, len: region.len });
        let out_shared = Arc::new(Mutex::new(vec![0.0f32; out.len()]));
        {
            let out_shared = Arc::clone(&out_shared);
            let in_len = region.in_len;
            let out_len = region.out_len;
            let file_base = region.start;
            let ty = region.ty;
            deepinfer_core::sync::global_pool().par_for(out_len, 32, move |s, e| {
                let region = Region { shard: id.shard, start: file_base, len: id.len, ty, in_len, out_len };
                let rows = e - s;
                let mut local = vec![0.0f32; rows * in_len];
                let _ = tier.dequant_rows(&region, s, &mut local);
                let mut g = out_shared.lock().unwrap_or_else(|p| p.into_inner());
                g[s * in_len..e * in_len].copy_from_slice(&local);
            });
        }
        let g = out_shared.lock().unwrap_or_else(|p| p.into_inner());
        out.copy_from_slice(&g);
        Ok(())
    }

    /// Gathers `rows.len()` rows of the region into `out` (row-major,
    /// `rows.len() * in_len` values) — the embedding / engram lookup.
    /// Small-row regions read through the row cache: one exact-length
    /// read per missing row (an engram row is 64 B — a page gather would
    /// pull 64 KiB for it), and repeated n-grams hit RAM.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an out-of-range row;
    /// [`Error::DimensionMismatch`] on a wrong buffer.
    pub fn gather_rows(&self, region: &Region, rows: &[u64], out: &mut [f32]) -> Result<()> {
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            if let Some(store) = self.lamq() {
                return crate::lamq::exec::gather_embed(&store, region.start as usize, rows, out);
            }
        }
        ensure!(
            out.len() == rows.len() * region.in_len,
            DimensionMismatch,
            "gather_rows: buffer of {} values, {} rows x {in} expected",
            out.len(),
            rows.len(),
            in = region.in_len
        );
        if region.row_cacheable() && self.row_budget() > 0 {
            return self.gather_rows_cached(region, rows, out);
        }
        let bpr = region.blocks_per_row();
        let bb = region.block_bytes();
        let vpb = region.ty.elements_per_block();
        let bpp = region.blocks_per_page();
        let id = RegionId { shard: region.shard, start: region.start, len: region.len };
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
                let (p, first, _count) = Self::page_of(self, id, block, region.start, bpp, bb, region.ty);
                let off = (block - first) * bb;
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

    /// The row-cache gather: each row resident as raw quant bytes, exact
    /// reads on miss. Bit-identical to the page path (the same bytes,
    /// dequantized by the same block loop).
    fn gather_rows_cached(&self, region: &Region, rows: &[u64], out: &mut [f32]) -> Result<()> {
        let rb = region.row_bytes() as usize;
        let id = RegionId { shard: region.shard, start: region.start, len: region.len };
        let vpb = region.ty.elements_per_block();
        let bb = region.block_bytes();
        let mut block_buf = vec![0u8; bb];
        let mut val = vec![0.0f32; vpb];
        for (i, &r) in rows.iter().enumerate() {
            ensure!(
                r < region.out_len as u64,
                InvalidArgument,
                "gather row {r} leaves the region's {out} rows",
                out = region.out_len
            );
            let key = (id, r);
            let bytes = {
                let mut rc = self.inner.rows.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(b) = rc.get(key) {
                    *self.inner.row_hits.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                    b
                } else {
                    *self.inner.row_misses.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                    drop(rc);
                    let mut buf = vec![0u8; rb];
                    self.inner.files[region.shard]
                        .read_exact_at(&mut buf, region.start + r * rb as u64)
                        .map_err(|e| Error::Io(format!("tier row read: {e}")))?;
                    let b = Arc::new(buf);
                    {
                        let mut rc = self.inner.rows.lock().unwrap_or_else(|p| p.into_inner());
                        let mut ev = self.inner.row_evictions.lock().unwrap_or_else(|p| p.into_inner());
                        rc.insert(key, Arc::clone(&b), &mut ev);
                    }
                    *self.inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += rb as u64;
                    b
                }
            };
            let dst = &mut out[i * region.in_len..(i + 1) * region.in_len];
            for (b, dchunk) in dst.chunks_mut(vpb).enumerate() {
                let off = b * bb;
                if off + bb > bytes.len() {
                    dchunk.fill(0.0);
                    continue;
                }
                block_buf.copy_from_slice(&bytes[off..off + bb]);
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
        if region.shard == crate::lamq::store::LAMQ_SHARD {
            if let Some(store) = tier.lamq() {
                return crate::lamq::exec::project(&store, region.start as usize, x, t_count, out, scratch);
            }
        }
        return tier.gemv(region, x, out);
    }
    if region.shard == crate::lamq::store::LAMQ_SHARD {
        if let Some(store) = tier.lamq() {
            return crate::lamq::exec::project(&store, region.start as usize, x, t_count, out, scratch);
        }
    }
    let need = region.out_len * in_len;
    if scratch.len() != need {
        *scratch = vec![0.0; need];
    }
    tier.dequant_region_par(region, scratch)?;
    // Hand the dequantized rows to the GEMM as the moved buffer itself
    // (a whole dense region is 16-64 MiB of f32 — re-copying it per
    // layer chunk was measurable prefill overhead); the Arc comes back
    // with refcount 1 and unwraps for free into the reused scratch.
    let b: Arc<Vec<f32>> = Arc::new(std::mem::take(scratch));
    let a: Arc<Vec<f32>> = Arc::new(x.to_vec());
    let y = gemm_nt_shared(&a, &b, t_count, region.out_len, in_len)?;
    *scratch = match Arc::try_unwrap(b) {
        Ok(v) => v,
        Err(shared) => (*shared).clone(),
    };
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

/// The prefetch worker: polls the queue (2 ms), warms pages through the
/// normal page path (CLOCK cache, hit/miss stats), admits hot routed
/// experts to the slab cache, fills single rows of small-row regions,
/// exits when its tier is gone. Holds only a `Weak` between tasks so the
/// tier can drop.
fn prefetch_worker(weak: Weak<Inner>) {
    loop {
        let Some(inner) = weak.upgrade() else { return };
        let task = { inner.prefetch.lock().unwrap_or_else(|p| p.into_inner()).pop_front() };
        let Some(task) = task else {
            drop(inner);
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        };
        let tier = WeightTier { inner: Arc::clone(&inner) };
        let region = Region {
            shard: task.id.shard,
            start: task.id.start,
            len: task.id.len,
            ty: task.ty,
            in_len: task.in_len,
            out_len: task.out_len,
        };
        let end = task.rows.min(region.out_len.saturating_sub(task.row_off));
        if end == 0 {
            continue;
        }
        match task.kind {
            PrefetchKind::Pages => {
                let bpr = region.blocks_per_row();
                let bpp = region.blocks_per_page();
                let bb = region.block_bytes();
                let first = task.row_off * bpr;
                let last = (task.row_off + end) * bpr;
                let mut block = first;
                while block < last {
                    let (_p, _first, count) =
                        WeightTier::page_of(&tier, task.id, block, region.start, bpp, bb, region.ty);
                    *inner.prefetched.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                    block += count.max(1);
                }
            }
            PrefetchKind::Rows => {
                // Warm exact rows (a miss later re-reads the same bytes —
                // values are untouched by warming).
                let rb = region.row_bytes() as usize;
                for r in task.row_off as u64..(task.row_off + end) as u64 {
                    let mut buf = vec![0u8; rb];
                    if tier.inner.files[region.shard].read_exact_at(&mut buf, region.start + r * rb as u64).is_err() {
                        continue;
                    }
                    let b = Arc::new(buf);
                    let mut rc = inner.rows.lock().unwrap_or_else(|p| p.into_inner());
                    let mut ev = inner.row_evictions.lock().unwrap_or_else(|p| p.into_inner());
                    let already = rc.map.contains_key(&(task.id, r));
                    rc.insert((task.id, r), b, &mut ev);
                    drop(rc);
                    if !already {
                        *inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += rb as u64;
                    }
                }
                *inner.prefetched.lock().unwrap_or_else(|p| p.into_inner()) += end as u64;
            }
            PrefetchKind::Expert => {
                // Prewarm: an expert that fits the slab budget streams in
                // as one slab ahead of the compute (the compute's own
                // slab-on-first-touch covers the laggards — either way a
                // routed expert is read exactly once, sequentially).
                let fits = {
                    let ex = inner.expert.lock().unwrap_or_else(|p| p.into_inner());
                    ex.budget >= region.len as usize && ex.budget > 0
                };
                if fits {
                    let already = {
                        let ex = inner.expert.lock().unwrap_or_else(|p| p.into_inner());
                        ex.map.contains_key(&task.id)
                    };
                    if !already {
                        // Single-flight: skip when the compute thread is
                        // already mid-read on this exact slab (it will
                        // publish); claim otherwise, read, publish, release.
                        let claimed = WeightTier { inner: Arc::clone(&inner) }.claim_expert_read(&task.id);
                        if claimed {
                            let mut buf = vec![0u8; region.len as usize];
                            let ok = tier.inner.files[region.shard]
                                .read_exact_at(&mut buf, region.start)
                                .is_ok();
                            WeightTier { inner: Arc::clone(&inner) }.release_expert_read(&task.id);
                            if ok {
                                *inner.bytes_read.lock().unwrap_or_else(|p| p.into_inner()) += region.len;
                                // Heat before expert (the sweep consults the sketch).
                                let h = inner.heat.lock().unwrap_or_else(|p| p.into_inner());
                                let mut ex = inner.expert.lock().unwrap_or_else(|p| p.into_inner());
                                let mut ev = inner.expert_evictions.lock().unwrap_or_else(|p| p.into_inner());
                                ex.insert(task.id, Arc::new(buf), &mut ev, &h);
                            }
                        }
                    }
                    *inner.prefetched.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                } else {
                    let bpr = region.blocks_per_row();
                    let bpp = region.blocks_per_page();
                    let bb = region.block_bytes();
                    let first = task.row_off * bpr;
                    let last = (task.row_off + end) * bpr;
                    let mut block = first;
                    while block < last {
                        let (_p, _first, count) =
                            WeightTier::page_of(&tier, task.id, block, region.start, bpp, bb, region.ty);
                        *inner.prefetched.lock().unwrap_or_else(|p| p.into_inner()) += 1;
                        block += count.max(1);
                    }
                }
            }
        }
    }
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
                    // The same lane-16 dot the decode GEMV uses (base 0,
                    // whole row): prefill and decode stay bit-identical.
                    let mut lane = [0.0f32; 16];
                    dot_lane16(arow, brow, 0, &mut lane);
                    local[mi * stripe + ni] = lane16_total(&lane);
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
