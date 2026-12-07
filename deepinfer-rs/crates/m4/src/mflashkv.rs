//! MFlashKV — SSD-backed long-context KV storage with model–storage co-design (§3.3.2, §3.1 "KV block size").
//!
//! Complete histories reside on the SSD tier as **4 KiB pages** — with `B_k = 16` and `d_h = 256`, one 8-bit block is `16 × 256 = 4096` bytes, exactly one page (§3.1: "each block of the 8-bit KV cache aligns exactly with a single 4 KiB SSD page, eliminating read amplification"). HBM holds the active session's **slot cache**: pinned sink/local blocks, reserved reads, and cached historical blocks (LRU among unpinned).
//!
//! ## The serving timeline (Figure 11)
//!
//! 1. **Plan** ([`MFlashKV::plan_and_submit`], at layer `n − m`):
//!    deduplicate the block selection across query positions, resolve
//!    cache hits, **reserve** HBM slots for the distinct missing
//!    blocks (a reserved slot is pinned and protected through
//!    attention's last use), and submit the page reads — the
//!    submission kernel issues the planned reads and *returns* (no
//!    resident polling).
//! 2. **Overlap**: virtual time advances ([`MFlashKV::tick`]) while
//!    the model computes the intervening layers.
//! 3. **Complete** ([`MFlashKV::ensure_ready`], before layer `n`'s
//!    attention): the completion kernel validates the reads and
//!    establishes data visibility in the reserved slots; attention
//!    then starts with all selected blocks ready (late reads cause
//!    waiting, counted in `wait_ticks`).
//!
//! Prefill write-through ([`MFlashKV::commit_block`]) backs every completed block with an SSD page AND warms the slot cache, so the first decode selections hit (§3.3.2: "prefill selections warm the decode cache to reduce initial miss traffic"). The trailing partial block (the decode hot tail) lives in HBM only ([`MFlashKV::upsert_slot`]) — its page is written at block completion.
//!
//! ## The precision boundary (modeling choice)
//!
//! HBM slots hold the exact f32 shared-KV rows (write-through from prefill); SSD pages hold the deployed 8-bit (E4M3) form. A block that was **never evicted** therefore serves bit-identical rows to the in-HBM [`crate::SharedKvCache`] path, while a **refetched** block carries the E4M3 round trip — deterministic either way (the page content is a pure function of the committed rows).
//!
//! ## Determinism
//!
//! All state transitions are driven by explicit calls (commit / plan / tick / ensure_ready / release) in program order; the LRU order is a `BTreeMap` keyed `(last_use, layer, block)` with deterministic ties; the hash maps are only ever probed by key, never iterated. Identical call sequences produce bit-identical state and stats (the replay golden).

use crate::attn::KvBlockSource;
use crate::config::Msa2Config;
use crate::iobatch::{BatchIoEngine, IoBatch, IoWriteBatch, WriteStaging, DEFAULT_QUEUE_DEPTH};
use deepinfer_core::format::{e4m3_to_f32, f32_to_e4m3_rne};
use deepinfer_core::{ensure, Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Quantizes one block's shared-KV rows (`[rows][head_dim]`, the rotated `c` form) into the 8-bit page: one E4M3 byte per dim, row-major — `rows · head_dim` bytes total (the M4 full block: 4096).
///
/// # Errors
/// [`Error::InvalidArgument`] on a non-positive `head_dim`; [`Error::DimensionMismatch`] on an empty row set or a row-length disagreement.
pub fn quantize_block_page(c_rows: &[f32], head_dim: usize) -> Result<Vec<u8>> {
    ensure!(head_dim >= 1, InvalidArgument, "head_dim must be >= 1");
    ensure!(!c_rows.is_empty(), DimensionMismatch, "c_rows is empty (a block must hold at least one row)");
    ensure!(
        c_rows.len() % head_dim == 0,
        DimensionMismatch,
        "c_rows has {} elements, not a multiple of head_dim {head_dim}",
        c_rows.len()
    );
    Ok(c_rows.iter().map(|&v| f32_to_e4m3_rne(v, true)).collect())
}

/// Dequantizes a page back into f32 shared-KV rows.
///
/// # Errors
/// [`Error::DimensionMismatch`] when the page is not a multiple of `head_dim`.
pub fn dequantize_block_page(page: &[u8], head_dim: usize) -> Result<Vec<f32>> {
    ensure!(head_dim >= 1, InvalidArgument, "head_dim must be >= 1");
    ensure!(
        page.len() % head_dim == 0,
        DimensionMismatch,
        "page has {} bytes, not a multiple of head_dim {head_dim}",
        page.len()
    );
    Ok(page.iter().map(|&b| e4m3_to_f32(b)).collect())
}

/// The SSD tier: complete histories, one page per `(layer, block)` — plus the per-layer compressed-INDEX pages a paused session's resume reloads (MFlashKV §4.1: prefill "load[s] historical KV and compressed index keys asynchronously from the SSD pool").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SsdTier {
    pages: HashMap<(u32, u32), Vec<u8>>,
    /// Per-layer index headers (geometry, lane, `q̂`, window metadata).
    index_headers: HashMap<u32, Vec<u8>>,
    /// Per-layer per-block compressed-index pages.
    index_pages: HashMap<(u32, u32), Vec<u8>>,
    /// Pages written (commit path).
    pub writes: u64,
    /// Pages read back (miss path).
    pub reads: u64,
    /// Bytes moved HBM->SSD.
    pub bytes_written: u64,
    /// Bytes moved SSD->HBM.
    pub bytes_read: u64,
    /// Index pages written (the pause path).
    pub index_writes: u64,
    /// Index pages read back (the resume path).
    pub index_reads: u64,
}

impl SsdTier {
    /// Writes one block's page (quantized via [`quantize_block_page`]).
    ///
    /// # Errors
    /// Propagates [`quantize_block_page`].
    pub fn write_block(&mut self, layer: u32, block: u32, c_rows: &[f32], head_dim: usize) -> Result<()> {
        let page = quantize_block_page(c_rows, head_dim)?;
        self.bytes_written += page.len() as u64;
        self.writes += 1;
        self.pages.insert((layer, block), page);
        Ok(())
    }

    /// Writes one block's PRE-QUANTIZED page bytes directly (the write lane's FUA completion — the content is the same pure function of the committed rows as [`SsdTier::write_block`], staged at submit time).
    pub fn write_page_bytes(&mut self, layer: u32, block: u32, page: Vec<u8>) {
        self.bytes_written += page.len() as u64;
        self.writes += 1;
        self.pages.insert((layer, block), page);
    }

    /// Reads one block's page back into f32 rows.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the page is absent; propagates [`dequantize_block_page`].
    pub fn read_block(&mut self, layer: u32, block: u32, head_dim: usize) -> Result<Vec<f32>> {
        let Some(page) = self.pages.get(&(layer, block)) else {
            return Err(Error::InvalidArgument(format!(
                "SSD page ({layer}, {block}) was never written — commit the block first"
            )));
        };
        let page = page.clone();
        self.reads += 1;
        self.bytes_read += page.len() as u64;
        dequantize_block_page(&page, head_dim)
    }

    /// Whether the `(layer, block)` page exists.
    pub fn contains(&self, layer: u32, block: u32) -> bool {
        self.pages.contains_key(&(layer, block))
    }

    /// Number of pages held.
    pub fn len_pages(&self) -> usize {
        self.pages.len()
    }

    /// Whether the tier holds no pages.
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Writes a layer's serialized index header (the pause path).
    pub fn write_index_header(&mut self, layer: u32, header: Vec<u8>) {
        self.index_writes += 1;
        self.index_headers.insert(layer, header);
    }

    /// Writes one block's serialized index page (the pause path).
    pub fn write_index_page(&mut self, layer: u32, block: u32, page: Vec<u8>) {
        self.index_writes += 1;
        self.index_pages.insert((layer, block), page);
    }

    /// Reads a layer's serialized index header back (the resume path).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the header is absent.
    pub fn read_index_header(&mut self, layer: u32) -> Result<Vec<u8>> {
        let Some(h) = self.index_headers.get(&layer) else {
            return Err(Error::InvalidArgument(format!(
                "index header of layer {layer} was never written — pause the session first"
            )));
        };
        self.index_reads += 1;
        Ok(h.clone())
    }

    /// Reads one block's serialized index page back (the resume path).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the page is absent.
    pub fn read_index_page(&mut self, layer: u32, block: u32) -> Result<Vec<u8>> {
        let Some(p) = self.index_pages.get(&(layer, block)) else {
            return Err(Error::InvalidArgument(format!(
                "index page ({layer}, {block}) was never written — pause the session first"
            )));
        };
        self.index_reads += 1;
        Ok(p.clone())
    }

    /// The block keys holding a layer's index pages, ascending.
    pub fn index_blocks(&self, layer: u32) -> Vec<u32> {
        let mut v: Vec<u32> = self.index_pages.keys().filter(|&&(l, _)| l == layer).map(|&(_, b)| b).collect();
        v.sort_unstable();
        v
    }

    /// Number of index pages held.
    pub fn len_index_pages(&self) -> usize {
        self.index_pages.len()
    }
}

/// One HBM slot: a block's f32 shared-KV rows with pin accounting.
#[derive(Debug, Clone, PartialEq)]
struct SlotEntry {
    /// The block's f32 rows (empty while a reserved read is in flight).
    rows: Vec<f32>,
    /// Reservation pins: > 0 protects from eviction (the planner's "protected through attention's last use").
    pin: u32,
    /// The session's persistent pin (the §3.3.2 "pinned sink and local blocks").
    persistent: bool,
    last_use: u64,
    /// Whether the rows came back through the E4M3 page (the precision-boundary flag).
    from_ssd: bool,
    /// Whether this slot is a pending read reservation.
    reserved: bool,
    /// The backing write is still in flight (MFlashKV §7.2: "blocks awaiting writeback leave the LRU chain until released").
    write_pending: bool,
    /// The history generation this slot belongs to — a pause bumps the pool's generation and every older-generation slot invalidates (MFlashKV §6.2).
    generation: u64,
}

impl SlotEntry {
    #[inline]
    fn evictable(&self) -> bool {
        self.pin == 0 && !self.persistent && !self.write_pending
    }
}

/// The HBM slot cache: capacity-bounded, LRU among evictable entries, deterministic tie order `(last_use, layer, block)`. History generations (MFlashKV §6.2) invalidate a paused session's slots in O(1): each entry records its generation; a pause bumps the pool's counter and stale entries stop serving hits, aging out at the cold end.
#[derive(Debug, Clone, Default)]
pub struct SlotCache {
    capacity: usize,
    slots: HashMap<(u32, u32), SlotEntry>,
    /// `(last_use, layer, block) -> key` — the deterministic LRU index.
    lru: BTreeMap<(u64, u32, u32), (u32, u32)>,
    tick: u64,
    /// The current history generation.
    generation: u64,
    /// Slot lookups that hit.
    pub hits: u64,
    /// Slot lookups that missed.
    pub misses: u64,
    /// Entries evicted to make room.
    pub evictions: u64,
    /// Stale-generation entries reclaimed (the pause path).
    pub reclaims: u64,
}

impl SlotCache {
    /// A cache holding at most `capacity` blocks.
    pub fn new(capacity: usize) -> Self {
        SlotCache { capacity, ..Default::default() }
    }

    /// The configured capacity (slots).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of occupied slots.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the cache holds no slots.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Whether the block is resident (including reserved-unread placeholders). A stale-generation entry is NOT resident (a paused history's blocks serve no hits — MFlashKV §6.2).
    pub fn contains(&self, layer: u32, block: u32) -> bool {
        self.slots.get(&(layer, block)).is_some_and(|e| e.generation == self.generation)
    }

    /// The current history generation.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Invalidates every slot in O(1) — the pause path's history free (MFlashKV §6.2: "freeing a history increments that counter, invalidating all its blocks in O(1) as their slots age out at the cold end"). Stale entries stop serving hits immediately; their physical reclamation happens lazily (probe/contains drop them; the cold end of the LRU reclaims them under pressure).
    pub fn bump_generation(&mut self) {
        self.generation += 1;
    }

    /// Drops one stale entry (the lazy reclaim).
    fn drop_stale(&mut self, key: (u32, u32), e: &SlotEntry) {
        self.lru.remove(&(e.last_use, key.0, key.1));
        self.slots.remove(&key);
        self.reclaims += 1;
    }

    fn touch_key(&mut self, key: (u32, u32)) {
        if let Some(entry) = self.slots.get_mut(&key) {
            let old = (entry.last_use, key.0, key.1);
            self.lru.remove(&old);
            self.tick += 1;
            entry.last_use = self.tick;
            self.lru.insert((entry.last_use, key.0, key.1), key);
        }
    }

    /// Evicts the LRU evictable entry — stale entries go first from the cold end (the paused history's aging-out, MFlashKV §6.2).
    ///
    /// # Errors
    /// [`Error::CapacityExceeded`] when every entry is pinned.
    fn evict_one(&mut self) -> Result<()> {
        let victim = self
            .lru
            .iter()
            .find(|(_, key)| {
                let e = &self.slots[key];
                e.generation != self.generation || e.evictable()
            })
            .map(|(_, key)| *key);
        let Some(key) = victim else {
            return Err(Error::CapacityExceeded(format!(
                "slot cache at capacity {} with every entry pinned",
                self.capacity
            )));
        };
        let old = self.slots.remove(&key).expect("lru and slots agree");
        self.lru.remove(&(old.last_use, key.0, key.1));
        if old.generation != self.generation {
            self.reclaims += 1;
        } else {
            self.evictions += 1;
        }
        Ok(())
    }

    /// Inserts (or replaces) a block's rows.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on empty rows or overwriting a reserved slot; [`Error::CapacityExceeded`] when at capacity with every entry pinned.
    pub fn insert(&mut self, layer: u32, block: u32, rows: Vec<f32>, from_ssd: bool) -> Result<()> {
        self.insert_entry(layer, block, rows, from_ssd, false)
    }

    /// Inserts (or replaces) a block's rows with a pending backing write — the write-back lane's pin (§7.2: "blocks awaiting writeback leave the LRU chain until released").
    ///
    /// # Errors
    /// Propagates [`SlotCache::insert`].
    pub fn insert_write_pending(&mut self, layer: u32, block: u32, rows: Vec<f32>) -> Result<()> {
        self.insert_entry(layer, block, rows, false, true)
    }

    fn insert_entry(
        &mut self,
        layer: u32,
        block: u32,
        rows: Vec<f32>,
        from_ssd: bool,
        write_pending: bool,
    ) -> Result<()> {
        ensure!(!rows.is_empty(), InvalidArgument, "slot rows are empty (a block must hold at least one row)");
        let key = (layer, block);
        if let Some(old) = self.slots.get(&key) {
            ensure!(!old.reserved, InvalidArgument, "cannot overwrite the reserved slot ({layer}, {block})");
        }
        while self.slots.len() >= self.capacity && !self.slots.contains_key(&key) {
            self.evict_one()?;
        }
        if let Some(old) = self.slots.remove(&key) {
            self.lru.remove(&(old.last_use, key.0, key.1));
        }
        let generation = self.generation;
        self.slots.insert(
            key,
            SlotEntry {
                rows,
                pin: 0,
                persistent: false,
                last_use: 0,
                from_ssd,
                reserved: false,
                write_pending,
                generation,
            },
        );
        self.touch_key(key);
        Ok(())
    }

    /// Reserves a pinned, empty slot for an in-flight read.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the block is already resident; [`Error::CapacityExceeded`] when at capacity with every entry pinned.
    pub fn reserve(&mut self, key: (u32, u32)) -> Result<()> {
        ensure!(
            !self.slots.contains_key(&key),
            InvalidArgument,
            "block ({}, {}) is already resident — reserve only misses",
            key.0,
            key.1
        );
        while self.slots.len() >= self.capacity {
            self.evict_one()?;
        }
        let generation = self.generation;
        self.slots.insert(
            key,
            SlotEntry {
                rows: Vec::new(),
                pin: 1,
                persistent: false,
                last_use: 0,
                from_ssd: false,
                reserved: true,
                write_pending: false,
                generation,
            },
        );
        self.touch_key(key);
        Ok(())
    }

    /// Probes the block: a hit refreshes `last_use`. A stale-generation entry is dropped on sight (the lazy reclaim) and counts as a miss.
    pub fn probe(&mut self, layer: u32, block: u32) -> bool {
        let key = (layer, block);
        if let Some(e) = self.slots.get(&key) {
            if e.generation != self.generation {
                let e = e.clone();
                self.drop_stale(key, &e);
                self.misses += 1;
                return false;
            }
            self.hits += 1;
            self.touch_key(key);
            true
        } else {
            self.misses += 1;
            false
        }
    }

    /// The block's rows, when resident and filled.
    pub fn rows(&self, layer: u32, block: u32) -> Option<&[f32]> {
        self.slots
            .get(&(layer, block))
            .filter(|e| e.generation == self.generation && !e.reserved && !e.rows.is_empty())
            .map(|e| e.rows.as_slice())
    }

    /// Releases the write-back pin of one block (no-op when absent or already released).
    pub fn clear_write_pending(&mut self, layer: u32, block: u32) {
        if let Some(e) = self.slots.get_mut(&(layer, block)) {
            e.write_pending = false;
        }
    }

    /// Marks the block persistently pinned (the session's sink/local blocks — never evicted while pinned).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when absent.
    pub fn pin_persistent(&mut self, layer: u32, block: u32) -> Result<()> {
        let Some(e) = self.slots.get_mut(&(layer, block)) else {
            return Err(Error::InvalidArgument(format!(
                "block ({layer}, {block}) is not resident — plan or commit it before pinning"
            )));
        };
        e.persistent = true;
        Ok(())
    }

    /// Releases one reservation pin (no-op for unpinned entries).
    pub fn release(&mut self, layer: u32, block: u32) {
        if let Some(e) = self.slots.get_mut(&(layer, block)) {
            e.pin = e.pin.saturating_sub(1);
        }
    }

    /// Fills a reserved slot with the completed read.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the slot is absent, not reserved, or already filled.
    pub(crate) fn fill_reserved(&mut self, layer: u32, block: u32, rows: Vec<f32>) -> Result<()> {
        let Some(e) = self.slots.get_mut(&(layer, block)) else {
            return Err(Error::InvalidArgument(format!("no reserved slot for ({layer}, {block})")));
        };
        ensure!(e.reserved, InvalidArgument, "slot ({layer}, {block}) was not reserved by the planner");
        ensure!(e.rows.is_empty(), InvalidArgument, "slot ({layer}, {block}) is already filled");
        e.rows = rows;
        e.from_ssd = true;
        e.reserved = false;
        // The reservation pin stays until the explicit release after
        // attention's last use.
        Ok(())
    }
}

/// The decode-cache warm-up policy (MFlashKV §6.3): prefill warms the decode cache with the blocks selected by the last `tail_tokens` prompt tokens ("the last min(L_ext, 512) prompt tokens"), capped at `quota_blocks` per layer ("capped at the per-layer quota (2,048 blocks at Q=32K)").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupPolicy {
    /// The trailing prompt tokens whose selections define the warm set (M4: 512).
    pub tail_tokens: usize,
    /// The per-layer warm-set cap in blocks (M4: 2,048).
    pub quota_blocks: usize,
}

impl Default for WarmupPolicy {
    fn default() -> Self {
        WarmupPolicy { tail_tokens: 512, quota_blocks: 2048 }
    }
}

/// The MFlashKV manager: the SSD tier, the HBM slot cache, the read planner and the two-stage batch I/O engine ([`BatchIoEngine`] — the IoLink/IoBatch lane with wave scheduling under the queue depth), over the paged shared-KV blocks of all layers.
///
/// The manager models the whole GPU-side hierarchy of MFlashKV §4.1/§5.2/§6.1:
///
/// * the first `hbm_layers` layers keep their KV in a **resident store** outside the LRU pool and never touch SSD pages ("layers 0–1's KV" is carved out of the pool budget — the pool serves only the offloaded layers);
/// * the decode **write-back lane** stages each completed block's page and submits it on the layer's low-priority write link (bounded outstanding, FUA completion — §7.2);
/// * the **warm-up ledger** records, per layer, the last prompt token that selected each block, and hands prefill the tail-selected warm set (§6.3);
/// * history **generations** invalidate a paused session's slots in O(1) (§6.2).
#[derive(Debug, Clone)]
pub struct MFlashKV {
    ssd: SsdTier,
    slots: SlotCache,
    io: BatchIoEngine,
    queue_depth: usize,
    head_dim: usize,
    block_size: usize,
    hbm_layers: usize,
    /// The resident store — the first `hbm_layers` layers' KV, outside the LRU pool.
    resident: HashMap<(u32, u32), Vec<f32>>,
    /// The staged payloads of in-flight backing writes (`(layer, block) -> page bytes`).
    write_staging: WriteStaging,
    /// Per-layer warm-up ledger: block -> the last prompt token that selected it (§6.3's atomicMax).
    warmup: HashMap<u32, HashMap<u32, u64>>,
    warmup_policy: WarmupPolicy,
    /// Telemetry: warm-set blocks installed at the hot end.
    pub warmup_installs: u64,
    /// Telemetry: pauses taken (the generation bumps).
    pub pauses: u64,
}

impl MFlashKV {
    /// Builds the manager for an MSA2 geometry with the default queue depth (the repository's minimum build depth, `DEPTH = 256`) and the default warm-up policy (512-tail, 2,048-block quota).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a non-positive `slot_capacity`; propagates [`Msa2Config::validate`].
    pub fn new(cfg: &Msa2Config, slot_capacity: usize, io_latency_ticks: u64) -> Result<Self> {
        Self::with_queue_depth(cfg, slot_capacity, io_latency_ticks, DEFAULT_QUEUE_DEPTH)
    }

    /// Builds the manager with an explicit per-link queue depth (the wave capacity is `depth − 1`, one slot reserved for the doorbell).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a non-positive `slot_capacity`/`queue_depth`; propagates [`Msa2Config::validate`].
    pub fn with_queue_depth(
        cfg: &Msa2Config,
        slot_capacity: usize,
        io_latency_ticks: u64,
        queue_depth: usize,
    ) -> Result<Self> {
        Self::with_policy(cfg, slot_capacity, io_latency_ticks, queue_depth, WarmupPolicy::default())
    }

    /// Builds the manager with an explicit warm-up policy (§6.3).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a non-positive `slot_capacity`/`queue_depth`; propagates [`Msa2Config::validate`].
    pub fn with_policy(
        cfg: &Msa2Config,
        slot_capacity: usize,
        io_latency_ticks: u64,
        queue_depth: usize,
        warmup_policy: WarmupPolicy,
    ) -> Result<Self> {
        ensure!(slot_capacity >= 1, InvalidArgument, "slot_capacity must be >= 1 (HBM holds at least the sink)");
        ensure!(queue_depth >= 1, InvalidArgument, "queue_depth must be >= 1");
        ensure!(warmup_policy.tail_tokens >= 1, InvalidArgument, "warmup tail_tokens must be >= 1");
        ensure!(warmup_policy.quota_blocks >= 1, InvalidArgument, "warmup quota_blocks must be >= 1");
        cfg.validate()?;
        Ok(MFlashKV {
            ssd: SsdTier::default(),
            slots: SlotCache::new(slot_capacity),
            io: BatchIoEngine::new(io_latency_ticks),
            queue_depth,
            head_dim: cfg.kv_heads * cfg.head_dim,
            block_size: cfg.block_size,
            hbm_layers: cfg.hbm_layers,
            resident: HashMap::new(),
            write_staging: HashMap::new(),
            warmup: HashMap::new(),
            warmup_policy,
            warmup_installs: 0,
            pauses: 0,
        })
    }

    /// Whether `layer`'s KV stays HBM-resident (never paged — MFlashKV §5.2).
    pub fn resident_layer(&self, layer: u32) -> bool {
        (layer as usize) < self.hbm_layers
    }

    /// Blocks currently held in the resident store.
    pub fn resident_blocks(&self) -> usize {
        self.resident.len()
    }

    /// The current history generation (bumped at each pause — §6.2).
    pub fn generation(&self) -> u64 {
        self.slots.generation()
    }

    /// The HBM slot cache (telemetry access).
    pub fn slots(&self) -> &SlotCache {
        &self.slots
    }

    /// The SSD tier (telemetry access).
    pub fn ssd(&self) -> &SsdTier {
        &self.ssd
    }

    /// The SSD tier (the pause/resume path's mutable access — index pages and page reads).
    pub fn ssd_mut(&mut self) -> &mut SsdTier {
        &mut self.ssd
    }

    /// Clears the warm-up ledger (each turn's warm set is its own — §6.3's `L_ext` counts the tokens THIS turn computes).
    pub fn clear_warmup(&mut self) {
        self.warmup.clear();
    }

    /// The two-stage batch I/O engine (telemetry access).
    pub fn io(&self) -> &BatchIoEngine {
        &self.io
    }

    /// The block size in tokens.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Advances virtual time by one tick (model computation proceeded).
    pub fn tick(&mut self) {
        self.io.tick();
    }

    /// The commit path (a completed block): backs it with an SSD page AND warms the slot cache with the exact f32 rows. A resident layer's block stays in the resident store and never touches an SSD page.
    ///
    /// # Errors
    /// Propagates [`SsdTier::write_block`] / [`SlotCache::insert`].
    pub fn commit_block(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        if self.resident_layer(layer) {
            return self.commit_resident(layer, block, c_rows);
        }
        self.ssd.write_block(layer, block, c_rows, self.head_dim)?;
        self.slots.insert(layer, block, c_rows.to_vec(), false)
    }

    /// The decode write-back lane (§7.2): stages the block's page, installs its rows in a write-pinned slot ("blocks awaiting writeback leave the LRU chain until released"), and submits the write on the layer's low-priority write link — the submission kernel issues wave 1 and RETURNS; the page becomes visible in the SSD tier only at the FUA completion ([`MFlashKV::finish_writeback`]). The trailing partial block ("the incomplete tail block stays pinned in HBM") goes through [`MFlashKV::upsert_slot`].
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on empty rows; propagates [`quantize_block_page`] and the write-batch submission.
    pub fn commit_block_async(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        if self.resident_layer(layer) {
            return self.commit_resident(layer, block, c_rows);
        }
        ensure!(!c_rows.is_empty(), InvalidArgument, "committed rows are empty (a block must hold at least one row)");
        let page = quantize_block_page(c_rows, self.head_dim)?;
        self.write_staging.insert((layer, block), page);
        self.slots.insert_write_pending(layer, block, c_rows.to_vec())?;
        if !self.io.write_link_open(layer) {
            self.io.open_write_link(layer, self.queue_depth)?;
        }
        let mut batch = IoWriteBatch::new(layer, std::slice::from_ref(&block));
        self.io.submit_write_batch(&mut batch)
    }

    fn commit_resident(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        ensure!(!c_rows.is_empty(), InvalidArgument, "resident rows are empty (a block must hold at least one row)");
        self.resident.insert((layer, block), c_rows.to_vec());
        Ok(())
    }

    /// Backing writes still staged or in flight (the pause gate's pending count).
    pub fn pending_writes(&self) -> usize {
        self.write_staging.len()
    }

    /// Drains every busy write link to FUA completion (advancing virtual time as needed — charged to `write_wait_ticks`, never the read fetch window). The staged pages become visible in the SSD tier and their write pins release.
    ///
    /// # Errors
    /// Propagates [`BatchIoEngine::finish_write_link`] (a faulted write link or a missing staged payload — after the drain).
    pub fn finish_writeback(&mut self) -> Result<u64> {
        let mut done = 0u64;
        let mut first_err: Option<Error> = None;
        let layers: Vec<u32> = self.io.write_links_busy();
        for layer in layers {
            match self.io.finish_write_link(layer, &mut self.slots, &mut self.ssd, &self.write_staging) {
                Ok(n) => done += n,
                Err(e) => first_err = first_err.or(Some(e)),
            }
        }
        // Every staged write drained (completed or failed): the
        // staging map empties either way.
        self.write_staging.clear();
        match first_err {
            Some(e) => Err(e),
            None => Ok(done),
        }
    }

    /// Upserts a block's rows into the HBM slot cache WITHOUT writing the SSD page — the decode hot tail (a trailing partial block; its page is written at block completion by [`MFlashKV::commit_block`]).
    ///
    /// # Errors
    /// Propagates [`SlotCache::insert`].
    pub fn upsert_slot(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        if self.resident_layer(layer) {
            return self.commit_resident(layer, block, c_rows);
        }
        self.slots.insert(layer, block, c_rows.to_vec(), false)
    }

    /// Records one selection event for the decode-cache warm-up ledger (§6.3: "a per-layer kernel records, for each block, the last such token that selected it (atomicMax)").
    pub fn record_warmup(&mut self, layer: u32, block: u32, token: u64) {
        self.warmup.entry(layer).or_default().entry(block).and_modify(|t| *t = (*t).max(token)).or_insert(token);
    }

    /// The warm set of one layer: the blocks selected by the last `min(L_ext, tail_tokens)` prompt tokens (the ledger's last-selecting token at or beyond `l_ext - tail`), kept MOST-RECENTLY-SELECTED-FIRST, capped at the per-layer quota (§6.3: "prefill keeps the most recently selected blocks"). Returns `(block, last_token)` pairs.
    pub fn warmup_set(&self, layer: u32, l_ext: usize) -> Vec<(u32, u64)> {
        let Some(ledger) = self.warmup.get(&layer) else { return Vec::new() };
        let cutoff = l_ext.saturating_sub(self.warmup_policy.tail_tokens.min(l_ext));
        let mut set: Vec<(u32, u64)> =
            ledger.iter().filter(|&(_, &t)| (t as usize) >= cutoff).map(|(&b, &t)| (b, t)).collect();
        // Most recently selected first; ties by ascending block.
        set.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        set.truncate(self.warmup_policy.quota_blocks);
        set
    }

    /// Installs one layer's warm set at the HOT end of the LRU (§6.3: "Between two decode steps, decode installs the blocks at the hot end"): the pairs are touched in ascending last-token order (ties ascending block), so the most recently selected block ends hottest. Only resident blocks install (the paper moves them from prefill HBM into decode slots); returns the installed count.
    pub fn install_warmup(&mut self, layer: u32, set: &[(u32, u64)]) -> usize {
        if self.resident_layer(layer) {
            return 0; // Resident layers never leave HBM.
        }
        let mut asc: Vec<(u32, u64)> = set.to_vec();
        asc.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut installed = 0usize;
        for (block, _t) in asc {
            if self.slots.probe(layer, block) {
                installed += 1;
            }
        }
        self.warmup_installs += installed as u64;
        installed
    }

    /// The pause path (§4.1: "when a session pauses, its HBM state is reclaimed once backing writes complete"): drains every backing write to FUA completion, snapshots the resident store to SSD pages (the HBM-resident layers' history must survive somewhere to "resume on any node" — a modeling choice reconciling §5.2's non-paged layers with §4.1's reclaim), bumps the history generation (every slot invalidates in O(1), §6.2), reclaims the resident store, and clears the warm-up ledger.
    ///
    /// The session's KV and index history live on in the SSD tier for the resume ([`MFlashKV::load_history`] and the serialized index pages).
    ///
    /// # Errors
    /// Propagates [`MFlashKV::finish_writeback`] (a faulted write link — the pause is still taken).
    pub fn pause_session(&mut self) -> Result<()> {
        let drain = self.finish_writeback();
        self.pauses += 1;
        // Snapshot the resident store to SSD pages (the resume form).
        let keys: Vec<((u32, u32), Vec<f32>)> = self.resident.drain().collect();
        for ((layer, block), rows) in keys {
            let _ = self.ssd.write_block(layer, block, &rows, self.head_dim);
        }
        self.slots.bump_generation();
        self.warmup.clear();
        drain.map(|_| ())
    }

    /// The resume/load path (§4.1: prefill "load[s] historical KV and compressed index keys asynchronously from the SSD pool into prefill HBM before execution"): loads `blocks` of `layer`'s history into HBM — resident layers into the resident store, offloaded layers through the plan/submit/finish read lane. Every block must have a backing page.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when a historical block has no backing page; propagates the read lane (a faulted link, an absent page).
    pub fn load_history(&mut self, layer: u32, blocks: &[u32]) -> Result<()> {
        if self.resident_layer(layer) {
            for &b in blocks {
                let rows = self.ssd.read_block(layer, b, self.head_dim)?;
                self.resident.insert((layer, b), rows);
            }
            return Ok(());
        }
        if blocks.is_empty() {
            return Ok(());
        }
        let mut sorted: Vec<u32> = blocks.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let (_, misses) = self.plan_and_submit(layer, &sorted, &[])?;
        if misses > 0 {
            self.ensure_ready(layer, &sorted)?;
        }
        Ok(())
    }

    /// The planner: deduplicates the selection, resolves hits (LRU touch), and for each distinct missing block reserves a pinned HBM slot and submits the page read. Returns the (deduped, ascending) planned keys and the miss count.
    ///
    /// `pin_persistent` lists blocks to pin for the session (the sink and local blocks — they must be resident).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when a missing block has no SSD page or a persistent pin is not resident; [`Error::CapacityExceeded`] when the slots needed cannot be reserved; propagates [`BatchIoEngine::submit_batch`]-adjacent errors.
    pub fn plan_and_submit(
        &mut self,
        layer: u32,
        blocks: &[u32],
        pin_persistent: &[u32],
    ) -> Result<(Vec<(u32, u32)>, usize)> {
        if self.resident_layer(layer) {
            // The paper's carve-out (§5.2/§6.1): a resident layer's
            // blocks live outside the pool — every selection is a hit
            // against the resident store, and no persistent pins are
            // needed (the store is inherently pinned).
            let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
            for &b in blocks {
                ensure!(
                    self.resident.contains_key(&(layer, b)),
                    InvalidArgument,
                    "resident block ({layer}, {b}) was never committed"
                );
                set.insert((layer, b));
            }
            return Ok((set.into_iter().collect(), 0));
        }
        let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
        for &b in blocks {
            set.insert((layer, b));
        }
        let mut misses = 0usize;
        let mut reserve: Vec<(u32, u32)> = Vec::new();
        for &key @ (l, b) in set.iter() {
            if self.slots.probe(l, b) {
                continue; // hit
            }
            ensure!(
                self.ssd.contains(l, b),
                InvalidArgument,
                "block ({l}, {b}) is neither resident nor backed by an SSD page — commit it first"
            );
            // Reserve a pinned slot for the read.
            self.slots.reserve(key)?;
            reserve.push(key);
            misses += 1;
        }
        if !reserve.is_empty() {
            // The two-stage batch enqueue (§3.3.2's timeline, the
            // repository's IoLink/IoBatch design): open the layer's
            // link on first use, then submit the miss batch — the
            // submission kernel issues wave 1 (up to `depth − 1`
            // reads) and returns immediately.
            if !self.io.link_open(layer) {
                self.io.open_link(layer, self.queue_depth, 0, 0)?;
            }
            let blocks: Vec<u32> = reserve.iter().map(|&(_, b)| b).collect();
            let mut batch = IoBatch::new(layer, &blocks);
            self.io.submit_batch(&mut batch)?;
        }
        // Persistent pins (sink/local): must be resident by now (hit
        // or freshly reserved).
        for &b in pin_persistent {
            ensure!(
                self.slots.contains(layer, b),
                InvalidArgument,
                "persistent pin block ({layer}, {b}) is not resident"
            );
            self.slots.pin_persistent(layer, b)?;
        }
        Ok((set.into_iter().collect(), misses))
    }

    /// The completion step before attention: finishes the layer's link — waits each wave to its deadline, completes it (a page read fills its reserved slot), and issues the next wave from the FIFO until the queue drains (late reads cause waiting, §3.3.2). Returns the deduped keys.
    ///
    /// # Errors
    /// Propagates [`BatchIoEngine::finish_link`].
    pub fn ensure_ready(&mut self, layer: u32, blocks: &[u32]) -> Result<Vec<(u32, u32)>> {
        let keys: Vec<(u32, u32)> = {
            let mut set = BTreeSet::new();
            for &b in blocks {
                set.insert((layer, b));
            }
            set.into_iter().collect()
        };
        if !self.resident_layer(layer) && self.io.link_busy(layer) {
            self.io.finish_link(layer, &mut self.slots, &mut self.ssd, self.head_dim)?;
        }
        Ok(keys)
    }

    /// Releases the reservation pins after attention's last use of the blocks (a no-op for resident layers).
    pub fn release(&mut self, layer: u32, blocks: &[u32]) {
        if self.resident_layer(layer) {
            return;
        }
        for &b in blocks {
            self.slots.release(layer, b);
        }
    }

    /// The block's rows for attention — errors when the block is not resident or its reserved read has not completed.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when not resident or not ready.
    pub fn block_rows(&self, layer: u32, block: u32) -> Result<&[f32]> {
        if self.resident_layer(layer) {
            return self.resident.get(&(layer, block)).map(|v| v.as_slice()).ok_or_else(|| {
                Error::InvalidArgument(format!("resident block ({layer}, {block}) was never committed"))
            });
        }
        let key = (layer, block);
        let Some(e) = self.slots.slots.get(&key) else {
            return Err(Error::InvalidArgument(format!(
                "block ({layer}, {block}) is not resident in the HBM slot cache"
            )));
        };
        if e.reserved || e.rows.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "block ({layer}, {block}) is reserved but its read has not completed (ensure_ready first)"
            )));
        }
        Ok(&e.rows)
    }

    /// Whether the block can be planned NOW — resident in the HBM slot cache (a hit) or backed by an SSD page (a prefetchable miss). The trailing partial block of the hot tail is neither until its block completes; the serving seam skips it at plan time (its rows are upserted in-slot before the consuming attention, so nothing needs prefetching).
    pub fn is_plannable(&self, layer: u32, block: u32) -> bool {
        if self.resident_layer(layer) {
            return self.resident.contains_key(&(layer, block));
        }
        self.slots.contains(layer, block) || self.ssd.contains(layer, block)
    }

    /// A per-layer [`KvBlockSource`] view (the attention call site).
    pub fn layer_view(&self, layer: u32) -> PagedLayerView<'_> {
        PagedLayerView { mgr: self, layer }
    }
}

/// The per-layer [`KvBlockSource`] view over [`MFlashKV`].
pub struct PagedLayerView<'a> {
    mgr: &'a MFlashKV,
    layer: u32,
}

impl KvBlockSource for PagedLayerView<'_> {
    fn block_rows(&self, block: u32) -> Result<&[f32]> {
        self.mgr.block_rows(self.layer, block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::selected_attention_reference;
    use crate::config::Msa2Config;
    use crate::weights::Msa2Weights;
    use deepinfer_core::prop::random_vec;
    use deepinfer_core::rng::Philox;

    fn cfg() -> Msa2Config {
        Msa2Config::m4_default(16, 256).unwrap()
    }

    fn rows(n: usize, dh: usize) -> Vec<f32> {
        let mut rng = Philox::new(0xF1, 2);
        random_vec(&mut rng, n * dh, 1.0)
    }

    #[test]
    fn page_round_trip_is_e4m3_and_4096_bytes() {
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let rows = rows(c.block_size, dh);
        let page = quantize_block_page(&rows, dh).unwrap();
        assert_eq!(page.len(), 4096, "the M4 full block is exactly one 4 KiB page");
        let back = dequantize_block_page(&page, dh).unwrap();
        for (i, (&a, &b)) in rows.iter().zip(back.iter()).enumerate() {
            assert_eq!(b, e4m3_to_f32(f32_to_e4m3_rne(a, true)), "row {i}");
        }
        // Short trailing block: 5 rows -> 5*256 bytes.
        let short = quantize_block_page(&rows[..5 * dh], dh).unwrap();
        assert_eq!(short.len(), 5 * dh);
        assert!(quantize_block_page(&[], dh).is_err());
        assert!(quantize_block_page(&[0.0; 7], dh).is_err());
    }

    #[test]
    fn slot_cache_lru_evicts_oldest_evictable() {
        let mut cache = SlotCache::new(2);
        cache.insert(0, 0, vec![1.0], false).unwrap();
        cache.insert(0, 1, vec![2.0], false).unwrap();
        assert_eq!(cache.len(), 2);
        // Touch (0,0) so (0,1) is the LRU.
        assert!(cache.probe(0, 0));
        cache.insert(0, 2, vec![3.0], false).unwrap(); // evicts (0,1)
        assert!(!cache.contains(0, 1));
        assert!(cache.contains(0, 0));
        assert!(cache.contains(0, 2));
        assert_eq!(cache.evictions, 1);
        // Persistently pinned entries never evict.
        cache.pin_persistent(0, 0).unwrap();
        cache.pin_persistent(0, 2).unwrap();
        assert!(cache.insert(0, 3, vec![4.0], false).is_err());
        // Un-pin via replacement is impossible while pinned? No —
        // pin is per-entry; direct insert of a PINNED key would drop
        // the pin. The API therefore forbids nothing there, but the
        // planner never re-inserts pinned blocks; capacity is the
        // guard. Unpin the LRU by hand is not an API — assert the
        // error instead.
        assert_eq!(cache.len(), 2);
        assert!(cache.pin_persistent(9, 9).is_err());
        // rows() only returns filled entries.
        assert_eq!(cache.rows(0, 0), Some(&[1.0f32][..]));
        assert_eq!(cache.rows(0, 1), None);
    }

    #[test]
    fn write_through_hits_and_misses_read_back_e4m3() {
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        const L: u32 = 2; // an offloaded layer (0–1 stay HBM-resident)
                          // Capacity 5: 3 warm blocks + 2 slack.
        let mut mf = MFlashKV::new(&c, 5, 2).unwrap();
        let rows = rows(c.block_size * 3, dh);
        for b in 0..3u32 {
            let r = &rows[b as usize * c.block_size * dh..(b as usize + 1) * c.block_size * dh];
            mf.commit_block(L, b, r).unwrap();
        }
        assert_eq!(mf.ssd().len_pages(), 3);
        assert_eq!(mf.slots().len(), 3);
        // Plan all three (with a duplicate): all hits, 0 misses —
        // the planner dedupes before probing (3 distinct blocks).
        let (_, misses) = mf.plan_and_submit(L, &[2, 1, 0, 1], &[]).unwrap();
        assert_eq!(misses, 0);
        assert_eq!(mf.slots().hits, 3);
        mf.release(L, &[0, 1, 2]);

        // Fill the cache to capacity, then three more inserts evict
        // the LRU order (2, 1, 0) — (L,0) fully evicted.
        for b in 3..8u32 {
            mf.commit_block(L, b, &vec![0.5; c.block_size * dh]).unwrap();
        }
        assert!(!mf.slots().contains(L, 0));

        // Plan (L,0): 1 miss -> the read comes back through the
        // E4M3 page.
        let (_, misses) = mf.plan_and_submit(L, &[0], &[]).unwrap();
        assert_eq!(misses, 1);
        mf.ensure_ready(L, &[0]).unwrap();
        let back = mf.block_rows(L, 0).unwrap();
        let expect: Vec<f32> = (0..c.block_size * dh).map(|i| e4m3_to_f32(f32_to_e4m3_rne(rows[i], true))).collect();
        assert_eq!(back, &expect[..], "refetched rows are the E4M3 page");
        assert_eq!(mf.ssd().reads, 1);
        mf.release(L, &[0]);
    }

    #[test]
    fn io_engine_waits_for_deadlines() {
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        const L: u32 = 2; // an offloaded layer (0–1 stay HBM-resident)
        let mut mf = MFlashKV::new(&c, 4, 3).unwrap();
        mf.commit_block(L, 0, &vec![0.25; c.block_size * dh]).unwrap();
        for b in 1..4u32 {
            mf.commit_block(L, b, &vec![0.5; c.block_size * dh]).unwrap();
        }
        // Touch order 1, 2, 3 -> (L,0) is the LRU victim.
        mf.slots.probe(L, 1);
        mf.slots.probe(L, 2);
        mf.slots.probe(L, 3);
        mf.commit_block(L, 4, &vec![0.75; c.block_size * dh]).unwrap();
        assert!(!mf.slots().contains(L, 0));
        let (_, misses) = mf.plan_and_submit(L, &[0, 0, 0], &[]).unwrap();
        assert_eq!(misses, 1, "dedup: three positions, one read");
        // The read is not ready at submit time.
        assert!(mf.block_rows(L, 0).is_err());
        // One tick short: still waiting.
        mf.tick();
        assert!(mf.block_rows(L, 0).is_err());
        // ensure_ready advances virtual time to the deadline.
        mf.ensure_ready(L, &[0]).unwrap();
        assert!(!mf.block_rows(L, 0).unwrap().is_empty());
        assert_eq!(mf.io().wait_ticks, 2, "3-tick latency minus 1 elapsed tick");
        // Planning an unbacked block errors clearly.
        assert!(mf.plan_and_submit(L, &[99], &[]).is_err());
    }

    #[test]
    fn paged_attention_bit_matches_direct_when_resident() {
        // The core exactness golden: with every selected block
        // resident (write-through, never evicted), attention over
        // the paged source is BIT-identical to the in-HBM
        // SharedKvCache path.
        let c = cfg();
        let mut rng = Philox::new(0xB17, 3);
        let w = Msa2Weights::from_config(&c, &mut rng);
        let rope =
            deepinfer_core::rope::Rope::new(c.rotary_dim, c.rope_style, c.rope_base, None, c.max_position).unwrap();
        let rope_i =
            deepinfer_core::rope::Rope::new(c.index_rotary_dim, c.rope_style, c.rope_base, None, c.max_position)
                .unwrap();
        let s_q = 2usize;
        let s_kv = 40usize;
        let xq = random_vec(&mut rng, s_q * c.hidden_size, 1.0);
        let xk = random_vec(&mut rng, s_kv * c.hidden_size, 1.0);
        let q_pos: Vec<u32> = (s_kv - s_q..s_kv).map(|p| p as u32).collect();
        let k_pos: Vec<u32> = (0..s_kv as u32).collect();

        let q = crate::attn::project_main_queries(&w, &c, &rope, &xq, s_q, &q_pos).unwrap();
        let crows = crate::attn::project_c_rows(&w, &c, &xk, s_kv).unwrap();
        // The STORED form is the rotated `c` row (the rotation depends
        // only on the absolute position — the batch apply and
        // `append_c_row`'s per-row apply are elementwise-identical).
        let mut crows_rot = crows.clone();
        rope.apply_at(&k_pos, &mut crows_rot, c.head_dim, 0).unwrap();
        let mut direct = crate::attn::SharedKvCache::new(c.head_dim, c.rotary_dim, c.block_size).unwrap();
        let mut mf = MFlashKV::new(&c, 64, 1).unwrap();
        for j in 0..s_kv {
            direct.append_c_row(&crows[j * c.head_dim..(j + 1) * c.head_dim], k_pos[j], &rope).unwrap();
        }
        const L: u32 = 2; // an offloaded layer (0–1 stay HBM-resident)
        for b in 0..s_kv.div_ceil(c.block_size) as u32 {
            let s = b as usize * c.block_size * c.head_dim;
            let e = ((b as usize + 1) * c.block_size).min(s_kv) * c.head_dim;
            mf.commit_block(L, b, &crows_rot[s..e]).unwrap();
        }

        // The selection from the real indexer.
        let ik = crate::indexer::index_key_rows(&w, &c, &rope_i, &xk, s_kv, &k_pos).unwrap();
        let st =
            crate::indexer::IndexKeyState::from_rows(&ik, &vec![0u64; s_kv], c.index_dim, c.compress_window, &w.qhat)
                .unwrap();
        let scores = crate::indexer::index_scores(&w, &c, &rope_i, &st, &xq, s_q, &q_pos).unwrap();
        let n_blocks = s_kv.div_ceil(c.block_size);
        let sel = crate::select::select_blocks(&scores, s_q, n_blocks, &c, &q_pos).unwrap();
        let selection: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();

        let got_direct = selected_attention_reference(&c, &q, &direct, &selection, &q_pos).unwrap();
        let view = mf.layer_view(L);
        let got_paged = selected_attention_reference(&c, &q, &view, &selection, &q_pos).unwrap();
        assert_eq!(got_direct, got_paged, "resident paged == direct, bit-exact");
    }

    #[test]
    fn replay_is_deterministic() {
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let build = |mf: &mut MFlashKV| {
            for b in 0..6u32 {
                let r = vec![(b as f32) * 0.1 + 0.05; c.block_size * dh];
                mf.commit_block(2, b, &r).unwrap();
            }
            mf.slots.probe(2, 0);
            mf.commit_block(3, 0, &vec![0.3; c.block_size * dh]).unwrap();
            let _ = mf.plan_and_submit(2, &[5, 2], &[]).unwrap();
            mf.tick();
            mf.tick();
            let _ = mf.ensure_ready(2, &[5, 2]).unwrap();
            let _ = mf.block_rows(2, 5).unwrap();
            mf.release(2, &[5, 2]);
        };
        let mut a = MFlashKV::new(&c, 4, 2).unwrap();
        let mut b = MFlashKV::new(&c, 4, 2).unwrap();
        build(&mut a);
        build(&mut b);
        assert_eq!(a.io().completed, b.io().completed);
        assert_eq!(a.slots().hits, b.slots().hits);
        assert_eq!(a.slots().evictions, b.slots().evictions);
        assert_eq!(a.ssd().reads, b.ssd().reads);
        // Deterministic block reads wherever both hold the block.
        for blk in 0..6u32 {
            match (a.block_rows(2, blk), b.block_rows(2, blk)) {
                (Ok(x), Ok(y)) => assert_eq!(x, y),
                (Err(_), Err(_)) => {}
                _ => panic!("replay divergence at block {blk}"),
            }
        }
    }

    #[test]
    fn resident_layers_never_page() {
        // §5.2/§6.1: the first hbm_layers layers keep their KV in
        // HBM — outside the LRU pool, never SSD-paged; the pool's
        // whole capacity serves the offloaded layers.
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let mut mf = MFlashKV::new(&c, 2, 1).unwrap();
        assert!(mf.resident_layer(0) && mf.resident_layer(1));
        assert!(!mf.resident_layer(2));
        mf.commit_block(0, 0, &vec![0.25; c.block_size * dh]).unwrap();
        mf.commit_block(1, 3, &vec![0.5; c.block_size * dh]).unwrap();
        assert!(mf.ssd().len_pages() == 0, "resident layers write no pages");
        assert_eq!(mf.resident_blocks(), 2);
        assert_eq!(mf.slots().len(), 0, "resident blocks stay out of the LRU pool");
        // Plan/attend on a resident layer: all hits, no slots, no IO.
        let (keys, misses) = mf.plan_and_submit(0, &[0, 0], &[]).unwrap();
        assert_eq!(misses, 0);
        assert_eq!(keys.len(), 1);
        assert_eq!(mf.slots().hits, 0, "resident hits never touch the pool's counters");
        mf.ensure_ready(0, &[0]).unwrap();
        assert_eq!(mf.block_rows(0, 0).unwrap().len(), c.block_size * dh);
        mf.release(0, &[0]);
        // An offloaded layer pages as usual.
        mf.commit_block(2, 0, &vec![0.75; c.block_size * dh]).unwrap();
        assert!(mf.ssd().contains(2, 0));
        // Planning an uncommitted resident block errors.
        assert!(mf.plan_and_submit(1, &[9], &[]).is_err());
    }

    #[test]
    fn write_back_lane_fua_and_pause_reclaims() {
        // §7.2 + §6.2: the async write-back stages the page and
        // keeps the slot write-pinned until the FUA completion; the
        // pause drains the writes, snapshots the resident store, and
        // invalidates every slot in O(1) — the resumed history comes
        // back through the pages.
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        const L: u32 = 2;
        let mut mf = MFlashKV::new(&c, 8, 3).unwrap();
        let rows = vec![0.3f32; c.block_size * dh];
        mf.commit_block_async(L, 0, &rows).unwrap();
        // Not yet visible (FUA pending) and the slot is write-pinned.
        assert!(!mf.ssd().contains(L, 0));
        assert_eq!(mf.pending_writes(), 1);
        assert_eq!(mf.io().writes_submitted, 1);
        // Rows still serve attention from the write-pinned slot.
        assert_eq!(mf.block_rows(L, 0).unwrap(), &rows[..]);
        // The drain: FUA completion makes the page visible.
        assert_eq!(mf.finish_writeback().unwrap(), 1);
        assert!(mf.ssd().contains(L, 0));
        assert_eq!(mf.pending_writes(), 0);
        // A pause with a pending write drains it first.
        mf.commit_block_async(L, 1, &rows).unwrap();
        mf.commit_block(0, 0, &vec![0.1; c.block_size * dh]).unwrap(); // a resident block
        let gen_before = mf.generation();
        mf.pause_session().unwrap();
        assert_eq!(mf.generation(), gen_before + 1);
        assert_eq!(mf.pauses, 1);
        assert!(mf.ssd().contains(L, 1), "the pause drains backing writes");
        assert!(mf.ssd().contains(0, 0), "the pause snapshots the resident store to pages");
        assert_eq!(mf.resident_blocks(), 0);
        // Every pool slot is invalid: probes miss, reclaims age out.
        assert!(!mf.slots().contains(L, 0));
        {
            let mut cache = std::mem::take(&mut mf.slots);
            assert!(!cache.probe(L, 0));
            let reclaims = cache.reclaims;
            mf.slots = cache;
            assert!(reclaims >= 1, "a stale probe reclaims the entry on sight");
        }
        // The history reloads through the read lane: the page's
        // E4M3 round trip.
        mf.load_history(L, &[0, 1]).unwrap();
        let back = mf.block_rows(L, 0).unwrap();
        let expect: Vec<f32> = (0..c.block_size * dh).map(|i| e4m3_to_f32(f32_to_e4m3_rne(rows[i], true))).collect();
        assert_eq!(back, &expect[..]);
        // The resident layer reloads into its store.
        mf.load_history(0, &[0]).unwrap();
        assert_eq!(mf.resident_blocks(), 1);
    }

    #[test]
    fn warmup_ledger_keeps_the_most_recently_selected() {
        // §6.3: the ledger records the last selecting token per
        // block (atomicMax); the warm set is the tail-selected
        // blocks, most-recently-selected-first, capped at the quota;
        // the install re-orders the LRU so the most recent block
        // ends hottest.
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let mut mf = MFlashKV::with_policy(&c, 4, 1, 8, WarmupPolicy { tail_tokens: 4, quota_blocks: 2 }).unwrap();
        const L: u32 = 2;
        for b in 0..4u32 {
            mf.commit_block(L, b, &vec![b as f32 * 0.1 + 0.05; c.block_size * dh]).unwrap();
        }
        mf.record_warmup(L, 0, 1);
        mf.record_warmup(L, 0, 5); // block 0: last selected at 5
        mf.record_warmup(L, 1, 2);
        mf.record_warmup(L, 2, 7); // block 2: last at 7 (in the tail)
        mf.record_warmup(L, 3, 9); // block 3: last at 9 (in the tail)
                                   // L_ext = 10, tail 4 -> cutoff 6: only blocks 2 and 3 stay.
        let set = mf.warmup_set(L, 10);
        assert_eq!(set, vec![(3u32, 9u64), (2u32, 7u64)], "most recently selected first, old selections dropped");
        // The quota caps the set.
        mf.record_warmup(L, 1, 8);
        let set = mf.warmup_set(L, 10);
        assert_eq!(set, vec![(3, 9), (1, 8)], "the 2-block quota keeps the two most recent");
        // The install re-orders the LRU: touching ascending (1 then
        // 3) leaves block 3 hottest, so an eviction takes block 0
        // (untouched) first.
        let installed = mf.install_warmup(L, &set);
        assert_eq!(installed, 2);
        assert_eq!(mf.warmup_installs, 2);
        mf.commit_block(L, 4, &vec![0.9; c.block_size * dh]).unwrap(); // evicts the LRU: block 0
        assert!(!mf.slots().contains(L, 0), "the untouched old-selection block evicts first");
        assert!(mf.slots().contains(L, 3), "the most recently selected block survives");
        // A fresh turn clears the ledger (each turn's L_ext is its own).
        mf.clear_warmup();
        assert!(mf.warmup_set(L, 10).is_empty());
        // Resident layers never install.
        assert_eq!(mf.install_warmup(0, &[(0, 1)]), 0);
    }
}
