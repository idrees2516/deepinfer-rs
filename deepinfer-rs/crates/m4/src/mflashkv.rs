//! MFlashKV — SSD-backed long-context KV storage with model–storage
//! co-design (§3.3.2, §3.1 "KV block size").
//!
//! Complete histories reside on the SSD tier as **4 KiB pages** — with
//! `B_k = 16` and `d_h = 256`, one 8-bit block is `16 × 256 = 4096`
//! bytes, exactly one page (§3.1: "each block of the 8-bit KV cache
//! aligns exactly with a single 4 KiB SSD page, eliminating read
//! amplification"). HBM holds the active session's **slot cache**:
//! pinned sink/local blocks, reserved reads, and cached historical
//! blocks (LRU among unpinned).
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
//! Prefill write-through ([`MFlashKV::commit_block`]) backs every
//! completed block with an SSD page AND warms the slot cache, so the
//! first decode selections hit (§3.3.2: "prefill selections warm the
//! decode cache to reduce initial miss traffic"). The trailing
//! partial block (the decode hot tail) lives in HBM only
//! ([`MFlashKV::upsert_slot`]) — its page is written at block
//! completion.
//!
//! ## The precision boundary (modeling choice)
//!
//! HBM slots hold the exact f32 shared-KV rows (write-through from
//! prefill); SSD pages hold the deployed 8-bit (E4M3) form. A block
//! that was **never evicted** therefore serves bit-identical rows to
//! the in-HBM [`crate::SharedKvCache`] path, while a **refetched**
//! block carries the E4M3 round trip — deterministic either way (the
//! page content is a pure function of the committed rows).
//!
//! ## Determinism
//!
//! All state transitions are driven by explicit calls (commit / plan
//! / tick / ensure_ready / release) in program order; the LRU order
//! is a `BTreeMap` keyed `(last_use, layer, block)` with deterministic
//! ties; the hash maps are only ever probed by key, never iterated.
//! Identical call sequences produce bit-identical state and stats
//! (the replay golden).

use crate::attn::KvBlockSource;
use crate::config::Msa2Config;
use deepinfer_core::format::{e4m3_to_f32, f32_to_e4m3_rne};
use deepinfer_core::{ensure, Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Quantizes one block's shared-KV rows (`[rows][head_dim]`, the
/// rotated `c` form) into the 8-bit page: one E4M3 byte per dim,
/// row-major — `rows · head_dim` bytes total (the M4 full block:
/// 4096).
///
/// # Errors
/// [`Error::InvalidArgument`] on a non-positive `head_dim`;
/// [`Error::DimensionMismatch`] on an empty row set or a row-length
/// disagreement.
pub fn quantize_block_page(c_rows: &[f32], head_dim: usize) -> Result<Vec<u8>> {
    ensure!(head_dim >= 1, InvalidArgument, "head_dim must be >= 1");
    ensure!(
        !c_rows.is_empty(),
        DimensionMismatch,
        "c_rows is empty (a block must hold at least one row)"
    );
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
/// [`Error::DimensionMismatch`] when the page is not a multiple of
/// `head_dim`.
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

/// The SSD tier: complete histories, one page per `(layer, block)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SsdTier {
    pages: HashMap<(u32, u32), Vec<u8>>,
    /// Pages written (commit path).
    pub writes: u64,
    /// Pages read back (miss path).
    pub reads: u64,
    /// Bytes moved HBM->SSD.
    pub bytes_written: u64,
    /// Bytes moved SSD->HBM.
    pub bytes_read: u64,
}

impl SsdTier {
    /// Writes one block's page (quantized via [`quantize_block_page`]).
    ///
    /// # Errors
    /// Propagates [`quantize_block_page`].
    pub fn write_block(
        &mut self,
        layer: u32,
        block: u32,
        c_rows: &[f32],
        head_dim: usize,
    ) -> Result<()> {
        let page = quantize_block_page(c_rows, head_dim)?;
        self.bytes_written += page.len() as u64;
        self.writes += 1;
        self.pages.insert((layer, block), page);
        Ok(())
    }

    /// Reads one block's page back into f32 rows.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the page is absent;
    /// propagates [`dequantize_block_page`].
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
}

/// One HBM slot: a block's f32 shared-KV rows with pin accounting.
#[derive(Debug, Clone, PartialEq)]
struct SlotEntry {
    /// The block's f32 rows (empty while a reserved read is in
    /// flight).
    rows: Vec<f32>,
    /// Reservation pins: > 0 protects from eviction (the planner's
    /// "protected through attention's last use").
    pin: u32,
    /// The session's persistent pin (the §3.3.2 "pinned sink and
    /// local blocks").
    persistent: bool,
    last_use: u64,
    /// Whether the rows came back through the E4M3 page (the
    /// precision-boundary flag).
    from_ssd: bool,
    /// Whether this slot is a pending read reservation.
    reserved: bool,
}

impl SlotEntry {
    #[inline]
    fn evictable(&self) -> bool {
        self.pin == 0 && !self.persistent
    }
}

/// The HBM slot cache: capacity-bounded, LRU among evictable entries,
/// deterministic tie order `(last_use, layer, block)`.
#[derive(Debug, Clone, Default)]
pub struct SlotCache {
    capacity: usize,
    slots: HashMap<(u32, u32), SlotEntry>,
    /// `(last_use, layer, block) -> key` — the deterministic LRU
    /// index.
    lru: BTreeMap<(u64, u32, u32), (u32, u32)>,
    tick: u64,
    /// Slot lookups that hit.
    pub hits: u64,
    /// Slot lookups that missed.
    pub misses: u64,
    /// Entries evicted to make room.
    pub evictions: u64,
}

impl SlotCache {
    /// A cache holding at most `capacity` blocks.
    pub fn new(capacity: usize) -> Self {
        SlotCache {
            capacity,
            ..Default::default()
        }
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

    /// Whether the block is resident (including reserved-unread
    /// placeholders).
    pub fn contains(&self, layer: u32, block: u32) -> bool {
        self.slots.contains_key(&(layer, block))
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

    /// Evicts the LRU evictable entry.
    ///
    /// # Errors
    /// [`Error::CapacityExceeded`] when every entry is pinned.
    fn evict_one(&mut self) -> Result<()> {
        let victim = self
            .lru
            .iter()
            .find(|(_, key)| self.slots[key].evictable())
            .map(|(_, key)| *key);
        let Some(key) = victim else {
            return Err(Error::CapacityExceeded(format!(
                "slot cache at capacity {} with every entry pinned",
                self.capacity
            )));
        };
        let old = self.slots.remove(&key).expect("lru and slots agree");
        self.lru.remove(&(old.last_use, key.0, key.1));
        self.evictions += 1;
        Ok(())
    }

    /// Inserts (or replaces) a block's rows.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on empty rows or overwriting a
    /// reserved slot; [`Error::CapacityExceeded`] when at capacity
    /// with every entry pinned.
    pub fn insert(&mut self, layer: u32, block: u32, rows: Vec<f32>, from_ssd: bool) -> Result<()> {
        ensure!(
            !rows.is_empty(),
            InvalidArgument,
            "slot rows are empty (a block must hold at least one row)"
        );
        let key = (layer, block);
        if let Some(old) = self.slots.get(&key) {
            ensure!(
                !old.reserved,
                InvalidArgument,
                "cannot overwrite the reserved slot ({layer}, {block})"
            );
        }
        while self.slots.len() >= self.capacity && !self.slots.contains_key(&key) {
            self.evict_one()?;
        }
        if let Some(old) = self.slots.remove(&key) {
            self.lru.remove(&(old.last_use, key.0, key.1));
        }
        self.slots.insert(
            key,
            SlotEntry {
                rows,
                pin: 0,
                persistent: false,
                last_use: 0,
                from_ssd,
                reserved: false,
            },
        );
        self.touch_key(key);
        Ok(())
    }

    /// Reserves a pinned, empty slot for an in-flight read.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the block is already resident;
    /// [`Error::CapacityExceeded`] when at capacity with every entry
    /// pinned.
    fn reserve(&mut self, key: (u32, u32)) -> Result<()> {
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
        self.slots.insert(
            key,
            SlotEntry {
                rows: Vec::new(),
                pin: 1,
                persistent: false,
                last_use: 0,
                from_ssd: false,
                reserved: true,
            },
        );
        self.touch_key(key);
        Ok(())
    }

    /// Probes the block: a hit refreshes `last_use`.
    pub fn probe(&mut self, layer: u32, block: u32) -> bool {
        if self.slots.contains_key(&(layer, block)) {
            self.hits += 1;
            self.touch_key((layer, block));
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
            .filter(|e| !e.reserved && !e.rows.is_empty())
            .map(|e| e.rows.as_slice())
    }

    /// Marks the block persistently pinned (the session's sink/local
    /// blocks — never evicted while pinned).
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
    /// [`Error::InvalidArgument`] when the slot is absent, not
    /// reserved, or already filled.
    fn fill_reserved(&mut self, layer: u32, block: u32, rows: Vec<f32>) -> Result<()> {
        let Some(e) = self.slots.get_mut(&(layer, block)) else {
            return Err(Error::InvalidArgument(format!(
                "no reserved slot for ({layer}, {block})"
            )));
        };
        ensure!(
            e.reserved,
            InvalidArgument,
            "slot ({layer}, {block}) was not reserved by the planner"
        );
        ensure!(
            e.rows.is_empty(),
            InvalidArgument,
            "slot ({layer}, {block}) is already filled"
        );
        e.rows = rows;
        e.from_ssd = true;
        e.reserved = false;
        // The reservation pin stays until the explicit release after
        // attention's last use.
        Ok(())
    }
}

/// One in-flight page read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InflightRead {
    layer: u32,
    block: u32,
    deadline: u64,
}

/// The async I/O engine: a submission kernel, virtual time, and a
/// completion kernel (§3.3.2 — no resident polling; reads overlap
/// computation, completions validate before attention).
#[derive(Debug, Clone, Default)]
pub struct IoEngine {
    latency_ticks: u64,
    now: u64,
    inflight: Vec<InflightRead>,
    /// Reads submitted.
    pub submitted: u64,
    /// Reads completed.
    pub completed: u64,
    /// Virtual ticks spent waiting for deadlines (the profile's
    /// stall counter).
    pub wait_ticks: u64,
}

impl IoEngine {
    /// An engine whose page reads complete `latency_ticks` virtual
    /// ticks after submission.
    pub fn new(latency_ticks: u64) -> Self {
        IoEngine {
            latency_ticks,
            ..Default::default()
        }
    }

    /// The current virtual time.
    pub fn now(&self) -> u64 {
        self.now
    }

    /// The submission kernel: issues the planned reads and returns.
    pub fn submit(&mut self, keys: &[(u32, u32)]) -> u64 {
        let deadline = self.now + self.latency_ticks;
        for &(layer, block) in keys {
            self.inflight.push(InflightRead {
                layer,
                block,
                deadline,
            });
            self.submitted += 1;
        }
        keys.len() as u64
    }

    /// Advances virtual time by one tick (the runtime calls this as
    /// computation proceeds).
    pub fn tick(&mut self) {
        self.now += 1;
    }

    /// Whether every inflight read for `keys` has met its deadline
    /// (a key with no inflight read needs nothing).
    fn all_ready(&self, keys: &[(u32, u32)]) -> bool {
        keys.iter().all(|&k| {
            self.inflight
                .iter()
                .find(|r| (r.layer, r.block) == k)
                .map(|r| r.deadline <= self.now)
                .unwrap_or(true)
        })
    }

    /// The completion kernel: fills every reserved slot whose read
    /// deadline has passed. Returns the number completed.
    ///
    /// # Errors
    /// Propagates [`SlotCache::fill_reserved`] / [`SsdTier::read_block`].
    pub fn poll(
        &mut self,
        slots: &mut SlotCache,
        ssd: &mut SsdTier,
        head_dim: usize,
    ) -> Result<u64> {
        let mut done = 0u64;
        let mut i = 0;
        while i < self.inflight.len() {
            let r = self.inflight[i];
            if r.deadline <= self.now {
                let rows = ssd.read_block(r.layer, r.block, head_dim)?;
                slots.fill_reserved(r.layer, r.block, rows)?;
                self.inflight.remove(i);
                self.completed += 1;
                done += 1;
            } else {
                i += 1;
            }
        }
        Ok(done)
    }

    /// Blocks virtual time until every read for `keys` has completed,
    /// then polls once more (attention starts only after all selected
    /// blocks are ready — late reads cause waiting, §3.3.2).
    ///
    /// # Errors
    /// Propagates [`IoEngine::poll`].
    pub fn wait_ready(
        &mut self,
        keys: &[(u32, u32)],
        slots: &mut SlotCache,
        ssd: &mut SsdTier,
        head_dim: usize,
    ) -> Result<()> {
        while !self.all_ready(keys) {
            self.tick();
            self.wait_ticks += 1;
        }
        self.poll(slots, ssd, head_dim)?;
        Ok(())
    }
}

/// The MFlashKV manager: the SSD tier, the HBM slot cache, the read
/// planner and the I/O engine, over the paged shared-KV blocks of all
/// layers.
#[derive(Debug, Clone)]
pub struct MFlashKV {
    ssd: SsdTier,
    slots: SlotCache,
    io: IoEngine,
    head_dim: usize,
    block_size: usize,
}

impl MFlashKV {
    /// Builds the manager for an MSA2 geometry.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a non-positive `slot_capacity`;
    /// propagates [`Msa2Config::validate`].
    pub fn new(cfg: &Msa2Config, slot_capacity: usize, io_latency_ticks: u64) -> Result<Self> {
        ensure!(
            slot_capacity >= 1,
            InvalidArgument,
            "slot_capacity must be >= 1 (HBM holds at least the sink)"
        );
        cfg.validate()?;
        Ok(MFlashKV {
            ssd: SsdTier::default(),
            slots: SlotCache::new(slot_capacity),
            io: IoEngine::new(io_latency_ticks),
            head_dim: cfg.kv_heads * cfg.head_dim,
            block_size: cfg.block_size,
        })
    }

    /// The HBM slot cache (telemetry access).
    pub fn slots(&self) -> &SlotCache {
        &self.slots
    }

    /// The SSD tier (telemetry access).
    pub fn ssd(&self) -> &SsdTier {
        &self.ssd
    }

    /// The I/O engine (telemetry access).
    pub fn io(&self) -> &IoEngine {
        &self.io
    }

    /// The block size in tokens.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Advances virtual time by one tick (model computation
    /// proceeded).
    pub fn tick(&mut self) {
        self.io.tick();
    }

    /// The commit path (a completed block): backs it with an SSD page
    /// AND warms the slot cache with the exact f32 rows.
    ///
    /// # Errors
    /// Propagates [`SsdTier::write_block`] / [`SlotCache::insert`].
    pub fn commit_block(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        self.ssd.write_block(layer, block, c_rows, self.head_dim)?;
        self.slots.insert(layer, block, c_rows.to_vec(), false)
    }

    /// Upserts a block's rows into the HBM slot cache WITHOUT writing
    /// the SSD page — the decode hot tail (a trailing partial block;
    /// its page is written at block completion by
    /// [`MFlashKV::commit_block`]).
    ///
    /// # Errors
    /// Propagates [`SlotCache::insert`].
    pub fn upsert_slot(&mut self, layer: u32, block: u32, c_rows: &[f32]) -> Result<()> {
        self.slots.insert(layer, block, c_rows.to_vec(), false)
    }

    /// The planner: deduplicates the selection, resolves hits (LRU
    /// touch), and for each distinct missing block reserves a pinned
    /// HBM slot and submits the page read. Returns the (deduped,
    /// ascending) planned keys and the miss count.
    ///
    /// `pin_persistent` lists blocks to pin for the session (the
    /// sink and local blocks — they must be resident).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when a missing block has no SSD
    /// page or a persistent pin is not resident;
    /// [`Error::CapacityExceeded`] when the slots needed cannot be
    /// reserved; propagates [`IoEngine::submit`]-adjacent errors.
    pub fn plan_and_submit(
        &mut self,
        layer: u32,
        blocks: &[u32],
        pin_persistent: &[u32],
    ) -> Result<(Vec<(u32, u32)>, usize)> {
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
            self.io.submit(&reserve);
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

    /// The completion step before attention: waits for the planned
    /// blocks of `layer` (virtual time until the deadlines) and fills
    /// the reserved slots. Returns the deduped keys.
    ///
    /// # Errors
    /// Propagates [`IoEngine::wait_ready`].
    pub fn ensure_ready(&mut self, layer: u32, blocks: &[u32]) -> Result<Vec<(u32, u32)>> {
        let keys: Vec<(u32, u32)> = {
            let mut set = BTreeSet::new();
            for &b in blocks {
                set.insert((layer, b));
            }
            set.into_iter().collect()
        };
        self.io
            .wait_ready(&keys, &mut self.slots, &mut self.ssd, self.head_dim)?;
        Ok(keys)
    }

    /// Releases the reservation pins after attention's last use of
    /// the blocks.
    pub fn release(&mut self, layer: u32, blocks: &[u32]) {
        for &b in blocks {
            self.slots.release(layer, b);
        }
    }

    /// The block's rows for attention — errors when the block is not
    /// resident or its reserved read has not completed.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when not resident or not ready.
    pub fn block_rows(&self, layer: u32, block: u32) -> Result<&[f32]> {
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

    /// Whether the block can be planned NOW — resident in the HBM
    /// slot cache (a hit) or backed by an SSD page (a prefetchable
    /// miss). The trailing partial block of the hot tail is neither
    /// until its block completes; the serving seam skips it at plan
    /// time (its rows are upserted in-slot before the consuming
    /// attention, so nothing needs prefetching).
    pub fn is_plannable(&self, layer: u32, block: u32) -> bool {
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
        assert_eq!(
            page.len(),
            4096,
            "the M4 full block is exactly one 4 KiB page"
        );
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
        // Capacity 5: 3 warm blocks + 2 slack.
        let mut mf = MFlashKV::new(&c, 5, 2).unwrap();
        let rows = rows(c.block_size * 3, dh);
        for b in 0..3u32 {
            let r = &rows[b as usize * c.block_size * dh..(b as usize + 1) * c.block_size * dh];
            mf.commit_block(0, b, r).unwrap();
        }
        assert_eq!(mf.ssd().len_pages(), 3);
        assert_eq!(mf.slots().len(), 3);
        // Plan all three (with a duplicate): all hits, 0 misses —
        // the planner dedupes before probing (3 distinct blocks).
        let (_, misses) = mf.plan_and_submit(0, &[2, 1, 0, 1], &[]).unwrap();
        assert_eq!(misses, 0);
        assert_eq!(mf.slots().hits, 3);
        mf.release(0, &[0, 1, 2]);

        // Fill the cache to capacity, then three more inserts evict
        // the LRU order (2, 1, 0) — (0,0) fully evicted.
        for b in 3..8u32 {
            mf.commit_block(0, b, &vec![0.5; c.block_size * dh])
                .unwrap();
        }
        assert!(!mf.slots().contains(0, 0));

        // Plan (0,0): 1 miss -> the read comes back through the
        // E4M3 page.
        let (_, misses) = mf.plan_and_submit(0, &[0], &[]).unwrap();
        assert_eq!(misses, 1);
        mf.ensure_ready(0, &[0]).unwrap();
        let back = mf.block_rows(0, 0).unwrap();
        let expect: Vec<f32> = (0..c.block_size * dh)
            .map(|i| e4m3_to_f32(f32_to_e4m3_rne(rows[i], true)))
            .collect();
        assert_eq!(back, &expect[..], "refetched rows are the E4M3 page");
        assert_eq!(mf.ssd().reads, 1);
        mf.release(0, &[0]);
    }

    #[test]
    fn io_engine_waits_for_deadlines() {
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let mut mf = MFlashKV::new(&c, 4, 3).unwrap();
        mf.commit_block(0, 0, &vec![0.25; c.block_size * dh])
            .unwrap();
        for b in 1..4u32 {
            mf.commit_block(0, b, &vec![0.5; c.block_size * dh])
                .unwrap();
        }
        // Touch order 1, 2, 3 -> (0,0) is the LRU victim.
        mf.slots.probe(0, 1);
        mf.slots.probe(0, 2);
        mf.slots.probe(0, 3);
        mf.commit_block(0, 4, &vec![0.75; c.block_size * dh])
            .unwrap();
        assert!(!mf.slots().contains(0, 0));
        let (_, misses) = mf.plan_and_submit(0, &[0, 0, 0], &[]).unwrap();
        assert_eq!(misses, 1, "dedup: three positions, one read");
        // The read is not ready at submit time.
        assert!(mf.block_rows(0, 0).is_err());
        // One tick short: still waiting.
        mf.tick();
        assert!(mf.block_rows(0, 0).is_err());
        // ensure_ready advances virtual time to the deadline.
        mf.ensure_ready(0, &[0]).unwrap();
        assert!(!mf.block_rows(0, 0).unwrap().is_empty());
        assert_eq!(mf.io().wait_ticks, 2, "3-tick latency minus 1 elapsed tick");
        // Planning an unbacked block errors clearly.
        assert!(mf.plan_and_submit(0, &[99], &[]).is_err());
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
        let rope = deepinfer_core::rope::Rope::new(
            c.rotary_dim,
            c.rope_style,
            c.rope_base,
            None,
            c.max_position,
        )
        .unwrap();
        let rope_i = deepinfer_core::rope::Rope::new(
            c.index_rotary_dim,
            c.rope_style,
            c.rope_base,
            None,
            c.max_position,
        )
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
        rope.apply_at(&k_pos, &mut crows_rot, c.head_dim, 0)
            .unwrap();
        let mut direct =
            crate::attn::SharedKvCache::new(c.head_dim, c.rotary_dim, c.block_size).unwrap();
        let mut mf = MFlashKV::new(&c, 64, 1).unwrap();
        for j in 0..s_kv {
            direct
                .append_c_row(
                    &crows[j * c.head_dim..(j + 1) * c.head_dim],
                    k_pos[j],
                    &rope,
                )
                .unwrap();
        }
        for b in 0..s_kv.div_ceil(c.block_size) as u32 {
            let s = b as usize * c.block_size * c.head_dim;
            let e = ((b as usize + 1) * c.block_size).min(s_kv) * c.head_dim;
            mf.commit_block(0, b, &crows_rot[s..e]).unwrap();
        }

        // The selection from the real indexer.
        let ik = crate::indexer::index_key_rows(&w, &c, &rope_i, &xk, s_kv, &k_pos).unwrap();
        let st = crate::indexer::IndexKeyState::from_rows(
            &ik,
            &vec![0u64; s_kv],
            c.index_dim,
            c.compress_window,
            &w.qhat,
        )
        .unwrap();
        let scores = crate::indexer::index_scores(&w, &c, &rope_i, &st, &xq, s_q, &q_pos).unwrap();
        let n_blocks = s_kv.div_ceil(c.block_size);
        let sel = crate::select::select_blocks(&scores, s_q, n_blocks, &c, &q_pos).unwrap();
        let selection: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();

        let got_direct = selected_attention_reference(&c, &q, &direct, &selection, &q_pos).unwrap();
        let view = mf.layer_view(0);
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
                mf.commit_block(0, b, &r).unwrap();
            }
            mf.slots.probe(0, 0);
            mf.commit_block(1, 0, &vec![0.3; c.block_size * dh])
                .unwrap();
            let _ = mf.plan_and_submit(0, &[5, 2], &[]).unwrap();
            mf.tick();
            mf.tick();
            let _ = mf.ensure_ready(0, &[5, 2]).unwrap();
            let _ = mf.block_rows(0, 5).unwrap();
            mf.release(0, &[5, 2]);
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
            match (a.block_rows(0, blk), b.block_rows(0, blk)) {
                (Ok(x), Ok(y)) => assert_eq!(x, y),
                (Err(_), Err(_)) => {}
                _ => panic!("replay divergence at block {blk}"),
            }
        }
    }
}
