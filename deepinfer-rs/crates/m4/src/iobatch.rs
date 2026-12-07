//! The MFlashKV **IoLink / IoBatch** transport lane — the public descriptor API and the two-stage enqueue of the MiniMax-AI/MFlashKV repository (`include/mflashkv/batch.hpp`, `DESIGN.md` "IoLink transport design", `API_IOLINK.md` "Requests, counts and graph replay"), ported as the deterministic engine under [`crate::mflashkv::MFlashKV`].
//!
//! ## The design being ported
//!
//! > "An `IoBatch` describes work for one link. It contains a request list, a device-side count and one result per request. Each request names a block relative to the link and supplies its own buffer address. … `submit_batches` reads each link's count and issues the first wave of requests. Independent work can run while the SSD processes that wave. `finish_batches` completes the first wave, then issues and completes any remaining waves." (DESIGN.md)
//!
//! On the reference: **one IoLink per layer** (the layer's blocks are the link's block range — `first_block = 0`, `block_count` open-ended, the Ascend `block_count = 0` "rest of the namespace" convention), one 4 KiB page per request, the **wave capacity `depth − 1`** (one queue slot reserved for the doorbell — the repo's "issues up to `depth − 1` requests per link"), and per-request [`IoStatus`] with the repository's exact [`IoCode`] set (`Pending`/`Success`/`NvmeError`/`TransportError`/`NotCompleted`) plus the NVMe status fields.
//!
//! ## The two-stage timeline
//!
//! * [`BatchIoEngine::submit_batch`] — the submission kernel: issues wave 1 (up to `depth − 1` requests), marks them `Pending`, and **returns immediately** (no resident polling — virtual time keeps advancing while the model computes);
//! * [`BatchIoEngine::finish_link`] — the completion kernel: waits virtual time to each wave's deadline, validates and completes the wave (a page read fills its reserved HBM slot → `Success`; an absent page → `NvmeError` with `sct = 0x00, sc = 0x80` — NVMe "LBA Out of Range"), then issues the next wave from the link's pending queue, until the queue drains — the repository's "finish completes the first wave and issues the rest".
//!
//! ## The rejection / fault contract (API_IOLINK.md)
//!
//! * a count exceeding the batch capacity **rejects the link's batch** (results within capacity stay `NotCompleted`, other links proceed — "A link failure preserves results from earlier completed waves and from other links");
//! * a **faulted link** fails its requests with `TransportError` and stops further I/O ("sets `link.device->state.fault` and stops further I/O on that link");
//! * requests never issued stay `NotCompleted` ("the request was never submitted or did not complete").
//!
//! ## Determinism
//!
//! All queues are FIFO in submit order; waves complete at their exact deadlines in issue order; the LRU/status maps are keyed lookups only. Identical call sequences produce bit-identical state and telemetry.

use crate::mflashkv::{SlotCache, SsdTier};
use deepinfer_core::{ensure, Error, Result};
use std::collections::HashMap;

/// The per-request completion code — the repository's `mflashkv::IoCode` (`include/mflashkv/batch.hpp`), verbatim.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum IoCode {
    /// The request has been submitted and awaits completion.
    Pending,
    /// The request succeeded; read data is visible once the finish dependency completes.
    #[default]
    Success,
    /// The SSD returned an error; see the NVMe status fields.
    NvmeError,
    /// A transport failure, invalid CQE or timeout occurred, or the link was faulted.
    TransportError,
    /// The request was never submitted or did not complete.
    NotCompleted,
}

/// The per-request status — the repository's `IoStatus` (64-byte, one per AIV cache line on the accelerator; the reference keeps the fields).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IoStatus {
    /// The completion code.
    pub code: IoCode,
    /// The NVMe status code type (`nvme_sct`) of an `NvmeError`.
    pub nvme_sct: u8,
    /// The NVMe status code (`nvme_sc`) of an `NvmeError`.
    pub nvme_sc: u8,
}

impl IoStatus {
    /// A `Success` status.
    pub const SUCCESS: IoStatus = IoStatus { code: IoCode::Success, nvme_sct: 0, nvme_sc: 0 };
    /// The status of a read whose block has no backing page — NVMe "LBA Out of Range" (`sct = 0x00, sc = 0x80`).
    pub const NVME_LBA_OUT_OF_RANGE: IoStatus = IoStatus { code: IoCode::NvmeError, nvme_sct: 0x00, nvme_sc: 0x80 };
}

/// One request: a 4 KiB block read — `block_id` is relative to the link's `first_block` (the layer's block index on this lane), the destination being the link's reserved HBM slot for that block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoRequest {
    /// The block relative to the link's range.
    pub block_id: u32,
}

/// The batch descriptor — the repository's `IoBatch` (`link`, `RequestView { items, count, capacity }`, `results`): the request list IS the capacity, `count` is the device-side scalar, `results` one entry per request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IoBatch {
    /// The link (the layer) the work runs on.
    pub link_layer: u32,
    /// The request list (capacity).
    pub requests: Vec<IoRequest>,
    /// The device-side count — work beyond it stays `NotCompleted` ("A link with a count of zero stays idle").
    pub count: usize,
    /// One status per request, filled by the engine.
    pub results: Vec<IoStatus>,
}

impl IoBatch {
    /// A batch for `link_layer` reading `blocks` (count = the full list).
    pub fn new(link_layer: u32, blocks: &[u32]) -> Self {
        IoBatch {
            link_layer,
            requests: blocks.iter().map(|&b| IoRequest { block_id: b }).collect(),
            count: blocks.len(),
            results: vec![IoStatus { code: IoCode::NotCompleted, nvme_sct: 0, nvme_sc: 0 }; blocks.len()],
        }
    }
}

/// One IoLink: an NVMe I/O queue pair owned by one layer, with its queue depth and fault state (the repository's `IoLink` + `IoLinkDevice::state.fault`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoLink {
    /// The layer this link serves.
    pub layer: u32,
    /// The maximum queue depth (the build-time `DEPTH`; the wave capacity is `depth − 1`).
    pub depth: usize,
    /// The first block of the link's range (0 on this lane).
    pub first_block: u32,
    /// The block count (0 = the rest of the namespace, the Ascend convention).
    pub block_count: u32,
    /// Whether the link has faulted (further I/O fails with `TransportError`).
    pub faulted: bool,
}

/// One in-flight page read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Inflight {
    layer: u32,
    block: u32,
    deadline: u64,
}

/// The two-stage batch I/O engine: the submission kernel, virtual time, and the completion kernel over per-layer IoLinks.
#[derive(Debug, Clone, Default)]
pub struct BatchIoEngine {
    latency_ticks: u64,
    now: u64,
    links: HashMap<u32, IoLink>,
    /// Per-link FIFO of blocks awaiting a wave slot.
    pending: HashMap<u32, Vec<u32>>,
    inflight: Vec<Inflight>,
    /// The last completion status per (layer, block) — the status source for batch replay.
    last_status: HashMap<(u32, u32), IoStatus>,
    /// Reads submitted into waves.
    pub submitted: u64,
    /// Reads resolved (success or error).
    pub completed: u64,
    /// Virtual ticks spent waiting for wave deadlines (the stall counter).
    pub wait_ticks: u64,
    /// Waves issued (wave 1 at submit + one per completion round).
    pub waves: u64,
    /// The high-water mark of concurrently in-flight requests.
    pub max_inflight: u64,
    /// Requests resolved `NvmeError`.
    pub nvme_errors: u64,
    /// Requests resolved `TransportError` (faulted links).
    pub transport_errors: u64,
    /// Batches rejected for a count exceeding capacity.
    pub rejected: u64,
}

/// The default queue depth — the repository's minimum build depth (`DEPTH=256`, the Ascend backend's verified depth).
pub const DEFAULT_QUEUE_DEPTH: usize = 256;

impl BatchIoEngine {
    /// An engine whose page reads complete `latency_ticks` virtual ticks after their wave is issued.
    pub fn new(latency_ticks: u64) -> Self {
        BatchIoEngine { latency_ticks, ..Default::default() }
    }

    /// The current virtual time.
    pub fn now(&self) -> u64 {
        self.now
    }

    /// The wave capacity: `depth − 1` (one queue slot reserved for the doorbell).
    fn wave_cap(depth: usize) -> usize {
        depth.saturating_sub(1).max(1)
    }

    /// Opens (or re-configures) a layer's IoLink. Idempotent — re-opening resets the link's pending queue into the engine state unchanged.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a zero `depth`.
    pub fn open_link(&mut self, layer: u32, depth: usize, first_block: u32, block_count: u32) -> Result<()> {
        ensure!(depth >= 1, InvalidArgument, "queue depth must be >= 1 (got {depth})");
        self.links.insert(layer, IoLink { layer, depth, first_block, block_count, faulted: false });
        self.pending.entry(layer).or_default();
        Ok(())
    }

    /// Faults a link (the transport failure contract: further I/O on it fails `TransportError`).
    pub fn fault_link(&mut self, layer: u32) {
        if let Some(link) = self.links.get_mut(&layer) {
            link.faulted = true;
        }
        // In-flight requests of the link resolve TransportError at the
        // next finish; pending ones are dropped with that status.
        let p = self.pending.remove(&layer).unwrap_or_default();
        for block in p {
            self.transport_errors += 1;
            self.last_status.insert((layer, block), IoStatus { code: IoCode::TransportError, nvme_sct: 0, nvme_sc: 0 });
        }
    }

    /// Whether the layer's link is open.
    pub fn link_open(&self, layer: u32) -> bool {
        self.links.contains_key(&layer)
    }

    /// The submission kernel on ONE batch: issues wave 1 (up to `depth − 1` requests), marks them `Pending`, and returns — virtual time keeps advancing while the SSD processes the wave. The rest of the batch queues on the link FIFO.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the link is not open or the count exceeds the capacity (the link's batch is rejected: results within capacity stay `NotCompleted`); [`Error::CapacityExceeded`] never — queueing is unbounded pending.
    pub fn submit_batch(&mut self, batch: &mut IoBatch) -> Result<()> {
        let layer = batch.link_layer;
        ensure!(self.links.contains_key(&layer), InvalidArgument, "link {layer} is not open (open_link first)");
        batch.results.clear();
        batch.results.resize(batch.requests.len(), IoStatus { code: IoCode::NotCompleted, nvme_sct: 0, nvme_sc: 0 });
        ensure!(
            batch.count <= batch.requests.len(),
            InvalidArgument,
            "count {} exceeds the batch capacity {} — the link's batch is rejected",
            batch.count,
            batch.requests.len()
        );
        if batch.count == 0 {
            return Ok(()); // "A link with a count of zero stays idle"
        }
        let faulted = self.links[&layer].faulted;
        if faulted {
            // A faulted link fails its requests immediately.
            for req in batch.requests.iter().take(batch.count) {
                self.last_status
                    .insert((layer, req.block_id), IoStatus { code: IoCode::TransportError, nvme_sct: 0, nvme_sc: 0 });
            }
            self.transport_errors += batch.count as u64;
            for st in batch.results.iter_mut().take(batch.count) {
                *st = IoStatus { code: IoCode::TransportError, nvme_sct: 0, nvme_sc: 0 };
            }
            return Ok(());
        }
        // Queue the whole batch onto the link FIFO, then issue wave 1
        // from the FIFO head (in submit order).
        let queue = self.pending.entry(layer).or_default();
        for req in batch.requests.iter().take(batch.count) {
            queue.push(req.block_id);
        }
        let depth = self.links[&layer].depth;
        self.issue_wave(layer, Self::wave_cap(depth));
        // Per-request Pending marking: a request is Pending iff it
        // is currently in flight (issued); queued ones stay
        // NotCompleted — the caller-visible contract is that finish
        // fills every result within count.
        for (req, st) in batch.requests.iter().zip(batch.results.iter_mut()) {
            let flying = self.inflight.iter().any(|r| r.layer == layer && r.block == req.block_id);
            if flying {
                *st = IoStatus { code: IoCode::Pending, nvme_sct: 0, nvme_sc: 0 };
            }
        }
        Ok(())
    }

    /// Issues up to `cap` requests from the link's pending FIFO into a new wave at the current time.
    fn issue_wave(&mut self, layer: u32, cap: usize) {
        let queue = {
            let Some(q) = self.pending.get_mut(&layer) else { return };
            let n = q.len().min(cap);
            q.drain(..n).collect::<Vec<u32>>()
        };
        if queue.is_empty() {
            return;
        }
        let deadline = self.now + self.latency_ticks;
        for block in queue {
            self.inflight.push(Inflight { layer, block, deadline });
            self.last_status.insert((layer, block), IoStatus { code: IoCode::Pending, nvme_sct: 0, nvme_sc: 0 });
            self.submitted += 1;
        }
        self.waves += 1;
        let n = self.inflight.len() as u64;
        if n > self.max_inflight {
            self.max_inflight = n;
        }
    }

    /// Advances virtual time by one tick (the runtime calls this as computation proceeds).
    pub fn tick(&mut self) {
        self.now += 1;
    }

    /// The completion kernel for one link: waits each wave to its deadline, completes it (the page read fills the reserved slot → `Success`; an absent page → `NvmeError` "LBA Out of Range"), and issues the next wave from the link's FIFO, until the link drains. Returns the completed request count.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the link is not open, or a block resolved `NvmeError`/`TransportError` (returned AFTER the drain, with the statuses recorded — the caller consumes only `Success` data).
    pub fn finish_link(
        &mut self,
        layer: u32,
        slots: &mut SlotCache,
        ssd: &mut SsdTier,
        head_dim: usize,
    ) -> Result<u64> {
        ensure!(self.links.contains_key(&layer), InvalidArgument, "link {layer} is not open (open_link first)");
        let mut done = 0u64;
        let mut first_err: Option<Error> = None;
        while let Some(earliest) = self.inflight.iter().filter(|r| r.layer == layer).map(|r| r.deadline).min() {
            // Only this link's inflight matter; other links' waves are
            // untouched (their batches finish on their own links).
            while self.now < earliest {
                self.tick();
                self.wait_ticks += 1;
            }
            // Complete every wave whose deadline has passed (in FIFO
            // order — the deterministic completion sequence).
            let mut i = 0;
            while i < self.inflight.len() {
                let r = self.inflight[i];
                if r.layer == layer && r.deadline <= self.now {
                    let status = if ssd.contains(r.layer, r.block) {
                        let rows = ssd.read_block(r.layer, r.block, head_dim)?;
                        slots.fill_reserved(r.layer, r.block, rows)?;
                        IoStatus::SUCCESS
                    } else {
                        self.nvme_errors += 1;
                        IoStatus::NVME_LBA_OUT_OF_RANGE
                    };
                    self.last_status.insert((r.layer, r.block), status);
                    self.inflight.remove(i);
                    self.completed += 1;
                    done += 1;
                    if status.code != IoCode::Success && first_err.is_none() {
                        first_err = Some(Error::InvalidArgument(format!(
                            "block ({}, {}) failed its page read: {:?} (sct=0x{:02X}, sc=0x{:02X})",
                            r.layer, r.block, status.code, status.nvme_sct, status.nvme_sc
                        )));
                    }
                } else {
                    i += 1;
                }
            }
            if self.links[&layer].faulted {
                // A fault mid-drain: the remaining requests fail.
                let mut i = 0;
                while i < self.inflight.len() {
                    let r = self.inflight[i];
                    if r.layer == layer {
                        self.transport_errors += 1;
                        self.last_status.insert(
                            (r.layer, r.block),
                            IoStatus { code: IoCode::TransportError, nvme_sct: 0, nvme_sc: 0 },
                        );
                        self.inflight.remove(i);
                        self.completed += 1;
                        done += 1;
                        if first_err.is_none() {
                            first_err = Some(Error::InvalidArgument(format!(
                                "link {layer} faulted with block ({}, {}) in flight",
                                r.layer, r.block
                            )));
                        }
                    } else {
                        i += 1;
                    }
                }
                self.pending.remove(&layer);
                break;
            }
            // Issue the next wave from this link's FIFO.
            let depth = self.links[&layer].depth;
            self.issue_wave(layer, Self::wave_cap(depth));
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(done),
        }
    }

    /// The two-stage enqueue over a batch set (the repository's `submit_batches` / `finish_batches` pair): submit every batch's wave 1, then finish (drain) every batch's link and fill its per-request results (`Success`, `NvmeError`, `TransportError` or `NotCompleted`).
    ///
    /// A link may appear once per execution; a rejected batch (count over capacity) errors after the others proceed, its results within capacity left `NotCompleted`.
    ///
    /// # Errors
    /// Propagates [`BatchIoEngine::submit_batch`] / [`BatchIoEngine::finish_link`].
    pub fn submit_and_finish(
        &mut self,
        batches: &mut [IoBatch],
        slots: &mut SlotCache,
        ssd: &mut SsdTier,
        head_dim: usize,
    ) -> Result<()> {
        let mut first_err: Option<Error> = None;
        for batch in batches.iter_mut() {
            if let Err(e) = self.submit_batch(batch) {
                self.rejected += 1;
                first_err = first_err.or(Some(e));
            }
        }
        for batch in batches.iter_mut() {
            if let Err(e) = self.finish_link(batch.link_layer, slots, ssd, head_dim) {
                first_err = first_err.or(Some(e));
            }
            for (req, st) in batch.requests.iter().zip(batch.results.iter_mut()) {
                *st = self.last_status.get(&(batch.link_layer, req.block_id)).copied().unwrap_or(IoStatus {
                    code: IoCode::NotCompleted,
                    nvme_sct: 0,
                    nvme_sc: 0,
                });
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Whether any wave of `layer` is still in flight or queued.
    pub fn link_busy(&self, layer: u32) -> bool {
        self.inflight.iter().any(|r| r.layer == layer) || self.pending.get(&layer).is_some_and(|q| !q.is_empty())
    }

    /// The last recorded status of a `(layer, block)` request — the source the batch results are filled from at finish.
    pub fn status_of(&self, layer: u32, block: u32) -> IoStatus {
        self.last_status.get(&(layer, block)).copied().unwrap_or(IoStatus {
            code: IoCode::NotCompleted,
            nvme_sct: 0,
            nvme_sc: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Msa2Config;
    use deepinfer_core::prop::random_vec;
    use deepinfer_core::rng::Philox;

    fn cfg() -> Msa2Config {
        Msa2Config::m4_default(16, 256).unwrap()
    }

    fn rows(n: usize, dh: usize) -> Vec<f32> {
        let mut rng = Philox::new(0x10, 2);
        random_vec(&mut rng, n * dh, 1.0)
    }

    #[test]
    fn wave_scheduling_under_bounded_depth() {
        // depth 3 -> wave capacity 2: six misses drain in three waves,
        // each latency ticks long.
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let mut ssd = SsdTier::default();
        for b in 0..6u32 {
            ssd.write_block(0, b, &rows(c.block_size, dh), dh).unwrap();
        }
        let mut slots = SlotCache::new(16);
        for b in 0..6u32 {
            slots.reserve((0, b)).unwrap();
        }
        let mut io = BatchIoEngine::new(3);
        io.open_link(0, 3, 0, 0).unwrap();
        let mut batch = IoBatch::new(0, &[0, 1, 2, 3, 4, 5]);
        io.submit_batch(&mut batch).unwrap();
        assert_eq!(io.submitted, 2, "wave 1 issues depth-1 = 2 requests");
        assert!(io.link_busy(0));
        // Wave 1 not ready yet.
        assert!(slots.rows(0, 0).is_none());
        let done = io.finish_link(0, &mut slots, &mut ssd, dh).unwrap();
        assert_eq!(done, 6);
        assert_eq!(io.waves, 3, "three waves of two");
        assert_eq!(io.max_inflight, 2);
        // 6 reads, latency 3 per wave, pipelined back-to-back:
        // finish waits until now = 3 then 6 then 9 — 9 wait ticks
        // (time starts at 0, no model compute in between).
        assert_eq!(io.wait_ticks, 9);
        assert_eq!(io.completed, 6);
        assert!(slots.rows(0, 5).is_some());
        assert_eq!(io.status_of(0, 3).code, IoCode::Success);
    }

    #[test]
    fn zero_count_link_stays_idle() {
        let mut io = BatchIoEngine::new(2);
        io.open_link(0, 4, 0, 0).unwrap();
        let mut batch = IoBatch::new(0, &[]);
        io.submit_batch(&mut batch).unwrap();
        assert_eq!(io.submitted, 0);
        assert!(!io.link_busy(0));
        let mut slots = SlotCache::new(4);
        let mut ssd = SsdTier::default();
        assert_eq!(io.finish_link(0, &mut slots, &mut ssd, 128).unwrap(), 0);
    }

    #[test]
    fn count_over_capacity_rejects_the_batch() {
        let mut io = BatchIoEngine::new(1);
        io.open_link(0, 4, 0, 0).unwrap();
        let mut batch =
            IoBatch { link_layer: 0, requests: vec![IoRequest { block_id: 0 }], count: 2, results: Vec::new() };
        assert!(io.submit_batch(&mut batch).is_err());
        assert_eq!(batch.results.len(), 1);
        assert_eq!(batch.results[0].code, IoCode::NotCompleted);
        assert_eq!(io.submitted, 0);
    }

    #[test]
    fn absent_page_reads_nvme_error() {
        let mut io = BatchIoEngine::new(1);
        io.open_link(0, 4, 0, 0).unwrap();
        let mut batch = IoBatch::new(0, &[7]);
        io.submit_batch(&mut batch).unwrap();
        let mut slots = SlotCache::new(4);
        let mut ssd = SsdTier::default();
        let err = io.finish_link(0, &mut slots, &mut ssd, 128).unwrap_err();
        assert!(format!("{err}").contains("failed its page read"), "{err}");
        assert_eq!(io.nvme_errors, 1);
        assert_eq!(io.status_of(0, 7).code, IoCode::NvmeError);
        assert_eq!(io.status_of(0, 7).nvme_sc, 0x80);
    }

    #[test]
    fn faulted_link_fails_with_transport_error() {
        let mut io = BatchIoEngine::new(1);
        io.open_link(0, 4, 0, 0).unwrap();
        io.fault_link(0);
        let mut batch = IoBatch::new(0, &[1, 2]);
        io.submit_batch(&mut batch).unwrap();
        assert_eq!(io.transport_errors, 2);
        for st in &batch.results {
            assert_eq!(st.code, IoCode::TransportError);
        }
    }

    #[test]
    fn submit_and_finish_replays_statuses() {
        // The two-stage enqueue over a batch set: statuses land in the
        // results arrays, replay-deterministic.
        let c = cfg();
        let dh = c.kv_heads * c.head_dim;
        let mut slots = SlotCache::new(16);
        let mut ssd = SsdTier::default();
        for b in 0..4u32 {
            ssd.write_block(0, b, &rows(c.block_size, dh), dh).unwrap();
            slots.reserve((0, b)).unwrap();
        }
        let mut io = BatchIoEngine::new(2);
        io.open_link(0, 8, 0, 0).unwrap();
        let mut batches = vec![IoBatch::new(0, &[0, 1]), IoBatch::new(0, &[2, 3])];
        io.submit_and_finish(&mut batches, &mut slots, &mut ssd, dh).unwrap();
        for b in &batches {
            for st in &b.results {
                assert_eq!(st.code, IoCode::Success);
            }
        }
        assert_eq!(io.completed, 4);
        assert!(slots.rows(0, 3).is_some());
        // Replay: the same descriptors with fresh work (blocks 4/5 —
        // resident blocks would be hits, not reads).
        for b in 4..6u32 {
            ssd.write_block(0, b, &rows(c.block_size, dh), dh).unwrap();
            slots.reserve((0, b)).unwrap();
        }
        let mut again = vec![IoBatch::new(0, &[4, 5])];
        io.submit_and_finish(&mut again, &mut slots, &mut ssd, dh).unwrap();
        assert_eq!(again[0].results[0].code, IoCode::Success);
        assert!(slots.rows(0, 5).is_some());
    }
}
