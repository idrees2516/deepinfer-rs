//! Batch host-to-device staging over a dedicated copy stream.
//!
//! Upstream commit `7008148` (`csrc/copy_streams.{hpp,cpp}` +
//! `deepinfer/copy_streams.py`) moves per-step input uploads off the
//! compute stream: each single-device worker owns one copy stream, and
//! `to_device` copies a batch of host sources into **one shared
//! contiguous device allocation** — small sources (non-empty, at most
//! 64 KiB) are stable-partitioned to the front and coalesced into a
//! single staging DMA, large ones go direct (individual DMAs), offsets
//! are 256-byte aligned, and one event on the copy stream makes the
//! compute stream wait before the results are consumed.
//!
//! Divergences from upstream (documented): upstream `Tensor` views are
//! created for every input including empty ones; our [`Buffer::slice`]
//! rejects zero-length views, so zero-length sources are skipped from
//! the output (callers with empty sources handle them outside the
//! batch). Upstream requires pinned host memory for the direct DMAs;
//! the modeled/gpu stream API accepts plain host slices.

use deepinfer_core::{ensure, Error, Result};
use deepinfer_gpu::{Buffer, Device, Stream};

/// Preserve the alignment kernels would get from independent device
/// allocations (upstream `kAlignment`).
pub(crate) const COPY_ALIGN: usize = 256;

/// Coalesce multiple small sources into one staging DMA; keep large
/// sources (e.g. 128k-token inputs) zero-copy (upstream
/// `kMaxStagedTensorBytes`).
pub(crate) const MAX_STAGED_BYTES: usize = 64 << 10;

/// The pure layout of one batch H2D copy: which sources share the one
/// device allocation, at what offsets, and how far the staging prefix
/// reaches. Deterministic and device-free, so it is unit-tested
/// directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CopyPlan {
    /// Non-empty slots in partition order (small sources first,
    /// relative order preserved within both groups).
    pub(crate) slots: Vec<CopySlot>,
    /// The shared allocation's size in bytes (`[0, total_bytes)`).
    pub(crate) total_bytes: usize,
    /// The staging prefix: `[0, staged_bytes)` covers exactly the
    /// first `small_count` slots.
    pub(crate) staged_bytes: usize,
    /// How many leading slots are small (and thus staged when
    /// `small_count > 1`).
    pub(crate) small_count: usize,
}

/// One non-empty source's placement in the shared allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopySlot {
    /// The source's index in the caller's batch.
    pub(crate) source: usize,
    /// Byte offset in the shared allocation (always `COPY_ALIGN`-al
    /// aligned).
    pub(crate) offset: usize,
    /// Source length in bytes.
    pub(crate) nbytes: usize,
}

impl CopyPlan {
    /// Plans the batch for source lengths `sizes` (empty sources get no
    /// slot and no output view). Panics never: overflow is reported as
    /// an error upstream reports as a TORCH_CHECK.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the running total would overflow.
    pub(crate) fn new(sizes: &[usize]) -> Result<CopyPlan> {
        let mut slots = Vec::with_capacity(sizes.len());
        for (source, &nbytes) in sizes.iter().enumerate() {
            if nbytes == 0 {
                continue;
            }
            slots.push(CopySlot {
                source,
                offset: 0,
                nbytes,
            });
        }
        // Stable-partition the small sources to the front (upstream's
        // `std::stable_partition`).
        slots.sort_by_key(|s| usize::from(!is_small(s.nbytes)));
        let small_count = slots.iter().filter(|s| is_small(s.nbytes)).count();
        let mut total_bytes = 0usize;
        let mut staged_bytes = 0usize;
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.offset = total_bytes;
            // Upstream: total = (total + n + align - 1) / align * align,
            // overflow-checked (TORCH_CHECK "batch copy size overflow").
            let next = total_bytes
                .checked_add(slot.nbytes)
                .and_then(|t| t.checked_add(COPY_ALIGN - 1))
                .ok_or_else(|| Error::invalid("batch copy size overflow"))?;
            total_bytes = next - next % COPY_ALIGN;
            if i < small_count {
                staged_bytes = total_bytes;
            }
        }
        Ok(CopyPlan {
            slots,
            total_bytes,
            staged_bytes,
            small_count,
        })
    }
}

/// Whether `nbytes` belongs in the staging group (non-empty, at most
/// [`MAX_STAGED_BYTES`]).
fn is_small(nbytes: usize) -> bool {
    nbytes > 0 && nbytes <= MAX_STAGED_BYTES
}

/// Upstream `to_device`: copy a batch of host sources into one shared
/// device allocation on `stream` (the worker's dedicated copy stream),
/// with the small-prefix staging DMA and per-source direct DMAs for the
/// rest, then make `compute` wait for the whole batch through one
/// event. Returns the shared parent allocation plus the per-source
/// views in input order — **the views borrow the parent's device
/// memory, so both halves must stay owned together** (zero-length
/// sources yield no view; see the module docs).
///
/// # Errors
/// [`Error::InvalidArgument`] when the batch is empty or overflows;
/// device errors from the allocation, DMAs or event as they occur.
pub(crate) fn to_device(
    stream: &Stream,
    dev: &Device,
    compute: &Stream,
    sources: &[&[u8]],
) -> Result<(Buffer, Vec<Option<Buffer>>)> {
    let plan = CopyPlan::new(&sources.iter().map(|s| s.len()).collect::<Vec<_>>())?;
    ensure!(
        plan.total_bytes > 0,
        InvalidArgument,
        "to_device: the batch holds no bytes"
    );
    let shared = dev.alloc(plan.total_bytes)?;
    // Stage the small prefix when there is more than one small source
    // (a single small source goes direct, exactly like upstream).
    let stage_small = plan.small_count > 1;
    if stage_small {
        let mut staging = vec![0u8; plan.staged_bytes];
        for slot in &plan.slots[..plan.small_count] {
            staging[slot.offset..slot.offset + slot.nbytes].copy_from_slice(sources[slot.source]);
        }
        let view = shared.slice(0, plan.staged_bytes)?;
        stream.write_async(dev, &view, &staging)?;
    }
    for slot in &plan.slots[if stage_small { plan.small_count } else { 0 }..] {
        let view = shared.slice(slot.offset, slot.nbytes)?;
        stream.write_async(dev, &view, sources[slot.source])?;
    }
    // The compute stream consumes the views only after the batch lands
    // (upstream: `ready.record(copy_stream); ready.block(caller)`).
    let ready = dev.event()?;
    ready.record(stream)?;
    compute.wait_event(dev, &ready)?;
    // Views in input order (skipping empty sources).
    let mut outs: Vec<Option<Buffer>> = (0..sources.len()).map(|_| None).collect();
    for slot in &plan.slots {
        outs[slot.source] = Some(shared.slice(slot.offset, slot.nbytes)?);
    }
    Ok((shared, outs))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream layout: stable small-first partition, 256-byte
    /// aligned offsets, staging prefix covering exactly the small
    /// slots.
    #[test]
    fn plan_partitions_and_aligns() {
        // One large (100 KiB), three small (1 KiB each), one empty.
        let sizes = [102_400, 1024, 0, 2048, 4096];
        let plan = CopyPlan::new(&sizes).unwrap();
        assert_eq!(plan.small_count, 3);
        // Small slots first, input order preserved: 1, 3, 4.
        let small: Vec<usize> = plan.slots[..plan.small_count]
            .iter()
            .map(|s| s.source)
            .collect();
        assert_eq!(small, vec![1, 3, 4]);
        let large: Vec<usize> = plan.slots[plan.small_count..]
            .iter()
            .map(|s| s.source)
            .collect();
        assert_eq!(large, vec![0]);
        // Offsets aligned, no overlap, empty source absent.
        assert_eq!(plan.slots[0].offset, 0);
        assert_eq!(plan.slots[1].offset, 1024);
        assert_eq!(plan.slots[2].offset, 3072);
        assert_eq!(plan.slots[3].offset, 7168);
        assert_eq!(plan.total_bytes, 7168 + 102_400);
        // The staging prefix stops after the last small slot.
        assert_eq!(plan.staged_bytes, 7168);
        assert!(plan.slots.iter().all(|s| s.offset % COPY_ALIGN == 0));
    }

    /// A single small source is not staged (it goes direct, like
    /// upstream's `stage_small = small_count > 1`).
    #[test]
    fn plan_single_small_goes_direct() {
        let plan = CopyPlan::new(&[102_400, 512]).unwrap();
        assert_eq!(plan.small_count, 1);
        assert_eq!(plan.staged_bytes, 512);
        assert_eq!(plan.total_bytes, 102_912);
        // Two small sources do stage (the prefix covers both; the
        // staging DMA length is the 256-aligned total).
        let plan = CopyPlan::new(&[512, 20_000]).unwrap();
        assert_eq!(plan.small_count, 2);
        assert_eq!(plan.staged_bytes, 20_736);
    }

    /// Empty batches and overflow are reported, never panicked.
    #[test]
    fn plan_rejects_empty_and_overflow() {
        assert_eq!(CopyPlan::new(&[]).unwrap().total_bytes, 0);
        assert_eq!(CopyPlan::new(&[0, 0]).unwrap().total_bytes, 0);
        assert_eq!(CopyPlan::new(&[0]).unwrap().slots.len(), 0);
        let overflow = CopyPlan::new(&[usize::MAX]).unwrap_err();
        assert!(overflow.to_string().contains("overflow"));
    }

    /// Byte-identity of the staging copy: the small prefix lands
    /// exactly at its slots' offsets (the execution half runs only on
    /// a device host; the staging memcpy logic is exercised through
    /// the plan above plus this host-side mirror).
    #[test]
    fn staging_prefix_mirror_matches_plan() {
        let sizes = [100_000, 16, 32, 64];
        let plan = CopyPlan::new(&sizes).unwrap();
        let mut staging = vec![0u8; plan.staged_bytes];
        for slot in &plan.slots[..plan.small_count] {
            staging[slot.offset..slot.offset + slot.nbytes]
                .copy_from_slice(&vec![7u8; slot.nbytes]);
        }
        // Every staged byte is covered exactly once.
        let covered: usize = plan.slots[..plan.small_count]
            .iter()
            .map(|s| s.nbytes)
            .sum();
        assert_eq!(staging.iter().filter(|&&b| b == 7).count(), covered);
    }
}
