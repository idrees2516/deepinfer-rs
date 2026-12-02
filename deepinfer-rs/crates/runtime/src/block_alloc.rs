//! The free-block allocator policy behind the paged KV pools.
//!
//! Upstream commit `7008148` (`csrc/engine/block_allocator.{hpp,cpp}`)
//! splits the block manager into a pure allocation policy beside the
//! ref-counted manager: a plain free-list (default) or a buddy allocator
//! that keeps block tables physically contiguous (chunked prefill and
//! preemption-recompute friendly). This module ports both policies
//! behind one interface for [`crate::serve::PagedState`]; the selection
//! knob is `DEEPINFER_KV_BLOCK_ALLOCATOR` (`freelist` | `buddy`).
//!
//! Divergence from upstream (documented): the upstream free-list is an
//! intrusive singly-linked FIFO that reserves block 0 as the null
//! sentinel and reuses freed blocks oldest-first. Our historical Rust
//! engine hands out pages `0, 1, 2, ...` from a `Vec`-backed stack and
//! reuses freed pages most-recently-freed-first, and the deterministic
//! modeled-trace CI lane pins that exact order. The default `Freelist`
//! policy therefore reproduces the historical Rust behavior
//! byte-for-byte (page 0 stays allocatable; emptiness is tracked by the
//! container, not a sentinel). The `Buddy` policy is ported faithfully:
//! block 0 stays reserved (the buddy merge guard needs an out-of-band
//! block), free lists are intrusive circular doubly-linked lists per
//! power-of-two order, and allocation prefers physical contiguity.

use deepinfer_core::{ensure, env::KvBlockAllocator, Result};

/// The allocation policy for the paged KV pools.
#[derive(Debug)]
pub(crate) enum BlockAllocator {
    /// The historical engine free-list: a `Vec`-backed stack granting
    /// pages `0, 1, 2, ...` then reusing freed pages
    /// most-recently-freed-first (behavior-identical default).
    Freelist {
        /// Free pages; the top of the stack is granted first.
        free: Vec<u32>,
    },
    /// Upstream's power-of-two buddy allocator over `[1, n)` (block 0
    /// reserved as the merge guard).
    Buddy(BuddyAllocator),
}

impl BlockAllocator {
    /// Builds the policy `policy` over `n` pages.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] under the buddy policy when `n <= 1`
    /// (upstream: "GPU blocks are too few") or when the order
    /// bookkeeping would not fit (upstream's `int` overflow guard,
    /// lifted to a practical bound).
    pub(crate) fn new(policy: KvBlockAllocator, n: usize) -> Result<Self> {
        match policy {
            KvBlockAllocator::Freelist => Ok(BlockAllocator::Freelist {
                free: (0..n as u32).rev().collect(),
            }),
            KvBlockAllocator::Buddy => Ok(BlockAllocator::Buddy(BuddyAllocator::new(n)?)),
        }
    }

    /// Grants one page, or `None` when the policy holds no free page.
    pub(crate) fn allocate_single(&mut self) -> Option<u32> {
        match self {
            BlockAllocator::Freelist { free } => free.pop(),
            BlockAllocator::Buddy(b) => b.allocate_batch_single(),
        }
    }

    /// Grants one page, preferring `last + 1` when it is free so page
    /// tables stay physically contiguous (the append path). With no
    /// predecessor (`last == 0`) or a busy successor this falls back to
    /// the policy's own choice.
    pub(crate) fn allocate_next(&mut self, last: u32) -> Option<u32> {
        match self {
            BlockAllocator::Freelist { free } => free.pop(),
            BlockAllocator::Buddy(b) => b.allocate_next(last),
        }
    }

    /// Returns page `p` to the policy (the manager has already dropped
    /// its last lease).
    pub(crate) fn free_single(&mut self, p: u32) {
        match self {
            BlockAllocator::Freelist { free } => free.push(p),
            BlockAllocator::Buddy(b) => b.free_single(p),
        }
    }

    /// Frees an ascending run in one call (upstream's batch fast path:
    /// the buddy policy decomposes the run into maximal power-of-two
    /// chunks and merges buddies as it goes). The default free-list
    /// appends the run in order, so the LIFO stack replays the run
    /// reversed — exactly what successive single frees produce.
    pub(crate) fn free_batch(&mut self, run: &[u32]) {
        match self {
            BlockAllocator::Freelist { free } => {
                for &p in run {
                    free.push(p);
                }
            }
            BlockAllocator::Buddy(b) => b.free_batch(run),
        }
    }
}

/// Upstream `BlockManager::free_blocks_nolock` (commit `7008148`): drop
/// one sequence's page leases from the table tail, freeing each maximal
/// suffix of pages whose final lease just dropped through one batch
/// allocator call (the buddy run fast path); a still-shared page splits
/// the run and is skipped (its remaining leases stay held by the radix
/// tree or other sequences). The refcounts are decremented as the walk
/// proceeds, exactly like the upstream loop.
///
/// This batched walk changes the free-list insertion order (tail groups
/// first), so the byte-identical freelist default keeps the historical
/// per-page ascending release instead; only the buddy policy routes
/// its sequence detaches through here.
pub(crate) fn free_refcounted(pages: &[u32], refs: &mut [u32], alloc: &mut BlockAllocator) {
    let mut end = pages.len();
    while end > 0 {
        let mut start = end;
        while start > 0 {
            let r = &mut refs[pages[start - 1] as usize];
            if *r > 0 {
                *r -= 1;
            }
            if *r != 0 {
                break;
            }
            start -= 1;
        }
        if start < end {
            alloc.free_batch(&pages[start..end]);
        }
        // Skip the still-shared page already decremented above.
        end = start.saturating_sub(1);
    }
}

/// The trailing-zero count of `x` (`x > 0`).
fn ctz(x: u32) -> u32 {
    x.trailing_zeros()
}

/// The floor of `log2(x)` (`x > 0`).
fn ilog2(x: u32) -> u32 {
    31 - x.leading_zeros()
}

/// Upstream's buddy allocator: `blocks[0..n]` are the page nodes and
/// `blocks[n..n + num_orders]` are the circular heads of the per-order
/// free lists. `order == -1` marks an allocated (or reserved) node.
#[derive(Debug)]
pub(crate) struct BuddyAllocator {
    /// Total pages `[0, n)`; page 0 is reserved and never granted.
    num_blocks: u32,
    /// The number of orders tracked (upstream: `bit_width(n - 1)`).
    num_orders: u32,
    /// Page nodes plus the per-order list heads.
    blocks: Vec<BuddyNode>,
}

/// One buddy node: intrusive circular doubly-linked list membership and
/// the order of the free block it heads (`-1` = allocated / not a free
/// block head).
#[derive(Debug, Clone, Copy)]
struct BuddyNode {
    next: u32,
    prev: u32,
    order: i32,
}

impl BuddyNode {
    /// An allocated node (no list membership).
    const fn allocated() -> BuddyNode {
        BuddyNode {
            next: 0,
            prev: 0,
            order: -1,
        }
    }
}

impl BuddyAllocator {
    /// Builds the buddy policy over `n` pages with `[1, n)` free.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `n <= 1` or the order
    /// bookkeeping would not fit.
    fn new(n: usize) -> Result<Self> {
        ensure!(
            n > 1,
            InvalidArgument,
            "paged cache needs more than 1 page for the buddy allocator"
        );
        ensure!(
            n <= (u32::MAX >> 1) as usize,
            InvalidArgument,
            "paged cache page count overflows the buddy allocator"
        );
        let n = n as u32;
        let num_orders = 32 - (n - 1).leading_zeros(); // bit_width(n-1)
        let mut blocks = vec![BuddyNode::allocated(); (n + num_orders) as usize];
        for order in 0..num_orders {
            let head = n + order;
            blocks[head as usize] = BuddyNode {
                next: head,
                prev: head,
                order: -1, // heads are not free block heads
            };
        }
        let mut b = BuddyAllocator {
            num_blocks: n,
            num_orders,
            blocks,
        };
        b.insert_range(1, n);
        Ok(b)
    }

    /// The head of the largest free block, or `None` when exhausted.
    fn largest_free_block(&self) -> Option<u32> {
        (0..self.num_orders).rev().find_map(|order| {
            let head = self.num_blocks + order;
            let h = &self.blocks[head as usize];
            (h.next != head).then_some(h.next)
        })
    }

    /// The canonical free partition: one `(start, order)` per free
    /// block, collected per order in list order (test oracle for the
    /// merge invariants).
    #[cfg(test)]
    fn free_partition(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for order in 0..self.num_orders {
            let head = self.num_blocks + order;
            let mut i = self.blocks[head as usize].next;
            while i != head {
                out.push((i, order));
                i = self.blocks[i as usize].next;
            }
        }
        out
    }

    /// Links `i` into the tail of its order's free list.
    fn list_add(&mut self, i: u32, order: u32) {
        debug_assert!(order < self.num_orders);
        let head = self.num_blocks + order;
        let prev = self.blocks[head as usize].prev;
        {
            let node = &mut self.blocks[i as usize];
            debug_assert!(node.order == -1 && node.next == 0 && node.prev == 0);
            node.order = order as i32;
            node.prev = prev;
            node.next = head;
        }
        self.blocks[prev as usize].next = i;
        self.blocks[head as usize].prev = i;
    }

    /// Unlinks `i` from its free list and marks it allocated.
    fn list_del(&mut self, i: u32) {
        let (next, prev) = {
            let node = &self.blocks[i as usize];
            debug_assert!(node.order >= 0);
            (node.next, node.prev)
        };
        self.blocks[next as usize].prev = prev;
        self.blocks[prev as usize].next = next;
        let node = &mut self.blocks[i as usize];
        node.next = 0;
        node.prev = 0;
        node.order = -1;
    }

    /// Decomposes `[start, end)` into ctz-aligned power-of-two chunks
    /// and links each without buddy merging (the constructor and
    /// split-remainder path).
    fn insert_range(&mut self, mut start: u32, end: u32) {
        while start < end {
            let order = ctz(start).min(ilog2(end - start));
            self.list_add(start, order);
            start += 1 << order;
        }
    }

    /// Grants `count` pages from the free block headed at `start`,
    /// relinking the remainder `[start + count, start + 2^order)`.
    fn take_prefix(&mut self, start: u32, count: u32) {
        let order = self.blocks[start as usize].order as u32;
        debug_assert!(count > 0 && count <= (1 << order));
        let end = start + (1 << order);
        self.list_del(start);
        if count < 1 << order {
            self.insert_range(start + count, end);
        }
    }

    /// Grants one page: prefer the largest free block's head.
    fn allocate_batch_single(&mut self) -> Option<u32> {
        let start = self.largest_free_block()?;
        self.take_prefix(start, 1);
        Some(start)
    }

    /// Upstream `allocate_next`: grant `last + 1` when it heads a free
    /// block (keeping tables contiguous), else the largest free block.
    fn allocate_next(&mut self, last: u32) -> Option<u32> {
        let start = if last > 0
            && last + 1 < self.num_blocks
            && self.blocks[(last + 1) as usize].order >= 0
        {
            last + 1
        } else {
            self.largest_free_block()?
        };
        self.take_prefix(start, 1);
        Some(start)
    }

    /// Frees one page with buddy merging (canonical: the free-block
    /// partition depends only on the free page set, not the free
    /// order).
    fn free_single(&mut self, p: u32) {
        self.free_batch(std::slice::from_ref(&p));
    }

    /// Frees an ascending run: each maximal power-of-two chunk is
    /// merged along the buddy chain before linking (upstream
    /// `free_batch`'s ascending-run fast path).
    fn free_batch(&mut self, run: &[u32]) {
        for chunk in AscendingRuns::new(run) {
            self.free_merged(chunk.0, chunk.1);
        }
    }

    /// Frees `[start, start + 2^order)` as one order-sized block,
    /// merging up the buddy chain while the buddy is a free block of
    /// the same order.
    fn free_merged(&mut self, mut start: u32, mut order: u32) {
        while order < self.num_orders {
            let buddy = start ^ (1 << order);
            if buddy == 0
                || buddy >= self.num_blocks
                || self.blocks[buddy as usize].order as u32 != order
            {
                break;
            }
            self.list_del(buddy);
            start = start.min(buddy);
            order += 1;
        }
        self.list_add(start, order);
    }
}

/// Iterator over the maximal power-of-two chunks of ascending runs —
/// upstream `free_batch`'s run decomposition (`order =
/// min(ctz(start), ilog2(end - start))`, repeating inside a run until
/// it is covered), yielding `(start, order)`. Non-consecutive entries
/// (the manager never produces them) decompose as singleton runs,
/// mirroring upstream's window scan.
struct AscendingRuns<'a> {
    run: &'a [u32],
    pos: usize,
    /// The run being decomposed: `[start, end)`.
    start: u32,
    end: u32,
}

impl<'a> AscendingRuns<'a> {
    /// Decomposes `run`.
    fn new(run: &'a [u32]) -> AscendingRuns<'a> {
        AscendingRuns {
            run,
            pos: 0,
            start: 1,
            end: 0, // empty: the first `next` scans a fresh run
        }
    }

    /// Scans out the next consecutive window starting at `self.pos`.
    fn scan_run(&mut self) {
        let start = self.run[self.pos];
        let mut end = self.pos + 1;
        while end < self.run.len() && self.run[end] == self.run[end - 1] + 1 {
            end += 1;
        }
        self.start = start;
        self.end = self.run[end - 1] + 1;
        self.pos = end;
    }
}

impl Iterator for AscendingRuns<'_> {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<(u32, u32)> {
        if self.start >= self.end {
            if self.pos >= self.run.len() {
                return None;
            }
            self.scan_run();
        }
        let order = ctz(self.start).min(ilog2(self.end - self.start));
        let item = (self.start, order);
        self.start += 1 << order;
        Some(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Freelist byte-identity: the policy must reproduce the historical
    /// `Vec` stack exactly (ascending initial grants, LIFO reuse).
    #[test]
    fn freelist_matches_historical_vec() {
        let mut policy = BlockAllocator::new(KvBlockAllocator::Freelist, 8).unwrap();
        let mut hist: Vec<u32> = (0..8u32).rev().collect();
        // Initial drain: ascending grants until empty.
        for want in 0..8u32 {
            assert_eq!(policy.allocate_single(), Some(want));
            assert_eq!(hist.pop(), Some(want));
        }
        assert!(policy.allocate_single().is_none());
        assert!(hist.pop().is_none());
        // Free / re-grant cycles stay identical (LIFO reuse).
        for round in 0..3 {
            for p in [1u32, 3, 7, 5] {
                policy.free_single(p);
                hist.push(p);
            }
            let got: Vec<u32> = (0..4).map(|_| policy.allocate_single().unwrap()).collect();
            let want: Vec<u32> = (0..4).map(|_| hist.pop().unwrap()).collect();
            assert_eq!(got, want, "round {round}");
            assert!(policy.allocate_single().is_none());
        }
    }

    /// Freelist `free_batch` of an ascending run appends in reverse —
    /// exactly what successive single frees produce.
    #[test]
    fn freelist_free_batch_matches_singles() {
        let mut a = BlockAllocator::new(KvBlockAllocator::Freelist, 16).unwrap();
        let mut b = BlockAllocator::new(KvBlockAllocator::Freelist, 16).unwrap();
        for _ in 0..10 {
            a.allocate_single().unwrap();
            b.allocate_single().unwrap();
        }
        a.free_batch(&[2, 3, 4, 9]);
        for &p in &[2u32, 3, 4, 9] {
            b.free_single(p);
        }
        for _ in 0..10 {
            assert_eq!(a.allocate_single(), b.allocate_single());
        }
    }

    /// `allocate_next` ignores the predecessor under the freelist
    /// policy (the historical stack has no contiguity preference).
    #[test]
    fn freelist_allocate_next_is_pop() {
        let mut policy = BlockAllocator::new(KvBlockAllocator::Freelist, 4).unwrap();
        assert_eq!(policy.allocate_next(0), Some(0));
        assert_eq!(policy.allocate_next(0), Some(1));
        assert_eq!(policy.allocate_next(1), Some(2));
        assert_eq!(policy.allocate_next(2), Some(3));
        assert!(policy.allocate_next(3).is_none());
    }

    /// Buddy: page 0 is reserved and exactly `n - 1` pages come out;
    /// freeing everything restores the constructor's canonical
    /// partition.
    #[test]
    fn buddy_reserves_block_zero_and_remerges() {
        let mut b = BuddyAllocator::new(9).unwrap();
        let ctor_partition = b.free_partition();
        let mut granted = Vec::new();
        while let Some(p) = b.allocate_batch_single() {
            granted.push(p);
        }
        assert!(!granted.contains(&0));
        assert_eq!(granted.len(), 8);
        assert!(b.largest_free_block().is_none());
        for g in &granted {
            b.free_single(*g);
        }
        // The canonical partition of [1, 9) is exactly the
        // constructor's decomposition.
        assert_eq!(b.free_partition(), ctor_partition);
    }

    /// Buddy freeing an ascending run keeps the run grantable as one
    /// physically-contiguous region (largest block preferred, then
    /// `allocate_next` extends it).
    #[test]
    fn buddy_batch_prefers_contiguity() {
        let mut b = BuddyAllocator::new(17).unwrap();
        let mut all = Vec::new();
        while let Some(p) = b.allocate_batch_single() {
            all.push(p);
        }
        assert_eq!(all.len(), 16);
        b.free_batch(&[4, 5, 6, 7, 8, 9, 10, 11]);
        // The largest free block is [4, 12) (order 3): grants from it
        // stay contiguous across `allocate_next`.
        let a = b.allocate_batch_single().unwrap();
        let c = b.allocate_next(a).unwrap();
        let d = b.allocate_next(c).unwrap();
        assert_eq!((a, c, d), (4, 5, 6));
    }

    /// Buddy `allocate_next` builds a long physically-contiguous page
    /// table from fresh space.
    #[test]
    fn buddy_allocate_next_extends_runs() {
        let mut b = BuddyAllocator::new(33).unwrap();
        let first = b.allocate_batch_single().unwrap();
        let mut last = first;
        let mut run = vec![first];
        for _ in 0..7 {
            last = b.allocate_next(last).unwrap();
            run.push(last);
        }
        assert_eq!(run, (first..first + 8).collect::<Vec<u32>>());
    }

    /// Buddy merging is canonical: per-page frees reach the same free
    /// partition as one batch free of the same page set (the invariant
    /// our per-page release path relies on).
    #[test]
    fn buddy_per_page_frees_converge_to_batch_free() {
        let mut a = BuddyAllocator::new(32).unwrap();
        let mut b = BuddyAllocator::new(32).unwrap();
        let drain = |x: &mut BuddyAllocator| -> Vec<u32> {
            let mut v = Vec::new();
            while let Some(p) = x.allocate_batch_single() {
                v.push(p);
            }
            v
        };
        drain(&mut a);
        drain(&mut b);
        let set: Vec<u32> = vec![3, 4, 5, 6, 7, 9, 10, 12, 20, 21, 22, 23];
        for &p in &set {
            a.free_single(p);
        }
        b.free_batch(&set);
        assert_eq!(a.free_partition(), b.free_partition());
        assert_eq!(drain(&mut a), drain(&mut b));
    }

    /// Buddy rejects degenerate sizes the way upstream does.
    #[test]
    fn buddy_rejects_degenerate_geometry() {
        assert!(BuddyAllocator::new(0).is_err());
        assert!(BuddyAllocator::new(1).is_err());
        assert!(BuddyAllocator::new(2).is_ok());
    }

    /// The run decomposition matches upstream's `min(ctz(start),
    /// ilog2(end - start))` chunking.
    #[test]
    fn ascending_runs_decompose_like_upstream() {
        let run = [4u32, 5, 6, 7, 8, 9];
        let chunks: Vec<(u32, u32)> = AscendingRuns::new(&run).collect();
        assert_eq!(chunks, vec![(4, 2), (8, 1)]);
        // [12, 14) is one ctz-aligned order-1 chunk.
        let chunks: Vec<(u32, u32)> = AscendingRuns::new(&[12u32, 13]).collect();
        assert_eq!(chunks, vec![(12, 1)]);
        let chunks: Vec<(u32, u32)> = AscendingRuns::new(&[13u32, 14, 15]).collect();
        assert_eq!(chunks, vec![(13, 0), (14, 1)]);
        // Non-consecutive input decomposes as singletons (upstream's
        // window scan stops at every gap).
        let chunks: Vec<(u32, u32)> = AscendingRuns::new(&[8u32, 4]).collect();
        assert_eq!(chunks, vec![(8, 0), (4, 0)]);
    }

    /// The policy adapter: buddy mode is observable through
    /// [`BlockAllocator`], including exhaustion.
    #[test]
    fn block_allocator_adapter_buddy_lifecycle() {
        let mut p = BlockAllocator::new(KvBlockAllocator::Buddy, 5).unwrap();
        let mut granted = Vec::new();
        while let Some(x) = p.allocate_single() {
            granted.push(x);
        }
        assert_eq!(granted.len(), 4);
        assert!(p.allocate_single().is_none());
        for g in granted {
            p.free_single(g);
        }
        // n = 5: the largest free block is [2, 4), so the first fresh
        // grant is page 2.
        assert_eq!(p.allocate_single(), Some(2));
    }

    /// Upstream's refcount tail walk: a plain ascending table with
    /// single leases frees as one tail group (one batch call), and a
    /// shared page splits the walk while keeping its remaining lease.
    #[test]
    fn free_refcounted_tail_groups_and_shared_splits() {
        // Buddy over 16 pages; grant [1, 9) as one table.
        let mut alloc = BlockAllocator::new(KvBlockAllocator::Buddy, 16).unwrap();
        let mut table = Vec::new();
        while let Some(p) = alloc.allocate_single() {
            table.push(p);
        }
        let taken = table.len();
        assert_eq!(taken, 15);
        let mut refs = vec![0u32; 16];
        for &p in &table {
            refs[p as usize] = 1;
        }
        // Page 5 is also leased by the radix tree (refcount 2).
        refs[5] = 2;
        let table: Vec<u32> = (1..9u32).collect();
        free_refcounted(&table, &mut refs, &mut alloc);
        // Everything except the still-leased page 5 returns.
        assert_eq!(refs[5], 1);
        for &p in &table {
            if p != 5 {
                assert_eq!(refs[p as usize], 0, "page {p}");
            }
        }
        // All freed pages are grantable again; page 5 must not come
        // back until its last lease drops. (The table covered pages
        // [1, 9): seven pages return; pages beyond it stay held by
        // their owners.)
        let mut regranted = Vec::new();
        while let Some(p) = alloc.allocate_single() {
            assert_ne!(p, 5);
            regranted.push(p);
        }
        assert_eq!(regranted.len(), 7);
        // Dropping the final lease on a lone held page frees it back
        // through the walk as well (fresh buddy, single-page table).
        let mut alloc2 = BlockAllocator::new(KvBlockAllocator::Buddy, 16).unwrap();
        let held = {
            let mut v = Vec::new();
            while let Some(p) = alloc2.allocate_single() {
                v.push(p);
            }
            v
        };
        let mut refs2 = vec![0u32; 16];
        for &p in &held {
            refs2[p as usize] = 1;
        }
        let pick = *held.last().unwrap();
        free_refcounted(&[pick], &mut refs2, &mut alloc2);
        assert_eq!(refs2[pick as usize], 0);
        assert_eq!(alloc2.allocate_single(), Some(pick));
    }

    /// The freelist tail walk frees exactly the same page set as
    /// per-page releases (the default policy keeps the historical
    /// ascending per-page order for byte-identical traces; this pins
    /// the walk's set semantics, shared pages included).
    #[test]
    fn free_refcounted_freelist_frees_the_same_set() {
        let mut a = BlockAllocator::new(KvBlockAllocator::Freelist, 16).unwrap();
        let mut b = BlockAllocator::new(KvBlockAllocator::Freelist, 16).unwrap();
        let drain = |x: &mut BlockAllocator| -> Vec<u32> {
            let mut v = Vec::new();
            while let Some(p) = x.allocate_single() {
                v.push(p);
            }
            v
        };
        let table = drain(&mut a);
        let _ = drain(&mut b);
        let mut ra = vec![0u32; 16];
        let mut rb = vec![0u32; 16];
        for &p in &table {
            ra[p as usize] = 1;
            rb[p as usize] = 1;
        }
        // Shared middle page 7 (two leases).
        ra[7] = 2;
        rb[7] = 2;
        free_refcounted(&table, &mut ra, &mut a);
        for &p in &table {
            rb[p as usize] -= 1;
            if p != 7 {
                b.free_single(p);
            }
        }
        assert_eq!(ra, rb);
        // Same grantable set (order aside).
        let mut ga = Vec::new();
        while let Some(p) = a.allocate_single() {
            ga.push(p);
        }
        let mut gb = Vec::new();
        while let Some(p) = b.allocate_single() {
            gb.push(p);
        }
        ga.sort_unstable();
        gb.sort_unstable();
        assert_eq!(ga, gb);
        assert_eq!(ga.len(), 15);
    }
}
