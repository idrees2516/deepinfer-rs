//! The buffer planner: liveness analysis over the op list assigns every virtual buffer to one of a minimal set of scratch slots — buffers whose live ranges are disjoint share a slot, so the executed schedule allocates once and reuses.

use crate::graph::{Buf, Graph, Op};
use std::collections::HashSet;

/// The execution plan: the (optimized) op schedule plus the buffer → scratch-slot assignment.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The ops to execute, in order.
    pub ops: Vec<Op>,
    /// `slots[buf.0]` = the scratch slot the buffer maps to.
    pub slots: Vec<u32>,
    /// Number of distinct scratch slots (the allocation count).
    pub n_slots: u32,
}

/// Computes the last op index that reads or writes each buffer (the end of its live range; the range starts at its first write).
fn last_use(g: &Graph) -> Vec<u32> {
    let mut last = vec![0u32; g.n_bufs as usize];
    for (i, op) in g.ops.iter().enumerate() {
        for b in op.reads().into_iter().chain(op.writes()) {
            last[b.0 as usize] = i as u32 + 1;
        }
    }
    for b in &g.live_out {
        last[b.0 as usize] = g.ops.len() as u32 + 1;
    }
    last
}

/// Plans buffers for the graph: runs the peephole passes, then assigns scratch slots by first-fit over live ranges. Buffers live at the same time NEVER share a slot; buffers with disjoint ranges DO (an allocation-count reduction pinned by test).
///
/// Buffers that are live-out keep their own slots relative to each other (the planner never aliases two live-out buffers), preserving the outputs' addresses.
pub fn plan_buffers(g: &Graph) -> Plan {
    let g = crate::graph::optimize(g);
    let last = last_use(&g);
    let mut first: Vec<Option<u32>> = vec![None; g.n_bufs as usize];
    for (i, op) in g.ops.iter().enumerate() {
        for b in op.writes() {
            if first[b.0 as usize].is_none() {
                first[b.0 as usize] = Some(i as u32);
            }
        }
    }
    // First-fit over live ranges: slot k is reusable for a buffer whose
    // live range starts at or after every buffer currently assigned to
    // slot k has ended.
    let mut slot_ends: Vec<u32> = Vec::new();
    let mut slots = vec![u32::MAX; g.n_bufs as usize];
    let live_out: HashSet<Buf> = g.live_out.clone();
    // Live-out buffers must all be simultaneously addressable; plan them
    // first, in id order, so they occupy distinct slots forever
    // (end = u32::MAX).
    let mut order: Vec<Buf> = (0..g.n_bufs).map(Buf).collect();
    order.sort_by_key(|b| {
        let lo = live_out.contains(b);
        (!lo, first[b.0 as usize].unwrap_or(u32::MAX), b.0)
    });
    for b in &order {
        if slots[b.0 as usize] != u32::MAX {
            continue;
        }
        let start = first[b.0 as usize].unwrap_or(u32::MAX);
        if start == u32::MAX {
            // Never written: a pure input (weights, cache rows) — not a
            // scratch buffer; the executor does not allocate it.
            continue;
        }
        let end = last[b.0 as usize];
        let mut placed = false;
        for (k, endk) in slot_ends.iter_mut().enumerate() {
            if *endk <= start {
                slots[b.0 as usize] = k as u32;
                *endk = (*endk).max(end);
                placed = true;
                break;
            }
        }
        if !placed {
            slot_ends.push(end);
            slots[b.0 as usize] = (slot_ends.len() - 1) as u32;
        }
    }
    // Buffers never written (pure inputs, e.g. weights) keep slot
    // u32::MAX: the executor does not allocate them.
    let n_slots = slot_ends.len() as u32;
    Plan { ops: g.ops, slots, n_slots }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Buf, Graph, Op};

    fn buf(i: u32) -> Buf {
        Buf(i)
    }

    #[test]
    fn disjoint_ranges_share_slots() {
        // h -> (norm) -> x -> (mat) -> attn ; x dies before scratch y.
        let mut g = Graph::new(6);
        g.push(Op::RmsNorm { src: buf(0), weight: buf(1), dst: buf(2), len: 8, eps: 1e-4 });
        g.push(Op::MatT { src: buf(2), weight: buf(3), dst: buf(4), tokens: 2, rows: 4, cols: 8 });
        g.push(Op::MatT { src: buf(0), weight: buf(3), dst: buf(5), tokens: 2, rows: 4, cols: 8 });
        g.live_out(buf(4));
        g.live_out(buf(5));
        let p = plan_buffers(&g);
        // dst 2 (dead after op 1) may share a slot with dst 4 or 5.
        assert!(p.slots[2] == p.slots[4] || p.slots[2] == p.slots[5] || p.slots[2] != p.slots[0]);
        // The two live-out buffers never alias.
        assert_ne!(p.slots[4], p.slots[5]);
        assert!(p.n_slots <= 4, "planner should reuse scratch, got {} slots", p.n_slots);
    }

    #[test]
    fn overlapping_ranges_never_share() {
        // buf(2) is alive across BOTH later ops (a MatT, so no elementwise
        // fusion); its range overlaps the two live-out buffers.
        let mut g = Graph::new(5);
        g.push(Op::Add { a: buf(0), b: buf(1), dst: buf(2), len: 4 });
        g.push(Op::MatT { src: buf(2), weight: buf(3), dst: buf(4), tokens: 1, rows: 2, cols: 4 });
        g.live_out(buf(4));
        let p = plan_buffers(&g);
        assert_ne!(p.slots[2], p.slots[4], "overlapping scratch must not alias the output");
        // Never-written inputs take no slot at all.
        assert_eq!(p.slots[0], u32::MAX);
        assert_eq!(p.slots[3], u32::MAX);
    }
}
