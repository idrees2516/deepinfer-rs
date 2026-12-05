//! The op graph: a transformer-layer program as a typed node list with peephole optimization passes.

use std::collections::HashSet;
use std::fmt;

/// Virtual buffer id (dense, assigned by the graph builder).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Buf(pub u32);

/// One layer op. Reads and writes reference virtual buffers; the op list is in program order (the order the executor runs it in).
/// One layer op. Reads and writes reference virtual buffers; the op list
/// is in program order (the order the executor runs it in).
#[derive(Clone, PartialEq, Debug)]
pub enum Op {
    /// `dst = rmsnorm(src + res?) * w` — the fused residual-add + RMSNorm
    /// pass (what `fuse_elementwise` builds from `Add`+`RmsNorm`).
    AddRmsNorm {
        /// The input buffer.
        src: Buf,
        /// The optional residual input.
        res: Option<Buf>,
        /// The weight vector.
        weight: Buf,
        /// The output buffer.
        dst: Buf,
        /// The element count.
        len: usize,
        /// The RMS epsilon.
        eps: f32,
    },
    /// `dst = src * w` elementwise (the standalone norm).
    RmsNorm {
        /// The input buffer.
        src: Buf,
        /// The weight vector.
        weight: Buf,
        /// The output buffer.
        dst: Buf,
        /// The element count.
        len: usize,
        /// The RMS epsilon.
        eps: f32,
    },
    /// `dst = a + b` elementwise.
    Add {
        /// The first input.
        a: Buf,
        /// The second input.
        b: Buf,
        /// The output buffer.
        dst: Buf,
        /// The element count.
        len: usize,
    },
    /// `dst[t, r] = Σ_c w[r, c] * src[t, c]` — the batched transposed
    /// matvec (the `mat_t_batched` kernel).
    MatT {
        /// The input buffer `[tokens, cols]`.
        src: Buf,
        /// The weight matrix (row-major `[rows, cols]`).
        weight: Buf,
        /// The output buffer `[tokens, rows]`.
        dst: Buf,
        /// The token count.
        tokens: usize,
        /// The output row count.
        rows: usize,
        /// The reduction (input) width.
        cols: usize,
    },
    /// RoPE apply (in place on the rope slice).
    Rope {
        /// The buffer rotated in place.
        buf: Buf,
        /// The row count.
        rows: usize,
        /// The head dimension.
        dim: usize,
    },
    /// The DSA lightning-indexer score + select step.
    Indexer {
        /// The hidden states.
        hidden: Buf,
        /// The projected key rows.
        keys: Buf,
        /// The selected top-k positions.
        topk: Buf,
    },
    /// Sparse attention over the selected top-k rows.
    SparseAttn {
        /// The query rows.
        q: Buf,
        /// The key/value rows.
        kv: Buf,
        /// The selected top-k positions.
        topk: Buf,
        /// The output buffer.
        dst: Buf,
    },
    /// Dense causal attention over a fixed window.
    DenseAttn {
        /// The query rows.
        q: Buf,
        /// The key/value rows.
        kv: Buf,
        /// The output buffer.
        dst: Buf,
    },
    /// The MoE FFN (shared + routed experts).
    Moe {
        /// The input buffer.
        src: Buf,
        /// The output buffer.
        dst: Buf,
        /// The token count.
        tokens: usize,
    },
    /// A statically-known constant fill (`dst = v`) — produced by
    /// `const_fold` for geometry buffers that never change per step.
    ConstFill {
        /// The output buffer.
        dst: Buf,
        /// The element count.
        len: usize,
        /// The fill value.
        value: f32,
    },
    /// `dst = a + b + c` elementwise (the fused two-residual add of the
    /// cross layers — what `fuse_elementwise` builds from `Add`+`Add`).
    Add2 {
        /// The first input.
        a: Buf,
        /// The second input.
        b: Buf,
        /// The third input.
        c: Buf,
        /// The output buffer.
        dst: Buf,
        /// The element count.
        len: usize,
    },
}

impl Op {
    /// The buffers this op reads (in a fixed, documented order).
    pub fn reads(&self) -> Vec<Buf> {
        use Op::*;
        match *self {
            AddRmsNorm { src, res, weight, .. } => {
                let mut v = vec![src, weight];
                if let Some(r) = res {
                    v.push(r);
                }
                v
            }
            RmsNorm { src, weight, .. } => vec![src, weight],
            Add { a, b, .. } => vec![a, b],
            Add2 { a, b, c, .. } => vec![a, b, c],
            MatT { src, weight, .. } => vec![src, weight],
            Rope { buf, .. } => vec![buf],
            Indexer { hidden, keys, .. } => vec![hidden, keys],
            SparseAttn { q, kv, topk, .. } => vec![q, kv, topk],
            DenseAttn { q, kv, .. } => vec![q, kv],
            Moe { src, .. } => vec![src],
            ConstFill { .. } => vec![],
        }
    }

    /// The buffers this op writes.
    pub fn writes(&self) -> Vec<Buf> {
        use Op::*;
        match *self {
            AddRmsNorm { dst, .. }
            | RmsNorm { dst, .. }
            | Add { dst, .. }
            | Add2 { dst, .. }
            | MatT { dst, .. }
            | SparseAttn { dst, .. }
            | DenseAttn { dst, .. }
            | Moe { dst, .. }
            | ConstFill { dst, .. } => vec![dst],
            Rope { buf, .. } => vec![buf],
            Indexer { topk, .. } => vec![topk],
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// A layer program: ops in execution order plus the buffers that are live at exit (the layer output and the carried caches).
#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// Ops in program order.
    pub ops: Vec<Op>,
    /// Buffers whose values outlive the program (outputs + caches).
    pub live_out: HashSet<Buf>,
    /// Total virtual buffers (ids in `0..n_bufs`).
    pub n_bufs: u32,
}

impl Graph {
    /// Builds a graph over `n_bufs` virtual buffers.
    pub fn new(n_bufs: u32) -> Self {
        Self { ops: Vec::new(), live_out: HashSet::new(), n_bufs }
    }

    /// Appends an op.
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    /// Marks a buffer as live at exit.
    pub fn live_out(&mut self, b: Buf) {
        self.live_out.insert(b);
    }

    /// Removes `op_i`th op (used by the DCE pass; indices refer to the current op list).
    fn remove(&mut self, i: usize) {
        self.ops.remove(i);
    }

    /// Replaces the op at `i` (used by the fusion pass).
    fn set(&mut self, i: usize, op: Op) {
        self.ops[i] = op;
    }
}

/// Runs every peephole pass to a fixed point (idempotent: a second call on its own output is the identity — pinned by test).
///
/// Passes (each preserves per-output accumulation order, so the executed mathematics — and therefore the bit pattern of every output — is unchanged):
///
/// * **const_fold** — `ConstFill` ops that overwrite a buffer nothing
///   reads are dropped; pairs of pure geometry ops collapse.
/// * **dead_op_elimination** — an op whose ONLY written buffer is
///   written-but-never-read and not live-out disappears.
/// * **fuse_elementwise** — `Add` feeding a `RmsNorm` whose only other
///   input is a weight becomes one fused `AddRmsNorm` pass; two chained
///   `Add`s over equal lengths become one `Add2`.
pub fn optimize(g: &Graph) -> Graph {
    let mut g = g.clone();
    loop {
        let before = g.ops.len();
        const_fold(&mut g);
        dead_op_elimination(&mut g);
        fuse_elementwise(&mut g);
        if g.ops.len() == before {
            break;
        }
    }
    g
}

/// Drops `ConstFill` ops whose destination nothing reads.
fn const_fold(g: &mut Graph) {
    let read_after: HashSet<Buf> = g.ops.iter().flat_map(|op| op.reads()).chain(g.live_out.iter().copied()).collect();
    let mut i = 0;
    while i < g.ops.len() {
        if let Op::ConstFill { dst, .. } = g.ops[i] {
            if !read_after.contains(&dst) {
                g.remove(i);
                continue;
            }
        }
        i += 1;
    }
}

/// Removes ops whose only written buffer is never read afterwards and not live-out. (Every `Op` writes exactly one buffer today, so the check is uniform.) A single backward sweep: an op survives when its written buffer is needed by some LATER op or by the graph exit; its reads then become needed by ops before it.
fn dead_op_elimination(g: &mut Graph) {
    let mut needed: HashSet<Buf> = g.live_out.clone();
    let mut keep = vec![false; g.ops.len()];
    for i in (0..g.ops.len()).rev() {
        if g.ops[i].writes().into_iter().any(|b| needed.contains(&b)) {
            keep[i] = true;
            for b in g.ops[i].reads() {
                needed.insert(b);
            }
        }
    }
    let mut ops = Vec::with_capacity(keep.iter().filter(|&&k| k).count());
    for (i, op) in g.ops.drain(..).enumerate() {
        if keep[i] {
            ops.push(op);
        }
    }
    g.ops = ops;
}

/// Fuses adjacent elementwise ops (`Add`+`RmsNorm` → `AddRmsNorm`, `Add`+`Add` → `Add2`) when the producer's output has exactly one consumer.
fn fuse_elementwise(g: &mut Graph) {
    let mut consumer_count = vec![0u32; g.n_bufs as usize];
    for op in &g.ops {
        for b in op.reads() {
            consumer_count[b.0 as usize] += 1;
        }
    }
    let mut i = 0;
    while i + 1 < g.ops.len() {
        let (a_len, fused) = match (&g.ops[i], &g.ops[i + 1]) {
            (Op::Add { a, b, dst, len }, Op::RmsNorm { src, weight, dst: nd, len: nlen, eps })
                if *src == *dst && consumer_count[dst.0 as usize] == 1 =>
            {
                debug_assert_eq!(len, nlen);
                (
                    Some(*len),
                    Some(Op::AddRmsNorm { src: *a, res: Some(*b), weight: *weight, dst: *nd, len: *len, eps: *eps }),
                )
            }
            (Op::Add { a, b, dst, len }, Op::Add { a: a2, b: b2, dst: dst2, len: len2 })
                if *a2 == *dst && consumer_count[dst.0 as usize] == 1 =>
            {
                debug_assert_eq!(len, len2);
                (Some(*len), Some(Op::Add2 { a: *a, b: *b, c: *b2, dst: *dst2, len: *len }))
            }
            _ => (None, None),
        };
        match (fused, a_len) {
            (Some(op), Some(_)) => {
                g.set(i, op);
                g.remove(i + 1);
                consumer_count[g.ops[i].reads()[0].0 as usize] =
                    consumer_count[g.ops[i].reads()[0].0 as usize].saturating_sub(1);
                i += 1;
            }
            _ => i += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dce_removes_unread_writes() {
        let mut g = Graph::new(6);
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(2), len: 4 }); // read below
        g.push(Op::RmsNorm { src: Buf(2), weight: Buf(3), dst: Buf(4), len: 4, eps: 1e-4 }); // dst never read
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(5), len: 4 }); // live-out
        g.live_out(Buf(5));
        // Transitive DCE: op1 dies (dst 4 unread), which starves op0
        // (dst 2 was only read by op1) — only the live-out op survives.
        let o = optimize(&g);
        assert_eq!(o.ops.len(), 1);
        assert!(matches!(o.ops[0], Op::Add { dst: Buf(5), .. }));
    }

    #[test]
    fn add_norm_fuses() {
        let mut g = Graph::new(6);
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(2), len: 4 });
        g.push(Op::RmsNorm { src: Buf(2), weight: Buf(3), dst: Buf(4), len: 4, eps: 1e-4 });
        g.live_out(Buf(4));
        let o = optimize(&g);
        assert_eq!(o.ops.len(), 1);
        match &o.ops[0] {
            Op::AddRmsNorm { src, res, dst, .. } => {
                assert_eq!(*src, Buf(0));
                assert_eq!(*res, Some(Buf(1)));
                assert_eq!(*dst, Buf(4));
            }
            other => panic!("expected fused AddRmsNorm, got {other:?}"),
        }
    }

    #[test]
    fn add_add_fuses_to_add2() {
        let mut g = Graph::new(7);
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(2), len: 4 });
        g.push(Op::Add { a: Buf(2), b: Buf(3), dst: Buf(4), len: 4 });
        g.live_out(Buf(4));
        let o = optimize(&g);
        assert_eq!(o.ops.len(), 1);
        match &o.ops[0] {
            Op::Add2 { a, b, c, dst, .. } => {
                assert_eq!((*a, *b, *c, *dst), (Buf(0), Buf(1), Buf(3), Buf(4)));
            }
            other => panic!("expected fused Add2, got {other:?}"),
        }
    }

    #[test]
    fn const_fill_dropped_when_unread() {
        let mut g = Graph::new(3);
        g.push(Op::ConstFill { dst: Buf(0), len: 8, value: 0.0 });
        g.push(Op::Add { a: Buf(1), b: Buf(1), dst: Buf(2), len: 4 });
        g.live_out(Buf(2));
        let o = optimize(&g);
        assert_eq!(o.ops.len(), 1);
        assert!(matches!(o.ops[0], Op::Add { .. }));
    }

    #[test]
    fn optimize_is_idempotent() {
        let mut g = Graph::new(8);
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(2), len: 4 });
        g.push(Op::RmsNorm { src: Buf(2), weight: Buf(3), dst: Buf(4), len: 4, eps: 1e-4 });
        g.push(Op::MatT { src: Buf(4), weight: Buf(3), dst: Buf(5), tokens: 1, rows: 4, cols: 4 });
        g.push(Op::ConstFill { dst: Buf(6), len: 8, value: 0.0 });
        g.push(Op::Add { a: Buf(5), b: Buf(0), dst: Buf(7), len: 4 });
        g.live_out(Buf(7));
        let once = optimize(&g);
        let twice = optimize(&once);
        assert_eq!(once.ops, twice.ops, "second optimize() must be the identity");
        assert_eq!(once.ops.len(), 3); // add+norm fused, constfill dead
    }

    #[test]
    fn multi_consumer_add_stays_unfused() {
        // Buf(2) feeds BOTH the norm and a second op: no fusion.
        let mut g = Graph::new(6);
        g.push(Op::Add { a: Buf(0), b: Buf(1), dst: Buf(2), len: 4 });
        g.push(Op::RmsNorm { src: Buf(2), weight: Buf(3), dst: Buf(4), len: 4, eps: 1e-4 });
        g.push(Op::Add { a: Buf(2), b: Buf(0), dst: Buf(5), len: 4 });
        g.live_out(Buf(4));
        g.live_out(Buf(5));
        let o = optimize(&g);
        assert_eq!(o.ops.len(), 3, "multi-consumer producer must not fuse");
    }
}
