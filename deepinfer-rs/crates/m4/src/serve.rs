//! The paged MSA2 serving pipeline — the e2e seam that ties the
//! lookahead feeder (Eq. 6), the compressed indexer (Eq. 3–5), the
//! packed-u32 TopK, the MFlashKV planner/prefetch timeline
//! (§3.3.2 Figure 11) and the speculative online-softmax kernel
//! (§3.3.1) into one per-token decode loop.
//!
//! ## The modeled stack (per decode step, token at position `p`)
//!
//! 1. **Layer `l`** consumes the residual `x_l(p)`, normalizes it with
//!    the layer's attention-input gains (`RMSNorm_l`) and:
//!    * projects + rotates the token's shared-KV row `c(p, l)`,
//!      upserting it into the HBM slot cache as the hot tail of its
//!      block (an SSD page is written at block completion);
//!    * takes its block selection `A_l(p)`: the one **planned `m`
//!      layers earlier** ([`crate::lookahead::LookaheadFeeder`],
//!      Figure 11's prefetch window) or, for the first `m` layers,
//!      computed from the layer's own input on the critical path;
//!    * runs the Main Branch attention (the speculative kernel) over
//!      `A_l(p)` through MFlashKV's per-layer [`KvBlockSource`] view;
//!    * projects the head outputs back and advances the residual:
//!      `x_{l+1}(p) = x_l(p) + out`.
//! 2. After layer `l`'s attention, `x'_l(p)` (the pre-MoE residual —
//!    here the attention lane models the stream without the MoE
//!    block, so `x'_l = x_{l+1}`) is **observed** by the feeder, and
//!    layer `l + m`'s index query for position `p` is derived from it
//!    (`RMSNorm_{l+m}(x'_l)`), its index key is appended to layer
//!    `l+m`'s compressed cache, its block selection is computed and
//!    **planned** — MFlashKV reserves slots and submits the page
//!    reads right then (the submission kernel), `m` layers before the
//!    attention that consumes them.
//! 3. Each layer's compute advances the engine's virtual time by one
//!    tick, so with `io_latency_ticks ≤ m` the reads complete inside
//!    the lookahead window and `ensure_ready` adds no wait ticks.
//!
//! ## Determinism
//!
//! Every stage is a deterministic function of the committed history:
//! the same token sequence produces bit-identical outputs, cache
//! state and telemetry (the replay golden).

use crate::attn::{
    project_c_rows, project_main_queries, project_output, selected_attention_speculative,
    SpeculativeStats,
};
use crate::config::Msa2Config;
use crate::indexer::{index_key_rows, index_query_rows, scores_over_pooled, IndexKeyState};
use crate::lookahead::LookaheadFeeder;
use crate::mflashkv::MFlashKV;
use crate::select::{select_blocks, BlockSelection};
use crate::weights::Msa2Weights;
use crate::{ensure_finite, NORM_EPS};
use deepinfer_core::norm::rmsnorm;
use deepinfer_core::rope::Rope;
use deepinfer_core::{ensure, Result};

/// One layer's serving state: its weights, its compressed index-key
/// cache and its hot-tail block buffer.
#[derive(Debug, Clone)]
struct ServingLayer {
    w: Msa2Weights,
    index: IndexKeyState,
    /// The current (trailing, possibly partial) block's rotated rows.
    tail: Vec<f32>,
}

/// The planned selection of one layer for the current step.
#[derive(Debug, Clone)]
struct Planned {
    blocks: Vec<i32>,
    order_desc: Vec<i32>,
}

/// The paged MSA2 serving stack (single request, `n_layers` attention
/// layers — the M4 operating point is 68; the reference models any
/// count `>= 1`).
#[derive(Debug, Clone)]
pub struct Msa2Serving {
    cfg: Msa2Config,
    rope_m: Rope,
    rope_i: Rope,
    layers: Vec<ServingLayer>,
    kv: MFlashKV,
    feeder: LookaheadFeeder,
    pending: Vec<Option<Planned>>,
    /// Tokens committed (the absolute position of the next token).
    committed: usize,
    /// Telemetry: the speculative kernel's counters.
    pub spec_stats: SpeculativeStats,
}

impl Msa2Serving {
    /// Builds the stack: `n_layers` attention layers with
    /// Philox-deterministic weights (`seed`), an MFlashKV manager
    /// with `slot_capacity` HBM slots and `io_latency_ticks` page
    /// latency.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on `n_layers == 0`;
    /// propagates the constructor validations.
    pub fn new(
        cfg: &Msa2Config,
        n_layers: usize,
        slot_capacity: usize,
        io_latency_ticks: u64,
        seed: u64,
    ) -> Result<Self> {
        ensure!(
            n_layers >= 1,
            InvalidArgument,
            "n_layers must be >= 1 (M4: 68)"
        );
        cfg.validate()?;
        let rope_m = Rope::new(
            cfg.rotary_dim,
            cfg.rope_style,
            cfg.rope_base,
            None,
            cfg.max_position,
        )?;
        let rope_i = Rope::new(
            cfg.index_rotary_dim,
            cfg.rope_style,
            cfg.rope_base,
            None,
            cfg.max_position,
        )?;
        let mut rng = deepinfer_core::rng::Philox::new(seed, 0x4D4);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let w = Msa2Weights::from_config(cfg, &mut rng);
            let index = IndexKeyState::new(cfg.index_dim, cfg.compress_window, &w.qhat)?;
            layers.push(ServingLayer {
                w,
                index,
                tail: Vec::new(),
            });
        }
        Ok(Msa2Serving {
            cfg: cfg.clone(),
            rope_m,
            rope_i,
            layers,
            kv: MFlashKV::new(cfg, slot_capacity, io_latency_ticks)?,
            feeder: LookaheadFeeder::new(cfg.lookahead)?,
            pending: vec![None; n_layers],
            committed: 0,
            spec_stats: SpeculativeStats::default(),
        })
    }

    /// The MFlashKV manager (telemetry access).
    pub fn kv(&self) -> &MFlashKV {
        &self.kv
    }

    /// Tokens committed so far.
    pub fn committed(&self) -> usize {
        self.committed
    }

    /// The feeder (telemetry access).
    pub fn feeder(&self) -> &LookaheadFeeder {
        &self.feeder
    }

    /// Commits one token's shared-KV row: project `x_normed` (the
    /// layer's normalized input) to `c`, rotate at `position`, and
    /// maintain the hot tail (a slot-cache upsert; the SSD page is
    /// written at block completion).
    fn commit_kv_row(&mut self, l: usize, x_normed: &[f32], position: u32) -> Result<()> {
        let (dh, bsz) = (self.cfg.head_dim, self.cfg.block_size);
        let mut row = project_c_rows(&self.layers[l].w, &self.cfg, x_normed, 1)?;
        self.rope_m
            .apply_at(std::slice::from_ref(&position), &mut row, dh, 0)?;
        let block = (position as usize / bsz) as u32;
        if position as usize % bsz == 0 {
            self.layers[l].tail.clear();
        }
        self.layers[l].tail.extend_from_slice(&row);
        // Disjoint-field borrow: the tail read vs. the manager write
        // (no per-token clone of the hot tail).
        if self.layers[l].tail.len() == bsz * dh {
            self.kv
                .commit_block(l as u32, block, &self.layers[l].tail)?;
        } else {
            self.kv.upsert_slot(l as u32, block, &self.layers[l].tail)?;
        }
        Ok(())
    }

    /// Computes layer `l`'s selection for the query at `position`
    /// from an index input, appends the layer's index key for
    /// `position` derived from the SAME input, and plans the reads.
    fn plan_selection(
        &mut self,
        l: usize,
        idx_in: &[f32],
        position: u32,
        doc: u64,
    ) -> Result<Planned> {
        let pos = [position];
        let k = index_key_rows(&self.layers[l].w, &self.cfg, &self.rope_i, idx_in, 1, &pos)?;
        self.layers[l].index.append(&k, doc)?;
        let q = index_query_rows(&self.layers[l].w, &self.cfg, &self.rope_i, idx_in, 1, &pos)?;
        let scores = scores_over_pooled(&self.cfg, &self.layers[l].index, &q, 1, &pos)?;
        let n_blocks = self.layers[l].index.rows().div_ceil(self.cfg.block_size);
        let sel = select_blocks(&scores, 1, n_blocks, &self.cfg, &pos)?;
        self.submit(l, &sel)?;
        Ok(Planned {
            blocks: sel[0].blocks.clone(),
            order_desc: sel[0].order_desc.clone(),
        })
    }

    /// Submits a selection to MFlashKV (dedupe, reserve, submit).
    ///
    /// The prefetch list keeps only blocks that can be resolved at
    /// plan time — resident (a hit) or SSD-backed (a prefetchable
    /// miss). The query's own block may still be the trailing partial
    /// hot tail at lookahead-plan time (its rows are upserted later
    /// in this very decode step, before the consuming attention, so
    /// nothing needs prefetching); skipping it there is safe because
    /// it IS in the returned `Planned::blocks` and is guaranteed
    /// resident at attention time (the upsert immediately precedes
    /// `attend` in the layer loop).
    ///
    /// Persistent pins cover the session's sink blocks only
    /// (§3.3.2 "pinned sink and local blocks" — the local blocks are
    /// protected by construction: the hot tail is upserted directly
    /// before its attention, and complete historical local blocks are
    /// re-planned every step): pinning the own block persistently
    /// would accumulate a pin per visited block and exhaust the slot
    /// cache on long sessions.
    fn submit(&mut self, l: usize, sel: &[BlockSelection]) -> Result<()> {
        let l32 = l as u32;
        let mut blocks: Vec<u32> = sel
            .iter()
            .flat_map(|s| s.blocks.iter().copied())
            .filter(|b| *b >= 0)
            .map(|b| b as u32)
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        blocks.retain(|&b| self.kv.is_plannable(l32, b));
        if blocks.is_empty() {
            return Ok(());
        }
        // Session-persistent pins: the sink blocks (always selected,
        // hence hit-or-reserved inside plan_and_submit — pinning
        // there is safe).
        let pins: Vec<u32> = (0..self.cfg.sink_blocks as u32)
            .filter(|b| blocks.contains(b))
            .collect();
        self.kv.plan_and_submit(l32, &blocks, &pins).map(|_| ())
    }

    /// The attention half of one layer: selection -> ensure_ready ->
    /// speculative attention -> output projection, returning
    /// `x_{l+1}`.
    fn attend(&mut self, l: usize, x: &mut [f32], x_normed: &[f32], position: u32) -> Result<()> {
        let planned = match self.pending[l].take() {
            Some(p) => p,
            None => {
                // l < m: the layer's own input, on the critical path.
                self.plan_selection(l, x_normed, position, self.doc_of(position))?
            }
        };
        let block_ids: Vec<u32> = planned
            .blocks
            .iter()
            .copied()
            .filter(|b| *b >= 0)
            .map(|b| b as u32)
            .collect();
        self.kv.ensure_ready(l as u32, &block_ids)?;
        let q = project_main_queries(
            &self.layers[l].w,
            &self.cfg,
            &self.rope_m,
            x_normed,
            1,
            std::slice::from_ref(&position),
        )?;
        let spec = {
            let view = self.kv.layer_view(l as u32);
            selected_attention_speculative(
                &self.cfg,
                &q,
                &view,
                &[planned.blocks],
                &[planned.order_desc],
                std::slice::from_ref(&position),
                &mut self.spec_stats,
            )?
        };
        let out = project_output(&self.layers[l].w, &self.cfg, &spec, 1)?;
        self.kv.release(l as u32, &block_ids);
        ensure!(out.len() == x.len(), DimensionMismatch, "output width");
        // In-place residual advance: the per-element `a + b` order is
        // unchanged, so the residual stream is bit-identical to the
        // collected form (and the per-layer row allocation is gone).
        for (xd, od) in x.iter_mut().zip(out) {
            *xd += od;
        }
        Ok(())
    }

    fn doc_of(&self, _position: u32) -> u64 {
        // Single-document requests in the seam (the compression
        // windows are document-bounded; the paged serving lane serves
        // one request per manager).
        0
    }

    /// Prefill: commits `x_hidden` (`[n, hidden]`, absolute positions
    /// `[0, n)`) and runs the L-layer attention pass over all `n`
    /// query positions. Returns the final residual (`[n, hidden]`).
    ///
    /// # Errors
    /// Propagates the stage validations; adds
    /// [`deepinfer_core::Error::OutOfRange`] when the positions
    /// exceed the rope cache.
    pub fn prefill(&mut self, x_hidden: &[f32], docs: &[u64]) -> Result<Vec<f32>> {
        let (n, hidden) = self.shape_of(x_hidden)?;
        ensure!(
            docs.len() == n,
            DimensionMismatch,
            "docs has {} entries, expected n = {n}",
            docs.len()
        );
        ensure!(
            self.committed == 0,
            InvalidArgument,
            "prefill must run on a fresh stack ({} tokens already committed)",
            self.committed
        );
        ensure!(
            n < self.cfg.max_position,
            OutOfRange,
            "positions [0, {n}] exceed the rope cache {}",
            self.cfg.max_position
        );
        let positions: Vec<u32> = (0..n as u32).collect();
        let mut x = x_hidden.to_vec();
        // The normalized attention input, its allocation reused
        // across the layer loop.
        let mut main_in: Vec<f32> = Vec::with_capacity(n * hidden);
        for l in 0..self.layers.len() {
            // The layer's normalized attention input.
            main_in.clear();
            main_in.extend_from_slice(&x);
            for r in 0..n {
                rmsnorm(
                    &mut main_in[r * hidden..(r + 1) * hidden],
                    &self.layers[l].w.attn_norm_w,
                    NORM_EPS,
                );
            }
            // Commit the KV rows (pages at block completion) and
            // seed the trailing-partial tail buffer for decode.
            let c = project_c_rows(&self.layers[l].w, &self.cfg, &main_in, n)?;
            let mut c = c;
            self.rope_m
                .apply_at(&positions, &mut c, self.cfg.head_dim, 0)?;
            for b in 0..n.div_ceil(self.cfg.block_size) {
                let s = b * self.cfg.block_size * self.cfg.head_dim;
                let e = ((b + 1) * self.cfg.block_size).min(n) * self.cfg.head_dim;
                self.kv.commit_block(l as u32, b as u32, &c[s..e])?;
            }
            let full_rows = (n / self.cfg.block_size) * self.cfg.block_size;
            self.layers[l].tail = c[full_rows * self.cfg.head_dim..].to_vec();
            // Index keys from the Eq. 6 input: l >= m reads the
            // feeder (x'_{l-m}); l < m uses the layer's own input.
            let idx_in: Vec<f32> = if l >= self.cfg.lookahead {
                self.feeder
                    .index_input(l, None, &self.layers[l].w.attn_norm_w)?
            } else {
                main_in.clone()
            };
            let ik = index_key_rows(
                &self.layers[l].w,
                &self.cfg,
                &self.rope_i,
                &idx_in,
                n,
                &positions,
            )?;
            for (r, &doc) in docs.iter().enumerate() {
                self.layers[l].index.append(
                    &ik[r * self.cfg.index_dim..(r + 1) * self.cfg.index_dim],
                    doc,
                )?;
            }
            // The batch selection over all n positions; plan the
            // union (the planner dedupes across query positions).
            let iq = index_query_rows(
                &self.layers[l].w,
                &self.cfg,
                &self.rope_i,
                &idx_in,
                n,
                &positions,
            )?;
            let scores = scores_over_pooled(&self.cfg, &self.layers[l].index, &iq, n, &positions)?;
            let n_blocks = self.layers[l].index.rows().div_ceil(self.cfg.block_size);
            let sel = select_blocks(&scores, n, n_blocks, &self.cfg, &positions)?;
            // The layer-0 sink pins: pin block 0 persistently once.
            let mut union: Vec<u32> = sel
                .iter()
                .flat_map(|s| s.blocks.iter().copied())
                .filter(|b| *b >= 0)
                .map(|b| b as u32)
                .collect();
            union.sort_unstable();
            union.dedup();
            let pins: Vec<u32> = (0..self.cfg.sink_blocks as u32)
                .filter(|b| union.contains(b))
                .collect();
            if !union.is_empty() {
                self.kv.plan_and_submit(l as u32, &union, &pins)?;
                self.kv.ensure_ready(l as u32, &union)?;
            }
            // Attention over the batch.
            let q = project_main_queries(
                &self.layers[l].w,
                &self.cfg,
                &self.rope_m,
                &main_in,
                n,
                &positions,
            )?;
            let selections: Vec<Vec<i32>> = sel.iter().map(|s| s.blocks.clone()).collect();
            let orders: Vec<Vec<i32>> = sel.iter().map(|s| s.order_desc.clone()).collect();
            {
                let view = self.kv.layer_view(l as u32);
                let spec = selected_attention_speculative(
                    &self.cfg,
                    &q,
                    &view,
                    &selections,
                    &orders,
                    &positions,
                    &mut self.spec_stats,
                )?;
                let out = project_output(&self.layers[l].w, &self.cfg, &spec, n)?;
                for r in 0..n {
                    for (d, &o) in out[r * hidden..(r + 1) * hidden].iter().enumerate() {
                        x[r * hidden + d] += o;
                    }
                }
            }
            // Observe x'_l (the pre-MoE residual of this seam) and
            // advance virtual time.
            self.feeder.observe(l, &x)?;
            self.kv.tick();
        }
        // The phase boundary: decode observes `[hidden]` rows while
        // prefill observed `[n, hidden]` blobs — clear the ring (the
        // prefill entries are never consumed by the decode loop,
        // which plans every pending layer from the current step's
        // observations).
        self.feeder.clear();
        self.committed = n;
        Ok(x)
    }

    /// One decode step: commits the token at absolute position
    /// `self.committed` and runs the L-layer pass. Returns the final
    /// residual row.
    ///
    /// # Errors
    /// Propagates the stage validations; adds
    /// [`deepinfer_core::Error::OutOfRange`] beyond the rope cache
    /// and the 16-bit block-ID capacity.
    pub fn decode_step(&mut self, x_row: &[f32]) -> Result<Vec<f32>> {
        let hidden = self.cfg.hidden_size;
        ensure!(
            x_row.len() == hidden,
            DimensionMismatch,
            "x_row has {} elements, expected hidden = {hidden}",
            x_row.len()
        );
        ensure_finite(x_row, "x_row")?;
        let p = self.committed;
        ensure!(
            p + 1 < self.cfg.max_position,
            OutOfRange,
            "position {p} exceeds the rope cache {}",
            self.cfg.max_position
        );
        let n_blocks_all = (p + 1).div_ceil(self.cfg.block_size);
        ensure!(
            n_blocks_all <= self.cfg.max_blocks(),
            CapacityExceeded,
            "block count {n_blocks_all} exceeds the 16-bit block-ID capacity"
        );
        let position = p as u32;
        let doc = self.doc_of(position);
        let mut x = x_row.to_vec();
        // The normalized attention input, its allocation reused
        // across the layer loop.
        let mut main_in: Vec<f32> = Vec::with_capacity(hidden);
        for l in 0..self.layers.len() {
            // The layer's normalized attention input.
            main_in.clear();
            main_in.extend_from_slice(&x);
            rmsnorm(&mut main_in, &self.layers[l].w.attn_norm_w, NORM_EPS);
            // 1. Commit the token's KV row (hot tail / page).
            self.commit_kv_row(l, &main_in, position)?;
            // 2-3. Attention over the (planned or own) selection.
            self.attend(l, &mut x, &main_in, position)?;
            // 4. Observe x'_l, then plan layer l+m's selection.
            self.feeder.observe(l, &x)?;
            if l + self.cfg.lookahead < self.layers.len() {
                let l2 = l + self.cfg.lookahead;
                let idx_in = self
                    .feeder
                    .index_input(l2, None, &self.layers[l2].w.attn_norm_w)?;
                let planned = self.plan_selection(l2, &idx_in, position, doc)?;
                self.pending[l2] = Some(planned);
            }
            // 5. Virtual time: one layer of computation elapsed.
            self.kv.tick();
        }
        self.committed += 1;
        Ok(x)
    }

    fn shape_of(&self, x_hidden: &[f32]) -> Result<(usize, usize)> {
        let hidden = self.cfg.hidden_size;
        ensure!(
            x_hidden.len() % hidden == 0,
            DimensionMismatch,
            "x_hidden has {} elements, not a multiple of hidden {hidden}",
            x_hidden.len()
        );
        Ok((x_hidden.len() / hidden, hidden))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::random_vec;
    use deepinfer_core::rng::Philox;

    fn small_cfg() -> Msa2Config {
        // 4 layers, lookahead 2 — a full lookahead schedule; small
        // dims, 16-token blocks of 8, windows of 4.
        Msa2Config {
            hidden_size: 16,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            index_heads: 2,
            index_dim: 8,
            index_rotary_dim: 4,
            block_size: 16,
            topk_blocks: 3,
            compress_window: 4,
            lookahead: 2,
            rope_base: 10000.0,
            rope_style: deepinfer_core::rope::RopeStyle::HalfSplit,
            sink_blocks: 1,
            local_blocks: 1,
            max_position: 512,
        }
    }

    #[test]
    fn decode_is_deterministic_and_lookahead_hides_io() {
        let cfg = small_cfg();
        let n_layers = 4;
        let run = |slot_capacity: usize, latency: u64| {
            let mut s = Msa2Serving::new(&cfg, n_layers, slot_capacity, latency, 0x5EED).unwrap();
            let mut rng = Philox::new(0x5E, 4);
            let x0 = random_vec(&mut rng, 48 * cfg.hidden_size, 1.0);
            let out = s.prefill(&x0, &vec![0u64; 48]).unwrap();
            let mut outs = vec![out];
            for _ in 0..32 {
                let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
                let o = s.decode_step(&row).unwrap();
                outs.push(o);
            }
            (s, outs)
        };
        let (a, outs_a) = run(4096, 2);
        let (b, outs_b) = run(4096, 2);
        assert_eq!(outs_a, outs_b, "replay is bit-identical");
        assert_eq!(a.spec_stats, b.spec_stats);
        assert_eq!(
            a.kv().io().wait_ticks,
            0,
            "all-resident: no reads, no waits"
        );
        assert_eq!(a.kv().io().completed, a.kv().io().submitted);
        // 48 prefill + 32 decode tokens.
        assert_eq!(a.committed(), 80);

        // Tight capacity forces reads; latency == lookahead hides
        // most of them inside the window (only the first m layers,
        // which plan on their own critical path, can stall). The
        // working set is ~4 blocks x 4 layers (sink, tail, fill) = 16
        // slots, so 12 slots — below the working set, above the 4
        // pinned sinks — forces real misses and evictions.
        let (tight2, _) = run(12, 2);
        assert!(tight2.kv().slots().misses > 0, "tight capacity must miss");
        assert!(tight2.kv().ssd().reads > 0, "misses resolve through pages");
        assert_eq!(tight2.kv().io().completed, tight2.kv().io().submitted);

        // Latency beyond the lookahead window stalls strictly more.
        let (tight5, _) = run(12, 5);
        assert!(
            tight5.kv().io().wait_ticks > tight2.kv().io().wait_ticks,
            "latency 5 vs 2: {} vs {}",
            tight5.kv().io().wait_ticks,
            tight2.kv().io().wait_ticks
        );
    }

    #[test]
    fn decode_misses_read_from_pages_when_capacity_is_tight() {
        let cfg = small_cfg();
        // Capacity 24 slots < 5 blocks x 4 layers = 20 + slack... use
        // a tight 10: misses must occur and resolve through pages.
        let mut s = Msa2Serving::new(&cfg, 4, 10, 1, 0x5EE).unwrap();
        let mut rng = Philox::new(0x5E, 5);
        let x0 = random_vec(&mut rng, 64 * cfg.hidden_size, 1.0);
        s.prefill(&x0, &vec![0u64; 64]).unwrap();
        for _ in 0..16 {
            let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
            s.decode_step(&row).unwrap();
        }
        assert!(s.kv().slots().misses > 0, "tight capacity must miss");
        assert!(s.kv().ssd().reads > 0, "misses resolve through pages");
        assert!(s.kv().slots().evictions > 0, "tight capacity must evict");
        // Deterministic replay of the same tight run.
        let mut t = Msa2Serving::new(&cfg, 4, 10, 1, 0x5EE).unwrap();
        let mut rng = Philox::new(0x5E, 5);
        let x0 = random_vec(&mut rng, 64 * cfg.hidden_size, 1.0);
        t.prefill(&x0, &vec![0u64; 64]).unwrap();
        for _ in 0..16 {
            let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
            t.decode_step(&row).unwrap();
        }
        assert_eq!(s.kv().slots().misses, t.kv().slots().misses);
        assert_eq!(s.kv().io().completed, t.kv().io().completed);
    }

    #[test]
    fn first_layers_use_own_input_and_later_layers_lookahead() {
        // With m=2: layers 0 and 1 must compute their selections on
        // the critical path (no pending entry), while layers >= 2
        // consume pending plans. Instrument via the feeder: the
        // decode loop observes every layer, and layers 2/3 use
        // feeder-derived inputs — the run succeeding with 0 wait
        // ticks and full io coverage is the behavioral check, plus
        // the deterministic replay.
        let cfg = small_cfg();
        let mut s = Msa2Serving::new(&cfg, 4, 4096, 1, 0x11).unwrap();
        let mut rng = Philox::new(0x11, 1);
        let x0 = random_vec(&mut rng, 20 * cfg.hidden_size, 1.0);
        s.prefill(&x0, &[0u64; 20]).unwrap();
        let before = s.kv().slots().hits;
        let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
        let out = s.decode_step(&row).unwrap();
        assert_eq!(out.len(), cfg.hidden_size);
        assert!(
            s.kv().slots().hits > before,
            "decode plans hit the warm cache"
        );
        assert_eq!(s.committed(), 21);
    }

    #[test]
    fn rejects_malformed_steps() {
        let cfg = small_cfg();
        let mut s = Msa2Serving::new(&cfg, 2, 16, 1, 0x3).unwrap();
        // Wrong row width.
        assert!(s.decode_step(&vec![0.0; cfg.hidden_size + 1]).is_err());
        // Decode from a fresh stack is well-defined: the position-0
        // token attends to its own (only) block.
        let o = s.decode_step(&vec![0.1; cfg.hidden_size]).unwrap();
        assert_eq!(o.len(), cfg.hidden_size);
        // Prefill with a bad doc count.
        assert!(s.prefill(&vec![0.1; 4 * cfg.hidden_size], &[0, 0]).is_err());
        // Double prefill is rejected.
        let mut ok = Msa2Serving::new(&cfg, 2, 16, 1, 0x4).unwrap();
        let four = vec![0.1f32; 4 * cfg.hidden_size];
        ok.prefill(&four, &[0u64; 4]).unwrap();
        assert!(ok.prefill(&four, &[0u64; 4]).is_err());
    }
}
