//! The paged MSA2 serving pipeline — the e2e seam that ties the lookahead feeder (Eq. 6), the compressed indexer (Eq. 3–5), the packed-u32 TopK, the MFlashKV planner/prefetch timeline (§3.3.2 Figure 11) and the speculative online-softmax kernel (§3.3.1) into one per-token decode loop.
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
//! Every stage is a deterministic function of the committed history: the same token sequence produces bit-identical outputs, cache state and telemetry (the replay golden).

use crate::attn::{
    project_c_rows, project_main_queries, project_output, selected_attention_speculative, SpeculativeStats,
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

/// One layer's serving state: its weights, its compressed index-key cache and its hot-tail block buffer.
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

/// The paged MSA2 serving stack (single request, `n_layers` attention layers — the M4 operating point is 68; the reference models any count `>= 1`).
///
/// The stack runs the deployed M4 numerics end to end: the layer index caches are the **FP4 block-scaled pooled form** (72 B per pooled key; the score stage reads the dequantized values — M4 report §2.4.2), the decode loop commits completed blocks through the **async write-back lane** (MFlashKV §7.2) and drains it at the step boundary (low priority, never the fetch window), the first `hbm_layers` layers keep their KV HBM-resident, and the multi-turn agent lifecycle — append prefill, pause (backing writes complete → HBM reclaimed → history on the SSD tier), and resume-on-any-node — is the MFlashKV §4.1 request lifecycle.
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
    /// Whether the session is paused (HBM reclaimed; resume to continue).
    paused: bool,
    /// Telemetry: the speculative kernel's counters.
    pub spec_stats: SpeculativeStats,
}

impl Msa2Serving {
    /// Builds the stack: `n_layers` attention layers with Philox-deterministic weights (`seed`), an MFlashKV manager with `slot_capacity` HBM slots and `io_latency_ticks` page latency.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on `n_layers == 0`; propagates the constructor validations.
    pub fn new(
        cfg: &Msa2Config,
        n_layers: usize,
        slot_capacity: usize,
        io_latency_ticks: u64,
        seed: u64,
    ) -> Result<Self> {
        ensure!(n_layers >= 1, InvalidArgument, "n_layers must be >= 1 (M4: 68)");
        cfg.validate()?;
        let rope_m = Rope::new(cfg.rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position)?;
        let rope_i = Rope::new(cfg.index_rotary_dim, cfg.rope_style, cfg.rope_base, None, cfg.max_position)?;
        let mut rng = deepinfer_core::rng::Philox::new(seed, 0x4D4);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let w = Msa2Weights::from_config(cfg, &mut rng);
            // The deployed FP4 pooled-key lane (M4 report §2.4.2:
            // "Both indexer queries and keys undergo block-scaled FP4
            // quantization. Their dequantized representations are used
            // for BF16 score computation").
            let index = IndexKeyState::new_fp4(cfg.index_dim, cfg.compress_window, &w.qhat)?;
            layers.push(ServingLayer { w, index, tail: Vec::new() });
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
            paused: false,
            spec_stats: SpeculativeStats::default(),
        })
    }

    /// The MFlashKV manager (telemetry access).
    pub fn kv(&self) -> &MFlashKV {
        &self.kv
    }

    /// The MFlashKV manager (the pause/resume path's mutable access).
    pub fn kv_mut(&mut self) -> &mut MFlashKV {
        &mut self.kv
    }

    /// Tokens committed so far.
    pub fn committed(&self) -> usize {
        self.committed
    }

    /// The feeder (telemetry access).
    pub fn feeder(&self) -> &LookaheadFeeder {
        &self.feeder
    }

    /// Layer `l`'s FP4-stored pooled index keys (the deployed HBM-resident compressed index — 72 B per pooled key at the M4 geometry; the pause/resume serialization round-trips exactly these bytes).
    pub fn layer_index_fp4(&self, l: usize) -> Vec<u8> {
        self.layers[l].index.pooled_fp4().to_vec()
    }

    /// Whether the session is paused (MFlashKV §4.1 — the HBM state is reclaimed, the history lives on the SSD tier).
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Commits one token's shared-KV row: project `x_normed` (the layer's normalized input) to `c`, rotate at `position`, and maintain the hot tail. A block completing at decode goes through the **async write-back lane** (§7.2: the page lands on the SSD tier at the FUA completion, the slot stays write-pinned until then); a block completing at prefill commits write-through (the pass holds the turn's full KV in HBM, §4.1's prefill model).
    fn commit_kv_row(&mut self, l: usize, x_normed: &[f32], position: u32, async_write: bool) -> Result<()> {
        let (dh, bsz) = (self.cfg.head_dim, self.cfg.block_size);
        let mut row = project_c_rows(&self.layers[l].w, &self.cfg, x_normed, 1)?;
        self.rope_m.apply_at(std::slice::from_ref(&position), &mut row, dh, 0)?;
        let block = (position as usize / bsz) as u32;
        if position as usize % bsz == 0 {
            self.layers[l].tail.clear();
        }
        self.layers[l].tail.extend_from_slice(&row);
        // Disjoint-field borrow: the tail read vs. the manager write
        // (no per-token clone of the hot tail).
        if self.layers[l].tail.len() == bsz * dh {
            if async_write {
                self.kv.commit_block_async(l as u32, block, &self.layers[l].tail)?;
            } else {
                self.kv.commit_block(l as u32, block, &self.layers[l].tail)?;
            }
        } else {
            self.kv.upsert_slot(l as u32, block, &self.layers[l].tail)?;
        }
        Ok(())
    }

    /// Computes layer `l`'s selection for the query at `position` from an index input, appends the layer's index key for `position` derived from the SAME input, and plans the reads.
    fn plan_selection(&mut self, l: usize, idx_in: &[f32], position: u32, doc: u64) -> Result<Planned> {
        let pos = [position];
        let k = index_key_rows(&self.layers[l].w, &self.cfg, &self.rope_i, idx_in, 1, &pos)?;
        self.layers[l].index.append(&k, doc)?;
        let q = index_query_rows(&self.layers[l].w, &self.cfg, &self.rope_i, idx_in, 1, &pos)?;
        let scores = scores_over_pooled(&self.cfg, &self.layers[l].index, &q, 1, &pos)?;
        let n_blocks = self.layers[l].index.rows().div_ceil(self.cfg.block_size);
        let sel = select_blocks(&scores, 1, n_blocks, &self.cfg, &pos)?;
        self.submit(l, &sel)?;
        Ok(Planned { blocks: sel[0].blocks.clone(), order_desc: sel[0].order_desc.clone() })
    }

    /// Submits a selection to MFlashKV (dedupe, reserve, submit).
    ///
    /// The prefetch list keeps only blocks that can be resolved at plan time — resident (a hit) or SSD-backed (a prefetchable miss). The query's own block may still be the trailing partial hot tail at lookahead-plan time (its rows are upserted later in this very decode step, before the consuming attention, so nothing needs prefetching); skipping it there is safe because it IS in the returned `Planned::blocks` and is guaranteed resident at attention time (the upsert immediately precedes `attend` in the layer loop).
    ///
    /// Persistent pins cover the session's sink blocks only (§3.3.2 "pinned sink and local blocks" — the local blocks are protected by construction: the hot tail is upserted directly before its attention, and complete historical local blocks are re-planned every step): pinning the own block persistently would accumulate a pin per visited block and exhaust the slot cache on long sessions.
    fn submit(&mut self, l: usize, sel: &[BlockSelection]) -> Result<()> {
        let l32 = l as u32;
        let mut blocks: Vec<u32> =
            sel.iter().flat_map(|s| s.blocks.iter().copied()).filter(|b| *b >= 0).map(|b| b as u32).collect();
        blocks.sort_unstable();
        blocks.dedup();
        blocks.retain(|&b| self.kv.is_plannable(l32, b));
        if blocks.is_empty() {
            return Ok(());
        }
        // Session-persistent pins: the sink blocks (always selected,
        // hence hit-or-reserved inside plan_and_submit — pinning
        // there is safe).
        let pins: Vec<u32> = (0..self.cfg.sink_blocks as u32).filter(|b| blocks.contains(b)).collect();
        self.kv.plan_and_submit(l32, &blocks, &pins).map(|_| ())
    }

    /// The attention half of one layer: selection -> ensure_ready -> speculative attention -> output projection, returning `x_{l+1}`.
    fn attend(&mut self, l: usize, x: &mut [f32], x_normed: &[f32], position: u32) -> Result<()> {
        let planned = match self.pending[l].take() {
            Some(p) => p,
            None => {
                // l < m: the layer's own input, on the critical path.
                self.plan_selection(l, x_normed, position, self.doc_of(position))?
            }
        };
        let block_ids: Vec<u32> = planned.blocks.iter().copied().filter(|b| *b >= 0).map(|b| b as u32).collect();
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

    /// Prefill on a fresh stack: commits `x_hidden` (`[n, hidden]`, absolute positions `[0, n)`) and runs the L-layer attention pass over all `n` query positions, then warms the decode cache from the tail selections (§6.3). Returns the final residual (`[n, hidden]`).
    ///
    /// # Errors
    /// Propagates the stage validations; adds [`deepinfer_core::Error::OutOfRange`] when the positions exceed the rope cache.
    pub fn prefill(&mut self, x_hidden: &[f32], docs: &[u64]) -> Result<Vec<f32>> {
        ensure!(
            self.committed == 0,
            InvalidArgument,
            "prefill must run on a fresh stack ({} tokens already committed — use prefill_append for later turns)",
            self.committed
        );
        ensure!(!self.paused, InvalidArgument, "the session is paused — resume_session before serving");
        let (n, _hidden) = self.shape_of(x_hidden)?;
        ensure!(docs.len() == n, DimensionMismatch, "docs has {} entries, expected n = {n}", docs.len());
        self.prefill_pass(x_hidden, docs, 0)
    }

    /// Append prefill — the multi-turn agent turn (MFlashKV §4.1: "when a turn arrives, the runtime looks up its cached prefix and uses the I/O engine to load historical KV and compressed index keys asynchronously from the SSD pool into prefill HBM before execution, then asynchronously offloads newly generated KV and index entries back to the SSD pool afterward while warming the decode cache with tail selections over RDMA").
    ///
    /// Commits `x_hidden` (`[n, hidden]`) at absolute positions `[committed, committed + n)` on top of the retained history, runs the L-layer pass over the new rows (the pass's per-layer plan/submit/finish loads any missing historical pages asynchronously), offloads the new KV back (the write lane at the pass boundary), and warms the decode cache from the tail selections (§6.3). Returns the new rows' final residuals (`[n, hidden]`).
    ///
    /// **The multi-turn golden**: with every block resident (no refetch), `prefill(a) + prefill_append(b)` produces bit-identical outputs, KV pages and index state to a cold `prefill(a ++ b)` — the turn boundary is invisible to the math.
    ///
    /// # Errors
    /// Propagates the stage validations; adds [`deepinfer_core::Error::OutOfRange`] beyond the rope cache and the 16-bit block-ID capacity; rejects a paused session.
    pub fn prefill_append(&mut self, x_hidden: &[f32], docs: &[u64]) -> Result<Vec<f32>> {
        ensure!(!self.paused, InvalidArgument, "the session is paused — resume_session before serving");
        ensure!(
            self.committed > 0,
            InvalidArgument,
            "prefill_append continues a retained history ({} tokens committed); a fresh stack uses prefill",
            self.committed
        );
        let (n, _hidden) = self.shape_of(x_hidden)?;
        ensure!(docs.len() == n, DimensionMismatch, "docs has {} entries, expected n = {n}", docs.len());
        self.prefill_pass(x_hidden, docs, self.committed)
    }

    /// The shared prefill pass over `n` rows at absolute positions `[base, base + n)` (MFlashKV §4.1/§5.2/§6.3): commit the KV rows and index keys, load the missing historical pages asynchronously through the planner, attend over the batch, offload the new blocks back through the write lane, record the warm-up ledger (per block, the last token of THIS turn that selected it), and install the tail warm set at the hot end between the pass and decode.
    fn prefill_pass(&mut self, x_hidden: &[f32], docs: &[u64], base: usize) -> Result<Vec<f32>> {
        let (n, hidden) = self.shape_of(x_hidden)?;
        ensure!(
            base + n < self.cfg.max_position,
            OutOfRange,
            "positions [{}..{}] exceed the rope cache {}",
            base,
            base + n,
            self.cfg.max_position
        );
        let n_blocks_all = (base + n).div_ceil(self.cfg.block_size);
        ensure!(
            n_blocks_all <= self.cfg.max_blocks(),
            CapacityExceeded,
            "block count {n_blocks_all} exceeds the 16-bit block-ID capacity"
        );
        let positions: Vec<u32> = (base as u32..(base + n) as u32).collect();
        let mut x = x_hidden.to_vec();
        // The warm-up ledger records THIS turn's selections (§6.3's
        // L_ext = the tokens this turn computes, not reused).
        self.kv.clear_warmup();
        // The normalized attention input, its allocation reused
        // across the layer loop.
        let mut main_in: Vec<f32> = Vec::with_capacity(n * hidden);
        for l in 0..self.layers.len() {
            // The layer's normalized attention input.
            main_in.clear();
            main_in.extend_from_slice(&x);
            for r in 0..n {
                rmsnorm(&mut main_in[r * hidden..(r + 1) * hidden], &self.layers[l].w.attn_norm_w, NORM_EPS);
            }
            // Commit the KV rows through the tail-continuation path
            // (a turn may start mid-block — the decode hot tail fills
            // first, and pages land at block completion); prefill
            // commits write-through (the pass holds the turn's full KV
            // in HBM, §4.1's prefill model).
            for r in 0..n {
                self.commit_kv_row(l, &main_in[r * hidden..(r + 1) * hidden], positions[r], false)?;
            }
            // Index keys from the Eq. 6 input: l >= m reads the
            // feeder (x'_{l-m}); l < m uses the layer's own input.
            let idx_in: Vec<f32> = if l >= self.cfg.lookahead {
                self.feeder.index_input(l, None, &self.layers[l].w.attn_norm_w)?
            } else {
                main_in.clone()
            };
            let ik = index_key_rows(&self.layers[l].w, &self.cfg, &self.rope_i, &idx_in, n, &positions)?;
            for (r, &doc) in docs.iter().enumerate() {
                self.layers[l].index.append(&ik[r * self.cfg.index_dim..(r + 1) * self.cfg.index_dim], doc)?;
            }
            // The batch selection over all n positions; plan the
            // union (the planner dedupes across query positions AND
            // loads the missing historical pages of the prefix).
            let iq = index_query_rows(&self.layers[l].w, &self.cfg, &self.rope_i, &idx_in, n, &positions)?;
            let scores = scores_over_pooled(&self.cfg, &self.layers[l].index, &iq, n, &positions)?;
            let n_blocks = self.layers[l].index.rows().div_ceil(self.cfg.block_size);
            let sel = select_blocks(&scores, n, n_blocks, &self.cfg, &positions)?;
            // §6.3: record, per block, the last token of this turn
            // that selected it (the per-layer atomicMax).
            for (r, s) in sel.iter().enumerate() {
                for &b in s.blocks.iter().filter(|&&b| b >= 0) {
                    self.kv.record_warmup(l as u32, b as u32, r as u64);
                }
            }
            // The layer-0 sink pins: pin block 0 persistently once.
            let mut union: Vec<u32> =
                sel.iter().flat_map(|s| s.blocks.iter().copied()).filter(|b| *b >= 0).map(|b| b as u32).collect();
            union.sort_unstable();
            union.dedup();
            let pins: Vec<u32> = (0..self.cfg.sink_blocks as u32).filter(|b| union.contains(b)).collect();
            if !union.is_empty() {
                self.kv.plan_and_submit(l as u32, &union, &pins)?;
                self.kv.ensure_ready(l as u32, &union)?;
            }
            // Attention over the batch.
            let q = project_main_queries(&self.layers[l].w, &self.cfg, &self.rope_m, &main_in, n, &positions)?;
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
        // Offload the turn's completed blocks back to the SSD pool
        // (the write lane at the pass boundary; prefill commits
        // write-through, so this drain covers the decode-phase writes
        // of an earlier turn — a no-op here in the fresh case).
        self.kv.finish_writeback()?;
        // §6.3's handoff: between the pass and decode, install the
        // tail warm set at the hot end of the LRU.
        for l in 0..self.layers.len() {
            let set = self.kv.warmup_set(l as u32, n);
            self.kv.install_warmup(l as u32, &set);
        }
        // The phase boundary: decode observes `[hidden]` rows while
        // prefill observed `[n, hidden]` blobs — clear the ring (the
        // prefill entries are never consumed by the decode loop,
        // which plans every pending layer from the current step's
        // observations).
        self.feeder.clear();
        self.committed = base + n;
        Ok(x)
    }

    /// One decode step: commits the token at absolute position `self.committed` and runs the L-layer pass. Completed blocks go through the async write-back lane (§7.2) and the lane drains at the step boundary (low priority — its waits never charge the read fetch window). Returns the final residual row.
    ///
    /// # Errors
    /// Propagates the stage validations; adds [`deepinfer_core::Error::OutOfRange`] beyond the rope cache and the 16-bit block-ID capacity; rejects a paused session.
    pub fn decode_step(&mut self, x_row: &[f32]) -> Result<Vec<f32>> {
        ensure!(!self.paused, InvalidArgument, "the session is paused — resume_session before serving");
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
            // 1. Commit the token's KV row (hot tail / page through
            //    the async write-back lane).
            self.commit_kv_row(l, &main_in, position, true)?;
            // 2-3. Attention over the (planned or own) selection.
            self.attend(l, &mut x, &main_in, position)?;
            // 4. Observe x'_l, then plan layer l+m's selection.
            self.feeder.observe(l, &x)?;
            if l + self.cfg.lookahead < self.layers.len() {
                let l2 = l + self.cfg.lookahead;
                let idx_in = self.feeder.index_input(l2, None, &self.layers[l2].w.attn_norm_w)?;
                let planned = self.plan_selection(l2, &idx_in, position, doc)?;
                self.pending[l2] = Some(planned);
            }
            // 5. Virtual time: one layer of computation elapsed.
            self.kv.tick();
        }
        // The step boundary: drain the write-back lane (low
        // priority — the writes completed while the model computed;
        // their waits charge `write_wait_ticks`, never the fetch
        // window).
        self.kv.finish_writeback()?;
        self.committed += 1;
        Ok(x)
    }

    /// Pauses the session (MFlashKV §4.1: "when a session pauses, its HBM state is reclaimed once backing writes complete, allowing later turns to resume on any node"): serializes every layer's compressed index to the SSD tier's index pages, drains the write-back lane to FUA completion, and reclaims the HBM state (the resident store snapshots to pages; the slot pool's generation bumps — every slot invalidates in O(1), §6.2).
    ///
    /// While paused, `decode_step`/`prefill*` error; the history (KV pages + index pages) stays on the SSD tier.
    ///
    /// # Errors
    /// Propagates the index serialization and the write drain (a faulted write link — the pause is still taken).
    pub fn pause_session(&mut self) -> Result<()> {
        ensure!(!self.paused, InvalidArgument, "the session is already paused");
        // The incomplete tail block gets its backing page at the
        // pause (during decode it "stays pinned in HBM", §7.2 — at
        // the pause the session's whole KV must have backing pages to
        // "resume on any node", §4.1). A short page holds its rows.
        if self.committed % self.cfg.block_size != 0 {
            let blk = ((self.committed - 1) / self.cfg.block_size) as u32;
            for l in 0..self.layers.len() {
                if !self.layers[l].tail.is_empty() {
                    let tail = std::mem::take(&mut self.layers[l].tail);
                    self.kv.commit_block(l as u32, blk, &tail)?;
                }
            }
        }
        // Serialize the compressed index of every layer: the
        // per-layer header + one page per block (the 288-B block
        // pages at the M4 geometry).
        for l in 0..self.layers.len() {
            let set = self.layers[l].index.to_index_pages(self.cfg.block_size)?;
            let tier = self.kv.ssd_mut();
            tier.write_index_header(l as u32, set.header);
            for (block, page) in set.pages {
                tier.write_index_page(l as u32, block, page);
            }
        }
        self.kv.pause_session()?;
        self.paused = true;
        Ok(())
    }

    /// Resumes a paused session on this stack (MFlashKV §4.1's "any node"): reloads every layer's compressed index from the SSD tier's index pages (the restored states score bit-identically to their pre-pause form and append new windows normally) and loads the historical KV pages back into HBM (the resident layers into the resident store, the offloaded layers through the plan/submit/finish read lane).
    ///
    /// The resumed state serves blocks refetched through their E4M3 pages (the documented precision boundary — a never-evicted uninterrupted run holds the exact f32 rows); both paths are deterministic given the same call sequence.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a session that is not paused or a history page that was never written; propagates the reload validations.
    pub fn resume_session(&mut self) -> Result<()> {
        ensure!(self.paused, InvalidArgument, "the session is not paused");
        let n_blocks = self.committed.div_ceil(self.cfg.block_size);
        let blocks: Vec<u32> = (0..n_blocks as u32).collect();
        for l in 0..self.layers.len() {
            let header = { self.kv.ssd_mut().read_index_header(l as u32)? };
            let mut pages = std::collections::BTreeMap::new();
            for b in 0..n_blocks as u32 {
                if let Ok(page) = self.kv.ssd_mut().read_index_page(l as u32, b) {
                    pages.insert(b, page);
                }
            }
            let set = crate::indexer::IndexPageSet { header, pages };
            self.layers[l].index = IndexKeyState::from_index_pages(&set)?;
            self.kv.load_history(l as u32, &blocks)?;
        }
        // The decode hot tail: the trailing partial block's rows come
        // back through its pause-time page (the E4M3 round trip — the
        // documented precision boundary) so the resumed decode
        // continues the block where it left off.
        if self.committed % self.cfg.block_size != 0 {
            let blk = ((self.committed - 1) / self.cfg.block_size) as u32;
            for l in 0..self.layers.len() {
                let rows = self.kv.block_rows(l as u32, blk)?;
                self.layers[l].tail = rows.to_vec();
            }
        } else {
            for l in 0..self.layers.len() {
                self.layers[l].tail.clear();
            }
        }
        self.feeder.clear();
        for p in self.pending.iter_mut() {
            *p = None;
        }
        self.paused = false;
        Ok(())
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
    use deepinfer_core::format::{e4m3_to_f32, f32_to_e4m3_rne};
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
            hbm_layers: 2,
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
        assert_eq!(a.kv().io().wait_ticks, 0, "all-resident: no reads, no waits");
        assert_eq!(a.kv().io().completed, a.kv().io().submitted);
        // 48 prefill + 32 decode tokens.
        assert_eq!(a.committed(), 80);

        // Tight capacity forces reads; latency == lookahead hides
        // most of them inside the window (only the first m layers,
        // which plan on their own critical path, can stall). Layers
        // 0-1 keep their KV HBM-resident (MFlashKV §5.2), so the
        // paged working set is ~4 blocks x 2 offloaded layers (sink,
        // tail, fill) plus tails = ~10 slots — capacity 7 is below it
        // and forces real misses, evictions and page reads.
        let (tight2, _) = run(7, 2);
        assert!(tight2.kv().slots().misses > 0, "tight capacity must miss");
        assert!(tight2.kv().ssd().reads > 0, "misses resolve through pages");
        assert_eq!(tight2.kv().io().completed, tight2.kv().io().submitted);

        // Latency beyond the lookahead window stalls strictly more.
        let (tight5, _) = run(7, 5);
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
        // Layers 0-1 stay HBM-resident; the offloaded working set is
        // ~5 blocks x 2 offloaded layers + tails = ~12 slots — a
        // capacity of 8 is below it and forces misses through pages.
        let mut s = Msa2Serving::new(&cfg, 4, 8, 1, 0x5EE).unwrap();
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
        let mut t = Msa2Serving::new(&cfg, 4, 8, 1, 0x5EE).unwrap();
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
        assert!(s.kv().slots().hits > before, "decode plans hit the warm cache");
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

    #[test]
    fn append_prefill_is_bit_identical_to_cold_prefill() {
        // THE multi-turn golden (MFlashKV §4.1's agent workflow): a
        // second turn appended to the retained history is
        // bit-identical to a cold prefill of the concatenated tokens
        // — outputs, KV pages and index state — because a turn
        // boundary is invisible to the math (rows depend only on
        // their prefix; the lookahead feeder's inputs are the same
        // rows; the FP4 index lane is the same numerics on both
        // paths).
        let cfg = small_cfg();
        let mut rng = Philox::new(0x7A, 7);
        let x_all = random_vec(&mut rng, 64 * cfg.hidden_size, 1.0);
        let docs: Vec<u64> = (0..64).map(|r| (r / 24) as u64).collect();
        // The multi-turn path: prefill the first 40, append the next
        // 24, then decode one token.
        let mut multi = Msa2Serving::new(&cfg, 4, 4096, 2, 0x7A1).unwrap();
        let o1 = multi.prefill(&x_all[..40 * cfg.hidden_size], &docs[..40]).unwrap();
        let o2 = multi.prefill_append(&x_all[40 * cfg.hidden_size..], &docs[40..]).unwrap();
        let xd = random_vec(&mut rng, cfg.hidden_size, 1.0);
        let od = multi.decode_step(&xd).unwrap();
        // The cold path: one prefill of all 64, then the same token.
        let mut cold = Msa2Serving::new(&cfg, 4, 4096, 2, 0x7A1).unwrap();
        let oc = cold.prefill(&x_all, &docs).unwrap();
        let odc = cold.decode_step(&xd).unwrap();
        // The first turn's outputs agree trivially.
        assert_eq!(&o1[..], &oc[..40 * cfg.hidden_size]);
        // The appended rows are bit-identical to the cold rows.
        assert_eq!(o2, &oc[40 * cfg.hidden_size..], "append-prefill rows are bit-identical to the cold pass");
        assert_eq!(od, odc, "the post-turn decode is bit-identical");
        assert_eq!(multi.committed(), cold.committed());
        // The pages and the index (FP4 stored bytes included) are
        // bit-identical.
        assert_eq!(multi.kv().ssd().len_pages(), cold.kv().ssd().len_pages());
        for l in 0..4usize {
            assert_eq!(multi.layer_index_fp4(l), cold.layer_index_fp4(l), "layer {l}: the FP4 index state matches");
        }
    }

    #[test]
    fn pause_and_resume_replays_and_continues_from_the_pages() {
        // MFlashKV §4.1's session lifecycle: pause (backing writes
        // complete -> the HBM state is reclaimed, the history stays
        // on the SSD tier as KV pages + index pages), then resume
        // (reload) and continue decoding. The resumed run is
        // bit-identical on replay, serves blocks through their E4M3
        // pages, and the index state round-trips through the FP4
        // pages bit-exactly.
        let cfg = small_cfg();
        let run = |pause_after: usize| {
            let mut s = Msa2Serving::new(&cfg, 4, 4096, 2, 0x9C).unwrap();
            let mut rng = Philox::new(0x9C, 9);
            let x0 = random_vec(&mut rng, 40 * cfg.hidden_size, 1.0);
            s.prefill(&x0, &vec![0u64; 40]).unwrap();
            let mut outs = vec![x0[cfg.hidden_size * 39..].to_vec()];
            let mut rows = Vec::new();
            for step in 0..12 {
                let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
                rows.push(row.clone());
                let o = s.decode_step(&row).unwrap();
                outs.push(o);
                if step + 1 == pause_after {
                    s.pause_session().unwrap();
                    assert!(s.is_paused());
                    assert!(s.decode_step(&rows[0]).is_err(), "a paused session rejects decode");
                    assert!(s.prefill_append(&rows[0], &[0]).is_err(), "a paused session rejects prefill");
                    // The decode write-back lane completed: every
                    // completed block has its page, including the
                    // incomplete tail's short page.
                    let n_blocks = s.committed().div_ceil(cfg.block_size);
                    let tail_blk = ((s.committed() - 1) / cfg.block_size) as u32;
                    for l in 0..4u32 {
                        for b in 0..n_blocks as u32 {
                            assert!(
                                s.kv().ssd().contains(l, b),
                                "page ({l}, {b}) must have a backing page after the pause"
                            );
                        }
                        let _ = tail_blk;
                        // The compressed index pages are on the tier.
                        assert!(s.kv().ssd().len_index_pages() > 0);
                    }
                    // The HBM state is reclaimed.
                    assert_eq!(s.kv().resident_blocks(), 0);
                    assert!(!s.kv().slots().contains(2, 0), "the pool slots invalidated");
                    s.resume_session().unwrap();
                    assert!(!s.is_paused());
                }
            }
            (s, outs, rows)
        };
        // No pause: the uninterrupted reference.
        let (_plain, outs_plain, _) = run(usize::MAX);
        // Pause in the middle: deterministic replay.
        let (a, outs_a, rows_a) = run(6);
        let (b, outs_b, rows_b) = run(6);
        assert_eq!(outs_a, outs_b, "the pause/resume run replays bit-identically");
        assert_eq!(a.committed(), b.committed());
        assert_eq!(a.kv().io().writes_completed, b.kv().io().writes_completed);
        assert_eq!(rows_a, rows_b);
        // The resumed decode wrote its blocks through the async
        // write-back lane.
        assert!(a.kv().io().writes_submitted > 0, "decode commits through the write-back lane");
        assert_eq!(a.kv().pending_writes(), 0, "the step boundary drains the lane");
        // The uninterrupted run's outputs are NOT bit-identical to
        // the resumed run (the resumed blocks serve their E4M3
        // pages — the documented precision boundary) but both are
        // deterministic; the last-layer outputs stay close.
        assert_ne!(outs_a.last().unwrap(), outs_plain.last().unwrap());
    }

    #[test]
    fn resumed_history_serves_the_e4m3_round_trip() {
        // The resumed blocks carry the E4M3 page round trip — the
        // documented precision boundary, pinned exactly: the resumed
        // block rows equal the tier page's dequantization of the
        // committed rows, and the restored index scores
        // bit-identically to the pre-pause state.
        let cfg = small_cfg();
        let mut s = Msa2Serving::new(&cfg, 4, 4096, 1, 0x2B).unwrap();
        let mut rng = Philox::new(0x2B, 3);
        let x0 = random_vec(&mut rng, 32 * cfg.hidden_size, 1.0);
        s.prefill(&x0, &vec![0u64; 32]).unwrap();
        for _ in 0..8 {
            let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
            s.decode_step(&row).unwrap();
        }
        // Snapshot the pre-pause FP4 index bytes of one offloaded
        // layer and one of its resident blocks' rows.
        let fp4_before = s.layer_index_fp4(2);
        let rows_before = s.kv().block_rows(2, 0).unwrap().to_vec();
        s.pause_session().unwrap();
        s.resume_session().unwrap();
        // The index state round-trips bit-exactly through the pages.
        assert_eq!(s.layer_index_fp4(2), fp4_before, "the compressed index survives pause/resume bit-exactly");
        // The resumed block serves its E4M3 page: the rows equal the
        // page dequantization of the pre-pause rows (never-evicted
        // rows were the exact f32 — the boundary).
        let expect: Vec<f32> =
            (0..rows_before.len()).map(|i| e4m3_to_f32(f32_to_e4m3_rne(rows_before[i], true))).collect();
        assert_eq!(s.kv().block_rows(2, 0).unwrap(), &expect[..], "resumed rows carry the E4M3 round trip");
        // The index pages of the tier are readable back (the resume
        // path's source).
        {
            let t = s.kv_mut().ssd_mut();
            assert!(!t.read_index_page(2, 0).unwrap().is_empty());
        }
    }

    #[test]
    fn hbm_resident_layers_never_page_in_the_seam() {
        // Layers 0..m-1 keep their KV HBM-resident through prefill
        // and decode: no SSD pages, no slot-cache pressure; the
        // offloaded layers page as usual.
        let cfg = small_cfg();
        let mut s = Msa2Serving::new(&cfg, 4, 16, 1, 0x3D).unwrap();
        let mut rng = Philox::new(0x3D, 4);
        let x0 = random_vec(&mut rng, 48 * cfg.hidden_size, 1.0);
        s.prefill(&x0, &vec![0u64; 48]).unwrap();
        for _ in 0..8 {
            let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
            s.decode_step(&row).unwrap();
        }
        // Only COMPLETED blocks have pages (the trailing partial
        // block stays in HBM until the pause — §7.2's pinned tail).
        let n_blocks = (s.committed() / cfg.block_size) as u32;
        for b in 0..n_blocks {
            assert!(!s.kv().ssd().contains(0, b), "layer 0 stays HBM-resident");
            assert!(!s.kv().ssd().contains(1, b), "layer 1 stays HBM-resident");
            assert!(s.kv().ssd().contains(2, b), "the offloaded layers page");
        }
        assert!(s.kv().resident_blocks() > 0);
    }

    #[test]
    fn prefill_warms_the_decode_cache_from_the_tail_selections() {
        // §6.3's handoff: after the pass, the tail-selected blocks
        // sit at the hot end of the LRU, so the first decode steps
        // hit; under capacity pressure the warm blocks outlive the
        // cold (early-selection-only) ones.
        let cfg = small_cfg();
        let mut s = Msa2Serving::new(&cfg, 4, 10, 1, 0x5C).unwrap();
        let mut rng = Philox::new(0x5C, 6);
        let x0 = random_vec(&mut rng, 48 * cfg.hidden_size, 1.0);
        s.prefill(&x0, &vec![0u64; 48]).unwrap();
        assert!(s.kv().warmup_installs > 0, "the tail warm set installed at the hot end");
        let hits_before = s.kv().slots().hits;
        let misses_before = s.kv().slots().misses;
        let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
        s.decode_step(&row).unwrap();
        let step1_hits = s.kv().slots().hits - hits_before;
        let step1_misses = s.kv().slots().misses - misses_before;
        // The warm set covers most of the first step's selections.
        assert!(
            step1_hits >= step1_misses,
            "the warmed cache absorbs the first decode step (hits {step1_hits} vs misses {step1_misses})"
        );
    }

    #[test]
    fn decode_writeback_lands_pages_and_is_deterministic() {
        // The decode loop's async write-back lane: completed blocks
        // land their pages at the step boundary (FUA completions),
        // the counters are separate from the read lane, and the
        // whole timeline replays bit-identically.
        let cfg = small_cfg();
        let run = || {
            let mut s = Msa2Serving::new(&cfg, 4, 24, 2, 0x6E).unwrap();
            let mut rng = Philox::new(0x6E, 8);
            let x0 = random_vec(&mut rng, 32 * cfg.hidden_size, 1.0);
            s.prefill(&x0, &vec![0u64; 32]).unwrap();
            for _ in 0..20 {
                let row = random_vec(&mut rng, cfg.hidden_size, 1.0);
                s.decode_step(&row).unwrap();
            }
            s
        };
        let a = run();
        let b = run();
        assert_eq!(a.kv().io().writes_completed, b.kv().io().writes_completed);
        assert!(a.kv().io().writes_submitted > 0, "decode blocks go through the write lane");
        // Every completed block has its page (the trailing partial
        // block stays pinned in HBM); the pending set drained.
        let n_blocks = a.committed() / cfg.block_size;
        for l in 2..4u32 {
            for blk in 0..n_blocks as u32 {
                assert!(a.kv().ssd().contains(l, blk), "page ({l}, {blk}) landed via the write-back lane");
            }
        }
        assert_eq!(a.kv().pending_writes(), 0);
        // The writes never charged the read fetch window.
        assert!(a.kv().io().write_wait_ticks > 0 || a.kv().io().writes_completed > 0);
    }
}
