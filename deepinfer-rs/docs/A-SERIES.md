# A-series (2026-12-03): subquadratic sparse attention, hyper-connections, speculative decoding — component deep dives → file-level edits

Deep-dive + edit-map plan for the three research lanes (sparse attention,
MHC/hyper-connections, speculative decoding). Method: same as
`NEXT-UPGRADES.md` — every recommendation is tied to a concrete file-level
edit, every claim to a source (§9) or to file/line evidence in this tree.
No code was changed by this document.

**Assumption ledger (the lost-session items, reconstructed).** The A1–A6
labels and the "CSA2" name came out of a prior session whose text is
gone; this doc re-derives them from the three research areas against the
current tree state (P0/P1/P2-11, N1–N10, U1–U12, L/D/E lanes all closed in
`NEXT-UPGRADES.md` §6–§8). **CSA2 = "cascade sparse attention, generation
2"**: the elevation of the `deepinfer-dsa` cascade (thunder + cascade-conv
branches) from a single fixed layer type into a per-layer-mode system. If
the lost session meant a different expansion, the design below stands and
only the enum name moves.

| # | Item | Lane | Crate surface | Effort |
|---|---|---|---|---|
| A1 | CSA2 layer-mode sparse attention (modes, plans, retention classes) | sparse | `dsa`, `mla`, `swa`, `runtime`, `kernels` | M-L |
| A2 | LSA / neural-memory indexer seam (P2-12 activation prep) | sparse | `dsa`, `mla` | S (seam) |
| A3 | HC → mHC → xHC stream mixing (residual-stack readiness) | MHC | `runtime`, `core` | M-L |
| A4 | Parallel drafting (P-EAGLE-class) + fused block draft head | spec | `mtp`, `kernels`, `server` | M |
| A5 | Acceptance modeling v2 (per-position, per-workload depth) | spec | `mtp`, `server` | S-M |
| A6 | A-series proof battery (goldens, RULER-lite, roofline re-run) | all | `runtime`, `prof`, CI | S-M (rides all) |

---

## 0. Field snapshot (Dec 2026, what the evidence says)

| System / paper | Mechanism | Numbers that matter |
|---|---|---|
| DSA (DeepSeek-V3.2-Exp, arXiv:2509.07152) | lightning indexer (weighted-ReLU MQA logits over lightning-FP8 vectors, DeepGEMM `fp8_fp4_mqa_logits`) + top-k token selection, k=2048 | attention O(L²) → O(L·k); API prices cut 50%+ (cache-hit input $0.07→$0.028, cache-miss $0.56→$0.28, output $1.68→$0.42 per 1M); vLLM day-0 with a separate indexer K-cache beside the 656 B/token MLA cache |
| NSA (arXiv:2502.11089) | hardware-aligned, natively trainable: compressed + block-selected + sliding-window branches, gated | parity with full attention on trained lengths; the "trainable selection" precedent DSA builds on |
| MoBA (arXiv:2502.13189) | MoE-style gated block selection; deployed for Kimi long-context | seamless full↔sparse switch per layer; the layer-mode precedent |
| Kimi Linear (arXiv:2510.26692) | KDA (Gated DeltaNet with finer-grained gating, chunkwise DPLR) hybrid with MLA at 3:1 | 48B/3B-active model **outperforms full MLA**, −75% KV cache, up to 6x decode @1M ctx; kernels + vLLM open-sourced |
| Qwen3-Next | Gated DeltaNet : full attention = 3:1 hybrid | the production proof that 3:1 hybrid stacks hold quality |
| LSA (FlashMemory-DeepSeek-V4, arXiv:2606.09079) | **neural memory indexer** + lookahead sparse attention; proactive KV fetch for ultra-long context | the post-DSA generation; paper published, FlashMLA kernels not yet shipped |
| HC (arXiv:2409.19606, ICLR'25) | N parallel residual streams + learned mixing matrices | ~half the training tokens to baseline parity; reported ~1.8x faster convergence on a retrained OlMo-MoE |
| mHC (DeepSeek, Dec 2025) | manifold / **doubly-stochastic (Sinkhorn)** constraints on stream mixing; cheap two-stream variant | stabilizes HC at scale; pairs with 3:1 linear/full hybrid stacks |
| xHC (arXiv:2607.14530, NeurIPS'26) | expansion rate N as a **scaling axis** (N>4), memory scaling beyond width/depth | residual streams as a third scaling dimension |
| HC design studies (2611.05984, 2611.27193) | simplification / geometric-contraction balancing of stream mixing | the "which parts of HC matter" evidence base |
| EAGLE-3 (arXiv:2503.01840) | training-time test + multi-layer feature fusion, direct token prediction | 3.0–3.4x BS1 vs 2.4–2.7x for EAGLE-2 (reported); deployed in vLLM/SGLang |
| P-EAGLE (arXiv:2602.01469) | **parallel** multi-token drafting via a learnable shared hidden state | removes the sequential drafter bottleneck; vLLM day-0 (2026-03-13), Speculators v0.6.0 |
| Spec decoding: Performance or Illusion? (MLSys'26, arXiv:2601.11580) | measurement study, 6 workloads (SpecDecode-Bench) | verification dominates execution; acceptance varies markedly across positions/requests/workloads |

**Synthesis (the three load-bearing facts).** (1) The 2026 consensus in
subquadratic attention is **per-layer hybrid mode stacks** (3:1-class
ratios, Kimi/Qwen production evidence) — not one universal sparse mode.
(2) The residual-stream lane (mHC/xHC) is an **architecture read-out**
that inference stacks must be ready to serve (vLLM ships loop/HC-class
day-0 support as a matter of course now); it is a checkpoint property, not
an inference-time trick. (3) Speculative decoding's remaining wins are in
**drafting shape** (parallel vs sequential) and **acceptance modeling**
(per-position, per-workload), because verification is already
batch-optimal in our engine.

---

## 1. A1 — CSA2: the layer-mode sparse-attention system for `crates/dsa`

### 1.1 What exists today (evidence)

`self_layer_forward` (`crates/runtime/src/model.rs:790`) runs **every**
self layer through the same fixed path: step 4 calls
`deepinfer_dsa::indexer_forward` unconditionally (`model.rs:839`) on the
raw residual rows (`indexer_k[l]`, `model.rs:83-84`, appended at
`model.rs:826`), and step 5 folds a **global** `mscale(cfg.dsa.topk_tokens)`
(`model.rs:851`). The cross stack reads only the **last** self layer's
paged cache through the 512-row `cross_attn_window`
(`model.rs:566-574`, `model.rs:24-26`). Rollback truncates
`indexer_k` + paged caches (`model.rs:617`, `:643`). Device side:
`di_serve_thunder_logits[_mma]` + `di_serve_dot_scores` in
`crates/kernels/kernels/{dsa,serve}.cu`, graph-bucketed by `(sq, b)`.
The `swa` crate already contributes ring caches with `rollback(n)`
(`crates/swa/src/ring.rs`) and windowed causal attention
(`crates/swa/src/attention.rs`).

So the substrate for a mode system is already present; what is missing is
the **mode axis itself**.

### 1.2 The design

**Modes are read-sparsity policies over the same MLA caches.** KV rows are
always written (the cross stack and rollback depend on them); a mode
changes which rows a layer *reads* and whether the indexer runs at all.

```rust
// crates/dsa/src/mode.rs (new)
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerMode {
    /// Dense causal — no indexer, no selection, plain sm_scale.
    Full,
    /// Lightning indexer + top-k (the V3.2 default; k from the plan).
    Dsa { topk: usize },
    /// Pure windowed reads (recent `window` rows), no indexer.
    Swa { window: usize },
    /// Cascade-conv-dominant selection: indexer with the conv branch
    /// primary in the gate blend (long-range spatial prior), reduced k.
    Cascade { topk: usize },
    /// Gated block selection (MoBA-style, arXiv:2502.13189) — study mode.
    Moba { blocks: usize, keep: usize },
}

/// Per-virtual-layer plan over the self stack (LoopSpec-shaped).
pub struct LayerPlan { pub modes: Vec<LayerMode> }
```

**Selection dispatch.** `select.rs` gains per-mode strategies over the
same score matrix: `Dsa`/`Cascade` → existing `select_top_k` (Cascade
re-weights the gate blend in `gate.rs` toward the conv branch);
`Moba` → block-affinity top-k gating; `Full` → identity index set
(`0..total`); `Swa` → the trailing `window` positions. `lib.rs` gains
`mode_select(mode, scores, s_q, s_kv) -> Vec<i32>`, the single entry the
runtime calls; `indexer_forward` stays untouched (its API is the
`Dsa`/`Cascade` arm).

**The mscale rule (a real semantic decision).** `mscale(k) = 0.1·ln(k)+1`
is a *selection* correction trained into V3.2 checkpoints. Per-layer:
`Dsa`/`Cascade`/`Moba` use `mscale(k_l)` with **the layer's own** k
(today `model.rs:851` uses the global `cfg.dsa.topk_tokens` — the plan
must thread k_l); `Full`/`Swa` use the raw `sm_scale()` (no selection, no
correction). Never apply a global mscale across mixed modes.

**Retention classes (the actual KV win).** A layer's KV rows are dead
beyond a computable bound, because the only cross-stack reader is the last
self layer through a 512-row window:

```
bound(l) = max( mode_bound(l),                              // own reads
                [l == last] * (cross_attn_window
                                + runtime_backtracking_tokens) )
mode_bound: Full -> ∞; Dsa{k} with extrapolation_window w -> w
            (else ∞); Swa{w} -> w; Cascade -> as Dsa; Moba -> ∞
```

Layers with a finite bound get **ring-backed** rows (the `swa` ring with
`compress_ring_size`-class sizing, `crates/swa/src/planner.rs:17-20`)
instead of full paged retention; `Full`/unbounded layers keep paged-full.
This is where the Kimi-Linear-class "−75% KV" economics actually collect
for hybrid stacks — bounded layers' rows never accumulate. The eviction
hook is a per-layer append-time drop (rows older than `bound(l) -
headroom`), which composes with the existing prefix-cache snapshot
(snapshot only what the class retains) and P/D export (export the same
class-set). Determinism is preserved: the ring rollback path is already
exact (`swa` goldens), and paged truncate is the rollback primitive
(`model.rs:643`).

**Indexer skip.** `Full`/`Swa` layers skip step 4 entirely *and* skip
`indexer_k[l]` accumulation + snapshot/restore (`model.rs:540`,
`:692-709`) — that is both the O(total × index_dim) CPU indexer cost and
the `[len × hidden]` per-layer key-side memory.

**Checkpoint ownership (the honest contract).** The mode *stack* is a
checkpoint property: a V3.2-class DSA checkpoint has selection statistics
trained in, and you cannot flip layers to `Full` at inference without
numerical mismatch (mscale/selection are trained-in). The plan therefore
parses from `config.json` (`"layer_modes"`, or `"hybrid_ratio"` expanded
round-robin Qwen3-Next/Kimi-style, plus `"full_first": k`); the
inference-time **narrowing** knobs stay the ones DSA actually supports:
per-request `topk` override and `extrapolation_window` (mscale adjusts
analytically with k). SGLang's `dsv4` backend already sells exactly this
as "multi-ratio" serving — per-checkpoint ratios, bounded per-request
narrowing.

**Device/graph interplay.** The mode plan is checkpoint-static, so the
layer sequence inside every captured graph is fixed: no new bucket
dimension — per-layer dispatch arms inside the existing
`ServeGraphRunner` builds. `Full` prefill uses the mla crate's dense causal
prefill path (exists) instead of the `kv_all` gather +
`flash_mla_sparse_prefill` (`model.rs:873-893`); `Full` decode is the
all-indices degenerate case of `flash_mla_decode` (correct, not optimal —
a dense decode fast lane is a named follow-up, not a blocker).
`di_serve_thunder_logits`/`dot_scores` launches are skipped per `Full`/
`Swa` layer-group.

### 1.3 File-level edit map

| File | Edit | Test |
|---|---|---|
| `crates/dsa/src/mode.rs` (new) | `LayerMode`, `LayerPlan` (parse from JSON keys `layer_modes`/`hybrid_ratio`/`full_first`, `validate`, `mode_bound`) | parse goldens (3:1 expansion, `full_first`), validation errors, `MAX_MODES` DoS guard |
| `crates/dsa/src/select.rs` | `mode_select` dispatch; `block_gate_indices` (Moba arm) | Moba arm vs brute-force block gating; `Full`/`Swa` identity/window goldens |
| `crates/dsa/src/gate.rs` | Cascade re-weighting knob (conv-primary blend) | blend monotonicity + `-inf` propagation unchanged |
| `crates/dsa/src/lib.rs` | re-export the mode API; `select_top_k` stays | crate docs |
| `crates/runtime/src/config.rs` | `ModelConfig.layer_plan: LayerPlan` (default = all-`Dsa{cfg.dsa.topk_tokens}`, bit-identical to today) + JSON parse + validate (last-layer cross-reader bound always ≥ window+backtrack) | empty-config == today's behavior golden |
| `crates/runtime/src/model.rs` | `self_layer_forward(cfg, mode, …)`: per-mode step-4/5 dispatch (skip indexer for Full/Swa; `mscale(k_l)` per layer; Full→dense paths); `indexer_k` skip for unindexed layers; append-time retention eviction | mixed-plan == hand-configured single-mode layers (manual-equivalence golden); rollback over mode boundaries; determinism props |
| `crates/runtime/src/device_model.rs`, `serve.rs` | per-mode dispatch arms in graph builds; thunder/dot-score launch skip for Full/Swa groups; retention classes feed the paged pools (per-layer page budgets) | graph-capture tests per mode-group; pool-budget assertions |
| `crates/swa/src/planner.rs` | `layer_retention_bounds(cfg, plan) -> Vec<Bound>` (the §1.2 formula; reuses `runtime_backtracking_tokens`/`compress_ring_size`) | bound-table goldens incl. last-layer cross-reader case |
| `crates/swa/src/ring.rs` | ring-backed retention arm for bounded classes (sizing from bounds) | ring-vs-paged-full bit-identity when bound ≥ seq_len (the safety golden); rollback parity |
| `crates/kernels/kernels/{dsa,serve}.cu`, `crates/kernels/src/{dsa,serve}.rs` | mode-conditional launcher arms (skip-flags as static graph structure, not launch args — graph-safety rule) | compile gate (`scripts/check-cuda.py`) + device goldens |
| `crates/server/src/config.rs` | per-request narrowing knobs: `spec`-style `topk` / `extrapolation_window` overrides (bounded, rejected if > checkpoint k) | narrowing validation + mscale(k′) parity |
| `docs/GPU.md`, `README.md` | mode matrix + retention-class section | — |

**Effort M-L. Expected**: bounded-mode stacks collect Kimi-Linear-class
KV economics (their evidence: −75% KV, 6x decode @1M for 3:1 KDA:MLA; our
`Swa`/windowed classes are the analogous bounded readers); `Full` layers
drop the indexer entirely; mscale correctness per layer is a
quality-of-inference fix for any future hybrid checkpoint.

---

## 2. A2 — LSA / neural-memory indexer seam (P2-12, now with a paper)

FlashMemory-DeepSeek-V4 (arXiv:2606.09079) published **Lookahead Sparse
Attention**: a *neural memory indexer* + proactive KV fetch for
ultra-long context. `NEXT-UPGRADES.md` P2-12 gates activation on
published kernels (FlashMLA hasn't shipped them — the 2026.09.30 release
carries V4.1 formats + Blackwell retarget only). So A2 is a **seam**, not
a port:

- `crates/dsa/src/lib.rs`: extract `trait TopKIndexer { fn select(&self,
  cfg, q_hidden, k_rows, s_q, s_kv) -> Result<Vec<i32>> }` with the
  lightning indexer (thunder+conv+gate+select, unchanged math) as the
  only impl; `indexer_forward` becomes the trait's convenience wrapper.
  Zero behavioral delta — a pure re-formation with a golden pinning
  `trait call == indexer_forward`.
- `crates/dsa/src/lsa.rs` (new, stub): the paper-cited shape — indexer
  over a *neural memory* state + lookahead fetch returns positions
  **before** they are paged in; `#[cfg(test)]`-only skeleton, landing
  gated on FlashMLA LSA kernels.
- `crates/mla/src/cache.rs`: `fetch_hook` seam — the LSA pattern is
  *proactive* paging, so the paged cache needs an extension point where a
  missing page is produced on demand (today pages are written, never
  fetched). No caller in-tree yet.
- `crates/runtime/src/model.rs`: the trait object at the step-4 call site
  (`model.rs:839`) — a two-line change once the trait exists.
- `docs/GPU.md` watchlist: P2-12 upgraded from "no paper" to "paper
  published, kernels pending, seam landed".

**Effort S. Expected**: zero today; turns a future LSA bring-up from a
cross-cutting retrofit into a single impl + kernel pair.

---

## 3. A3 — HC → mHC → xHC: stream mixing for the runtime stack

### 3.1 The lane, read for inference people

HC (arXiv:2409.19606) expands the residual stream into N parallel streams
with learned per-layer mixing matrices (~half the training tokens to
baseline parity; reported ~1.8x faster convergence on a retrained
OlMo-MoE). mHC (DeepSeek, Dec 2025) constrains the stream-mixing matrices
to a manifold — doubly-stochastic via Sinkhorn projection at train time —
which is what stabilizes it at scale, with a cheap two-stream variant.
xHC (arXiv:2607.14530) shows the expansion rate N is a genuine *scaling
axis* beyond the usual N ≤ 4. Design-study papers (2611.05984,
2611.27193) simplify/balance the formulation. What this means for an
inference engine: **the Sinkhorn part never runs at inference** — streams
and mixing matrices are checkpoint weights; serving cost is N× activation
memory plus per-layer [N×(N+1)] mixing matmuls.

### 3.2 The port (vLLM-day-0-style readiness, L1-shaped)

- `crates/runtime/src/config.rs`: `StreamSpec { n_streams: usize (1..=4,
  default 1), token_wise: bool }` + JSON keys (`"hc_streams"`,
  `"hc_token_wise"`), parsed and validated like `LoopSpec`
  (config.rs:50-128). `n_streams == 1` must be the bit-identity default.
- `crates/runtime/src/model.rs`: the residual `h_in`/`h_out` planes
  become `[N][hidden]`; each layer forward reads a dense readout
  `r = Σ_n c[n]·x[n]` (pre-layer mix row), runs the layer, then applies
  the stored mixing matrix to (streams, layer_out) — dynamic-HC shape.
  Interplay pins: mix matrices are **stored-layer-indexed**
  (`LoopSpec::stored_layer` applies to looped cores exactly like weights
  do today); per-pass KV planes (L2) are orthogonal (streams live in the
  residual lane, KV planes in the attention lane).
- `crates/runtime/src/weights.rs` + `loader.rs`: per-layer
  `hc_mix_{pre,post}` tensors (+ the tiny per-token head iff
  `token_wise`, evaluated in fixed order — determinism rule); synthetic
  checkpoint round-trip like L1's.
- Device: serve workspaces get N activation planes (graph-static, no
  bucket change); memory math documented (N=2 doubles activation DRAM in
  graphs — the honest cost of the axis; xHC's claim is it *buys* capacity
  at train time, at inference it *costs* footprint — hence env-gated,
  default 1).
- Goldens: `StreamSpec{n:1} == plain` bit-identity; looped×streamed
  stored-layer mapping; fixed-order accumulation props.

### 3.3 File-level edit map

| File | Edit |
|---|---|
| `crates/runtime/src/config.rs` | `StreamSpec` + parse/validate + `MAX_STREAMS = 4` |
| `crates/runtime/src/model.rs` | stream planes, readout/mix application, stored-layer mix mapping, token-wise head eval |
| `crates/runtime/src/{weights,loader}.rs` | mix tensors, synthetic round-trip |
| `crates/runtime/src/device_model.rs` + `serve.rs` | N-plane workspaces, graph-static mix launches |
| `crates/core` (nothing) | no core change — mixing is model-level math |
| `docs/GPU.md` | stream-plane memory math + the "readiness, not a current-model win" framing |

**Effort M-L. Expected**: zero on today's checkpoints (V4.1-Flash has no
HC weights); it converts an mHC/xHC checkpoint from "cannot serve" to
"day-0", which is the pattern that mattered for looped models (vLLM
shipped L1-shaped support before GLM-5.4-class models landed).

**Scope calls (do not build):** no Sinkhorn, no training-side machinery;
no mHC-SSM stream-specialized adapters (arXiv:2605.08300 — no SSM layers
in this engine; KDA-class linear layers stay behind the tessera bridge
until a KDA-family checkpoint becomes the primary target); xHC N > 4
capped by `MAX_STREAMS`.

---

## 4. A4 — Speculative decoding tier 2: parallel drafting + fused block head

Where DSpark stands (closed per P0-3): confidence scheduling,
`verify_greedy_blockwise`, greedy-draft mode, fused draft pick, adaptive
depth, draft KV kept out of the radix tree. The two remaining lever
families, in evidence order:

**Parallel drafting (P-EAGLE-class, arXiv:2602.01469).** The sequential
NEXTN chain (`mtp/src/draft.rs` — `DraftModel::draft_step` is
inherently one-token-at-a-time) is the drafter-side bottleneck P-EAGLE
removes: a learnable shared hidden state proposes k tokens in **one**
pass. Port shape:

- `mtp/src/draft.rs`: extend the trait with
  `draft_parallel(anchor_token, anchor_hidden, k) -> Vec<DraftToken>`
  (default impl = k × `draft_step`, preserving chain semantics and
  trait-object compatibility); `mtp/src/parallel.rs` (new):
  `ParallelDraftHead` — shared-state + k parallel token heads (P-EAGLE
  shape), weights schema + `from_config` for goldens.
- `runtime/src/loader.rs`: optional `mtp_parallel_head` tensors.
- `server/src/spec.rs` + `config.rs`: `spec_drafter = chain | parallel |
  block` (enum today holds chain|block) behind
  `DEEPINFER_SPEC_DRAFT_MODE`.
- Verification side: **no change** — `verify_greedy[_blockwise]`,
  `verify_stochastic` and the slim device path already consume arbitrary
  draft-row sets; the varlen planner (U7) is width-invariant.

Invariants to pin precisely (this is the honest part): parallel drafts
are *less conditioned* → per-token acceptance drops; the win is fewer
sequential drafter passes (their vLLM day-0 post reports net wins;
ours get measured, not assumed). Greedy parity holds **per draft
source** — spec(ON) == spec(OFF) for the *same* drafter — and parallel ≠
chain outputs (different proposals), so the parity golden is per-mode,
never cross-mode.

**Fused block draft head (D1's named follow-up).** `mtp/src/block.rs`
drafts host-side today; the device follow-up is one launch for the k-row
GEMV batch (`hidden × W_embᵀ` per row) + fused argmax — the
`draft_step_fused`/`di_draft_pick` pattern extended to the block shape:
`kernels/kernels/serve.cu` + `kernels/src/serve.rs`
(`di_draft_block_kernel`), engine routing in `server/src/engine.rs`
spec_round. Rides the existing verify graphs (`sq = draft_len` buckets).

**Effort M. Expected**: drafter-pass count 5 → ~2 per round at the same
billed width; block-head fusion removes the host GEMV loop per round.

---

## 5. A5 — Acceptance modeling v2: per-position, per-workload

The MLSys'26 measurement paper (arXiv:2601.11580) states what our
telemetry already half-knows: verification dominates execution (we
batch it — solved), and **acceptance length varies markedly across
token positions, requests, and workloads** (we collapse all of that into
one scalar EMA). We already compute per-position prefix-product
predicted rates (U10: `mtp/src/verify.rs::predicted_accept_rates`) and
expose the weighted average — the v2 controller uses the shape, not
the mean:

- `server/src/engine.rs`: depth controller v2 — per-request draft cap =
  `longest prefix p where predicted_rate[p] ≥ τ` from the *previous*
  round's curve (no extra forwards), bounded by `spec_draft_len`;
  the single-EMA rule (`round(ema·(depth+1))−1`) becomes the fallback
  when no curve exists (first round). Billing stays the configured
  depth+1 rows (conservative contract unchanged).
- Cohort fingerprints: bucket requests by observed acceptance profile
  (copy-heavy / code / creative) into per-cohort default depths;
  `server/src/metrics.rs` gains
  `deepinfer_spec_accept_position_bucket` histograms (U10+ per-slot
  counters land here).
- `server/examples/bench_serving.rs`: SpecDecode-Bench-inspired workload
  suite (RAG-copy, arithmetic, code-completion, summarization,
  multi-turn, open-ended) reporting tokens/s per billed row — the
  workload-sensitivity page the MLSys paper shows every engine needs.

**Effort S-M. Expected**: rejects the draft where the curve says it will
be rejected anyway — the MLSys paper's core finding is that most of the
loss is drafting into positions that never accept; measured, not
assumed, via the bench suite.

---

## 6. A6 — The A-series proof battery

Every item lands with the house contract; A6 is the shared battery plus
the eval lane the whole series needs:

- `crates/runtime/examples/golden_run.rs` entries:
  (a) A1 mixed-plan == hand-configured manual-equivalence;
  (b) retention-class safety: ring-backed bounded layer ≡ paged-full
  output when bound ≥ seq_len (bit-identity);
  (c) A3 `StreamSpec{n:1}` == plain stack;
  (d) A4 per-source greedy parity (chain and parallel, each spec(ON) ==
  spec(OFF));
  (e) mode-conditional indexer skip (Full layer never touches
  `indexer_k`).
- `crates/runtime/examples/ruler_lite.rs` (new): RULER-class synthetic
  long-context probes (needle/multi-needle at depths, variable tracking,
  aggregation, KV-copy) runnable on tiny configs in CI and on real
  checkpoints manually — the quality leg for every mode mix; plus a
  hybrid-ratio sweep mode (1:0, 3:1, 1:1 vs full) printing the
  quality/VRAM/tokens-per-second page.
- `scripts/proofline/` re-run: layer-mode mixes move both floors
  (Full-heavy plans raise prefill compute; bounded classes cut decode
  KV traffic) — the roofline ledger gets a per-plan template.
- `scripts/check-cuda.py`: the new kernel variants join the offline
  compile gate; CI lanes (fmt / clippy -D warnings / tests / gate)
  unchanged.

---

## 7. What this series deliberately does NOT build

1. **No Moba production mode** — study-only arm; no checkpoint asks for it.
2. **No LSA implementation** — seam only (kernels unpublished).
3. **No Sinkhorn / token-wise training machinery** — inference repo.
4. **No KDA/linear-layer native path** — tessera's lane (any-model
   bridge) until a KDA-family checkpoint is the primary target.
5. **No EAGLE-3 out-of-family drafter** — P-EAGLE's shape fits the
   existing `TokenEngine` surface (the P2-14 note); EAGLE-3's
   training-time-test objective is a train-side recipe, not portable.
6. **No dense-decode fast lane** before a Full-mode checkpoint exists —
   the all-indices degenerate path is correct; optimize on evidence.
7. **xHC N > 4 planes** — capped (`MAX_STREAMS`), memory math first.

## 8. Order and the one recommendation

A1 → (A6 rides every item) → A4 → A5 → A3 → A2. A1 is the flagship: it is
the only item that changes what checkpoints we can serve *and* collects
KV economics on existing bounded-reader layers, and every other item
(draft graphs, acceptance curves, eval lanes) composes with its mode
axis. A4/A5 are the spec wins that build on the already-strong DSpark
base. A3 is readiness for a checkpoint family that will arrive (the
looped-models precedent says day-0 support is the differentiator), and
A2 is a two-day seam that de-risks the post-DSA generation.

House contract on every item: CPU goldens, auto-skipping device goldens,
`golden_run --record/--verify` entries, 0-warning clippy, docs sync.

## 8b. Implementation status (2026-12-03, landed this pass)

Landed (CPU side; house tests inline, goldens pending a `cargo test` run —
no Rust toolchain in this environment):

- **A1 (core)**: `crates/dsa/src/mode.rs` (new: `LayerMode`, `LayerPlan`,
  parse from `layer_modes`/`hybrid_ratio`+`full_first`, `validate`,
  `mode_bound`, `retention_bounds`, `narrow`, `CASCADE_MIX_EXPONENT`);
  `select.rs` `mode_select` + `block_gate_indices` (Moba arm vs brute
  force); `gate.rs` `gate_and_combine_exponent` (Cascade knob, e=1
  bit-identical); `lib.rs` `indexer_scores` split (scores stage) +
  re-exports; `runtime/config.rs` `ModelConfig.layer_plan` (default =
  all-Dsa, bit-identical; last-layer cross-reader bound rule);
  `runtime/model.rs` per-mode step-4/5 dispatch: indexer skip for
  Full/Swa (incl. `indexer_k` skip), per-layer `mscale(k_l)`, Full
  prefill → `flash_mla_dense_prefill`, Swa → trailing-window index
  sets. Retention classes: `LayerPlan::retention_bounds` implements the
  §1.2 formula (placed in `dsa` rather than `swa/planner.rs` to avoid a
  new crate dependency edge; `swa`'s
  `runtime_backtracking_tokens` feeds its `backtracking` parameter).
- **A2 (seam)**: `TopKIndexer` trait (`scores_ex`/`select`) on the
  lightning weights (`trait call == indexer_forward` golden);
  `dsa/src/lsa.rs` paper-cited stub; `mla/src/cache.rs` `FetchHook` +
  `set_fetch_hook`/`take_fetch_hook`/`row_f32_fetch` (rows produced on
  demand, no in-tree caller); runtime step-4 goes through the trait.
- **A3 (readiness)**: `runtime/config.rs` `StreamSpec`
  (`hc_streams`/`hc_token_wise`, `MAX_STREAMS = 4`, parse+validate);
  `runtime/src/hc.rs` (new): the `[N×N]` pre-mix readout + `[N×(N+1)]`
  post-mix update math, `HcMix::identity(1)` == vanilla-residual
  bit-identity golden, stored-layer mapping. `DeepSeekModel::from_parts`
  refuses `n_streams > 1` until the stream planes land (no silent
  wrong-serving).
- **A4**: `DraftModel::draft_parallel` trait method (default = k ×
  `draft_step`, chain-semantics golden); `mtp/src/parallel.rs` (new):
  `ParallelDraftHead` (shared trunk = `MtpWeights::forward_shared`, k
  per-position heads, `propose_k` one-pass); `MtpWeights::forward_shared`
  split (bit-identical); runtime attach path
  (`set_parallel_drafter`/`draft_parallel`) + `ModelWeights.parallel_drafter`.
- **A5**: `mtp::curve_depth` (prefix threshold over the per-position
  curve) + tests; `server/engine.rs` depth controller v2: per-request
  `spec_curve` from the previous round's `predicted_accept_rates`, cap =
  longest prefix with rate ≥ `SPEC_CURVE_TAU` (0.5), EMA rule as the
  no-curve fallback, billing contract unchanged.
- **A6**: the battery rides inline — model-level goldens:
  `default_layer_plan_is_bit_identical_to_all_dsa`,
  `full_layer_equals_wide_swa_and_skips_the_indexer`,
  `mixed_plan_deterministic_and_rollback_exact`,
  `cascade_mode_changes_selection_deterministically`,
  `moba_study_mode_runs_deterministically`,
  `parallel_drafter_attaches_and_proposes`,
  `hc_stream_planes_are_refused_at_construction`; dsa-level: plan parse
  goldens, `mode_select` invariants (property), Moba vs brute force;
  mtp-level: trait-default chain golden, one-pass validity.

Named follow-ups (the device side, deliberately not blind-written):
`device_model.rs`/`serve.rs` per-mode graph arms + launcher skip for
Full/Swa groups; paged-pool retention budgets + ring-backed arms
(`swa/ring.rs`); `.cu` mode-conditional launchers; server
`SpecDrafterChoice::Parallel` routing (the engine enum change needs an
exhaustive-match pass under cargo); loader `mtp_parallel_head` tensors;
`golden_run` entries + `ruler_lite.rs` (compile-checked examples need the
toolchain); HC stream-plane wiring in `forward_tokens` + loader mix
tensors; metrics position buckets + bench workload suite.

## 9. Source register

- DSA / DeepSeek-V3.2-Exp — arXiv:2509.07152; vLLM day-0 post
  (vllm.ai/blog/2025-09-29-deepseek-v3-2); HF transformers V3.2 docs;
  Raschka, "A Technical Tour of the DeepSeek Models from V3 to V3.2"
  (DSA mechanism, O(L·k), top-2048)
- NSA — arXiv:2502.11089; MoBA — arXiv:2502.13189 (+ OpenReview PDF,
  block-gate equations)
- Kimi Linear (KDA) — arXiv:2510.26692 + MoonshotAI/Kimi-Linear
  (−75% KV, 6x decode @1M, 3:1 KDA:MLA)
- Qwen3-Next — qwen.ai blog; Raschka "Beyond Standard LLMs" (3:1 GDN:full)
- LSA — FlashMemory-DeepSeek-V4, arXiv:2606.09079
- HC — arXiv:2409.19606 (ICLR'25); mHC (DeepSeek, Dec 2025, doubly-
  stochastic/Sinkhorn stream mixing; two-stream variant; 3:1 pairing —
  `docs/RESEARCH-DIFFUSION-LATE-2026.md`); xHC — arXiv:2607.14530
  (NeurIPS'26) + aHapBean/xHC; HC design studies — arXiv:2611.05984,
  arXiv:2611.27193; mHC-SSM — arXiv:2605.08300
- EAGLE-3 — arXiv:2503.01840 (speedup figures as reported by
  blog.prompt20.com); P-EAGLE — arXiv:2602.01469, vLLM blog
  (2026-03-13), RedHat/Speculators v0.6.0, AWS SageMaker guide
- Speculative decoding measurement — "Performance or Illusion?",
  MLSys'26 (arXiv:2601.11580) + specdecode-bench.github.io
- In-tree: `docs/NEXT-UPGRADES.md` (P/N/U/L/D series, market matrix),
  `docs/GAP-ANALYSIS.md`, `docs/GPU.md`, `crates/{dsa,mla,swa,mtp}`
  sources (line evidence in §1.1)
