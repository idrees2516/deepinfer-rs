# Next upgrades: research report and editing plan (2026-11)

Grounding for the next implementation phases. Sources: SGLang
v0.5.21–v0.5.23 release notes (Oct–Nov 2026) and the 2026-Q2/Q4
roadmaps, vLLM V1 architecture blog + v0.18 docs, FlashMLA and
DeepGEMM repositories (Sept–Oct 2026 updates), FlashInfer v0.7.4
release highlights, NVIDIA Wide-EP/NVL72 and NVFP4 material,
LMCache/Mooncake tech reports, DistServe retrospective, and the 2026
speculative-decoding literature (MLSys 2026). Every recommendation
below is tied to a concrete file-level edit in this repository.

---

## 1. Where the market is (Nov 2026)

| System | Version | Position |
|---|---|---|
| SGLang | v0.5.23 (Nov 2, 2026) | DeepSeek-V4.1-Flash reference stack: megakernel/monokernel low-latency mode, breakable prefill CUDA graphs, Rust-core prefix cache, DSpark markov drafts, HiCache L3, Paged Experts, elastic EP, TPU7x |
| vLLM | v0.18 (V1 engine) | Async scheduling (CPU schedules step N+1 under step N's GPU work), zero-overhead hash-chain prefix caching, piecewise CUDA graphs, FlashInfer as default Blackwell attention backend, NIXL/Mooncake/LMCache P/D connectors |
| TensorRT-LLM | 1.0 | PyTorch-based stable architecture, Blackwell "model-specific + agentic-workload" optimizations |
| FlashMLA | 2026.09.30 | **Blackwell-only** (Hopper support removed): sparse prefill 1350 TF, sparse decode 1024 TF on B200 (CUDA 13.3), fused norm-RoPE-attn-RoPE-cast 1460/950 TF, V4.1 cache formats (FP8 528 B e4m3+UE8M0, FP4 288 B e2m1+E4M3 scales), Ascend 950 port |
| FlashInfer | v0.7.4 (Nov 10, 2026) | DeepSeek-V4 support, **batch-invariant mode for GEMMs and quantizers on Blackwell and Rubin**, is SGLang/vLLM's Blackwell attention backend |
| FlashAttention-4 | Apr 2026 | Redesigned async pipeline for Blackwell (softmax interleaved with MMA, TMA-driven), the attention reference for dense heads |

Three industry-wide currents matter to us:

1. **The stack is collapsing into fewer, bigger kernels and more
   graphs.** SGLang's headline decode win (44% on GB300, 75% on
   MI350X) is a *fused persistent megakernel*; its prefill win
   (+33–37% saturated) is *breakable prefill CUDA graphs* replayed at
   any context length.
2. **KV is becoming hierarchical and disaggregated.** LMCache
   (CPU/SSD tiers, 101-citation tech report), Mooncake Store, SGLang
   HiCache L3, vLLM connectors — the radix/page cache is the substrate
   that P/D transfer builds on.
3. **The control plane is moving to Rust.** SGLang's prefix cache now
   runs on a Rust core by default, with an RFC for a native Rust gRPC
   server and a gradual scheduler/Rust migration. We are already
   there; our advantage is a *zero-dependency, single-process* core.

DeepSeek's own line: V4.1-Flash runs the DSA family (lightning
indexer + sparse attention + SWA cross layers) on FlashMLA V4.1
formats — exactly the layouts our engine implements — and the
FlashMemory/LSA report sketches a *neural memory indexer* beyond DSA
(watch item, not actionable yet).

---

## 2. Gap matrix (us vs the market)

| Capability | vLLM v0.18 | SGLang v0.5.23 | deepinfer-rs today | Verdict |
|---|---|---|---|---|
| Prefix caching | hash-chain, <1% overhead | radix (Rust core) | **CPU snapshots + GPU block-radix page sharing** (just landed) | parity on GPU; see P1-6 for hierarchy |
| Continuous batching + chunked prefill | yes | yes + mixed-chunk | yes (`scheduler`) | parity |
| CUDA-graph decode | piecewise | full + breakable | **single-sequence decode graph only** | gap → P0-2 |
| CUDA-graph prefill | piecewise | breakable, any length, +33-37% | **none** | gap → P0-2 |
| Speculative decoding | EAGLE-3, NGPUhead | DSpark markov heads, draft graph tails, block verify, per-request adaptive | DSpark host-drafted, batched verify+rollback, adaptive depth | partial → P0-3 |
| Sampling location | on-device (V1) | on-device | **host, full-vocab logits readback per step** | gap → P0-1 (largest single win) |
| CPU-GPU overlap | async scheduler (V1) | overlap scheduler | coordinator/engine threads, but engine blocks on GPU each step | partial → P0-5 |
| Weight quant | FP8, NVFP4 (cutlass) | FP8, NVFP4, MXFP4/8 (MegaMoE) | FP8 block-scale (tcgen05 path) | gap → P0-4 (NVFP4) |
| KV formats | FP8, (FP4 via FlashMLA) | FP8/FP4 V4.1 | **FP8 528 B / FP4 288 B V4.1** ✓ | parity |
| Attention kernels | FlashInfer/FA4 | FlashInfer/FA4/TRT | cp.async 3-stage pipelined KV walk (bit-identical) + vectorized DSA scores | parity → P1-8 **done** |
| MoE comms | DeepEP v2, Mooncake EP | DeepEP v2, MegaMoE, wide-EP + EPLB | symmetric-buffer LL EP + **fused heap-resident masked GEMM + completion-table combine + EPLB routing** | parity → P1-9 **done** |
| Hierarchical KV (host/SSD tier) | LMCache/Mooncake connectors | HiCache L2/L3 native | none | gap → P1-6 |
| P/D disaggregation | NIXL/Mooncake | NIXL, on-the-fly role switch | **`deepinfer-pd` + roles + on-the-fly streaming (per-connection shippers) + multi-peer routing with re-route** (see docs/PD.md) | parity (GPUDirect-class transport is the remaining gap) |
| LoRA | yes | on quantized MoE (FP8/NVFP4) | none | P2 |
| Batch invariance | (deterministic modes) | DeepEP-v2 BF16 batch-invariant | deterministic by construction (fixed trees/launches) | document + pin → P2 |
| Structured output | xgrammar | xgrammar + others | EBNF→DFA, byte-safe, in-house | parity |
| Load speed | — | InstantTensor (10x) | safetensors mmap | P1-10 |

---

## 3. Priority plan (specific edits)

### P0-1 Device-side sampling + slim readback (largest single win)

**Why.** `serve_decode_out` synchronizes and reads back
`[B, vocab]` f32 logits **and** `[B, hidden]` per step, then samples
on the host (`deepinfer-sampler` at the server layer). At
DeepSeek vocab (≈129k) that is ~516 KB/seq/step of D2H plus a full
host sync — the engine thread cannot overlap anything. vLLM V1's
sampler runs on device; its async scheduler exists *because* the
per-step host dependency is gone.

**Edit.**
- `crates/cutile/src/kernels/sampler.rs` already has
  `argmax_blocks`/`argmax_final`: add `sample_topp`
  (temperature + top-k/top-p, single-block kernel per row, seeded by
  the per-sequence `seq_seed` we already thread through the
  sampler crate).
- `crates/runtime/src/serve.rs`: new
  `serve_decode_sampled(batch, params) -> Vec<SampledTok>` that (a)
  launches the serve forward as today, (b) launches the device
  sampler on `ws.logits`, (c) reads back only `[B]` token ids plus
  the spec-anchor hidden rows (keep hidden readback — MTP drafting
  is host-side today; 28 KB/seq is fine), (d) syncs once on an
  event, not the full stream.
- `crates/server/src/engine.rs` `execute()`: plain-decode slots use
  `serve_decode_sampled`; only grammar-constrained and spec requests
  take the logits path (grammar masking stays host-side — same
  fallback split vLLM/SGLang use).
- Metrics: `decode` path bytes-readback drops ~130x at production
  vocab.

**Effort**: M. **Expected**: removes the dominant per-step stall;
multi-ms savings per step at real vocab, prerequisite for P0-5.

### P0-2 Prefill/verify CUDA-graph capture (breakable graphs)

**Why.** Every `di_serve_*` kernel already obeys the graph-safety
rule (no varying scalar as kernel argument; per-slot geometry from
device cells) — we capture *decode* only. SGLang replays prefill
graphs at any context length ("breakable", +33–37% saturated
prefill on GB300; MLA prefill capture default = 8192-token chunks).

**Edit.**
- `crates/runtime/src/device_model.rs`: generalize
  `enable_decode_graph` into a `ServeGraphRunner` with two modes:
  decode (existing) and prefill buckets {512, 1024, 2048, 4096,
  8192} tokens (our `SERVE_CHUNK` chunking already aligns).
  "Breakable" here is natural for us: the chunked forward is a
  fixed launch sequence once `sq` is bucketed — pad the tail chunk
  and mask (the `active` cell flag already supports it).
- `crates/runtime/src/serve.rs` `serve_chunk_rows`: take the graph
  path when `sq` matches a bucket and `B == 1`; keep eager fallback
  (mixed batches, first chunk).
- Rollback interplay is already safe: graphs re-read the position
  cell each replay, and page tables live in device buffers the
  kernels indirection through (`tbl[r/64]`).
- Verify-path capture: SGLang captures draft-extend graphs for spec
  (1.5x decode at BS1) — same runner, `sq = draft_len` buckets.

**Effort**: M-L. **Expected**: +20–40% prefill throughput on
GB300-class; removes ~hundreds of launches per chunk.

### P0-3 DSpark to SGLang-v0.5.23 level

**Why.** Their Nov-2026 stack: draft CUDA-graph tail (drafting inside
the graph), fused draft sampling (`MarkovSampleStep` = one op for
add+sample+pick), greedy-draft mode (argmax accepted as one-hot),
block verification (verify per 64-token block), and "keep the DSpark
draft SWA out of the radix tree" (we already never insert
verify-chunk blocks — same insight, our tests pin it).

**Edit.**
- `crates/mtp/src/draft.rs`: `MarkovSampleStep` equivalent = a tiny
  cutile kernel doing embedding-dot + temperature sample in one
  launch (draft step is GEMV-shaped: `hidden × W_embᵀ`), replacing
  the host dot product; keep host fallback.
- `crates/server/src/spec.rs`: greedy-draft mode
  (`DEEPINFER_SERVER_SPEC_GREEDY=1`) — argmax proposal accepted as
  one-hot in verification (their `SGLANG_DSPARK_USE_GREEDY`).
- Block verification: `crates/mtp/src/verify.rs` gains a
  `verify_blockwise` that verifies at 64-token granularity inside
  one forward — pairs with P0-2's prefill buckets (chain length ==
  bucket → one graph replay).
- Anchor plumbing: keep the hidden readback from P0-1 (that is
  exactly their "capture aux hidden states on the target" item).

**Effort**: M. **Expected**: their measured wins for the same
components are 1.5x BS1 decode (draft graphs) and fused-sampling
overhead removal; our adaptive-depth controller already matches
their "adaptive spec configs".

### P0-4 NVFP4 weights on the tcgen05 path

**Why.** tcgen05 `mxf8f6f4.block_scale` takes fp4 (e2m1) operands
natively; FlashMLA V4.1's FP4 KV is e2m1 + **E4M3** scales (288 B) —
note the scale dtype differs from the FP8 path's UE8M0. NVIDIA
reports 2–2.3x throughput at iso-accuracy for NVFP4 GEMMs; SGLang
runs NVFP4/MXFP4 experts through MegaMoE; our GEMM already does
e4m3+UE8M0 on SM100.

**Edit.**
- `crates/kernels/kernels/gemm_sm100.cu`: add an e2m1 variant of
  the tcgen05 path (decode nibble pairs, E4M3 scale factors in
  Tensor Memory instead of packed UE8M0 x4) — the TMA swizzle and
  warp-specialization structure carries over.
- `crates/core/src/format.rs` + `crates/fp8/src/lib.rs`: e2m1
  codec exists (FP4 KV); add the NVFP4 weight layout
  (16-element blocks, e4m3 scales, 32-lane replication for
  mxf8f6f4).
- `crates/runtime/src/loader.rs` + `weights.rs`: NVFP4 quantize-on-
  load (like today's FP8 path) behind `Precision::Nvfp4`;
  DEEPINFER_PRECISION=nvfp4.
- MoE first (routed experts dominate FLOPs), dense GEMMs second.

**Effort**: L. **Expected**: ~2x MoE GEMM throughput at 4-bit
weights; halves weight memory vs FP8.

### P0-5 Async step loop in the engine thread

**Why.** vLLM V1's async scheduler prepares step N+1 while step N
runs on GPU; SGLang's overlap scheduler does the same and their
Q2-26 roadmap item is "hide CPU overhead … for all cases". Our
coordinator already runs concurrently, but `execute()` serializes:
launch → sync → readback → sample → respond.

**Edit.** After P0-1 (device sampling) this becomes tractable:
- `crates/server/src/engine.rs`: split `execute()` into
  `launch(plan) -> StepHandle` and `complete(handle) -> results`;
  keep one step of lookahead: launch N+1's forward before
  consuming N's outputs (double-buffered `ws.logits`-equivalents —
  the serve workspace is single, so add a second `ServeWs`-lite
  output region or ping-pong the logits buffer).
- Event-based readback: record an event after the sampler kernel;
  `complete()` waits on the event (not `stream.synchronize()`).
- The scheduler's optimistic prefill commit (already present at the
  coordinator) plus this change gives the full vLLM-V1 shape.

**Effort**: M. **Expected**: hides 100% of host sampling/queueing
under GPU time at high batch; the last big throughput lever in the
single-process path.

---

### P1-6 Hierarchical KV cache (host-memory L2 for the radix tree)

**Why.** LMCache tech report (101 citations) and Mooncake: extending
the cache across GPU→DRAM→SSD multiplies hit rates for agentic and
multi-tenant workloads; SGLang made "hierarchical cache + hybrid
attention" a *native* feature (HiCache L3 file storage, HiSparse
CPU-memory KV with spec support). Our new GPU block-radix tree is
already page-granular — the right substrate.

**Edit.**
- `crates/runtime/src/prefix_cache.rs`: eviction gains a *spill*
  hook: instead of dropping an LRU leaf, serialize its page bytes +
  k_sf + rings to a host-side arena (`Vec<u8>` slots, LRU-bounded by
  a byte budget) keyed by the node's chained hash; the tree keeps a
  "cold" tombstone pointing at the host slot.
- `serve_prefix_restore`: a miss in VRAM checks the host tier, then
  page-ins (H2D copies into fresh pages, rings restored) before the
  suffix prefill — TTFT still beats a cold prefill by far.
- Page-out traffic is one contiguous copy per pool page
  (page-granular, exactly what Mooncake/NIXL transfer looks like —
  this is also the groundwork for P2-11).
- Config: `DEEPINFER_PREFIX_L2_BYTES` (default 25% of the token
  budget's footprint).

**Effort**: M. **Expected**: LMCache-class hit-rate gains for
long-horizon agents (their number: up to 3x throughput on
cache-heavy workloads).

### P1-7 Persistent megakernel decode (low-latency mode) — IMPLEMENTED (phase 1, Nov 2026)

**Why.** SGLang v0.5.23: NVIDIA megakernel / AMD monokernel plugins
run DeepSeek-V4.1-Flash decode as fused persistent kernels — 44%
faster single-user decode on GB300, 75% on MI350X. Our decode step
is ~5 launches × n_self layers + MoE — CUDA graphs amortize the
launch cost but not the memory round-trips between kernels.

**Edit.**
- Phase it per layer-group: start with a fused "self-layer block"
  persistent kernel (`crates/kernels/kernels/serve.cu` or a cutile
  kernel) that keeps `(h, x, q, kv_rows)` tiles resident in SMEM/
  registers across rmsnorm→fused-qkv→rope→encode for the whole CTA
  wave, one CTA per (slot, layer-group) with grid-sync between MoE
  stages (or the masked-MoE in the same kernel at small batch).
- Ship behind `DEEPINFER_MEGAKERNEL=1`, goldens vs the graph path
  (tolerances, like the tcgen05-vs-portable check).
- Target the BS ≤ 4 regime (their 44% is single-user); the graph
  path remains the throughput default.

**Effort**: L (research-y, high payoff at low batch).

### P1-8 TMA + SMEM-pipelined attention/DSA kernels — IMPLEMENTED (Nov 2026)

**Why.** FlashMLA sits at 1350/1024 TF sparse on B200; our
attention/DSA kernels are deliberately bandwidth-oriented scalar-warp
designs (documented cut in `docs/GPU.md`). FA4's techniques
(softmax-MMA interleave, async TMA pipelines) are the template; the
NVFP4-GEMM worklogs (238 µs → 23.8 µs via TMA + warp-spec + cluster
multicast) show the same order of gains for grouped GEMM.

**Edit.**
- `di_serve_mla_decode_partial/combine` (kernels/attention.cu):
  convert the KV walk to `cp.async.bulk` 128 B-swizzled tiles with a
  3-stage pipeline; keep the exact reduction order (determinism
  contract) by fixing tile/split boundaries to the current ones.
- The DSA `di_serve_thunder_logits`/`dot_scores` fusions: pack the
  per-head MQA dots into `mma` fragments (the DeepGEMM
  MQA-logits structure).
- Benchmark against the existing golden_run timing entries;
  regressions in determinism tests must stay zero.

**Effort**: L, incremental per kernel. **Expected**: 2-5x on the
attention/DSA fraction of decode.

### P1-9 EP upgrades: MegaMoE-style fusion + EPLB feedback — IMPLEMENTED (Nov 2026)

**Why.** SGLang routes MoE through fused dispatch-GEMM-combine
(MegaMoE/DeepGEMM) and their Q2-26 kernel list is
"communication-compute overlap kernels" + nvfp4/mxfp8. We have
symmetric-buffer LL EP (no host readback) — the next cut is fusing
the per-expert GEMM into the dispatch/combine protocol.

**Edit.** `crates/kernels/src/peer_ll.rs` + `kernels/moe.cu`: after
`dispatch_done`/`group`, launch the grouped GEMM directly over the
symmetric heap layout (masked-m layout already matches
`gemm_grouped_masked_nt`); combine reads expert outputs from the
peers' home slots without the staging copy. Add EPLB rebalance
triggers from live serve-router statistics (`crates/eplb/stats.rs`
fed by a periodic `topk_idx` histogram from the serve path).

**Effort**: M-L.

### P1-10 Fast parallel checkpoint loader

**Why.** SGLang's InstantTensor: 10x model load (parallel
decompress + prefetch + overlap H2D). Our loader is a serial
safetensors mmap walk.

**Edit.** `crates/runtime/src/loader.rs`: thread-parallel tensor
decode (per-tensor tasks into a small rayon-less worker pool —
`std::thread` scoped, zero-dep) + double-buffered H2D upload on a
second stream; keep the deterministic weight-hash check at the end.

**Effort**: S-M. **Ops win** (deploy velocity, OOM-restart speed).

---

### P2 watch list (do not implement yet)

- **P2-11 P/D disaggregation — IMPLEMENTED (Nov 2026)** as
  `deepinfer-pd` + role wiring (see `docs/PD.md`): the
  geometry-checked KV-transfer protocol over TCP/Unix/in-memory
  carriers, decode-role parking with local-prefill fallback on every
  failure path, prefill-role export through the normal
  continuous-batching loop (`StopReason::Transferred`), CPU-snapshot
  and GPU-paged-block units (the L2-blob layout), transferred anchors
  feeding sampling and DSpark. **Follow-ups landed (Nov 2026, second
  batch)**: on-the-fly streaming (per-connection `PdShipper` drain
  threads; the engine's chunk hook ships blocks as they finalize, and
  a block-by-block stream is byte-identical to a whole-prompt export)
  and multi-peer routing (least-loaded + round-robin fleet,
  re-route-on-failure before any local fallback, `--pd-peers`).
  Remaining: a GPUDirect-class transport behind the `PdStream` split
  seam (the shipper's drain thread is the replacement point).
- **P2-12 DeepSeek-V4 LSA / neural memory indexer** (FlashMemory
  report): a new model family beyond DSA — needs published kernels;
  track FlashMLA releases.
- **P2-13 Multi-LoRA** (SGLang serves LoRA on FP8/NVFP4 MoE).
- **P2-14 Spec-decoding research to fold in**: *Speculative
  Decoding: Performance or Illusion?* (MLSys 2026 — argues
  per-workload acceptance modeling; our adaptive-depth controller
  is the right hook), block verification (P0-3), P-EAGLE-style
  parallel drafting (out-of-family but the abstraction fits our
  `TokenEngine` spec surface).
- **P2-15 Batch-invariant determinism**: FlashInfer v0.7.4 ships a
  batch-invariant mode on Blackwell/Rubin; we are deterministic by
  construction — add a golden_run check pinning cross-batch-size
  equality and document it (cheap marketing win for RL rollouts —
  SGLang's Miles work treats determinism as a first-class RL
  requirement).
- **P2-16 gRPC API** (SGLang RFC #22558, Rust): conflicts with our
  zero-dependency rule unless hand-rolled HTTP/2; defer, keep the
  OpenAI-compatible HTTP surface best-in-class (SSE keep-alives,
  /metrics, health).
- **Security note**: the JIL attack (Oct 2026) shows length-
  prediction schedulers are manipulable; we do length prediction
  nowhere — keep it that way when adding admission heuristics.

---

## 4. Recommended order

1. **P0-1** device sampling (unblocks P0-5, biggest steady-state win)
2. **P0-2** prefill/verify graphs (biggest prefill win, reuses
   graph-safe kernels)
3. **P0-3** DSpark upgrades (rides on P0-2's buckets)
4. **P0-5** async step loop (rides on P0-1)
5. **P0-4** NVFP4 (independent; biggest kernel-level win)
6. **P1-6** hierarchical KV (rides on the new radix tree)
7. **P1-8** attention pipelines, **P1-7** megakernel, **P1-9** EP
   fusion, **P1-10** loader — independent tracks.

Each lands with the house contract: CPU-golden unit tests,
auto-skipping device goldens, a golden_run `--record/--verify`
entry, and docs/GPU.md updated.

## 5. Source register

- SGLang releases v0.5.21–23: github.com/sgl-project/sglang/releases
  (Oct 2 / Oct 19 / Nov 2, 2026)
- SGLang roadmap 2026 Q2: github.com/sgl-project/sglang/issues/22949
- vLLM V1 alpha blog: vllm.ai/blog/2025-01-27-v1-alpha-release;
  vLLM prefix-caching docs: docs.vllm.ai/en/stable/design/prefix_caching
- vLLM DeepSeek-V3.2 DSA post: vllm.ai/blog/2025-09-29-deepseek-v3-2
- FlashMLA: github.com/deepseek-ai/FlashMLA (news 2026.09.10 /
  2026.09.30: V4.1 kernels, 1350/1024 TF sparse, FP4 288 B layout,
  Hopper removal)
- FlashInfer v0.7.4 highlights (Nov 10, 2026): DeepSeek-V4,
  batch-invariant GEMM/quant on Blackwell+Rubin
- FlashAttention-4 (Apr 2026): Blackwell async-pipeline attention
- NVIDIA: Wide-EP on NVL72 + EPLB (developer.nvidia.com, Oct 2025);
  NVFP4 introduction (Jun 2025); NVFP4 characterization
  (arXiv 2606.06527)
- LMCache tech report (Jul 2026, 101 citations);
  Mooncake (KVCache-centric disaggregation, Kimi)
- DistServe retrospective "Disaggregated Inference: 18 Months Later"
  (Nov 2025); PD-disagg survey (Mitra 2026)
- Speculative decoding: *Performance or Illusion?* (MLSys 2026);
  P-EAGLE (Mar 2026); DDD dynamic-depth (2024→)
- SGLang DSpark confidence-driven spec (blog); DFlash/KDA/QSA
  families (v0.5.21–23 notes)

---

## 6. Implementation status (Nov 22, 2026)

Everything in the P0/P1 plan above is now implemented:

| Item | Status | Where |
|---|---|---|
| P0-1 device sampling + slim readback | done | `serve_decode_sampled*`, sampler.cu |
| P0-2 prefill/verify/decode serve graphs | done | `ServeGraphRunner`, `(sq, b)` buckets |
| P0-3 DSpark to v0.5.23 level | done | greedy mode, `verify_greedy_blockwise`, fused draft pick |
| P0-4 NVFP4 weights | done | `Precision::Nvfp4`, portable kernels (tcgen05 mxf4nvf4 tracked) |
| P0-5 async step loop | done | staged decode flush, event-guarded readback |
| P1-6 hierarchical KV (L2 tier) | done | `L2Tier`, spill/page-in hooks |
| P1-7 megakernel phase 1 | done | `di_mega_self_block_kernel` (this batch) |
| P1-8 pipelined attention/DSA | done | pipe + vec kernel families (this batch) |
| P1-9 EP fusion + EPLB feedback | done | heap-resident masked workspace, completion table, `ep_routing` (this batch) |
| P1-10 parallel loader | done | `parallel_map` decode |
| P2-11 P/D disaggregation | done | `crates/pd`, `runtime::pd_wire`, `serve_pd_export/import`, server roles (this batch) |
| P2-11a on-the-fly streaming | done | `PdShipper`, `serve_pd_export_from`, the engine chunk hook, `pd_stream_units` (second batch) |
| P2-11b multi-peer routing | done | `PdStartup.clients`, least-loaded + re-route, `--pd-peers`, `pd_reroutes` (second batch) |
| tcgen05 NVFP4 (mxf4nvf4 4X) | done, hardware-gated | `di_gemm_nvfp4_nt_sm100a_kernel`, `di_quant_nvfp4_act_kernel`, dense-GEMM dispatch (second batch) |
| DSA mma-fragment logits | done, opt-in | `di_serve_thunder_logits_mma_kernel` + vec `tail_only` companion, `DEEPINFER_SERVE_MMA=1` (second batch) |
| tessera interop (any model / any hardware) | done | `crates/tessera` (`config_map`, `manifest`, `route`, `sidecar`, `kvhandoff`), server `TesseraConfig` + the `/v1` proxy route, `scripts/tessera-bridge` (graph JSON verified by tessera's own verifier — see `docs/TESSERA.md`) |

Also landed with this batch: the **offline CUDA compile gate**
(`scripts/check-cuda.py`: NVRTC + ptxas over sm_80/90/100/100a/103a — it
caught three latent would-break-on-hardware bugs on its first run), and
four latent bug fixes (invalid `--use_fast_math=off` NVRTC flag,
header-free `NAN`/`INFINITY`, `ATT_WARPS` missing from serve.cu's
translation unit, and the AMD block-size mismatch in the serve attention
launchers).

Remaining watch items: P2-12 DeepSeek-V4 LSA, P2-13 multi-LoRA,
P2-15 batch-invariance golden pin. The tcgen05 `mxf4nvf4` NVFP4
variant and the mma-fragment MQA-logits DSA dots landed in the second
batch (compile-gated; both need on-hardware goldens — see N1 below).

---

## 7. Next implementation plan (Nov 22, 2026)

The P0/P1 plan is exhausted and the P2-11 follow-ups landed; what
remains splits into an on-hardware bring-up tier and a feature tier,
ordered by unlock value:

### N1 — On-hardware bring-up battery (gates everything below)

Three kernel families are compile-gated but numerically unproven on
silicon: the tcgen05 fp8 GEMM (first-contact done? no — same boat),
the **tcgen05 NVFP4 GEMM** (`mxf4nvf4` scale layout is the risk —
the 4-byte-per-word TMEM packing and the 12-UTCCP issue order), the
**DSA mma-fragment logits** (fragment math + the block-diagonal B),
and the megakernel phase 1. One `golden_run --record` /
`--verify` session on a GB300/B300 (or sm_100a A100-successor board)
pins all the tolerance bands and either promotes
`DEEPINFER_SERVE_MMA` to default-on or sends it back to the drawing
board. Everything else in this list is CPU-testable and lands
regardless; N1 only gates *defaults*.

**Edit**: none — run `cargo run --release -p deepinfer-runtime
--example golden_run -- --record golden.json` on hardware, inspect
the `serve_mma_vs_vec`, `tcgen05_nvfp4_gemm_matches_portable`,
`serve_megakernel_vs_unfused` entries, tighten the bands, flip the
defaults.

### N2 — Grouped-MoE NVFP4 on tcgen05 (the big FLOPs win)

The dense-GEMM dispatch runs the full NVFP4 recipe; the **grouped**
(routed-expert) call sites still decode weights nibble-by-nibble in
the portable kernel. Routed experts dominate decode FLOPs, so this is
where the 2x actually collects. The masked-m layout already matches
`gemm_grouped_masked_nt`; the work is per-tile tensor maps over the
symmetric-heap workspace and the same `di_quant_nvfp4_act_kernel`
staging per expert group.

**Edit**: `crates/kernels/src/gemm.rs` (`gemm_grouped_masked_nt_sm100`
or an sm100 arm inside the existing launcher),
`crates/runtime/src/device_model.rs` (the `GemmDType::Nvfp4` arms of
the grouped paths, `moe_aq4`/`moe_asf4` workspace buffers).

### N3 — GPUDirect-class P/D transport

The shipper's drain thread writes frames to a socket; on an NVL72 the
same FIFO can feed a peer-heap `cudaMemcpyPeer` / NVSHMEM-style put
of the pool bytes (the `peer_ll` crate already owns symmetric-heap
plumbing). The protocol, roles, shippers and routing stay untouched —
only the carrier changes behind the `PdStream` split.

**Edit**: `crates/pd/src/transport.rs` (a `PdAddr::Peer` carrier or a
shipper-side transport trait), `crates/kernels/src/peer_ll.rs`
(reuse), `crates/server/src/pd.rs` (address parsing).

### N4 — Multi-LoRA (P2-13, now the biggest SGLang feature gap)

SGLang serves LoRA on FP8/NVFP4 MoE; we have none. The zero-dep shape:
per-adapter `A [r, k]`/`B [n, r]` pairs in bf16, applied at the
attention projections and (optionally) the routed experts' down
projections, batched by adapter id at the GEMM dispatch — the
`GemmDType` machinery extends to a fused `x += B_i(A_i x)` epilogue
kernel; admission carries the adapter name; the paged KV and prefix
cache are adapter-agnostic (LoRA touches no KV).

**Edit**: `crates/kernels/kernels/gemm.cu` (+ a fused lora-apply
kernel), `crates/runtime` (adapter registry + loader),
`crates/server` (`lora` field on requests, admission routing).

### N5 — Batch-invariance golden pin (P2-15; cheap, do it with N1)

One golden_run entry running the same prompt at batch sizes {1, 2, 8}
and asserting bit-equality of the per-request token streams — we are
deterministic by construction; the check turns that into a marketed
contract (FlashInfer v0.7.4's headline feature, SGLang's Miles/RL
requirement).

**Edit**: `crates/runtime/examples/golden_run.rs` (one entry).

### N6 — DSA conv-branch fragments + dot_scores bf16 mma

The mma-fragment treatment (now proven for the thunder branch) extends
to the conv branch's f32 feature dots (`di_serve_dot_scores_vec_kernel`
→ `mma.m16n8k16.bf16` with on-the-fly bf16 conversion) — same launcher
pattern, same tail-split, same golden entry shape.

**Edit**: `crates/kernels/kernels/serve.cu`, `crates/kernels/src/serve.rs`.

### N7 — Tessera interop follow-ups (the bridge landed; deepen it)

Legs A/B/C of the tessera integration are in (any-hardware graph
bridge, any-model sidecar proxy, portable KV hand-off —
`docs/TESSERA.md`; the bridge run is live-validated: a 2264-node
forward graph that passes tessera's verifier). The follow-ups, in
value order:

1. **Weights-prep tool + interp parity golden** — materialize the
   Leg A folds (grouped output-LoRA `W_o = wo·wv` recovery, fused
   `w_gate_up` splits), bind a real V4.1 checkpoint into
   `tessera-interp`, and pin a logits-parity golden against our CPU
   engine. This is the step that turns "the graph verifies" into
   "the numbers match".
2. **YOCO cross-decoder upstream** — their description family has
   no cross-attention-into-earlier-layers form; our self-decoder maps
   today, the cross stack does not. Watch their `mla`/`decoder`
   crates for a form, or hand-trace it against their DSL (`Kept` +
   `Attend` with `Mask::Back` express the ops).
3. **Tessera-side KV page ingestion** — the decode peer that reads
   `TKV1` frames into its kept-row pages (descriptor-driven);
   completes heterogeneous P/D end-to-end.
4. **DSA indexer parity** — either an upstream description reading
   the residual stream, or our conv cascade + lightning-quant blocks
   as a `tessera-guest` recipe module.

**Edit**: `crates/tessera` (new `prepare` module),
`scripts/tessera-bridge` (checkpoint binding), `docs/TESSERA.md`.

### Watch list (updated)

P2-12 DeepSeek-V4 LSA / neural memory indexer — the paper is out
(FlashMemory-DeepSeek-V4, arXiv:2606.09079: Lookahead Sparse Attention
over a neural memory indexer, proactive KV fetch); FlashMLA kernels
still pending, and the activation seam (indexer trait + paged-cache
fetch hook) is sequenced as item A2 of `docs/A-SERIES.md` (the
sparse-attention / MHC / speculative-decoding deep-dive plan). The JIL security note (no length prediction anywhere), the
gRPC question (deferred behind the zero-dependency rule), and now the
tessera upstream itself — its description family (a YOCO form would
close the biggest Leg A gap), its kept-row dtypes (FP8/FP4 rows) and
its catalog refresh cadence.

---

## 8. Implementation status (Dec 2, 2026 — the gap-analysis batch)

The in-depth completeness audit (`docs/GAP-ANALYSIS.md`) sequenced nine
work items; this batch landed the CPU-testable subset plus the
non-hardware-gated kernel work, in six commits:

| Gap-analysis item | Status | Where |
|---|---|---|
| G3 battery entries (nvfp4, batch-invariance, MFMA) | **done** | `golden_run` §6b/6b2/6c/6d; N5 closed |
| G4 grouped tcgen05 FP8 (contiguous + masked) | **done** | §G4 in `docs/GPU.md`; routed through `serve_gemm_fp8_grouped[_masked]` with the sticky fallback; hardware-gated like the dense path |
| G5 slim speculative verification | **done** | §G5 in `docs/GPU.md`; `verify_greedy_from_picks` + `serve_verify_greedy_slim` + engine routing |
| Tier-3 API parity (penalties, logit_bias, logprobs, n>1) | **done** | sampler `penalties` + `sample_with_info`/`row_info`; server parsing + OpenAI-shaped responses; per-choice seeded streams (an explicit `seed` now fully determines the stream — the old contract let the engine-assigned seq id leak into seeded draws; the seeded-server test caught it) |
| G1 cutile fork | **decided: frozen experimental** | §"cutile" in `docs/GPU.md` (kept compiling; production stays on the NVRTC stack) |
| G2 multi-GPU serving plane | **first slice** | `--device` / `DEEPINFER_SERVER_DEVICE_ORDINAL` + world/rank tags in `/health`; the symmetric-EP serve wiring is N9 below |
| CI + bench + docs | **done** | `.github/workflows/ci.yml` (fmt / clippy -D warnings / tests / the offline CUDA gate; proofline profile on manual dispatch), `crates/server/examples/bench_serving.rs`, `docs/PROFILING.md` + `docs/PROOFLINE.md` (the zero-GPU roofline profile: prefill compute-bound, decode weight-stream-bound, NVFP4 halves both floors) |
| Profiling (Proofline) | **done** | `scripts/proofline/` — the V4.1 shape mapped through Proofline's roofline model with Z3-certified end-to-end lower bounds; the bridge README documents the MLAA param-count approximation (~6% conservative) |

Revised ledger (the remaining tier, re-ranked):

### N2 (remains) — Grouped NVFP4 on tcgen05

The FP8 grouped kernels landed; the NVFP4 grouped layouts (the same
rank-3 B map over the nibble payload + per-16 E4M3 scales, the
`di_quant_nvfp4_act_kernel` staging per expert group) are the
remaining half of G4 — the Proofline profile says NVFP4 halves both
the prefill compute floor and the decode weight-stream floor, so this
is the highest-value kernel follow-up.

### N8 — Device-side penalties + logprob emission

Penalties and `logprobs` currently route penalized/logprob requests to
the host logits path (the grammar-mask split). The device follow-up:
per-request `[vocab]` count vectors (allocated at attach, seeded by a
`di_counts_seed` kernel, bumped per sampled token) + a `di_penalty_
apply` kernel before `di_sample_topp_kernel`, and a chosen-token
logprob output column on the sampler kernel — penalized requests then
stay on the slim device path.

### N9 — Symmetric-EP serving plane (the G2 remainder)

The primitives are library-tested (`peer_ll` fused protocol, EPLB);
the wiring is: `DEEPINFER_EP_WORLD_SIZE > 1` → the serve MoE decode
dispatches through the symmetric heap (world 1 degenerates to
in-rank copies), the file-rendezvous `Session` for multi-process
bring-up, and EPLB live rebalancing on the completion-table
statistics. Needs a deployment target to validate end-to-end.

### N10 — The rest of the Tier-3 register

`n>1` server-side scheduler awareness (currently n parallel engine
submissions — correct, mildly over-scheduled), tools-as-grammar (the
`response_format` machinery expressing JSON-Schema tool calls),
`/v1/embeddings` (tessera sidecar covers it today), and multi-LoRA
(N4 below, unchanged).

N3 (GPUDirect-class P/D carrier), N4 (multi-LoRA), N6 (DSA conv mma
dots), N7 (tessera weights-prep + parity golden) are unchanged.

---

## 9. Loops & energies: the research tier (Dec 2, 2026)

`docs/RESEARCH-LOOPED-EBM.md` is the full web-sourced report (42
citations). Two findings drive the next tier:

1. **Looped transformers went to production** — GLM-5.4 is Z.ai's first
   Loop Transformer (78 weight layers, 106 layer applications: a 28-layer
   core runs twice), Inkling 2 Mini loops its middle 12 layers three
   times (a looped MoE, 3.4B→5.4B active per token, NVFP4/MXFP8
   checkpoint), and vLLM ships day-0 looped support with **per-pass KV
   caches**. We have zero loop support — a parity gap. Fixed-K loops are
   mechanical (unrolled layer list over shared weight views; FLOPs,
   weight traffic and KV planes all multiply by the loop shape);
   adaptive/elastic-K (UT/ACT lineage, Ouro exit gates, elastic
   recurrence, MoR token routing, TAPS convergence halting) makes the
   pass count a runtime variable — scheduler + graphs + QoS surface.
   Both production models admit "marathon thinking" loop failure modes,
   so pass caps are a serving responsibility.
2. **Energy-based modeling enters the serving stack on three lanes** —
   (a) convergence telemetry: attention is one step of modern-Hopfield
   energy descent, so a looped model's pass carries a descent scalar you
   can expose and halt on (TAPS: training-free convergence halting,
   up to 1.56× wall-clock at matched accuracy); (b) verifier/BoN energy
   composition (our `n>1` completions are one energy head away from EBM
   reranking); (c) sequence-level residual EBM heads (Deng 2020 → EDLM
   ICLR 2025). No engine ships energy telemetry — a first-mover lane.

The L-series (ordered by unlock value; full edit surfaces in the
research doc §7):

| # | Item | Effort |
|---|---|---|
| L1 | LoopSpec topology (pre/core×K/post, shared weight views, synthetic checkpoints + looped-vs-unrolled goldens) | S-M |
| L2 | Per-pass KV planes + FP4 loop planes + KV-sharing knobs (`perpass\|shared`, final-pass decode reuse) | M |
| L3 | K-bucketed graphs + masked elastic tails + `loop_count` serving knob | M |
| L4 | Energy telemetry lane + `HaltingPolicy::Convergence` (TAPS metrics) | M |
| L5 | Loop-aware server surface (effort tiers → K map, loop caps, n>1 energy rerank) | S |
| L6 | P/D loop economics (per-pass planes in the shipper, unrolled-layer-seconds load metric) | S |
| L7 | Pass-affine megakernel (core weight tiles resident across passes; (K−1)/K weight-traffic cut at small batch) | L |

Order: L1 → L2 → L3 (the CPU-golden-testable foundation trio), then
L4 + L5 together (the energy lane is what makes adaptive depth safe),
L6 alongside, L7 as the research stretch. Watch-list additions: the
tessera `Repeat`/cycle description primitive (blocks Leg-A looped
graphs, same category as the YOCO gap), MoR token-routed depth (needs a
checkpoint trained for it), EDLM diffusion+EBM serving behind tessera,
the UT/ACT patent note if a learned halting head ever ships, and the
knowledge-vs-reasoning tradeoff (recurrence helps reasoning beyond the
training horizon but degrades knowledge — do not raise K naively on
knowledge workloads).

## Upstream sync (2026-12-02) — the `7008148` runtime update

The upstream repository (deepseek-ai/DeepInfer) landed its runtime
update between 2026-10-21 and 2026-12-02 (`9bd9cf2` DeepEP bump,
`5537415` strict booleans, `a679bb8` Q&A docs, `7008148` the big
runtime update — 259 files, +18610/−10441 — and `68f0edb` the NPU
task-queue restore). The behaviorally load-bearing developments were
ported item-by-item under the house contract (CPU goldens, auto-skipping
device goldens, 0-warning clippy, docs sync):

| # | Item | Status | Where |
|---|---|---|---|
| U1 | Strict boolean env parsing (`5537415`: exactly `0/false/""` vs `1/true`, case-insensitive; `yes/on/…` rejected) | IMPLEMENTED | `core/src/env.rs::parse_bool` + all ad-hoc bool sites unified (`server/config.rs`, `server/engine.rs` ×2, `runtime/device_model.rs`); panic-free divergence documented (warning + default instead of upstream's `ValueError`) |
| U2 | KV block allocator policy (`csrc/engine/block_allocator.{cpp,hpp}`: freelist/buddy, block 0 reserved under buddy, contiguity-preferring `allocate_next`, run-decomposed batch free with buddy merge; refcount-aware `free_refcounted` tail walk) | IMPLEMENTED | `runtime/src/block_alloc.rs` + `PagedState` wiring; `DEEPINFER_KV_BLOCK_ALLOCATOR=freelist\|buddy`; default behavior-identical (golden-pinned; documented divergence: upstream's freelist is an intrusive FIFO that reserves block 0, ours keeps the historical LIFO stack so modeled traces stay hash-identical — buddy is the faithful port with block 0 reserved) |
| U3 | ZOS prefill in-flight accounting (`csrc/engine/{scheduler,sequence}.hpp`: `total/last_inflight_tokens`, start/finish/reset, KV-reservation `get_num_blocks`, flush-before-abort TORCH_CHECK, pad-draft handoff, preempted-in-flight reset) | IMPLEMENTED | `scheduler/src/lib.rs` (`InflightState`, `step_results_folded`, `flush_inflight`, `abort_request_strict`, `first_decode_pad_drafts`, `reserved_blocks`; `AsyncEngine` folds in-flight rows per result batch); `DEEPINFER_ZERO_OVERHEAD_SCHEDULING`; `SchedulerConfig.zero_overhead_scheduling` |
| U4 | Shm SPMC broadcast (`csrc/shm_broadcast.{cpp,hpp}` + `distributed/shm_broadcast.py`: cumulative-cursor ring, release/acquire edges, backpressure spin, chunked >ring publish, 8-byte LE framing, single-rank no-op) | IMPLEMENTED | new `crates/shm` (audited-unsafe exception beside `deepinfer-gpu`); multi-thread + 4-process re-exec goldens; pickle→raw-bytes framing divergence documented |
| U5 | CPU topology + core partition policy (`deep_cluster/topology/cpu.py`, `hardware/cpu.py`: sysfs parsing, quota/remainder device splits, SMT {1,2}, NUMA-local assignment + companion spill) | IMPLEMENTED | `core/src/topology.rs` (pure policy + sysfs parsing + goldens); the libnuma/psutil **syscall binding layer is not ported** (single-process README contract) — sets exposed for future use; NVIDIA PCI NUMA path only (no NPU backend) |
| U6 | SWA/YOCO backtracking reserve (`cache_engine.py`: `max(env, 3*nextn+1)` runtime reserve, ring `ratio + backtracking − 1`, SWA never dropped when truncation off) | IMPLEMENTED | `swa/src/planner.rs` (`runtime_backtracking_tokens`, `compress_ring_size`, `is_dropped_swa_layer`); `DEEPINFER_MAX_BACKTRACKING_TOKENS`; upstream layout test mirrored |
| U7 | MTP varlen DP-sync (`csrc/engine/mtp_varlen.hpp`: perf-curve benefit/cost search with `local_max_q` cap + slope floor, disable/simple(median)/complex(max-reduce) sync, empty-curve verify-all, `has_draft` pad rule, `max(1, num_seqs)` placeholder) | IMPLEMENTED | `mtp/src/varlen.rs` (`VarlenPlanner`, `DpComm`/`LocalDpComm`, `has_draft_info`); `DEEPINFER_MTP_DP_SYNC_ALGORITHM`; Auto→Disable mapping preserved |
| U8 | Copy-stream batch H2D (`csrc/copy_streams.{cpp,hpp}`: one shared allocation per batch, ≤64 KiB sources stable-partitioned + coalesced into one staging DMA, 256-B alignment, direct zero-copy beyond, one event making the compute stream wait; one lazily-created stream per device) | IMPLEMENTED | `runtime/src/copy_stream.rs` (`CopyPlan` pure policy + `to_device`; pinned-memory divergence documented) + `DeviceModel.copy_stream` (lazy second stream, compute-stream fallback) + the P/D ring-snapshot batch (`serve_pd_import`, views + shared parent carried in `GpuPrefixTree::RingSnap`); plan goldens for partition/alignment/staging prefix |
| U9 | FLOPs estimator true-coefficient model (every MAC = 2 FLOPs, no per-precision weights; accounting after ZOS correction) | VERIFIED-AUDIT | our `runtime/roofline.rs` already counts `2·MAC` uniformly (`rows * 2.0 * weight` throughout; `WeightFormat` affects bytes/peaks only — correct); the CI trace lane hash is unchanged, confirming the ledger is untouched |
| U10 | Predicted accept rates (`stats_logger.py` + `TargetSamplingOutput.predicted_accept_rates`: per-position confidence prefix products, verification-token-weighted `avg_predicted_accept_rate`) | IMPLEMENTED | `mtp/verify.rs::predicted_accept_rates` (prefix products under the scored rows, truncated after the rejected position; degenerate rows → `None`/0.0) + `engine.rs::spec_round` accumulation + `metrics.rs` counters + the `deepinfer_spec_predicted_accept_rate` gauge (upstream's window-weighted mean ≡ our units/steps); slim device rounds report no rates (host rows only — divergence documented) |
| U11 | Localized structured-output failures (`mask.py::update_so_status`: a matcher/verification failure kills its request, never the batch) | IMPLEMENTED | our `sample`/`spec_round` grammar paths were already per-request (`TokOut::Dead`/`Err`); the two whole-batch `?`s in `spec_round` (degenerate anchor argmax, `verify_greedy`/`verify_stochastic` row failures) now emit per-request `TokOut::Err` + continue the batch — upstream's "a raise here would take every request down" doctrine |
| U12 | Static top-logprob capacity (`DEEPINFER_MAX_TOP_LOGPROBS`, default 1024 rounded up to 8, 0 disables) | KNOB-LANDED | parsed in `core/src/env.rs` (rounding + bounds golden-tested); **inert for us today** — our API caps `top_logprobs` at 20 (OpenAI contract) and sampling is host-side, so no static device buffer exists to size; becomes load-bearing only if/when a device-side top-logprobs buffer lands |

Not ported (documented rationale, not oversights):

* **U8's wider re-staging** (upstream `Batch.async_copy` replacing
  input fields per step) — our step inputs live in fixed pre-allocated
  workspace buffers by design (graph capture); restaging them into a
  shared per-step allocation would change the captured pointers. The
  copy-stream policy + dedicated stream are landed (U8 above) and
  first consumed where fresh multi-source H2D genuinely exists (the
  P/D ring batch); extending it to `loader.rs` double-buffering
  remains a tracked optimization.
* **Target-sampling module + CUDA-graph runner** (`target_sampling.py`)
  — our G5 slim device verification + the API-parity batch already
  cover its observable contract; the dedicated graph runner and the
  static-capacity plumbing only matter once device-side sampling
  handles per-request top-logprob buffers (see U12).
* **YOCO CP boundary broadcast** — context-parallel-only (we run
  single-rank; no CP ladder exists to redistribute zigzag mirrors).
* **Vision chunked-prefill metadata** (`ve/prepare_tensor_input_vl.py`)
  — no vision path in this engine.
* **Ascend-only work** (EPLB UDMA shuffle backends, `TASK_QUEUE_ENABLE`
  restore, 2-MiB hugepage `SharedMemory` pool) — no NPU backend; the
  NPU task-queue lesson (direct driver calls must not share a runtime's
  deferred queue) is already embodied by our direct-dlopen `gpu` crate.
* **Vendor submodule bumps** (DeepEP `f6aa38fe`, DeepGEMM, FlashMLA,
  `requirements*.txt`, `setup.py` wiring) — we vendor nothing; our EP
  kernels are the Rust ports and their semantics are golden-pinned.
* **`stop_preempted_request` default flip** — upstream stopped
  preempted requests because their multi-chunk KV watermark could not
  resume them; our recompute-with-prefix-reuse preemption is
  intentional and golden-pinned (documented divergence).

House-contract state: 863 tests / 22 crates green, `clippy -D warnings`
clean workspace-wide, `cargo fmt --check` clean, the deterministic
modeled-trace lane hash-verified unchanged.


### D-lane (the diffusion-research program; docs/RESEARCH-DIFFUSION-NEXT-CONCEPT.md §6)

| # | Item | Landing map | State |
|---|---|---|---|
| D1 | Block drafter (DFlash pattern) on the existing verify path + acceptance-length telemetry | `mtp/src/block.rs` (the drafter head, CPU golden), `runtime` loader/model attach, `server` `spec_drafter = block` + `admit_draft` shared pick walk + `deepinfer_spec_block_*` series; `mtp/examples/block_bench.rs` profiling lane | **done** (device-side fused block head + the reference's cross-round draft KV cache are the follow-ups; the acceptance path is shared with the chain drafter, so greedy parity is golden-pinned end-to-end) |
| D5 | Distribution guardrails (SOL double-sliced + representation-space MMD metrics in the golden suite) | `core/src/dists.rs` (std-only `prof` cannot carry the Philox/math dependency; hand-computed goldens inline, `core/examples/dists_bench.rs` profiling lane) | **done** (SOL estimator choices documented; linear-time MMD estimator is the follow-up for large pooled samples) |
| E1 | Energy telemetry lane (`EnergyHead` trait + scalar ring + prof spans) | `core/src/energy.rs` (trait + NLL head + ring), `server/src/engine.rs` (per-pass recording on decode + spec rounds), `server/src/metrics.rs` (`deepinfer_energy_*` series) | **done** (CPU-golden host lane; the device-side epilogue + pinned readback ride the slim-readback lane when the sampler fuses it) |
| E3 | EBM rerank on `n>1` completions (absorbs D4) | `engine.rs` (`ServingHandle::score` + `Command::Score` engine scoring pass), `api.rs` (`run_choices` rerank + `ebm_energy` in the response), `config` (`ebm_rerank` + `DEEPINFER_SERVER_EBM_RERANK`) | **done** (non-streaming n>1; streaming keeps arrival order — the rerank needs complete choices) |
| L1 | LoopSpec topology (pre/core x K/post, shared weight views + input-injection flag, looped(K) == unrolled bit-identity goldens) | `runtime/src/config.rs` (`LoopSpec` + parse + validation), `model.rs` (virtual layer execution, per-virtual cache planes, injection), `weights.rs`/`loader.rs` (clone + loop checkpoint round-trip) | **done** (the GPU/device loop planes + elastic per-request K ride L2/L3) |
| L2-L3 | Per-pass KV planes in the paged pools / K-bucketed graphs + elastic `loop_count` | `mla` caches, `device_model`, server surface | open (the CPU model already gives every (core layer, pass) slot its own cache plane — the virtual-slot mapping of L1) |
| D2/D3 | Concept-level requests / remasking-safe cache policy | server engine, allocator policy | open (behind tessera / a dLM checkpoint) |

### U-series remainder (tracked)

The U1–U12 sweep is complete (see the table above); what remains are
extensions beyond the upstream port's observable contract:

| # | Item | Landing map | Effort |
|---|---|---|---|
| U8+ | Copy-stream double-buffered weight upload (the P1-10 second-stream note) | extend `runtime/src/copy_stream.rs` into `loader.rs` (staging DMA chains on the dedicated stream) | M |
| U10+ | Per-position predicted-rate gauges (upstream logs the per-slot list; our Prometheus surface exposes the weighted average) | per-slot counters in `server/src/metrics.rs` once a slot bound is chosen | S |
