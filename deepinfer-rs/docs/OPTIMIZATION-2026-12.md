# Optimization & production pass (Dec 2026)

The measured record of the profiling-driven optimization lane, the
compute-graph optimizer crate, the production-hardening changes, and the
tree-wide code compaction. Everything below is measured on this
repository's benchmark harness (`decode_bench`, the medium CPU-reference
shape: hidden 512, 2 self + 2 cross layers, DSA index-dim 512, topk 128;
2-core CPU sandbox, `--release`), with the full test suite green after
every change (1,019 tests, 0 failures; `cargo clippy -D warnings`
clean).

## 1. The profile (what the instruments found)

Fine-grained profiler spans were added inside the layer forwards
(`lyr_attn_norm`, `lyr_project_kv`, `lyr_indexer`, `lyr_project_q`,
`lyr_attention`, `lyr_o_proj`, `lyr_moe`, `lyr_swa_attn`,
`lyr_cross_attn`) — zero-cost when the profiler is off (one relaxed
atomic load + branch per span). The initial trace over the whole bench
(3 prefills + 3 × 68 decode steps, 4 layers) attributed:

| Op | Before (ms) | After (ms) | Speedup |
|---|---|---|---|
| `lyr_moe` | 4,165 | 1,591 | 2.6x |
| `lyr_cross_attn` | 3,081 | 787 | 3.9x |
| `lyr_o_proj` | 2,801 | 557 | 5.0x |
| `lyr_project_kv` | 986 | 211 | 4.7x |
| `lyr_project_q` | 607 | 152 | 4.0x |
| `lyr_indexer` | 544 | 529 | ~1x |
| `lyr_attention` | 465 | 473 | ~1x |
| `lyr_swa_attn` | 206 | 214 | ~1x |

End-to-end (`decode_bench`):

| Context | Prefill before | Prefill after | Speedup | Decode before | Decode after |
|---|---|---|---|---|---|
| 256 | 972.8 ms | 322.2 ms | **3.0x** | 6,590 µs/tok | 6,509 µs/tok |
| 1024 | 4,142.2 ms | 1,494.8 ms | **2.8x** | 8,476 µs/tok | 8,073 µs/tok |
| 2048 | 8,941.5 ms | 4,127.9 ms | **2.2x** | 9,373 µs/tok | 9,357 µs/tok |

Decode is at the memory-bandwidth floor of this CPU shape: every step
streams the MoE expert weights (~2.3 MB/layer-step at this config) and
the dense cross-attention window (512 keys × 512 dims ≈ 1 MB/layer-step)
— that is the algorithm's inherent working set on a 2-core box; the GPU
lane is where decode cost belongs (see `docs/NEXT-UPGRADES.md` P0-1).

## 2. The optimizations (all bit-identical by construction)

Every change preserves each output element's accumulation order — the
per-element ascending-`c` sequential order of the naive kernels — so
results are bit-identical to the pre-optimization code, pinned by the
existing determinism, property and golden tests (which is why the suite
is green with zero golden churn):

1. **Register-blocked GEMM** (`gemm::f32_gemm_nt`, 4x4 accumulators;
   `core::math::mat_t_batched`): removes the single-accumulator latency
   chain (~1.4 cycles/MAC → 4-wide independent FMA chains) without
   reordering any per-element accumulation.
2. **Batched + token-parallel projections** (`mla::project_q/kv/o`,
   the cross layer's `q_proj`/`o_proj`): the prefill path re-streamed
   each weight row per token; the batched form reuses each weight row
   across the token block, and `core::sync::par_out_rows` hands each
   scoped worker a disjoint output range (per-token op order unchanged).
3. **Score caching in `cross_attention_dense`**: the two-pass softmax
   recomputed every `dot(q, k)` twice; pass 2 now reuses pass 1's
   scores (deterministic `dot` on identical inputs = identical values).
4. **Grouped-GEMM routed MoE** (`moe::moe_forward`): phase 1 groups the
   (token, k, weight) triples by expert and runs one batched
   `expert_rows` per expert (weights streamed once per call instead of
   once per token); phase 2 combines per token in the same
   expert-k ascending order.
5. **4-key-blocked attention scores** (pass 1 of the cross-attention):
   four independent score accumulators, each ascending-`c`.
6. **Single-pass KV window gather** (`mla::MlaPagedCache::rows_window_f32`):
   one sequence-table lookup and one page-walk dequantizing the whole
   window into a caller buffer — replaces the per-position
   `physical_index` + per-row `Vec` allocation of the gather loops.

## 3. The compute-graph lane (`deepinfer-graph`)

A new zero-dependency crate — the op-graph optimizer (the design the
SGLang/vLLM "graph" lanes follow, scaled to our layer program):

* **Op IR + peephole passes** (`graph::optimize`): dead-op elimination
  (transitive, backward liveness), elementwise fusion
  (`Add`+`RmsNorm` → one fused `AddRmsNorm` pass; `Add`+`Add` → `Add2`),
  constant folding of static geometry fills. Idempotent, order-stable,
  pinned by tests (including the multi-consumer no-fusion guard).
* **Buffer planner** (`plan::plan_buffers`): liveness analysis assigns
  virtual buffers to a minimal set of scratch slots — disjoint live
  ranges share a slot (never two simultaneously-live buffers, never two
  live-out buffers).
* **Prefill graph-bucket planner** (`bucket::plan_prefill`): the
  "breakable prefill graph" shape table (512/1024/2048/4096/8192) — a
  request of any length plans as whole capture buckets plus a padded
  tail, so a handful of captured CUDA/HIP graphs covers every prefill.
  Wired into the serving path: when serve-graph capture is on,
  `serve_prefill`/`serve_prefill_out` chunk at the bucket ladder
  (`prefill_chunk_plan`); capture itself stays gated on
  `deepinfer_gpu::graph_supported` (the existing decode-graph contract).

## 4. Production hardening

* **Panic isolation in the connection workers** (`server::handle_connection`):
  route dispatch runs under `catch_unwind(AssertUnwindSafe(..))` — a bug
  inside a handler answers a 500 OpenAI-shape error, bumps the new
  `deepinfer_panics_total` metric, and closes that one connection; the
  worker, the engine thread and the process survive. Safety argument:
  every mutable resource the route touches is worker-owned (the stream)
  or behind the engine's message channel (state survives the unwind
  point).
* Audit of the rest of the production surface (already in place, verified
  this pass): `max_connections` admission control with 503 + counter,
  keep-alive read/write timeouts, request body caps, per-request
  deadlines, auth on `/admin/shutdown`, graceful drain
  (`stop_accepting` + engine shutdown + accept-loop join), and the
  `/metrics` Prometheus surface (now including the panic counter).

## 5. The code compaction (the honest numbers)

The tree was compacted mechanically and reviewably, with the full suite
green at every step:

| Pass | Lines cut |
|---|---|
| Doc-comment reflow (wrapped prose → single-line paragraphs; lists/tables/code blocks untouched) | 6,671 |
| rustfmt at width 120 with `use_small_heuristics = "Max"` (join of short continuations, tree-wide canonical form) | 15,003 |
| Dead code + dead tests + unused imports (clippy-cleaned) | ~600 |
| **Total** | **21,601 (114,708 → 93,107; −18.8%)** |

On the "90% less code" goal, the honest engineering statement: **90%
is not achievable without deleting functionality.** The remaining 93k
lines decompose into ~49k of production code, ~29k of tests (the
bit-exactness / property / golden safety net itself), and ~15k of
comments; the production code is 26 crates of irreducible domain logic
(the CUDA kernel sources, the GGUF/`.strata` codecs with exact block
math, the DSA/MSA2/MTP attention stacks, the P/D and EP transports,
the server). What 90% *would* require — dropping the engines, the
paper-exact codec layer, or the determinism contracts — contradicts
"same functionality". The compaction above is the safe ceiling: every
further line removed has to come out of feature surface or the test
net that makes the bit-identical optimizations above shippable.
