# DeepInfer-rs completeness gap analysis (2026-12-01)

> **Addendum (2026-12-02):** the implementation batch driven by this
> analysis landed — see `docs/NEXT-UPGRADES.md` §8 for the item-by-item
> disposition (G3/G4/G5, Tier-3 API parity, the cutile freeze, the G2
> first slice, CI + the bench harness, and the Proofline roofline
> profile at `docs/PROOFLINE.md`). The ledger below is the historical
> audit; §8 carries the remaining work.

This is the in-depth audit of **what remains to be implemented, and what is
implemented but unoptimized**, to call this system complete. It is an analysis
document only — no code was changed. Every finding is grounded in the current
tree (file/line evidence), not in the docs' own status claims; where a doc
claim could not be confirmed in code, that is called out.

Method: full static review of the workspace — all 20 crates, 76,305 lines of
Rust plus ~7,000 lines of embedded CUDA/HIP kernels, the docs, the git
history, and the kernel/test inventories — cross-checked against
`docs/NEXT-UPGRADES.md` (the P0/P1/P2-11 plan and N1–N7 next tier). Note on
limits: this sandbox has no Rust toolchain, so `cargo test` / zero-warning
verification could not be re-executed here; findings are from source review.

---

## 1. Where the system actually stands (verified ground truth)

The P0/P1/P2-11 batches claimed in `NEXT-UPGRADES.md §6` are real, not
documentation fiction. Spot-verified in code:

- **Device sampling** (`di_sample_topp_kernel`, `serve_decode_sampled*`,
  staged/flush split), **serve graphs** (`ServeGraphRunner`, prefill
  {64,128,256,512} buckets, verify sq ∈ [2,8], decode width buckets),
  **async step loop** (stage-then-consume flush ordering),
  **fused DSpark** (`draft_step_fused`, `di_draft_pick_*`,
  `verify_greedy_blockwise`).
- **P2-11 and follow-ups**: `deepinfer-pd` (codec/session/shipper/routing),
  on-the-fly streaming (`PdShipper`, `serve_pd_export_from`,
  `pd_stream_units`), multi-peer routing (least-parked + re-route,
  `pd_reroutes`).
- **Hardware-gated kernels**: tcgen05 FP8 dense GEMM, tcgen05 NVFP4 dense GEMM
  (`gemm_nvfp4_nt_sm100`, `mxf4nvf4.scale_vec::4X`), DSA thunder
  mma-fragments (`di_serve_thunder_logits_mma_kernel`, opt-in env), megakernel
  phase 1 (`di_mega_self_block_kernel`), AMD MFMA (opt-in).
- **Tessera legs A/B/C** (`crates/tessera` + server proxy + bridge, live-run
  numbers in `docs/TESSERA.md`).

Inventories: **122 distinct `di_*` kernels** across 10 kernel translation
units; **687 `#[test]` markers** workspace-wide (auto-skipping device tests
without a GPU); the offline NVRTC+ptxas compile gate; 20 crates. The
determinism/fallback discipline (CPU-golden oracle, sticky fallbacks, exact
rollback) is consistently applied and is this codebase's genuine differentiator.

The gaps that remain are concentrated in five structural areas, a set of known
unoptimized hot paths, API-surface parity, and documentation debt. They are
enumerated below in priority tiers, each with evidence, impact, and the
concrete work items (the project's file-level-edit convention).

---

## 2. Tier 1 — core completeness gaps (what "complete" actually blocks on)

### G1. The cutile second kernel stack is orphaned at ~30% and undocumented

`crates/cutile` is a **pure-Rust GPU kernel layer** on NVIDIA's CUDA Rust /
cuTile (Tile IR → `tileiras` JIT), explicitly positioned in its own lib.rs as
superseding the NVRTC-based `deepinfer-kernels` for NVIDIA targets. Current
state, measured:

- 35 `#[cutile::entry]` kernels authored across 11 modules (norm, rope,
  sampler, dsa, kvcache, elementwise, gemm, quant, attention, moe).
- `ops.rs` exposes only **7** host wrappers (rms_norm, add_rms_norm,
  bf16_gemm_nt, fp8_scaled_gemm_nt via `mmaf_scaled`, quant_fp8_block128,
  mla_decode_bf16, argmax_bf16) plus upload/download.
- **6** golden tests (`crates/cutile/tests/golden.rs`).
- **Zero** references from `deepinfer-runtime` / `deepinfer-server` /
  DeviceModel; the serving path runs exclusively on the NVRTC crate.
- **Zero** documentation: README and `docs/GPU.md` never mention cutile as a
  backend (only incidental planning references in NEXT-UPGRADES), even though
  it introduces a build-time CUDA-13-headers dependency behind its `cuda`
  feature — a deliberate exception to the zero-build-time-GPU contract that
  deserves a written rationale.

What finishing it requires: the missing operator families (the paged
`di_serve_*` multi-sequence family, SWA/cross-decoder attention, DSA conv
cascade, NVFP4 + FP8/FP4 KV encodes, top-p sampling, draft-pick, EP), host
wrappers for the ~28 unexposed entries, a backend switch in DeviceModel (or a
`Kernels`-trait seam), parity goldens vs the NVRTC stack, a compile-gate
equivalent, and docs. **Decision needed first**: complete it, or freeze it as
an experiment. As it stands it is the repo's largest piece of
dead-in-production code and a double-maintenance risk as the NVRTC kernels
keep evolving (the pipe/vec/mma families have no cutile counterparts).

### G2. The multi-GPU serving plane is not wired in — one process drives one GPU

The NVL72 (72× B200/B300) is the project's headline target, and all the
multi-GPU *primitives* exist and are tested: `deepinfer-kernels::peer`
(PeerMesh, event-mesh ordered peer copies), `peer_ll` (NVSHMEM-style
symmetric heaps, system-scope atomics, the fused P1-9 shape: dispatch →
group_fused → completion-table publish → reduce, plus the multi-process
file-rendezvous `Session`), EPLB (`topk_histogram`, `rebalance_experts`,
`ep_routing`). But:

- `runtime/src/serve.rs` runs MoE on a single device
  (`moe_dispatch_bound` / grouped-masked local GEMMs, serve.rs:2979+,
  3015–3333).
- Every symmetric-EP/EPLB call site lives inside `device_model.rs` **tests**
  (`symmetric_ep_world1_protocol` :4242, `symmetric_ep_fused_world1_protocol`
  :4321, `ep_topk_histogram_and_eplb_routing` :4405,
  `symmetric_ep_multirank_protocol` :4447). No production path uses them.
- The server has no device-ordinal/multi-rank configuration at all.

So a rack deployment today serves the model on one GPU per process. This is
the single largest *system-level* gap: tensor-parallel or expert-parallel
serving, EPLB live rebalancing, and the multi-process topology (config,
metrics, role flags) are all build-out work with the hard parts already
library-tested. It also gates EPLB's raison d'être and the NVL72 memory-budget
story for the full V4.1 model.

### G3. On-hardware bring-up is still the gate for every hardware-gated default (N1, extended)

Everything Blackwell-specific is compile-gated and numerically unproven on
silicon: tcgen05 FP8 dense GEMM, tcgen05 NVFP4 dense GEMM, DSA
mma-fragments, megakernel phase 1, AMD MFMA. Consequences today: `DEEPINFER_SERVE_MMA`
and `DEEPINFER_AMD_MFMA` default off, tcgen05 paths carry sticky fallback.
One `golden_run --record/--verify` session pins the bands and flips defaults.

Two cheap additions the battery itself is missing (it has 16 entries —
model_f32/fp8 vs CPU, tcgen05_vs_portable_gemm, serve engine vs single-seq,
spec, prefix cache, pipe vs legacy, megakernel vs unfused, mma vs vec,
symmetric EP ×3, decode-graph determinism, rollback, 3 timings):

- a **`tcgen05_nvfp4_gemm_matches_portable` battery entry** (a device-gated
  unit test exists at device_model.rs:4624, but the *recorded-artifact*
  battery — the thing a hardware run produces — does not include it);
- the **batch-invariance pin (N5)**: same prompt at batch {1,2,8}, assert
  bit-equal token streams — we are deterministic by construction; this turns
  it into a marketed contract (FlashInfer v0.7.4's headline, SGLang's
  Miles/RL requirement);
- (optional) an `amd_mfma_matches_scalar` battery entry.

### G4. All grouped/MoE GEMMs still run portable kernels (N2, widened)

`gemm_sm100.cu` contains exactly two GEMM kernels — dense FP8 and dense NVFP4
— plus the NVFP4 activation quantizer. Every grouped call site is portable:

- MoE prefill (aligned-contiguous, graph-safe bound): `di_gemm_grouped_nt_bound_kernel`
  (bf16/f32), the FP8 contiguous kernel at the bound (serve.rs:3015–3118).
- MoE decode (masked capacity): `di_gemm_grouped_masked_nt_kernel`
  (serve.rs:3193–3333) — f32/bf16/fp8/nvfp4 dtypes all decode in-kernel.
- Single-sequence arena MoE and the `GemmDType::Nvfp4` arms (device_model.rs:2135–2390)
  route to portable `gemm_nvfp4_nt`.

Routed experts dominate both prefill and decode FLOPs at V4.1 dims, so the
~2× Blackwell tensor-core rate is being collected only on the dense
projections. The gap is therefore wider than NEXT-UPGRADES N2 states: it is
not only "grouped NVFP4 on tcgen05" — it is **grouped FP8 (contiguous +
masked) and grouped NVFP4**, i.e. per-tile TMA descriptors over the
dispatch/heap layouts, per-expert scale-factor staging, and the masked-m
epilogue on the tcgen05 path. The same work item should pick up GPU.md's
tracked dense follow-ups (2-CTA cluster `cta_group::2` MMA at M=256,
persistent tile scheduling, swap-AB for decode-shaped M=1 GEMMs that today
waste 127/128 accumulator lanes).

### G5. The speculative loop still reads back full-vocab logits per verify round

P0-1's slim readback covers plain decode rows. But `serve_verify` →
`serve_chunk_rows` (serve.rs:1841–1900) synchronizes and reads **every chain
row's `[vocab]` logits** to the host: at vocab 129,280 that is ~517 KB per
row, ×(chain+bonus) rows, × per request, per round — the largest remaining
D2H on the hot path, plus the sync stall. The mirror of the proven P0-1
design is missing: a device-side greedy verifier (argmax + chain compare +
grammar mask) returning only `{accepted_len, bonus_token, anchor_hidden}`
per request. Non-greedy/grammar paths can keep the logits path as fallback
(the same split the plain path uses). Related: `draft_step_fused` is eager —
five drafts × several launches per round; a bucketed draft-graph tail
(SGLang's shape) is the natural follow-on once verification is slim.

### G6. One native model per process; no adapter story (N4)

`/v1/models` lists the single loaded model (plus sidecar models via
tessera). There is no LoRA/multi-LoRA anywhere: no adapter registry, no
`x += B_i(A_i x)` epilogue, no adapter-aware admission/batching. N4's shape
is already scoped (bf16 A/B pairs at the attention projections + optional
expert down-projections, adapter-agnostic KV/prefix caches, batched-by-
adapter GEMM dispatch). This is now the biggest SGLang feature gap per
NEXT-UPGRADES' own ranking, and for multi-tenant serving it outranks most
kernel work in user value.

---

## 3. Tier 2 — implemented but unoptimized (the hot-path ledger)

1. **Attention/DSA kernel families are uneven.** The cp.async pipe family
   covers only decode + dense prefill; **sparse prefill** and the **SWA
   cross-attention** kernel (`di_serve_swa_attention_kernel` — a single
   family) remain direct-load. The vec family covers thunder + dot scores;
   the **conv-branch f32 dots are still scalar** (N6: `mma.m16n8k16.bf16`
   with on-the-fly conversion, same launcher pattern as the proven thunder
   mma kernel). No attention kernel uses TMA bulk-tensor staging, and there
   is no fused norm→RoPE→attn→cast family (FlashMLA's 1460 TF op class).
2. **Overlap is one step deep.** The engine stages flush-1, runs prefills,
   consumes flush-1 — but the next plan still waits for this step's tokens
   (GPU.md's own wording). Full async scheduling (plan step N+1 under step N)
   is the vLLM-V1 frontier item that remains.
3. **Prefix cache asymmetries.** GPU engine: block-radix + host L2 tier are
   in, but SWA rings are snapshotted per node rather than paged into the
   pools (tracked), and there is no **L3/SSD tier** (LMCache L3 class). CPU
   engine: snapshot-based cache only.
4. **Whole-history re-quant per prefill chunk.** `serve_chunk_rows` runs with
   `sqnb = 0` — "whole-history re-quant per chunk (the CPU prefill
   semantics)" — so every 512-token chunk re-quantizes the DSA lightning
   blocks of the entire prefix. An incremental (append-only) quant path,
   golden-pinned against the same semantics, would make chunked prefill
   cost linear-in-chunk rather than linear-in-prompt.
5. **JIT cold start.** Every kernel NVRTC-compiles at first use (content-
   addressed disk cache mitigates repeats). No AOT/pre-compiled-cubin
   packaging option for fleets or air-gapped deployments.
6. **CPU engine is deliberately single-threaded forward.** Only the loader
   is parallel (`parallel_map`); the model loop stays sequential for
   bit-determinism. Fine for the oracle role — but if CPU serving ever
   matters, a parallel forward behind a flag (chunked/blocked determinism)
   is the missing piece.
7. **Grammar masking is host-side per step** (and per draft position under
   speculation). Correct and bounded, but it sits on the critical path and
   scales with concurrency; a device-side mask apply (host computes the mask
   only on grammar transitions) is a known optimization.
8. **P/D carriers are TCP/Unix only.** N3's seam is well-prepared (the
   `PdStream` split halves are the carrier boundary; `peer_ll` owns the
   symmetric-heap machinery a GPUDirect/NVSHMEM-style put would reuse).
   Routing is least-parked + round-robin — no transfer-bytes/queue-depth
   cost awareness; the CPU snapshot path still ships one unit per prompt.
9. **Scheduler policy is FCFS + decode-priority + recompute preemption.**
   No request priorities, no fair-share across tenants, no aging, no
   queue-depth-based 429s (admission is token-budget only).
10. **HTTP surface is hand-rolled HTTP/1.1** — keep-alive + SSE chunked
    only; no TLS, HTTP/2, compression, or gRPC (P2-16 deferred behind the
    zero-dependency rule). Internet-facing deployments must front the
    server with a proxy — that's a reasonable shape but should be a
    documented deployment recipe.

---

## 4. Tier 3 — API surface parity (what users will ask for next)

Present: `/v1/chat/completions` (stream + non-stream, `stop`,
`response_format` JSON-Schema, native `structured_output`, grammar-aware
speculation), `/v1/completions` (text or token-id prompts), `/v1/models`,
`/health` (degraded 503), `/metrics` (Prometheus histograms/counters),
`/admin/shutdown`, bearer auth, env/config knobs, P/D roles, tessera proxy,
`include_usage`, `seed`, byte-tokenizer mode.

Missing (verified absent from the server sources):

- **`logprobs` / `top_logprobs`** — the single most-requested OpenAI param;
  needs a slim top-k D2H (pairs naturally with G5's device-side selection).
- **`n > 1`** parallel completions per request.
- **Sampling penalties** — `presence_penalty`, `frequency_penalty`,
  `repetition_penalty`, `logit_bias` (absent from both `deepinfer-sampler`
  and the server).
- **Tools / function calling** — no `tools`/`tool_choice` parsing; the
  grammar engine could express tool schemas as JSON-Schema constraints
  (response_format machinery is the natural base).
- **`/v1/embeddings`** — native no (tessera sidecar serves embedding recipes
  like embeddinggemma-2 today).
- Multi-model native serving (see G6), request priorities/quotas (Tier 2 #9).

These are the cheapest user-visible wins in the whole register; penalties and
`n>1` are pure sampler/scheduler work with no kernel involvement.

---

## 5. Tier 4 — tessera interop depth (N7 as tracked)

Legs A/B/C are in and live-validated (bridge graph 2264 nodes passing
tessera's verifier; sidecar proxied under `/v1`; TKV1 portable frames). The
remaining depth, in value order (from `docs/TESSERA.md` roadmap, confirmed
against the checkout at `../tessera-src`):

1. **Weights-prep tool + interp parity golden** — materialize the Leg A
   folds (grouped output-LoRA `W_o = wo·wv` recovery, fused `w_gate_up`
   splits, noaux-tc notes), bind a real V4.1 checkpoint, and pin a
   logits-parity golden against the CPU engine. This is the step that turns
   "the graph verifies" into "the numbers match" — the credibility gate for
   the any-model-×-any-hardware claim.
2. **YOCO cross-decoder upstream** — their description family has no
   cross-attention-into-earlier-layers form; only the self-decoder stack
   maps today. Watch their `mla`/`decoder` crates or hand-trace via
   `Kept`/`Attend`/`Mask::Back`.
3. **Tessera-side KV page ingestion** (TKV1 → kept-row pages) to complete
   heterogeneous P/D end-to-end.
4. **DSA indexer parity** — basis mismatch (ours scores from the residual
   stream; theirs from the q-LoRA latent): upstream description or a
   `tessera-guest` recipe module.
5. **Packed kept-rows** — FP8/FP4 kept-row dtypes on their side.

---

## 6. Tier 5 — production hardening and documentation debt

- **No CI.** There is no `.github/` (or any pipeline config) in the repo —
  no workflow runs the CPU-golden test suite, the 0-warning gate, or
  `scripts/check-cuda.py` automatically. The project contract is enforced by
  memory, not by automation. This is the cheapest robustness win available.
- **No server-level benchmark harness.** `golden_run` records micro timings;
  there is no `bench_serving`-class load generator (concurrency sweep, TTFT/
  TPOT under load, spec on/off, prefix-cache hit-rate scenarios). Every
  performance claim in the upgrade ledger is currently unmeasurable
  end-to-end.
- **Observability** is Prometheus-only: no request tracing/spans, no
  per-stage timelines (TTFT/TPOT histograms exist; no OTLP export).
- **Docs staleness** (the project's own docs-sync contract makes these
  bugs): README "Scope notes" still claim *serving-layer KV caching, P/D
  disaggregation and cross-replica load balancing are not included* —
  contradicted by the feature matrix, PD.md and the code; README test counts
  disagree with themselves ("415 tests" header vs "534 tests across 17
  crates" body vs 687 `#[test]` markers over 20 crates today); UZU-
  COMPARISON's "Honest remaining gaps" says GPU-engine prefix caching is
  "unsupported today" (it is implemented, goldens included); cutile is
  entirely undocumented (G1).
- **Security posture**: single shared bearer key, no per-key budgets or
  tenant isolation; the JIL length-prediction note remains open (watch
  list).

---

## 7. Recommended sequencing (effort × unlock)

| # | Item | Effort | Unlocks / rationale |
|---|------|--------|----------------------|
| 1 | G3 hardware battery: run `golden_run --record/--verify`, add the nvfp4 + batch-invariance entries | S | Gates every hardware-gated default; one session on a GB300/B300 |
| 2 | G4 grouped tcgen05 GEMMs (FP8 contiguous + masked, NVFP4; 2-CTA/persistent/swap-AB along the way) | M–L | The single biggest FLOPs win; machinery proven on the dense path |
| 3 | G2 multi-GPU serving: wire SymmetricEp/EPLB into the serve engine + multi-process roles | L | The only path to NVL72 utilization; primitives already library-tested |
| 4 | G5 device-side verify + slim spec readback (+ optional draft graph tail) | M | Removes the last full-vocab D2H; mirrors proven P0-1 design |
| 5 | G1 cutile: decide complete-or-freeze; if complete, finish operator surface + backend switch + goldens + docs | decision, then M–L | Removes the largest dead-code/maintenance risk |
| 6 | N3 GPUDirect-class P/D carrier; N6 conv-branch mma dots | M / S–M | Protocol untouched (seam ready); pattern proven |
| 7 | Tier-3 API: penalties, logprobs, n>1, tools-as-grammar | S–M | Cheapest user-visible wins; no kernel work |
| 8 | N4 multi-LoRA; N7.1 tessera weights-prep + parity golden | M–L / M | Tenant value; credibility of any-model-×-any-hardware |
| 9 | CI + bench harness + docs-sync batch (README/UZU/counts, cutile docs) | S | Enforces the project contract automatically |

Order of operations note: items 1, 2, 4 and 7 are all CPU-oracle-testable or
hardware-session-bound and land regardless of fleet state; item 3 is the
only one that needs a deployment target to validate end-to-end; item 5 is a
decision before it is a task.

---

## 8. Verdict

The system is feature-deep, disciplined, and honest about its own ledger:
every item the P0/P1/P2-11 plans promised is present and testable, and the
CPU-golden/fallback/rollback discipline holds across the whole stack.
"Complete" is blocked not by missing breadth but by five structural items —
**on-hardware proof (G3), grouped-MoE tcgen05 GEMMs (G4), the multi-GPU
serving plane (G2), slim verification (G5), and resolving the cutile fork
(G1)** — of which all but G3 are pure engineering with designed seams
already in place. The API surface has a short list of cheap parity wins, the
performance frontier is accurately tracked, and the largest self-inflicted
risks are process-shaped rather than code-shaped: no CI, no benchmark
harness, and documentation that has drifted behind the code it describes.
