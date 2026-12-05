# The inference-engine landscape (Dec 2026) — and how DeepInfer plugs into it

> The in-depth survey behind the "any new model, easily inferenced and
> added" goal: the engines worth integrating with (Rust-first, plus
> the serving giants), the seams each one exposes, and what this
> repository adopted from each. Companion docs: `TESSERA.md` (the
> tessera bridge design), `UZU-COMPARISON.md` (the earlier local-engine
> survey), `GAP-ANALYSIS.md` (the completeness audit).

Method: tessera and NInfer were **cloned and read directly**
(`research/tessera`, `research/ninfer` in the worktree; shallow
clones, Dec 4 2026); DFly2/DFlash2 from arXiv:2611.34776 + the
marktechpost write-up + tessera's implementation; vLLM/SGLang from
their official "add a new model" documentation and registries; the
rest from their repositories and engineering write-ups. Every claim
below names its source; nothing is from memory alone.

---

## 1. The goal, and the four routes that achieve it

"Any new model could be easily inferenced and added" decomposes into
four engine routes, all served behind one OpenAI-compatible HTTP
surface (`deepinfer-server`):

| Route | Spec | Engine | Status |
|---|---|---|---|
| **Native** | `native` | our DeepSeek-lineage stack (MLA + DSA2/MSA2 sparse attention + SWA + DeepSeekMoE + MTP/DSpark/DFlash/DFly2) | shipped |
| **Tessera** | `hf:*`, `tessera:*`, path | kindlingai/tessera sidecar — any HF `config.json` architecture, Metal/ROCm/CUDA/CPU | shipped (Legs A/B/C, `TESSERA.md`) |
| **NInfer** | `ninfer:<artifact>` | Neroued/ninfer sidecar — RTX 5090 / DGX Spark tuned, DFlash2 speculation | **shipped this batch** |
| **OpenAI-compat attach** | `openai:host:port/model` | any running engine: `vllm serve`, `sglang launch_server`, llama.cpp `llama-server`, ollama, remote tessera | **shipped this batch** |
| **Strata** | `strata:<family>[:<model>]` | Niko1221/Strata `strata launch` sidecar — the consumer-hardware model system (Qwen3.8-Flash-Next, Qwen3.6/4, Hy4-Flash, Inkling 2 Mini, Ling-3.2-Air, and whatever it adds), with the catalog + GGUF/`.strata` artifact readers and every quant codec the engine defines | **shipped this batch** (`docs/STRATA.md`) |

The Strata lane is the newest leg and the broadest by catalog:
because Strata's own model list is data (fingerprints, sources,
release switches — `terminal/data/`), our catalog connector parses
it generically, so **a family Strata ships tomorrow parses without
a code change here**; the artifact readers (GGUF v3 with Strata's
PrismML ternary and NVFP4/MXFP4 types, the `.strata` v1.x container
with its expert directory) and the quant codec layer (every block
format the engine defines, reference dequantizers ported from its
scalar source) are the native-execution on-ramp for those families.
See `docs/STRATA.md` for the full design, contracts and validation
matrix.

A new model enters through exactly one of: our native lineage (a
config + weights release), tessera's auto-detect (`hf:` + `config.json`),
an NInfer v3 artifact, or any OpenAI-compatible endpoint address.
The proxy relay core is engine-generic (`crates/server/src/proxy.rs`,
`ChatSidecar`), so a fifth engine is a ~100-line module, not a fork.

---

## 2. kindlingai/tessera — the engine to build engines

*Source: the repository itself (MIT), read in full.*

**What it is.** A multi-platform Rust inference engine positioned as
"an engine to build engines": you write the *shape* of a model in
code, the engine compiles an optimized engine for your hardware. On
one DGX Spark it decodes Qwen3.8-Flash-Next at 81 tok/s on code
against 59 for vLLM with NVFP4 + MTP (independent measurement by
@atasrb). Hardware: CUDA, ROCm, Metal, CPU (host JIT via cranelift).

**The architecture that makes "any model" cheap** — the part worth
stealing:

```
models/*      model *descriptions* trace a typed graph IR
              (tessera-trace: Tensor/Dim/Role/#[derive(Weights)],
              typed Keys over HF config.json with .group()/.or()/.misfit())
rules/*       per-backend lowering rules (cuda-attention, cuda-linear,
              metal-*, rocm-*, cpu, wasm guest modules)
plan/*        codegen → lower → run (the compiled engine), sim/profile
ir/*          graph, kv (pool/tier/flight/lanes/prefix), trace, turns
frontend/*    serve (OpenAI API + SSE), recipe (catalog), tokenize,
              grammar, bundle (weight packing), checkpoint
```

* **Model addition is a description file + `Keys` parsing.** Unknown
  HF repos auto-load via `--model hf:<owner>/<name>` from their
  `config.json` architecture; the typed `Keys` reader produces
  per-feature misfit diagnostics instead of silent defaults. This is
  the strongest "add a model" story of any engine surveyed — vLLM and
  SGLang both require per-model Python implementation files, tessera
  requires only a description (per family) + a config.
* **KV management as a first-class IR layer** (`engine/ir/kv`): pool,
  tiering (paged KV with tiers — the same shape as our MFlashKV HBM
  slot cache/SSD tier), prefix reuse, eviction, "flight" lanes.
* **Recipes** (`frontend/recipe`, pinned HF weights + a catalog at
  `tessera.kindlingai.dev/catalog.json`): `qwen3-0.6b`, `qwen3.8-27b`,
  `gemma-4-e4b`, `embeddinggemma-2`, `flux2-klein` (diffusion!),
  `glm53-gb10x4` (MoE, 4x GB10 TP), `hy4-flash-*` with **DFly2** +
  pooled INT4 KV, `qwen3-graph` (a step graph built by a *wasm recipe
  module* — the guest ABI). Weight format: exlr8 (k2/k3/k4 codes) +
  trellis codes.
* **Everything is a knob**: their AGENTS.md explicitly forbids
  hardcoded limits that are not physical constraints — the same
  discipline our SPEC's DoS bounds follow.

**Our integration** (already shipped, `TESSERA.md`): Leg A (our
models → tessera IR; live-validated 2264-node forward graph, their
verifier green), Leg B (any tessera model behind our API), Leg C
(portable KV hand-off for heterogeneous P/D). The DSA-indexer guest
recipe (their `tessera-guest` wasm ABI) remains the roadmap item.

---

## 3. DFly2 / DFlash2 — sharing the target's sparsity

*Sources: arXiv:2611.34776 (Tencent Hunyuan; the open AngelSpec
training recipe), marktechpost 2026-11-26 analysis, tessera's
implementation (`engine/speculate/src/dfly_draft.rs`,
`engine/models/dense/src/dflash/{mod,config}.rs`,
`engine/rules/attention/src/dflash_conv.rs`,
`engine/engine/src/batch_dfly.rs`), NInfer's `--spec dflash2`.*

The SOTA speculative drafter for **sparse-attention** targets —
exactly our DSA2/MSA2 family:

* **KV sharing** — each draft layer is paired one-to-one with a target
  sparse-attention layer and reads that layer's cached KV directly;
  the drafter keeps no KV of its own. Structural, not a tuning knob:
  at 32K context the same pool holds ~1.73x the requests once the
  drafter cache (which would add 1.20–1.76x per-token bytes on the
  shipped targets) is gone.
* **Index sharing** — the draft attends only to positions the target's
  indexer selected **one step early**: a selection made one step
  early covers ~90% of what the later block tokens select (a
  same-size sliding window recovers <20%). The drafter runs no
  scoring pass; each draft token reads ≤ ~2K keys at any context
  length — flat cost.
* **Block-parallel drafting with intra-block correction** — one
  forward pass proposes the whole block (anchor embedding + mask
  noise rows); position `t` sees all shared context keys + block
  keys ≤ `t`.
* **DFlash2 output extras** (as shipped in tessera/NInfer): a fused
  grouped dynamic causal convolution (per-(row, tap, group)
  `base + delta`), a bilinear candidate-path selector with a top-k
  codebook (optional SVD/INT4 compression), and a tiered Act-PCA
  vocab shortlist head; verification by rejection sampling.
* **Numbers**: τ = 4.12/3.88 (temp 0/1) on DeepSeek-V4.1-Flash vs
  3.81/3.51 (DSpark) and 3.65/3.28 (DFlash); end-to-end 2.97x (DS)
  / 2.36x (GLM-5.3-Flash) / 3.19x (Hy4-flash) greedy at concurrency 1;
  +81% throughput on 64K SWE workloads; 1.73x more resident requests
  at 32K.

**Shipped this batch** — `crates/mtp/src/dfly2.rs`: the CPU-golden
port of all of the above, on the existing verify lane. `TargetKv` is a
*borrowed* view (the compiler enforces the no-own-KV claim);
`Selection` carries the one-step-early index sharing with causality
validation, ring-window filtering and the ~2K-key cap;
`verify_rejection_sampling` pins one Philox draw per step and the
exact-sampling identity is property-tested (marginal == target). The
DFlash1 port (`crates/mtp/src/block.rs`) documented these extras as
"deliberately not ported" — that debt is now paid.

**Why it was required** (the "if required" clause): both engines we
bridge to ship DFlash2 as their flagship spec backend (tessera's
hy4-flash recipes, NInfer's `--spec dflash2` with companion weights).
Our native engine owning the same drafter family keeps the native
route competitive with the sidecar routes on exactly the
sparse-attention lineage we serve — and gives the tessera/NInfer
route a bit-exact CPU oracle.

---

## 4. Neroued/ninfer — the local-maxxing artifact engine

*Source: the repository, read directly (C++/CUDA; RTX 5090
`sm_120a` x86-64, DGX Spark `sm_121a` aarch64, CUDA 13.4).*

Native C++/CUDA inference for a **pinned model set** on consumer/local
hardware — the anti-tessera philosophy: breadth through curation, not
through generality.

* **Models/artifacts**: Qwen3.6-27B / Qwen3.8-27B (dense), Qwen3.6-35B-A3B
  (MoE, CPU expert offload), Qwen3.8-Flash-Next (Qwen4Exp), GLM-5.3-Flash
  (two Sparks, TP2+DP2±EP2), Inkling-2-Mini. Weights ship as **v3
  `.ninfer` artifacts** (weights + config + tokenizer + chat template +
  optional vision/spec components in one file) — `groupwise-int` and
  NVFP4 quantizations.
* **Spec backends**: `--spec mtp|dflash|dflash2|dspark` — DFlash2 needs
  companion drafter weights; `--proposal-head optimized`.
* **Serving**: `ninfer-serve <artifact> --host --port --model-id
  --max-context --kv-dtype fp8 [--spec dflash2 --draft-tokens n --vision]`;
  OpenAI **and Anthropic-compatible** endpoints (`/v1/chat/completions`,
  `/v1/responses` with stored state, `/v1/messages`), `/health` →
  `{"status":"ok"}` (503 after engine-wide failure), `/metrics`,
  `/monitor/*` SSE, `x-request-id` headers, SSE keep-alive comments,
  shared-prefix caching, resident-request capacity admission checks at
  startup, CUDA-Graph decode, two-Spark TP/RDMA (`libibverbs`, Native
  RDMA preferred over NCCL), offline perplexity scoring.
* **What to steal for the native side** (already partly ours): capacity
  admission at startup (our token-budget admission is the same idea),
  artifact-as-single-file distribution (versus our HF-layout loader),
  the `/monitor/events` SSE observability surface.

**Integration shipped**: `deepinfer_tessera::ninfer::NinferServe` —
spawn/health/chat/chat_stream/kill-on-drop against the documented
process contract, `ninfer:<artifact>` model specs, config section +
`DEEPINFER_SERVER_NINFER_*` env, and end-to-end proxy tests through
the mock `mock-ninfer-serve` (built on demand). `--spec dflash2`
passes through as the default recommendation in our config docs.

---

## 5. The wider Rust engine field

| Engine | What it is | The seam worth using | Disposition |
|---|---|---|---|
| **mistral.rs** (EricLBuehler) | Fast, flexible Rust LLM engine: PagedAttention KV + continuous batching, ISQ quantization, FlashAttention 3, true multimodality (text/vision/video/audio/speech/image-gen/embeddings), GGUF + safetensors, Python bindings, day-0 Gemma-4 support | Its **ISQ** (in-situ quantization) and the loader's multi-format (GGUF+safetensors) reading are the pieces we lack natively | watch + selectively port ideas; no direct integration (overlap with native route) |
| **candle** (HF, 21.5k★) | Minimalist ML framework for Rust; `VarBuilder::from_mmaped_safetensors`, model zoo in `candle-examples`, WASM support | The **reference model zoo for porting**: every mainstream architecture already has a clean candle implementation to diff a golden against; safetensors mmap loading | adoption vector for new *native-lineage* ports (golden references), not as a serving route |
| **Crane** (lucasjinreal) | Pure-Rust LLM/VLM/VLA/TTS/OCR engine on candle — "a much simpler, cleaner llama.cpp alternative" | Demonstrates the candle-based multi-modal engine shape | reference only |
| **candle-vllm** | Rust-native vLLM-style serving on candle | PagedAttention-in-Rust reference | reference only |
| **burn** (tracel-ai) | Deep-learning framework, `Backend` trait swappable per-build, JIT (cranelift) + autotune tensor streams | The `Backend` trait discipline mirrors our attention-backend seam; their record/replay + autotune would fit our `deepinfer-prof` lane | watch; concepts already present (profiler + fallback discipline) |
| **Infire** (Cloudflare) | Rust LLM inference engine for Cloudflare's edge network: maximizes memory, network I/O, GPU utilization; up to +7% vs vLLM 0.10 on H100 NVL unloaded, larger wins under load; runs Llama 4 herd + gpt-oss | **Network-first scheduling**: real-load wins come from queue/network engineering, not kernels — the same lesson as our P/D + prefix-cache work | engineering write-up adopted as a design reference; no code integration (closed) |
| **Atlas** (tbraun96, AzeezIsh) | Pure-Rust engine for DGX Spark: 20+ custom SM121 kernels via "kernel hypercompilation", 82 tok/s **without** speculative decoding, 2.8x NVIDIA's stock vLLM image, 32/32 benchmark wins vs PyTorch baselines (18x RoPE, 8x gated delta rule, 3.9x MoE W4A16/256 experts), <2-min source build to first token | Proof that per-target kernel specialization (our tcgen05/GB10 lane) beats generic stacks on GB-class hardware; their build-time story validates our NVRTC+ptxas offline gate | watch; validates our direction, no integration |
| **gr8** (kindlingai) | From-scratch CUDA engine for local AI on consumer hardware; a "kindling dash" web UI for a gr8 cluster (decode/prefill speed, KV cache, boxes) | The cluster-dashboard UX for local fleets | UX idea for our `/metrics` |
| **tiny-llm** (AspadaX, OpenBMB) | Hand-written CPU-only Rust engine for MiniCPM5-1B with a TUI (attention heatmaps); hand-written TinyTensor matches candle speed; documents attempted optimizations in OPTIMIZATIONS.md | Teaching-grade reference; the OPTIMIZATIONS.md ledger style matches our PROFILING docs | reference |
| **uzu** (trymirai + the retired NVIDIA research kernel) | Production local engine (Metal-first) / the Blackwell teaching kernel | Already surveyed in `UZU-COMPARISON.md` | adopted (previously) |
| **Rust on MI355X** (maincode) | Rust stack driving AMD MI355X through the **Linux kernel driver directly** — no ROCm/HIP | A radical escape from vendor stacks; relevant if our HIP lane ever fights the runtime | watch |

**Pattern across the field**: the Rust engines that win (tessera,
Atlas, Infire, gr8) win by **owning the whole stack** — kernels to
HTTP — which is exactly the shape deepinfer-rs already has. None of
them is a dependency to adopt; all of them are validation + idea
sources, except where a *serving* seam (tessera, NInfer,
OpenAI-compat) covers models our native stack does not carry.

---

## 6. The serving giants — what to copy, what to bridge

### vLLM (Python, the default)

*Source: docs.vllm.ai "Adding a New Model", `registry.py`,
Supported Models page.*

* **Model registry**: `vllm/model_executor/models/registry.py` maps
  HF `config.json` architectures → implementation classes; the
  registry normalizes aliases and pins per-arch defaults. Our
  `route::ModelSpec` + `resolve_recipe` mirror this (tessera catalog
  + our native aliasing), but vLLM's registry is the reminder that
  **the registry is the product**: every model claim routes through
  one table.
* **Adding a model** = bring code → make it compatible (init code +
  computation code against the vLLM `ForwardBatch`/attention
  interface; `ALL_ATTENTION_FUNCTIONS` for the Transformers
  backend) → optional TP/quantization → weight loading. **External
  model registration** is supported without forking (register_model
  API) — the extensibility contract our `ChatSidecar` plays at the
  serving level.
* **Bridge, don't port**: `vllm serve … --port N` is now attachable
  via `openai:127.0.0.1:N/<model-id>` (or the `compat` config
  section / `DEEPINFER_SERVER_COMPAT_*`). PagedAttention, chunked
  prefill, speculative decoding and their CUDA-graph stacks stay
  theirs; our API, auth surface, grammar gating and routing stay
  ours.

### SGLang (Python, the throughput rival)

*Source: "How to Support New Models" docs + the attention-backend
support matrix.*

* **One file under the models directory** is the whole model-addition
  story (`python/sglang/srt/models/<model>.py` + entry in
  `EntryClass`), learning from existing implementations.
* The **attention-backend matrix** is the direct analogue of our
  attention-crate seam: MHA backends (FlashInfer, FA3/FA4, Triton,
  SDPA, TRTLLM, AITER/Wave for ROCm, Ascend NPU, Intel XPU/AMX) vs
  MLA backends (FlashInfer MLA, FlashMLA, Cutlass MLA, TRTLLM MLA,
  CuteDSL MLA, FA3/FA4, Ascend MLA) each with per-feature support
  (page sizes, FP8/FP4 KV, spec top-k, sliding window, multimodal) —
  and a dedicated **DSA backend for DeepSeek V3.2**, i.e. our
  DSA-family. The matrix's lesson: declare per-feature support
  explicitly (which we do via `SPEC.md` contracts + golden gates).
* Bridge: `sglang launch_server --port N` attaches the same way as
  vLLM.

### llama.cpp / GGUF

The local-ecosystem default (GGUF single-file, `llama-server`
OpenAI API, CPU/Metal/CUDA/Vulkan). GGUF stays the interchange
format of the hobbyist ecosystem; our `openai:` attach covers the
server, and GGUF weight reading remains outside the native scope
(our HF-layout loader + tessera's formats cover our routes).

---

## 7. Integration matrix

| Engine | Route in | What it buys us | Seam | Status |
|---|---|---|---|---|
| tessera | `hf:*`, `tessera:*`, path, Leg A/C | any HF arch, any hardware; heterogeneous P/D | graph IR bridge + sidecar + TKV1 frames | shipped (prior) |
| NInfer | `ninfer:<artifact>` | 5090/GB10-tuned Qwen/GLM/Inkling + DFlash2 | managed sidecar (documented CLI/health contract) | **shipped this batch** |
| vLLM | `openai:host:port/model` | the default serving stack on GPUs | OpenAI-compat attach | **shipped this batch** |
| SGLang | `openai:host:port/model` | throughput rival, DSA backend | OpenAI-compat attach | **shipped this batch** |
| llama.cpp / ollama | `openai:host:port/model` | GGUF local ecosystem | OpenAI-compat attach | **shipped this batch** |
| DFly2/DFlash2 | native | SOTA spec decoding for the sparse family | `crates/mtp/src/dfly2.rs` | **shipped this batch** |
| mistral.rs / candle / burn / Atlas / gr8 / Infire | — | ideas, goldens, validation | none (watch) | surveyed here |

## 8. Adding a model — the runbook

1. **Is it DeepSeek-lineage (MLA-family)?** → native route: extend
   `deepinfer-runtime`'s `ModelConfig` + loader mapping; the CPU
   golden + device goldens pin bit-exactness. (DFly2/DSpark/DFlash
   speculation applies automatically.)
2. **Does tessera load it?** (`hf:owner/name` from `config.json`) →
   sidecar route: set `"tessera": {"model": "hf:owner/name"}` or
   `DEEPINFER_SERVER_TESSERA_MODEL`; check the recipe catalog for a
   pinned, tuned recipe first.
3. **Is it one of NInfer's pinned artifacts?** → `ninfer` config
   section with the artifact path (+ `--spec dflash2`), served as
   `model: "<artifact-stem>"`.
4. **Anything else already running?** (vLLM, SGLang, llama.cpp,
   ollama, remote tessera) → `compat` config section or
   `openai:host:port/<model-id>` spec — zero child management.
5. **None of the above and performance-critical?** → port natively
   using candle's implementation of the architecture as the golden
   reference, tessera's description as the auto-detect layer for the
   interim.

## 9. What this batch landed

* `crates/mtp/src/dfly2.rs` — the DFly2/DFlash2 drafter: KV sharing
  (borrowed `TargetKv`), index sharing (`Selection`, one-step-early,
  causality + ring window + ~2K cap), block-parallel drafting with
  intra-block correction, grouped dynamic causal conv, bilinear
  top-k selector (SVD-rank option), tiered Act-PCA shortlist head,
  `verify_rejection_sampling` (pinned RNG accounting, exact-sampling
  identity property-tested), `pair_target_layers`. 15 tests incl. a
  prop fuzz.
* `crates/tessera/src/ninfer.rs` — `NinferServe` (managed sidecar),
  `OpenAiCompat` (attach client), `default_model_id`.
* `crates/tessera/src/route.rs` — `ninfer:` / `openai:` model specs,
  `Route::Ninfer` / `Route::OpenAiCompat` (hardware-independent).
* `crates/tessera/src/bin/mock-ninfer-serve.rs` +
  `tests/ninfer_test.rs` — the NInfer process contract, mocked and
  pinned end-to-end (8 lifecycle tests).
* `crates/server/src/proxy.rs` — the generic `ChatSidecar` relay core
  (ProxyOutcome + SSE relay + 502 shape), impls for all three engines.
* `crates/server/src/foreign.rs` — the NInfer + compat proxy routes;
  `tessera.rs` refactored onto the shared core.
* `crates/server/src/config.rs` — `ninfer` and `compat` sections,
  `NINFER_SPEC_BACKENDS` validation, `DEEPINFER_SERVER_NINFER_*` /
  `DEEPINFER_SERVER_COMPAT_*` env overrides, startup validation.
* 7 end-to-end proxy tests (`tests/foreign_proxy.rs`): model-matched
  routing, native passthrough, SSE relay, compat attach to a live
  engine, 502-on-dead-endpoint, config validation.

## 10. Sources

* kindlingai/tessera — repository (cloned, Dec 2026): README,
  AGENTS.md, workspace layout, `engine/{models,rules,ir,plan,speculate}`,
  `engine/models/dense/src/dflash`, `engine/rules/attention/src/dflash_conv.rs`,
  `engine/speculate/src/dfly_draft.rs`, `engine/engine/src/batch_dfly.rs`,
  CHANGELOG.
* DFly2 — arXiv:2611.34776 (abstract); marktechpost 2026-11-26
  ("Speculative Decoding That Reuses the Target's Sparse KV Cache"):
  method numbers (τ, speedups, memory); alphaxiv/paperdigest listings.
* Neroued/ninfer — repository (cloned, Dec 2026): README,
  `docs/serving.md`, `docs/cli.md` excerpts, `src/{serve,models,artifact}`.
* vLLM — docs.vllm.ai "Adding a New Model" (v0.6.5), "Supported
  Models" (Transformers backend + `ALL_ATTENTION_FUNCTIONS`),
  `vllm/model_executor/models/registry.py`.
* SGLang — "How to Support New Models"; the attention-backend support
  matrix (sgl-project docs).
* mistral.rs — repo + HF blog (v0.5.0: FA3 + PagedAttention) +
  clore.ai guide.
* candle — github.com/huggingface/candle (repo state Dec 2026);
  transformers "Candle" integration doc.
* burn — burn.dev + tracel-ai/burn.
* Infire — Cloudflare blog "How we built the most efficient inference
  engine for Cloudflare's network".
* Atlas — NVIDIA developer forums "Introducing the Atlas Inference
  Server and Engine" (DGX Spark / GB10 projects).
* gr8, Crane, tiny-llm, candle-vllm, Rust-on-MI355X — repositories /
  write-ups as cited in §5.
