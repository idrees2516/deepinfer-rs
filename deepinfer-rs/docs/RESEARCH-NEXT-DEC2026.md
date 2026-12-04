# What should be done next (Dec 4, 2026) — the post-M4, post-engines-lane research report

The in-depth answer to "what next", grounded in (a) the tree state
after this batch (M4 lane + the DFly2/NInfer/OpenAI-compat engines
lane landed; 975 tests / 23 crates green) and (b) a fresh survey of
the external field (everything below names a source; nothing is from
memory alone). Companion docs: `ENGINES-2026.md` (the engine
landscape), `NEXT-UPGRADES.md` §6–§9 (the closed P0/P1/N/L/D ledger),
`A-SERIES.md` (the sparse/MHC/spec deep dive), `RESEARCH-LOOPED-EBM.md`
(loops + energies).

**TL;DR — the six tracks, ordered by (value × time-box):**

1. **C1. M4 day-0 native readiness** — MiniMax M4 open weights are
   "weeks" out; the m4 crate must become servable (loader + engine
   wiring + MSA2 as a CSA2 layer mode) before the weights drop.
2. **C2. The GLM-5.4 loop recipe** — the production loop design is
   now public and concrete (per-pass KV planes, gated inter-pass
   updates, sparse-index reuse, hybrid memory); L2/L3 stop being
   research and become a port of a shipped design.
3. **C3. Decisions / Score API** — SGLang `/v1/decisions` +
   `/v1/score`, vLLM `/v1/systemone`, NVIDIA Dynamo's decision
   reference: a new serving-surface category we can own in Rust.
4. **C4. CI is dead — fixed this batch** — the workflow sat inside
   `deepinfer-rs/` where GitHub never registers it; it now lives at
   the repo root with `working-directory`.
5. **C5. Sparse-attention memory hierarchy unification** — XM-Sparse
   (KV + K-index offload), the M4/LSA tier designs and our MFlashKV
   converge on one substrate.
6. **C6. DFly2 into the serve path** — SGLang's DFlash2 fix log
   validates the CPU port; the device lane is the follow-through.

---

## 0. What this batch changed (the starting line)

| Lane | Status |
|---|---|
| TALA isolation | PR #1 open (head `c151e8b` on `tala`, base `main`), mergeable: true, pure additive +4298/−0 across 6 files |
| M4 (MSA2 + MFlashKV) | landed (`crates/m4`, 35 tests, profiled: decode is projection/dot-throughput-bound under the sequential-f32 contract; the §3.3.1 speculative trick is GPU-shaped — 0.85-0.93x on CPU, fallback rate 6-11% is the telemetry signal) |
| DFly2/DFlash2 native drafter | landed (`crates/mtp/src/dfly2.rs`, 15 tests incl. the exact-sampling prop fuzz) |
| NInfer sidecar + OpenAI-compat attach | landed (`deepinfer_tessera::ninfer`, `crates/server` proxy/foreign, `ninfer:`/`openai:` model specs, 8 lifecycle + 7 e2e proxy tests) |
| Paper corpus | `paper/m4.txt` + TALA sources in-repo |
| README | refreshed (975/23, m4 + engines rows) |

The `paper/` corpus makes `crates/m4` citable against a checked-in
source; the engines lane closes every "if required" clause from the
NInfer/DFlash2 directive.

## 1. The field since the last survey (what changed outside)

* **MiniMax M4 shipped Dec 3** (minimax.io/blog/m4): 2.74T total /
  66B active, 1M context, 68 attention layers all MSA2; MFlashKV keeps
  hot blocks + indices in HBM and offloads the rest to SSD with
  lookahead-hiding; 4x per-token KV reduction, 4.48x prefill / 8x
  decode throughput claims; **open weights "in the next few weeks"**
  after safety evals; optimized for Huawei 950DT and T-Head Zhenwu
  M890 (3x Kimi K3.1 on GB300 with 50% of the HBM and 13% of the
  compute — the non-NVIDIA-target claim); API $0.80 / $3.10 / $0.05
  per 1M in/out/cached.
* **GLM-5.4 (Nov 23, Z.ai's first Loop Transformer flagship)**: 750B,
  loops 28 GLM-5 layers twice, with three *serving-visible* design
  choices — (a) per-token gated inter-pass updates, (b) a hybrid
  memory cache: pass 2 reuses pass 1's sparse cache + a local
  sliding window (not a second full KV plane), (c) pass 2 **reuses
  pass 1's sparse attention indices** (no re-indexing). Known
  failure mode: "marathon thinking" loops; adaptive compute (harder
  tokens → more iterations) is their named open direction.
* **Inkling 2 Mini on vLLM (Nov 20, day-0)**: looped MoE, middle 12
  layers × 3 passes, per-pass KV caches, gated messages between
  passes, fused kernels, DSpark. vLLM now ships loop support with
  per-pass KV as a matter of course.
* **SGLang v0.5.21→v0.5.23**: Decisions API (`/v1/decisions` — typed
  choice/yes_no questions, per-label probabilities + `label_mass`)
  and Score API (`/v1/score`); PPLX-Decider models; megakernel
  low-latency mode (44% GB300 / 75% MI350X); Paged Experts (MoE
  larger than VRAM on one consumer GPU, 30x vs CPU offload); LoRA on
  quantized MoE; HiCache L3 for MLA decode-CP; **seed
  rejection-sampling drafts for deterministic inference**; CUDA
  attention DP for DFlash/DFlash2; a steady stream of DFlash2
  correctness fixes (NaN score rows, verify mask policy, grouped-conv
  tap isolation) — i.e. our DFly2 port's exact hard edges, now with
  upstream's answers public.
* **vLLM**: `/v1/systemone` (structured decisions + generic parsers)
  alongside SGLang's; Inkling 2 Small day-0 (attention residuals,
  relative-bias attention decode kernel, fused all-reduce); the RL
  surface hardening — RDT sharded weight transfer (Ray Direct
  Transport), NCCL/CUDA-IPC weight-sync routes, pause mode; vLLM-GR
  (generative recommendation as a vertical).
* **NVIDIA Dynamo**: a Rust `dynamo-runtime` crate on crates.io
  (v1.7.0, Nov 24) and a **Decision API reference** documenting the
  "supported text-evaluation subset of OpenAI Decisions and
  Jev/TypeSafe System One" — the decisions surface is standardizing.
* **ninfer (Nov 25)**: BF16 linear-attention recurrent state
  (`linear_state_dtype` — the GDN/KDA-class models), flat decode
  graphs, speculative-execution docs, Qwen3.6-35B-A3B with CPU
  expert offload, NVFP4 artifacts, multi-part artifacts (Flash Next
  101 GiB/4 files, GLM 178 GiB/6), a Vue dashboard, Docker.
* **New papers (Nov–Dec 2026, the sparse-memory tier)**:
  **XM-Sparse** (arXiv:2611.22280) — first sparse-attention offloading
  over scale-up memory pools, offloading **both the KV and the
  K-index caches**; SAC (arXiv:2606.19746) — disaggregated KV for
  sparse attention over CXL; entropy-triggered KV refresh
  (arXiv:2611.38285); self-indexing compressed keys
  (arXiv:2603.14224); UNIQUE universal top-k (arXiv:2605.27740).
* **New Rust engines**: shimmy (6k stars, pure-Rust WebGPU, GGUF
  native, OpenAI-compatible — the WebGPU backend direction),
  atlas (Avarok), paddler (1.7k, load balancer), furnace (burn
  serving), pmetal (Apple MLX), candle-vllm, Crane. None changes the
  integration matrix (tessera/NInfer/compat cover the serving seams);
  shimmy's WebGPU angle is the only genuinely new hardware story.
* **FlashMLA (Nov 26)**: fused Ascend 950 sparse-attention kernel —
  the NPU lane keeps deepening (watch item; no action).

## 2. C1 — M4 day-0 native readiness (the time-boxed window)

**Why now.** M4's weights are weeks out (their own words). When they
drop, "day-0 support" is a claim only an already-ready stack can
make — and ours is the only Rust stack with the serving shapes. The
CPU-golden m4 crate is the reference; the gap is between it and the
serving plane.

**The gap, concretely** (m4 is standalone today — nothing in
`deepinfer-runtime`/`deepinfer-server` can execute it):

1. **Config + loader**: `crates/m4/src/config.rs` is
   Philox-weights-shaped. Add an HF `config.json` → `M4Config` parse
   (the 68-layer geometry, H_q/H_I/d_h/d_I/B_k/k/W/m operating
   point) and a safetensors tensor-name → `m4::weights` binder
   (`crates/m4/src/weights.rs` gains a `from_safetensors` mirror of
   `runtime/weights.rs` naming conventions). Weights land as a
   standard HF repo (their M3.1 pattern) — check the layout the day
   they publish and pin golden tensor maps.
2. **The engine seam**: `M4Model` (attn + indexer + lookahead
   stages wired over `mflashkv` pages) implementing the
   `TokenEngine` trait (`crates/server/src/engine.rs`) — prefill
   write-through, per-token decode with the m-layer lookahead
   schedule (the crate's `serve.rs` loop is the template; port it
   onto scheduler admission).
3. **MSA2 as a CSA2 layer mode**: `crates/dsa/src/mode.rs` already
   has the per-layer-mode system. MSA2's shared-KV MQA + compressed
   indexer is a new `LayerMode::Msa2` arm on the CPU side (the m4
   crate's kernels, called per layer) — one mechanism, two entry
   points (the standalone crate stays the golden).
4. **Device kernels** (post-weights, GPU-side): shared-KV MQA decode
   (kernels/attention.cu), the FP16 packed-u32 top-k select on
   device (select.rs's u32 trick maps to a warp-scan), the E4M3 page
   round-trip in kvcache.cu, the MFlashKV planner driving
   cudaMallocAsync/H2D streams — exactly the m4_bench-measured
   GPU-shaped parts (the speculative online-softmax lane and the
   planner's latency-hiding).
5. **tessera Leg-A mapping**: `crates/tessera/src/config_map.rs`
   gains an MSA2 description family so `hf:MiniMax/M4` routes the
   tessera backend as the any-hardware fallback while the native
   path covers CUDA.
6. **Watch**: the companion cache-policy paper M4's text cites
   (admission control at pinned capacity — our bench found the same
   boundary); fold its policy into the HBM slot cache when published.

**Effort**: M for (1)–(3) (CPU, fully golden-testable now), L for
(4)–(5) (after weights). **Unlock**: the only first-mover window in
the whole field survey for this repo.

## 3. C2 — the loop recipe is no longer research (L2/L3 retarget)

**Why it changed.** RESEARCH-LOOPED-EBM.md planned L2/L3 (per-pass KV
planes, K-bucketed graphs, elastic K) against *academic* loop
designs. GLM-5.4 + Inkling 2 Mini make the production recipe public
and concrete — and it is *cheaper than the academic one*:

* pass 2 reuses pass 1's sparse attention **indices** (no re-index);
* pass 2's KV is pass 1's **sparse cache + a local sliding window**
  (not a full second plane) — the "hybrid memory cache";
* inter-pass state updates are **gated per token** (stability);
* vLLM's shape: per-pass KV caches + gated messages between passes.

**Edit map** (retargeting the L-series onto this recipe):

1. `L2` (per-pass KV planes) becomes **hybrid per-pass planes**:
   pass > 1 gets (shared sparse plane from pass 1's index sets) +
   (own SWA ring), not a full clone — `runtime/model.rs`'s virtual
   per-(layer, pass) slot mapping already expresses the plumbing;
   the change is the slot *policy*, in `LayerPlan`-shaped form
   (`dsa/mode.rs` retention bounds are the vocabulary).
2. `L3` (K-bucketed graphs) plus **index reuse**: the graph captures
   per-pass core steps; the index-set tensor is an input carried
   across passes (device cells already exist for exactly this
   pattern — the graph-safe constant-arg rule).
3. Gated inter-pass updates: `runtime/src/hc.rs` (the [N×N] stream
   mixing) is the right primitive — a per-token gate g(t) scaling
   the post-mix update; the mHC readout math already computes the
   pre/post pair. GLM-5.4's "first pass writes conservatively,
   second writes fully" is literally a gate schedule.
4. Marathon-thinking caps: the `HaltingPolicy` + `loop_count` knob
   from L4/L5 (energy telemetry lane, already landed on CPU) is the
   serving answer — expose `max_passes` per request; the energy ring
   is the halt signal. This is the **safety surface** both GLM-5.4
   and Inkling admit they need.

**Effort**: M for (1)–(3) CPU-side with the L1 topology + L4
telemetry already in; M-L for the device arms. **Why it matters**:
every frontier family (GLM-5.4, Inkling, and the looped-KDA
variants ninfer now runs) has a loop story; serving loops well is
table stakes for 2027.

## 4. C3 — Decisions/Score: the new API surface category

**The evidence.** SGLang v0.5.21 shipped `/v1/decisions` (choice +
yes/no questions, per-label softmax probabilities, `label_mass` —
how much mass landed on offered labels) and `/v1/score` (all
candidates in one request); v0.5.22 added PPLX-Decider models; vLLM
answered with `/v1/systemone` and its releases advertise "structured
decisions and generic parsers"; **NVIDIA Dynamo documents a Decision
API contract** ("the supported text-evaluation subset of OpenAI
Decisions and Jev/TypeSafe System One"). This is standardizing into
an "OpenAI Decisions" contract the way `/v1/chat/completions` did.

**Why we can own it in Rust.** A decisions call is: render the chat
template → one prefill (no decode loop) → mask the sampler to the
label token span → report per-label probabilities + `label_mass`. We
have every part: the tokenizer/template lane, the grammar mask
machinery (byte-level, so label-span masking is trivial), the
per-sequence Philox sampling (deterministic scoring), and EBM
rerank/energy telemetry for the confidence story. Zero decode means
it is prefill-bound — the SGLang analysis (classification without
generation prices) applies to us unchanged.

**Edit map** (small, high-leverage):

* `crates/server/src/api.rs`: two routes — `POST /v1/decisions`
  (`{model, question, question_type: choice|yes_no, labels: [...]}` →
  `{answers: [{chosen, probabilities, label_mass}]}`) and
  `POST /v1/score` (`{model, input, candidates: [...]}` → per-
  candidate scores, one prefill each or the batched form).
* `crates/sampler`: a `score_labels` entry — the constrained
  argmax/probability form of `sample_with_info` over a label-span
  mask (the grammar-mask split already routes constrained requests;
  this is the read-only variant).
* The engines lane pays off immediately: decisions route through the
  same `ChatSidecar` proxy if the named model is foreign (model-matched
  routing already handles it), so one endpoint serves native +
  tessera + ninfer + vLLM/SGLang attach.
* Stretch: pair with `energy.rs` — an EBM-flavored `label_mass`
  calibration (E3's rerank scorer) as the differentiator.

**Effort**: S-M. **Positioning**: no Rust engine ships this; the
`label_mass` contract is documented (SGLang docs + Dynamo reference)
so we implement against a written spec, not a guess.

## 5. C4 — CI resurrection (done this batch; verify)

The workflow lived at `deepinfer-rs/.github/workflows/ci.yml` —
GitHub registers workflows only at the **repository root**
`.github/workflows/`, so CI had **never run** (0 runs, and the
workflows API listed nothing). Fixed this batch: moved to the repo
root with `defaults.run.working-directory: deepinfer-rs` (all four
jobs — fmt, the clippy `-D warnings` + full test suite + the
deterministic modeled-trace sha256 lane, the offline NVRTC+ptxas
kernel gate, the manual proofline profile job).

*Follow-through on the push*: confirm the run goes green on this
commit; if the clippy `-D warnings` gate trips on the pre-existing
dsa warnings (doc-list indentation, `div_ceil`, loop-counter —
currently only warnings), either fix them (they are small, mechanical
edits in `crates/dsa`) or scope the gate to `--workspace` minus
documented exceptions. The 975-test suite and the trace hash are
already verified locally.

## 6. C5 — unify the sparse-attention memory hierarchy

**The convergence.** Three independent designs now agree on the
shape: **M4's MFlashKV** (SSD tier, HBM slot cache, hot block+index
pins, lookahead-hiding planner — our port), **LSA's** neural-memory
indexer + proactive KV fetch (A2 seam, `mla/cache.rs::FetchHook`
already exists for it), and **XM-Sparse** (offloading *both KV and
K-index* over scale-up memory pools; SAC the same over CXL). The
K-index cache is a first-class tier citizen in all three — and our
DSA2 indexer keeps a separate index cache beside the KV pages
already.

**Edit map**:

1. Generalize `m4/src/mflashkv.rs`'s tier/slot/planner contract into
   the shared seam the DSA family can drive: the 4 KiB page + LRU
   slot + pin + planner abstractions behind a trait
   (`crates/m4` stays the golden; the runtime's L2 tier
   (`runtime/prefix_cache.rs`) and the paged pools adopt the same
   interface for index pages).
2. Index-cache offload for CSA2: the lightning index cache gets the
   same spill/page-in hooks the KV L2 tier has (the U-series L2
   pattern, applied to `IndexKeyState` blocks).
3. The DFly2 tie-in: `Selection` (one-step-early index sharing) over
   an offloaded index is exactly XM-Sparse's premise — the ~2K-key cap
   makes a spilled selection cheap to page in.

**Effort**: M. **Payoff**: one memory hierarchy for DSA2/MSA2/LSA —
the 1M-context regime every 2027 model is aiming at.

## 7. C6 — DFly2 into the serve path + the SGLang fix-log parity pass

SGLang's v0.5.21–23 DFlash2 items are a public checklist of the hard
edges our CPU port already handles (NaN score rows → our
`is_finite` guards; grouped-conv tap isolation → our per-request
causal in-block mask) and the ones that only exist on the device lane
(CUDA attention DP for DFlash/DFlash2; block verification — our
`verify_greedy_blockwise` is already in; draft-extend graph capture).
The follow-through on our side:

1. `SpecDrafterChoice::Parallel` + a `Dfly2` arm in
   `crates/server/src/engine.rs` — the drafter family (chain/block/
   parallel/dfly2) selectable per request, `TargetKv` fed from the
   live paged KV (borrowed view, the no-own-KV claim preserved), the
   `Selection` from the running indexer state.
2. Device: the fused block draft head (A4's `ParallelDraftHead` is
   the template) with the target-KV fused reads; the m4_bench
   measurement discipline (projection/dot-bound on CPU) is the
   model for the device budget.
3. `ninfer`-side parity: `--spec dflash2` passthrough already lands
   this batch; document the companion-weights requirement in the
   config docs (their DFlash2 needs drafter weights in the artifact).

## 8. What NOT to do next (the deliberate non-goals)

* **No Ascend/NPU lane** despite the FlashMLA Ascend kernels — a
  second driver-ABI stack (`cann`-class) breaks the dlopen story;
  watch only (M4's Huawei targets make it tempting; the tessera/
  compat routes cover serving).
* **No WebGPU backend** (shimmy's 6k stars notwithstanding) — our
  NVRTC/hipRTC JIT covers the compute lanes that matter; WebGPU is
  a browser-portability story, not a throughput story.
* **No gRPC** (unchanged; the decisions surface is the answer to the
  same need at the HTTP layer we already own).
* **No multi-LoRA before N2/N9** — grouped-NVFP4 (the biggest FLOPs
  win) and the EP serving plane outrank it; SGLang shipped LoRA-on-
  quantized-MoE this cycle, so it stays on the ledger at N4.
* **No length-prediction admission heuristics** (JIL attack note,
  unchanged).

## 9. Order (the one recommendation, restated)

1. **C4 verify** — watch the first CI run on this push; fix any
   gate trips (mechanical).
2. **C1 steps 1–3** (M4 loader + engine seam + MSA2-as-layer-mode)
   — the weights window gates everything else in that track.
3. **C3** (decisions/score endpoints) — small, spec'd, first-mover
   for a Rust stack; rides the engines lane we just shipped.
4. **C2 retarget** (hybrid per-pass planes + index reuse + gates;
   marathon caps surface) — L2/L3 against the shipped recipe.
5. **C5** (tier unification) and **C6** (DFly2 serve path) as the
   next kernel-side batch; N1 (on-hardware golden_run battery) and
   N2 (grouped NVFP4) remain the hardware-gated tracks they were.

## 10. Source register (this report)

* MiniMax M4 — minimax.io/blog/m4 (architecture, MSA2/MFlashKV
  descriptions, 4x/4.48x/8x claims, open-weights-in-weeks, Huawei
  950DT / Zhenwu M890 positioning, pricing); venturebeat.com and
  marktechpost (Dec 3 2026 coverage); 1min.ai (release date).
* GLM-5.4 — z.ai/blog/glm-5.4 + docs.z.ai/guides/llm/glm-5.4
  (loop design: gated updates, hybrid memory cache, index reuse,
  marathon-thinking); 4geeks.com analysis (Nov 24: 750B, 28-layer ×2,
  30B ablation numbers).
* Inkling 2 Mini / Small on vLLM — vllm.ai/blog (Nov 20 / Nov 12
  2026: per-pass KV, gated messages, attention residuals).
* SGLang — github.com/sgl-project/sglang/releases v0.5.21–v0.5.23
  (Decisions/Score APIs, megakernel, Paged Experts, LoRA-on-MoE,
  deterministic seeded rejection-sampling drafts, DFlash2 fixes,
  CUDA-attention-DP for DFlash/2); lmsysorg.mintlify.app decision-
  models docs; spheron.network Decisions API explainer (contract:
  question/labels/question_type, label_mass).
* vLLM — github releases ("structured decisions and generic parsers:
  the new POST /v1/systemone endpoint", Inkling family); docs.vllm.ai
  (RL: batch invariance, pause/resume, RDT); vllm.ai RDT blog;
  docs.nvidia.com Dynamo (dynamo-runtime crate + Decision API
  reference: "OpenAI Decisions and Jev/TypeSafe System One subset").
* ninfer — github.com/Neroued/ninfer (Nov 25 state: BF16 linear
  recurrent state, flat decode graphs, 35B-A3B offload, NVFP4
  artifacts, multi-part artifacts, performance tables).
* Papers — XM-Sparse arXiv:2611.22280 (KV + K-index offload over
  scale-up pools); SAC arXiv:2606.19746 (CXL); entropy-triggered KV
  refresh arXiv:2611.38285; self-indexing keys arXiv:2603.14224;
  UNIQUE arXiv:2605.27740.
* Rust engines — arewelearningyet.com/llms (shimmy, atlas, paddler,
  furnace, pmetal, candle-vllm, Crane, dynamo-runtime listings with
  dates/stars); github.com/Michael-A-Kuykendall/shimmy (WebGPU
  architecture read).
* FlashMLA Ascend — mlq.ai / deepseek repo news (Nov 26 fused
  Ascend 950 sparse kernel).
* tessera — repo state Dec 4 2026 (recipes incl. hy4-flash 1M-ctx
  PRO 6000 + DFly2, glm53-gb10x4, qwen3-graph wasm recipe module);
  issue #341 (preview release tracking, closed Dec 1).
