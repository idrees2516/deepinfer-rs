# Loops and energies: looped / recurrent-depth models and energy-based modeling — research report and system-impact plan (Dec 2, 2026)

Research grounding for the next architecture tier: **looped transformers**
(GLM-5.4-class) and **energy-based modeling**, and what each does to this
engine. All claims are web-sourced (§9, accessed 2026-12-02); where a number
is a single-vendor claim it is attributed as such. This is analysis plus a
plan (the L-series, §7) — no code in this batch. Companion edits:
`docs/NEXT-UPGRADES.md` §9; the diffusion / next-concept half of this
program lives in `docs/RESEARCH-DIFFUSION-NEXT-CONCEPT.md` (same date,
merged roadmap in its §6).

---

## 0. Executive summary

1. **Looping went to production.** Z.ai's GLM-5.4 (Nov 23, 2026) is "our
   first Loop Transformer" [1]; Thinking Machines' Inkling 2 Mini (Nov 2026)
   loops its middle 12 layers three times [3][4]. vLLM shipped **day-0
   looped-model support with per-pass KV caches** [5] — a serving engine that
   cannot express "run layers 27–54 twice with shared weights" cannot serve
   this family at all. This is now a parity item, not a research item.
2. **Two severity tiers.** *Fixed-K* loops (every production model today:
   GLM-5.4, Inkling 2 Mini, Nanbeige 4.2, Dory 1.0) are mechanical — an
   unrolled layer list with shared weight views, KV planes per pass, FLOPs
   and weight/KV traffic multiplied by the loop shape. *Adaptive/elastic-K*
   (the UT/ACT lineage, Ouro's learned exit gates, elastic latent recurrence,
   Mixture-of-Recursions' per-token depths, TAPS convergence halting) makes
   the iteration count a runtime variable — which changes the scheduler
   contract, the CUDA-graph story, and the QoS surface.
3. **The known failure mode is a serving problem.** Both production looped
   models admit over-long "marathon thinking" loops [1][3][19]; Z.ai lists
   adaptive compute (harder tokens get more iterations) as open work [1].
   The serving-side fix — convergence detection and early halting — is
   training-free and measured at up to **1.56× wall-clock speedup at matched
   accuracy** (TAPS) [11].
4. **Energy-based modeling enters the serving stack on three concrete
   lanes.** (a) *Convergence telemetry*: attention is one step of
   modern-Hopfield energy descent [36][37], so a looped model's iteration
   carries a descent scalar you can expose and halt on — TAPS's
   progress/fluctuation decomposition is exactly an empirical descent-rate
   estimator [11]. (b) *Verifier energy composition*: Best-of-N + verifier
   heads is EBM machinery [29][41][42]; our `n>1` completions are one energy
   head away from EBM reranking. (c) *Sequence-level residual EBM heads*:
   the Deng-2020 → EDLM (ICLR 2025) line puts a bidirectional residual
   energy over a whole sequence, with parallel importance sampling and a
   1.3× sampling speedup in the diffusion setting [30][31][32].
5. **DeepInfer today: no loop support (parity gap vs vLLM), no energy
   telemetry (a first-mover lane — no engine ships it).** The plan (§7):
   L1 LoopSpec topology → L2 per-pass KV planes (FP4 loop planes +
   KV-sharing knob) → L3 K-bucketed graphs with masked elastic tails →
   L4 energy telemetry + convergence halting → L5 loop-aware server surface
   (effort tiers, loop caps, energy rerank) → L6 P/D loop economics →
   L7 pass-affine megakernel.

---

## 1. Part A — looped / recurrent-depth models

### 1.1 Mechanics

A looped (a.k.a. recurrent-depth, looped-depth-sharing) transformer applies
the same layers several times; hidden states from one pass become the inputs
to the next [2]. The shape is:

```
layer applications = pre  + (core × K)  + post
```

- **GLM-5.4**: 78 distinct decoder layers; layers 1–26 once, 27–54 (28
  layers) **twice**, 55–78 once → **106 layer applications per token** from
  78 layers of weights [2][20][26].
- **Inkling 2 Mini**: 24 layers; the middle 12 run **three** times with
  shared weights → **48 layer applications per token** [3][6].

Two mechanical details matter for inference engines:

- **Input injection.** The ICLR-2024 looped-transformer result (a 1-layer
  looped model matching a 12-layer baseline at 0.79M vs 9.48M parameters)
  found that re-adding the input at every step (`Y_t = M(Y_{t-1} + P)`) is
  what keeps the loop stable beyond its trained count — without it the
  output drifts as soon as you exceed the trained pass count [9]. A serving
  engine must reproduce the exact residual/injection form the checkpoint
  was trained with, per pass — this is a graph-topology fidelity item, not
  an optimization.
- **Looped MoE re-routes per pass.** Inkling 2 Mini is a looped MoE (8 of
  128 experts per layer) [3]: each pass through the core re-runs the
  router, so expert traffic scales with K, not with layer count.

### 1.2 Research lineage (2018 → 2026)

| Year | Work | What it established |
|---|---|---|
| 2018 | Universal Transformers (Dehghani et al.) [10] | shared-weight recurrence + **ACT dynamic halting per position** (note: ACT-style halting has patent filings — US20260289239A1 [10]) |
| 2024 | Looped Transformers are Better at Learning Learning Algorithms (Yang et al., ICLR) [9] | 1-layer × L ≈ 12-layer on in-context learning; input injection |
| 2025 | Reasoning with Latent Thoughts (Saunshi et al.) [8] | looped models generate "latent thoughts"; looped models have an inductive bias toward reasoning benchmarks **despite worse perplexity**; looping ≈ implicit CoT |
| 2025 | Recurrent Depth / Huginn (Geiping et al., NeurIPS) [7] | iterate a recurrent block to arbitrary depth at test time; 3.5B/800B-token PoC reaching up to a 50B-compute-load equivalent on reasoning benchmarks |
| 2025 | Mixture-of-Recursions (Bae et al., NeurIPS) [12] | **per-token recursion depth routing** + recursion-wise KV caching + recursive KV sharing |
| 2026 | Scheduling Recursive Reasoning in Looped Transformers (TRACE/TAPS, Wang) [11] | training-free convergence halting and step-size adaptation; up to **1.56× wall-clock at matched accuracy** |
| 2026 | Elastic latent recurrence (One Model to Loop Them All) [16] | "elastic depth": train over a **range of loop counts**, serve at **any K in range** — the loop count becomes a serving-time knob |
| 2026 | KV-side follow-ups | KV Cache Quantization for Looped Transformers with **2-bit residuals** [13]; **BeNice! KV-sharing** (reuse the final recurrence's KV for earlier recurrences) [14]; per-loop KV planes as the framing [15] |
| 2026 | Family papers | Hyperloop Transformers [18], LT2 linear-time looped transformers, SpiralFormer multi-resolution recursion, Inner Thinking Transformer (ACL 2025) [27], Depth-Adaptive Transformer (Meta) [28] |

Additional production signal: reporting on OpenAI's Astra claims recurrent
depth — hidden reasoning loops inside the model — is in use at the frontier
too [24]. And the family matters to *us* specifically: GLM-5 (Feb 2026,
744B total / 40B active) already integrates **DSA** [25] — DeepSeek Sparse
Attention, the `deepinfer-dsa` surface — so a looped GLM-5.x-class
checkpoint with DSA + MLA is exactly the intersection this engine is built
for.

### 1.3 Production looped models (Nov 2026)

| Model | Weights | Loop shape | Layer applications | Halting | Notes for serving |
|---|---|---|---|---|---|
| **GLM-5.4** (Z.ai, Nov 23, 2026) | ~750B (Z.ai claims 2T–3T-class intelligence [1][19][26]) | 26 / 28×2 / 24 | **106** | fixed K=2 today; adaptive compute listed as open work [1] | 1M context, 128K output, multimodal in / text out [19]; effort tiers low/med/high/max [21][22]; "marathon thinking" loop admission [1] |
| **Inkling 2 Mini** (Thinking Machines) | 26.4B total; 3.4B active single-pass; **5.4B active with 3 passes** (+1.0B per extra pass) [3] | 6 / 12×3 / 6 | **48** | fixed K=3 | MoE 8/128; hybrid local/global attention; **NVFP4/MXFP8 checkpoint (~20 GB)** [3]; day-0 vLLM/SGLang support [3][5]; can get stuck in long reasoning loops [3] |
| Nanbeige 4.2 3B | 22 layers | 22×2 | 44 | fixed K=2 | ~75% token efficiency of the standard shape [2] |
| Ouro-Thinking 2.6B | 48 blocks | 48×(1..4) | up to 192 | **learned exit gate** (Q-exit rule: first step whose cumulative exit probability crosses a threshold) [2] | per-(layer,pass) cache indices; 1.5 MiB/token bf16 KV at 4 passes [2] |
| Dory 1.0 4B | 36 blocks | 8 + 20×2 + 8 | 56 | fixed K=2 | prelude/core/coda layout made explicit [2] |

### 1.4 Halting taxonomy (what the engine must support)

1. **Fixed K** (all current production models): the pass count is a model
   constant. Nothing data-dependent crosses the serving boundary; the
   forward graph is static.
2. **Learned exit gates** (Ouro): a halting head emits per-pass exit
   probabilities; a cumulative threshold (Q-exit) picks the stop [2]. A
   per-pass scalar readback + a policy evaluation between passes.
3. **Elastic K** (trained over a K range, served at any K in it) [16]:
   the pass count is a *request-time* parameter, like temperature — the
   API-level knob, not a scheduler decision.
4. **Token-routed depth** (Mixture-of-Recursions; Inner Thinking
   Transformer; Depth-Adaptive Transformer) [12][27][28]: different tokens
   take different depths inside one request — active tokens continue while
   finished tokens skip; requires masked per-pass kernels and
   recursion-wise KV bookkeeping.
5. **Convergence halting** (TAPS/TRACE) [11]: no learned head — track the
   trajectory's persistent-progress vs centered-fluctuation balance and stop
   (or re-scale updates) when progress collapses. Training-free; up to
   1.56× wall-clock at matched accuracy [11]. This is the lane that doubles
   as the marathon-loop QoS guard.

### 1.5 KV-cache semantics under looping

Four published strategies, in increasing aggressiveness:

1. **Per-pass KV planes** (what vLLM does for Inkling 2 Mini: "manages each
   pass's caches like any other cache layer" [5]; Ouro assigns "a separate
   cache index to every layer-pass combination" [2]). The cache looks like a
   (pre + core×K + post)-layer model. Cost: Ouro's example — 4 passes × 48
   layers × 16 heads × 128 dim = **1.5 MiB/token in bf16** [2] — i.e. the KV
   footprint multiplies by roughly the loop's share of layers.
2. **Final-pass KV reuse during decode** — reusing only the final pass's
   cache cut Ouro-class memory **4× with little performance loss** [2]
   (decode-time approximation; prefill still needs the full planes).
3. **KV-sharing** (BeNice!): the final recurrence's keys/values serve the
   earlier recurrences too, shrinking the recurrent-depth part of the cache
   [14] — the same idea made structural rather than decode-only.
4. **Quantized per-loop planes**: 2-bit residual quantization preserves
   distinct per-loop KV states at low precision [13]. This composes with
   our existing V4.1 KV formats (FP8 528 B/token, FP4 288 B/token) — a
   looped model wants **FP4 loop planes** exactly when the K-multiplier
   bites.

Mixture-of-Recursions adds the bookkeeping complement: cache KV **only for
tokens still active at each depth** (recursion-wise caching) [12].

### 1.6 The serving arithmetic (roofline view)

For the GLM-5.4 shape (78 weights, 106 applications; K=2 on a 28-layer
core) and Inkling (24 weights, 48 applications; K=3 on a 12-layer core):

- **FLOPs/token** multiply by applications/weights ≈ **1.36×** (GLM-5.4)
  and **2.0×** (Inkling) vs the same-depth non-looped stack. Inkling's
  active-parameter framing says it directly: 3.4B → 5.4B active per token
  [3].
- **Weight traffic/token** multiplies by the same factor at low batch
  (decode is weight-stream-bound; the core weights are re-fetched once per
  pass). At 750B scale nothing stays cache-resident across passes — but
  see §7 L7: a *pass-affine megakernel* can pin core weight tiles per SM
  and drop (K−1)/K of the core's weight traffic at small batch.
- **KV bytes/token** multiply by the loop-plane factor (§1.5) unless
  KV-sharing/final-pass reuse is on.
- **Token count/request drops.** The loop replaces output tokens with
  internal iterations: Inkling "reason[s] more per token and reach[es]
  answers in fewer tokens" [4]. Per-token cost ↑, tokens ↓ — net
  GPU-seconds per request can go either way; the *latency distribution*
  shifts (TTFT includes the ×1.36 prefill; decode steps are uniformly
  heavier).

---

## 2. Part A impact on DeepInfer, crate by crate

**The one-line version:** fixed-K looping is a *model-graph + KV-plane*
change with a ×(loop shape) multiplier on every floor in the Proofline
roofline; adaptive-K adds a *scheduler + graph + QoS* dimension; both
belong behind config, not behind new crates.

1. **`deepinfer-runtime` (model/device_model/config)** — a `LoopSpec` in
   the config schema: `{ prelude: 26, core: {first: 27, last: 54},
   passes: 2, epilogue: {first: 55, last: 78}, policy: Fixed { k } }`.
   The weight registry holds one copy of the core weights; the forward
   graph *unrolls* the core K times as distinct layer ids over shared
   weight views (the vLLM per-pass pattern [5]). Input-injection form is a
   per-checkpoint fidelity flag [9]. `HaltingPolicy` enum: `Fixed`,
   `ExitGate` (per-pass head + threshold), `Elastic { k_min, k_max }`,
   `Convergence { metric, threshold, patience }`.
2. **`deepinfer-mla` (paged KV + fp8cache) & the GPU paged pools** — the
   effective layer count becomes `pre + core×K + post`: every (layer,
   pass) plane is a distinct virtual layer in the page tables. Page-budget
   accounting, prefix-cache radix keys (loop planes hash into the same
   per-request chain), and the FP8/FP4 V4.1 KV layouts all apply **per
   plane** — the 288 B/token FP4 format is the natural answer to the
   Ouro-class 1.5 MiB/token growth [2]. Two knobs:
   `DEEPINFER_LOOP_KV=perpass|shared` (BeNice! [14]) and
   `DEEPINFER_LOOP_KV_DECODE_FINALPASS=1` (the 4× decode-side cut [2]).
3. **`deepinfer-scheduler`** — fixed K changes nothing structural (per-
   token work is still deterministic; the batch-invariance contract is
   intact). Adaptive K adds an *iteration budget* dimension: budget rows =
   Σ layers-unrolled per request; stragglers (requests still looping while
   others finished) are the new divergence source — the natural policy is
   MoR-shaped: finished tokens exit the pass, active ones continue [12],
   which our masked-grouped kernels already express (`active` cells).
   Marathon-loop **caps are mandatory**: `DEEPINFER_SERVER_LOOP_CAP`
   (per-request pass ceiling) + per-tier budget maps — both production
   models' admitted failure mode makes this a QoS requirement, not an
   option [1][3].
4. **CUDA graphs (`ServeGraphRunner`)** — fixed K: the graph simply
   contains more layers (K-bucketed prefill/decode graphs are unaffected
   in kind). Elastic K: capture **one graph per K ∈ [k_min, k_max]** (K
   ≤ 4 today, so ≤ 4 graphs — same bucketing pattern as `(sq, b)`);
   or one max-K graph with per-pass skip masks (the masked-GEMM `active`
   machinery) and wasted padding as the price. Data-dependent halting
   (exit gates, convergence) cannot exit mid-graph: the shape is
   *per-pass check between graph replays* (host-side on the scalar lane,
   §3.5) or device-side done-cells with masked tails.
5. **`deepinfer-pd` (P/D disaggregation)** — per-pass planes raise KV
   transfer volume by the loop factor (GLM-5.4 shape: ×~1.36 vs the
   78-layer equivalent): the shipper streams (layer, pass) planes as they
   finalize — protocol unchanged, plane count up. The economics shift:
   prefill compute ×1.36 on the prefill role; decode compute/token ×1.36
   but tokens/request ↓ (§1.6), so the decode role's per-request
   GPU-seconds may *drop* — P/D ratio planning and the least-parked
   router's load metric should key on unrolled-layer-seconds, not tokens.
6. **DSpark / `deepinfer-mtp`** — verification forwards cost ×1.36 (the
   verify chunk runs the looped graph); drafting is unchanged; acceptance
   economics change because rejected-tail rollback is more expensive per
   token. The adaptive-depth controller (per-request EMA) already adapts;
   the joint (draft depth × loop depth) controller is the interesting
   follow-up — loop depth is the *coarser* knob (bigger steps), so the
   natural hierarchy is loop-depth-first, draft-depth-second.
7. **`deepinfer-moe` / `ep` / `eplb`** — looped MoE re-routes per pass
   (Inkling is a looped MoE [3]): expert-parallel dispatch traffic and
   EPLB statistics scale with K; the symmetric-heap workspace either sizes
   ×K or streams per pass (per-pass dispatch, per-pass combine). EPLB
   rebalancing should aggregate router stats across passes.
8. **`deepinfer-dsa` / `swa`** — per-pass DSA indexer state and SWA rings
   (planes in the ring cache); Inkling's hybrid local/global attention [3]
   maps onto the SWA windowing machinery. If a GLM-5.x looped checkpoint
   keeps DSA (GLM-5 has it [25]), our `deepinfer-dsa` surface transfers
   as-is — per plane.
9. **`deepinfer-fp8` / NVFP4** — looped models ship 4-bit weights today:
   Inkling 2 Mini's checkpoint is **mixed NVFP4/MXFP8** (~20 GB for 26.4B
   weights) [3]. Our NVFP4 GEMM path (portable + tcgen05 `mxf4nvf4`) is
   the weight format this family uses; the Proofline profile already
   shows NVFP4 halving both the prefill compute floor and the decode
   weight-stream floor — looping *amplifies* that win because the same
   core weights re-stream per pass (§1.6).
10. **`deepinfer-prof` / Proofline** — traces need per-pass spans (NVTX
    ranges per pass, pass ids in kernel names); the roofline model gains
    loop multipliers on all three floors (FLOPs, weight bytes, KV bytes);
    new metrics: passes/token (actual vs budget), per-pass latency,
    halting-reason histograms, marathon-cap trips. Proofline attribution
    gains a "loop re-stream" component on the weight-stream floor.
11. **`deepinfer-server`** — API surface: `reasoning_effort` tiers
    (low/medium/high/max → pass-count map; GLM-5.4's model-side pattern
    [21][22]) and an explicit `loop_count` request parameter for elastic-K
    models ([16] — the loop count is a serving-time knob). Loop caps +
    per-tier budgets in the OpenAI-compatible surface; `n>1` + energy
    rerank is §4's lane.
12. **`deepinfer-tessera`** — the tessera description family needs a
    `Repeat(passes)` / cycle primitive over a layer group for Leg-A graph
    mapping (same category as the YOCO cross-decoder gap — an upstream
    watch item); TKV1 KV-handoff frames grow per-pass planes.

**Tests / house contract:** synthetic loop-arch checkpoints (LoopSpec
config + shared weights) with CPU goldens: (a) looped(K) vs manually-
unrolled-reference bit-identity; (b) prefix-cache / P/D / DSpark parity
under per-pass planes; (c) determinism under fixed K is unchanged;
adaptive-K policies get seeded, replay-deterministic policies (the
halting decision is a pure function of exposed scalars + seed).

---

## 3. Part B — energy-based models

### 3.1 Primer and the unifying lens

An energy-based model (EBM) defines a distribution through a scalar energy,
p(x) ∝ exp(−E(x))/Z, and is specified by three choices: the energy (what
the model represents), the inference procedure (sampling from or
optimizing the energy), and the learning method (fitting the energy to
data) [29][34][35]. The Nov-2026 tutorial "An Energy-Based Perspective on
Machine Learning" [29] goes further and uses EBMs as a single lens across
machine learning — discriminative models, generative models (GANs, flows,
diffusion, autoregressive), representation learning, RL, planning, and —
the two that matter here — **inference-time computation with verifiers**
and **energy composition as a principled way to combine learned models at
inference time** [29].

The engine-level consequences of that lens:

- an "energy" is just **a scalar a forward pass emits about a candidate
  state** — cheap to produce, cheap to move, composable by summation;
- verifier-guided selection (Best-of-N + verifier) *is* EBM machinery:
  sample N candidates, take the argmin-energy one [41][42];
- anything that iterates a state while a scalar shrinks (a looped
  transformer refining hidden states toward a fixed point) is running an
  approximate energy descent — which is exactly the loop story of Part A.

### 3.2 Attention as energy descent — why looped models are energy machines

Ramsauer et al. (2020) showed the attention update is one step of
modern-Hopfield-network energy descent: retrieval converges to attractors
that minimize an energy [36][37]. Iterated attention layers built on this
(the Associative Transformer runs Hopfield retrieval explicitly,
converging to attractors "minimizing the Hopfield energy" [38]).

So the loop of Part A and the energy of Part B are the same object viewed
from two sides:

- a **fixed-K loop** is a bounded number of descent steps — a truncated
  energy descent run to a schedule;
- an **adaptive-K loop** is descent with a convergence test — "stop when
  the trajectory is at (or orbiting) an attractor";
- **marathon thinking** [1][3] is the failure mode where the test is
  missing: the state keeps circulating without converging, and compute
  burns unboundedly;
- TAPS's trajectory decomposition — the temporal average of update
  contributions decomposes *exactly* into a persistent-progress term and a
  centered-fluctuation term [11] — is an empirical descent-rate estimator:
  progress is the energy drop per step, fluctuation is the noise around
  the attractor. **No learned head is required** to expose a usable
  convergence signal: state-delta functionals (‖x_{t+1} − x_t‖ and its
  progress/fluctuation split) are the free proxy; a learned energy head is
  an optional refinement.

### 3.3 Sequence-level EBMs for text

The line that brings EBMs to token streams:

- **Deng (ICLR 2020)**: residual EBM reweights a pretrained AR LM with a
  whole-sequence energy; inference by resampling — a globally normalized
  generator on top of a locally normalized one [31].
- **Residual EBMs (Meta)**: unnormalized sequence-level EBMs over
  (bidirectional) encoders [32].
- **EDLM (ICLR 2025)**: an EBM operating at the **full-sequence level for
  each diffusion step**; residual-form parameters obtained from a
  pretrained autoregressive LM or by noise-contrastive-estimation
  fine-tuning of a bidirectional transformer; generation via **parallel
  importance sampling**; outperforms state-of-the-art diffusion LMs by a
  significant margin, approaches AR perplexity, and gives a **1.3×
  sampling speedup** over existing diffusion models [30].

Serving math for all of the above: an EBM anywhere in the loop costs
**one extra (bidirectional) forward per scored candidate** plus a scalar
readback; resample-and-rerank costs N candidate passes amortized by
importance sampling [30]. These are all shapes a continuous-batching engine
already runs — the EBM head is a scorer, not a new execution model.

### 3.4 EBM machinery already in serving stacks: verifiers, BoN, composition

- Verifier-augmented Best-of-N is a standard inference-time scaling
  category [41], with inference-aware fine-tuning as the training-side
  complement [42]; under the EBM lens the verifier is an energy and
  selection is argmin [29].
- Our fit is unusually direct: the Tier-3 `n>1` parallel completions with
  per-choice seeded streams (already shipped) are the candidate
  generator; an `EnergyHead` over completions is the missing half; the
  OpenAI-compatible surface returns the argmin-energy choice (energies
  reported like logprobs). Grammar-constrained requests score only legal
  candidates — the mask composes for free with the energy.

### 3.5 Energy as the loop governor (TAPS/TRACE)

The concrete measured lane: TAPS (training-free) tracks the
progress/fluctuation balance across recurrent updates, adapts the step
scale online, provably reduces expected terminal loss, and delivers **up
to 1.56× wall-clock speedup at matched accuracy** by cutting the number of
recurrent loops [11]. The same scalar doubles as the QoS signal: cap
passes when progress collapses (marathon-loop guard) — the serving-side
answer to the failure mode both production looped models admit [1][3].

### 3.6 The other energy: joules per token

"Energy-based models" here means the EBM model class, not electrical
energy — but the joule side has one adoptable idea:
**energy-per-token operating curves regulate reasoning depth to avoid
superfluous cost** (EuroMLSys'25) [39], on top of the measurement lineage
of inference energy benchmarking [40]. A loop cap can be denominated in
iteration credits (deterministic, schedulable — our choice) or in joule
budgets (hardware telemetry — a `prof` follow-up). Same governor, different
unit; iteration credits first, NVML/NVML-class power telemetry later.

---

## 4. Part B impact on DeepInfer

**One-line version:** the energy lane is a *scalar telemetry + policy*
problem on top of machinery we already have (slim event readback, n>1
completions, prof spans) — no new execution model anywhere.

- **E1 — Energy telemetry lane (the foundation).** An `EnergyHead` trait
  (`fn energy(&state) -> f32`; a fused cutile kernel or an epilogue on the
  pass's final kernel — the sampler-epilogue pattern), a device-side
  per-pass scalar buffer, and an **async readback ring** (pinned host
  buffer + event — the P0-1 slim-readback pattern, never a per-scalar
  sync). prof spans per pass with the energy value attached; metrics:
  `deepinfer_loop_energy_*`, passes/token, halting-reason histogram.
  Determinism preserved: energies feed only policy decisions, which are
  pure functions of exposed scalars.
- **E2 — `HaltingPolicy::Convergence` (TAPS-shaped).** Threshold +
  patience on the progress/fluctuation balance [11]; graphs carry the
  max-K pad with masked tails (§7 L3); the policy runs host-side between
  graph replays on the E1 lane. This is the marathon-loop governor and
  the measured 1.56× lane at once.
- **E3 — EBM rerank on `n>1` completions.** Sample n, score each with the
  energy head, return argmin-energy (energies in the response); composes
  with grammar masking and with seeded per-choice streams. The EBM-lens
  statement of verifier-BoN [29][41][42].
- **E4 — Energy-reranked speculation (research-y).** DSpark confidence
  is already a token-level energy; the EBM extension drafts k chains and
  energy-reranks the chain prefix (verifier-BoN inside the spec loop).
  Acceptance economics at loop shapes: verification forwards cost ×1.36
  (§1.6), rejected-tail rollback is pricier — the adaptive-depth EMA
  controller is the right hook for the joint (loop-K × draft-depth)
  policy, loop-K as the coarse knob.
- **E5 — EDLM-class serving (watch).** Per-diffusion-step sequence-level
  EBM heads [30] imply a bidirectional scorer forward per diffusion step;
  belongs behind the tessera any-model bridge (§7 watch list), not the
  native path, until a diffusion-LM serving target exists.
- **E6 — The joule lane (watch).** NVML-class power telemetry in `prof`,
  loop caps by energy budget as an ops option [39][40].

---

## 5. The convergence: loops × energies

The two research threads meet at one design:

- **Loops without energy** are capped blind: fixed K (all of today's
  production models — vLLM's day-0 support is fixed-pass [5]) or an
  arbitrary iteration ceiling against the marathon failure mode [1][3].
- **Energy without loops** is just a reranker head (§4 E3).
- **Together**: adaptive-depth looped serving with convergence halting —
  the capability neither vLLM nor SGLang ships, with the measured upside
  (TAPS 1.56× [11]) and the QoS guard (marathon caps) in one scalar lane.
- **The pass-affine megakernel (§7 L7)** is the kernel-side statement of
  the same idea: one persistent kernel holds core weight tiles resident
  across passes — one macro-step of the attractor descent per invocation
  [36][37] — cutting (K−1)/K of the core's weight traffic at small batch
  (the regime where decode is weight-stream-bound and looping hurts
  most).
- **Energy-credit budgeting** is the API-side statement: effort tiers
  buy iteration credits (low/medium/high/max → pass-count/depth maps
  [21][22]); credits = deterministic QoS governor; convergence test =
  efficiency governor.

---

## 6. Gap-matrix additions (for NEXT-UPGRADES.md §2)

| Capability | vLLM v0.18 | SGLang v0.5.23 | deepinfer-rs today | Verdict |
|---|---|---|---|---|
| Looped-model serving | day-0 for Inkling 2 Mini: per-pass KV caches, fused reads/controllers [5] | listed Inkling runtime [3] | none | gap → L1–L3 |
| Adaptive/elastic loop depth (serving-time K) | none | none | none | first-mover lane → L3/L5 |
| Energy telemetry + convergence halting | none | none | none (slim event readback exists) | first-mover lane → L4/E2 |
| EBM verifier rerank (BoN + energy head) | none shipped | none shipped | `n>1` candidates shipped, no head | first-mover lane → E3 |

## 7. Roadmap: the L-series

Ordered by unlock value; every item lands with the house contract (CPU
goldens, auto-skipping device goldens, golden_run entries, docs sync).

| # | Item | What | Effort | Edit surface |
|---|---|---|---|---|
| L1 | **LoopSpec topology** | config/weights/loader support for pre/core×K/post with shared weight views + input-injection fidelity flag; synthetic loop checkpoints; looped(K) vs unrolled-reference bit-identity goldens | S-M | `crates/runtime/src/{config.rs,model.rs,weights.rs,loader.rs}` |
| L2 | **Per-pass KV planes** | (layer, pass) as virtual layers in paged pools, prefix-cache plane hashing, SWA rings; FP4 loop planes; `DEEPINFER_LOOP_KV=perpass\|shared` (BeNice! [14]) + final-pass decode reuse (4× [2]) | M | `crates/mla/src/{cache.rs,fp8cache.rs}`, GPU paged pools, `crates/swa`, prefix cache |
| L3 | **K-bucketed graphs + masked elastic tails** | one graph per K ∈ [k_min, k_max] or max-K + skip masks (`active` cells); elastic-K `loop_count` request knob [16] | M | `crates/runtime/src/{device_model.rs,serve.rs}` (`ServeGraphRunner`) |
| L4 | **Energy telemetry + convergence halting** | E1 lane + `HaltingPolicy::Convergence` (TAPS metrics [11]); scalar ring on pinned memory; prof/metrics | M | `crates/prof`, `crates/runtime/src/serve.rs`, cutile sampler-adjacent kernel |
| L5 | **Loop-aware server surface** | `reasoning_effort` tiers → K map [21][22], `DEEPINFER_SERVER_LOOP_CAP` (marathon QoS), elastic `loop_count` param, n>1 energy rerank (E3) | S | `crates/server/src/{api.rs,config.rs,engine.rs}` |
| L6 | **P/D loop economics** | ship (layer, pass) planes in the streamer; load metric = unrolled-layer-seconds; docs/PD.md numbers update | S | `crates/pd`, `crates/server/src/pd.rs` |
| L7 | **Pass-affine megakernel** (research-y) | core weight tiles SMEM/regs-resident across passes; (K−1)/K core weight-traffic cut at small batch; golden vs graph path | L | megakernel lane (`crates/kernels/kernels/serve.cu`) |

**Watch list (do not implement yet).** tessera `Repeat`/cycle description
primitive (upstream — blocks Leg-A looped graphs, like the YOCO gap);
Mixture-of-Recursions token-routed depth (masked kernels are ready; needs
a checkpoint trained for it [12]); EDLM-class diffusion+EBM serving
(behind tessera until a target exists [30]); learned exit-gate models
(`HaltingPolicy::ExitGate` reserved; no public checkpoint); joule-denominated
governors (NVML lane in prof [39][40]); the UT/ACT patent note
(US20260289239A1) if a learned per-position halting head ever ships [10];
the knowledge-vs-reasoning trade (recurrence helps reasoning beyond the
training horizon but degrades knowledge [17] — effort tiers must not
naively raise K on knowledge workloads); Astra-class closed models
(rumor-grade [24]).

## 8. What we deliberately do not do yet

- **Token-routed per-pass depth** (MoR): serving-side masks exist; the
  model-side contract (router over recursion depth) does not — wait for
  checkpoints.
- **Learned exit gates** (Ouro-style Q-exit): `Convergence` covers the
  serving need training-free [11]; reserved enum arm, no implementation.
- **Native diffusion+EBM serving** (EDLM): tessera sidecar territory
  until a serving target exists.
- **Joule-based caps**: iteration credits first (deterministic and
  schedulable); power telemetry later in `prof`.

---

## 9. Sources (all accessed 2026-12-02)

**Looped / recurrent-depth.**

1. Z.ai — *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer* (Nov 23, 2026). https://z.ai/blog/glm-5.4
2. Sebastian Raschka — *Looped Transformers* (recurrent depth / looped depth sharing), LLM Architecture Gallery. https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing
3. Thinking Machines — *Inkling 2 Mini model card*. https://thinkingmachines.ai/model-card/inkling-2-mini
4. Thinking Machines — *Introducing Inkling 2 Mini*. https://thinkingmachines.ai/news/inkling-2-mini
5. vLLM blog — *Inkling 2 Mini on vLLM: Day-0 Support for a Looped Model* (Nov 20, 2026). https://vllm.ai/blog/2026-11-20-inkling2mini (title/snippet as indexed; the page 404s on direct fetch)
6. Hugging Face blog — *Welcome Inkling 2 Mini*. https://huggingface.co/blog/inkling2mini
7. Geiping et al. — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (NeurIPS 2025). https://arxiv.org/abs/2502.05171
8. Saunshi et al. — *Reasoning with Latent Thoughts: On the Power of Looped Transformers*. https://arxiv.org/abs/2502.17416
9. Yang, Lee, Nowak, Papailiopoulos — *Looped Transformers are Better at Learning Learning Algorithms* (ICLR 2024), via the technical explainer. https://dev.to/jamilxt/looped-transformers-explained-how-one-reused-layer-can-match-a-12-layer-model-21a
10. Dehghani et al. — *Universal Transformers* (2018). https://arxiv.org/abs/1807.03819 — ACT-halting patent filing US20260289239A1. https://patents.google.com/patent/US20260289239A1/en
11. Wang — *Scheduling Recursive Reasoning in Looped Transformers* (TRACE/TAPS, 2026). https://arxiv.org/abs/2609.36653
12. Bae et al. — *Mixture-of-Recursions* (NeurIPS 2025). https://arxiv.org/abs/2507.10524 — https://github.com/raymin0223/mixture_of_recursions
13. *KV Cache Quantization for Looped Transformers with 2-Bit Residuals*. https://arxiv.org/html/2610.10381v1
14. *BeNice! Closing Looping's Inference-Memory Gap via KV-Sharing*. https://www.alphaxiv.org/abs/2610.31633
15. *A looped language model keeps a KV plane for each loop* (framing). https://arxiv.org/html/2610.41825v1
16. *One Model to Loop Them All: Elastic Latent Recurrence for Language Models*. https://arxiv.org/html/2610.12582v1
17. *What Makes Recurrence Effective in Looped Language Models?* (arXiv 2609.36636). https://www.opentrain.ai/papers/what-makes-recurrence-effective-in-looped-language-models--arxiv-2609.36636
18. Zeitoun — *Hyperloop Transformers*. https://arxiv.org/abs/2604.21254
19. eesel — *GLM-5.4 review: strong claims, no API price yet* (Nov 25, 2026). https://www.eesel.ai/blog/glm-5-4-review
20. Zentor — *GLM 5.4 Reasoning Effort: Why It Feels Slow and How to Fix It*. https://zentor.ai/blog/glm-5-4-thinking-slow
21. DataCamp — *GLM-5.4: Z.ai's First Loop Transformer and the Push Toward Generalized Coding*. https://www.datacamp.com/blog/glm-5-4
22. MindStudio — *GLM-5.4 Effort Tiers: Which One Should You Actually Use?* https://www.mindstudio.ai/blog/glm-5-4-effort-tiers-workflow
23. MindStudio — *Inkling 2 Mini: How Thinking Machines' Looped Transformer Works*. https://www.mindstudio.ai/blog/inkling-2-mini-looped-transformer
24. Andrew Zhu — *Recurrent Depth: OpenAI Used It in Astra* (citing The Information, Sep 2026). https://xhinker.medium.com/recurrent-depth-openai-used-it-in-astra-and-doesnt-want-you-to-know-but-open-models-will-pick-c7d2251a57f8
25. Z.ai — *GLM-5: From Vibe Coding to Agentic Engineering* (Feb 2026). https://z.ai/blog/glm-5
26. af.netrealtime — *Z.ai Launches 750B GLM-5.4 Multimodal Model Using Loop Transformer*. https://af.net/realtime/z-ai-launches-750b-glm-5-4-multimodal-model-using-loop-transformer
27. Chen et al. — *Inner Thinking Transformer* (ACL 2025). https://aclanthology.org/2025.acl-long.1369.pdf
28. Elbayad et al. — *Depth-Adaptive Transformer* (Meta AI). https://research.facebook.com/publications/depth-adaptive-transformer

**Energy-based models.**

29. *An Energy-Based Perspective on Machine Learning* (tutorial, Nov 2026). https://arxiv.org/abs/2611.14383
30. Xu et al. — *Energy-Based Diffusion Language Models for Text Generation* (ICLR 2025). https://arxiv.org/abs/2410.21357 — https://github.com/MinkaiXu/Energy-Diffusion-LLM
31. Deng — *Energy-based text generation: residual models, resampling and diffusion* (ICLR 2020 lineage). https://yuntiandeng.com/research/energy-based-text-generation
32. Meta AI — *Residual Energy-Based Models for Text Generation*. https://ai.meta.com/research/publications/residual-energy-based-models-for-text-generation
33. *Energy-Based Models: Representation, Inference, and Composition* (tutorial site). https://energy-based-model.github.io
34. Wikipedia — *Energy-based model*. https://en.wikipedia.org/wiki/Energy-based_model
35. LeCun — *Energy-Based Models* (NYU DLSP-20 lecture). https://atcold.github.io/NYU-DLSP20/en/week07/07-1
36. mcbal — *An Energy-Based Perspective on Attention Mechanisms in Transformers*. https://mcbal.github.io/post/an-energy-based-perspective-on-attention-mechanisms-in-transformers
37. Mnemoverse library — *Is Attention a Hopfield Network? The 2020 equivalence* (Ramsauer et al., *Hopfield Networks is All You Need*). https://mnemoverse.com/docs/library/hopfield-attention-equivalence
38. *Associative Transformer*. https://arxiv.org/html/2309.12862v3
39. Wilhelm — *Advocating Energy-per-Token in LLM Inference* (EuroMLSys'25). https://euromlsys.eu/pdf/euromlsys25-27.pdf
40. Samsi et al. — *From Words to Watts: Benchmarking the Energy Costs of LLM Inference*. https://arxiv.org/pdf/2310.03003
41. Raschka — *Categories of Inference-Time Scaling for Improved LLM Reasoning*. https://magazine.sebastianraschka.com/p/categories-of-inference-time-scaling
42. Chow et al. — *Inference-Aware Fine-Tuning for Best-of-N Sampling*. https://openreview.net/pdf?id=77gQUdQhE7
