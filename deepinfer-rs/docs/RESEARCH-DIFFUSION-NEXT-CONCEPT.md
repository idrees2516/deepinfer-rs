# Diffusion language models and next-concept modeling — research report and D-lane plan (Dec 2, 2026)

Research grounding for the diffusion-LM generation-paradigm tier and what it
does to this engine. Companion to `docs/RESEARCH-LOOPED-EBM.md` (loops and
energies, same date); this doc carries the diffusion and next-concept half and
merges the two roadmaps (§7, the D-lane). All claims are web-sourced (§8,
accessed 2026-12-02); vendor numbers are attributed as such; single-source
results are marked. Full-length analysis lives in the report
`download/Diffusion-Language-Models-and-Next-Concept-Modeling-Research-Report.docx`
(29 sections of analysis, 36 sources); this file is the condensed working
version for the repo.

---

## 0. Executive summary

1. **Three real lanes, one that matters now.** Pure masked-discrete dLMs at
   7-8B (LLaDA [25], Dream 7B GSM8K 77.2 [23], Dream-Coder [24]); commercial
   speed systems (Mercury: vendor 1,000+ tok/s on H100; third-party Mercury 3
   median 198 / peak 512 [26]); and **diffusion drafting over a frozen AR
   model** — Uno reports up to 3x lossless speedups, throughput above
   speculative decoding at every batch size, and its 8B model beats the 26B
   DiffusionGemma and Mercury 2 **on agentic tool use** [11]. Adopt the third
   lane; watch the other two.
2. **Flat parallel diffusion pays an independence tax** exactly where extreme
   math and agentic coding hurt (same-step tokens are conditionally
   independent; proof steps and tool calls are not). The 2026 fixes are
   **hierarchy** (NCM: coarse-to-fine concept levels, all codes in a level
   decoded in parallel — 10-31x faster than diffusion baselines at competitive
   quality, 4-5x fewer training tokens [1]) and **hybridization**
   (Uno/DFlash [10][11]).
3. **Loops and diffusion are formally the same family.** MDMs ≡
   polynomially-padded looped transformers in the finite-precision log-width
   setting; MDMs solve all CoT-solvable problems; strictly more efficient on
   some classes incl. regular languages [12]. LoopMDM: looping early-middle
   MDM layers gives 3.3x fewer training FLOPs, up to +8.5 GSM8K, loop count as
   test-time compute dial [13]. The L-series of the companion doc is also a
   diffusion investment.
4. **Logic gets its own primitive: candidate sets.** Binary Discrete
   Diffusion switches membership bits on AND off — information lost and
   recovered, hypotheses eliminated and restored — non-monotone belief
   evolution standard MDMs cannot express [3]; simplex DM keeps soft belief
   distributions instead [6]. Backtracking becomes native.
5. **Energy composes with all of it.** EDLM already merges sequence-level
   EBMs with diffusion decoding: beats SOTA dLMs, approaches AR perplexity,
   1.3x faster sampling [29]. Verifier-as-energy (tests, proof checkers,
   schemas) + grammar masks + candidate rerank = the quality gate for parallel
   generation [30]. Synthesis and merged roadmap in §7.

## 1. The twelve works (S28-S39)

| ID | Work | One-line contribution | Headline numbers |
|---|---|---|---|
| S28 | Connecting looped models and MDMs [12][13] | MDM ≡ padded looped transformer (theory); LoopMDM architecture | 3.3x fewer train FLOPs; +8.5 GSM8K; loop-count compute dial |
| S29 | Uno [11] | Diffusion pathway drafting over frozen AR weights + its KV cache | up to 3x lossless; beats spec decode every batch size; 8B beats 26B dLM + Mercury 2 on agentic tool use |
| S30 | DFlash [10] | Lightweight block-diffusion drafter for flash speculative decoding | 7-15 tokens drafted per pass; 191 citations at access |
| S31 | Discrete Beckmann Transport [9] | One-step transport map on the simplex; no AR teacher | one/few-step beats discrete + continuous baselines on LM and reasoning (single source) |
| S32 | MUX [8] | Distills discrete reasoning into continuous multiplexed tokens | high-bandwidth compact latent reasoning |
| S33 | Gumbel Straight Flow [7] | AR sampling = Gumbel-max; distill AR into one-step flow map | straight non-crossing paths; preserves teacher coupling |
| S34 | Simplex Diffusion Models [6] | Diffuse belief distributions, not hard tokens | late commitment; gradual belief refinement |
| S35 | SOL [5] | Double sliced Wasserstein over hidden-state measures | detects distributional failures task metrics miss |
| S36 | Representation-Space MMD [4] | Post-training MMD alignment in frozen DLM feature space | distribution alignment as a training step |
| S37 | Next-Concept Modeling [1] | Multiscale residual VQ-VAE concepts; level-wise parallel generation | 10-31x faster than diffusion baselines; 4-5x fewer training tokens |
| S38 | Large Language Continuous Diffusion (Sigma) [2] | First 3B/8B continuous dLMs on steerable low-dim latents | strong reasoning (single source) |
| S39 | Binary Discrete Diffusion [3] | Candidate-set diffusion; on/off membership bits | non-monotone beliefs; logic and planning tasks |

Landscape context: the 2022 continuous wave (SSD-LM [21], TESS [22]) went
extinct after 2023 and is back [19] (Sigma [2], Cola DLM [20], GSF [7],
MUX [8]); the survey [18] is the taxonomy of record. Whole-sequence training
reports big planning gains (Dream Countdown 11.2 → 66.8; LLaDA GSM8K up [27]).

## 2. Next-Concept Modeling (S37) — the deep dive

- **Mechanism.** Stage 1: multiscale residual VQ-VAE encodes text into a
  hierarchy of discrete codes (coarse = global structure, fine = surface).
  Stage 2: a transformer generates one level at a time; **all codes within a
  level are predicted in parallel** [1].
- **Why it beats flat parallel.** The hierarchy makes within-level
  conditional independence *true* instead of assumed (the flat model's
  independence tax); the concept level is short, so cross-level sequential
  decisions are cheap; every level is a supervised target, hence 4-5x fewer
  training tokens [1].
- **Same insight as the hybrid lane.** Uno/DFlash parallelize only where
  conditioning makes it safe [10][11]; NCM internalizes that scoping as a
  hierarchy.
- **Serving consequence.** Two-stage drafts (concept plan, then parallel
  in-level realization), level-indexed (coarse) prefix caches, hierarchical
  effort knobs. Single-group preprint — design for adoption, don't bet the
  roadmap [1].

## 3. Focus-workload scorecard

| Workload | AR + spec decode | Pure dLM | Hybrid (Uno/DFlash) | Hierarchical (NCM) | Verdict lane |
|---|---|---|---|---|---|
| Extreme math | frontier; sequential | 77.2 GSM8K @7B [23]; revisable; RL planning gains [27] | AR quality + 3x speed funds BoN [11] | plan-then-prove fit [1] | hybrid now, NCM watch |
| Logic / planning | no native backtracking | candidate sets [3]; beliefs [6]; theory favorable [12] | AR schema safety [11] | coarse levels → ground atoms [1] | hybrid + candidate-set watch |
| Agentic coding | correct, mature; slow | fast drafts [26][24]; weak on chained calls | **8B beats 26B dLM + Mercury 2 agentic** [11] | plan-level edits | **adopt hybrid** |

Agentic systems context: storage-bandwidth-bound serving (DeepSeek DualPath)
and stop-thinking/trim work (ByteDance; Qwen3.5-Unloop community models) both
favor fast governed generation over size [28].

## 4. Guidance (condensed)

- **Adopt:** diffusion drafting over frozen AR targets (Uno/DFlash pattern)
  — lossless, batch-robust, agentic evidence [10][11].
- **Pilot:** loop-count knobs (LoopMDM [13]) and concept-level compound
  requests (NCM-shaped [1]).
- **Watch:** one-step transport (DBTM [9], GSF [7]), continuous dLMs (Sigma
  [2]), MUX [8], S39 logic machinery [3].
- **Avoid:** flat pure-dLM serving for correctness-critical agent decisions;
  capacity planning on vendor peaks (design to third-party medians [26]).
- **Evaluation protocol:** pair speed with SOL [5]; report acceptance-length
  distributions per task class; mark single-source results (NCM, DBTM,
  Sigma) until replicated.

## 5. The synthesis with loops and energies (companion doc)

- **One object, four axes.** Iteration/depth (S28, LoopMDM [12][13]; engine:
  L1-L3), granularity (NCM [1]; D2), parallelism/breadth (Uno [11], S34/S39
  [6][3]; n>1 streams + E3), energy/termination (EDLM [29], TAPS [31]; E1-E2).
  Attention is Hopfield energy descent [35]; a loop is truncated descent; a
  diffusion step is a loop iteration; an energy head governs all of them.
- **Energy as the guidance layer.** Proof checkers, unit tests, schema
  validators are energies; energies compose by summation with hard grammar
  masks; EDLM shows energy-guided diffusion sampling is *faster*, not slower
  [29][30].
- **Combined architecture.** Concept-level looped plan (TAPS-governed,
  energy-capped) → parallel in-level realization with span-scoped remasking →
  verifier-energy scoring → AR-verified emission. Every component exists in
  the literature; the composition is the research program.

## 6. D-lane roadmap items (new; merge with L-series/E-series)

| # | Item | What | Edit surface |
|---|---|---|---|
| D1 | Block drafter (DFlash pattern) | block-diffusion drafter head on the existing verify path; acceptance-length telemetry next to MTP stats | speculative scheduler, loader |
| D2 | Concept-level requests | two-stage compound request (plan + parallel children) over per-choice seeded streams; native later if NCM replicates | server engine request types |
| D3 | Remasking-safe cache policy | staleness accounting on remask events over per-block refcounts; feature-flagged until a dLM checkpoint | allocator policy, docs |
| D4 | Energy-reranked candidates | E3 over diffusion-sourced candidates; composes with grammar masks | server engine, energy head |
| D5 | Distribution guardrails | SOL-style + Rep-MMD-style metrics in the golden suite | prof / metrics |

Phased merge: **0** D1+D5 → **1** E1+E3 (absorbs D4) → **2** L1-L3 →
**3** E2+L5 → **4** D2+D3 → **5** combined program behind tessera. House
contract everywhere (CPU goldens, auto-skipping device goldens, golden_run,
docs sync, clippy).

## 7. What we deliberately do not do yet

No flat pure-dLM serving for correctness-critical paths; no one-step transport
for hard reasoning before replication; no vendor-peak capacity math; no
learned exit gates (TAPS covers it training-free [31]); token-routed
per-token depth still waits for checkpoints (same as companion doc).

## 8. Sources (accessed 2026-12-02)

1. Kumbong et al. NCM. arXiv:2610.14162. https://arxiv.org/abs/2610.14162 (+ https://scalingintelligence.stanford.edu/pubs/ncm, OpenReview d83mBTrpiJ)
2. Yang et al. Large Language Continuous Diffusion Models (Sigma). arXiv:2610.02665
3. Noguerales et al. Binary Discrete Diffusion. arXiv:2610.28543
4. Drobyshevskiy et al. Representation-Space MMD. arXiv:2610.06648
5. Kornhardt et al. SOL. arXiv:2610.06513
6. Deschenaux et al. Simplex Diffusion Models. arXiv:2609.35553
7. Kim et al. Gumbel Straight Flow. arXiv:2610.00497
8. Suleymanzade et al. MUX. arXiv:2607.18264
9. Tang et al. Discrete Beckmann Transport Models. arXiv:2609.15903 (+ https://sophtang.github.io/discrete-beckmann-transport/blog)
10. Chen et al. DFlash. arXiv:2602.06036
11. Sahoo et al. Uno. arXiv:2609.04010 (+ https://s-sahoo.com/uno, https://github.com/ifm-ai/uno)
12. Svete & Sabharwal. On the Reasoning Abilities of MDMs. arXiv:2510.13117
13. Lee et al. LoopMDM. arXiv:2605.26106
14. Looped Uniform Diffusion LMs. arXiv:2610.30066
15. Chng et al. Looped-DiT. arXiv:2609.40305
16. On-Policy Residual Learning for DLMs. arXiv:2610.20687
17. Make Your DLM a Latent Reasoner. arXiv:2510.03206
18. A Survey on Diffusion Language Models. arXiv:2508.10875 (+ https://github.com/VILA-Lab/Awesome-DLMs)
19. sander.ai, Continuous diffusion language models. https://sander.ai/2026/08/24/continuous-dlms.html
20. Cola DLM. arXiv:2605.06548
21. SSD-LM. arXiv:2210.17432
22. TESS. arXiv:2305.08379
23. Dream 7B. arXiv:2508.15487 (+ https://hkunlp.github.io/blog/2025/dream)
24. Dream-Coder 7B. arXiv:2509.01142
25. LLaDA. arXiv:2502.09992
26. Mercury: vendor https://www.aibase.com/news/15830 (1,000+ tok/s), https://www.layer3labs.io/guides/mercury-2-for-business (TTFT<300ms); third-party https://stg.bito.ai/blog/inception-mercury-3-diffusion-model-coding-benchmark (median 198 / peak 512)
27. Superpower Daily, whole-sequence training planning gains. https://superpowerdaily.com/posts/researchers-report-big-planning-gains-from-whole-sequence-training-for-diffusion-ai
28. HF papers week 2026-W09 (DualPath; stop-thinking) + trending collections (Qwen3.5-Unloop). https://huggingface.co/papers/week/2026-W09
29. Xu et al. EDLM. ICLR 2025, arXiv:2410.21357
30. An Energy-Based Perspective on Machine Learning. arXiv:2611.14383
31. TAPS/TRACE. arXiv:2609.36653
32. Z.ai GLM-5.4. https://z.ai/blog/glm-5.4
33. Thinking Machines, Inkling 2 Mini. https://thinkingmachines.ai/news/inkling-2-mini
34. vLLM day-0 looped support. https://vllm.ai/blog/2026-11-20-inkling2mini
35. Ramsauer et al. Hopfield Networks is All You Need. arXiv:2008.02217
36. This repo. `docs/RESEARCH-LOOPED-EBM.md` (loops × energies, Dec 2, 2026).
