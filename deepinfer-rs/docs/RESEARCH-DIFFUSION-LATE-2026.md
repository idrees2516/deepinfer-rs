# Diffusion LMs: the late-2026 wave — research update (Dec 2, 2026)

Deep-research update over the window Sep 1 – Dec 2, 2026. Companion to
`docs/RESEARCH-DIFFUSION-NEXT-CONCEPT.md` and `docs/RESEARCH-LOOPED-EBM.md`
(both same date); this file is the condensed working version for the repo.
Full-length analysis with 66 numbered sources lives in
`download/Diffusion-LM-Late-2026-Wave-Research-Update.docx` (12 chapters,
8 tables, 1 figure). All claims web-sourced 2026-12-02; vendor figures are
attributed as such; single-source items are marked.

---

## 0. Executive summary

1. **The commercial dLLM pioneer is exiting as an independent API.** Mercury 3
   (Oct 16-19): 1,068 tok/s claimed on NVIDIA GPUs, 1M context, launch
   $0.10/$0.35 per M tok, >40x larger than Mercury 1 at same throughput [1][2][7].
   Then: OpenRouter routes ended Nov 8 [2]; customer email leaked Nov 12 — API
   ends **Dec 28, 2026** [4][5]; The Information reports (Nov 19, unconfirmed)
   NVIDIA near a **>$500M acquisition** [6]. Diffusion tech is being absorbed,
   not abandoned.
2. **Open-weights dLMs went 100B-class and agentic.** LLaDA2.X: 2.0 (Nov 2025,
   100B+16B open, training code, 47 benchmarks [13][14]); LLaDA2.2 = agentic
   line — Levenshtein editing (DELETE/INSERT), plans, calls tools,
   self-corrects, revises its own tokens while decoding [15][16];
   **LLaDA2.2-mini**: 16B MoE / 1.4B active, 128K ctx, Block Routing, L-EBPO
   RL, Apache 2.0 — tau-squared-Bench 57.50, AIME 2026 35.05 [15].
3. **NVIDIA shipped the first large-scale *continuous* dLMs.**
   Nemotron-Labs-Sigma 3B/8B (arXiv 2610.02665, v2 Nov 12; 14 open
   checkpoints): ~16-D embedding-space denoising, AR warm-start, CFG + score
   temperature essential; beats masked dLM/AR baselines on GSM8K/Minerva/
   HumanEval/MBPP, strong MATH-500/AIME after SFT; distillation ~8x math /
   ~4x coding (8/4 tokens per forward); one-step spec decode on distilled 8B
   ~3.5x AR throughput on GB200 [9][10][11][12].
4. **Loop transformers shipped in production — twice.** Z.ai **GLM-5.4**
   (Nov 23): first flagship on a Loop Transformer, ~750B per third-party
   reporting, part of the GLM-5 base run twice, coding-first, GLM-5.5 due
   December [42][43][44]. SenseTime **SenseNova Loop-9B** (Nov 17, open
   weights): 4 fixed + 24-layer looped block x2 + 4 fixed = 56 executions,
   ~9B behaving like ~14.6B; mHC two-stream (Sinkhorn), 3:1 linear/full
   hybrid attention, 256K ctx, multimodal; **loop depth 1-4 tunable, most
   tasks peak at 3-4, ships at 2**; AIDABench 65.31 vs Qwen3.8-27B 65.01
   [39][40][41]. mHC is DeepSeek's (Dec 2025) — cross-pollination with our
   upstream [45]. S28 (MDM == padded looped transformer) is now production
   architecture, not theory.
5. **The diffusion-drafting arms race industrialized.** Uno: up to 3x
   lossless, no separate drafter, 8B beats 26B dLM + Mercury 2 on agentic
   tool use [27]. DFlash: >6x lossless, 191 citations [28]. New since:
   **SpecDiff-2** (MLSys 2026 oral) [29], **BASTION** (NeurIPS 2026, up to
   6.93x wall-clock, ~40% over DFlash, budget-aware tree drafting) [30],
   **D3D** (async drafting, decoupled from target hidden states) [31],
   **DiffuSpec** (ACL 2026 findings, 50 cites) [32], **NarrowSpec** (drafter
   width need not match target) [33]. Serving: SGLang day-0 dLLM framework
   [17]; Flash-dLLM (ICLR 2026, 85 cites) [34][65]; d3LLM (ICML 2026) [35];
   NVIDIA tri-mode AR+diffusion+self-speculation (EMNLP 2026) [64].
6. **Agentic-coding tiers separated.** SWE-bench Verified top-10: 75.8-79.2%,
   led by Claude 4.5 Opus 79.20 [48]. Third-party long-agent benchmark:
   **Opus 5.5 87% vs Mercury 3 65%** (5.8-min sessions) [8]. Open-weights bar
   reset by AR: **Amazon Ergo** (Dec 1): 1.1T MoE / 55B active, >400 tok/s on
   Trainium3 (Turbo 2,200 tok/s preview), first among US open-weights on all
   7 coding benchmarks reported, beats prev-gen GPT-5.5/Opus 4.8 on Amazon
   held-out tasks, AI SWE 14.3 min / $1.41 per task [46][47].
   mini-swe-agent (>74% with ~100 lines of Python): bottleneck is the model,
   not the scaffold [48].
7. **S28-S39 updates** (full table in the docx): NCM verified 21x/10x/31x
   faster at matched-or-better quality and **wins Sudoku across all
   difficulties** [19]; BDD candidate-sets for logic/planning [20]; DBTM
   teacherless one-step transport [21]; GSF Gumbel-max teacher coupling [23];
   Rep-MMD post-training at NeurIPS 2026 [25][52]; SOL distribution metric
   [26]; Simplex soft beliefs cited by the Loopholing self-conditioning line
   [24][62]; MUX latent reasoning [22].
8. **Community institutionalized:** NeurIPS 2026 DiffuLM workshop (Sydney)
   [52], Tsinghua survey v3 [53], Super Data Learners (dLMs win in low-data
   regimes — the enterprise fine-tune case) [54], ESPO sequence-level RL +
   entropy-guided step RL for dLMs [55][56], Gemini Diffusion still a research
   page [59]; decision models became a category (Gemini Decision 1, Mercury
   Decide) [3][57].

## 1. The window in one table

| Date (2026) | Event | Sources |
|---|---|---|
| Sep 9 | DeepSeek-V4.1-Flash (open, multimodal small) | [45] |
| Oct 2 / Nov 12 | Nemotron-Labs-Sigma arXiv v1/v2; open weights | [9][11][12] |
| Oct 4 | NeurIPS 2026 DiffuLM workshop program | [52] |
| Oct 16-19 | Mercury 3 launch (1,068 tok/s, 1M ctx) | [1][2][7] |
| Nov 8 | OpenRouter stops serving Mercury | [2] |
| Nov 12 | API wind-down email surfaces; Vercel PR closed | [4][5] |
| Nov 16-18 | Qwen4-Max, GPT-6.2 Astra/Sol, MAI Code 2, Gemini 4 Neon/Hydrogen-in-Search | [57] |
| Nov 17 | SenseNova Loop-9B open weights | [39][40] |
| Nov 19 | NVIDIA reportedly near >$500M Inception deal (unconfirmed) | [6] |
| Nov 23 | GLM-5.4: first Loop Transformer flagship | [42][43][44] |
| Dec 1 | Amazon Ergo 1.0 open weights (1.1T MoE) | [46][47] |
| Dec 28 | Scheduled Mercury API shutdown | [5][6] |

## 2. What it changes for this engine (D-lane refresh)

1. **Diffusion drafter moves to the front of the acceleration queue** after
   the in-flight upgrade series: target-conditioned block-diffusion drafter
   through the existing acceptance path; BASTION-style budgeted tree drafting
   and D3D-style async rounds as the two structural upgrades over the DFlash
   baseline. Literature payoff: 3x (Uno) to 6.93x (BASTION) lossless.
2. **Loop-aware runtime:** loop depth as a runtime parameter, KV reuse across
   shared-weight re-execution, phase-aware pinning — maps onto the U5 topology
   work. Evidence: SenseNova loop dial 1-4 (peak 3-4), GLM-5.4 flagship,
   LoopMDM training-side result (3.3x fewer FLOPs, +8.5 GSM8K).
3. **Continuous-dLM serving profile:** embedding-space denoise head, CFG
   weight + score-temperature request knobs, few-step block profile (4-8
   tokens/forward) — first-class mode for Sigma-family checkpoints.
4. **Candidate-set decode primitive:** per-position set state with membership
   ops (BDD) for logic workloads; native backtracking.
5. **Energy/verifier hook:** sequence-level scorer slot (tests, proof
   checkers, schemas) in the scheduler — EDLM-style resampling/rerank.
6. **Ops:** dLLM shapes in the validation matrix (SGLang Blackwell
   regression #19508 as the cautionary example); dLLM KV is bidirectional
   with block rewrite semantics — flag against the U2 allocator design.
7. **Eval harness:** adopt SOL for distribution-level regression; extend
   U10 acceptance-rate stats to block drafters (tokens/accepted draft,
   budget utilization).

## 3. Updated guidance (extreme math / logic / agentic coding)

- **Extreme math:** AR frontier for peak accuracy; otherwise continuous dLM
  + CFG + score temp (Sigma), few-step distilled (~8x math), RL post-trained
  (ESPO / entropy-guided), hierarchy for long derivations (NCM Sudoku),
  verifier-in-the-loop rerank for final steps.
- **Logic/planning:** two-level belief state — simplex soft beliefs for
  exploration, BDD candidate-sets for commitment/backtracking; hypernetwork
  EBM (arXiv 2611.37755) to learn the energy over candidate states.
- **Agentic coding:** frontier-quality agent loops -> AR target + diffusion
  drafter (lossless). Latency-bound, mid-tier OK -> continuous dLM with
  steering. Domain-specific with little data -> open agentic dLMs
  (LLaDA2.2-mini class). Quality-per-parameter on modest hardware -> loop
  transformers (GLM-5.4 bet, SenseNova dial). Measure with SOL, not point
  metrics.

## 4. Watch list

- Confirmation/denial of the NVIDIA-Inception deal and the fate of Mercury
  weights [6]; GLM-5.5 in December [44]; Sigma community fine-tunes [12];
  full-weight LLaDA2.2 release [13]; DiffuLM workshop proceedings [52];
  Gemini Diffusion research-page-to-product move [59].

## 5. Source index

Full 66-item numbered source list in the docx, chapter 12. Key anchors:
Mercury 3 launch blog [1] and wind-down [4][5][6]; Nemotron-Labs-Sigma
[9][11][12]; LLaDA2.X [13][15][16]; S28-S39 arXiv IDs 2610.14162 (NCM),
2610.28543 (BDD), 2609.15903 (DBTM), 2607.18264 (MUX), 2610.00497 (GSF),
2609.35553 (Simplex), 2610.06648 (Rep-MMD), 2610.06513 (SOL), 2609.04010
(Uno), 2610.02665 (Sigma); DFlash PMLR v306 [28] + successors [29][30][31]
[32][33]; SenseNova Loop-9B [39][40][41]; GLM-5.4 [42][43][44]; DeepSeek
research index [45]; Amazon Ergo [46][47]; SWE-bench [48]; EDLM [49];
NeurIPS 2026 DiffuLM [52].
