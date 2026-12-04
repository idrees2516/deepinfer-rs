# TALA (arXiv:2611.39694): collected parts → file-level implementation map

Source: "Breaking the KV Cache Bottleneck in Looped Transformers with
Shared Token Latents" (Zheng et al., Fudan / Shanghai AI Lab / SJTU /
USTC / CUHK / NTU, 29 Nov 2026, arXiv:2611.39694v1). Every architectural
part of the paper is collected below and mapped to its implementation
in `crates/dsa` (this is the paper the user pointed at as the "minimax
paper"; the attribution is theirs — the collected parts are the paper's
TALA regardless).

Headline numbers (paper): ~12× KV compression and 28.4% fewer training
FLOPs vs vanilla looped Transformers at lower NLL; compute-optimal
frontier savings of 57.2% / 23.7% / 32.2% vs vanilla-LT / LT-MLA /
LPT-MLA at NLL 2.65; 1.92× training compute efficiency; TALA+SWA at
19.51×; in conventional (non-loop) Transformers, beats 8 standard
baselines (MLA, GQA, CLA-2, CLLA-2, YOCO-SWA, token-table variants) at
matched cache.

## 1. The collected parts (paper § → our code)

| # | Paper part (§/Eq.) | What it is | Implementation |
|---|---|---|---|
| 1 | Shared base latent, full-stack (§3.2, Eq. 13) | `b = W_B^DKV · h^(0)`, one base per token from the initial representation, shared across ALL layers and recursions | `tala::write_base` (token-anchored arm) + `TalaCache::write_token_base` |
| 2 | Grouped base sharing (§3.2, Eq. 12/21) | `b_g = W_{g,B}^DKV · h_{ℓ_g}^(1)` per group of G consecutive layers (base written at the group's first layer, recursion 1) | `tala::write_base_grouped` + `TalaCache::write_group_base`; `TalaConfig::group_size` (G=L = full-stack) |
| 3 | Stage latents (§3.2, Eq. 10) | `s_ℓ^(r) = W_{ℓ,S}^DKV · h_ℓ^(r)` per layer execution, uniform widths across recursions (the §4.6 winning 1:1:1:1 allocation) | `tala::write_stage` + `TalaCache::write_stage` |
| 4 | Additive decode (§3.2, Eq. 14) | `k = W_{ℓ,B}^UK·b + W_{ℓ,S}^UK·s` (V likewise), layer-specific up-projections shared across recursions | `tala::decode_keys` / `tala::decode_values` |
| 5 | Split base (C.1 "Base factorization") | independent key/value bases (432/432, 288/576 — more to values raises NIAH) | `TalaConfig::split_base` + `TalaConfig::base_dims`; K reads `b[..bk]`, V reads `b[bk..]` |
| 6 | Base-writer variants (C.1) | token projection (default), learned token table, bigram, width-4 causal conv, gated base (1+tanh), hashed bigram table (65536×64) | `tala::BaseWriter` (6 arms) in `tala::write_base` |
| 7 | Decoupled positional states (A.1) | one `d_p=32` rotated RoPE key per token per physical layer, MQA-shared across heads and recursions | `TalaCache::write_pos` (`k_pos` weights, rotated at write time) |
| 8 | Full-history memory (§3.2) | every layer execution keeps its whole causal stage history; reader = own bank + shared base, single causal softmax; queries are the suffix (`j <= p_i`, current token kept) | `tala_attn::tala_attention` (FullHistory arm) + `attention_core` |
| 9 | Global–local memory / TALA+SWA (§3.2, A.1) | recursion 1 stores the full compressed stage history; later recursions keep w-token rings of DECODED K/V + own positional states; one joint softmax; overlapping positions = distinct candidates | `MemoryPolicy::GlobalLocal`, `TalaCache::write_local_kv` + `global_local_core` |
| 10 | Cache accounting (Eq. 15/22, A.1) | `M_G(T)/T = η(L/G·d_B + LR·d_S + L·d_p)`; hybrid `η(d_B/L + d_S + d_p + (R-1)·min(w,T)/T·(2d+d_p))` | `tala::grouped_bytes_per_token`, `global_local_bytes_per_token_per_layer` (+ vanilla-LT / LT-MLA / LPT-MLA baselines, `compression_ratio`) |
| 11 | Memory-reuse diagnostic (§3.1, Eq. 4–9) | learnable per-(layer, head, reader) bank mixtures (softmax over s≤r), EMA magnitudes, scale-adjusted usage ρ, soft-union u_s, soft bank count B̂_soft, normalized storage penalty | `tala_diag::BankMixture`, `BankMagnitudes`, `usage_coefficients`, `soft_union_usage`, `soft_bank_count_one`, `storage_penalty`, `DiagnosticState` |
| 12 | Attention identities (§3.3, Eq. 16/17/23) | stage keys = query-dependent exponential reweighting `p_F = p_B·e^δ/E[e^δ]`; `O_F−O_B = (A_F−A_B)V_B + A_FΔV`; `rank(ΔA) ≤ d_S` | `tala_diag::reweighted_distribution`, `decompose_output_difference`, `stage_score_matrix`, `stage_key_correction` |
| 13 | Update normalization (§4.1, Monea et al. 2026) | per-recursion state-update normalization for looped training stability | `tala::update_norm_scale` (`TalaConfig::update_norm` selects it) |
| 14 | Looped execution + weight sharing (§2.1, §3.2) | R recursions over the L-layer shared stack; ALL projection parameters shared across recursions (loop tying); loss at final recursion only (trainer concern) | `TalaWeights` (per-layer, recursion-free), `TalaCache` banks per (ℓ, r); both write protocols supported: per-token loops and token-parallel recursion-major fills |
| 15 | Config seam (checkpoint property) | a TALA checkpoint carries its geometry | `TalaConfig::from_json` (`base_dim`, `stage_dim`, `recursions`, `group_size`, `pos_dim`, `local_window`, `base_writer`, `split_base`, `update_norm`, `vocab`), presets `looped_sweep` / `fixed_depth_looped` / `global_local` / `non_loop` |

Paper presets and their anchored numbers (all regression-tested in
`tala.rs` tests, printed by `cargo run -p deepinfer-dsa --release
--example tala_bench`):

| Preset | Geometry | Paper anchor |
|---|---|---|
| `looped_sweep()` | L=12, R=4, 448/112, d_p=32 | Table 5 span sweep: 22,272 / 16,896 / 14,208 / 13,312 / 12,416 B/token at G=1/2/4/6/12 (monotone NLL 2.982→2.941 with wider sharing) |
| `fixed_depth_looped()` | L=18, R=4, hidden 1152, 18×64, 704/176 | Table 6 TALA: 1,550.222 B/token/layer; whole 27,904; 11.93×≈"~12×" vs vanilla-LT 18,496/layer (332,928 whole) |
| `global_local()` | + base 1088/272, w=64, d=1152 | A.1: 947.8889 B/token/layer; 17,062 whole; 19.51× vs vanilla-LT (local term 219 B/token/layer) |
| `non_loop()` | L=18, R=1, 864/216 | Table 3/C.1: 10,656 B/token at 4K, the cache-matched-MLA-beating operating point (NLL 2.654 vs 2.699; NIAH 71.70 vs 56.94) |

## 2. Modeling choices (documented, paper-silent points)

* **Score scale** `d_a = d_h + d_p` per head (content + shared RoPE
  width), the decoupled-RoPE MLA convention `δ = q^C·Δk/√d_a` rides on
  (paper says only "the native score-scaling dimension").
* **Rotation style**: half-split RoPE pairs at 10k base
  (`tala_attn::tala_rope`); the paper does not print its rotation table.
* **Update normalization** form: `α = rms(state)/(rms(Δ)+eps)` clamped
  to [0, 10] — the standard LPT-style RMS ratio (paper cites the
  method, not the formula).
* **Hash pair index**: `idx = (prev·1_000_003 + cur) mod 65_536` into
  the 65,536-row learned table (any deterministic hash works; the
  table is learned, so the hash is a modeling choice). Start-of-document
  sentinel: `TokenContext::BOS_SENTINEL` (u32::MAX).
* **Document boundaries**: the attention clip is `j <= p_i` in absolute
  positions (the crate's indexer convention); the paper's "same
  document" restriction for +SWA sets is the runtime varlen concern —
  enforced by the caller (per-document caches / packed resets).
* **Reference decode cost**: `tala_attention` re-decodes the reader's
  bank per call (`T·kv·(d_B + d_S)` FLOPs) — the honest per-call form
  of the paper's design. Serving implementations would cache the
  recursion-invariant base part `W_{ℓ,B}^UK·b` (identical across r at
  fixed ℓ) and decode only stage deltas; that is an implementation
  seam, not a semantics change.
* The **vanilla-LT baseline formula** `η(2Rd + d_p)` reproduces Table
  6's 18,496.000 at R=4, d=1152, d_p=32, η=2 exactly (the positional
  state counted once per layer); LT-MLA `ηR(d_c + d_p)` reproduces
  1,536.000 at d_c=160 and LPT-MLA `η(d_c* + d_p)` at d_c*=736.

## 3. Where it lands in our stack (the seam)

* `crates/dsa` is the attention-architecture crate; TALA is the
  **KV-representation axis** where `mode.rs` (CSA2) is the
  **read-sparsity axis** — orthogonal by design (the paper's §4.4
  extends TALA to conventional stacks: `TalaConfig::non_loop`, R=1).
* The runtime integration point is the same seam LSA uses
  (`lsa.rs`): a TALA checkpoint would load `TalaConfig::from_json`,
  the `TalaCache` banks replace the per-layer MLA caches, and the
  loop stack (L1 LoopSpec topology: pre/core × K/post virtual layers
  with shared weight views) drives `write_stage`/`write_pos`/
  `write_local_kv` per virtual layer execution. `TalaCacheParts` is
  the P/D wire form (base/stages/pos/local blobs).
* **SSD offload affinity** (ties into the earlier hierarchical-KV
  lane, P1-6): the token-anchored base is written ONCE per token and
  read by every layer execution — the ideal prefix-cache/SSD-tier
  object (random-access rows, no per-layer rewrite, snapshotable via
  `parts()`); the +SWA local rings are bounded (w rows) and never
  leave device; only the recursion-1 global stages are large and
  sequential (page-friendly). A tiered TALA cache maps 1:1 onto the
  LMCache L2/L3 layout the market has converged on.
* MTP interaction: TALA changes cache layout, not the draft/verify
  protocol — the `crates/mtp` block drafter reads whatever the target
  stack serves; only the KV handoff blobs change (`TalaCacheParts`).

## 4. What is intentionally NOT here

* Training-side components beyond the diagnostic forward: the NTP loss
  at the final recursion, the AdamW/WSD schedule, gradient flow into
  the mixture logits (`BankMixture::logit_mut` is the trainer's hook)
  and the λ sweep. Our engine is inference-side; the diagnostic is
  exposed because it is the paper's evidence instrument.
* The 92-model IsoFLOPs scaling study, RULER-NIAH harness, and the
  functional-specialization analyses (§4.5) — evaluation
  infrastructure, not architecture.
* GPU kernels: like the rest of `crates/dsa`, this is the
  bit-deterministic CPU reference; device ports land through the
  `kernels`/`cutile` crates once a TALA checkpoint exists.

## 5. Verification

* 92 tests in `crates/dsa` (29 new TALA tests): paper-number
  regressions (Table 5 span sweep to the byte; Table 6 1,550.222 /
  18,496 / 1,536×2; A.1 947.8889 / 17,062 / 19.51× / 219-local-term),
  all six base writers (doc-start vs in-context rules), split-base
  slicing, additive-decode decomposition, uniform/causal mixtures,
  the analytic soft-bank anchor 3.125 (between the paper's 2.512
  pressured and 3.412 free), Eq. 16/17/23 identity tests (including a
  Gram-solve rank-bound check), incremental-vs-batch bit-identity,
  rollback-and-reappend bit-identity, snapshot/restore round trip,
  the token-parallel (recursion-major) write protocol, and the
  global-local overlap semantics (distinct candidates, ring cap,
  protocol errors).
* `cargo run -p deepinfer-dsa --release --example tala_bench` — stage
  timings at the paper's operating points plus the accounting table.
