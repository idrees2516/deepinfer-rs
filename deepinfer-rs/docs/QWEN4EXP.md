# The qwen4exp native lane — Qwen4-35B-A3B on out-of-core storage

> The native execution of the `qwen4exp` architecture family (Qwen3.8-Flash-Next,
> **Qwen4-35B-A3B**, and its fine-tunes — the family Strata's default build
> runs), read out of llama.cpp's `src/models/qwen4exp.cpp` +
> `conversion/qwen4exp.py` (the reference implementation) and validated
> against it token-for-token on synthetic GGUFs (F32, Q8_0, Q4_K_M) built by
> the crate's own `testutil`. Companion docs: `STRATA.md` (the GGUF/codec
> layer this reads), `M4.md` (the MFlashKV design this tier applies to
> weights).

The goal this lane ships: **a 33 GB quantized 35B-A3B model generating text
inside a 2-core / 3.9 GB RAM sandbox**, streaming its weights from network
storage (PolarFS, ~120 MB/s) — the "big models on most abundant storages"
goal of MFlashKV, applied end-to-end.

## The architecture (what runs)

* **40 layers, 3:1 hybrid**: 30 `linear_attention` (Gated DeltaNet) + 10
  `full_attention` (QSA) at every 4th layer; an optional MTP block rides at
  `blk.40.*` and is skipped (`nextn_predict_layers`).
* **Hyper-connections** (4 residual streams): every layer runs two dynamic
  mixers (grouped RMSNorm readout → low-rank `down_inject` → SiLU → `up`
  head → sigmoid-gated stream mean, plus the per-stream `inject` scalar),
  and the combine adds the block output scaled by `2·sigmoid(inject)`. The
  **final mixer replaces the output norm** (`output_hc_norm` /
  `output_hc_down` / `output_hc_up`).
* **GDN**: 16 key heads × 128, 32 value heads × 128 (k-head `h % 16`), causal
  depthwise conv 4, sigmoid output gate, the transposed-state delta rule
  (`S ← λS + k⊗[β(v − λSᵀk)]`, output from the post-update state scaled
  `1/√128`), all sequential per token — bit-deterministic.
* **QSA**: the lightning indexer (4 heads × 128, MQA shared key) with
  **k-pooled keys** — blocks of `compress_ratio = 4` cells pool to one
  RMS-normed, RoPE-rotated key at the pool's first member; scoring is the
  rectified per-head sum scaled `1/√128`; selection = top `budget/kpool`
  (512) pools plus the token's own incomplete tail; dense GQA (16 q × 2 kv ×
  256, partial IMRoPE 64/256, per-head sigmoid output gate from the split
  `attn_q` projection) over the selected cells.
* **PLE** (layer 1): the 20B-row `per_layer_token_embd` Engram table — 16
  n-gram-hash rows per token (u64 multipliers, per-head modulo/offsets, EOS
  window reset), the signed-sqrt sigmoid gate, and the dilated (×3)
  depthwise conv with its own history row.
* **MoE**: softmax routing over 256 experts, top-8 (descending, ties to the
  lower id), weights normalized by the clamped top-k sum (2⁻¹⁴ floor), plus
  the sigmoid-gated shared expert.

## The out-of-core tier (`crates/qwen4/src/tier.rs`)

MFlashKV's storage hierarchy applied to model weights:

* **Pages**: block-aligned by construction (~64 KiB of a region's quant
  blocks — a block never straddles a page), keyed by the exact region
  identity `(shard, start, len) + page` — the earlier `start >> 6` hash
  aliased tensors 32 bytes apart (the Q8_0 NaN bisect).
* **The cache is a CLOCK / second-chance**, not an LRU: the decode sweep
  touches every layer's dense weights once per token — a cyclic pattern
  under which an LRU evicts exactly the next-needed page; the reference
  bit protects the swept working set and only transient pages (cold
  experts, one-off gathers) fall off.
* **The expert-slab cache** (its own byte budget above the pages): a
  routed MoE expert as one resident slab — GEMV reads it exactly like a
  pinned region. A routed expert is read **exactly once**, sequentially
  (the prefetch worker prewarms it, or the compute's slab-on-first-touch
  admits it — the LRU byte budget manages residency), so the ~576 MB/token
  churn of top-8-of-256 routing stops re-reading cold experts and stops
  evicting the dense sweep: the expert-locality tier.
* **The row cache** (engram / embedding rows): an n-gram table row is
  64 B of IQ4_NL — a page-granular gather pulls a whole 64 KiB page per
  row (a 1024× over-read, up to 1 MiB/token). The row cache gathers
  exact-length rows and keeps the hot n-grams resident; the `--ple` swap
  still trades the whole table's precision, and the row path serves any
  of them.
* **Pinned residency** for the lm head (read every token; a 470 MB Q6_K
  head stays resident like llama.cpp's `-ot output=CPU`).
* **The async prefetch lane** (a worker thread + queue): the layer sweep is
  deterministic — layer `il+1`'s dense weights stream in while `il`
  computes; the MoE stage streams the routed experts the moment the router
  picks them (noted in the admission sketch — a hot expert warms as a
  slab, a cold one as transient pages); the engine warms the next token's
  embedding row and Engram rows the moment it samples the token, and the
  speculative path warms every draft's paths as it drafts them. Values are
  untouched — the compute path reads the same bytes whether or not they
  were prefetched.
* **Quantized GEMV** (dequant-in-loop, deterministic sequential per-row
  accumulation), parallel over disjoint rows on the pool; whole-region f32
  dequant + NT GEMM for prefill chunks.
* **MTP speculative decoding** (`crates/qwen4/src/mtp.rs`, llama.cpp's
  `--spec-type draft-mtp`): the `blk.<n_layer>` head pairs the trunk's
  final wide residual `h_nextn(r-1)` with the embedding of the token at
  `r` (`[e_norm; h_norm] · eh_proj`, per stream), runs its own QSA+MoE
  block with its own state, and shares the lm head. Greedy rounds draft
  `n` tokens, the trunk verifies `[anchor, drafts]` in one batch
  (per-position logits), the accepted prefix commits and the rejected
  tail rolls back (GDN/PLE snapshot restore + a state-only replay of the
  accepted tokens — the caches are hot, so the replay is cheap). Emitted
  output is bit-identical to plain greedy; every weight sweep amortizes
  over the accepted length (the updated head accepts ≈ 3.07 of 3 drafts
  on llama.cpp/B200).

### The two bugs the llama.cpp cross-check caught

The synthetic-suite bisection (`testutil` builds every module; ablations
zero one tensor family at a time; `llama-server` on the same files is the
oracle) first validated the whole graph (F32 synthetic, four prompts,
greedy token streams identical to llama.cpp), then caught two tier bugs
that only manifest at real-model scale:

1. **The pinned-region offset**: the GEMV recomputed `(block % bpp)·bb`
   instead of using the pinned page's `block·bb` — the 248,320-row lm head
   read wrapped-around pages and corrupted every token's logits.
2. **Region-identity collisions**: pages keyed by `start >> 6` aliased
   adjacent small tensors (`ssm_a` read `ssm_beta_alpha`'s cached page →
   NaN) — fixed by the exact `(shard, start, len)` identity.

## Measured on the sandbox (2 cores / 3.9 GB RAM, PolarFS)

Same 33 GB single-file dense-Q4_K requant, same chat prompt (23-token
prefill), 20 greedy decode tokens, ctx 1024:

| config | end-to-end | tok/s | storage read |
|---|---|---|---|
| HEAD (CLOCK + prefetch) | 570.1 s | 0.035 | 43.4 GB |
| + expert slabs + row cache | **275.8 s** | **0.072–0.073** | 25.7 GB |
| + MTP speculative (draft 3) | 476.6 s | 0.042 | 43.5 GB |
| + MTP speculative (draft 1) | 576.0 s | 0.035 | 53.5 GB |

The expert-locality stack is the win: the slabs hold a full token's
routed set (40 layers × top-8 × 3 matrices × ~614 KB ≈ 588 MB — the
"576 MB/token churn"), read exactly once sequentially, so the dense
sweep settles fully resident under CLOCK (16 k pages, ~zero decode
misses) and the engram table reads exact 64 B rows. 41,280 of 41,280
expert GEMVs hit slabs with zero compute-path misses.

**Why speculation loses here**: a verify round batches `draft+1`
positions, and its expert union (up to ~2.35 GB at draft 3) cannot fit
any slab budget a 3.9 GB machine can give — the mid-round churn plus the
draft/replay overhead costs more expert I/O than the (already cached)
dense amortization saves. The MTP head itself performs (13/21 drafts
accepted at draft 3, 2.86 tokens/round, emitted sequence bit-identical
to plain greedy — the invariant the synthetic suite pins); with ≥4 GB of
expert-cache headroom speculation turns positive. On the sandbox run
`--no-spec` for the fast path, or `--draft N` when experimenting.

## The quantization for constrained hardware

The stock `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` mixes Q8_0/Q5_K dense weights
with IQ4_XS experts (tuned for GPU offload). For out-of-core CPU decode the
**dense sweep must fit the page cache** (~1.9 GB at stock mix — larger
than the RAM the sandbox can give the cache), so the lane requantizes the
dense per-layer tensors to **Q4_K** (llama-quantize `--tensor-type`, from
the near-lossless Q8_0/BF16 sources) while leaving the experts, norms,
embeddings, lm head and the Engram table untouched: the hot dense set
drops to ~1.15 GB, the swept working set fits the budget, and per-token
storage traffic collapses to the streamed experts + the 16 Engram rows.

## Running it

```text
cargo run -p deepinfer-qwen4 --example qwen4_run --release -- \
  --model /path/to/Qwen4-35B-A3B-...gguf \
  [--ple /path/to/engram-table.gguf] [--budget-mb 1400] \
  [--expert-cache-mb 384] [--row-cache-mb 48] [--ctx 4096] \
  [--prompt "..."] [--max 64] [--temp 0] [--draft 3] [--no-spec]
```

* `--ple` swaps the Engram table for another precision of the same table
  (the `engram/*.gguf_file` layout) and tolerates the model's own table
  shard being absent — llama.cpp's `--ple` contract.
* The split-shard grammar, the missing-shard error that names it, and the
  `output.weight`-shape-derived vocab are all the reference's contracts.

## Validation matrix

* `tests/qwen4_synthetic.rs`: loader resolution (merged
  `attn_qkv_gate`/`ssm_beta_alpha`/`hc_*_down_inject` forms), bit-determinism
  across fresh states and repeated calls, prefill-vs-decode agreement,
  tokenizer round-trip, engine generation, **speculative-decoding
  equivalence** (the MTP spec path emits exactly the plain greedy
  sequence — every rejected round exercises the rollback + replay
  machinery), the expert-slab cache serving bit-identical GEMV, and the
  row cache serving bit-identical rows with hit/miss accounting.
* `examples/compare_tokens.rs` + llama.cpp as the oracle: the synthetic
  suite (F32, Q8_0, Q4_K_M, and the PLE-ablation ladder) — token streams
  and first-token logprob fingerprints identical to the reference engine.
* `examples/gguf_inspect.rs`: the metadata/tensor/tokenizer dump the
  loader's ground-truth check.
* `examples/tier_probe.rs`: byte-level row reads against a Python dequant
  of the same file.
