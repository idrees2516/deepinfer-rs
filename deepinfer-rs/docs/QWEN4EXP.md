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
* **Pinned residency** for the lm head (read every token; a 470 MB Q6_K
  head stays resident like llama.cpp's `-ot output=CPU`).
* **The async prefetch lane** (a worker thread + queue): the layer sweep is
  deterministic — layer `il+1`'s dense weights stream in while `il`
  computes; the MoE stage streams the routed experts the moment the router
  picks them; the engine warms the next token's embedding row and Engram
  rows the moment it samples the token. Values are untouched — the compute
  path reads the same pages whether or not they were prefetched.
* **Quantized GEMV** (dequant-in-loop, deterministic sequential per-row
  accumulation), parallel over disjoint rows on the pool; whole-region f32
  dequant + NT GEMM for prefill chunks.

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
  [--ple /path/to/engram-table.gguf] [--budget-mb 1400] [--ctx 4096] \
  [--prompt "..."] [--max 64] [--temp 0]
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
  tokenizer round-trip, engine generation.
* `examples/compare_tokens.rs` + llama.cpp as the oracle: the synthetic
  suite (F32, Q8_0, Q4_K_M, and the PLE-ablation ladder) — token streams
  and first-token logprob fingerprints identical to the reference engine.
* `examples/gguf_inspect.rs`: the metadata/tensor/tokenizer dump the
  loader's ground-truth check.
* `examples/tier_probe.rs`: byte-level row reads against a Python dequant
  of the same file.
