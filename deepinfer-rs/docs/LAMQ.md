# LookAtMyQuant (LAMQ): the 3.5-bit-class quantization, and how to replicate it for any model

**Who achieved it.** The method, compiler, and published checkpoints are
by **ShinMegamiBoson** ([lookatmyquant.com](https://lookatmyquant.com),
[github.com/ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant),
MIT license; [Hugging Face checkpoints](https://huggingface.co/shinmegamiboson)).
On Qwen4-35B-A3B (69.06 GB of transformer weights; 111.04 GB with the
160-million-row Layer-1 n-gram table), the published tiers span **3.5 GB
peak RAM / 18.56 GB disk** up to **18.6 GB BF16 parity**, with zero
fine-tuning or retraining. On Gemma 4 E2B the compiler reports **12x
lower KL divergence than Q4_K_M at the same file size**; a 26.4B MoE
fits 3.9 GB of phone memory; bit-exact 4-bit speculative decoding runs
368 tok/s on an Apple M5 Max and 1,175 tok/s on an H100.

**What this repo contains.** A native Rust implementation of the packed
format (`qwen4-packed-1-split`) — reader, codecs, and execution — in
`crates/qwen4/src/lamq/`, bit-exact against the reference NumPy
(`tests/lamq_oracle.rs` + the committed fixture file).

---

## 1. Why it beats classical k-bit quantization

Classical GGUF-style quants (Q4_K_M, IQ4_NL, …) give every row of every
matrix the same bit width and a fixed scalar codebook per block. LAMQ
makes four departures, each independently justified in the papers
(lookatmyquant.com/compiler, /2):

1. **Per-piece bit allocation priced by output KL.** The compiler
   measures how much compressing *each stored piece* (row group, expert,
   matrix) hurts the full-precision model's output distribution, then
   solves a knapsack: fit the size budget with the least total damage.
   High-sensitivity pieces keep 6-8 bits (or exact NVFP4/fp16 passthrough);
   low-sensitivity ones drop to 1.5-2.5. This is why a file can average
   ~3.5 bits while scoring like a uniform 4.5-5-bit quant.
2. **Row-group LUT codes instead of uniform grids.** Every matrix is
   encoded against a shared 4096-entry f32 codebook (plus a per-row f16
   scale): trellis codes for the fractional widths (`rtr2p5` alternates
   2- and 3-bit states; each column's 12-bit window gathers the shared
   table, carrying neighbor context), Lloyd-Max codebooks for the
   integer widths (4/5/6/8 bits), and native NVFP4 (E2M1 x E4M3 block
   scales) for the buckets where it is already near-optimal.
3. **Incoherence rotations.** Each matrix stores a +/-1 sign vector per
   side; at runtime the input is random-Hadamard transformed
   (`H * diag(s)`), the dot runs in the rotated basis, and the output is
   unrotated. The rotation spreads outliers across the row so a shared
   codebook + one f16 scale per row suffices — the QuIP#-style trick,
   applied per matrix instead of globally.
4. **Stage-4 corrections.** After the codec, the pack carries cheap
   error-compensation terms: a per-row f32 `row_scale` and rank-16 LoRA
   adapters (`A` then `B`) that claw back most of the residual at
   ~0.1% size cost.

## 2. The split-tier layout (what runs where)

A `qwen4-packed-1-split` directory separates the model by *access
frequency*, not by layer:

| Piece | Where it lives | Reads per token |
|---|---|---|
| Dense projections (qkv, out, hc mixers, PLE key/value, shared expert) | `layer_XX_packed.safetensors` — resident | RAM |
| Hottest routed experts (644 of 10,240 for the 3.5 GB tier) | same safetensors — resident | RAM |
| Cold routed experts (222/layer) | `layer_XX_cold.bin`, 4096-byte-aligned blobs | `pread` through a 256 MB LRU |
| Input embedding & output head | `embed_packed` / `head_packed`, frequency-bucketed (33 fp16 rows, then lm8 buckets, then rtr4 for the tail) | row gather / vocab GEMV |
| Layer-1 n-gram table (160M rows x 128) | `ple_ngram.bin` + a u8 bucket-id index, ~6.9 GB compressed | 16 rows/token via pread |
| Small weights (norms, GDN gates, routers) | `steering.safetensors` (bf16/f32) | RAM |
| Codebooks | `luts.safetensors` (shared 4096-entry tables per format) | RAM |

Three switchable **router modes** (`stock` / `balanced` / `fast`) swap
the routing matrix per layer: `stock` matches the 11.8 GB tier's output
(83.5% on the AIME/GPQA/LiveCodeBench xhigh suite); `fast` cuts cold
flash reads 2.4-2.6x (141 -> 59 MB/token) by biasing routing toward the
resident experts, at a measurable quality cost (71.9%).

## 3. Reference numbers (Qwen4-35B-A3B, the 1,419-completion xhigh suite)

| Tier | RAM | Disk (compact) | AIME'25 | GPQA | LCB v6 | Avg | M5 Max tok/s |
|---|---|---|---|---|---|---|---|
| BF16 | 69.06 GB | — | 96.67 | 87.37 | 71.81 | 85.28 | — |
| 18.6 GB | 18.57 | 26.49 | 95.33 | 86.70 | 72.95 | 85.00 | 44.1 |
| 14.0 GB | 14.02 | 21.94 | 95.33 | 87.88 | 72.00 | 85.07 | 31.7 |
| 11.8 GB | 11.85 | 19.77 | 95.33 | 86.03 | 69.14 | 83.50 | 43.5 |
| 3.5 GB split (ours, stock) | 3.50 | 19.93 | 95.33* | 86.03* | 69.14* | 83.50* | 9.8 |

*The 3.5 GB split's stock router is reported at the 11.8 GB tier's
numbers; the fast router trades to 71.99 avg for 2.56x fewer flash
reads. (* = the split tiers cite the same scores as their in-memory
reference tier; see the HF cards for the per-benchmark tables.)

## 4. Replicating this for any model (the pipeline)

The compiler is model-agnostic in the pieces that matter; a new model
needs one `opgraph` description (the forward graph) and then:

1. **Instrument the forward** (the `opgraph` package: `elements.py`,
   `model.py`) so every stored piece is a node with a price function.
2. **Measure sensitivity**: run the calibration data (the Qwen4 tiers
   used the exact 1,419-completion xhigh suite; `math_calibration.py`
   for the math-sensitive ones), computing each piece's KL contribution
   (`row_importance.py`, `rowgroup_alloc.py`, `row_allocation.py` —
   per-row-group Fisher-style scoring).
3. **Encode** with `quantize.py` + `ldlq_gpu.py` (the lattice-codebook /
   LDLQ solve), choosing per-piece formats from the allocation
   (`rtr1`..`rtr5`, `lm4`..`lm8`, `nvfp4r`, `fp16`).
4. **Correct** (stage 4): fit the per-row scales and the rank-16 LoRA
   adapters against the residual (`fast_delta.py`, `finetune.py`).
5. **Split** (`lamq_export.py`): route-frequency analysis picks the hot
   expert set (however many fit the RAM budget), everything else goes to
   the cold blobs; the embedding/head are frequency-bucketed; the PLE /
   fact tables get their own compact index.
6. **Run** on one of the shipped runtimes (MLX, CUDA, Swift) — or, now,
   this engine.

The five tiers were all produced with **zero fine-tuning of the base
model** — the stage-4 adapters are the only trained parameters, and
they are tiny (~28 MB).

## 5. This implementation (deepinfer-rs)

* `lamq/st.rs` — a zero-dependency safetensors reader.
* `lamq/fmt.rs` — the codecs: periodic trellis (`kseq`/`wpr`/bit
  positions, the 12-bit window gather), Lloyd-Max, NVFP4, FWHT, signs.
  Bit-exact against the reference NumPy (committed oracle fixtures).
* `lamq/linear.rs` — one packed matrix: rotate-in, per-row decode,
  the lane-16 dot (AVX-512 shaped, deterministic), rotate-out,
  `row_scale`, LoRA.
* `lamq/store.rs` — the virtual-region registry, bucketed embed/head,
  cold-expert LRU.
* `lamq/ple_table.rs` — the 160M-row n-gram reader (bucket ids +
  per-block prefixes; hot buckets pinned).
* `lamq/loader.rs` — the pack -> `Qwen4Model` wiring; the frozen
  gdn/qsa/hc/ple graph runs unchanged on the packed codecs.
* `lamq/moe.rs` — the hot/cold MoE forward with per-mode routers.

Run:

```text
cargo run -p deepinfer-qwen4 --example qwen4_run --release -- \
  --model <any qwen4 gguf shard>            # tokenizer only
  --lamq <the pack directory>               # weights
  --max 64 [--ctx 4096]
LAMQ_ROUTER=stock|balanced|fast  LAMQ_PLE_PIN_MB=256
```

The GGUF supplies only the tokenizer (the packs ship the same
tokenizer); a native `tokenizer.json` reader is future work.
