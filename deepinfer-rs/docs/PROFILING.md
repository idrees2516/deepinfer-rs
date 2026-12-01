# Profiling DeepInfer-rs

Two complementary instruments, both runnable without a GPU:

## 1. Proofline — zero-GPU roofline lower bounds (`scripts/proofline/`)

Analytic, deterministic, machine-checkable (Z3/Lean): feeds the
runtime's DeepSeek-V4.1-Flash shape through Proofline's idealized
roofline model and reports prefill/decode latency floors, binding
tags, per-step weight-stream bytes, VRAM minimums and the critical
decode batch size, across hardware presets (B200/H100/MI300X/RTX5090)
and weight formats (bf16/fp8/nvfp4).

```bash
python3 scripts/proofline/deepinfer_profile.py --out docs/PROOFLINE.md --z3
```

The checked-in report is [`docs/PROOFLINE.md`](PROOFLINE.md). What it
tells the roadmap (B200/fp8 reference):

- **Prefill is compute-bound** (~433 TFLOP per 8k-token prompt):
  the grouped tcgen05 GEMMs (the MoE hot path) and NVFP4 grouped
  weights are where the tensor-core rate is collected.
- **Decode is memory-bound on weight streaming** (~23 GB of active
  weights per step at batch 1): quantized weights, batch packing
  (the serve graphs) and the KV tiers move the floor; compute takes
  over only around batch ~281.
- **NVFP4 halves both floors and the VRAM minimum** (429 -> 214 -> 121 GB
  across bf16/fp8/nvfp4): the full-recipe NVFP4 support is the
  highest-leverage kernel follow-up on the ledger.

See `scripts/proofline/README.md` for the mapping and its documented
approximations.

## 2. golden_run — on-hardware acceptance battery

The recorded-artifact complement (`crates/runtime/examples/golden_run.rs`):
`--record/--verify` on a real machine pins the numerical bands (model
vs CPU golden, tcgen05 vs portable, grouped tcgen05 vs portable,
batch invariance, graphs, rollback, timings) and is the gate that
flips hardware-gated defaults. Without a GPU the battery runs and
reports all-skip (the same auto-skip contract as the test suite).

## 3. bench_serving — end-to-end load measurements

`crates/server/examples/bench_serving.rs` drives the HTTP API under
concurrency and reports TTFT/TPOT percentiles — the measured line that
sits above both floors (see the example's `--help`).
