# Profiling DeepInfer-rs

Four complementary instruments, all runnable without a GPU — the
measurement lane (what the system does) and the floor lane (what
physics allows) of the same run:

| instrument | question it answers | lane |
|---|---|---|
| [`scripts/proofline/deepinfer_profile.py`](#1-proofline--zero-gpu-roofline-lower-bounds) | what are the idealized prefill/decode latency **floors** on each hardware × weight format? | floor |
| [`scripts/proofline/deepinfer_trace_attribution.py`](#2-trace-pipeline--the-whole-system-schedule) | where does a run's time go — host bubbles, unfused spill, kernel inefficiency, floor? | floor + schedule |
| [`golden_run`](#3-golden_run--on-hardware-acceptance-battery) | do the kernels stay numerically golden on real hardware, at what timings? | measured |
| [`bench_serving`](#4-bench_serving--end-to-end-load-measurements) | what TTFT/TPOT does the HTTP API deliver under load? | measured |

## 1. Proofline — zero-GPU roofline lower bounds (`scripts/proofline/`)

Analytic, deterministic, machine-checkable (Z3/Lean): feeds the
runtime's DeepSeek-V4.1-Flash shape through [Proofline's](https://github.com/kongtou20070406/proofline)
idealized roofline model and reports prefill/decode latency floors,
binding tags, per-step weight-stream bytes, VRAM minimums and the
critical decode batch size, across hardware presets
(B200/H100/MI300X/RTX5090) and weight formats (bf16/fp8/nvfp4).

```bash
python3 scripts/proofline/deepinfer_profile.py --out docs/PROOFLINE.md --z3
```

The checked-in report is [`docs/PROOFLINE.md`](PROOFLINE.md). What it
tells the roadmap (B200/fp8 reference):

- **Prefill is compute-bound** (~433 TFLOP per 8k-token prompt at the
  standard form; the engine's absorbed form runs below it): the
  grouped tcgen05 GEMMs (the MoE hot path) and NVFP4 grouped weights
  are where the tensor-core rate is collected.
- **Decode is memory-bound on weight streaming** (~23 GB of active
  weights per step at batch 1): quantized weights, batch packing (the
  serve graphs) and the KV tiers move the floor; compute takes over
  only around batch ~281.
- **NVFP4 halves both floors and the VRAM minimum** (429 -> 214 -> 121
  GB across bf16/fp8/nvfp4): the full-recipe NVFP4 support is the
  highest-leverage kernel follow-up on the ledger.

See [`scripts/proofline/README.md`](../scripts/proofline/README.md) for
the mapping and its documented approximations.

## 2. Trace pipeline — the whole-system schedule

The Chrome-trace lane: a run produces a `chrome://tracing` /
Perfetto-loadable trace of the **whole pipeline** (scheduler steps,
per-layer forwards, MoE, sampler, P/D transfers), and Proofline
attributes it against the same mathematics' fused floor.

```bash
# The measured lane (the CPU gold path by default; --gpu upgrades to
# the real DeviceModel + CUDA/HIP-event kernel timings when present):
cargo run --release -p deepinfer-runtime --example trace_profile -- \
    --mode live --out trace.json --sidecar trace-sidecar.json

# The modeled lane — the deterministic idealized device schedule of the
# real V4.1-Flash serving shape (prompt 8192 / decode 256 / batch 1):
cargo run --release -p deepinfer-runtime --example trace_profile -- \
    --mode modeled --preset b200 --fmt bf16

# Proofline 4-bucket attribution of either trace:
python3 scripts/proofline/deepinfer_trace_attribution.py \
    --trace trace.json --sidecar trace-sidecar.json
```

The attribution buckets: **(1)** host launch/sync bubble (wall time no
kernel executes — scheduler gaps, sampler stalls, readback), **(2)**
unfused spill / graph redundancy (kernel time above the canonical
stage-fusion floor), **(3)** kernel microefficiency gap (the residual —
e.g. the DSA indexer's executed work above the attention floor), and
**(4)** the canonical model floor itself. The checked-in modeled-lane
report is [`docs/PROFILING-TRACE.md`](PROFILING-TRACE.md) (regenerated
and hash-verified in CI).

The Rust side of the lane (all zero-dependency, GPU-less-safe):

- **`deepinfer-prof`** — the Chrome/Catapult trace emitter (thread-safe
  global profiler, RAII spans, `ProfilerStep#n` markers, one-shot
  kernel events with real or modeled durations) plus the **roofline op
  ledger** (`crates/runtime/src/roofline.rs` builds the engine's op
  schedule — absorbed-MLA projections, the DSA indexer + sparse read,
  grouped MoE GEMMs, LM head — evaluated per GPU preset with Proofline's
  pinned constants).
- **`crates/gpu`** — `Event::elapsed_us` (the CUDA/HIP event-pair
  kernel-timing primitive) and the dlopen'd **NVTX** range module (the
  same phases annotated for `nsys`/`nsight` captures; a no-op without
  `libnvtx`).
- Hooks through the whole stack: `generate` (step markers, prefill,
  sample, forward), the serve engine (batched decode + prefill phases),
  the CPU model's per-layer spans, `DeviceModel`'s GPU event spans, the
  scheduler's engine thread, the server engine step, and the P/D
  shipper's transfer spans. Everything is a single atomic load when
  profiling is off.

### The Rust GPU profiling ecosystem (and what this tree ships)

| tool | what it does | status here |
|---|---|---|
| **deepinfer-prof** (this tree) | Catapult trace emitter + roofline ledger; Proofline-attributable | shipped (`crates/prof`) |
| CUDA/HIP events (this tree) | `cuEvent`/`hipEvent` pairs = real kernel timings, no CUPTI needed | shipped (`crates/gpu/src/sync.rs`) |
| NVTX (this tree) | vendor-tool ranges for nsys/ncu, dlopen'd, no-op when absent | shipped (`crates/gpu/src/nvtx.rs`) |
| `cudarc`'s `nvtx` / driver modules | the safe-Rust driver + NVTX bindings most Rust GPU projects build on | n/a — this tree has its own audited dlopen layer (same design, deepgemm-style) |
| `tracing-chrome` / `tracing` | the ecosystem's standard structured-tracing → Catapult exporter | n/a — the workspace is zero-dependency by contract; the hand-rolled emitter speaks the same format |
| `profiling` crate (cmprof) | span macros forwarding to puffin/tracy/superluminal backends | n/a — the span macro surface here mirrors it (`prof::span!`-style RAII guards) |
| `puffin` / `tracy-client` / `superluminal-perf` | interactive flamegraph profilers (live capture, remote UI) | n/a — offline artifacts + vendor tools cover the same questions without live servers |
| `nsys` / `nsight compute` / CUPTI | the vendor timeline + per-kernel counters | supported via the NVTX lane (`nsys profile` renders the engine's ranges) |

The choice is the project contract: zero build-time dependencies,
`dlopen` at runtime, artifacts consumable by Proofline
(`--from-trace`) and by the standard viewers — plus the vendor-tool
interop (NVTX) for hardware runs.

## 3. golden_run — on-hardware acceptance battery

The recorded-artifact complement
(`crates/runtime/examples/golden_run.rs`): `--record/--verify` on a real
machine pins the numerical bands (model vs CPU golden, tcgen05 vs
portable, grouped tcgen05 vs portable, batch invariance, graphs,
rollback, timings) and is the gate that flips hardware-gated defaults.
Without a GPU the battery runs and reports all-skip (the same
auto-skip contract as the test suite).

## 4. bench_serving — end-to-end load measurements

`crates/server/examples/bench_serving.rs` drives the HTTP API under
concurrency and reports TTFT/TPOT percentiles — the measured line that
sits above both floors (see the example's `--help`).
