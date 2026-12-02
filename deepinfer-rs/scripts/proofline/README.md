# DeepInfer-rs -> Proofline bridge

[`deepinfer_profile.py`](deepinfer_profile.py) feeds the runtime
`ModelConfig` (DeepSeek-V4.1-Flash, pinned by the config golden in
`crates/runtime`) through [Proofline's](https://github.com/kongtou20070406/proofline)
idealized two-phase `Prefill + Multi-Step KV-Cache Decode` roofline model
(`proofline.llm_moe.analyze_llm_generation`) and reports, across hardware
presets and weight formats:

- **TTFT / TPOT latency floors** under the explicit roofline axioms
  `(F_eff, B, tau_graph)` — hard lower bounds, not predictions;
- the **binding tag** per phase (`compute` / `memory` / `serial`);
- **per-step weight-stream bytes**, prefill FLOPs, KV read/write traffic;
- the **VRAM minimum** and the **critical decode batch size** where
  compute takes over from weight streaming;
- a **Z3 certificate** that no valid prefill+decode schedule completes
  faster than the reported end-to-end floor.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install z3-solver
pip install git+https://github.com/kongtou20070406/proofline.git
python3 scripts/proofline/deepinfer_profile.py --out docs/PROOFLINE.md --z3
```

Outputs (both deterministic — the CI job regenerates the Markdown report
and diffs it against the checked-in copy):

- [`docs/PROOFLINE.md`](../../docs/PROOFLINE.md) — the report
- [`docs/PROOFLINE.json`](../../docs/PROOFLINE.json) — the machine-readable rows

## The architecture mapping

| runtime `ModelConfig` (V4.1-Flash) | Proofline `LLMConfig` | note |
|---|---|---|
| `n_layers = 61` (32 self + 29 cross YOCO) | `n_layers = 61` | all mapped to full-attention layers (see approximations) |
| `hidden_size = 4096` | `d_model = 4096` | |
| `n_heads = 64` x `head_dim = 512` absorbed | `n_q_heads = 64`, `d_head = 512` | absorbed query width (latent + rope) |
| MLA latent KV (MQA row) | `n_kv_heads = 1`, `d_head_v = 448` | value width = `kv_lora_rank` |
| shared expert (o-lora 512 / d_ffn 1024) | `d_ff = 1024` | shared-expert width |
| `moe.n_experts = 256`, `top_k = 8`, `n_shared = 1`, `d_expert = 1024` | `n_routed_experts = 256`, `top_k = 8`, `n_shared_experts = 1`, `d_expert = 1024` | `mlp_type = "swiglu"` (3 matrices) |
| `dsa.topk = 2048` | `sparse_attn_kv_budget = 2048` | per-token sparse KV budget |
| `vocab_size = 129280`, untied embeddings | `vocab_size = 129280`, `tie_word_embeddings = False` | |
| MTP draft module (~0.201 B est.) | `mtp_params = 201_326_592` | `3 x 4096 x 16384` draft-MLP estimate |
| — | `full_attention_interval = 1` | no hybrid SSM layers in the mapping |
| prompt 8192, decode 256, batch 1 | `prompt_len`, `gen_len`, `batch_size` | the profiled serving shape |

Weight formats: `bf16` (KV bf16), `fp8` (KV fp8), and NVFP4 mapped as
`LLMQuantSpec("int4", kv_dtype="fp8", group_size=32)` — 0.5625 bytes per
weight element (4 bits + fp8 group scales at g32), matching the NVFP4
recipe's byte density.

## Documented approximations

1. **MLA -> standard-attention form.** Proofline's param model counts a
   standard MHA/GQA layer (`d*(hq*dh_k) + d*(hkv*dh_k) + d*(hkv*dh_v) +
   (hq*dh_v)*d`). With the mapping above this is close to but slightly
   *above* the true absorbed-MLA parameter count of a V4.1 layer — the
   standard-attention form cannot represent the LoRA-compressed KV/O
   projections, so the backbone count is conservative by ~6% of a
   layer's total. Floors scale with the param count, so the reported
   floors are correspondingly conservative.
2. **DSA topk -> sparse KV budget.** The lightning indexer's per-token
   top-k KV selection is mapped to Proofline's
   `sparse_attn_kv_budget` (the per-token KV read cap, including the
   `raw_cached // 32` block-lookahead term Proofline models). The
   indexer's own compute (conv + gate + select) is *not* in the floor —
   it adds work above the reported bound, and is tracked separately in
   the runtime budget.
3. **YOCO cross-decoder layers counted as full-attention.** The 29
   cross layers densely attend the (windowed) self-decoder cache at a
   lower cost than 61 full self-attention layers; mapping them as
   full-attention layers is again conservative on prefill compute.

Together these keep the report a *lower* bound under the model's
axioms while staying faithful to the shape; the ratios between rows
(preset x weight format), not the absolute values, are the decision
signal.

## The trace pipeline (the second bridge)

Two more scripts pair with the Rust trace harness
(`crates/runtime/examples/trace_profile.rs`):

- **`deepinfer_trace_attribution.py`** — consumes a DeepInfer Chrome
  trace + its sidecar and runs Proofline's
  `attribute_from_profiler_trace` (the `--from-trace` /
  `--profile-gap` 4-bucket analysis) against the mirror baseline,
  producing the host-bubble / unfused-spill / kernel-microefficiency /
  canonical-floor decomposition of a run.
- **`deepinfer_model_mirror.py`** — the model baseline: a torch
  `nn.Module` implementing the **same mathematics the engine executes**
  (the engine-faithful absorbed-MLA form: `q_a -> q_b`, `kv_a`, grouped
  `wv`+`wo`, YOCO cross layers, top-8 MoE + shared expert, LM head) on
  `meta` tensors. Its documented simplifications (shared input cache,
  static expert selection, static budget slice) are shape-preserving
  and value-independent; the DSA indexer's real executed work stays on
  the trace side, which is exactly the kernel-microefficiency bucket.

```bash
cargo run --release -p deepinfer-runtime --example trace_profile -- \
    --mode modeled --preset b200 --fmt bf16
python3 scripts/proofline/deepinfer_trace_attribution.py \
    --trace trace-deepinfer-modeled-b200-bf16.json \
    --sidecar trace-deepinfer-modeled-b200-bf16-sidecar.json
```

The modeled lane is fully deterministic (byte-identical trace across
runs and machines); its checked-in attribution is
[`docs/PROFILING-TRACE.md`](../../docs/PROFILING-TRACE.md) and CI
re-verifies the trace hash. The live lane measures the real pipeline
(CPU gold path; `--gpu` upgrades to real CUDA/HIP-event kernel timings
when a device is present).

Note on dtypes: Proofline's `analyze` dtype surface is bf16-level (it
models quantization through its LLM quant-spec lane, not per-op
dtype casts), so the apples-to-apples attribution lane is `--fmt bf16`;
the fp8/nvfp4 format story lives in the floors profile above.

## Determinism and the CI gate

- The sweep is pure arithmetic over pinned presets — byte-identical
  across runs and machines.
- The Z3 certificate line is emitted from the live proof when
  `z3-solver` is importable (0.1 s: linear arithmetic over 256 decode
  timestamps), otherwise from the recorded constants; `--z3` makes the
  live proof mandatory and fails if it does not re-prove the recorded
  bound.
- CI (`.github/workflows/ci.yml`, manual dispatch) regenerates
  `docs/PROOFLINE.md` and diffs it against the checked-in copy, so a
  proofline upgrade that moves the model cannot silently change the
  report.
- The modeled trace lane is Rust-only and fast: CI regenerates the
  trace on every push and hash-verifies it (no torch needed); the
  attribution diff runs in the manual proofline job (it needs torch).
