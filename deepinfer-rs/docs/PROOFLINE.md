> Z3 certificate (b200/fp8): proven=True (refutation UNSAT + tight witness SAT) — no valid prefill+decode schedule completes faster than 839.4 ms under the idealized roofline axioms

# DeepInfer-rs — Proofline roofline profile

DeepSeek-V4.1-Flash serving shape, profiled on Proofline's idealized
roofline latency lower bounds (zero VRAM). Prompt 8192 tok, decode 256 tok, batch 1.

## Model (the runtime `ModelConfig`, pinned by the config golden)

| field | value |
|---|---|
| layers | 61 (32 self + 29 cross YOCO) |
| hidden / heads | 4096 / 64 x (512 absorbed, 64 rope) |
| MLA | kv-lora 448, q-lora 1536, o-lora 512 (8 groups) |
| DSA | 64 heads x 112, topk 2048, block 64, conv 3/7/15 |
| MoE | 256 routed / 8 active / 1 shared, d_expert 1024 |
| vocab | 129,280 |

Derived totals per Proofline's param model:

- backbone weights: **213.98 B** params
- active per token: **23.093 B** params
- MTP draft (est.): 0.201 B params

## Floors across hardware and weight formats

| preset | weights | TTFT floor | prefill bound | TPOT floor | decode bound | weights/step | VRAM min |
|---|---|---|---|---|---|---|---|
| b200 | bf16 | 192.25 ms | compute | 5807.0 us | memory | 46185 MB | 428.9 GB |
| b200 | fp8 | 96.12 ms | compute | 2903.5 us | memory | 23093 MB | 214.5 GB |
| b200 | nvfp4 | 48.06 ms | compute | 1640.6 us | memory | 12990 MB | 120.9 GB |
| h100 | bf16 | 437.19 ms | compute | 13867.4 us | memory | 46185 MB | 428.9 GB |
| h100 | fp8 | 218.58 ms | compute | 6933.7 us | memory | 23093 MB | 214.5 GB |
| h100 | nvfp4 | 218.58 ms | compute | 3917.9 us | memory | 12990 MB | 120.9 GB |
| mi300x | bf16 | 330.85 ms | compute | 8765.2 us | memory | 46185 MB | 428.9 GB |
| mi300x | fp8 | 165.42 ms | compute | 4382.6 us | memory | 23093 MB | 214.5 GB |
| mi300x | nvfp4 | 165.42 ms | compute | 2476.4 us | memory | 12990 MB | 120.9 GB |
| rtx5090 | bf16 | 2064.69 ms | compute | 25923.9 us | memory | 46185 MB | 428.9 GB |
| rtx5090 | fp8 | 1032.34 ms | compute | 12962.0 us | memory | 23093 MB | 214.5 GB |
| rtx5090 | nvfp4 | 516.17 ms | compute | 7324.1 us | memory | 12990 MB | 120.9 GB |

## Reading the floors (the optimization ledger mapping)

- **Prefill is `compute`-bound at B200/fp8** (W 432895.6 GFLOP vs Q 213960 MB): routed-expert GEMMs dominate — the grouped tcgen05 kernels (G4) collect the ~2x tensor-core rate; NVFP4 grouped weights halve the stream further (tracked follow-up).
- **Decode is `memory`-bound at B200/fp8, 23093 MB of weights per step**: weight streaming dominates — batch packing (the serve graphs), FP8/NVFP4 weights and the KV-L2 tier move the floor; the critical batch where compute takes over is **281** on this preset.
- **KV traffic at the profiled prompt**: 34593 MB read across decode — the DSA sparse budget (topk 2048) floors attention KV reads; the FP8 KV cache (the V4.1 default) halves them again.

## Limits

These are *lower bounds under Proofline's explicit roofline model* —
stage-fused kernels, ideal overlaps, fixed (F_eff, B, tau_graph).
Real kernels sit above the floor; the ratios between rows, not the
absolute values, drive decisions. The MLA param-count approximation
(standard-attention form, ~6% of a layer's total) is documented in
scripts/proofline/README.md.
