<!-- Deterministic artifact: regenerate with
  cargo run --release -p deepinfer-runtime --example trace_profile -- \
    --mode modeled --preset b200 --fmt bf16
  python3 scripts/proofline/deepinfer_trace_attribution.py \
    --trace trace-deepinfer-modeled-b200-bf16.json \
    --sidecar trace-deepinfer-modeled-b200-bf16-sidecar.json \
    --out docs/PROFILING-TRACE.md
  The trace is byte-identical across runs and machines; its SHA-256 is
  a5f770fdf423ee1d3825b6936cc3eb295ad704be53e039db6ff4cd6f4b4d2972
  (CI re-verifies it). -->

# DeepInfer trace attribution — modeled lane on b200

Trace `trace-deepinfer-modeled-b200-bf16.json` (134925 events, 257 ProfilerStep markers), model baseline: the engine-faithful absorbed-MLA mirror on `B200`.

| bucket | µs / step |
|---|---|
| 1_host_launch_and_sync_bubble_us | 0.0 |
| 2_unfused_spill_and_graph_redundancy_us | 0.0 |
| 3_kernel_microefficiency_gap_us | 0.0 |
| 4_canonical_model_floor_us | 5610.3 |

- wall per step: **5610.3 µs**
- GPU busy per step: **5610.3 µs**

Top kernels (per step):

| kernel | calls/step | µs/step | share of GPU busy |
|---|---|---|---|
| moe_grouped_gate_up | 61.0 | 1135.727 | 20.2% |
| cross_q_proj | 29.0 | 1079.842 | 19.2% |
| o_proj | 29.0 | 1079.842 | 19.2% |
| moe_grouped_down | 61.0 | 567.895 | 10.1% |
| qkv_lora_proj | 32.0 | 521.473 | 9.3% |
