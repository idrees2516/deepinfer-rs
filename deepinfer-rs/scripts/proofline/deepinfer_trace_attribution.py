"""DeepInfer trace attribution — Proofline's 4-bucket analysis of a
DeepInfer Chrome trace.

Consumes the trace (`trace_profile --mode modeled|live`) plus its sidecar
(the mirror shape + the profiled preset), builds the engine-faithful
torch mirror (`deepinfer_model_mirror.py`) on `meta` tensors, and runs
Proofline's `attribute_from_profiler_trace` to decompose the measured /
modeled schedule into:

1. **host launch + sync bubble** — wall time no kernel is executing
   (scheduler gaps, sampler stalls, host readback);
2. **unfused spill + graph redundancy** — kernel time above the
   canonical stage-fusion floor of the same mathematics;
3. **kernel microefficiency gap** — the residual above the stage floor
   (the DSA indexer's executed work above the attention floor, epilogue
   headroom, ...);
4. **canonical model floor** — the fused idealized floor itself.

Usage:

```bash
# modeled lane (deterministic; CI-able):
cargo run --release -p deepinfer-runtime --example trace_profile -- \\
    --mode modeled --preset b200 --fmt fp8 \\
    --out /tmp/modeled.json --sidecar /tmp/modeled-sidecar.json
python3 scripts/proofline/deepinfer_trace_attribution.py \\
    --trace /tmp/modeled.json --sidecar /tmp/modeled-sidecar.json

# live lane (measured; on-GPU when a device is present):
cargo run --release -p deepinfer-runtime --example trace_profile -- \\
    --mode live --gpu --out /tmp/live.json --sidecar /tmp/live-sidecar.json
python3 scripts/proofline/deepinfer_trace_attribution.py \\
    --trace /tmp/live.json --sidecar /tmp/live-sidecar.json
```

`--out PATH` writes the Markdown report (the checked-in lane report is
`docs/PROFILING.md`'s trace section). The live CPU lane (no GPU) has no
kernel events: the attribution then reports the host-only buckets and
the mirror's modeled floor for context (the full 4-bucket attribution
needs the GPU live lane or the modeled lane).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from deepinfer_model_mirror import build_mirror  # noqa: E402


def _gpu(preset: str | None):
    from proofline import GPU_PRESETS

    if preset and preset in GPU_PRESETS:
        return GPU_PRESETS[preset]
    return GPU_PRESETS["b200"]


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepInfer trace attribution (Proofline 4-bucket)")
    parser.add_argument("--trace", required=True, help="the Chrome trace JSON (trace_profile --out)")
    parser.add_argument("--sidecar", required=True, help="the sidecar JSON (trace_profile --sidecar)")
    parser.add_argument("--out", default=None, help="optional Markdown report path")
    args = parser.parse_args()

    try:
        from proofline import attribute_from_profiler_trace  # noqa: F401
    except ImportError:
        print(
            "proofline is required: pip install git+https://github.com/kongtou20070406/proofline.git",
            file=sys.stderr,
        )
        return 2

    side = json.loads(pathlib.Path(args.sidecar).read_text(encoding="utf-8"))
    shape = side["shape"]
    preset = side.get("preset")
    gpu = _gpu(preset)

    # Kernel events present? (the modeled lane always has them; a live
    # CPU-lane trace has none and degenerates to host-only attribution.)
    raw = json.loads(pathlib.Path(args.trace).read_text(encoding="utf-8"))
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    has_kernels = any(
        isinstance(e, dict) and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        for e in events
    )

    cached = int(side["prompt_len"]) + max(0, int(side.get("gen_len", 1)))
    model, example = build_mirror(shape, min(cached, max(1, shape.get("sparse_attn_kv_budget", cached))))

    # Step count from the sidecar: back-to-back ProfilerStep markers merge
    # into one interval in trace interval algebra, so the marker count is
    # not a valid step count — the sidecar's gen_len + 1 (prefill) is.
    n_steps = int(side.get("gen_len", 1)) + 1
    result = attribute_from_profiler_trace(
        args.trace,
        model,
        example,
        gpu,
        dtype="bf16",
        n_steps_in_trace=n_steps,
    )

    lines: list[str] = []
    title = f"DeepInfer trace attribution — {side.get('mode', '?')} lane"
    if side.get("preset"):
        title += f" on {side['preset']}"
    lines.append(f"# {title}")
    lines.append("")
    lines.append(
        f"Trace `{pathlib.Path(args.trace).name}` ({len(events)} events, "
        f"{result['steps_averaged']} ProfilerStep markers), model baseline: the "
        f"engine-faithful absorbed-MLA mirror on `{result['device_model']}`."
    )
    lines.append("")
    lines.append("| bucket | µs / step |")
    lines.append("|---|---|")
    buckets = result["buckets_us"]
    for key in (
        "1_host_launch_and_sync_bubble_us",
        "2_unfused_spill_and_graph_redundancy_us",
        "3_kernel_microefficiency_gap_us",
        "4_canonical_model_floor_us",
    ):
        if buckets.get(key) is not None:
            lines.append(f"| {key} | {buckets[key]:.1f} |")
    lines.append("")
    lines.append(f"- wall per step: **{result['T_wall_measured_us']:.1f} µs**")
    if side.get("weight_fmt") not in (None, "bf16"):
        lines.append(
            f"- note: the trace lane is `{side['weight_fmt']}` while the mirror baseline "
            "is bf16 (Proofline's `analyze` dtype surface); for the full 4-bucket "
            "attribution emit the trace with `--fmt bf16`"
        )
    lines.append(f"- GPU busy per step: **{result['T_gpu_busy_us']:.1f} µs**")
    if not has_kernels:
        lines.append(
            "- note: the live CPU lane has no kernel events — the host bubble "
            "is the whole wall; run `--mode modeled` (or `--mode live --gpu` on "
            "a GPU host) for the full 4-bucket attribution"
        )
    if result.get("top_gpu_kernels"):
        lines.append("")
        lines.append("Top kernels (per step):")
        lines.append("")
        lines.append("| kernel | calls/step | µs/step | share of GPU busy |")
        lines.append("|---|---|---|---|")
        for k in result["top_gpu_kernels"]:
            lines.append(
                f"| {k['kernel']} | {k['calls_per_step']} | "
                f"{k['gpu_time_us_per_step']} | {k['share_of_gpu_busy_pct']}% |"
            )
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
