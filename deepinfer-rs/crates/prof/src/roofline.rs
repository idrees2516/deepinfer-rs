//! The roofline op ledger — Proofline's idealized model, evaluated on
//! DeepInfer's own execution schedule.
//!
//! [`GpuSpec`] mirrors Proofline's hardware presets (pinned from
//! `proofline/devices.py` 1.4.0; see each constant's source comment) so
//! the Rust-side modeled lane and the Proofline-side floors are the same
//! model. [`OpCost`] is one op (kernel or kernel group) of the engine's
//! launch schedule with its FLOPs, compulsory HBM traffic and kernel
//! count; [`OpLedger`] accumulates a run's schedule and reports per-op
//! modeled durations, bindings and the stage totals.
//!
//! The per-op duration axiom is Proofline's stage axiom at op
//! granularity: `t_i = max(W_i / F_eff, Q_i / B, k_i · τ_graph)` — an op
//! runs at the tensor-core rate (W/F), the HBM stream rate (Q/B) or the
//! graph-launch floor (k·τ), whichever dominates. Summing per-op maxima
//! gives the *unfused* schedule time (Proofline's `T_stage` with one
//! stage per op); the gap to the same workload as fused stages is
//! exactly the "unfused spill + kernel microefficiency" buckets of
//! Proofline's 4-bucket trace attribution.

/// Hardware roofline constants of one GPU preset (Proofline 1.4.0
/// `devices.py`, spec — uncalibrated — values; B200/H100/MI300X/RTX5090
/// are the presets the checked-in `docs/PROOFLINE.md` floors use).
#[derive(Clone, Copy, Debug)]
pub struct GpuSpec {
    /// Preset name (`"b200"`, ...).
    pub name: &'static str,
    /// Vendor arch tag (`"sm100"`, ...).
    pub arch: &'static str,
    /// Peak dense tensor-core FLOP/s per weight format (bf16 / fp8 /
    /// int4 / fp32).
    pub peak_flops: [f64; 4],
    /// HBM stream bandwidth, bytes/s.
    pub bandwidth: f64,
    /// Per-kernel graph-launch floor, µs (Proofline's `tau_graph`).
    pub tau_graph_us: f64,
    /// Per-kernel eager launch overhead, µs (`tau_eager`).
    pub tau_eager_us: f64,
    /// Device memory, GB.
    pub vram_gb: f64,
}

impl GpuSpec {
    /// Peak FLOP/s for a weight format, falling back to the next wider
    /// format when a device has no narrower path (Proofline's
    /// `peak_flops` fallback semantics: H100/MI300X have no INT4
    /// tensor-core rate and run NVFP4-scale formats at the FP8 rate).
    pub fn peak(&self, fmt: WeightFormat) -> f64 {
        match fmt {
            WeightFormat::Bf16 => self.peak_flops[0],
            WeightFormat::Fp8 => self.peak_flops[1],
            WeightFormat::Int4 => {
                if self.peak_flops[2] > 0.0 {
                    self.peak_flops[2]
                } else {
                    self.peak_flops[1]
                }
            }
            WeightFormat::Fp32 => self.peak_flops[3],
        }
    }
}

/// Weight format of an op's tensor-core path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// bf16 weights (the reference lane).
    Bf16,
    /// FP8 weights (the V4.1 default).
    Fp8,
    /// NVFP4-scale int4 weights (`0.5625 B/elem` with g32 scales).
    Int4,
    /// fp32 (the CPU-gold / normalization lane).
    Fp32,
}

impl WeightFormat {
    /// Bytes per weight element (the NVFP4 recipe is int4 + fp8 g32
    /// scales = 4.5 bit/elem).
    pub const fn bytes_per_elem(self) -> f64 {
        match self {
            WeightFormat::Bf16 => 2.0,
            WeightFormat::Fp8 => 1.0,
            WeightFormat::Int4 => 0.5625,
            WeightFormat::Fp32 => 4.0,
        }
    }
}

/// B200 (sm100): 148 SMs, 8 TB/s, FP8 dense 4.5 PF, INT4 9 PF —
/// `proofline.devices.GPU_PRESETS["b200"]` (spec).
pub const B200: GpuSpec = GpuSpec {
    name: "b200",
    arch: "sm100",
    peak_flops: [2250e12, 4500e12, 9000e12, 80e12],
    bandwidth: 8.0e12,
    tau_graph_us: 0.8,
    tau_eager_us: 10.0,
    vram_gb: 192.0,
};

/// H100 (sm90): 132 SMs, 3.35 TB/s, FP8 dense 1.979 PF, no INT4 path
/// (falls back to FP8) — `GPU_PRESETS["h100"]` (spec).
pub const H100: GpuSpec = GpuSpec {
    name: "h100",
    arch: "sm90",
    peak_flops: [989.4e12, 1978.9e12, 0.0, 67.0e12],
    bandwidth: 3.35e12,
    tau_graph_us: 1.0,
    tau_eager_us: 10.0,
    vram_gb: 80.0,
};

/// MI300X (cdna3): 304 CUs, 5.3 TB/s, FP8 2.615 PF, no INT4 path —
/// `GPU_PRESETS["mi300x"]` (spec).
pub const MI300X: GpuSpec = GpuSpec {
    name: "mi300x",
    arch: "cdna3",
    peak_flops: [1307.4e12, 2614.9e12, 0.0, 163.4e12],
    bandwidth: 5.3e12,
    tau_graph_us: 1.2,
    tau_eager_us: 12.0,
    vram_gb: 192.0,
};

/// RTX5090 (sm120): 170 SMs, 1.792 TB/s, FP8 419 TF, INT4 838 TF —
/// `GPU_PRESETS["rtx5090"]` (spec).
pub const RTX5090: GpuSpec = GpuSpec {
    name: "rtx5090",
    arch: "sm120",
    peak_flops: [209.5e12, 419.0e12, 838.0e12, 104.8e12],
    bandwidth: 1.792e12,
    tau_graph_us: 0.93,
    tau_eager_us: 10.32,
    vram_gb: 32.0,
};

/// The presets the checked-in Proofline floors profile (same order as
/// `docs/PROOFLINE.md`).
pub const PRESETS: [GpuSpec; 4] = [B200, H100, MI300X, RTX5090];

/// A preset by name (e.g. `"b200"`), `None` when unknown.
pub fn preset(name: &str) -> Option<&'static GpuSpec> {
    PRESETS.iter().find(|p| p.name == name)
}

/// Which roofline wall an op hits first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Tensor-core / ALU throughput (`W / F`).
    Compute,
    /// HBM stream (`Q / B`).
    Memory,
    /// Launch floor (`k · τ_graph`).
    Serial,
}

impl Binding {
    /// The Proofline tag string.
    pub fn as_str(self) -> &'static str {
        match self {
            Binding::Compute => "compute",
            Binding::Memory => "memory",
            Binding::Serial => "serial",
        }
    }
}

/// One op of the engine's launch schedule.
#[derive(Clone, Debug)]
pub struct OpCost {
    /// Op name (as it appears in the trace / report).
    pub name: String,
    /// FLOPs (all tensor-core work counted at the effective rate's
    /// format).
    pub flops: f64,
    /// Compulsory HBM traffic, bytes (weights + activations + KV reads
    /// and writes the op cannot avoid).
    pub bytes: f64,
    /// Kernel launches the op costs (fused groups count once).
    pub kernels: u32,
    /// The tensor-core weight format of the op.
    pub fmt: WeightFormat,
}

impl OpCost {
    /// The modeled duration, µs: `max(W/F, Q/B, k·τ_graph)` (all terms
    /// normalized to microseconds).
    pub fn modeled_us(&self, spec: &GpuSpec) -> f64 {
        let w = self.flops / spec.peak(self.fmt) * 1e6;
        let q = self.bytes / spec.bandwidth * 1e6;
        let s = self.kernels as f64 * spec.tau_graph_us;
        w.max(q).max(s)
    }

    /// Which wall the op hits on `spec`.
    pub fn binding(&self, spec: &GpuSpec) -> Binding {
        let w = self.flops / spec.peak(self.fmt) * 1e6;
        let q = self.bytes / spec.bandwidth * 1e6;
        let s = self.kernels as f64 * spec.tau_graph_us;
        if w >= q && w >= s {
            Binding::Compute
        } else if q >= s {
            Binding::Memory
        } else {
            Binding::Serial
        }
    }
}

/// A run's schedule ledger: the ordered ops with their modeled costs.
#[derive(Clone, Debug, Default)]
pub struct OpLedger {
    ops: Vec<OpCost>,
}

impl OpLedger {
    /// An empty ledger.
    pub fn new() -> OpLedger {
        OpLedger { ops: Vec::new() }
    }

    /// Appends one op.
    pub fn push(&mut self, op: OpCost) {
        self.ops.push(op);
    }

    /// Builds an op builder-style and appends it.
    pub fn op(&mut self, name: &str, flops: f64, bytes: f64, kernels: u32, fmt: WeightFormat) {
        self.ops.push(OpCost {
            name: name.to_string(),
            flops,
            bytes,
            kernels,
            fmt,
        });
    }

    /// The recorded ops.
    pub fn ops(&self) -> &[OpCost] {
        &self.ops
    }

    /// The recorded ops, mutable (for refining the just-pushed op's
    /// costs — e.g. charging the sparse read after the fact).
    pub fn ops_mut(&mut self) -> &mut [OpCost] {
        &mut self.ops
    }

    /// The unfused schedule time on `spec` (sum of per-op maxima), µs.
    pub fn schedule_us(&self, spec: &GpuSpec) -> f64 {
        self.ops.iter().map(|o| o.modeled_us(spec)).sum()
    }

    /// The fused-stage time on `spec`, µs — Proofline's `T_stage` form
    /// with one stage per op: `Σ max(W_i/F, Q_i/B, τ_graph)` (a fused
    /// stage group shares one launch, so unlike
    /// [`OpLedger::schedule_us`] the launch floor is charged once per
    /// op, not once per kernel).
    pub fn stage_us(&self, spec: &GpuSpec) -> f64 {
        self.ops
            .iter()
            .map(|op| {
                let w = op.flops / spec.peak(op.fmt) * 1e6;
                let q = op.bytes / spec.bandwidth * 1e6;
                w.max(q).max(spec.tau_graph_us)
            })
            .sum()
    }

    /// Total FLOPs / bytes / kernels of the ledger.
    pub fn totals(&self) -> (f64, f64, u32) {
        (
            self.ops.iter().map(|o| o.flops).sum(),
            self.ops.iter().map(|o| o.bytes).sum(),
            self.ops.iter().map(|o| o.kernels).sum(),
        )
    }

    /// The top-`n` ops by modeled duration on `spec` (ties by input
    /// order — deterministic).
    pub fn top(&self, spec: &GpuSpec, n: usize) -> Vec<(usize, &OpCost, f64)> {
        let mut ranked: Vec<(usize, &OpCost, f64)> = self
            .ops
            .iter()
            .enumerate()
            .map(|(i, o)| (i, o, o.modeled_us(spec)))
            .collect();
        ranked.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(n);
        ranked
    }
}
