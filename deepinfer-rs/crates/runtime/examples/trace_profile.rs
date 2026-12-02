//! Whole-system profiling harness — the Chrome-trace producer of the
//! DeepInfer profiling pipeline.
//!
//! Two lanes (see `docs/PROFILING.md`):
//!
//! * **`--mode live`** (default): runs the engine (the CPU gold path of
//!   `v41_tiny`, or the GPU `DeviceModel` when `--gpu` finds a device)
//!   under the Chrome-trace profiler and emits the measured trace —
//!   host spans (`cpu_op`), step markers (`ProfilerStep#n`) and, on the
//!   GPU lane, real CUDA/HIP-event kernel timings.
//! * **`--mode modeled --preset b200 --fmt fp8`**: emits the
//!   **deterministic idealized device schedule** of the real
//!   DeepSeek-V4.1-Flash serving shape (prompt 8192 / decode 256 /
//!   batch 1) — per-op kernel events with roofline-modeled durations
//!   plus the step markers, byte-identical across runs and machines.
//!
//! Both lanes write:
//!
//! * the Chrome/Catapult trace (`--out`, loadable in `chrome://tracing`,
//!   Perfetto, and consumable by Proofline's
//!   `scripts/proofline/deepinfer_trace_attribution.py`);
//! * a sidecar JSON (`--sidecar`) describing the mirror shape and lane,
//!   which the attribution script reads to build its model baseline.
//!
//! ```text
//! cargo run --release -p deepinfer-runtime --example trace_profile -- --mode live --out trace.json
//! cargo run --release -p deepinfer-runtime --example trace_profile -- --mode modeled --preset b200 --fmt fp8
//! ```
//!
//! Without a GPU (and without `--gpu`) the live lane runs the CPU gold
//! path — the same auto-skip contract as the test suite and
//! `golden_run`.

use std::fmt::Write as _;

use deepinfer_core::env::Env;
use deepinfer_gpu::{Backend, Gpu};
use deepinfer_prof::{preset as gpu_preset, Category, WeightFormat};
use deepinfer_runtime::roofline::{decode_step_ledger, prefill_ledger, SchedSpec};
use deepinfer_runtime::{DeepSeekModel, DeviceModel, ModelConfig, Precision};

// ---------------------------------------------------------------------------
// Minimal JSON writer (std-only; the workspace has no dependencies).
// ---------------------------------------------------------------------------

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// One JSON object builder (insertion-ordered).
struct Json {
    buf: String,
}

impl Json {
    fn new() -> Json {
        Json {
            buf: String::from("{"),
        }
    }
    fn key(&mut self, k: &str) {
        if !self.buf.ends_with('{') && !self.buf.ends_with('[') && !self.buf.ends_with(',') {
            self.buf.push(',');
        }
        let _ = write!(self.buf, "\"{}\":", esc(k));
    }
    fn str(&mut self, k: &str, v: &str) {
        self.key(k);
        let _ = write!(self.buf, "\"{}\"", esc(v));
    }
    fn num(&mut self, k: &str, v: f64) {
        self.key(k);
        if v.is_finite() {
            let _ = write!(self.buf, "{v:.6}");
        } else {
            self.buf.push_str("null");
        }
    }
    fn int(&mut self, k: &str, v: usize) {
        self.key(k);
        let _ = write!(self.buf, "{v}");
    }
    fn boolean(&mut self, k: &str, v: bool) {
        self.key(k);
        self.buf.push_str(if v { "true" } else { "false" });
    }
    fn raw_field(&mut self, k: &str, raw: &str) {
        self.key(k);
        self.buf.push_str(raw);
    }
    fn finish(mut self) -> String {
        self.buf.push('}');
        self.buf
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    mode: String,
    preset: String,
    fmt: String,
    prompt: usize,
    max_tokens: usize,
    out: Option<String>,
    sidecar: Option<String>,
    gpu: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        mode: "live".into(),
        preset: "b200".into(),
        fmt: "fp8".into(),
        prompt: 0,
        max_tokens: 0,
        out: None,
        sidecar: None,
        gpu: false,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--mode" if i + 1 < argv.len() => {
                a.mode = argv[i + 1].clone();
                i += 1;
            }
            "--preset" if i + 1 < argv.len() => {
                a.preset = argv[i + 1].clone();
                i += 1;
            }
            "--fmt" if i + 1 < argv.len() => {
                a.fmt = argv[i + 1].clone();
                i += 1;
            }
            "--prompt" if i + 1 < argv.len() => {
                a.prompt = argv[i + 1].parse().unwrap_or(0);
                i += 1;
            }
            "--max-tokens" if i + 1 < argv.len() => {
                a.max_tokens = argv[i + 1].parse().unwrap_or(0);
                i += 1;
            }
            "--out" if i + 1 < argv.len() => {
                a.out = Some(argv[i + 1].clone());
                i += 1;
            }
            "--sidecar" if i + 1 < argv.len() => {
                a.sidecar = Some(argv[i + 1].clone());
                i += 1;
            }
            "--gpu" => a.gpu = true,
            other => {
                eprintln!("unknown argument `{other}`; see the module docs for usage");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    a
}

fn fmt_spec(fmt: &str) -> (WeightFormat, f64) {
    match fmt {
        "bf16" => (WeightFormat::Bf16, 2.0),
        "fp8" => (WeightFormat::Fp8, 1.0),
        "nvfp4" => (WeightFormat::Int4, 1.0),
        _ => {
            eprintln!("unknown --fmt `{fmt}` (bf16 | fp8 | nvfp4)");
            std::process::exit(2);
        }
    }
}

/// The realistic V4.1-Flash config (the `from_json` golden's document).
const V41_FLASH_JSON: &str = r#"{
    "hidden_size": 4096, "num_hidden_layers": 61,
    "num_self_decoder_layers": 32, "num_cross_decoder_layers": 29,
    "num_attention_heads": 64, "head_dim": 512, "qk_rope_head_dim": 64,
    "kv_lora_rank": 448, "q_lora_rank": 1536, "rope_theta": 10000.0,
    "rms_norm_eps": 1e-4, "vocab_size": 129280,
    "max_position_embeddings": 163840, "n_wv_group": 8, "o_lora_rank": 512,
    "sliding_window": 128, "cross_attn_window": 512,
    "tie_word_embeddings": false, "kv_cache_dtype": "fp8",
    "dsa": { "num_heads": 64, "head_dim": 112, "block_size": 64,
             "topk_tokens": 2048, "preselect_per_block": 8,
             "quant_block": 2048, "conv_kernels": [3, 7, 15],
             "extrapolation_window": 8192 },
    "n_routed_experts": 256, "num_experts_per_tok": 8,
    "n_shared_experts": 1, "moe_intermediate_size": 1024,
    "expert_group_size": 1
}"#;

fn flash_config() -> ModelConfig {
    let json = deepinfer_core::json::Json::parse(V41_FLASH_JSON)
        .expect("the pinned V4.1-Flash document parses");
    ModelConfig::from_json(&json).expect("the pinned V4.1-Flash config validates")
}

/// The mirror shape of a config (the standard-attention-form fields the
/// Python-side mirror and the roofline bridge use).
fn mirror_shape(cfg: &ModelConfig) -> String {
    let mut j = Json::new();
    j.int("n_layers", cfg.n_layers);
    j.int("d_model", cfg.hidden_size);
    j.int("n_q_heads", cfg.n_heads);
    j.int("n_kv_heads", 1); // MQA (the absorbed KV row)
    j.int("d_head", cfg.head_dim); // absorbed query width
    j.int("d_head_v", cfg.kv_lora_rank()); // value width
    j.int("q_lora", cfg.q_lora_rank);
    j.int("kv_lora", cfg.kv_lora_rank());
    j.int("rope", cfg.rope_dim);
    j.int("d_ff", cfg.moe.intermediate); // shared expert width
    j.int("n_routed_experts", cfg.moe.num_routed);
    j.int("top_k", cfg.moe.num_activated);
    j.int("n_shared_experts", cfg.moe.num_shared);
    j.int("d_expert", cfg.moe.intermediate);
    j.int("vocab_size", cfg.vocab_size);
    j.int("sparse_attn_kv_budget", cfg.dsa.topk_tokens);
    j.int("cross_attn_window", cfg.cross_attn_window);
    j.int("n_self_layers", cfg.n_self_layers);
    j.int("n_cross_layers", cfg.n_cross_layers);
    j.int("o_groups", cfg.o_groups);
    j.int("o_lora", cfg.o_lora_rank);
    j.finish()
}

fn write_out(path: &str, text: &str) {
    if let Err(e) = std::fs::write(path, text) {
        eprintln!("trace_profile: cannot write {path}: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// The modeled lane: the deterministic idealized device schedule.
// ---------------------------------------------------------------------------

fn emit_ledger_at(
    ledger: &deepinfer_prof::OpLedger,
    spec: &deepinfer_prof::GpuSpec,
    ts_us: &mut f64,
    step: &str,
) -> f64 {
    let mut total = 0.0;
    for op in ledger.ops() {
        let dur = op.modeled_us(spec);
        deepinfer_prof::record_event_at(
            Category::Kernel,
            &op.name,
            *ts_us,
            dur,
            &[
                ("src", "modeled"),
                ("binding", op.binding(spec).as_str()),
                ("step", step),
            ],
        );
        *ts_us += dur;
        total += dur;
    }
    total
}

fn run_modeled(a: &Args) {
    let Some(spec) = gpu_preset(&a.preset) else {
        eprintln!(
            "unknown --preset `{}` (b200 | h100 | mi300x | rtx5090)",
            a.preset
        );
        std::process::exit(2);
    };
    let (fmt, kv_bpe) = fmt_spec(&a.fmt);
    let prompt = if a.prompt == 0 { 8192 } else { a.prompt };
    let gen = if a.max_tokens == 0 { 256 } else { a.max_tokens };
    let cfg = flash_config();
    let sched = SchedSpec {
        prompt_len: prompt,
        batch: 1,
        fmt,
        kv_bytes_per_elem: kv_bpe,
    };

    deepinfer_prof::init();
    let mut ts = 0.0f64;

    // Prefill: one step, its ops in schedule order.
    let pre = prefill_ledger(&cfg, &sched);
    let pre_us = {
        let start = ts;
        let d = emit_ledger_at(&pre, spec, &mut ts, "prefill");
        deepinfer_prof::record_event_at(
            Category::UserAnnotation,
            "ProfilerStep#0",
            start,
            d,
            &[("phase", "prefill"), ("src", "modeled")],
        );
        d
    };

    // Decode steps: one step each, with the growing cache.
    let mut tpot_us = 0.0;
    for t in 0..gen {
        let ledger = decode_step_ledger(&cfg, &sched, prompt + t);
        let start = ts;
        let d = emit_ledger_at(&ledger, spec, &mut ts, &format!("decode{t}"));
        deepinfer_prof::record_event_at(
            Category::UserAnnotation,
            &format!("ProfilerStep#{}", t + 1),
            start,
            d,
            &[("phase", "decode"), ("src", "modeled")],
        );
        tpot_us += d;
    }
    let report = deepinfer_prof::finish();

    // Summary.
    let (w, q, k) = pre.totals();
    println!(
        "modeled lane: {} / {} ({}), prompt {prompt}, decode {gen}, batch 1",
        cfg_label(&cfg),
        a.preset,
        a.fmt
    );
    println!(
        "  prefill: W {w:.3e} FLOP, Q {q:.3e} B, {k} kernel groups -> TTFT floor {pre_us:.1} us (Proofline T_stage form: {:.1} us)",
        pre.stage_us(spec)
    );
    let dec_last = decode_step_ledger(&cfg, &sched, prompt + gen - 1);
    println!(
        "  decode:  mean TPOT floor {:.1} us (last step {:.1} us; Proofline T_stage form: {:.1} us)",
        tpot_us / gen as f64,
        dec_last.schedule_us(spec),
        dec_last.stage_us(spec)
    );
    println!("  top ops by name (last decode step, 61-layer totals):");
    let mut by_name: Vec<(String, f64, u32)> = Vec::new();
    for op in dec_last.ops() {
        match by_name.iter_mut().find(|(n, _, _)| *n == op.name) {
            Some(slot) => {
                slot.1 += op.modeled_us(spec);
                slot.2 += op.kernels;
            }
            None => by_name.push((op.name.clone(), op.modeled_us(spec), op.kernels)),
        }
    }
    by_name.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (name, total, kernels) in by_name.iter().take(7) {
        println!(
            "    {:>18} {:>10.1} us  ({} launches, {:>7} dominant binding)",
            name,
            total,
            kernels,
            dec_last
                .ops()
                .iter()
                .find(|o| o.name == *name)
                .map(|o| o.binding(spec).as_str())
                .unwrap_or("?")
        );
    }
    println!("  e2e floor: {:.3} ms", (pre_us + tpot_us) / 1000.0);

    // Trace + sidecar.
    let out = a
        .out
        .clone()
        .unwrap_or_else(|| format!("trace-deepinfer-modeled-{}-{}.json", a.preset, a.fmt));
    write_out(&out, &deepinfer_prof::write_trace_json(&report));
    let mut side = Json::new();
    side.str("mode", "modeled");
    side.str("model", "DeepSeek-V4.1-Flash (DeepInfer-rs)");
    side.str("preset", &a.preset);
    side.str("weight_fmt", &a.fmt);
    side.str("kv_dtype", if kv_bpe == 1.0 { "fp8" } else { "bf16" });
    side.num("batch_size", 1.0);
    side.num("prompt_len", prompt as f64);
    side.num("gen_len", gen as f64);
    side.num("ttft_floor_us", pre_us);
    side.num("tpot_mean_floor_us", tpot_us / gen as f64);
    side.num("e2e_floor_ms", (pre_us + tpot_us) / 1000.0);
    side.boolean("deterministic", true);
    side.raw_field("shape", &mirror_shape(&cfg));
    let sidecar = a.sidecar.clone().unwrap_or_else(|| sidecar_path(&out));
    write_out(&sidecar, &side.finish());
    println!("wrote {out} ({} events) + {sidecar}", report.events.len());
}

fn cfg_label(cfg: &ModelConfig) -> String {
    format!(
        "{}L ({} self + {} cross), d {}",
        cfg.n_layers, cfg.n_self_layers, cfg.n_cross_layers, cfg.hidden_size
    )
}

fn sidecar_path(out: &str) -> String {
    let stem = out.strip_suffix(".json").unwrap_or(out);
    format!("{stem}-sidecar.json")
}

// ---------------------------------------------------------------------------
// The live lane: the measured CPU/GPU run.
// ---------------------------------------------------------------------------

fn run_live(a: &Args) {
    let cfg = ModelConfig::v41_tiny();
    let prompt_len = if a.prompt == 0 { 8 } else { a.prompt };
    let max_tokens = if a.max_tokens == 0 { 8 } else { a.max_tokens };
    let prompt: Vec<u32> = (0..prompt_len as u32).map(|t| (t * 61) % 250).collect();

    // GPU probe (auto-skip): the first CUDA/HIP device when asked for.
    let mut gpu_lane = String::from("cpu (v41_tiny gold path)");
    let mut device_note = String::new();
    let use_gpu = a.gpu && {
        let mut found = None;
        for b in [Backend::Cuda, Backend::Hip] {
            if let Ok(g) = Gpu::new(b) {
                if let Ok(n) = g.device_count() {
                    if n > 0 {
                        if let Ok(d) = g.device(0) {
                            found = Some((g, d));
                        }
                    }
                }
            }
        }
        if found.is_some() {
            gpu_lane = String::from("gpu (DeviceModel, f32)");
            true
        } else {
            println!("--gpu: no device present; running the CPU gold lane (auto-skip)");
            false
        }
    };

    deepinfer_prof::init();
    if use_gpu {
        let (g, d) = [Backend::Cuda, Backend::Hip]
            .iter()
            .find_map(|b| {
                Gpu::new(*b).ok().and_then(|g| {
                    g.device_count()
                        .ok()
                        .and_then(|n| (n > 0).then(|| g.device(0).ok().map(|d| (g, d))).flatten())
                })
            })
            .expect("probed above");
        let mut model =
            DeviceModel::random_init(&cfg, 42, &d, Precision::F32).expect("device model init");
        let p = deepinfer_gpu::nvtx::scope("trace_profile_live");
        let _ = p;
        {
            let _step = deepinfer_prof::step_span();
            let _pre = model.prefill(1, &prompt).expect("gpu prefill");
        }
        let mut tok = *prompt.last().expect("non-empty");
        for _ in 0..max_tokens {
            let _step = deepinfer_prof::step_span();
            let logits = model.decode_step(1, tok).expect("gpu decode");
            tok = argmax(&logits);
        }
        device_note = format!(
            "backend {}, device `{}`",
            g.backend().name(),
            d.props().name
        );
    } else {
        let mut model = DeepSeekModel::random_init(&cfg, 42).expect("model init");
        let env = Env::default();
        let params = deepinfer_sampler::SamplingParams {
            max_tokens,
            ..Default::default()
        };
        let req = deepinfer_runtime::GenerateRequest {
            prompt: prompt.clone(),
            params,
        };
        let out = deepinfer_runtime::generate(&mut model, vec![req], 1, &env).expect("generation");
        let _ = out;
    }
    let report = deepinfer_prof::finish();

    // Summary: step means by event name.
    let mut names: Vec<(String, f64, usize)> = Vec::new();
    for ev in &report.events {
        if let Some(slot) = names.iter_mut().find(|(n, _, _)| *n == ev.name) {
            slot.1 += ev.dur_us;
            slot.2 += 1;
        } else {
            names.push((ev.name.clone(), ev.dur_us, 1));
        }
    }
    names.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    println!("live lane: {gpu_lane}, prompt {prompt_len}, {max_tokens} decode steps");
    if !device_note.is_empty() {
        println!("  device: {device_note}");
    }
    println!(
        "  wall: {:.1} us over {} events",
        report.wall_us,
        report.events.len()
    );
    println!("  top work spans (total us / calls; step markers excluded):");
    for (name, total, n) in names
        .iter()
        .filter(|(name, _, _)| !name.starts_with("ProfilerStep#") && name != "prefill")
        .take(8)
    {
        println!("    {name:>22} {total:>10.1} us  x{n}");
    }

    // Trace + sidecar.
    let out_path = a
        .out
        .clone()
        .unwrap_or_else(|| "trace-deepinfer-live.json".to_string());
    write_out(&out_path, &deepinfer_prof::write_trace_json(&report));
    let mut side = Json::new();
    side.str("mode", "live");
    side.str("model", "DeepSeek-V4.1-Flash-tiny (DeepInfer-rs gold path)");
    side.str("lane", &gpu_lane);
    side.str("preset", "measured");
    side.num("batch_size", 1.0);
    side.num("prompt_len", prompt_len as f64);
    side.num("gen_len", max_tokens as f64);
    side.raw_field("shape", &mirror_shape(&cfg));
    let sidecar = a.sidecar.clone().unwrap_or_else(|| sidecar_path(&out_path));
    write_out(&sidecar, &side.finish());
    println!(
        "wrote {} ({} events) + {}",
        out_path,
        report.events.len(),
        sidecar
    );
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn main() {
    let args = parse_args();
    match args.mode.as_str() {
        "live" => run_live(&args),
        "modeled" => run_modeled(&args),
        other => {
            eprintln!("unknown --mode `{other}` (live | modeled)");
            std::process::exit(2);
        }
    }
}
