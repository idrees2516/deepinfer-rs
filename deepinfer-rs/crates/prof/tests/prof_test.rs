//! CPU-gold tests for the profiling crate: emitter determinism and JSON
//! validity, span semantics, step markers, and the roofline ledger against
//! hand-computed values (no GPU anywhere — the same auto-skip contract as
//! the rest of the suite; here nothing is skipped, everything is CPU).

use deepinfer_prof::{
    finish, init, preset, record_event, record_kernel, span, step_span, write_trace_json, Binding,
    Category, WeightFormat,
};
use std::sync::{Mutex, OnceLock};

/// The profiler is a process-global; these tests must not interleave
/// (they init/finish the shared session). One lock, held for the whole
/// body of each global-state test.
fn global() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

/// A minimal JSON syntax check (std-only: no serde in the workspace).
fn assert_valid_json(s: &str) {
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    for (i, c) in s.chars().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth -= 1;
                assert!(depth >= 0, "unbalanced close at {i}");
            }
            _ => {}
        }
    }
    assert_eq!(depth, 0, "unbalanced braces");
    assert!(!in_str, "unterminated string");
    assert!(s.starts_with("{\"displayTimeUnit\":\"ns\",\"traceEvents\":["));
    assert!(s.ends_with("]}\n"));
}

#[test]
fn disabled_spans_are_noops() {
    let _g = global();
    // Without init(), spans record nothing and finish() is empty.
    let _s = span(Category::CpuOp, "noop");
    let report = finish();
    assert!(report.events.is_empty());
    assert_eq!(report.wall_us, 0.0);
}

#[test]
fn spans_record_categories_names_and_durations() {
    let _g = global();
    init();
    {
        let _a = span(Category::CpuOp, "outer");
        {
            let _b = span(Category::CpuOp, "inner");
            std::thread::sleep(std::time::Duration::from_micros(120));
        }
        record_kernel("gemm", 42.5, &[("src", "modeled")]);
    }
    let report = finish();
    assert_eq!(report.events.len(), 3);

    let outer = report.events.iter().find(|e| e.name == "outer").unwrap();
    let inner = report.events.iter().find(|e| e.name == "inner").unwrap();
    let gemm = report.events.iter().find(|e| e.name == "gemm").unwrap();
    assert_eq!(outer.cat, Category::CpuOp);
    assert_eq!(gemm.cat, Category::Kernel);
    // Inner starts at-or-after outer and runs strictly shorter.
    assert!(inner.ts_us >= outer.ts_us);
    assert!(inner.dur_us < outer.dur_us);
    assert!(inner.dur_us >= 100.0, "inner dur {} < 100us", inner.dur_us);
    assert_eq!(gemm.dur_us, 42.5);
    // The kernel event carries its source args.
    assert!(gemm
        .args
        .contains(&("src".to_string(), "modeled".to_string())));

    let json = write_trace_json(&report);
    assert_valid_json(&json);
    assert!(json.contains("\"ph\":\"X\""));
    assert!(json.contains("\"cat\":\"kernel\""));
    assert!(json.contains("\"args\":{\"src\":\"modeled\"}"));
    assert!(json.contains("\"ph\":\"M\",\"name\":\"thread_name\""));
}

#[test]
fn step_markers_are_sequential_user_annotations() {
    let _g = global();
    init();
    for _ in 0..4 {
        let _s = step_span();
        let _k = span(Category::CpuOp, "work");
    }
    let report = finish();
    // 4 step markers + 4 spans.
    assert_eq!(report.events.len(), 8);
    let steps: Vec<&str> = report
        .events
        .iter()
        .filter(|e| e.cat == Category::UserAnnotation)
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(
        steps,
        vec![
            "ProfilerStep#1",
            "ProfilerStep#2",
            "ProfilerStep#3",
            "ProfilerStep#4"
        ]
    );
    // Sorted dump puts all metadata first, then events by ts.
    let json = write_trace_json(&report);
    assert_valid_json(&json);
    let idx = |name: &str| json.find(name).unwrap();
    assert!(idx("ProfilerStep#1") < idx("ProfilerStep#2"));
    assert!(idx("ProfilerStep#2") < idx("ProfilerStep#3"));
    assert!(idx("ProfilerStep#3") < idx("ProfilerStep#4"));
}

#[test]
fn threads_get_distinct_tids_and_valid_json() {
    let _g = global();
    init();
    let h1 = std::thread::spawn(|| {
        let _s = span(Category::CpuOp, "thread1");
    });
    let h2 = std::thread::spawn(|| {
        let _s = span(Category::CpuOp, "thread2");
    });
    h1.join().unwrap();
    h2.join().unwrap();
    let report = finish();
    assert_eq!(report.events.len(), 2);
    let tids: Vec<u32> = report.events.iter().map(|e| e.tid).collect();
    assert_ne!(tids[0], tids[1], "two threads must map to two tids");
    assert_valid_json(&write_trace_json(&report));
}

#[test]
fn record_event_is_a_noop_when_disabled() {
    let _g = global();
    record_kernel("gemm", 1.0, &[]);
    record_event(Category::CpuOp, "op", 1.0, &[]);
    let report = finish();
    assert!(report.events.is_empty());
}

// ---------------------------------------------------------------------------
// Roofline ledger — hand-computed goldens (Proofline's stage axiom).
// ---------------------------------------------------------------------------

#[test]
fn b200_gemv_decode_op_hits_the_memory_wall() {
    // One decode GEMV: 4096x4096 bf16 weight read = 33.55 MB, 2*16.7M
    // FLOPs = 33.55 MFLOP; on B200: W/F = 33.55e6/2250e12 = 0.0149 us,
    // Q/B = 33.55e6/8e12 = 4.19 us, tau = 0.8 us -> memory-bound.
    let b200 = preset("b200").unwrap();
    let op = deepinfer_prof::OpCost {
        name: "gemv".into(),
        flops: 2.0 * 4096.0 * 4096.0,
        bytes: 2.0 * 4096.0 * 4096.0,
        kernels: 1,
        fmt: WeightFormat::Bf16,
    };
    assert_eq!(op.binding(b200), Binding::Memory);
    let want = (2.0 * 4096.0 * 4096.0) / 8.0e12 * 1e6;
    assert!((op.modeled_us(b200) - want).abs() < 1e-9);
}

#[test]
fn prefill_gemm_is_compute_bound_on_b200() {
    // 8192x4096x4096 fp8 GEMM: W = 2*8192*4096*4096 = 2.75e11 FLOP;
    // Q = (8192 + 4096)*4096 B = 50.3 MB -> W/F = 61.2 us vs Q/B = 6.3 us.
    let b200 = preset("b200").unwrap();
    let m = 8192.0;
    let k = 4096.0;
    let n = 4096.0;
    let op = deepinfer_prof::OpCost {
        name: "gemm".into(),
        flops: 2.0 * m * k * n,
        bytes: (m * k + k * n) * 1.0,
        kernels: 1,
        fmt: WeightFormat::Fp8,
    };
    assert_eq!(op.binding(b200), Binding::Compute);
    let want = (2.0 * m * k * n / 4500e12).max((m * k + k * n) / 8.0e12) * 1e6;
    assert!((op.modeled_us(b200) - want).abs() < 1e-9);
}

#[test]
fn tiny_ops_hit_the_launch_floor() {
    let b200 = preset("b200").unwrap();
    let op = deepinfer_prof::OpCost {
        name: "add".into(),
        flops: 1.0,
        bytes: 1.0,
        kernels: 3,
        fmt: WeightFormat::Fp32,
    };
    assert_eq!(op.binding(b200), Binding::Serial);
    assert!((op.modeled_us(b200) - 3.0 * 0.8).abs() < 1e-12);
}

#[test]
fn h100_and_mi300x_fall_back_to_fp8_for_int4() {
    // H100/MI300X have no INT4 tensor path: peak(int4) == peak(fp8).
    for name in ["h100", "mi300x"] {
        let spec = preset(name).unwrap();
        assert_eq!(spec.peak(WeightFormat::Int4), spec.peak(WeightFormat::Fp8));
    }
    let b200 = preset("b200").unwrap();
    assert_eq!(b200.peak(WeightFormat::Int4), 9000e12);
    assert_eq!(b200.peak(WeightFormat::Fp8), 4500e12);
    // The byte densities of the weight formats.
    assert_eq!(WeightFormat::Int4.bytes_per_elem(), 0.5625);
    assert_eq!(WeightFormat::Fp8.bytes_per_elem(), 1.0);
    assert_eq!(WeightFormat::Bf16.bytes_per_elem(), 2.0);
}

#[test]
fn ledger_totals_and_ranking() {
    let b200 = preset("b200").unwrap();
    let mut ledger = deepinfer_prof::OpLedger::new();
    ledger.op("big", 4.5e12, 8.0e9, 1, WeightFormat::Fp8); // 1000 us compute
    ledger.op("small", 2.25e12, 4.0e9, 1, WeightFormat::Fp8); // 500 us
    ledger.op("tiny", 1.0, 1.0, 4, WeightFormat::Fp32); // 3.2 us serial
    let (w, q, k) = ledger.totals();
    assert!((w - (4.5e12 + 2.25e12 + 1.0)).abs() < 1e-6);
    assert!((q - 12.0e9 - 1.0).abs() < 1e-6);
    assert_eq!(k, 6);
    let top = ledger.top(b200, 2);
    assert_eq!(top[0].1.name, "big");
    assert!((top[0].2 - 1000.0).abs() < 1e-6);
    assert_eq!(top[1].1.name, "small");
    // Unfused schedule = sum of per-op maxima (the tiny op is 4 launches).
    let want = 1000.0 + 500.0 + 4.0 * 0.8;
    assert!((ledger.schedule_us(b200) - want).abs() < 1e-6);
    // Fused stage time charges one tau per op (3 stages here).
    let stage_want = (1000.0 + 500.0) + 0.8;
    assert!((ledger.stage_us(b200) - stage_want).abs() < 1e-6);
}

#[test]
fn presets_match_the_pinned_proofline_constants() {
    // The four presets the checked-in docs/PROOFLINE.md floors profile,
    // pinned from proofline 1.4.0 devices.py (spec values).
    let b200 = preset("b200").unwrap();
    assert_eq!(b200.bandwidth, 8.0e12);
    assert_eq!(b200.tau_graph_us, 0.8);
    assert_eq!(b200.tau_eager_us, 10.0);
    assert_eq!(b200.vram_gb, 192.0);
    assert!((b200.peak(WeightFormat::Bf16) - 2250e12).abs() < 1e-3);
    let h100 = preset("h100").unwrap();
    assert_eq!(h100.bandwidth, 3.35e12);
    assert_eq!(h100.tau_graph_us, 1.0);
    assert!((h100.peak(WeightFormat::Bf16) - 989.4e12).abs() < 1e-3);
    let mi300x = preset("mi300x").unwrap();
    assert_eq!(mi300x.bandwidth, 5.3e12);
    assert_eq!(mi300x.tau_graph_us, 1.2);
    assert_eq!(mi300x.tau_eager_us, 12.0);
    let rtx5090 = preset("rtx5090").unwrap();
    assert_eq!(rtx5090.bandwidth, 1.792e12);
    assert!((rtx5090.tau_graph_us - 0.93).abs() < 1e-12);
    assert!((rtx5090.tau_eager_us - 10.32).abs() < 1e-12);
    assert!(preset("nope").is_none());
    assert_eq!(deepinfer_prof::PRESETS.len(), 4);
}
