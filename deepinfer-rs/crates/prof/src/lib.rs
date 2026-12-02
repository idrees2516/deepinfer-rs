//! # deepinfer-prof — whole-system profiling for DeepInfer-rs
//!
//! Three instruments, one crate:
//!
//! 1. **The Chrome/Catapult trace emitter** ([`trace`]): thread-safe
//!    global profiler with RAII spans, `ProfilerStep#n` markers and
//!    kernel events, dumped as the `traceEvents` JSON that
//!    `chrome://tracing`, Perfetto and **Proofline's trace attribution**
//!    (`attribute_from_profiler_trace`) consume. This is the Rust-side
//!    half of the Proofline pipeline: a DeepInfer run produces a trace;
//!    `scripts/proofline/deepinfer_trace_attribution.py` attributes it
//!    into the four latency buckets (host launch/sync bubble, unfused
//!    spill, kernel microefficiency gap, canonical model floor).
//! 2. **The roofline op ledger** ([`roofline`]): the GPU presets pinned
//!    from Proofline's device model plus per-op
//!    `max(W/F, Q/B, k·τ)` accounting, so a measured (live) lane and a
//!    modeled (idealized-schedule) lane can be compared on the same
//!    axioms — the Rust twin of Proofline's `analyze_llm_generation`.
//! 3. **The timing-source conventions** (module docs of [`trace`]):
//!    `cpu_op`/`user_annotation` spans come from the host
//!    `Instant` clock; `kernel` events come either from real CUDA/HIP
//!    events (`crates/gpu`'s `Event::elapsed_us`, resolved after a
//!    synchronize) or from the roofline ledger's modeled durations
//!    (labeled in the event args, `src: "event"` vs `src: "modeled"`).
//!
//! ## Contract
//!
//! * **Zero-cost when disabled**: a span open/close costs one relaxed
//!   atomic load and a branch; nothing allocates until the profiler is
//!   [`init`]ialized.
//! * **std-only**: no dependencies, `#![forbid(unsafe_code)]` — same
//!   discipline as the rest of the workspace.
//! * **Deterministic dump**: events sort by `(ts, insertion)`; a
//!   deterministic run produces a byte-identical trace (the CI lane
//!   checks the modeled lane's trace this way).
//!
//! ```no_run
//! deepinfer_prof::init();
//! for _ in 0..4 {
//!     let _step = deepinfer_prof::step_span(); // ProfilerStep#n
//!     let _fwd = deepinfer_prof::span(deepinfer_prof::Category::CpuOp, "forward");
//! }
//! let report = deepinfer_prof::finish();
//! std::fs::write("trace.json", deepinfer_prof::write_trace_json(&report)).unwrap();
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod roofline;
pub mod trace;

pub use roofline::{preset, Binding, GpuSpec, OpCost, OpLedger, WeightFormat, PRESETS};
pub use trace::{write_trace_json, Category, TraceEvent, TraceReport};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;
use trace::{OpenSpan, Session, SharedSession};

/// Global enable flag — the disabled hot-path's single relaxed load.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// The session slot (created on first [`init`]).
static SESSION: OnceLock<SharedSession> = OnceLock::new();

/// Enables the profiler (clears any previous session). Idempotent.
pub fn init() {
    let slot = SESSION.get_or_init(SharedSession::default);
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(Session::open());
    }
    ENABLED.store(true, Ordering::Release);
}

/// Whether profiling is on (the cheap check every span does first).
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Stops profiling and returns the collected report (empty when the
/// profiler was never initialized).
pub fn finish() -> TraceReport {
    ENABLED.store(false, Ordering::Release);
    match SESSION.get() {
        Some(slot) => match slot.lock() {
            Ok(mut guard) => guard.take().map(Session::finish).unwrap_or_default(),
            Err(poisoned) => poisoned
                .into_inner()
                .take()
                .map(Session::finish)
                .unwrap_or_default(),
        },
        None => TraceReport::default(),
    }
}

/// A live span; records on drop. Created by [`span`] — never directly.
///
/// Dropping after [`finish`] is a no-op (the session is gone), which
/// keeps guard structs usable across a profiling session boundary.
pub struct Span {
    open: Option<OpenSpan>,
}

impl Span {
    /// A no-op span (profiling disabled — the default until [`init`]).
    #[must_use]
    pub fn noop() -> Span {
        Span { open: None }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(open) = self.open.take() {
            if let Some(slot) = SESSION.get() {
                let dur_us = open.start.elapsed().as_secs_f64() * 1e6;
                let mut guard = match slot.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(session) = guard.as_mut() {
                    open.close(session, dur_us);
                }
            }
        }
    }
}

/// Opens a span of `cat` named `name` — the RAII timing scope.
///
/// When the profiler is disabled this is one atomic load and a zero-sized
/// guard. Names may be dynamic (per-layer indices etc.); they are
/// formatted eagerly only when profiling is on.
#[must_use]
pub fn span(cat: Category, name: impl Into<String>) -> Span {
    if !enabled() {
        return Span::noop();
    }
    let (pid, tid) = Session::thread_ids();
    match SESSION.get().map(|s| s.lock()) {
        Some(Ok(guard)) => match guard.as_ref() {
            Some(session) => Span {
                open: Some(OpenSpan {
                    start: Instant::now(),
                    start_us: session.now_us(),
                    cat,
                    name: name.into(),
                    pid,
                    tid,
                    args: Vec::new(),
                }),
            },
            None => Span::noop(),
        },
        _ => Span::noop(),
    }
}

/// A `ProfilerStep#n` user annotation span — the step marker Proofline's
/// trace attribution normalizes per-step timings on (`torch.profiler`'s
/// step naming convention, so the trace needs no special casing).
#[must_use]
pub fn step_span() -> Span {
    let n = match SESSION.get().map(|s| s.lock()) {
        Some(Ok(mut guard)) => guard.as_mut().map(Session::next_step).unwrap_or_default(),
        _ => 0,
    };
    span(Category::UserAnnotation, format!("ProfilerStep#{n}"))
}

/// Records a complete event directly (no span): the kernel-event path.
///
/// `src: "event"` marks a real measured duration (CUDA/HIP event pair,
/// resolved by the caller after synchronize); `src: "modeled"` marks the
/// roofline lane. Passing `None` selects `"event"`.
pub fn record_kernel(name: &str, dur_us: f64, args: &[(&str, &str)]) {
    record_event(Category::Kernel, name, dur_us, args);
}

/// Records a copy/fill event (`gpu_memcpy` / `gpu_memset`).
pub fn record_copy(name: &str, dur_us: f64, bytes: f64, direction: &str) {
    record_event(
        Category::GpuMemcpy,
        name,
        dur_us,
        &[("bytes", &format!("{bytes:.0}")), ("dir", direction)],
    );
}

/// Records a one-shot complete event of any category.
pub fn record_event(cat: Category, name: &str, dur_us: f64, args: &[(&str, &str)]) {
    if !enabled() {
        return;
    }
    let (pid, tid) = Session::thread_ids();
    if let Some(Ok(mut guard)) = SESSION.get().map(|s| s.lock()) {
        if let Some(session) = guard.as_mut() {
            session.push(TraceEvent {
                ts_us: session.now_us(),
                dur_us,
                cat,
                name: name.to_string(),
                pid,
                tid,
                args: args
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                    .collect(),
            });
        }
    }
}

/// Records a complete event with an **explicit** timestamp — the
/// deterministic modeled lane (a schedule computed by the roofline
/// ledger, not measured on a wall clock: `ts_us` is the modeled
/// schedule time, `dur_us` the modeled op duration).
///
/// Sorting in [`write_trace_json`] still orders by `ts_us`, so a
/// deterministic schedule produces a byte-identical trace (the CI lane
/// diffs it).
pub fn record_event_at(cat: Category, name: &str, ts_us: f64, dur_us: f64, args: &[(&str, &str)]) {
    if !enabled() {
        return;
    }
    let (pid, tid) = Session::thread_ids();
    if let Some(Ok(mut guard)) = SESSION.get().map(|s| s.lock()) {
        if let Some(session) = guard.as_mut() {
            session.push(TraceEvent {
                ts_us,
                dur_us,
                cat,
                name: name.to_string(),
                pid,
                tid,
                args: args
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                    .collect(),
            });
        }
    }
}
