//! Chrome/Catapult trace event emission — the interop format of the
//! profiling ecosystem.
//!
//! The emitter produces the Catapult "complete event" JSON
//! (`{"traceEvents": [{"ph": "X", "ts", "dur", "cat", "name", "pid",
//! "tid", "args"}, ...]}`) that
//!
//! * `chrome://tracing`, Perfetto and `speedscope` load directly, and
//! * Proofline's `attribute_from_profiler_trace` consumes offline
//!   (`--from-trace` / `--profile-gap`) for the 4-bucket latency
//!   attribution (host launch/sync bubble, unfused spill, kernel
//!   microefficiency, canonical floor).
//!
//! The category strings are chosen to match `torch.profiler` Chrome
//! traces so downstream tooling needs no special casing:
//!
//! | category | meaning | who emits it |
//! |---|---|---|
//! | `cpu_op` | host-side pipeline work (scheduler, sampler, tokenizer) | [`crate::span`] |
//! | `user_annotation` | step markers (`ProfilerStep#n`) and phase annotations | [`crate::span`], [`crate::step_marker`] |
//! | `kernel` | one GPU kernel (or kernel group) execution | [`crate::record_kernel`] (live CUDA/`hipEvent` timing or the modeled roofline lane) |
//! | `gpu_memcpy` / `gpu_memset` | device copies / fills | [`crate::record_kernel`] |
//!
//! Timestamps are microseconds since the profiler start (monotonic
//! `Instant`); events are dumped sorted by `(ts, seq)` so a trace is
//! byte-stable for a deterministic run (the CI lane diffs it).

use std::sync::Mutex;
use std::time::Instant;

/// Trace event category. The strings are the `torch.profiler` Chrome
/// trace categories, kept as an enum so misspellings cannot silently
/// break downstream attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    /// Host-side pipeline work (the `cpu_op` bucket).
    CpuOp,
    /// Step markers and phase annotations (`ProfilerStep#n` is what
    /// Proofline's trace attribution keys its per-step normalization on).
    UserAnnotation,
    /// A GPU kernel (or fused kernel-group) execution.
    Kernel,
    /// A host↔device or device↔device copy.
    GpuMemcpy,
    /// A device buffer fill.
    GpuMemset,
}

impl Category {
    /// The Chrome trace category string.
    pub fn as_str(self) -> &'static str {
        match self {
            Category::CpuOp => "cpu_op",
            Category::UserAnnotation => "user_annotation",
            Category::Kernel => "kernel",
            Category::GpuMemcpy => "gpu_memcpy",
            Category::GpuMemset => "gpu_memset",
        }
    }
}

/// One complete (`ph: "X"`) trace event.
#[derive(Clone, Debug)]
pub struct TraceEvent {
    /// Start offset from profiler start, microseconds.
    pub ts_us: f64,
    /// Duration, microseconds.
    pub dur_us: f64,
    /// Event category.
    pub cat: Category,
    /// Event name.
    pub name: String,
    /// Process id (0 unless the emitter is told otherwise).
    pub pid: u32,
    /// Thread id (0 unless the emitter is told otherwise).
    pub tid: u32,
    /// Free-form string args (`"args": {...}` in the JSON).
    pub args: Vec<(String, String)>,
}

impl TraceEvent {
    /// Serializes one event as a Catapult JSON object body (no braces
    /// added here; [`write_trace_json`] composes).
    fn write_json(&self, out: &mut String) {
        out.push_str("{\"ph\":\"X\",\"cat\":\"");
        out.push_str(self.cat.as_str());
        out.push_str("\",\"name\":\"");
        push_escaped(out, &self.name);
        out.push_str("\",\"pid\":");
        out.push_str(&self.pid.to_string());
        out.push_str(",\"tid\":");
        out.push_str(&self.tid.to_string());
        out.push_str(",\"ts\":");
        push_f64(out, self.ts_us);
        out.push_str(",\"dur\":");
        push_f64(out, self.dur_us);
        if !self.args.is_empty() {
            out.push_str(",\"args\":{");
            for (i, (k, v)) in self.args.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                push_escaped(out, k);
                out.push_str("\":\"");
                push_escaped(out, v);
                out.push('"');
            }
            out.push('}');
        }
        out.push('}');
    }
}

fn push_escaped(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

fn push_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        // Rust's shortest round-trip formatting: the parsed value equals
        // the emitted one exactly, so trace interval algebra (union,
        // intersection, touching markers) is exact across a JSON
        // round-trip, and a deterministic modeled lane stays
        // byte-identical.
        out.push_str(&format!("{v:?}"));
    } else {
        out.push_str("null");
    }
}

/// The collected events of one profiling session.
#[derive(Debug, Default)]
pub struct TraceReport {
    /// All events, already appended in completion order.
    pub events: Vec<TraceEvent>,
    /// Wall-clock time from profiler start to [`Profiler::finish`], µs.
    pub wall_us: f64,
}

/// Serializes a full Catapult trace document (`traceEvents` + the
/// process/thread-name metadata events and the ns display unit).
pub fn write_trace_json(report: &TraceReport) -> String {
    let mut events: Vec<&TraceEvent> = report.events.iter().collect();
    events.sort_by(|a, b| {
        a.ts_us
            .partial_cmp(&b.ts_us)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = String::from("{\"displayTimeUnit\":\"ns\",\"traceEvents\":[");
    // ph:"M" metadata: thread names, so viewers show something readable.
    let mut seen_threads: Vec<(u32, u32)> = Vec::new();
    for ev in &events {
        if !seen_threads.contains(&(ev.pid, ev.tid)) {
            seen_threads.push((ev.pid, ev.tid));
            if !out.ends_with('[') {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":{},\"tid\":{},\"args\":{{\"name\":\"deepinfer:{}\"}}}}",
                ev.pid, ev.tid, ev.tid
            ));
        }
    }
    for ev in events {
        out.push(',');
        ev.write_json(&mut out);
    }
    out.push_str("]}\n");
    out
}

/// The mutable session state behind the global profiler.
#[derive(Debug, Default)]
pub(crate) struct Session {
    start: Option<Instant>,
    events: Vec<TraceEvent>,
    steps: u64,
}

impl Session {
    pub(crate) fn open() -> Session {
        Session {
            start: Some(Instant::now()),
            events: Vec::new(),
            steps: 0,
        }
    }

    pub(crate) fn now_us(&self) -> f64 {
        self.start
            .map(|s| s.elapsed().as_secs_f64() * 1e6)
            .unwrap_or(0.0)
    }

    pub(crate) fn push(&mut self, ev: TraceEvent) {
        self.events.push(ev);
    }

    pub(crate) fn next_step(&mut self) -> u64 {
        self.steps += 1;
        self.steps
    }

    pub(crate) fn thread_ids() -> (u32, u32) {
        // pid 0 = the engine process; tid = the live thread's handle bits
        // (stable within one run; `std::thread::current()` is const on
        // stable Rust).
        let tid = format!("{:?}", std::thread::current().id());
        let mut h: u32 = 2166136261;
        for b in tid.bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
        (0, h % 9973)
    }

    pub(crate) fn finish(mut self) -> TraceReport {
        let wall_us = self.now_us();
        self.events.shrink_to_fit();
        TraceReport {
            events: self.events,
            wall_us,
        }
    }
}

/// A complete-event span under construction (the RAII
/// [`crate::span`] holds one).
#[derive(Debug)]
pub(crate) struct OpenSpan {
    /// Wall-clock anchor at span open (duration = `start.elapsed()` at
    /// drop; the session-offset start is recorded separately).
    pub start: Instant,
    /// Start offset from profiler start, microseconds.
    pub start_us: f64,
    pub cat: Category,
    pub name: String,
    pub pid: u32,
    pub tid: u32,
    pub args: Vec<(String, String)>,
}

impl OpenSpan {
    pub(crate) fn close(self, session: &mut Session, dur_us: f64) {
        session.push(TraceEvent {
            ts_us: self.start_us,
            dur_us,
            cat: self.cat,
            name: self.name,
            pid: self.pid,
            tid: self.tid,
            args: self.args,
        });
    }
}

/// Mutex-protected session slot; `None` = profiling disabled (the
/// hot-path cost is then one `Mutex::lock` per span *open* only when
/// enabled — see [`crate::span`] for the cheap disabled check).
pub(crate) type SharedSession = Mutex<Option<Session>>;
