//! GPU-side profiling spans — event-pair kernel timing around the
//! engine's device phases.
//!
//! The pattern: when the Chrome-trace profiler
//! ([`deepinfer_prof`]) is live, record a driver [`Event`] on the compute
//! stream when the phase opens ([`gpu_span`]), let the phase's kernel
//! launches be enqueued, then record the closing event
//! ([`GpuSpan::close`]), synchronize and resolve the elapsed GPU time —
//! emitted as a `kernel` trace event (`src: "event"`). When the profiler
//! is off, the span is one atomic load and no events are ever created.
//!
//! (This module is private plumbing; `DeviceModel` calls [`gpu_span`] at
//! its phase entry points.)

use deepinfer_core::Result;
use deepinfer_gpu::{Device, Event, Stream};

/// One GPU-phase timing span, created by [`gpu_span`] and closed exactly
/// once by [`GpuSpan::close`].
pub(crate) struct GpuSpan {
    name: String,
    start: Option<Event>,
    args: Vec<(String, String)>,
}

/// Opens a GPU phase span named `name`, recording the opening event on
/// `stream` (a placeholder when the Chrome-trace profiler is off).
///
/// # Errors
/// Driver errors from event creation / recording (only possible when
/// profiling is live).
pub(crate) fn gpu_span(dev: &Device, stream: &Stream, name: &str) -> Result<GpuSpan> {
    if !deepinfer_prof::enabled() {
        return Ok(GpuSpan {
            name: name.to_string(),
            start: None,
            args: Vec::new(),
        });
    }
    let start = dev.event()?;
    start.record(stream)?;
    Ok(GpuSpan {
        name: name.to_string(),
        start: Some(start),
        args: Vec::new(),
    })
}

impl GpuSpan {
    /// Attaches an arg pair (emitted into the trace event).
    pub fn arg(&mut self, k: &str, v: String) {
        self.args.push((k.to_string(), v));
    }

    /// Records the closing event, synchronizes it and emits the measured
    /// GPU time as a `kernel` trace event. A no-op on a placeholder span.
    ///
    /// # Errors
    /// Driver errors (event recording / synchronization / elapsed-time
    /// resolution).
    pub fn close(self, dev: &Device, stream: &Stream) -> Result<()> {
        if let Some(start) = self.start {
            let end = dev.event()?;
            end.record(stream)?;
            end.synchronize()?;
            let dur_us = end.elapsed_us_since(&start)?;
            let args: Vec<(&str, &str)> = std::iter::once(("src", "event"))
                .chain(self.args.iter().map(|(k, v)| (k.as_str(), v.as_str())))
                .collect();
            deepinfer_prof::record_kernel(&self.name, dur_us, &args);
        }
        Ok(())
    }
}
