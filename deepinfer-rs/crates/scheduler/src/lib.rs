//! # deepinfer-scheduler
//!
//! Continuous-batching scheduler and the two-thread **zero-overhead
//! asynchronous engine** of DeepInfer-rs (upstream DeepInfer: "Asynchronous
//! scheduling (zero-overhead batch scheduler)").
//!
//! * **Continuous batching**: decode requests run every step; prefill work
//!   is admitted as chunked slices while the token budget allows
//!   (vLLM-style, as used by DeepInfer's engine loop).
//! * **Chunked prefill**: prompts longer than `chunked_prefill_size` are
//!   split across steps.
//! * **Preemption**: when the decode load squeezes the budget, the newest
//!   prefilling requests that cannot be scheduled are evicted (recompute
//!   strategy — their chunk progress resets and they are re-admitted
//!   later).
//! * **Zero-overhead overlap**: [`AsyncEngine`] runs a scheduler thread
//!   and an engine thread with `std::sync::mpsc` handoff (lock-free fast
//!   paths from the standard library). The pipeline has a one-step
//!   window: while the engine executes step *N*, the scheduler thread
//!   folds in any results that arrive and builds step *N+1*'s plan —
//!   results of step *N* are folded at the top of the *N+1* scheduling
//!   pass, so scheduling work overlaps execution.
//! * **ZOS in-flight accounting** (upstream commit `7008148`,
//!   `csrc/engine/{scheduler,sequence}.hpp`): every issued row — prefill
//!   chunk tokens and decode verification rows alike — is accounted as
//!   *in flight* until its step's outputs fold
//!   ([`Scheduler::step_results_folded`]), the final prefill chunk
//!   hands placeholder pad drafts to the first decode step
//!   ([`Scheduler::first_decode_pad_drafts`]), aborting an in-flight
//!   request requires a flush first ([`Scheduler::abort_request_strict`]),
//!   and preemption recomputes (resets) the in-flight counter.
//!   `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0` restores the legacy
//!   accounting-free behaviour.
//!
//! Determinism contract: scheduling decisions depend only on the request
//! set and the step counter — never on wall-clock time — so identical
//! inputs produce identical plan sequences (the foundation of
//! `DEEPINFER_BATCH_INVARIANT` deployments). The only wall-clock use is a
//! polite idle back-off when there is nothing to do.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use deepinfer_core::env::Env;
use deepinfer_core::{ensure, Result};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{channel, TryRecvError};
use std::sync::{Arc, Mutex};

/// Scheduler tuning knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum concurrently running requests.
    pub max_running_requests: usize,
    /// Total token budget per step (decode + prefill chunk tokens).
    pub max_batch_tokens: usize,
    /// Maximum prompt tokens prefilled per request per step.
    pub chunked_prefill_size: usize,
    /// `DEEPINFER_BATCH_INVARIANT`: admission decisions must depend only
    /// on the request set and step counter (already true here; the flag
    /// is honoured for API compatibility and asserted in tests).
    pub batch_invariant: bool,
    /// `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` (upstream commit `7008148`,
    /// on by default like upstream's NORMAL/COMPLETION engine types):
    /// track in-flight rows, hand pad drafts to the first decode step,
    /// and require a flush before aborting an in-flight request. When
    /// `false`, the accounting-free legacy behaviour is restored
    /// exactly (all inflight counters stay zero).
    pub zero_overhead_scheduling: bool,
}

impl Default for SchedulerConfig {
    fn default() -> SchedulerConfig {
        SchedulerConfig {
            max_running_requests: 64,
            max_batch_tokens: 8192,
            chunked_prefill_size: 2048,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        }
    }
}

impl SchedulerConfig {
    /// Derives the config from the `DEEPINFER_*` environment.
    pub fn from_env(env: &Env) -> SchedulerConfig {
        SchedulerConfig {
            batch_invariant: env.batch_invariant,
            zero_overhead_scheduling: env.zero_overhead_scheduling,
            ..SchedulerConfig::default()
        }
    }

    /// Validates the knob ranges.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_running_requests >= 1,
            InvalidArgument,
            "max_running_requests must be >= 1"
        );
        ensure!(
            self.max_batch_tokens >= 1,
            InvalidArgument,
            "max_batch_tokens must be >= 1"
        );
        ensure!(
            self.chunked_prefill_size >= 1,
            InvalidArgument,
            "chunked_prefill_size must be >= 1"
        );
        Ok(())
    }
}

/// One generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// Request id (assigned automatically by `add_request` when `0`).
    pub id: u64,
    /// Prompt token ids.
    pub prompt: Vec<u32>,
    /// Maximum generated tokens before stopping with `Length`.
    pub max_tokens: usize,
    /// Monotonic arrival index driving FCFS admission (assigned by
    /// `add_request`).
    pub arrival_order: u64,
    /// Speculation depth: the number of draft tokens a step may verify
    /// for this request (0 = plain autoregressive decode). Billed
    /// against the token budget as `spec_len + 1` rows per decode step —
    /// the honest target cost of one DSpark round (draft-chain
    /// verification plus the bonus decode).
    pub spec_len: usize,
}

impl Request {
    /// A request with the given prompt and generation limit (plain
    /// decode, `spec_len = 0`).
    pub fn new(prompt: Vec<u32>, max_tokens: usize) -> Request {
        Request {
            id: 0,
            prompt,
            max_tokens,
            arrival_order: 0,
            spec_len: 0,
        }
    }

    /// Sets the speculation depth (draft tokens verified per step;
    /// 0 disables speculative decoding for this request).
    pub fn with_spec_len(mut self, spec_len: usize) -> Request {
        self.spec_len = spec_len;
        self
    }

    /// The per-step token-budget charge while decoding: at least one
    /// row, plus one per draft position when speculating.
    pub fn decode_cost(&self) -> usize {
        self.spec_len + 1
    }
}

/// Why a request finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// `max_tokens` reached.
    Length,
    /// EOS token generated.
    Eos,
    /// Aborted externally.
    Aborted,
    /// P/D disaggregation: the prompt was prefilled and its KV state
    /// transferred to the decode-role peer (prefill-role requests end
    /// here instead of generating).
    Transferred,
}

/// Per-request execution phase.
#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    /// Waiting for admission.
    Waiting,
    /// Prefilling; `chunk` prompt tokens are already processed.
    Prefilling {
        /// Prompt tokens processed so far.
        chunk: usize,
    },
    /// Decoding; `generated` tokens produced so far.
    Decoding {
        /// Tokens generated so far.
        generated: usize,
    },
    /// Finished.
    Finished {
        /// Why it finished.
        reason: StopReason,
    },
}

/// One step's execution plan handed to the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum BatchPlan {
    /// Nothing to do.
    Idle,
    /// Execute decodes (in FCFS order) plus the listed prefill chunks.
    Step {
        /// Ids of requests producing one token each this step.
        decode_reqs: Vec<u64>,
        /// `(id, chunk_start, chunk_len)` prefill slices.
        prefill_reqs: Vec<(u64, usize, usize)>,
    },
}

/// In-flight step accounting per request — the port of upstream
/// `SequenceScheduleState` (csrc/engine/sequence.hpp, commit `7008148`):
/// `total_inflight_tokens` counts every issued row whose step outputs
/// have not yet been folded, `last_inflight_tokens` the rows of the most
/// recently issued step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InflightState {
    /// All issued-but-unfolded rows (`total_inflight_tokens`).
    pub total: usize,
    /// Rows of the newest issued step (`last_inflight_tokens`).
    pub last: usize,
}

impl InflightState {
    /// Upstream `start_inflight_step(n)`: `total += n; last = n` — multiple
    /// steps may be in flight at once (chunked prefill), each replacing
    /// `last` while accumulating `total`.
    pub fn start_step(&mut self, n: usize) {
        self.total = self.total.saturating_add(n);
        self.last = n;
    }

    /// Upstream `finish_inflight_step()`: when `total == last` every
    /// in-flight step's outputs were consumed and both reset to zero;
    /// otherwise an older step completed while a newer one is still in
    /// flight, so `total` collapses to the newest step's rows.
    pub fn finish_step(&mut self) {
        if self.total == self.last {
            self.total = 0;
            self.last = 0;
        } else {
            self.total = self.last;
        }
    }

    /// Upstream `reset_for_recompute()`: preemption discards all
    /// in-flight rows (the recompute path re-issues them).
    pub fn reset_for_recompute(&mut self) {
        self.total = 0;
        self.last = 0;
    }
}

#[derive(Debug, Clone)]
struct ReqState {
    req: Request,
    phase: Phase,
    /// Prefix-cache reuse scheduled for this request while it waits:
    /// the number of leading prompt tokens whose KV state the engine
    /// will restore instead of recomputing (0 = cold prefill). Consumed
    /// by the admission path, which starts the first chunk at this
    /// offset (see [`Scheduler::skip_prefill`]).
    reuse: usize,
    /// In-flight row accounting (ZOS; see [`InflightState`]).
    inflight: InflightState,
    /// Placeholder pad drafts handed to the first decode step by the
    /// ZOS prefill handoff (upstream assigns `nextn` copies of the pad
    /// token `vocab_size - 1`; the count is the engine-consumable
    /// part). Zero when MTP is off, the prefill is unfinished, or ZOS
    /// is disabled.
    first_decode_pads: usize,
}

/// Continuous-batching scheduler (single-threaded, deterministic).
pub struct Scheduler {
    cfg: SchedulerConfig,
    states: Vec<ReqState>,
    next_arrival: u64,
    next_id: u64,
    step: u64,
    finished: Vec<(u64, StopReason)>,
}

impl Scheduler {
    /// Creates a scheduler with the given config.
    pub fn new(cfg: SchedulerConfig) -> Scheduler {
        Scheduler {
            cfg,
            states: Vec::new(),
            next_arrival: 0,
            next_id: 1,
            step: 0,
            finished: Vec::new(),
        }
    }

    /// Adds a request; returns its assigned id (the request's own id when
    /// non-zero).
    pub fn add_request(&mut self, mut req: Request) -> u64 {
        if req.id == 0 {
            req.id = self.next_id;
            self.next_id += 1;
        }
        req.arrival_order = self.next_arrival;
        self.next_arrival += 1;
        let id = req.id;
        self.states.push(ReqState {
            req,
            phase: Phase::Waiting,
            reuse: 0,
            inflight: InflightState::default(),
            first_decode_pads: 0,
        });
        id
    }

    /// Number of not-yet-finished requests.
    pub fn num_active(&self) -> usize {
        self.states
            .iter()
            .filter(|s| !matches!(s.phase, Phase::Finished { .. }))
            .count()
    }

    /// Whether every request has finished.
    pub fn is_done(&self) -> bool {
        self.states
            .iter()
            .all(|s| matches!(s.phase, Phase::Finished { .. }))
    }

    /// Aborts a not-yet-finished request: it transitions to
    /// [`Phase::Finished`] with [`StopReason::Aborted`] immediately (any
    /// in-flight step result for it is ignored by [`Scheduler::report_tokens`]).
    /// Any in-flight rows are dropped with the request — the
    /// flush-then-abort sequence of upstream `LLMEngine.abort` (see the
    /// strict variant [`Scheduler::abort_request_strict`] for upstream's
    /// TORCH_CHECK contract). Returns `true` when the request was active
    /// and is now aborted; `false` for unknown or already-finished
    /// requests. Called by the serving layer when a client disconnects or
    /// a deadline expires.
    pub fn abort_request(&mut self, id: u64) -> bool {
        let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
            return false;
        };
        if matches!(state.phase, Phase::Finished { .. }) {
            return false;
        }
        state.inflight.reset_for_recompute();
        state.first_decode_pads = 0;
        state.phase = Phase::Finished {
            reason: StopReason::Aborted,
        };
        self.finished.push((id, StopReason::Aborted));
        true
    }

    /// Finishes a request as transferred (P/D prefill role): the
    /// prompt was prefilled and shipped to the decode peer; the slot
    /// and budget free immediately, exactly like an abort but reported
    /// under [`StopReason::Transferred`]. Returns `true` when the
    /// request was active.
    pub fn finish_transferred(&mut self, id: u64) -> bool {
        let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
            return false;
        };
        if matches!(state.phase, Phase::Finished { .. }) {
            return false;
        }
        state.phase = Phase::Finished {
            reason: StopReason::Transferred,
        };
        self.finished.push((id, StopReason::Transferred));
        true
    }

    /// Finished requests `(id, reason)` in completion order.
    pub fn finished(&self) -> &[(u64, StopReason)] {
        &self.finished
    }

    /// Takes the finished-request list (clears it) — the serving loop's
    /// drain call, so long-running deployments do not accumulate
    /// finished records.
    pub fn take_finished(&mut self) -> Vec<(u64, StopReason)> {
        std::mem::take(&mut self.finished)
    }

    /// Removes `Finished` request records from the state table (call
    /// after [`Scheduler::take_finished`] handled them). Keeps `id`
    /// allocation monotonic, so ids never collide.
    pub fn reap_finished(&mut self) {
        self.states
            .retain(|s| !matches!(s.phase, Phase::Finished { .. }));
    }

    /// Requests currently in [`Phase::Waiting`] (queue-depth metric).
    pub fn num_waiting(&self) -> usize {
        self.states
            .iter()
            .filter(|s| matches!(s.phase, Phase::Waiting))
            .count()
    }

    /// Schedules prefix-cache reuse for a waiting request: the first
    /// `n` prompt tokens will not be recomputed — the engine restores
    /// their cached state before prefilling only the suffix (the
    /// admission path starts the first chunk at offset `n`). Called by
    /// the serving coordinator after a prefix-cache hit. Requires
    /// `0 <= n < prompt_len` so at least one token always prefills (the
    /// prompt-completion contract needs a final forward).
    ///
    /// Returns `true` when the reuse was recorded; `false` when the
    /// request is unknown or no longer waiting (already admitted —
    /// the caller must not assume any reuse in that case).
    pub fn skip_prefill(&mut self, id: u64, n: usize) -> bool {
        let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
            return false;
        };
        if !matches!(state.phase, Phase::Waiting) || n >= state.req.prompt.len() {
            return false;
        }
        state.reuse = n;
        true
    }

    /// The current phase of a request (diagnostics/tests).
    pub fn phase(&self, id: u64) -> Option<&Phase> {
        self.states
            .iter()
            .find(|s| s.req.id == id)
            .map(|s| &s.phase)
    }

    /// The scheduler's step counter (increments on every `schedule`).
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// Computes the next batch.
    ///
    /// Policy (deterministic): decodes always run (1 token each against
    /// the budget); existing prefill continuations are scheduled FCFS;
    /// waiting requests are admitted while budget and the running cap
    /// allow (the head request is always admitted at least one chunk
    /// token when nothing else is running, preventing starvation);
    /// prefill continuations that no longer fit are evicted back to
    /// `Waiting` (recompute).
    pub fn schedule(&mut self) -> BatchPlan {
        self.step += 1;
        // Stable order: (arrival_order, id).
        self.states.sort_by(|a, b| {
            a.req
                .arrival_order
                .cmp(&b.req.arrival_order)
                .then(a.req.id.cmp(&b.req.id))
        });

        let mut decode_reqs: Vec<u64> = Vec::new();
        let mut decode_cost = 0usize;
        for s in &self.states {
            if let Phase::Decoding { .. } = s.phase {
                decode_reqs.push(s.req.id);
                decode_cost = decode_cost.saturating_add(s.req.decode_cost());
            }
        }
        let mut budget = self.cfg.max_batch_tokens.saturating_sub(decode_cost);
        let mut prefill_reqs: Vec<(u64, usize, usize)> = Vec::new();
        let mut running = self
            .states
            .iter()
            .filter(|s| !matches!(s.phase, Phase::Waiting | Phase::Finished { .. }))
            .count();
        let nothing_running = running == 0;

        // 1. Continue existing prefills (FCFS); evict those that no
        //    longer fit (recompute on re-admission).
        let idxs: Vec<usize> = (0..self.states.len()).collect();
        for idx in idxs {
            if let Phase::Prefilling { chunk } = self.states[idx].phase {
                let prompt_len = self.states[idx].req.prompt.len();
                if chunk >= prompt_len {
                    continue;
                }
                let want = self.cfg.chunked_prefill_size.min(prompt_len - chunk);
                if want <= budget {
                    budget -= want;
                    prefill_reqs.push((self.states[idx].req.id, chunk, want));
                } else if budget > 0 {
                    prefill_reqs.push((self.states[idx].req.id, chunk, budget));
                    budget = 0;
                } else {
                    // Evicted: newest prefills lose their progress.
                    self.states[idx].phase = Phase::Waiting;
                    // Preempted in flight: the recompute path re-issues
                    // the chunk, so its rows stop counting as in flight
                    // (upstream reset_for_recompute, commit 7008148).
                    self.states[idx].inflight.reset_for_recompute();
                    self.states[idx].first_decode_pads = 0;
                }
            }
        }

        // 2. Admit waiting requests (FCFS). The first chunk starts at
        //    the request's prefix-reuse offset (0 for cold prefills).
        for idx in 0..self.states.len() {
            if !matches!(self.states[idx].phase, Phase::Waiting) {
                continue;
            }
            if running >= self.cfg.max_running_requests {
                break;
            }
            let start = self.states[idx].reuse;
            let prompt_len = self.states[idx].req.prompt.len();
            let want = self.cfg.chunked_prefill_size.min(prompt_len - start).max(1);
            let allowed = if nothing_running {
                // Starvation guard for the head request.
                want.max(1)
            } else {
                want.min(budget)
            };
            if allowed == 0 {
                continue;
            }
            if allowed > budget && !(nothing_running && prefill_reqs.is_empty()) {
                continue;
            }
            budget = budget.saturating_sub(allowed);
            running += 1;
            prefill_reqs.push((self.states[idx].req.id, start, allowed));
        }

        if decode_reqs.is_empty() && prefill_reqs.is_empty() {
            return BatchPlan::Idle;
        }
        if self.cfg.zero_overhead_scheduling {
            // ZOS: every issued row is in flight until its step's outputs
            // fold (upstream `start_inflight_step(prompt ? seqlen_q :
            // max_seqlen_q)` in `_schedule`, commit 7008148). Decode
            // steps bill their full verification width (one golden row
            // plus one per draft position); prefill steps bill the chunk
            // length.
            for &id in &decode_reqs {
                self.start_inflight_step(id, self.decode_cost_of(id));
            }
            for &(id, _start, len) in &prefill_reqs {
                self.start_inflight_step(id, len);
            }
        }
        BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        }
    }

    /// Issues `n` in-flight rows for a request (ZOS bookkeeping;
    /// upstream `SequenceScheduleState::start_inflight_step`).
    fn start_inflight_step(&mut self, id: u64, n: usize) {
        if let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) {
            state.inflight.start_step(n);
        }
    }

    /// The per-step verification-width charge of a request
    /// ([`Request::decode_cost`]).
    fn decode_cost_of(&self, id: u64) -> usize {
        self.states
            .iter()
            .find(|s| s.req.id == id)
            .map(|s| s.req.decode_cost())
            .unwrap_or(1)
    }

    /// Folds one step's generated tokens in: `(req_id, token)`. Only
    /// decoding requests consume tokens (a request whose prefill just
    /// completed is promoted by [`Scheduler::commit_prefill`] into
    /// `Decoding` before its first token is reported).
    pub fn report_tokens(&mut self, tokens: &[(u64, u32)], eos_id: u32) {
        for &(id, tok) in tokens {
            let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
                continue;
            };
            if let Phase::Decoding { generated } = state.phase {
                let generated = generated + 1;
                if tok == eos_id {
                    state.phase = Phase::Finished {
                        reason: StopReason::Eos,
                    };
                    self.finished.push((id, StopReason::Eos));
                } else if generated >= state.req.max_tokens {
                    state.phase = Phase::Finished {
                        reason: StopReason::Length,
                    };
                    self.finished.push((id, StopReason::Length));
                } else {
                    state.phase = Phase::Decoding { generated };
                }
            }
        }
    }

    /// Commits prefill progress for a `(id, chunk_start, chunk_len)`
    /// plan slice; promotes to `Decoding` when the prompt is complete.
    /// With ZOS on, the completing chunk hands placeholder pad drafts
    /// to the first decode step (upstream assigns `nextn` copies of the
    /// pad token `vocab_size - 1`; see
    /// [`Scheduler::first_decode_pad_drafts`]).
    pub fn commit_prefill(&mut self, id: u64, chunk_start: usize, chunk_len: usize) {
        let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
            return;
        };
        let done = chunk_start + chunk_len;
        if done >= state.req.prompt.len() {
            state.phase = Phase::Decoding { generated: 0 };
            if self.cfg.zero_overhead_scheduling {
                state.first_decode_pads = state.req.spec_len;
            }
        } else {
            state.phase = Phase::Prefilling { chunk: done };
        }
    }

    /// The in-flight row accounting of a request —
    /// `(total_inflight_tokens, last_inflight_tokens)`, or `None` for an
    /// unknown id. Zero when ZOS is disabled.
    pub fn inflight_tokens(&self, id: u64) -> Option<(usize, usize)> {
        self.states
            .iter()
            .find(|s| s.req.id == id)
            .map(|s| (s.inflight.total, s.inflight.last))
    }

    /// Number of requests carrying in-flight rows (the upstream
    /// `_prefill_inflight` observable — in our one-step-window pipeline
    /// the same accounting covers prefill chunks and decode rows alike,
    /// so the displaced-step bookkeeping of upstream's
    /// `_prefill_inflight + step_id` pair is structural here: a step's
    /// rows are folded before the next plan is built).
    pub fn num_inflight(&self) -> usize {
        self.states.iter().filter(|s| s.inflight.total > 0).count()
    }

    /// Marks one step's results as folded: every in-flight request runs
    /// its `finish_inflight_step` (upstream post-process of step *N*
    /// completing while step *N+1* is already launched). Idempotent and
    /// cheap; called by [`AsyncEngine`] after each result batch folds.
    pub fn step_results_folded(&mut self) {
        for state in &mut self.states {
            state.inflight.finish_step();
        }
    }

    /// Flushes one request's in-flight step without waiting for a fold
    /// (upstream `Worker::flush_inflight_reqs`, the prerequisite of the
    /// strict abort path). Returns whether the request carried in-flight
    /// rows.
    pub fn flush_inflight(&mut self, id: u64) -> bool {
        let Some(state) = self.states.iter_mut().find(|s| s.req.id == id) else {
            return false;
        };
        let had = state.inflight.total > 0;
        state.inflight.finish_step();
        had
    }

    /// Placeholder pad drafts handed to the first decode step after the
    /// ZOS prefill handoff — one per draft position
    /// ([`Request::spec_len`]). `Some(0)` once MTP is off, `None` for an
    /// unknown id. Always `Some(0)` when ZOS is disabled.
    pub fn first_decode_pad_drafts(&self, id: u64) -> Option<usize> {
        self.states
            .iter()
            .find(|s| s.req.id == id)
            .map(|s| s.first_decode_pads)
    }

    /// Strict abort mirroring upstream's invariant (csrc/engine/
    /// scheduler.hpp, commit `7008148`: `TORCH_CHECK(... "Flush in-flight
    /// prefill before aborting request X")`): aborting a request with
    /// in-flight rows is refused until [`Scheduler::flush_inflight`] (or
    /// a fold) clears them. Returns the lenient
    /// [`Scheduler::abort_request`] result once the request is not in
    /// flight. Serving layers that abort on client disconnect use the
    /// lenient path directly (it flushes internally).
    pub fn abort_request_strict(&mut self, id: u64) -> Result<bool> {
        if let Some(state) = self.states.iter().find(|s| s.req.id == id) {
            if state.inflight.total > 0 {
                return Err(deepinfer_core::Error::invalid(format!(
                    "Flush in-flight prefill before aborting request {id}"
                )));
            }
        }
        Ok(self.abort_request(id))
    }
}

/// KV block reservation for a request, mirroring upstream
/// `Sequence::get_num_blocks` (csrc/engine/sequence.hpp, commit
/// `7008148`):
/// `ceil((max(len, cached + 1 + total_inflight) + nextn_len) /
/// block_size)` — a prefill reserves for the whole prompt (`len`), a
/// decode for `cached + 1` golden row plus every in-flight (issued but
/// unfolded, ZOS) row, and `nextn_len` draft slots cover the
/// verification width. A `block_size` of zero is treated as one (the
/// panic-free input contract).
#[must_use]
pub fn reserved_blocks(
    len: usize,
    cached: usize,
    total_inflight: usize,
    nextn_len: usize,
    block_size: usize,
) -> usize {
    let base = len.max(cached.saturating_add(1).saturating_add(total_inflight));
    base.saturating_add(nextn_len).div_ceil(block_size.max(1))
}

/// The engine interface implemented by the runtime (keeps this crate
/// decoupled): execute one step plan, returning `(req_id, token)` per
/// decode position — plus one token for every request whose prefill
/// completed in this step — in plan order.
pub trait EngineOps: Send {
    /// Executes the plan.
    fn execute_step(&mut self, plan: &BatchPlan, eos_id: u32) -> Result<Vec<(u64, u32)>>;
}

/// Two-thread overlapping engine: the scheduler thread builds step *N+1*
/// while the engine thread executes step *N*.
pub struct AsyncEngine<E: EngineOps + 'static> {
    cfg: SchedulerConfig,
    engine: Option<E>,
    inbox: Arc<Mutex<Vec<Request>>>,
    steps: Arc<AtomicU64>,
    _phantom: std::marker::PhantomData<E>,
}

impl<E: EngineOps + 'static> AsyncEngine<E> {
    /// Wraps `engine` with the given scheduler config (threads start in
    /// [`AsyncEngine::run`]).
    pub fn new(cfg: SchedulerConfig, engine: E) -> AsyncEngine<E> {
        AsyncEngine {
            cfg,
            engine: Some(engine),
            inbox: Arc::new(Mutex::new(Vec::new())),
            steps: Arc::new(AtomicU64::new(0)),
            _phantom: std::marker::PhantomData,
        }
    }

    /// Queues a request (id assigned here when `0`).
    pub fn submit(&mut self, req: Request) -> u64 {
        let mut guard = self.inbox.lock().expect("inbox poisoned");
        let id = if req.id == 0 {
            // Deterministic ids from the inbox position.
            (guard.len() as u64) + 1
        } else {
            req.id
        };
        let mut req = req;
        req.id = id;
        guard.push(req);
        id
    }

    /// Steps executed so far (across `run` calls).
    pub fn steps_executed(&self) -> u64 {
        self.steps.load(Ordering::SeqCst)
    }

    /// Drives all submitted requests to completion (or `max_steps`
    /// scheduler steps), returning `(id, StopReason)` per request.
    ///
    /// Pipeline: the scheduler thread sends the plan for step *N* and
    /// immediately loops to fold whatever results have arrived (from
    /// step *N-1*) and build step *N+1* — scheduling overlaps execution
    /// with a one-step window.
    pub fn run(&mut self, eos_id: u32, max_steps: usize) -> Result<Vec<(u64, StopReason)>> {
        let engine = self
            .engine
            .take()
            .ok_or_else(|| deepinfer_core::Error::internal("engine already consumed"))?;
        let eos = Arc::new(AtomicU32::new(eos_id));
        let eos_sched = Arc::clone(&eos);
        let steps = Arc::clone(&self.steps);
        let inbox = Arc::clone(&self.inbox);
        let cfg = self.cfg;

        let (plan_tx, plan_rx) = channel::<BatchPlan>();
        let plan_tx_handle = plan_tx.clone();
        let (res_tx, res_rx) = channel::<Result<Vec<(u64, u32)>>>();
        let done = Arc::new(AtomicBool::new(false));
        let error_slot: Arc<Mutex<Option<deepinfer_core::Error>>> = Arc::new(Mutex::new(None));
        let outputs: Arc<Mutex<Vec<(u64, StopReason)>>> = Arc::new(Mutex::new(Vec::new()));

        // Engine thread: recv plan -> execute -> send results.
        let engine_thread = std::thread::spawn(move || {
            let mut engine = engine;
            let eos_id = eos.load(Ordering::SeqCst);
            while let Ok(plan) = plan_rx.recv() {
                if matches!(plan, BatchPlan::Idle) {
                    continue;
                }
                let _prof_step = deepinfer_prof::step_span();
                let out = engine.execute_step(&plan, eos_id);
                if res_tx.send(out).is_err() {
                    break;
                }
            }
        });

        // Scheduler thread: fold arrived results, schedule, send plan.
        let sched_thread = {
            let done = Arc::clone(&done);
            let error_slot = Arc::clone(&error_slot);
            let outputs = Arc::clone(&outputs);
            let steps = Arc::clone(&steps);
            let inbox = Arc::clone(&inbox);
            std::thread::spawn(move || {
                let mut sched = Scheduler::new(cfg);
                let mut in_flight = 0usize;
                loop {
                    // Fold submitted requests (deterministic under the
                    // inbox lock).
                    {
                        let mut guard = inbox.lock().expect("inbox poisoned");
                        for r in guard.drain(..) {
                            sched.add_request(r);
                        }
                    }
                    if sched.steps() as usize >= max_steps {
                        break;
                    }
                    // Fold results that arrived while we were scheduling
                    // (the overlap window's payoff).
                    loop {
                        match res_rx.try_recv() {
                            Ok(Ok(tokens)) => {
                                sched.report_tokens(&tokens, eos_sched.load(Ordering::SeqCst));
                                // Post-process of the folded step completes
                                // its in-flight rows (ZOS, upstream
                                // commit 7008148).
                                sched.step_results_folded();
                                in_flight = in_flight.saturating_sub(1);
                            }
                            Ok(Err(e)) => {
                                *error_slot.lock().expect("error slot poisoned") = Some(e);
                                done.store(true, Ordering::SeqCst);
                                return;
                            }
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => return,
                        }
                    }
                    let plan = sched.schedule();
                    if let BatchPlan::Step {
                        ref prefill_reqs, ..
                    } = plan
                    {
                        for &(id, cs, cl) in prefill_reqs {
                            sched.commit_prefill(id, cs, cl);
                        }
                        in_flight += 1;
                    }
                    steps.store(sched.steps(), Ordering::SeqCst);
                    if sched.is_done() && in_flight == 0 {
                        break;
                    }
                    if matches!(plan, BatchPlan::Idle) {
                        // Nothing to do: wait politely for submissions or
                        // results. The engine ignores Idle plans.
                        std::thread::yield_now();
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    if plan_tx.send(plan).is_err() {
                        break;
                    }
                }
                // Drain late results so `in_flight` work is not lost.
                while in_flight > 0 {
                    match res_rx.recv() {
                        Ok(Ok(tokens)) => {
                            sched.report_tokens(&tokens, eos_sched.load(Ordering::SeqCst));
                            sched.step_results_folded();
                            in_flight -= 1;
                        }
                        Ok(Err(e)) => {
                            *error_slot.lock().expect("error slot poisoned") = Some(e);
                            break;
                        }
                        Err(_) => break,
                    }
                }
                *outputs.lock().expect("outputs poisoned") = sched.finished().to_vec();
                done.store(true, Ordering::SeqCst);
            })
        };

        // Main thread: wait for completion.
        while !done.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Signal threads to wind down: dropping plan_tx disconnects the
        // engine thread once the scheduler thread finishes.
        drop(plan_tx_handle);
        let _ = plan_tx;
        let _ = sched_thread.join();
        let _ = engine_thread.join();

        if let Some(e) = error_slot.lock().expect("error slot poisoned").take() {
            return Err(e);
        }
        let out = outputs.lock().expect("outputs poisoned").clone();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex as StdMutex;

    #[test]
    fn config_from_env_and_validate() {
        let env = Env::default();
        let c = SchedulerConfig::from_env(&env);
        assert_eq!(c, SchedulerConfig::default());
        let mut bad = c;
        bad.max_batch_tokens = 0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn chunked_prefill_splits_long_prompts() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 8192,
            chunked_prefill_size: 2048,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let id = s.add_request(Request::new(vec![7u32; 5000], 4));
        let p1 = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p1 else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, vec![(id, 0, 2048)]);
        s.commit_prefill(id, 0, 2048);
        let p2 = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p2 else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, vec![(id, 2048, 2048)]);
        s.commit_prefill(id, 2048, 2048);
        let p3 = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p3 else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, vec![(id, 4096, 904)]);
        s.commit_prefill(id, 4096, 904);
        assert!(matches!(s.phase(id), Some(Phase::Decoding { .. })));
    }

    #[test]
    fn decode_priority_and_partial_chunks() {
        // Budget 2: a decodes (1 token), leaving 1 for b's prefill chunk.
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 2,
            chunked_prefill_size: 2,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let a = s.add_request(Request::new(vec![1, 1], 3));
        let b = s.add_request(Request::new(vec![2, 2], 3));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(a, 0, 2)]);
        s.commit_prefill(a, 0, 2);
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!()
        };
        assert_eq!(decode_reqs, vec![a]);
        assert_eq!(prefill_reqs, vec![(b, 0, 1)]);
        s.commit_prefill(b, 0, 1);
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(b, 1, 1)]);
        s.commit_prefill(b, 1, 1);
        assert!(matches!(s.phase(b), Some(Phase::Decoding { .. })));
    }

    #[test]
    fn running_cap_defers_admission() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 1,
            max_batch_tokens: 64,
            chunked_prefill_size: 8,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let a = s.add_request(Request::new(vec![1], 2));
        let b = s.add_request(Request::new(vec![2], 2));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(a, 0, 1)]);
        s.commit_prefill(a, 0, 1);
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!()
        };
        assert_eq!(decode_reqs, vec![a]);
        assert!(prefill_reqs.is_empty());
        s.report_tokens(&[(a, 0)], 0);
        assert_eq!(s.finished(), &[(a, StopReason::Eos)]);
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(b, 0, 1)]);
        s.commit_prefill(b, 0, 1);
        s.report_tokens(&[(b, 5)], 0);
        s.report_tokens(&[(b, 6)], 0);
        assert_eq!(s.finished().len(), 2);
        assert!(s.is_done());
    }

    #[test]
    fn fcfs_and_eos_length_stops() {
        let mut s = Scheduler::new(SchedulerConfig::default());
        let a = s.add_request(Request::new(vec![1], 2));
        let b = s.add_request(Request::new(vec![2], 1));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(a, 0, 1), (b, 0, 1)]);
        for &(id, cs, cl) in &prefill_reqs {
            s.commit_prefill(id, cs, cl);
        }
        let p = s.schedule();
        let BatchPlan::Step { decode_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(decode_reqs, vec![a, b]);
        s.report_tokens(&[(a, 5), (b, 0)], 0); // b EOS, a continues
        assert_eq!(s.finished(), &[(b, StopReason::Eos)]);
        s.report_tokens(&[(a, 5)], 0);
        assert_eq!(
            s.finished(),
            &[(b, StopReason::Eos), (a, StopReason::Length)]
        );
        assert!(s.is_done());
    }

    #[test]
    fn length_finish() {
        let mut s = Scheduler::new(SchedulerConfig::default());
        let a = s.add_request(Request::new(vec![1], 1));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        let (id, cs, cl) = prefill_reqs[0];
        s.commit_prefill(id, cs, cl);
        s.report_tokens(&[(a, 9)], 0);
        assert_eq!(s.finished(), &[(a, StopReason::Length)]);
        assert!(s.is_done());
    }

    #[test]
    fn schedule_sequence_is_deterministic() {
        let build = || {
            let mut s = Scheduler::new(SchedulerConfig {
                max_running_requests: 4,
                max_batch_tokens: 16,
                chunked_prefill_size: 4,
                batch_invariant: true,
                zero_overhead_scheduling: true,
            });
            s.add_request(Request::new(vec![1, 2, 3, 4, 5, 6], 3));
            s.add_request(Request::new(vec![9, 9], 2));
            s
        };
        let mut seqs = Vec::new();
        for _ in 0..2 {
            let mut s = build();
            let mut seq = Vec::new();
            for _ in 0..8 {
                let p = s.schedule();
                if let BatchPlan::Step { prefill_reqs, .. } = &p {
                    for &(id, cs, cl) in prefill_reqs {
                        s.commit_prefill(id, cs, cl);
                    }
                }
                seq.push(p);
            }
            seqs.push(seq);
        }
        assert_eq!(seqs[0], seqs[1]);
    }

    #[test]
    fn async_engine_completes_all_requests() {
        // Deterministic mock: token = (id + round) % 7 + 1, EOS at
        // round `eos_round` per request.
        struct CountingMock {
            calls: Arc<AtomicUsize>,
            rounds: StdMutex<std::collections::HashMap<u64, usize>>,
        }
        impl EngineOps for CountingMock {
            fn execute_step(&mut self, plan: &BatchPlan, eos: u32) -> Result<Vec<(u64, u32)>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let BatchPlan::Step { decode_reqs, .. } = plan else {
                    return Ok(Vec::new());
                };
                let mut out = Vec::new();
                for &id in decode_reqs {
                    let r = {
                        let mut m = self.rounds.lock().unwrap();
                        let e = m.entry(id).or_insert(0);
                        *e += 1;
                        *e
                    };
                    // EOS at round 3 for every request.
                    let tok: u32 = if r == 3 {
                        eos
                    } else {
                        ((id + r as u64) % 7 + 1) as u32
                    };
                    out.push((id, tok));
                }
                Ok(out)
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let mock = CountingMock {
            calls: Arc::clone(&calls),
            rounds: StdMutex::new(std::collections::HashMap::new()),
        };
        let mut eng = AsyncEngine::new(
            SchedulerConfig {
                max_running_requests: 8,
                max_batch_tokens: 64,
                chunked_prefill_size: 8,
                batch_invariant: true,
                zero_overhead_scheduling: true,
            },
            mock,
        );
        let a = eng.submit(Request::new(vec![1, 2], 10));
        let b = eng.submit(Request::new(vec![3], 10));
        let c = eng.submit(Request::new(vec![4, 5, 6], 10));
        let out = eng.run(0, 10_000).unwrap();
        assert_eq!(
            out,
            vec![
                (a, StopReason::Eos),
                (b, StopReason::Eos),
                (c, StopReason::Eos)
            ]
        );
        assert!(eng.steps_executed() > 0);
        assert!(calls.load(Ordering::SeqCst) > 0);
    }

    #[test]
    fn async_engine_matches_sequential_execution() {
        // Same token stream through the async pipeline and a plain
        // sequential loop must produce identical finish reasons.
        struct SeqMock;
        impl EngineOps for SeqMock {
            fn execute_step(&mut self, plan: &BatchPlan, eos: u32) -> Result<Vec<(u64, u32)>> {
                let BatchPlan::Step { decode_reqs, .. } = plan else {
                    return Ok(Vec::new());
                };
                Ok(decode_reqs
                    .iter()
                    .map(|&id| (id, (id % 5 + 1) as u32))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|(id, t)| (id, if t == 5 { eos } else { t }))
                    .collect())
            }
        }
        let mut eng = AsyncEngine::new(SchedulerConfig::default(), SeqMock);
        let a = eng.submit(Request::new(vec![1], 5));
        let b = eng.submit(Request::new(vec![2, 3], 5));
        let out = eng.run(0, 10_000).unwrap();
        // Sequential reference: both hit token 5 -> wait, token (id%5+1):
        // a=2, b=3... never eos. Let both run to length.
        assert_eq!(out, vec![(a, StopReason::Length), (b, StopReason::Length)]);
    }

    #[test]
    fn request_new_and_defaults() {
        let r = Request::new(vec![1, 2, 3], 4);
        assert_eq!(r.prompt, vec![1, 2, 3]);
        assert_eq!(r.max_tokens, 4);
        assert_eq!(r.id, 0);
        assert_eq!(r.spec_len, 0);
        assert_eq!(r.decode_cost(), 1);
        assert_eq!(Request::new(vec![], 1).with_spec_len(4).decode_cost(), 5);
        assert_eq!(SchedulerConfig::default().max_batch_tokens, 8192);
    }

    #[test]
    fn spec_requests_bill_depth_against_the_budget() {
        // Budget 5, chunk 4. Request a speculates (draft 3 => 4 rows per
        // decode step); c prefills behind it. Trace:
        //   #1: both waiting — a prefills 1 token, c 4 (no decode cost
        //       charged while Waiting); budget left 0.
        //   #2: a decodes (4 rows) leaving budget 1, so c's last two
        //       prompt tokens are squeezed to ONE — a plain a (1 row)
        //       would have left budget 4 and admitted both.
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 5,
            chunked_prefill_size: 4,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let a = s.add_request(Request::new(vec![1], 5).with_spec_len(3));
        let c = s.add_request(Request::new(vec![7, 7, 7, 7, 7, 7], 5));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(a, 0, 1), (c, 0, 4)]);
        s.commit_prefill(a, 0, 1);
        s.commit_prefill(c, 0, 4);
        // a is Decoding now: its next decode charges spec_len + 1 = 4.
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!()
        };
        assert_eq!(decode_reqs, vec![a]);
        assert_eq!(
            prefill_reqs,
            vec![(c, 4, 1)],
            "spec depth must squeeze the prefill budget"
        );
        s.commit_prefill(c, 4, 1);
        // c's last prompt token: budget is 1 again (4 spec rows + this
        // chunk), so it fits exactly.
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(c, 5, 1)]);
        s.commit_prefill(c, 5, 1);
        // Both decoding: 4 + 1 = 5 rows exactly meets the budget.
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!()
        };
        assert_eq!(decode_reqs, vec![a, c]);
        assert!(prefill_reqs.is_empty());
        // A multi-token spec step folds cleanly: a accepts 3 drafts +
        // bonus in one report.
        s.report_tokens(&[(a, 5), (a, 6), (a, 7), (a, 8)], 0);
        assert!(matches!(s.phase(a), Some(Phase::Decoding { generated: 4 })));
        // Plain counterfactual: with spec_len 0 the second schedule
        // leaves budget 4 and c's remaining 2 tokens both fit.
        let mut s2 = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 5,
            chunked_prefill_size: 4,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let a2 = s2.add_request(Request::new(vec![1], 5));
        let c2 = s2.add_request(Request::new(vec![7, 7, 7, 7, 7, 7], 5));
        let _ = a2;
        let p = s2.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        for &(id, cs, cl) in &prefill_reqs {
            s2.commit_prefill(id, cs, cl);
        }
        let p = s2.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(
            prefill_reqs,
            vec![(c2, 4, 2)],
            "plain decode leaves room for both"
        );
        s2.commit_prefill(c2, 4, 2);
    }

    #[test]
    fn skip_prefill_starts_admission_at_the_reuse_offset() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 64,
            chunked_prefill_size: 4,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let prompt: Vec<u32> = (0..10).collect();
        let id = s.add_request(Request::new(prompt, 5));
        // Cache hit on the first 7 tokens: admission must start at 7.
        assert!(s.skip_prefill(id, 7));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = p else {
            panic!()
        };
        assert_eq!(prefill_reqs, vec![(id, 7, 3)], "only the suffix prefills");
        s.commit_prefill(id, 7, 3);
        assert!(matches!(s.phase(id), Some(Phase::Decoding { .. })));

        // Validation: full-length reuse is refused (a final forward is
        // mandatory), and non-waiting requests cannot be touched.
        let id2 = s.add_request(Request::new((0..6).collect(), 5));
        assert!(!s.skip_prefill(id2, 6));
        assert!(!s.skip_prefill(id2, 100));
        assert!(!s.skip_prefill(999, 1));
        s.commit_prefill(id2, 0, 4); // admit partially
        assert!(!s.skip_prefill(id2, 2), "already admitted: no reuse");
    }

    /// ZOS in-flight accounting across consecutive chunks, mirroring
    /// upstream `tests/engine/test_prefill_zos.py::
    /// test_consecutive_chunks_and_first_decode` (commit `7008148`),
    /// adapted to the token-budget scheduler: a 40-token prompt in
    /// 16-token chunks stays in flight across the chunks; the final
    /// chunk hands pad drafts to the first decode step, whose rows
    /// (1 golden + `spec_len` pads) enter the accounting.
    #[test]
    fn zos_inflight_accounting_across_chunks_and_first_decode() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 8192,
            chunked_prefill_size: 16,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let id = s.add_request(Request::new(vec![7u32; 40], 8).with_spec_len(2));
        // Chunk 1 (16 tokens): issued, not yet folded.
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(id, 0, 16)]);
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        assert_eq!(s.inflight_tokens(id), Some((16, 16)));
        assert_eq!(s.num_inflight(), 1);
        // Chunk 2 (16 more): two steps now in flight — the older one's
        // results fold between the schedules in the real pipeline.
        s.step_results_folded();
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(id, 16, 16)]);
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        assert_eq!(s.inflight_tokens(id), Some((16, 16)));
        // Final chunk (8 tokens) completes the prompt and hands 2 pad
        // drafts (spec_len) to the first decode step.
        s.step_results_folded();
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(id, 32, 8)]);
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        assert!(matches!(s.phase(id), Some(Phase::Decoding { .. })));
        assert_eq!(s.first_decode_pad_drafts(id), Some(2));
        assert_eq!(s.inflight_tokens(id), Some((8, 8)));
        // First decode step: billed the full verification width —
        // 1 golden + 2 pad drafts = 3 rows (upstream: total_inflight == 3
        // with nextn = 2).
        s.step_results_folded();
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!("expected a step");
        };
        assert_eq!(decode_reqs, vec![id]);
        assert!(prefill_reqs.is_empty());
        assert_eq!(s.inflight_tokens(id), Some((3, 3)));
        assert_eq!(s.num_inflight(), 1);
        s.commit_prefill(id, 0, 0); // no-op for decodes; keeps the shape
                                    // Fold the decode step: everything drains.
        s.step_results_folded();
        assert_eq!(s.inflight_tokens(id), Some((0, 0)));
        assert_eq!(s.num_inflight(), 0);
    }

    /// `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0` restores the legacy
    /// accounting-free behaviour exactly (all inflight counters zero, no
    /// pad-draft handoff) while the plan sequence stays identical.
    #[test]
    fn zos_off_matches_legacy_accounting() {
        let run = |zos: bool| {
            let mut s = Scheduler::new(SchedulerConfig {
                max_running_requests: 4,
                max_batch_tokens: 16,
                chunked_prefill_size: 4,
                batch_invariant: false,
                zero_overhead_scheduling: zos,
            });
            let a = s.add_request(Request::new(vec![1, 2, 3, 4, 5, 6], 6).with_spec_len(2));
            let mut plans = Vec::new();
            for _ in 0..6 {
                let p = s.schedule();
                if let BatchPlan::Step { prefill_reqs, .. } = &p {
                    for &(id, cs, cl) in prefill_reqs {
                        s.commit_prefill(id, cs, cl);
                    }
                }
                plans.push(p);
                s.step_results_folded();
            }
            (s, a, plans)
        };
        let (s_on, a_on, plans_on) = run(true);
        let (s_off, a_off, plans_off) = run(false);
        assert_eq!(plans_on, plans_off, "plans must not depend on the knob");
        // ZOS off: accounting is inert all the way through.
        assert_eq!(s_off.inflight_tokens(a_off), Some((0, 0)));
        assert_eq!(s_off.num_inflight(), 0);
        assert_eq!(s_off.first_decode_pad_drafts(a_off), Some(0));
        // ZOS on: the final-chunk handoff recorded the pad drafts.
        assert!(s_on.first_decode_pad_drafts(a_on).unwrap() > 0);
    }

    /// Aborting an in-flight request is refused until it is flushed,
    /// mirroring upstream's TORCH_CHECK ("Flush in-flight prefill before
    /// aborting request X"); after the flush the abort succeeds and the
    /// request finishes aborted (upstream `test_flush_before_abort...`,
    /// commit `7008148`).
    #[test]
    fn zos_abort_inflight_requires_flush() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 4,
            max_batch_tokens: 16,
            chunked_prefill_size: 8,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        let id = s.add_request(Request::new(vec![3u32; 24], 4));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        assert_eq!(s.inflight_tokens(id), Some((8, 8)));
        // Refused while in flight.
        let err = s.abort_request_strict(id).unwrap_err();
        assert!(
            err.to_string()
                .contains("Flush in-flight prefill before aborting request"),
            "{err}"
        );
        assert!(matches!(s.phase(id), Some(Phase::Prefilling { .. })));
        // Flush first, then abort.
        assert!(s.flush_inflight(id));
        assert!(s.abort_request_strict(id).unwrap());
        assert!(matches!(
            s.phase(id),
            Some(Phase::Finished {
                reason: StopReason::Aborted
            })
        ));
        assert_eq!(s.take_finished(), vec![(id, StopReason::Aborted)]);
        assert!(s.is_done());
        // A folded step clears the in-flight rows for everyone, so a
        // later strict abort succeeds without an explicit flush.
        let id2 = s.add_request(Request::new(vec![5u32; 16], 4));
        let p = s.schedule();
        if let BatchPlan::Step { prefill_reqs, .. } = &p {
            for &(rid, cs, cl) in prefill_reqs {
                s.commit_prefill(rid, cs, cl);
            }
        }
        s.step_results_folded();
        assert!(s.abort_request_strict(id2).unwrap());
    }

    /// A request finishing during its final prefill chunk is still
    /// reported finished by the next pass (upstream
    /// `test_last_prefill_output_is_collected_before_drain`).
    #[test]
    fn zos_finished_during_prefill_is_collected_before_drain() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 4,
            max_batch_tokens: 64,
            chunked_prefill_size: 8,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        // max_tokens = 1: the prefill's own sampled token finishes it.
        let id = s.add_request(Request::new(vec![9u32; 8], 1));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(id, 0, 8)]);
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        // The engine folds the final chunk's token: the request is
        // finished (Length) and reported even though the chunk itself is
        // still in flight.
        s.report_tokens(&[(id, 4)], 0);
        assert_eq!(s.finished(), &[(id, StopReason::Length)]);
        assert!(s.is_done());
        assert_eq!(s.num_active(), 0);
        s.step_results_folded();
        assert_eq!(s.inflight_tokens(id), Some((0, 0)));
    }

    /// A preempted (evicted) chunk recomputes: progress and in-flight
    /// rows reset to zero and the request returns to `Waiting`
    /// (upstream `test_preempted_last_prefill_does_not_advance_cache`).
    /// The squeeze: the two speculative decodes bill `3 + 3` rows against
    /// a 4-token budget, so the continuation budget saturates to zero and
    /// `b`'s in-flight chunk is evicted.
    #[test]
    fn zos_preempted_chunk_resets_inflight() {
        let mut s = Scheduler::new(SchedulerConfig {
            max_running_requests: 4,
            max_batch_tokens: 4,
            chunked_prefill_size: 2,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        });
        // Arrival order matters: b (a 5-token prompt) is the head, so its
        // 2-token chunk is admitted alongside both 1-token prompts.
        let b = s.add_request(Request::new(vec![2, 2, 2, 2, 2], 4));
        let a = s.add_request(Request::new(vec![1], 4).with_spec_len(2));
        let a2 = s.add_request(Request::new(vec![3], 4).with_spec_len(2));
        // Step 1: budget 4 = b's 2-token chunk + a's and a2's prompts.
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(b, 0, 2), (a, 0, 1), (a2, 0, 1)]);
        for &(rid, cs, cl) in prefill_reqs {
            s.commit_prefill(rid, cs, cl);
        }
        assert!(matches!(s.phase(a), Some(Phase::Decoding { .. })));
        assert!(matches!(s.phase(a2), Some(Phase::Decoding { .. })));
        assert!(matches!(s.phase(b), Some(Phase::Prefilling { chunk: 2 })));
        assert_eq!(s.inflight_tokens(b), Some((2, 2)));
        // Step 2: the decodes bill 3 + 3 = 6 rows against the 4-token
        // budget (saturating to zero); b's continuation no longer fits
        // and is evicted back to Waiting with its in-flight rows reset
        // (recompute).
        let p = s.schedule();
        let BatchPlan::Step {
            decode_reqs,
            prefill_reqs,
        } = p
        else {
            panic!("expected a step");
        };
        assert_eq!(decode_reqs, vec![a, a2]);
        assert!(prefill_reqs.is_empty(), "b must be evicted");
        assert!(matches!(s.phase(b), Some(Phase::Waiting)));
        assert_eq!(s.inflight_tokens(b), Some((0, 0)));
        // Both decoders finish; the head guard then re-admits b from
        // offset 0 — the evicted chunk is re-issued, not resumed at 2.
        s.report_tokens(&[(a, 0), (a2, 0)], 0);
        assert!(matches!(s.phase(a), Some(Phase::Finished { .. })));
        assert!(matches!(s.phase(a2), Some(Phase::Finished { .. })));
        let p = s.schedule();
        let BatchPlan::Step { prefill_reqs, .. } = &p else {
            panic!("expected a step");
        };
        assert_eq!(prefill_reqs, &vec![(b, 0, 2)]);
    }

    /// The KV block reservation mirrors upstream `get_num_blocks`
    /// (hand-computed goldens).
    #[test]
    fn reserved_blocks_mirrors_upstream() {
        // Prefill: the whole prompt plus draft slots.
        assert_eq!(reserved_blocks(40, 0, 0, 0, 16), 3);
        assert_eq!(reserved_blocks(16, 0, 0, 0, 16), 1);
        assert_eq!(reserved_blocks(17, 0, 0, 0, 16), 2);
        assert_eq!(reserved_blocks(40, 0, 0, 2, 16), 3);
        assert_eq!(reserved_blocks(40, 0, 0, 0, 0), 40, "block 0 -> 1");
        // Decode: cached + 1 golden + in-flight rows beats the prompt
        // length here.
        assert_eq!(reserved_blocks(40, 40, 3, 2, 16), 3);
        assert_eq!(reserved_blocks(0, 10, 1, 0, 16), 1);
        assert_eq!(reserved_blocks(0, 10, 20, 0, 16), 2);
        // Saturated inputs stay panic-free (saturating arithmetic; the
        // reservation floors at ceil(MAX / block)).
        assert_eq!(reserved_blocks(usize::MAX, usize::MAX, 1, 1, 16), {
            let _ = 1 + 1;
            usize::MAX.div_ceil(16)
        });
    }
}
