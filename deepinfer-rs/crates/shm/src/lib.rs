//! # deepinfer-shm — POSIX shared-memory SPMC broadcast
//!
//! Single-writer/multi-reader (SPMC) broadcast channel over a lock-free
//! byte-stream ring in POSIX shared memory — the Rust port of the
//! upstream shared-memory broadcast subsystem (commit `7008148`):
//!
//! * **`csrc/shm_broadcast.{hpp,cpp}`** — the C++ ring itself →
//!   [`ShmBroadcast`] ([`ring`]): memory layout, happens-before edges,
//!   backpressure, chunked publishing and lifecycle are ported
//!   one-to-one (wire-compatible — a Rust rank and a C++ rank can share
//!   one segment).
//! * **`deepinfer/distributed/shm_broadcast.py`** — the framing/lifecycle
//!   layer (`MessageQueue`, `_FRAME`) → [`frame`]: 8-byte
//!   little-endian length header + payload, power-of-two capacity
//!   rounding, the `world_size == 1` no-op queue.
//! * **`deepinfer/shared_memory.py`** — the create/attach/unlink
//!   lifecycle conventions (`O_CREX` creation, attach-by-name, unlink
//!   once the group is up so a `SIGKILL` cannot leak `/dev/shm`) → the
//!   lifecycle of [`ShmBroadcast::create`] / [`ShmBroadcast::attach`] /
//!   [`ShmBroadcast::unlink`] and the `Drop` fallback. (That file's
//!   hugepage-aligned *allocation pool* is a different subsystem and
//!   deliberately out of scope.)
//!
//! # Memory layout (upstream csrc/shm_broadcast.cpp)
//!
//! ```text
//! |<----------------- buf_size ----------------->|<------ heads ------>|
//! |             ring buffer (data bytes)          | w | r1 | r2 | ...  |
//! ```
//!
//! `head[0]` is the writer's cumulative written bytes; `head[r]` is
//! reader `r`'s cumulative consumed bytes (an 8-byte atomic `u64`
//! each). Every cursor is a monotonically increasing byte count, the
//! physical offset is `cursor & (buf_size - 1)` (buf_size is a power of
//! two `>= 16` = `alignof(max_align_t)`), and [`ShmBroadcast::required_bytes`]
//! is `buf_size + world_size * 8`.
//!
//! # Synchronization (the two happens-before edges)
//!
//! * **Forward (visibility):** writer `memcpy` → *release-store*
//!   `head[0]`; readers *acquire-load* `head[0]` → `memcpy`.
//! * **Reverse (reclaim):** reader `memcpy` → *release-store*
//!   `head[r]`; the writer spins on **relaxed** loads of
//!   `head[1..]` and executes **one `fence(Acquire)` after the spin
//!   loop**, before overwriting ring bytes.
//! * Backpressure: the writer blocks while
//!   `written - min_r head[r] >= buf_size` (pure user-space spin,
//!   `std::hint::spin_loop`) — the slowest reader throttles the writer
//!   so unread bytes are never overwritten; there is no timeout or
//!   liveness probe (a dead peer spins forever, as upstream).
//! * Chunked publishing: `send`/`recv` advance in chunks of at most
//!   `buf_size / 2` and publish after every chunk, so messages larger
//!   than the ring stream through while the peer consumes concurrently
//!   and wrapping copies split at `buf_size - offset`.
//!
//! See [`ring`] for the full port notes and the trust model.
//!
//! # Divergences from upstream (all documented at the item, too)
//!
//! * **Raw-byte framing, not pickle** (upstream `MessageQueue` pickles;
//!   this port frames caller-serialized bytes).
//! * **`Result` errors instead of C++ exceptions / Python
//!   `RuntimeError`s** — never panics on user input (house contract).
//! * **Role checks are enforced at runtime** (`send` on a reader handle
//!   and `recv` on the writer handle are errors; upstream only
//!   documents the roles in pybind docstrings).
//! * **Name validation up front** (leading `/`, no embedded `/`, no
//!   NUL) before any `/dev/shm` side effect — hardening over passing
//!   names straight to `shm_open(3)`.
//! * **Zero-initialized `recv` buffers** (upstream `recv` builds an
//!   uninitialized `PyBytes`; safe Rust pays the zero-fill).
//! * No ProcessGroup handshake: callers coordinate the segment name out
//!   of band (in-process by construction; `tests/multiproc.rs` shows
//!   the multi-process file-marker version).
//!
//! # Unsafe audit — the crate's only unsafe boundary
//!
//! The workspace sets `unsafe_code = "forbid"`; this crate follows the
//! one audited precedent (`deepinfer-gpu`, docs/GPU.md "Safety model"):
//! Cargo.toml sets `deny` instead of inheriting `forbid` (which cannot
//! be overridden), and exactly two modules carry a module-level
//! `#[allow(unsafe_code)]` with a SAFETY proof on every block:
//!
//! * [`ffi`] — the six POSIX calls (`shm_open`, `shm_unlink`,
//!   `ftruncate`, `fstat`, `mmap`, `munmap`), declared directly via
//!   `extern "C"` (see the module docs for why not the gpu crate's
//!   dlopen pattern), plus the fd-owning guard.
//! * [`ring`] — the cross-process atomic head loads/stores (borrowed
//!   `AtomicU64` views into the mapping; lock-freedom asserted at
//!   compile time, the port of upstream's
//!   `static_assert(std::atomic<size_t>::is_always_lock_free)`), and
//!   the wrapping `memcpy` loops with their window-invariant proofs.
//!
//! Everything else (`error`, `frame`, the public API surface) is safe
//! Rust; the production code has **zero dependencies** (std only — no
//! supply-chain surface), and tests borrow `deepinfer-core`'s
//! deterministic Philox RNG.

// The two modules below are the audited unsafe boundary of this crate
// (see the crate docs above); each SAFETY-proofed block lives there.
// `deny` (not `forbid`) in Cargo.toml allows exactly this override —
// the deepinfer-gpu precedent.
#[allow(unsafe_code)]
pub mod ffi;
#[allow(unsafe_code)]
pub mod ring;

pub mod error;
pub mod frame;

#[cfg(test)]
mod tests;

pub use error::ShmError;
pub use frame::{decode_msg, encode_msg, round_up_pow2, MessageQueue, MSG_HEADER_LEN};
pub use ring::{ShmBroadcast, MIN_BUF_SIZE};
