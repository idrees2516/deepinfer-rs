//! Single-writer/multi-reader (SPMC) lock-free byte-stream ring in POSIX
//! shared memory — the Rust port of upstream `ShmBroadcast`
//! (csrc/shm_broadcast.{hpp,cpp}, commit `7008148`; Python binding
//! `deepinfer/_C/shm_broadcast.pyi`). This port is wire-compatible with
//! the C++ implementation: layout, cursor arithmetic, happens-before
//! edges, backpressure rule and chunked-publish step sizes are all kept
//! identical, so a Rust rank and a C++ rank can share one segment.
//!
//! # Memory layout (upstream header comment)
//!
//! `buf_size` must be a power of two `>= 16` (= `alignof(max_align_t)`
//! on the supported targets) — the power-of-two property turns modulo
//! into masking and the alignment property puts the trailing head array
//! on an 8-byte boundary for free:
//!
//! ```text
//! |<----------------- buf_size ----------------->|<------ heads ------>|
//! |             ring buffer (data bytes)          | w | r1 | r2 | ...  |
//! ```
//!
//! * `head[0]` — the writer's (rank 0) cumulative written bytes;
//!   `head[r]` — reader `r`'s cumulative consumed bytes (`u64` each).
//! * All cursors are monotonically increasing byte counts; the physical
//!   offset inside the ring is `cursor & (buf_size - 1)`, so `u64`
//!   wrap-around is harmless (all cursor arithmetic uses wrapping ops,
//!   mirroring the upstream note that unsigned subtraction stays correct
//!   across the 2^64 rollover).
//!
//! # Happens-before — the two edges that make it work (upstream comments)
//!
//! * **Forward (data visibility):** the writer `memcpy`s the payload and
//!   only *then* release-stores `head[0]`; readers acquire-load `head[0]`
//!   before their `memcpy`. A reader that observes cursor `c` therefore
//!   observes every payload byte below `c`.
//! * **Reverse (reclaim safety):** a reader copies the data out and only
//!   *then* release-stores `head[r]`; the writer, after its spin loop of
//!   *relaxed* loads of `head[1..]`, executes **one** `fence(Acquire)`
//!   before overwriting ring bytes. A writer that observes reader `r` at
//!   cursor `c` therefore knows `r` has finished reading everything
//!   below `c` before it overwrites that window. The fence must sit
//!   after *all* the loads — hoisting it above them loses the edge.
//! * Cursor *values* are only used to compute the writable lower bound:
//!   observing a stale value merely spins a little longer; it never
//!   breaks either edge (upstream note on `acquire_buffer`).
//!
//! # Backpressure
//!
//! The writer blocks while `written - min_r head[r] >= buf_size` — the
//! slowest reader throttles the writer so unread bytes are never
//! overwritten. The wait is a pure user-space spin
//! (`std::hint::spin_loop`, the portable form of upstream's
//! `cpu_relax`); there is no timeout, no cancel and no liveness probe —
//! if a peer dies mid-stream the other side spins forever (upstream
//! documents the same hazard: 任意对端异常退出将导致当前进程永久自旋).
//!
//! # Chunked publishing
//!
//! `send`/`recv` advance their cursors in chunks of
//! `min(remaining, window, buf_size / 2)`, publishing the cursor after
//! every chunk. A message larger than the whole ring therefore still
//! streams: the other side consumes (and frees window) while the giant
//! message is still in flight. Wrapping copies split at
//! `buf_size - offset` exactly as upstream does.
//!
//! # Trust model
//!
//! A segment is a shared trust domain: every participant obeys the
//! protocol and a rank publishes only its own head slot. There is no
//! protection against a *buggy or hostile* participant scribbling wrong
//! cursor values — same as upstream (the readers/writers of one
//! inference group). The framing layer in [`crate::frame`] inherits this
//! (its length headers come from the trusted single writer), in
//! contrast with [`deepinfer-pd`]'s wire parser, which caps announced
//! frame lengths because its peers are untrusted network endpoints.
//!
//! # Lifecycle (upstream ctor/destructor contract)
//!
//! 1. Rank 0 *creates* via `shm_open(O_CREAT|O_EXCL|O_RDWR)` +
//!    `ftruncate(required_bytes)` — a fresh POSIX segment is
//!    zero-initialized, so every head starts at 0.
//! 2. Readers *attach* (`shm_open(O_RDWR)` on the existing segment) —
//!    only after creation; attaching earlier is an error. Readers
//!    validate `fstat.st_size >= required_bytes`, which catches
//!    buf_size/world_size mismatches with the creator.
//! 3. Once the whole group has attached, rank 0 calls [`ShmBroadcast::unlink`]
//!    to remove the `/dev/shm` entry (idempotent) so a later `SIGKILL`
//!    cannot leak it; the mapping lives on until every process munmaps.
//! 4. [`Drop`] munmaps the mapping, and rank 0's drop falls back to a
//!    best-effort unlink (upstream destructor behavior).
//!
//! Names are caller-chosen, `/`-prefixed and globally unique (upstream:
//! `/deepinfer_bcst_<pid>_<uuid>`).

use std::ffi::CString;
use std::sync::atomic::{fence, AtomicU64, Ordering};

use crate::error::ShmError;
use crate::ffi;

/// Minimum ring capacity in bytes: `alignof(max_align_t)` on the
/// supported Linux targets (upstream ctor enforces the same bound, and
/// it also guarantees `max_step = buf_size / 2 > 0`).
pub const MIN_BUF_SIZE: usize = 16;

// Upstream: `static_assert(std::atomic<size_t>::is_always_lock_free, ...)`
// — cross-process shared memory requires lock-free atomics (a lock in
// libatomic's .bss would be a per-process lock, i.e. no lock at all).
// `cfg(target_has_atomic = "64")` is the Rust compile-time equivalent.
#[cfg(not(target_has_atomic = "64"))]
compile_error!(
    "deepinfer-shm requires lock-free 64-bit atomics for cross-process \
     shared-memory heads (x86_64/aarch64 qualify)"
);

/// Single-writer/multi-reader (SPMC) lock-free byte-stream ring in POSIX
/// shared memory. Rank 0 is the writer; every other rank is a reader.
///
/// Construct with [`ShmBroadcast::create`] (rank 0) or
/// [`ShmBroadcast::attach`] (readers). Each handle is driven by exactly
/// one thread at a time (the upstream pybind doc: "每个 rank 实例仅支持
/// 单线程调用") — the type is [`Send`] but deliberately not `Sync`.
///
/// Port of upstream `ShmBroadcast` (csrc/shm_broadcast.cpp, commit
/// `7008148`); see the [module documentation](self) for the memory
/// layout, the happens-before edges, backpressure and lifecycle.
pub struct ShmBroadcast {
    /// Mapping base returned by `mmap` (also the start of the ring data).
    base: *mut u8,
    /// Exact mapping length (`required_bytes`), for the `munmap` in `Drop`.
    map_len: usize,
    /// Ring capacity in bytes (power of two, >= `MIN_BUF_SIZE`).
    buf_size: usize,
    /// `buf_size - 1`, maps a cumulative cursor to a physical offset.
    mask: u64,
    /// `buf_size / 2` — the per-chunk publish step (always > 0).
    max_step: usize,
    /// This handle's rank (0 = writer).
    rank: usize,
    /// Number of ranks sharing the segment (>= 2).
    world_size: usize,
    /// Reader-private cumulative consumed bytes (upstream `consumed_`):
    /// avoids touching the shared head on every read step.
    consumed: u64,
    /// Segment name, for rank 0's unlink fallback in `Drop`.
    name: CString,
}

// SAFETY: the handle owns its mapping exclusively and moves wholesale
// between threads; using it from exactly one thread at a time matches the
// upstream contract (pybind class doc: each rank instance is
// single-threaded). The type is deliberately NOT `Sync`: two threads
// sharing one handle would race the private `consumed` cursor and violate
// the one-owner-per-head protocol.
unsafe impl Send for ShmBroadcast {}

impl std::fmt::Debug for ShmBroadcast {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmBroadcast")
            .field("name", &self.name.to_string_lossy())
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .field("buf_size", &self.buf_size)
            .finish()
    }
}

impl ShmBroadcast {
    /// Creates the segment as rank 0 (the writer). Fails if the name is
    /// already in use (`O_CREAT|O_EXCL` — pick a unique name or remove
    /// the stale entry, exactly like upstream) or on any syscall error.
    ///
    /// Port of the rank-0 path of the upstream ctor; readers attach
    /// afterwards with [`ShmBroadcast::attach`].
    pub fn create(
        name: &str,
        world_size: usize,
        buf_size: usize,
    ) -> Result<ShmBroadcast, ShmError> {
        ShmBroadcast::open_segment(name, 0, world_size, buf_size, true)
    }

    /// Attaches to an existing segment as reader `rank` (1..world_size).
    ///
    /// Rank 0 is the writer and must use [`ShmBroadcast::create`] —
    /// `attach` rejects it explicitly (hardening over the upstream ctor,
    /// which would silently open the segment read/write without having
    /// created it). Fails with [`ShmError::AttachFailed`] when the
    /// segment does not exist (readers must construct only after rank 0)
    /// and with [`ShmError::SegmentTooSmall`] when the caller's
    /// `buf_size`/`world_size` do not fit the creator's segment.
    pub fn attach(
        name: &str,
        rank: usize,
        world_size: usize,
        buf_size: usize,
    ) -> Result<ShmBroadcast, ShmError> {
        if rank == 0 {
            return Err(ShmError::InvalidConfig(
                "attach: rank 0 is the writer — use ShmBroadcast::create".into(),
            ));
        }
        ShmBroadcast::open_segment(name, rank, world_size, buf_size, false)
    }

    /// Total segment bytes: the ring plus one 8-byte cursor per rank
    /// (`buf_size + world_size * 8`). Because `buf_size` is a power of
    /// two `>= 16`, the trailing head array is 8-byte aligned without
    /// padding (upstream `required_bytes`, csrc/shm_broadcast.cpp).
    ///
    /// Exact for every realistic geometry; saturates at `usize::MAX`
    /// instead of overflowing for absurd inputs (house contract: never
    /// panic on user input) — [`ShmBroadcast::create`] /
    /// [`ShmBroadcast::attach`] reject such geometries afterwards.
    pub fn required_bytes(buf_size: usize, world_size: usize) -> usize {
        buf_size.saturating_add(world_size.saturating_mul(std::mem::size_of::<AtomicU64>()))
    }

    /// This handle's rank (0 = the writer).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The segment's world size (writer + readers).
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// The ring capacity in bytes (power of two `>= MIN_BUF_SIZE`).
    pub fn buf_size(&self) -> usize {
        self.buf_size
    }

    /// Writes `buf` into the ring, blocking under backpressure until the
    /// slowest reader has made room (writer only; `send` on a reader
    /// handle is [`ShmError::NotWriter`]).
    ///
    /// Zero-length sends are a no-op that never touches the ring (the
    /// upstream pybind wrapper returns before the GIL release for
    /// `nbytes == 0`). Port of upstream `ShmBroadcast::send`.
    pub fn send(&mut self, buf: &[u8]) -> Result<(), ShmError> {
        if self.rank != 0 {
            return Err(ShmError::NotWriter(format!(
                "send is writer-only (rank 0); this handle is rank {}",
                self.rank
            )));
        }
        if buf.is_empty() {
            return Ok(());
        }
        let mut src: &[u8] = buf;
        // head[0] is written only by this writer process, so a relaxed
        // load of our own cursor suffices (upstream note in send()).
        let mut written = self.head(0).load(Ordering::Relaxed);
        while !src.is_empty() {
            // Backpressure: acquire_buffer() spins until at least one
            // byte of window exists and returns the writable amount
            // (always > 0), so [written, written + n) never overlaps
            // bytes an unread-consuming reader still needs.
            let free_bytes = self.acquire_buffer();
            let n = src.len().min(free_bytes).min(self.max_step);
            let off = (written & self.mask) as usize;
            // Handle the wrap back to offset 0 in the same chunk.
            let first = n.min(self.buf_size - off);
            // SAFETY: `off < buf_size` and `first <= min(n, buf_size - off)`,
            // so [base + off, base + off + first) lies inside the mapping;
            // the wrap tail [base, base + n - first) does too. `n <=
            // free_bytes <= buf_size - (written - min_r head[r])` keeps the
            // cumulative range [written, written + n) at most `buf_size`
            // ahead of the slowest reader, and cumulative ranges that are
            // less than `buf_size` apart never map to the same physical
            // bytes — the write cannot touch a region a reader is still
            // copying out. `src` is a live slice of >= n bytes that cannot
            // alias the mapping (it is caller-owned memory).
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(off), first);
                if n > first {
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(first), self.base, n - first);
                }
            }
            written = written.wrapping_add(n as u64);
            // Release: the payload memcpy happens-before any reader that
            // acquire-observes this cursor value (forward edge).
            self.head(0).store(written, Ordering::Release);
            src = &src[n..];
        }
        Ok(())
    }

    /// Reads exactly `nbytes` bytes, blocking until that many have been
    /// published (reader only). Allocates a zero-initialized buffer —
    /// the upstream pybind `recv` builds an uninitialized `PyBytes`
    /// instead; safe Rust takes the zero-fill cost (documented
    /// divergence, correctness identical).
    ///
    /// Port of upstream `ShmBroadcast::recv` via the pybind `recv`
    /// binding.
    pub fn recv(&mut self, nbytes: usize) -> Result<Vec<u8>, ShmError> {
        if self.rank == 0 {
            return Err(ShmError::NotReader(
                "recv is reader-only; rank 0 is the writer and does not consume \
                 its own stream"
                    .into(),
            ));
        }
        let mut out = vec![0u8; nbytes];
        self.recv_into(&mut out, nbytes)?;
        Ok(out)
    }

    /// Reads exactly `nbytes` bytes into the caller's buffer, blocking
    /// until they are available (reader only). Mirrors the upstream
    /// pybind `recv_into(buf, nbytes)`, including the up-front
    /// validation: `nbytes > buf.len()` fails immediately with
    /// [`ShmError::BufferTooSmall`] (upstream: "nbytes 超过目的 buffer
    /// 的大小") without touching the ring.
    pub fn recv_into(&mut self, buf: &mut [u8], nbytes: usize) -> Result<(), ShmError> {
        if self.rank == 0 {
            return Err(ShmError::NotReader(
                "recv_into is reader-only; rank 0 is the writer and does not \
                 consume its own stream"
                    .into(),
            ));
        }
        if nbytes > buf.len() {
            return Err(ShmError::BufferTooSmall {
                need: nbytes,
                have: buf.len(),
            });
        }
        if nbytes == 0 {
            return Ok(());
        }
        let mut dst = &mut buf[..nbytes];
        let mut consumed = self.consumed;
        while !dst.is_empty() {
            // Acquire: pairs with the writer's release store of head[0] —
            // observing cursor c means every payload byte below c is
            // visible (forward edge).
            let written = self.head(0).load(Ordering::Acquire);
            // Monotonic cursors: wrapping subtraction is exact here (and
            // stays exact across the 2^64 rollover).
            let avail = written.wrapping_sub(consumed) as usize;
            if avail == 0 {
                std::hint::spin_loop();
                continue;
            }
            let n = dst.len().min(avail).min(self.max_step);
            let off = (consumed & self.mask) as usize;
            let first = n.min(self.buf_size - off);
            // SAFETY: same mapping-bounds argument as send(). The read
            // range [consumed, consumed + n) is below the acquired
            // `written`, so the writer cannot be concurrently overwriting
            // those bytes (backpressure keeps the writer at most one
            // window ahead of every reader, and it only writes ranges
            // above `written`). `dst` is a live caller slice of >= n
            // bytes that cannot alias the mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(self.base.add(off), dst.as_mut_ptr(), first);
                if n > first {
                    std::ptr::copy_nonoverlapping(
                        self.base,
                        dst.as_mut_ptr().add(first),
                        n - first,
                    );
                }
            }
            // Publish progress immediately after each chunk's copy — the
            // writer can reclaim this window while we keep streaming
            // (upstream: 尽早把环空间归还给 writer). Release: our memcpy
            // reads complete before any writer that observes this cursor
            // overwrites the region (reverse edge).
            consumed = consumed.wrapping_add(n as u64);
            self.head(self.rank).store(consumed, Ordering::Release);
            dst = &mut dst[n..];
        }
        self.consumed = consumed;
        Ok(())
    }

    /// Removes the `/dev/shm` name once the whole group has attached,
    /// so a `SIGKILL` cannot leak the entry (the mapped segment lives
    /// until every process munmaps). Idempotent — an already-removed
    /// name returns `Ok(())`. No-op on readers; only rank 0 created the
    /// entry, so only rank 0 removes it (upstream `unlink_name`).
    pub fn unlink(&mut self) -> Result<(), ShmError> {
        if self.rank != 0 {
            return Ok(());
        }
        ffi::shm_unlink(&self.name)
    }

    /// Shared constructor of [`ShmBroadcast::create`] and
    /// [`ShmBroadcast::attach`]: validates every parameter *before* any
    /// `/dev/shm` side effect (upstream ctor comment), opens, sizes,
    /// validates, and maps the segment.
    fn open_segment(
        name: &str,
        rank: usize,
        world_size: usize,
        buf_size: usize,
        is_creator: bool,
    ) -> Result<ShmBroadcast, ShmError> {
        let cname = validate_name(name)?;
        validate_geometry(rank, world_size, buf_size)?;
        let need = ShmBroadcast::required_bytes(buf_size, world_size);
        // ftruncate/mmap take off_t/size_t — reject geometries whose
        // segment size does not fit (also catches the saturating
        // required_bytes case).
        if need > i64::MAX as usize {
            return Err(ShmError::InvalidConfig(format!(
                "required segment size {need} does not fit a positive off_t \
                 (buf_size={buf_size}, world_size={world_size})"
            )));
        }
        // Both open paths return an fd-owning guard, so the descriptor is
        // closed on every path — including the error paths below
        // (upstream: the RAII CloseFd helper).
        let fd = if is_creator {
            ffi::shm_open_create(&cname)?
        } else {
            ffi::shm_open_attach(&cname)?
        };
        // Only rank 0 sizes the segment; POSIX zero-initializes it, so
        // every head starts at 0.
        if is_creator {
            ffi::ftruncate(fd.fd(), need as i64)?;
        }
        // All ranks validate the size (readers catch a buf_size /
        // world_size mismatch with the creator here).
        let st_size = ffi::fstat_size(fd.fd())?;
        if st_size < 0 || (st_size as u64) < (need as u64) {
            return Err(ShmError::SegmentTooSmall {
                name: name.to_string(),
                required: need as u64,
                actual: st_size.max(0) as u64,
            });
        }
        let base = ffi::mmap_shared_rw(fd.fd(), need)?;
        // The fd is closed when the guard drops at the end of this
        // function; the mapping stays valid (upstream closes right
        // after mmap too).
        Ok(ShmBroadcast {
            base,
            map_len: need,
            buf_size,
            mask: (buf_size - 1) as u64,
            max_step: buf_size / 2,
            rank,
            world_size,
            consumed: 0,
            name: cname,
        })
    }

    /// Borrows head slot `r` (`r < world_size`) as an atomic view into
    /// the shared mapping.
    #[inline]
    fn head(&self, r: usize) -> &AtomicU64 {
        // SAFETY: r < world_size in every caller (loop bounds), so
        // `buf_size + r * 8` lies inside the `required_bytes`-sized
        // mapping. The mapping base is page-aligned and `buf_size` is a
        // multiple of 16, so the slot is 8-byte aligned. The reference
        // borrows from `&self` and never outlives the handle — it points
        // at a plain 8-byte cell in the mapping, not at process-local
        // lock state: lock-freedom of `AtomicU64` on this target is
        // asserted at compile time above (the port of upstream's
        // `static_assert(std::atomic<size_t>::is_always_lock_free)`).
        unsafe { &*(self.base.add(self.buf_size + r * 8) as *const AtomicU64) }
    }

    /// Writer side of the backpressure window (upstream
    /// `acquire_buffer`): spins until every reader has freed at least
    /// one byte of window, then returns the number of bytes writable
    /// before the slowest reader's still-needed data would be
    /// overwritten (always > 0).
    ///
    /// The loads inside the spin are `Relaxed` on purpose — a stale
    /// value only makes us wait a little longer; the cursor values are
    /// only used to compute the writable bound. The single
    /// `fence(Acquire)` *after* the loop pairs with every reader's
    /// release-store of its head, establishing the reverse edge (reader
    /// memcpy happens-before writer overwrite). Hoisting the fence
    /// above the loads would drop that edge (upstream comment).
    // (This crate sets its own lint table — the workspace clippy allows
    // do not apply — so the rank order's documentation value needs this
    // local allow: the loop mirrors upstream's exact 1..world_size probe.)
    #[allow(clippy::needless_range_loop)]
    fn acquire_buffer(&self) -> usize {
        let mut free = self.buf_size;
        let base = self
            .head(0)
            .load(Ordering::Relaxed)
            .wrapping_sub(self.buf_size as u64);
        for r in 1..self.world_size {
            let current = loop {
                let current = self.head(r).load(Ordering::Relaxed);
                if current != base {
                    break current;
                }
                // Pure user-space spin (upstream cpu_relax: pause/yield).
                std::hint::spin_loop();
            };
            free = free.min(current.wrapping_sub(base) as usize);
        }
        fence(Ordering::Acquire);
        free
    }
}

impl Drop for ShmBroadcast {
    fn drop(&mut self) {
        // SAFETY: `base`/`map_len` are exactly the values returned by
        // mmap at construction; `&mut self` makes this the exclusive,
        // one-time unmap of this handle's mapping (upstream
        // `~ShmBroadcast`). Failures are ignored — there is no recovery
        // out of a destructor.
        unsafe { ffi::munmap(self.base, self.map_len) };
        // Upstream destructor: rank 0 falls back to a best-effort
        // shm_unlink in case unlink() was never called (idempotent;
        // errors ignored).
        if self.rank == 0 {
            let _ = ffi::shm_unlink(&self.name);
        }
    }
}

/// Validates a POSIX shm name (upstream passes names straight to
/// `shm_open(3)`, which requires the leading '/'; a '/' anywhere else
/// is implementation-defined — Linux would treat it as a path under
/// /dev/shm). This port rejects such names up front, before any
/// `/dev/shm` side effect, mirroring the upstream ctor's
/// validate-before-syscall rule.
fn validate_name(name: &str) -> Result<CString, ShmError> {
    if !name.starts_with('/') {
        return Err(ShmError::InvalidName(format!(
            "{name:?} must start with '/' (POSIX shm names live under /dev/shm; \
             upstream names look like /deepinfer_bcst_<pid>_<uuid>)"
        )));
    }
    if name.len() < 2 {
        return Err(ShmError::InvalidName(
            "a name needs at least one character after the leading '/'".into(),
        ));
    }
    if name[1..].contains('/') {
        return Err(ShmError::InvalidName(format!(
            "{name:?} must not contain '/' after the leading one (POSIX reserves \
             that behavior)"
        )));
    }
    if name.contains('\0') {
        return Err(ShmError::InvalidName(format!(
            "{name:?} contains a NUL byte"
        )));
    }
    // The only CString failure mode (interior NUL) was rejected above;
    // map_err keeps this path panic-free by construction anyway.
    CString::new(name).map_err(|_| ShmError::InvalidName(format!("{name:?} contains a NUL byte")))
}

/// Upstream ctor parameter checks, in the upstream order, all before
/// any syscall: world_size >= 2 (1 writer + at least 1 reader), rank in
/// range, buf_size a power of two >= alignof(max_align_t) = 16.
fn validate_geometry(rank: usize, world_size: usize, buf_size: usize) -> Result<(), ShmError> {
    if world_size < 2 {
        return Err(ShmError::InvalidConfig(format!(
            "world_size must be >= 2 (1 writer + at least 1 reader); got {world_size}"
        )));
    }
    if rank >= world_size {
        return Err(ShmError::InvalidConfig(format!(
            "rank {rank} out of range for world_size {world_size}"
        )));
    }
    if buf_size < MIN_BUF_SIZE || buf_size & (buf_size - 1) != 0 {
        return Err(ShmError::InvalidConfig(format!(
            "buf_size {buf_size} must be a power of two and >= \
             alignof(max_align_t) = {MIN_BUF_SIZE}"
        )));
    }
    Ok(())
}
