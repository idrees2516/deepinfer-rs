//! Error type of the shared-memory broadcast crate.
//!
//! Port posture (house contract: never panic on user input): every
//! fallible path of [`crate::ShmBroadcast`] / [`crate::MessageQueue`]
//! returns `Result<_, ShmError>`. The variants carry the same
//! descriptive context as the upstream C++ exceptions
//! (csrc/shm_broadcast.cpp, commit `7008148`) — including the
//! operator-facing hints from the upstream messages (pick a unique
//! name / readers must attach after rank 0 created the segment / are
//! world_size and buf_size consistent with the creator?).

use std::fmt;

/// Errors returned by [`crate::ShmBroadcast`] and [`crate::MessageQueue`].
///
/// All variants are plain data (no backtrace, no panic) so they cross
/// thread and API boundaries cheaply; [`fmt::Display`] renders the same
/// message the upstream C++/Python layer would have raised.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShmError {
    /// The shared-memory name is not a legal POSIX `shm_open(3)` name.
    ///
    /// Upstream passes the name straight to `shm_open`; this port adds
    /// the early validation (mirroring the upstream ctor comment that
    /// every parameter check happens *before* touching `/dev/shm`).
    InvalidName(String),
    /// Invalid geometry: `world_size < 2`, rank out of range, or
    /// `buf_size` not a power of two `>= 16` (upstream ctor checks,
    /// csrc/shm_broadcast.cpp).
    InvalidConfig(String),
    /// `send` called on a reader handle. Upstream documents send as
    /// writer-only ("仅限 writer (rank 0) 调用", pybind doc); this port
    /// additionally enforces it at runtime.
    NotWriter(String),
    /// `recv`/`recv_into` called on the writer handle (writer-only rank
    /// is not a consumer of its own stream).
    NotReader(String),
    /// Creating the segment failed (`shm_open`/`ftruncate`/`mmap` on the
    /// creator path). `O_CREAT|O_EXCL` conflicts surface here with the
    /// upstream hint to pick a unique name or remove the stale entry.
    CreateFailed(String),
    /// Attaching to the segment failed — most commonly because rank 0
    /// has not created it yet (upstream: "reader 必须在 rank 0 建好段
    /// 之后再构造").
    AttachFailed(String),
    /// The attached segment is smaller than the caller's geometry needs
    /// (upstream `fstat` check: "segment too small" — a capacity or
    /// `world_size` mismatch with the creator).
    SegmentTooSmall {
        /// The `/dev/shm` name that was attached to.
        name: String,
        /// `required_bytes(buf_size, world_size)` of the caller's config.
        required: u64,
        /// The segment's `fstat.st_size` (the creator's config).
        actual: u64,
    },
    /// A destination buffer is too small for the requested/announced
    /// payload (ring `recv_into`: `nbytes > buffer.len()`; framing
    /// `dequeue_into`: message longer than the buffer).
    BufferTooSmall {
        /// Bytes the operation needs.
        need: usize,
        /// Bytes the caller supplied.
        have: usize,
    },
    /// `dequeue`/`dequeue_into` on the `world_size == 1` no-op queue.
    /// Upstream raises `RuntimeError` ("world_size == 1 时没有 reader，
    /// 不该调用 dequeue").
    NoopQueue,
    /// Malformed message frame (truncated/oversized/overlong header or
    /// trailing bytes when decoding with [`crate::decode_msg`]).
    Frame(String),
    /// Any other OS-level failure of the POSIX calls, with context and
    /// the `strerror` text of `errno`.
    Syscall(String),
}

impl fmt::Display for ShmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShmError::InvalidName(m) => write!(f, "invalid shm name: {m}"),
            ShmError::InvalidConfig(m) => write!(f, "invalid shm config: {m}"),
            ShmError::NotWriter(m) => write!(f, "not the writer: {m}"),
            ShmError::NotReader(m) => write!(f, "not a reader: {m}"),
            ShmError::CreateFailed(m) => write!(f, "shm create failed: {m}"),
            ShmError::AttachFailed(m) => write!(f, "shm attach failed: {m}"),
            ShmError::SegmentTooSmall {
                name,
                required,
                actual,
            } => write!(
                f,
                "segment {name} too small: need {required} bytes, got {actual} \
                 (are world_size/buf_size consistent with the creating rank?)"
            ),
            ShmError::BufferTooSmall { need, have } => {
                write!(f, "buffer too small: need {need} bytes, have {have}")
            }
            ShmError::NoopQueue => write!(
                f,
                "no-op queue: world_size == 1 has no readers, dequeue is not callable"
            ),
            ShmError::Frame(m) => write!(f, "malformed message frame: {m}"),
            ShmError::Syscall(m) => write!(f, "os error: {m}"),
        }
    }
}

impl std::error::Error for ShmError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_is_informative() {
        let e = ShmError::SegmentTooSmall {
            name: "/deepinfer_x".into(),
            required: 104,
            actual: 88,
        };
        let s = e.to_string();
        assert!(s.contains("/deepinfer_x"));
        assert!(s.contains("104"));
        assert!(s.contains("88"));
        assert!(s.contains("consistent"));
    }

    #[test]
    fn buffer_too_small_carries_sizes() {
        let e = ShmError::BufferTooSmall { need: 5, have: 4 };
        assert_eq!(e, ShmError::BufferTooSmall { need: 5, have: 4 });
        assert!(e.to_string().contains("need 5"));
    }
}
