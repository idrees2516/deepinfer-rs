//! Message framing over the raw ring — the Rust port of upstream
//! `deepinfer/distributed/shm_broadcast.py` (`MessageQueue`), commit
//! `7008148`.
//!
//! The C++ ring has no message boundaries; this layer adds them the way
//! upstream does: an **8-byte little-endian `<Q` length header followed
//! by the payload bytes** (upstream `_FRAME = struct.Struct("<Q")`).
//!
//! # Documented divergence: raw bytes instead of pickle
//!
//! Upstream frames `pickle.dumps(obj)` — a Python object protocol with
//! no counterpart in a zero-dependency Rust workspace. This port frames
//! **raw bytes**: callers serialize before [`MessageQueue::enqueue`]
//! and deserialize after [`MessageQueue::dequeue`] (`deepinfer-core`
//! JSON, safetensors, or any external codec). The wire format itself —
//! `<Q` header + payload — is identical to upstream, and the header and
//! payload are written as two separate ring sends exactly like the
//! upstream `enqueue`, so a reader can start draining a huge payload
//! while it is still being published (pairs with the ring's
//! chunked-publish step).
//!
//! The ProcessGroup handshake of upstream `create_from_process_group`
//! (broadcasting the segment name, the attach barrier, the multi-node
//! fallback to a remote group) has no equivalent here: this port's
//! callers coordinate the name out of band (in-process: by
//! construction; multi-process: any side channel — see
//! `tests/multiproc.rs` for the file-marker version of the
//! create/attach/unlink handshake).

use crate::error::ShmError;
use crate::ring::ShmBroadcast;

/// Length of the framing header in bytes (upstream `_FRAME =
/// struct.Struct("<Q")` — an unsigned little-endian `Q`, i.e. u64).
pub const MSG_HEADER_LEN: usize = 8;

/// Rounds `buffer_size` up to a power of two — the C++ ring replaces
/// modulo with masking, so the capacity must be a power of two
/// (upstream `create_from_process_group`:
/// `1 << (buffer_size - 1).bit_length()`; e.g. its own test asks for
/// 100 KB and gets a 128 KB ring).
///
/// Equivalent to `buffer_size.next_power_of_two()` for every
/// `buffer_size >= 1`. Fails (never panics — house contract) on 0 and
/// on values whose rounding would overflow `usize`.
pub fn round_up_pow2(buffer_size: usize) -> Result<usize, ShmError> {
    if buffer_size == 0 {
        return Err(ShmError::InvalidConfig(
            "buffer_size must be > 0 to round up to a power of two".into(),
        ));
    }
    // next_power_of_two(usize::MAX) would overflow (panic in debug,
    // wrap in release): reject anything above 2^63 explicitly.
    if buffer_size > 1usize << 63 {
        return Err(ShmError::InvalidConfig(format!(
            "buffer_size {buffer_size} rounds up beyond usize::MAX"
        )));
    }
    Ok(buffer_size.next_power_of_two())
}

/// Frames one message: 8-byte little-endian payload length + payload
/// (the byte layout of upstream `enqueue`'s `_FRAME.pack` + payload).
pub fn encode_msg(payload: &[u8]) -> Vec<u8> {
    let mut framed = Vec::with_capacity(MSG_HEADER_LEN + payload.len());
    framed.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    framed.extend_from_slice(payload);
    framed
}

/// Decodes one message produced by [`encode_msg`] and returns the
/// payload slice. Strict: a truncated header, a payload shorter than
/// the announced length, a length that overflows `usize`, or trailing
/// bytes after the payload are all [`ShmError::Frame`] errors.
pub fn decode_msg(framed: &[u8]) -> Result<&[u8], ShmError> {
    if framed.len() < MSG_HEADER_LEN {
        return Err(ShmError::Frame(format!(
            "truncated header: {MSG_HEADER_LEN} bytes required, got {}",
            framed.len()
        )));
    }
    let mut header = [0u8; MSG_HEADER_LEN];
    header.copy_from_slice(&framed[..MSG_HEADER_LEN]);
    let announced = u64::from_le_bytes(header);
    let len = usize::try_from(announced)
        .map_err(|_| ShmError::Frame(format!("announced length {announced} overflows usize")))?;
    // `len` may be near `usize::MAX` from a corrupt or hostile header, so
    // `MSG_HEADER_LEN + len` is computed as a *checked* subtraction the
    // other way around — a plain addition could overflow-panic (house
    // contract: never panic on user input).
    let body = framed.len().saturating_sub(MSG_HEADER_LEN);
    if body < len {
        return Err(ShmError::Frame(format!(
            "truncated payload: {len} bytes announced, {body} present"
        )));
    }
    if body > len {
        return Err(ShmError::Frame(format!(
            "trailing bytes: {} after a {len}-byte payload",
            body - len
        )));
    }
    Ok(&framed[MSG_HEADER_LEN..])
}

/// A framed single-writer/multi-reader message queue over an optional
/// [`ShmBroadcast`] ring — the Rust port of upstream `MessageQueue`
/// (deepinfer/distributed/shm_broadcast.py).
///
/// * [`MessageQueue::create`] / [`MessageQueue::attach`] wrap a ring
///   (rank 0 writes; readers read), rounding the requested capacity up
///   to a power of two exactly like upstream
///   `create_from_process_group`.
/// * [`MessageQueue::noop`] is the upstream `world_size == 1`
///   degenerate queue: no segment, no collective — [`enqueue`] simply
///   discards (there is nobody to receive) and [`dequeue`] is an error
///   (there is nothing to read).
///
/// [`enqueue`]: MessageQueue::enqueue
/// [`dequeue`]: MessageQueue::dequeue
pub struct MessageQueue {
    ring: Option<ShmBroadcast>,
}

impl MessageQueue {
    /// Creates the ring as the writer (rank 0) with the capacity
    /// rounded up to a power of two (upstream rounds before the ring
    /// ctor: `buf_size = 1 << (buffer_size - 1).bit_length()`).
    pub fn create(
        name: &str,
        world_size: usize,
        buffer_size: usize,
    ) -> Result<MessageQueue, ShmError> {
        let buf_size = round_up_pow2(buffer_size)?;
        Ok(MessageQueue {
            ring: Some(ShmBroadcast::create(name, world_size, buf_size)?),
        })
    }

    /// Attaches to an existing ring as reader `rank`
    /// (1..world_size), rounding `buffer_size` like the creator did.
    pub fn attach(
        name: &str,
        rank: usize,
        world_size: usize,
        buffer_size: usize,
    ) -> Result<MessageQueue, ShmError> {
        let buf_size = round_up_pow2(buffer_size)?;
        Ok(MessageQueue {
            ring: Some(ShmBroadcast::attach(name, rank, world_size, buf_size)?),
        })
    }

    /// The upstream `world_size == 1` no-op queue: `enqueue` discards,
    /// `dequeue` errors (no reader exists, so there is nothing to
    /// dequeue — upstream raises RuntimeError).
    pub fn noop() -> MessageQueue {
        MessageQueue { ring: None }
    }

    /// The wrapped ring handle, if this queue has one (none for the
    /// no-op queue).
    pub fn ring(&self) -> Option<&ShmBroadcast> {
        self.ring.as_ref()
    }

    /// Frames the raw `payload` into the ring: one send of the 8-byte
    /// header, one send of the payload (upstream `enqueue`). Blocks
    /// under backpressure until the whole frame is published. On the
    /// no-op queue this is a discard and `Ok(())` (upstream:
    /// "world_size == 1 时没人收，直接丢弃").
    pub fn enqueue(&mut self, payload: &[u8]) -> Result<(), ShmError> {
        let ring = match &mut self.ring {
            // world_size == 1: nobody receives — drop it.
            None => return Ok(()),
            Some(ring) => ring,
        };
        ring.send(&(payload.len() as u64).to_le_bytes())?;
        ring.send(payload)?;
        Ok(())
    }

    /// Blocks for the next complete message and returns its payload
    /// (upstream `dequeue`: read the 8-byte `<Q` header, then exactly
    /// that many payload bytes). Errors on the no-op queue.
    pub fn dequeue(&mut self) -> Result<Vec<u8>, ShmError> {
        let ring = self.ring.as_mut().ok_or(ShmError::NoopQueue)?;
        let mut header = [0u8; MSG_HEADER_LEN];
        ring.recv_into(&mut header, MSG_HEADER_LEN)?;
        let announced = u64::from_le_bytes(header);
        let len = usize::try_from(announced).map_err(|_| {
            ShmError::Frame(format!("announced length {announced} overflows usize"))
        })?;
        ring.recv(len)
    }

    /// Blocks for the next complete message and copies it into `buf`,
    /// returning its length. Fails with [`ShmError::BufferTooSmall`]
    /// *before* reading the payload when the message is longer than
    /// `buf` (the framing-level counterpart of the ring's `recv_into`
    /// validation). Errors on the no-op queue.
    pub fn dequeue_into(&mut self, buf: &mut [u8]) -> Result<usize, ShmError> {
        let ring = self.ring.as_mut().ok_or(ShmError::NoopQueue)?;
        let mut header = [0u8; MSG_HEADER_LEN];
        ring.recv_into(&mut header, MSG_HEADER_LEN)?;
        let announced = u64::from_le_bytes(header);
        let len = usize::try_from(announced).map_err(|_| {
            ShmError::Frame(format!("announced length {announced} overflows usize"))
        })?;
        if len > buf.len() {
            return Err(ShmError::BufferTooSmall {
                need: len,
                have: buf.len(),
            });
        }
        ring.recv_into(&mut buf[..len], len)?;
        Ok(len)
    }

    /// Removes the `/dev/shm` entry once every rank has attached
    /// (delegates to [`ShmBroadcast::unlink`]; no-op for the no-op
    /// queue and for reader handles).
    pub fn unlink(&mut self) -> Result<(), ShmError> {
        match &mut self.ring {
            Some(ring) => ring.unlink(),
            None => Ok(()),
        }
    }
}

impl std::fmt::Debug for MessageQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.ring {
            Some(ring) => f.debug_tuple("MessageQueue").field(ring).finish(),
            None => f.debug_tuple("MessageQueue").field(&"noop").finish(),
        }
    }
}
