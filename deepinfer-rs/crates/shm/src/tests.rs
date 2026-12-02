//! In-process test suite — the thread-level mirror of upstream
//! `tests/distributed/test_shm_broadcast.py` (commit `7008148`): a
//! writer thread plus reader threads, each with its own create/attach
//! handle on one segment, exchange seeded batteries (the analogue of
//! upstream's `get_arrays(n, seed)` shared by rank 0 and the readers —
//! every side regenerates the identical bytes from the same Philox
//! seed, so no expected data ever crosses a channel).
//!
//! House contract: CPU-only, deterministic (fixed seeds), no sleeps
//! except the backpressure test's single stall window, and no
//! `#[should_panic]`s. The true multi-process counterpart of upstream's
//! 4-rank gloo test is `tests/multiproc.rs`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use deepinfer_core::prop::prop;
use deepinfer_core::rng::Philox;

use crate::{
    decode_msg, encode_msg, round_up_pow2, MessageQueue, ShmBroadcast, ShmError, MIN_BUF_SIZE,
    MSG_HEADER_LEN,
};

// ---------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------

/// A globally unique segment name (`pid` + nanotime, the upstream
/// `/deepinfer_bcst_<pid>_<uuid>` convention without the uuid crate).
fn unique_name(tag: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after the Unix epoch")
        .as_nanos();
    format!("/deepinfer_shm_{tag}_{}_{}", std::process::id(), nanos)
}

/// Fills `len` bytes from `rng` (little-endian `u32` draws).
fn fill_random(rng: &mut Philox, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(4) {
        let v = rng.next_u32();
        for (j, b) in chunk.iter_mut().enumerate() {
            *b = (v >> (8 * j)) as u8;
        }
    }
    out
}

/// Seeded message battery — the counterpart of upstream `get_arrays(n,
/// seed)`: sizes drawn from one Philox stream, message `i`'s bytes from
/// stream `i + 1`, so the writer and every reader derive the identical
/// `Vec<Vec<u8>>` from `(seed, n, max_len)` alone.
fn battery(seed: u64, n: usize, max_len: usize) -> Vec<Vec<u8>> {
    let mut size_rng = Philox::new(seed, u64::from(u32::MAX));
    (0..n)
        .map(|i| {
            let len = size_rng.uniform_usize(0, max_len);
            fill_random(&mut Philox::new(seed, i as u64 + 1), len)
        })
        .collect()
}

/// Creates a ring as rank 0 plus `world - 1` attached reader handles
/// (every multithreaded test starts with this upstream handshake).
fn ring_trio(tag: &str, world: usize, buf_size: usize) -> (ShmBroadcast, Vec<ShmBroadcast>) {
    let name = unique_name(tag);
    let writer = ShmBroadcast::create(&name, world, buf_size).expect("rank 0 creates the ring");
    let readers = (1..world)
        .map(|r| {
            ShmBroadcast::attach(&name, r, world, buf_size)
                .unwrap_or_else(|e| panic!("reader {r} attaches after create: {e}"))
        })
        .collect();
    (writer, readers)
}

/// Drives one reader handle through `expected`, asserting byte equality.
fn spawn_reader(mut rx: ShmBroadcast, expected: Vec<Vec<u8>>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(rx.recv(exp.len()).unwrap(), *exp, "reader message {i}");
        }
    })
}

/// Drives one writer handle through `msgs`.
fn spawn_writer(mut wx: ShmBroadcast, msgs: Vec<Vec<u8>>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        for (i, m) in msgs.iter().enumerate() {
            wx.send(m)
                .unwrap_or_else(|e| panic!("writer message {i}: {e}"));
        }
    })
}

// ---------------------------------------------------------------------
// framing, pow2 rounding, required_bytes, name validation
// ---------------------------------------------------------------------

#[test]
fn framing_round_trip_property() {
    prop(
        "encode_msg/decode_msg round-trip",
        0x5EED_BCA5,
        64,
        |i, rng| {
            let len = rng.uniform_usize(0, 4096);
            let payload = fill_random(rng, len);
            let framed = encode_msg(&payload);
            // wire format: 8-byte little-endian <Q header + payload
            assert_eq!(framed.len(), MSG_HEADER_LEN + len);
            assert_eq!(
                &framed[..MSG_HEADER_LEN],
                (len as u64).to_le_bytes().as_slice()
            );
            match decode_msg(&framed) {
                Ok(decoded) if decoded == payload => Ok(()),
                Ok(other) => Err(deepinfer_core::Error::internal(format!(
                    "iter {i}: round-trip corrupted a {len}-byte payload (got {})",
                    other.len()
                ))),
                Err(e) => Err(deepinfer_core::Error::internal(format!(
                    "iter {i}: decode of a {len}-byte frame failed: {e}"
                ))),
            }
        },
    );
}

#[test]
fn framing_decode_rejects_malformed_frames() {
    // truncated header
    for short in [0usize, 1, 7] {
        let err = decode_msg(&vec![0u8; short]).unwrap_err();
        assert!(matches!(err, ShmError::Frame(_)), "{short}: {err}");
        assert!(err.to_string().contains("truncated header"), "{err}");
    }
    // truncated payload: 3 of 10 announced bytes present
    let mut framed = encode_msg(b"0123456789");
    framed.truncate(MSG_HEADER_LEN + 3);
    let err = decode_msg(&framed).unwrap_err();
    assert!(matches!(err, ShmError::Frame(_)));
    assert!(err.to_string().contains("truncated payload"), "{err}");
    // trailing bytes after the payload
    let mut framed = encode_msg(b"ab");
    framed.push(b'x');
    let err = decode_msg(&framed).unwrap_err();
    assert!(matches!(err, ShmError::Frame(_)));
    assert!(err.to_string().contains("trailing bytes"), "{err}");
    // a corrupt near-u64::MAX header must be an error, never an
    // overflow panic (checked arithmetic inside decode_msg)
    let mut hostile = vec![0u8; 16];
    hostile[..MSG_HEADER_LEN].copy_from_slice(&u64::MAX.to_le_bytes());
    let err = decode_msg(&hostile).unwrap_err();
    assert!(matches!(err, ShmError::Frame(_)));
    assert!(err.to_string().contains("truncated payload"), "{err}");
    // empty payload round-trips (0-byte messages are legal)
    assert_eq!(decode_msg(&encode_msg(b"")).unwrap(), b"");
}

#[test]
fn round_up_pow2_matches_upstream_formula() {
    // upstream create_from_process_group: 1 << (buffer_size - 1).bit_length()
    // — its own test asks for 100 KB and gets a 128 KB ring.
    assert_eq!(round_up_pow2(100 * 1024).unwrap(), 128 * 1024);
    for b in 1..=8192usize {
        // Python's (b - 1).bit_length()
        let bit_length = if b == 1 {
            0
        } else {
            ((b - 1) as u64).ilog2() + 1
        };
        assert_eq!(round_up_pow2(b).unwrap(), 1usize << bit_length, "b = {b}");
    }
    assert_eq!(round_up_pow2(1).unwrap(), 1);
    assert_eq!(round_up_pow2(2).unwrap(), 2);
    assert_eq!(round_up_pow2(3).unwrap(), 4);
    assert_eq!(round_up_pow2(1usize << 63).unwrap(), 1usize << 63);
    // zero and beyond-usize roundings are errors, never panics
    assert!(round_up_pow2(0).is_err());
    assert!(round_up_pow2(usize::MAX).is_err());
    assert!(round_up_pow2((1usize << 63) + 1).is_err());
}

#[test]
fn required_bytes_layout() {
    // ring data + one 8-byte cursor per rank (upstream required_bytes)
    assert_eq!(ShmBroadcast::required_bytes(1024, 4), 1024 + 4 * 8);
    assert_eq!(
        ShmBroadcast::required_bytes(MIN_BUF_SIZE, 2),
        MIN_BUF_SIZE + 16
    );
    assert_eq!(ShmBroadcast::required_bytes(0, 0), 0);
    // absurd geometry saturates instead of overflowing (no panics on
    // user input); create/attach reject such geometries afterwards.
    assert_eq!(
        ShmBroadcast::required_bytes(usize::MAX, usize::MAX),
        usize::MAX
    );
    assert_eq!(ShmBroadcast::required_bytes(usize::MAX - 8, 1), usize::MAX);
}

#[test]
fn name_validation_rejects_bad_names_before_touching_dev_shm() {
    for bad in ["", "noleading", "/a/b", "/x\0y", "/", "//"] {
        let err = ShmBroadcast::create(bad, 2, 16).unwrap_err();
        assert!(matches!(err, ShmError::InvalidName(_)), "{bad:?}: {err}");
    }
    // the MessageQueue wrapper validates through the same constructor
    let err = MessageQueue::create("no-slash", 2, 16).unwrap_err();
    assert!(matches!(err, ShmError::InvalidName(_)));
}

#[test]
fn geometry_validation_rejects_bad_configs() {
    let name = unique_name("geom");
    // world_size < 2 (upstream: 1 writer + at least 1 reader)
    let err = ShmBroadcast::create(&name, 1, 16).unwrap_err();
    assert!(matches!(err, ShmError::InvalidConfig(_)));
    assert!(err.to_string().contains(">= 2"), "{err}");
    // buf_size must be a power of two >= alignof(max_align_t) = 16
    for bad_buf in [0usize, 8, 15, 24, 100] {
        let err = ShmBroadcast::create(&name, 2, bad_buf).unwrap_err();
        assert!(
            matches!(err, ShmError::InvalidConfig(_)),
            "buf {bad_buf}: {err}"
        );
    }
    // rank 0 must use create(), not attach()
    let err = ShmBroadcast::attach(&name, 0, 2, 16).unwrap_err();
    assert!(matches!(err, ShmError::InvalidConfig(_)));
    assert!(err.to_string().contains("writer"), "{err}");
    // rank out of range for world_size
    for bad_rank in [2usize, 3] {
        let err = ShmBroadcast::attach(&name, bad_rank, 2, 16).unwrap_err();
        assert!(
            matches!(err, ShmError::InvalidConfig(_)),
            "rank {bad_rank}: {err}"
        );
    }
    // every rejection above happened *before* any /dev/shm side effect
    // (upstream ctor comment: validate before shm_open)
    assert!(!std::path::Path::new(&format!("/dev/shm/{}", &name[1..])).exists());
}

// ---------------------------------------------------------------------
// lifecycle
// ---------------------------------------------------------------------

#[test]
fn attach_before_create_errors_descriptively() {
    let name = unique_name("nocreate");
    let err = ShmBroadcast::attach(&name, 1, 2, 16).unwrap_err();
    assert!(matches!(err, ShmError::AttachFailed(_)));
    assert!(err.to_string().contains("after rank 0"), "{err}");
    // the framing wrapper surfaces the same error
    let err = MessageQueue::attach(&name, 1, 2, 16).unwrap_err();
    assert!(matches!(err, ShmError::AttachFailed(_)));
}

#[test]
fn unlink_is_idempotent_and_the_mapping_outlives_the_name() {
    let name = unique_name("unlink");
    let mut writer = ShmBroadcast::create(&name, 2, 64).unwrap();
    let mut reader = ShmBroadcast::attach(&name, 1, 2, 64).unwrap();
    let entry = format!("/dev/shm/{}", &name[1..]);
    assert!(
        std::path::Path::new(&entry).exists(),
        "created entry exists"
    );
    writer.unlink().unwrap(); // group attached → remove the name
    writer.unlink().unwrap(); // idempotent (ENOENT is Ok)
    assert!(
        !std::path::Path::new(&entry).exists(),
        "the /dev/shm name must be gone after unlink"
    );
    // both handles still hold the mapping: the stream keeps flowing
    // (upstream: the segment lives until every process munmaps)
    writer.send(b"still alive").unwrap();
    assert_eq!(reader.recv(11).unwrap(), b"still alive");
}

#[test]
fn attach_rejects_capacity_or_world_mismatch_via_st_size() {
    let name = unique_name("mismatch");
    // creator geometry: buf 64, world 2 → 64 + 2*8 = 80 bytes
    let _writer = ShmBroadcast::create(&name, 2, 64).unwrap();
    // reader claims a bigger capacity: 128 + 16 = 144 > 80
    let err = ShmBroadcast::attach(&name, 1, 2, 128).unwrap_err();
    assert!(matches!(err, ShmError::SegmentTooSmall { .. }), "{err}");
    // reader claims a bigger world: 64 + 3*8 = 88 > 80
    let err = ShmBroadcast::attach(&name, 1, 3, 64).unwrap_err();
    assert_eq!(
        err,
        ShmError::SegmentTooSmall {
            name: name.clone(),
            required: 88,
            actual: 80
        }
    );
    assert!(err.to_string().contains("consistent with"), "{err}");
    // the creator's exact geometry attaches fine
    let reader = ShmBroadcast::attach(&name, 1, 2, 64);
    assert!(reader.is_ok());
}

#[test]
fn role_checks_reject_cross_role_calls() {
    let name = unique_name("roles");
    let mut writer = ShmBroadcast::create(&name, 2, 16).unwrap();
    let mut reader = ShmBroadcast::attach(&name, 1, 2, 16).unwrap();
    // send is writer-only (rank 0)
    let err = reader.send(b"x").unwrap_err();
    assert!(matches!(err, ShmError::NotWriter(_)));
    assert!(err.to_string().contains("rank 1"), "{err}");
    // recv/recv_into are reader-only
    let err = writer.recv(1).unwrap_err();
    assert!(matches!(err, ShmError::NotReader(_)));
    let mut one = [0u8; 1];
    let err = writer.recv_into(&mut one, 1).unwrap_err();
    assert!(matches!(err, ShmError::NotReader(_)));
    // the framing layer inherits both guards
    let name2 = unique_name("rolesmq");
    let mut wq = MessageQueue::create(&name2, 2, 16).unwrap();
    let mut rq = MessageQueue::attach(&name2, 1, 2, 16).unwrap();
    let err = rq.enqueue(b"x").unwrap_err();
    assert!(matches!(err, ShmError::NotWriter(_)));
    let err = wq.dequeue().unwrap_err();
    assert!(matches!(err, ShmError::NotReader(_)));
}

// ---------------------------------------------------------------------
// ring recv_into validation
// ---------------------------------------------------------------------

#[test]
fn recv_into_validates_buffer_before_touching_the_ring() {
    let name = unique_name("recvinto");
    let mut writer = ShmBroadcast::create(&name, 2, 16).unwrap();
    let mut reader = ShmBroadcast::attach(&name, 1, 2, 16).unwrap();
    // nbytes > buffer.len() fails up front (upstream recv_into check)
    let mut small = [0u8; 4];
    let err = reader.recv_into(&mut small, 8).unwrap_err();
    assert_eq!(err, ShmError::BufferTooSmall { need: 8, have: 4 });
    // nbytes == 0 is a no-op, and the rejected call left the stream intact
    reader.recv_into(&mut small, 0).unwrap();
    writer.send(b"payload!").unwrap();
    let mut out = [0u8; 8];
    reader.recv_into(&mut out, 8).unwrap();
    assert_eq!(&out, b"payload!");
}

// ---------------------------------------------------------------------
// in-process multi-thread (writer thread + reader threads, one ring)
// ---------------------------------------------------------------------

#[test]
fn multithread_two_readers_tiny_messages() {
    // 24 messages of 1..5 bytes (70 bytes total) through a 64-byte ring:
    // every message is smaller than max_step; the total crosses one wrap.
    let msgs: Vec<Vec<u8>> = (0..24)
        .map(|i| vec![(i % 251) as u8; (i % 5) + 1])
        .collect();
    let (writer, readers) = ring_trio("tiny", 3, 64);
    let hs: Vec<_> = readers
        .into_iter()
        .map(|rx| spawn_reader(rx, msgs.clone()))
        .collect();
    let hw = spawn_writer(writer, msgs);
    for h in hs {
        h.join().expect("reader thread panicked");
    }
    hw.join().expect("writer thread panicked");
}

#[test]
fn multithread_wrapping_copies_split_at_buf_end() {
    // sizes chosen so cumulative cursors repeatedly cross 64-byte
    // physical boundaries *inside* a message (wrap-split memcpy path).
    let msgs: Vec<Vec<u8>> = [48usize, 40, 33, 64, 17, 31, 64]
        .into_iter()
        .enumerate()
        .map(|(i, len)| fill_random(&mut Philox::new(0xBA0D_CAFE, i as u64), len))
        .collect();
    assert_eq!(msgs.iter().map(Vec::len).sum::<usize>(), 297);
    let (writer, readers) = ring_trio("wrap", 3, 64);
    let hs: Vec<_> = readers
        .into_iter()
        .map(|rx| spawn_reader(rx, msgs.clone()))
        .collect();
    let hw = spawn_writer(writer, msgs);
    for h in hs {
        h.join().expect("reader thread panicked");
    }
    hw.join().expect("writer thread panicked");
}

#[test]
fn multithread_messages_larger_than_the_ring() {
    // 3x-ring messages force the chunked-publish path (max_step = 64):
    // readers drain concurrently while the giant message streams.
    let msgs: Vec<Vec<u8>> = [384usize, 384, 384, 512]
        .into_iter()
        .enumerate()
        .map(|(i, len)| fill_random(&mut Philox::new(0x51EE_D320, i as u64), len))
        .collect();
    let (writer, readers) = ring_trio("big", 3, 128);
    let hs: Vec<_> = readers
        .into_iter()
        .map(|rx| spawn_reader(rx, msgs.clone()))
        .collect();
    let hw = spawn_writer(writer, msgs);
    for h in hs {
        h.join().expect("reader thread panicked");
    }
    hw.join().expect("writer thread panicked");
}

#[test]
fn multithread_seeded_battery_mirrors_upstream_four_process_test() {
    // Upstream's 4-process gloo test, scaled for this suite: a 100 KB
    // request (→ 128 KiB ring, asserted below) and a seeded battery of
    // >= 100 messages of 0..40 KiB, with both readers asserting byte
    // equality against the writer's bytes regenerated from the seed.
    const N: usize = 160;
    const MAX_LEN: usize = 40 * 1024;
    let seed = 7008149u64;
    let name = unique_name("battery");
    let writer = MessageQueue::create(&name, 3, 100 * 1024).unwrap();
    assert_eq!(writer.ring().unwrap().buf_size(), 128 * 1024);
    let readers: Vec<MessageQueue> = (1..3)
        .map(|r| MessageQueue::attach(&name, r, 3, 100 * 1024).unwrap())
        .collect();
    let msgs = battery(seed, N, MAX_LEN);
    assert!(msgs.len() >= 100);
    assert!(
        msgs.iter().map(Vec::len).sum::<usize>() > 10 * 128 * 1024,
        "the battery must out-stream the ring many times over"
    );

    let hw = {
        let mut writer = writer;
        let msgs = msgs.clone();
        thread::spawn(move || {
            for (i, m) in msgs.iter().enumerate() {
                writer
                    .enqueue(m)
                    .unwrap_or_else(|e| panic!("enqueue {i}: {e}"));
            }
        })
    };
    let hs: Vec<_> = readers
        .into_iter()
        .map(|mut rq| {
            let msgs = msgs.clone();
            thread::spawn(move || {
                for (i, exp) in msgs.iter().enumerate() {
                    assert_eq!(rq.dequeue().unwrap(), *exp, "reader message {i}");
                }
            })
        })
        .collect();
    for h in hs {
        h.join().expect("reader thread panicked");
    }
    hw.join().expect("writer thread panicked");
}

// ---------------------------------------------------------------------
// backpressure
// ---------------------------------------------------------------------

#[test]
fn backpressure_blocks_writer_until_the_reader_catches_up() {
    // A 256-byte message through a 64-byte ring with a stalled reader:
    // the writer may publish at most buf_size bytes (two 32-byte steps)
    // and must then block — written - min_r head[r] >= buf_size — until
    // the reader drains. Finishing while stalled is protocol-impossible,
    // so the check below is deterministic, not timing-dependent.
    let name = unique_name("backpressure");
    let mut writer = ShmBroadcast::create(&name, 2, 64).unwrap();
    let mut reader = ShmBroadcast::attach(&name, 1, 2, 64).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let msg: Vec<u8> = (0..256u32).map(|i| i as u8).collect();

    let writer_done = Arc::clone(&done);
    let payload = msg.clone();
    let hw = thread::spawn(move || {
        writer.send(&payload).unwrap();
        writer_done.store(true, Ordering::SeqCst);
    });

    thread::sleep(Duration::from_millis(150)); // let the writer fill and block
    assert!(
        !done.load(Ordering::SeqCst),
        "writer finished a 4x-ring message while the reader was stalled"
    );
    assert!(
        !hw.is_finished(),
        "writer thread must be parked in the spin"
    );

    // the reader catches up → progress resumes
    assert_eq!(reader.recv(256).unwrap(), msg);
    hw.join().expect("writer thread panicked");
    assert!(done.load(Ordering::SeqCst));
}

// ---------------------------------------------------------------------
// MessageQueue framing behaviors
// ---------------------------------------------------------------------

#[test]
fn noop_queue_discards_sends_and_rejects_reads() {
    // upstream world_size == 1 degenerate queue: no segment, no collective
    let mut q = MessageQueue::noop();
    q.enqueue(b"discarded").unwrap(); // nobody receives — drop it
    q.enqueue(b"").unwrap();
    let mut buf = [0u8; 8];
    assert!(matches!(q.dequeue().unwrap_err(), ShmError::NoopQueue));
    assert!(matches!(
        q.dequeue_into(&mut buf).unwrap_err(),
        ShmError::NoopQueue
    ));
    q.unlink().unwrap(); // no-op for the no-op queue
    assert!(q.ring().is_none());
    let _ = format!("{q:?}"); // Debug renders the noop case
}

#[test]
fn message_queue_round_trips_empty_and_oversized_messages() {
    // framing through a 64-byte ring: the empty message and a 200-byte
    // (3x ring) payload — header and payload are separate ring sends,
    // so the oversized frame streams through in chunks. The writer must
    // run on its own thread: it *blocks* once it fills the ring (208
    // total bytes > 64), exactly the backpressure under test elsewhere.
    let name = unique_name("mqrt");
    let mut wq = MessageQueue::create(&name, 2, 64).unwrap();
    let mut rq = MessageQueue::attach(&name, 1, 2, 64).unwrap();
    let payloads: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"x".to_vec(),
        fill_random(&mut Philox::new(0x00FE_51E0, 0), 200),
    ];
    let expected = payloads.clone();
    let hw = thread::spawn(move || {
        for (i, p) in payloads.iter().enumerate() {
            wq.enqueue(p).unwrap_or_else(|e| panic!("enqueue {i}: {e}"));
        }
    });
    for (i, exp) in expected.iter().enumerate() {
        assert_eq!(rq.dequeue().unwrap(), *exp, "message {i}");
    }
    hw.join().expect("writer thread panicked");
}

#[test]
fn message_queue_dequeue_into_validates_buffer() {
    let name = unique_name("deqi");
    let mut wq = MessageQueue::create(&name, 2, 64).unwrap();
    let mut rq = MessageQueue::attach(&name, 1, 2, 64).unwrap();
    wq.enqueue(b"hello world").unwrap();
    // a short buffer fails before the payload is read (header consumed)
    let mut small = [0u8; 4];
    let err = rq.dequeue_into(&mut small).unwrap_err();
    assert_eq!(err, ShmError::BufferTooSmall { need: 11, have: 4 });
    // success path on a fresh ring (the failed queue is mid-message)
    let name2 = unique_name("deqi2");
    let mut wq2 = MessageQueue::create(&name2, 2, 64).unwrap();
    let mut rq2 = MessageQueue::attach(&name2, 1, 2, 64).unwrap();
    wq2.enqueue(b"hello world").unwrap();
    let mut big = [0u8; 16];
    let n = rq2.dequeue_into(&mut big).unwrap();
    assert_eq!(n, 11);
    assert_eq!(&big[..n], b"hello world");
}
