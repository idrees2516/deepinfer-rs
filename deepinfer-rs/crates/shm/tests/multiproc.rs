//! Multi-process broadcast test — the port of upstream's 4-process gloo
//! test (`tests/distributed/test_shm_broadcast.py::test_shm_broadcast`,
//! commit `7008148`): one writer process and two reader children share
//! one POSIX segment and a seeded battery of messages (upstream: 4 gloo
//! ranks × ~400 MB; scaled here to 3 processes × a few MB of Philox
//! bytes for the <30 s suite budget).
//!
//! Upstream's `ProcessGroup` handshake (broadcasting the segment name,
//! the attach barrier) is replaced by a file-marker handshake under the
//! system temp dir: spawned children cannot inherit an fd or a handle,
//! exactly the constraint the upstream docstring gives for its
//! name-based protocol. The test binary re-executes itself
//! (`std::env::current_exe()` + `std::process::Command`) with
//! `DEEPINFER_SHM_TEST_CHILD` selecting the child role, so it runs as
//! one plain `#[test]`; the parent asserts the children's exit codes.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deepinfer_core::rng::Philox;
use deepinfer_shm::MessageQueue;

/// Env switch selecting the child role (`writer` | `reader`).
const ROLE_VAR: &str = "DEEPINFER_SHM_TEST_CHILD";
/// Env-carried segment name (the "broadcast name" of the handshake).
const NAME_VAR: &str = "DEEPINFER_SHM_TEST_NAME";
/// Env-carried battery seed (fixed — the suite is deterministic).
const SEED_VAR: &str = "DEEPINFER_SHM_TEST_SEED";
/// Env-carried reader rank.
const RANK_VAR: &str = "DEEPINFER_SHM_TEST_RANK";

/// The single test of this binary (re-exec filters `--exact` to it).
const TEST: &str = "four_process_broadcast_mirrors_upstream_gloo_test";
/// 1 writer + 2 readers (upstream: 1 writer + 3 readers).
const WORLD: usize = 3;
/// Upstream: 10_000 messages; scaled to keep the suite fast (still >= 100).
const N_MESSAGES: usize = 120;
/// Message sizes 0..40 KiB, as in the in-process battery.
const MAX_LEN: usize = 40 * 1024;
/// Upstream test seed is drawn at random for reproducibility printing;
/// this port pins it (house contract: deterministic tests).
const SEED: u64 = 7008149;
/// Upstream requests a 100 KB ring; the ring rounds it up to 128 KiB.
const REQUESTED: usize = 100 * 1024;
const RING: usize = 128 * 1024;
/// Generous overall budget (the exchange itself takes well under a
/// second; this only guards against a hang spinning forever).
const TIMEOUT: Duration = Duration::from_secs(30);

#[test]
fn four_process_broadcast_mirrors_upstream_gloo_test() {
    match std::env::var(ROLE_VAR).as_deref() {
        Ok("writer") => writer_child(),
        Ok("reader") => reader_child(),
        _ => parent_drives_children(),
    }
}

// ---------------------------------------------------------------------
// the parent: spawn, wait, assert exit codes, clean up /dev/shm
// ---------------------------------------------------------------------

fn parent_drives_children() {
    let name = format!(
        "/deepinfer_shmtest_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos()
    );
    // The cleanup guard runs on *every* path out of the test (success,
    // child failure, timeout): markers plus a best-effort removal of the
    // /dev/shm entry — the test-side mirror of the crate's own Drop
    // fallback, so a failed run cannot leak kernel objects.
    let mut cleanup = Cleanup {
        name: name.clone(),
        markers: Vec::new(),
    };
    for rank in 0..WORLD {
        cleanup.markers.push(marker(&name, &role_tag(rank)));
    }
    let entry = dev_shm_path(&name);

    let exe = std::env::current_exe().expect("current_exe");
    let spawn = |role: &str, rank: usize| {
        Command::new(&exe)
            .arg("--exact")
            .arg(TEST)
            .env(ROLE_VAR, role)
            .env(NAME_VAR, &name)
            .env(SEED_VAR, SEED.to_string())
            .env(RANK_VAR, rank.to_string())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {role} child: {e}"))
    };

    let mut writer = spawn("writer", 0);
    let mut readers = [spawn("reader", 1), spawn("reader", 2)];

    let deadline = Instant::now() + TIMEOUT;
    wait_child(&mut writer, "writer child", deadline);
    for (i, r) in readers.iter_mut().enumerate() {
        wait_child(r, &format!("reader {} child", i + 1), deadline);
    }

    assert!(
        !entry.exists(),
        "the /dev/shm entry {entry:?} leaked (rank 0 must have unlinked it)"
    );
}

fn wait_child(child: &mut Child, label: &str, deadline: Instant) {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                assert!(status.success(), "{label} exited with {status}");
                return;
            }
            Ok(None) => {
                assert!(
                    Instant::now() < deadline,
                    "{label} timed out (a peer likely died mid-stream; \
                     the ring spins forever — see the upstream hazard note)"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("{label} wait failed: {e}"),
        }
    }
}

/// Removes the handshake markers and the /dev/shm entry on drop.
struct Cleanup {
    name: String,
    markers: Vec<PathBuf>,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        for m in &self.markers {
            let _ = std::fs::remove_file(m);
        }
        // For a tmpfs-backed /dev/shm this remove_file *is* shm_unlink;
        // ENOENT (the writer already unlinked) is the expected case, so
        // the error is ignored (best-effort, like the crate's Drop).
        let _ = std::fs::remove_file(dev_shm_path(&self.name));
    }
}

// ---------------------------------------------------------------------
// the children
// ---------------------------------------------------------------------

/// Rank 0 (the writer): create the segment, signal readiness, wait for
/// every reader to attach, unlink the name, then stream the battery.
fn writer_child() {
    let name = child_name();
    let mut mq = MessageQueue::create(&name, WORLD, REQUESTED)
        .unwrap_or_else(|e| panic!("writer: create {name}: {e}"));
    assert_eq!(mq.ring().expect("writer ring").buf_size(), RING);

    // upstream: rank 0 broadcasts the segment name over the ProcessGroup
    // once its ShmBroadcast ctor has run; the marker is this port's
    // out-of-band channel.
    std::fs::write(marker(&name, "writer"), b"")
        .unwrap_or_else(|e| panic!("writer: ready marker: {e}"));
    for rank in 1..WORLD {
        wait_for(&marker(&name, &format!("reader{rank}")));
    }

    // The whole group has attached → unlink the name now, so a later
    // SIGKILL of any child cannot leak the /dev/shm entry (upstream's
    // `finally: ring.unlink_name()` before any data flows).
    mq.unlink()
        .unwrap_or_else(|e| panic!("writer: unlink: {e}"));

    for (i, msg) in battery().iter().enumerate() {
        mq.enqueue(msg)
            .unwrap_or_else(|e| panic!("writer: enqueue {i}: {e}"));
    }
}

/// Reader `rank`: wait for the segment to exist, attach, signal
/// attachment, then verify byte equality of the whole battery.
fn reader_child() {
    let rank: usize = std::env::var(RANK_VAR)
        .unwrap_or_else(|e| panic!("reader: rank env: {e}"))
        .parse()
        .unwrap_or_else(|e| panic!("reader: rank parse: {e}"));
    assert!(
        (1..WORLD).contains(&rank),
        "reader: rank {rank} out of range"
    );
    let name = child_name();

    wait_for(&marker(&name, "writer"));
    // attaching earlier than the create above would be an error
    // (ShmError::AttachFailed) — the marker handshake enforces the
    // upstream ordering.
    let mut mq = MessageQueue::attach(&name, rank, WORLD, REQUESTED)
        .unwrap_or_else(|e| panic!("reader {rank}: attach: {e}"));
    assert_eq!(mq.ring().expect("reader ring").buf_size(), RING);
    std::fs::write(marker(&name, &format!("reader{rank}")), b"")
        .unwrap_or_else(|e| panic!("reader {rank}: attached marker: {e}"));

    for (i, expected) in battery().iter().enumerate() {
        let got = mq
            .dequeue()
            .unwrap_or_else(|e| panic!("reader {rank}: dequeue {i}: {e}"));
        assert_eq!(got, *expected, "reader {rank}: message {i} mismatch");
    }
}

// ---------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------

fn child_name() -> String {
    std::env::var(NAME_VAR).unwrap_or_else(|e| panic!("child: name env: {e}"))
}

fn role_tag(rank: usize) -> String {
    if rank == 0 {
        "writer".to_string()
    } else {
        format!("reader{rank}")
    }
}

fn marker(name: &str, tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "deepinfer-shm-multiproc-{}-{tag}.mk",
        name.trim_start_matches('/')
    ))
}

fn dev_shm_path(name: &str) -> PathBuf {
    Path::new("/dev/shm").join(name.trim_start_matches('/'))
}

fn wait_for(path: &Path) {
    let deadline = Instant::now() + TIMEOUT;
    while !path.exists() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for handshake marker {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The seeded battery shared by all ranks (both sides regenerate the
/// identical bytes from `SEED` — the port of upstream `get_arrays(n,
/// seed)`): sizes from one Philox stream, message `i` from stream `i+1`.
fn battery() -> Vec<Vec<u8>> {
    let mut size_rng = Philox::new(SEED, u64::from(u32::MAX));
    (0..N_MESSAGES)
        .map(|i| {
            let len = size_rng.uniform_usize(0, MAX_LEN);
            let mut rng = Philox::new(SEED, i as u64 + 1);
            let mut out = vec![0u8; len];
            for chunk in out.chunks_mut(4) {
                let v = rng.next_u32();
                for (j, b) in chunk.iter_mut().enumerate() {
                    *b = (v >> (8 * j)) as u8;
                }
            }
            out
        })
        .collect()
}
