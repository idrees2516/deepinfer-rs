//! Sidecar lifecycle goldens, run against the mock tessera-serve
//! binary (built automatically for this test target): spawn with an
//! auto-picked loopback port, wait for `/health`, drive both request
//! modes of the OpenAI surface, and verify teardown. This pins the
//! *process contract* the real `tessera-serve` must satisfy.

use deepinfer_tessera::sidecar::{TesseraServe, TesseraServeOptions};
use std::time::Duration;

fn options() -> TesseraServeOptions {
    let mut opts = TesseraServeOptions::new(env!("CARGO_BIN_EXE_mock-tessera-serve"), "qwen3-0.6b");
    opts.ready_timeout = Duration::from_secs(30);
    opts
}

#[test]
fn spawns_becomes_healthy_and_answers() {
    let mut serve = TesseraServe::spawn(&options()).unwrap();
    // Ready on spawn return; a second probe stays healthy.
    serve.health().unwrap();
    assert!(!serve.has_exited());
    let body = r#"{"model":"qwen3-0.6b","messages":[{"role":"user","content":"hi"}]}"#;
    let answer = serve.chat(body).unwrap();
    assert!(
        answer.contains("mock completion from qwen3-0.6b"),
        "{answer}"
    );
    // The configured model round-trips.
    assert_eq!(serve.model(), "qwen3-0.6b");
}

#[test]
fn streams_sse_events() {
    let serve = TesseraServe::spawn(&options()).unwrap();
    let body =
        r#"{"model":"qwen3-0.6b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let mut events = Vec::new();
    serve
        .chat_stream(body, |payload| events.push(payload.to_string()))
        .unwrap();
    // The mocked delta stream spells "mock stream from" one chunk at a
    // time, then the OpenAI `[DONE]` sentinel.
    let joined = events.join("\n");
    assert!(joined.contains("mock "), "{events:?}");
    assert!(joined.contains("stream "), "{events:?}");
    assert!(joined.contains("from "), "{events:?}");
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(events.len(), 4);
}

#[test]
fn explicit_port_is_honored() {
    // Probe a free port first so the test never collides.
    let probe = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let mut opts = options();
    opts.port = Some(port);
    let mut serve = TesseraServe::spawn(&opts).unwrap();
    assert_eq!(serve.port, port);
    serve.health().unwrap();
}

#[test]
fn dead_binary_is_spawn_error() {
    let opts = TesseraServeOptions::new("/nonexistent/tessera-serve", "x");
    let err = TesseraServe::spawn(&opts).unwrap_err();
    assert!(err.to_string().contains("spawn"), "{err}");
}

#[test]
fn kill_is_final_and_idempotent() {
    let mut serve = TesseraServe::spawn(&options()).unwrap();
    serve.kill();
    serve.kill();
    assert!(serve.has_exited());
    // After the kill the child is gone: further calls surface it.
    assert!(serve.health().is_err());
}

#[test]
fn dropping_the_sidecar_kills_it() {
    let child;
    {
        let serve = TesseraServe::spawn(&options()).unwrap();
        child = serve.child_pid();
    }
    // The kill on drop reaps the child: it must be gone.
    let status = std::process::Command::new("kill")
        .arg("-0")
        .arg(child.to_string())
        .status();
    // `kill -0` fails once the process is reaped (our child, not a
    // zombie: Drop waits for it).
    assert!(status.map(|s| !s.success()).unwrap_or(true));
}
