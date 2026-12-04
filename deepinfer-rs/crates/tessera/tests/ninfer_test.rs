//! NInfer sidecar lifecycle goldens, run against the mock
//! ninfer-serve binary (built automatically for this test target):
//! spawn with an auto-picked loopback port, wait for `/health`, drive
//! both request modes of the OpenAI surface, and verify teardown.
//! This pins the *process contract* the real `ninfer-serve` must
//! satisfy (positional artifact, `--model-id`, `{"status":"ok"}`).

use deepinfer_tessera::ninfer::{default_model_id, NinferServe, NinferServeOptions};
use std::time::Duration;

fn options() -> NinferServeOptions {
    let mut opts = NinferServeOptions::new(
        env!("CARGO_BIN_EXE_mock-ninfer-serve"),
        "models/qwen3_8_27b.ninfer",
    );
    opts.ready_timeout = Duration::from_secs(30);
    opts
}

#[test]
fn model_id_defaults_to_artifact_stem() {
    assert_eq!(default_model_id("models/qwen3_8_27b.ninfer"), "qwen3_8_27b");
    assert_eq!(default_model_id("glm53.ninfer"), "glm53");
    assert_eq!(default_model_id("dir/.ninfer"), "ninfer");
}

#[test]
fn spawns_becomes_healthy_and_answers() {
    let mut serve = NinferServe::spawn(&options()).unwrap();
    serve.health().unwrap();
    assert!(!serve.has_exited());
    let body = r#"{"model":"qwen3_8_27b","messages":[{"role":"user","content":"hi"}]}"#;
    let answer = serve.chat(body).unwrap();
    assert!(
        answer.contains("mock ninfer completion from qwen3_8_27b"),
        "{answer}"
    );
    // The artifact stem is the advertised model id (the proxy key).
    assert_eq!(serve.model(), "qwen3_8_27b");
}

#[test]
fn model_id_override_is_honored() {
    let mut opts = options();
    opts.model_id = Some("alias".to_string());
    let serve = NinferServe::spawn(&opts).unwrap();
    assert_eq!(serve.model(), "alias");
    let body = r#"{"model":"alias","messages":[{"role":"user","content":"hi"}]}"#;
    let answer = serve.chat(body).unwrap();
    assert!(
        answer.contains("mock ninfer completion from alias"),
        "{answer}"
    );
}

#[test]
fn streams_sse_events() {
    let serve = NinferServe::spawn(&options()).unwrap();
    let body =
        r#"{"model":"qwen3_8_27b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let mut events = Vec::new();
    serve
        .chat_stream(body, |payload| events.push(payload.to_string()))
        .unwrap();
    let joined = events.join("\n");
    assert!(joined.contains("mock "), "{events:?}");
    assert!(joined.contains("ninfer "), "{events:?}");
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(events.len(), 4);
}

#[test]
fn explicit_port_is_honored() {
    let probe = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let mut opts = options();
    opts.port = Some(port);
    let mut serve = NinferServe::spawn(&opts).unwrap();
    assert_eq!(serve.port, port);
    serve.health().unwrap();
}

#[test]
fn dead_binary_is_spawn_error() {
    let opts = NinferServeOptions::new("/nonexistent/ninfer-serve", "x.ninfer");
    let err = NinferServe::spawn(&opts).unwrap_err();
    assert!(err.to_string().contains("spawn"), "{err}");
}

#[test]
fn kill_is_final_and_idempotent() {
    let mut serve = NinferServe::spawn(&options()).unwrap();
    serve.kill();
    serve.kill();
    assert!(serve.has_exited());
    assert!(serve.health().is_err());
}

#[test]
fn dropping_the_sidecar_kills_it() {
    let child;
    {
        let serve = NinferServe::spawn(&options()).unwrap();
        child = serve.child_pid();
    }
    let status = std::process::Command::new("kill")
        .arg("-0")
        .arg(child.to_string())
        .status();
    assert!(status.map(|s| !s.success()).unwrap_or(true));
}
