//! Tessera proxy route tests: boot the real server with a configured
//! tessera sidecar (the zero-model mock binary from
//! `deepinfer-tessera`, built on demand) and drive the proxying rules
//! end-to-end — model-matched routing, native passthrough, streaming
//! relay and startup failure.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use deepinfer_core::tokenizer::{ByteTokenizer, Tokenizer};
use deepinfer_runtime::{DeepSeekModel, ModelConfig};
use deepinfer_server::config::{ServerConfig, TesseraConfig};
use deepinfer_server::engine::CpuTokenEngine;
use deepinfer_server::metrics;
use deepinfer_server::Server;

/// The mock sidecar binary, built on demand (dev environments run
/// under cargo; the `CARGO` env var carries its path).
fn mock_binary() -> Option<PathBuf> {
    let bin =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/mock-tessera-serve");
    if bin.exists() {
        return Some(bin);
    }
    let built = Command::new(env!("CARGO"))
        .args([
            "build",
            "-p",
            "deepinfer-tessera",
            "--bin",
            "mock-tessera-serve",
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    (built && bin.exists()).then_some(bin)
}

struct TestServer {
    server: Option<Server>,
    port: u16,
}

impl TestServer {
    fn start(mutate: impl FnOnce(ServerConfig) -> ServerConfig) -> Option<TestServer> {
        let mock = mock_binary()?;
        let model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
        let tok: Box<dyn Tokenizer> = Box::new(ByteTokenizer::new(0).unwrap());
        let eos = 0u32;
        let vocab_bytes = DeepSeekModel::vocab_bytes_from_tokenizer(tok.as_ref(), eos).unwrap();
        let mut model = model;
        model.set_vocab_bytes(vocab_bytes.clone());
        let cfg = mutate(ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            request_timeout_secs: 30,
            max_tokens_cap: 64,
            tessera: Some(TesseraConfig {
                binary: mock.display().to_string(),
                model: "qwen3-0.6b".to_string(),
                ready_timeout_secs: 30,
                ..TesseraConfig::default()
            }),
            ..ServerConfig::default()
        });
        cfg.validate().unwrap();
        let server = Server::start(
            cfg,
            Box::new(CpuTokenEngine::new(model)),
            tok,
            eos,
            vocab_bytes,
            metrics::shared(),
            "cpu",
            None,
        )
        .expect("server start");
        let port = server.local_addr().port();
        Some(TestServer {
            server: Some(server),
            port,
        })
    }

    fn connect(&self) -> TcpStream {
        TcpStream::connect(("127.0.0.1", self.port)).expect("connect")
    }

    fn stop(&mut self) {
        if let Some(s) = self.server.take() {
            s.shutdown();
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn post(ts: &TestServer, path: &str, body: &str) -> (u16, String) {
    let mut stream = ts.connect();
    write!(
        &mut stream,
        "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    let status = raw
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

fn start_with_route_all(route_all: bool) -> Option<TestServer> {
    TestServer::start(|cfg| ServerConfig {
        tessera: cfg.tessera.map(|mut t| {
            t.route_all = route_all;
            t
        }),
        ..cfg
    })
}

#[test]
fn model_matched_requests_proxy_to_the_sidecar() {
    let Some(mut ts) = start_with_route_all(false) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"qwen3-0.6b","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("mock completion from qwen3-0.6b"), "{body}");
    ts.stop();
}

#[test]
fn native_model_requests_stay_native() {
    let Some(mut ts) = start_with_route_all(false) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"deepinfer-rs","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    // The native tiny engine answers — not the mock's canned text.
    assert!(!body.contains("mock completion"), "{body}");
    assert!(body.contains("choices"), "{body}");
    ts.stop();
}

#[test]
fn route_all_proxies_every_model() {
    let Some(mut ts) = start_with_route_all(true) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"some-other-model","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("mock completion from qwen3-0.6b"), "{body}");
    ts.stop();
}

#[test]
fn streamed_requests_relay_as_sse() {
    let Some(mut ts) = start_with_route_all(false) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let mut stream = ts.connect();
    let body =
        r#"{"model":"qwen3-0.6b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        &mut stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    assert!(raw.contains("200"), "{raw}");
    assert!(raw.contains("text/event-stream"), "{raw}");
    // Every mocked delta relays as its own `data:` event, [DONE] last.
    let chunks = raw.matches("\"object\":\"chat.completion.chunk\"").count();
    assert_eq!(chunks, 3, "{raw}");
    assert!(raw.contains("data: [DONE]"), "{raw}");
    ts.stop();
}

#[test]
fn completions_route_proxies_too() {
    let Some(mut ts) = start_with_route_all(false) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/completions",
        r#"{"model":"qwen3-0.6b","prompt":"hi"}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("mock completion"), "{body}");
    ts.stop();
}

#[test]
fn health_stays_native_with_a_sidecar() {
    let Some(mut ts) = start_with_route_all(true) else {
        eprintln!("skipping: mock sidecar not buildable");
        return;
    };
    let mut stream = ts.connect();
    write!(
        &mut stream,
        "GET /health HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"
    )
    .expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    assert!(raw.contains("200"), "{raw}");
    assert!(raw.contains("status"), "{raw}");
    ts.stop();
}

#[test]
fn a_sidecar_that_never_answers_fails_startup() {
    // A binary that exits immediately on the sidecar CLI shape (no
    // --model flag): the readiness wait must give up, fail
    // `Server::start`, and leave no child behind.
    let mut model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let tok: Box<dyn Tokenizer> = Box::new(ByteTokenizer::new(0).unwrap());
    let eos = 0u32;
    let vocab_bytes = DeepSeekModel::vocab_bytes_from_tokenizer(tok.as_ref(), eos).unwrap();
    model.set_vocab_bytes(vocab_bytes.clone());
    let cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        tessera: Some(TesseraConfig {
            // `sleep --model ...` exits with a usage error at once.
            binary: "/bin/sleep".to_string(),
            model: "qwen3-0.6b".to_string(),
            ready_timeout_secs: 1,
            ..TesseraConfig::default()
        }),
        ..ServerConfig::default()
    };
    cfg.validate().unwrap();
    let started = Server::start(
        cfg,
        Box::new(CpuTokenEngine::new(model)),
        tok,
        eos,
        vocab_bytes,
        metrics::shared(),
        "cpu",
        None,
    );
    match started {
        Err(e) => assert!(e.to_string().contains("tessera"), "{e}"),
        Ok(server) => {
            // Cleanup on the off-chance the binary did answer.
            server.shutdown();
            panic!("startup should have failed");
        }
    }
}

#[test]
fn dead_binary_fails_startup_fast() {
    let mut model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let tok: Box<dyn Tokenizer> = Box::new(ByteTokenizer::new(0).unwrap());
    let eos = 0u32;
    let vocab_bytes = DeepSeekModel::vocab_bytes_from_tokenizer(tok.as_ref(), eos).unwrap();
    model.set_vocab_bytes(vocab_bytes.clone());
    let cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        tessera: Some(TesseraConfig {
            binary: "/nonexistent/tessera-serve".to_string(),
            model: "qwen3-0.6b".to_string(),
            ready_timeout_secs: 1,
            ..TesseraConfig::default()
        }),
        ..ServerConfig::default()
    };
    cfg.validate().unwrap();
    let started = Server::start(
        cfg,
        Box::new(CpuTokenEngine::new(model)),
        tok,
        eos,
        vocab_bytes,
        metrics::shared(),
        "cpu",
        None,
    );
    assert!(started.is_err());
    // Leave the harness time to observe children are gone.
    std::thread::sleep(Duration::from_millis(50));
}
