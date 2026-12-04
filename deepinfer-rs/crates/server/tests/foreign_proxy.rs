//! Foreign-engine proxy route tests: boot the real server with the
//! NInfer sidecar (the zero-model mock binary from
//! `deepinfer-tessera`, built on demand) and with an attached
//! OpenAI-compatible endpoint, then drive the proxying rules
//! end-to-end — model-matched routing, native passthrough, streaming
//! relay, streaming via compat, and config validation.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::Duration;

use deepinfer_core::tokenizer::{ByteTokenizer, Tokenizer};
use deepinfer_runtime::{DeepSeekModel, ModelConfig};
use deepinfer_server::config::{CompatConfig, NinferConfig, ServerConfig};
use deepinfer_server::engine::CpuTokenEngine;
use deepinfer_server::metrics;
use deepinfer_server::Server;

/// The mock ninfer binary, built on demand.
fn mock_binary() -> Option<PathBuf> {
    let bin =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/mock-ninfer-serve");
    if bin.exists() {
        return Some(bin);
    }
    let built = Command::new(env!("CARGO"))
        .args([
            "build",
            "-p",
            "deepinfer-tessera",
            "--bin",
            "mock-ninfer-serve",
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    (built && bin.exists()).then_some(bin)
}

fn base_config() -> ServerConfig {
    ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        request_timeout_secs: 30,
        max_tokens_cap: 64,
        ..ServerConfig::default()
    }
}

fn tiny_engine_parts() -> (Box<CpuTokenEngine>, Box<dyn Tokenizer>, u32, Vec<Vec<u8>>) {
    let mut model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let tok: Box<dyn Tokenizer> = Box::new(ByteTokenizer::new(0).unwrap());
    let eos = 0u32;
    let vocab_bytes = DeepSeekModel::vocab_bytes_from_tokenizer(tok.as_ref(), eos).unwrap();
    model.set_vocab_bytes(vocab_bytes.clone());
    (Box::new(CpuTokenEngine::new(model)), tok, eos, vocab_bytes)
}

struct TestServer {
    server: Option<Server>,
    port: u16,
    child: Option<Child>,
}

impl TestServer {
    fn start(mutate: impl FnOnce(ServerConfig) -> ServerConfig) -> Option<TestServer> {
        let cfg = mutate(base_config());
        cfg.validate().unwrap();
        let (engine, tok, eos, vocab_bytes) = tiny_engine_parts();
        let server = Server::start(
            cfg,
            engine,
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
            child: None,
        })
    }

    fn connect(&self) -> TcpStream {
        TcpStream::connect(("127.0.0.1", self.port)).expect("connect")
    }

    fn stop(&mut self) {
        if let Some(s) = self.server.take() {
            s.shutdown();
        }
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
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

/// Spawns the mock ninfer engine standalone on a free loopback port
/// (the compat leg attaches to a *running* engine, so the test owns
/// the process), returning it with the bound port.
fn spawn_mock_engine(binary: &PathBuf) -> Option<(Child, u16)> {
    let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let child = Command::new(binary)
        .arg("models/qwen3_8_27b.ninfer")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .spawn()
        .expect("spawn mock");
    // Wait for the listener (bounded).
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while std::time::Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Some((child, port));
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let mut child = child;
    let _ = child.kill();
    None
}

#[test]
fn ninfer_model_matched_requests_proxy() {
    let Some(mock) = mock_binary() else {
        eprintln!("skipping: mock ninfer binary not buildable");
        return;
    };
    let Some(mut ts) = TestServer::start(|cfg| ServerConfig {
        ninfer: Some(NinferConfig {
            binary: mock.display().to_string(),
            artifact: "models/qwen3_8_27b.ninfer".to_string(),
            ready_timeout_secs: 30,
            ..NinferConfig::default()
        }),
        ..cfg
    }) else {
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"qwen3_8_27b","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains("mock ninfer completion from qwen3_8_27b"),
        "{body}"
    );
    ts.stop();
}

#[test]
fn ninfer_native_model_requests_stay_native() {
    let Some(mock) = mock_binary() else {
        eprintln!("skipping: mock ninfer binary not buildable");
        return;
    };
    let Some(mut ts) = TestServer::start(|cfg| ServerConfig {
        ninfer: Some(NinferConfig {
            binary: mock.display().to_string(),
            artifact: "models/qwen3_8_27b.ninfer".to_string(),
            ready_timeout_secs: 30,
            ..NinferConfig::default()
        }),
        ..cfg
    }) else {
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"deepinfer-rs","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(!body.contains("mock ninfer"), "{body}");
    assert!(body.contains("choices"), "{body}");
    ts.stop();
}

#[test]
fn ninfer_streaming_relay() {
    let Some(mock) = mock_binary() else {
        eprintln!("skipping: mock ninfer binary not buildable");
        return;
    };
    let Some(mut ts) = TestServer::start(|cfg| ServerConfig {
        ninfer: Some(NinferConfig {
            binary: mock.display().to_string(),
            artifact: "models/qwen3_8_27b.ninfer".to_string(),
            ready_timeout_secs: 30,
            ..NinferConfig::default()
        }),
        ..cfg
    }) else {
        return;
    };
    let mut stream = ts.connect();
    let body =
        r#"{"model":"qwen3_8_27b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        &mut stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .expect("write");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read");
    assert!(raw.contains("text/event-stream"), "{raw}");
    let chunks = raw.matches("\"object\":\"chat.completion.chunk\"").count();
    assert_eq!(chunks, 3, "{raw}");
    assert!(raw.contains("data: [DONE]"), "{raw}");
    ts.stop();
}

#[test]
fn compat_endpoint_proxies_by_model() {
    let Some(mock) = mock_binary() else {
        eprintln!("skipping: mock ninfer binary not buildable");
        return;
    };
    let Some((child, port)) = spawn_mock_engine(&mock) else {
        panic!("mock engine never became healthy");
    };
    let Some(mut ts) = TestServer::start(|cfg| ServerConfig {
        compat: Some(CompatConfig {
            host: "127.0.0.1".to_string(),
            port,
            model: "qwen3_8_27b".to_string(),
            route_all: false,
        }),
        ..cfg
    }) else {
        let mut child = child;
        let _ = child.kill();
        return;
    };
    ts.child = Some(child);
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"qwen3_8_27b","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains("mock ninfer completion from qwen3_8_27b"),
        "{body}"
    );
    // A different model name stays native (the endpoint is not
    // route_all).
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"deepinfer-rs","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 200, "{body}");
    assert!(!body.contains("mock ninfer"), "{body}");
    ts.stop();
}

#[test]
fn compat_bad_endpoint_is_a_502_not_a_crash() {
    // The endpoint points at a closed port: model-matched requests
    // surface as 502 in the OpenAI error shape.
    let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let Some(mut ts) = TestServer::start(|cfg| ServerConfig {
        compat: Some(CompatConfig {
            host: "127.0.0.1".to_string(),
            port,
            model: "ghost-model".to_string(),
            route_all: false,
        }),
        ..cfg
    }) else {
        return;
    };
    let (status, body) = post(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"ghost-model","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(status, 502, "{body}");
    assert!(body.contains("openai_compat_bad_gateway"), "{body}");
    ts.stop();
}

#[test]
fn ninfer_config_validation() {
    // Bad spec spelling rejected at config time.
    let mut cfg = base_config();
    cfg.ninfer = Some(NinferConfig {
        spec: Some("eagle".to_string()),
        artifact: "x.ninfer".to_string(),
        ..NinferConfig::default()
    });
    assert!(cfg.validate().is_err());
    // Draft tokens out of range rejected.
    cfg.ninfer = Some(NinferConfig {
        draft_tokens: Some(999),
        artifact: "x.ninfer".to_string(),
        ..NinferConfig::default()
    });
    assert!(cfg.validate().is_err());
    // Every real backend spelling accepted.
    for spec in ["mtp", "dflash", "dflash2", "dspark"] {
        cfg.ninfer = Some(NinferConfig {
            spec: Some(spec.to_string()),
            artifact: "x.ninfer".to_string(),
            ..NinferConfig::default()
        });
        assert!(cfg.validate().is_ok(), "{spec}");
    }
    // Missing artifact rejected.
    let json = deepinfer_core::json::Json::parse("{}").unwrap();
    assert!(NinferConfig::from_json(&json).is_err());
}

#[test]
fn compat_config_validation() {
    let parse =
        |text: &str| CompatConfig::from_json(&deepinfer_core::json::Json::parse(text).unwrap());
    assert!(parse("{\"host\":\"h\",\"port\":0,\"model\":\"m\"}").is_err());
    assert!(parse("{\"host\":\"\",\"port\":1,\"model\":\"m\"}").is_err());
    assert!(parse("{\"host\":\"h\",\"port\":1,\"model\":\"\"}").is_err());
    assert!(parse("{\"host\":\"h\",\"port\":1,\"model\":\"m\"}").is_ok());
    assert!(parse("{\"host\":\"h\",\"port\":1}").is_err());
}
