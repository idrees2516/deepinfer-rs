//! End-to-end server tests: boot the real server on an ephemeral port
//! with the tiny deterministic model and drive it over raw TCP — the
//! same wire path production clients take.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

use deepinfer_core::tokenizer::{ByteTokenizer, Tokenizer};
use deepinfer_runtime::{DeepSeekModel, ModelConfig};
use deepinfer_server::config::ServerConfig;
use deepinfer_server::engine::CpuTokenEngine;
use deepinfer_server::metrics;
use deepinfer_server::Server;

struct TestServer {
    server: Option<Server>,
    port: u16,
}

impl TestServer {
    fn start() -> TestServer {
        Self::start_with(|cfg| cfg)
    }

    /// [`TestServer::start_with`] with a DFlash block drafter attached
    /// to the tiny model (D1: `spec_drafter = block` exercises the
    /// parallel drafting path).
    fn start_block(mutate: impl FnOnce(ServerConfig) -> ServerConfig) -> TestServer {
        let mut model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
        let drafter_cfg = deepinfer_mtp::BlockDrafterConfig {
            hidden: 64,
            vocab: 256,
            draft_layers: 2,
            context_layers: 1,
        };
        let mut rng = deepinfer_core::rng::Philox::new(0xDF1A5, 1);
        model.set_block_drafter(
            deepinfer_mtp::BlockDrafter::from_config(
                &drafter_cfg,
                deepinfer_mtp::BlockKnobs::default(),
                &mut rng,
            )
            .unwrap(),
        );
        Self::start_with_model(model, mutate)
    }

    fn start_with_model(
        model: DeepSeekModel,
        mutate: impl FnOnce(ServerConfig) -> ServerConfig,
    ) -> TestServer {
        let tok: Box<dyn Tokenizer> = Box::new(ByteTokenizer::new(0).unwrap());
        let eos = 0u32;
        let vocab_bytes = DeepSeekModel::vocab_bytes_from_tokenizer(tok.as_ref(), eos).unwrap();
        let mut model = model;
        model.set_vocab_bytes(vocab_bytes.clone());
        let cfg = mutate(ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0, // ephemeral
            request_timeout_secs: 30,
            max_tokens_cap: 64,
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
        TestServer {
            server: Some(server),
            port,
        }
    }

    fn start_with(mutate: impl FnOnce(ServerConfig) -> ServerConfig) -> TestServer {
        let model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
        Self::start_with_model(model, mutate)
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

/// Sends a request and reads the full (Content-Length framed) response.
fn roundtrip(stream: &mut TcpStream, raw: &str) -> String {
    stream.write_all(raw.as_bytes()).expect("write");
    stream.flush().expect("flush");
    read_response(stream)
}

/// Reads one HTTP response off the stream (headers + Content-Length body
/// or chunked until the zero chunk).
fn read_response(stream: &mut TcpStream) -> String {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let mut buf: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    // Headers.
    loop {
        stream.read_exact(&mut byte).expect("header byte");
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n\r\n") {
            break;
        }
        assert!(buf.len() < 64 * 1024, "runaway headers");
    }
    let head = String::from_utf8_lossy(&buf).into_owned();
    let (headers, mut body) = (head.clone(), Vec::new());
    let chunked = headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let content_length: Option<usize> = headers
        .lines()
        .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
        .and_then(|l| l.split(':').nth(1))
        .and_then(|v| v.trim().parse().ok());
    if let Some(n) = content_length {
        body = vec![0u8; n];
        stream.read_exact(&mut body).expect("body");
    } else if chunked {
        // Chunked: parse chunk framing until the 0 chunk.
        loop {
            let mut size_line: Vec<u8> = Vec::new();
            loop {
                stream.read_exact(&mut byte).expect("chunk size byte");
                if byte[0] == b'\n' {
                    break;
                }
                if byte[0] != b'\r' {
                    size_line.push(byte[0]);
                }
            }
            let size = usize::from_str_radix(
                std::str::from_utf8(&size_line).expect("size ascii").trim(),
                16,
            )
            .expect("chunk size");
            if size == 0 {
                // trailing CRLF after the last chunk
                let mut tail = [0u8; 2];
                let _ = stream.read_exact(&mut tail);
                break;
            }
            let mut chunk = vec![0u8; size];
            stream.read_exact(&mut chunk).expect("chunk");
            body.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            stream.read_exact(&mut crlf).expect("chunk crlf");
        }
    }
    format!("{}{}", head, String::from_utf8_lossy(&body))
}

fn post_json(ts: &TestServer, path: &str, body: &str) -> (u16, String) {
    let mut s = ts.connect();
    let raw = format!(
        "POST {} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        path,
        body.len(),
        body
    );
    let resp = roundtrip(&mut s, &raw);
    parse_status_and_body(&resp)
}

fn get(ts: &TestServer, path: &str) -> (u16, String) {
    let mut s = ts.connect();
    let raw = format!(
        "GET {} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
        path
    );
    let resp = roundtrip(&mut s, &raw);
    parse_status_and_body(&resp)
}

fn parse_status_and_body(resp: &str) -> (u16, String) {
    let status: u16 = resp
        .lines()
        .next()
        .and_then(|l| l.split(' ').nth(1))
        .and_then(|c| c.parse().ok())
        .expect("status line");
    let body = resp
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

// ---------------------------------------------------------------------------

#[test]
fn health_and_models_and_metrics() {
    let mut ts = TestServer::start();
    let (code, body) = get(&ts, "/health");
    assert_eq!(code, 200);
    assert!(body.contains("\"status\":\"ok\""));
    assert!(body.contains("\"engine\":\"cpu\""));

    let (code, body) = get(&ts, "/v1/models");
    assert_eq!(code, 200);
    assert!(body.contains("\"object\":\"list\""));
    assert!(body.contains("\"owned_by\":\"deepinfer\""));

    let (code, body) = get(&ts, "/metrics");
    assert_eq!(code, 200);
    assert!(body.contains("deepinfer_build_info{engine=\"cpu\""));
    assert!(body.contains("deepinfer_uptime_seconds"));

    // Unknown route -> 400 (JSON error body).
    let (code, body) = get(&ts, "/nope");
    assert_eq!(code, 400);
    assert!(body.contains("\"error\""));
    ts.stop();
}

#[test]
fn chat_completion_nonstream_roundtrip() {
    let mut ts = TestServer::start();
    let body = r#"{
        "model": "deepinfer-rs",
        "messages": [
            {"role": "system", "content": "You are a test."},
            {"role": "user", "content": "Hello"}
        ],
        "temperature": 0.0,
        "max_tokens": 8,
        "stream": false
    }"#;
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");
    assert!(resp.contains("\"object\":\"chat.completion\""));
    assert!(resp.contains("\"role\":\"assistant\""));
    assert!(resp.contains("\"finish_reason\":\"length\""));
    assert!(resp.contains("\"prompt_tokens\":"));
    assert!(resp.contains("\"completion_tokens\":8"));

    // Determinism: the same request produces identical choices/usage
    // (ids and timestamps differ by design).
    let (code2, resp2) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code2, 200);
    let strip_id = |r: &str| -> String {
        let id = r
            .split("\"id\":\"")
            .nth(1)
            .unwrap_or("")
            .split('"')
            .next()
            .unwrap_or("");
        // ids and timestamps differ by design; everything else must
        // not. Normalize the `created` epoch seconds too (two requests
        // may straddle a second boundary).
        let created = r.split("\"created\":").nth(1).unwrap_or("");
        let created: String = created.chars().take_while(|c| c.is_ascii_digit()).collect();
        r.replace(&format!("\"id\":\"{id}"), "\"id\":\"X\"")
            .replace(&format!("\"created\":{created}"), "\"created\":0")
    };
    assert_eq!(
        strip_id(&resp),
        strip_id(&resp2),
        "greedy decode must be deterministic"
    );
    ts.stop();
}

#[test]
fn chat_completion_matches_offline_generate() {
    // The server's chat output must equal the offline `generate` on the
    // same tokenized prompt (the CPU golden oracle).
    let mut ts = TestServer::start();
    let body = r#"{
        "messages": [{"role": "user", "content": "AB"}],
        "temperature": 0.0,
        "max_tokens": 6
    }"#;
    let (code, body) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{body}");
    let json = deepinfer_core::json::Json::parse(&body).unwrap();
    let content = json
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .expect("content")
        .to_string();

    // Offline: same model + same prompt through the template.
    let model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let messages = vec![deepinfer_server::chat::ChatMessage {
        role: "user".to_string(),
        content: "AB".to_string(),
    }];
    let prompt_text = deepinfer_server::chat::render_chat_template(&messages, true);
    let tok = ByteTokenizer::new(0).unwrap();
    let prompt = tok.encode(&prompt_text).unwrap();
    let env = deepinfer_core::env::Env::default();
    let mut model = model;
    let out = deepinfer_runtime::generate(
        &mut model,
        vec![deepinfer_runtime::GenerateRequest {
            prompt,
            params: deepinfer_sampler::SamplingParams {
                temperature: 0.0,
                max_tokens: 6,
                ..Default::default()
            },
        }],
        0,
        &env,
    )
    .unwrap();
    // The byte tokenizer maps ids 1:1 to bytes; compare via bytes.
    let expected_bytes: Vec<u8> = out[0].tokens.iter().map(|&t| t as u8).collect();
    let expected = String::from_utf8_lossy(&expected_bytes).into_owned();
    assert_eq!(content, expected, "server output must equal generate()");
    ts.stop();
}

#[test]
fn engine_score_sequence_matches_the_model_nll() {
    // E3: the engine-side scoring pass must equal the NLL of the
    // completion under the model's own rows — recomputed independently
    // (a fresh model of the same seed gives bit-identical rows).
    use deepinfer_core::energy::{EnergyHead, NllEnergy};
    use deepinfer_server::engine::{start, ServeTuning};

    let prompt = vec![1u32, 2, 3];
    let completion = vec![4u32, 5, 6];

    // Independent: the model's rows, direct.
    let mut m = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 9).unwrap();
    let out = m.prefill(7, &prompt).unwrap();
    let mut want = NllEnergy.energy(&out, completion[0]).unwrap();
    let rows = m
        .verify_tokens(7, &completion[..completion.len() - 1])
        .unwrap();
    for (j, &tok) in completion[1..].iter().enumerate() {
        want += NllEnergy.energy(&rows[j], tok).unwrap();
    }

    // The engine pass.
    let engine =
        CpuTokenEngine::new(DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 9).unwrap());
    let handle = start(
        engine,
        0,
        deepinfer_scheduler::SchedulerConfig::default(),
        metrics::shared(),
        ServeTuning::PLAIN,
    )
    .unwrap();
    let got = handle.score(&prompt, &completion).unwrap();
    assert!((got - want).abs() < 1e-9, "engine {got} vs model {want}");
    // Determinism: the same score twice.
    let got2 = handle.score(&prompt, &completion).unwrap();
    assert_eq!(got, got2);
    // An empty completion scores exactly 0.
    assert_eq!(handle.score(&prompt, &[]).unwrap(), 0.0);
    handle.shutdown();
}

#[test]
fn ebm_rerank_moves_the_lowest_energy_choice_first() {
    // E3: `n = 2` with `ebm_rerank` — both choices carry `ebm_energy`,
    // and choice 0 has the minimum (the seeded per-choice streams make
    // the two completions differ).
    let mut ts = TestServer::start_with(|cfg| ServerConfig {
        ebm_rerank: true,
        ..cfg
    });
    let body = r#"{
        "messages": [{"role": "user", "content": "qq"}],
        "temperature": 1.5,
        "seed": 7,
        "n": 2,
        "max_tokens": 6
    }"#;
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");
    let json = deepinfer_core::json::Json::parse(&resp).unwrap();
    let choices = json
        .get("choices")
        .and_then(|c| c.as_arr())
        .expect("choices");
    assert_eq!(choices.len(), 2);
    let energy =
        |i: usize| -> Option<f64> { choices[i].get("ebm_energy").and_then(|e| e.as_f64()) };
    let (e0, e1) = (energy(0), energy(1));
    let (e0, e1) = (e0.expect("choice 0 energy"), e1.expect("choice 1 energy"));
    assert!(e0 <= e1, "choice 0 must be the argmin energy ({e0} > {e1})");
    // The rerank series is exposed.
    let mut stream = ts.connect();
    let raw = "GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n";
    stream.write_all(raw.as_bytes()).unwrap();
    let mut text = String::new();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = stream.read_to_string(&mut text);
    assert!(text.contains("deepinfer_ebm_rerank_requests_total"));
    assert!(text.contains("deepinfer_ebm_rerank_choices_total"));
    ts.stop();
}

#[test]
fn energy_telemetry_is_exposed_and_output_neutral() {
    // E1: the per-pass energy lane is pure telemetry — the served
    // output equals plain generation (the parity oracle the whole
    // suite already pins), and the /metrics surface carries the
    // energy series: passes/tokens == 1.0 on plain decoding, below
    // 1.0 once speculation amortizes passes over tokens.
    let mut ts = TestServer::start();
    let body = r#"{
        "messages": [{"role": "user", "content": "ab"}],
        "temperature": 0.0,
        "max_tokens": 5
    }"#;
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");

    let mut stream = ts.connect();
    let raw = "GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n";
    stream.write_all(raw.as_bytes()).unwrap();
    let mut text = String::new();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = stream.read_to_string(&mut text);
    assert!(text.contains("deepinfer_energy_passes_total"));
    assert!(text.contains("deepinfer_energy_tokens_total"));
    assert!(text.contains("deepinfer_energy_units_total"));
    assert!(text.contains("deepinfer_energy_mean_nats"));
    // Plain decoding: exactly one pass per emitted token.
    assert!(text.contains("deepinfer_energy_passes_per_token 1"));
    ts.stop();

    // With speculation every round records one energy pass over its
    // emitted tokens (accepted + bonus), so the ratio never exceeds 1
    // and drops below it as acceptance grows (the random test model
    // accepts near zero, pinning the boundary case of the bound).
    let mut ts = TestServer::start_with(|cfg| ServerConfig {
        spec_draft_len: 4,
        ..cfg
    });
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");
    let mut stream = ts.connect();
    stream.write_all(raw.as_bytes()).unwrap();
    let mut text = String::new();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = stream.read_to_string(&mut text);
    let line = text
        .lines()
        .find(|l| l.starts_with("deepinfer_energy_passes_per_token "))
        .expect("gauge line");
    let v: f64 = line
        .rsplit(' ')
        .next()
        .unwrap()
        .parse()
        .expect("gauge value");
    assert!(v <= 1.0, "a pass never covers more than it emits (got {v})");
    ts.stop();
}

#[test]
fn chat_completion_with_block_drafter_matches_offline_generate() {
    // D1 (DFlash): the parallel block drafter through the same HTTP
    // stack — `spec_drafter = block` on a model that carries the
    // drafter. The greedy parity oracle: streamed content must equal
    // the offline plain `generate` (the verification path is shared
    // with the chain drafter, so block drafting cannot change the
    // output, only the round shape).
    let mut ts = TestServer::start_block(|cfg| ServerConfig {
        spec_draft_len: 4,
        spec_drafter: deepinfer_server::config::SpecDrafterChoice::Block,
        ..cfg
    });
    let body = r#"{
        "messages": [{"role": "user", "content": "xy"}],
        "temperature": 0.0,
        "max_tokens": 10
    }"#;
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");
    let json = deepinfer_core::json::Json::parse(&resp).unwrap();
    let spec_content = json
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .expect("content")
        .to_string();

    // Offline: same model + same prompt through the template.
    let mut model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let drafter_cfg = deepinfer_mtp::BlockDrafterConfig {
        hidden: 64,
        vocab: 256,
        draft_layers: 2,
        context_layers: 1,
    };
    let mut rng = deepinfer_core::rng::Philox::new(0xDF1A5, 1);
    model.set_block_drafter(
        deepinfer_mtp::BlockDrafter::from_config(
            &drafter_cfg,
            deepinfer_mtp::BlockKnobs::default(),
            &mut rng,
        )
        .unwrap(),
    );
    let messages = vec![deepinfer_server::chat::ChatMessage {
        role: "user".to_string(),
        content: "xy".to_string(),
    }];
    let prompt_text = deepinfer_server::chat::render_chat_template(&messages, true);
    let tok = ByteTokenizer::new(0).unwrap();
    let prompt = tok.encode(&prompt_text).unwrap();
    let env = deepinfer_core::env::Env::default();
    let out = deepinfer_runtime::generate(
        &mut model,
        vec![deepinfer_runtime::GenerateRequest {
            prompt,
            params: deepinfer_sampler::SamplingParams {
                temperature: 0.0,
                max_tokens: 10,
                ..Default::default()
            },
        }],
        0,
        &env,
    )
    .unwrap();
    let expected_bytes: Vec<u8> = out[0].tokens.iter().map(|&t| t as u8).collect();
    let expected = String::from_utf8_lossy(&expected_bytes).into_owned();
    assert_eq!(
        spec_content, expected,
        "block-drafter serving output must equal generate()"
    );

    // The block telemetry is exposed on /metrics next to the MTP stats.
    let mut stream = ts.connect();
    let raw = "GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n";
    stream.write_all(raw.as_bytes()).unwrap();
    let mut text = String::new();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = stream.read_to_string(&mut text);
    assert!(
        text.contains("deepinfer_spec_block_rounds_total"),
        "block round series present"
    );
    assert!(
        text.contains("deepinfer_spec_block_mean_acceptance"),
        "block acceptance-length gauge present"
    );
    ts.stop();
}

#[test]
fn chat_completion_with_speculation_matches_offline_generate() {
    // The full HTTP stack with DSpark speculative decoding enabled
    // (draft 4 per step): the streamed content must STILL equal the
    // offline plain `generate` on the same tokenized prompt — the
    // end-to-end parity oracle for speculative serving.
    let mut ts = TestServer::start_with(|cfg| ServerConfig {
        spec_draft_len: 4,
        ..cfg
    });
    let body = r#"{
        "messages": [{"role": "user", "content": "xy"}],
        "temperature": 0.0,
        "max_tokens": 10
    }"#;
    let (code, resp) = post_json(&ts, "/v1/chat/completions", body);
    assert_eq!(code, 200, "{resp}");
    let json = deepinfer_core::json::Json::parse(&resp).unwrap();
    let spec_content = json
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .expect("content")
        .to_string();

    // Offline: same model + same prompt through the template.
    let model = DeepSeekModel::random_init(&ModelConfig::v41_tiny(), 42).unwrap();
    let messages = vec![deepinfer_server::chat::ChatMessage {
        role: "user".to_string(),
        content: "xy".to_string(),
    }];
    let prompt_text = deepinfer_server::chat::render_chat_template(&messages, true);
    let tok = ByteTokenizer::new(0).unwrap();
    let prompt = tok.encode(&prompt_text).unwrap();
    let env = deepinfer_core::env::Env::default();
    let mut model = model;
    let out = deepinfer_runtime::generate(
        &mut model,
        vec![deepinfer_runtime::GenerateRequest {
            prompt,
            params: deepinfer_sampler::SamplingParams {
                temperature: 0.0,
                max_tokens: 10,
                ..Default::default()
            },
        }],
        0,
        &env,
    )
    .unwrap();
    let expected_bytes: Vec<u8> = out[0].tokens.iter().map(|&t| t as u8).collect();
    let expected = String::from_utf8_lossy(&expected_bytes).into_owned();
    assert_eq!(
        spec_content, expected,
        "speculative serving output must equal generate()"
    );

    // The spec metrics are exposed on /metrics.
    let (code, text) = get(&ts, "/metrics");
    assert_eq!(code, 200);
    assert!(
        text.contains("deepinfer_spec_rounds_total"),
        "spec series present"
    );
    assert!(text.contains("deepinfer_spec_draft_tokens_total"));
    // U10: the predicted-acceptance gauge (upstream `7008148`
    // `avg_predicted_accept_rate`) is exposed once spec rounds ran.
    assert!(text.contains("deepinfer_spec_predicted_accept_rate"));
    ts.stop();
}

#[test]
fn chat_completion_stream_sse() {
    let mut ts = TestServer::start();
    let mut s = ts.connect();
    let body = r#"{
        "messages": [{"role": "user", "content": "Stream"}],
        "temperature": 0.0,
        "max_tokens": 4,
        "stream": true,
        "stream_options": {"include_usage": true}
    }"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let resp = roundtrip(&mut s, &raw);
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    assert!(resp.contains("text/event-stream"), "{resp}");
    assert!(resp.contains("chat.completion.chunk"), "{resp}");
    // Role chunk first, then content chunks, finish chunk, usage, DONE.
    let role_pos = resp.find("\"role\":\"assistant\"").expect("role chunk");
    let done_pos = resp.find("data: [DONE]").expect("done marker");
    let finish_pos = resp
        .find("\"finish_reason\":\"length\"")
        .expect("finish chunk");
    assert!(role_pos < finish_pos);
    assert!(finish_pos < done_pos);
    assert!(resp.contains("\"usage\":"), "usage chunk missing: {resp}");
    ts.stop();
}

#[test]
fn completions_endpoint_and_token_prompts() {
    let mut ts = TestServer::start();
    // Text prompt.
    let (code, body) = post_json(
        &ts,
        "/v1/completions",
        r#"{"prompt": "Once", "temperature": 0.0, "max_tokens": 5}"#,
    );
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"object\":\"text_completion\""));
    assert!(body.contains("\"text\":"));

    // Token-id prompt.
    let (code, body) = post_json(
        &ts,
        "/v1/completions",
        r#"{"prompt": [65, 66], "temperature": 0.0, "max_tokens": 3}"#,
    );
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"completion_tokens\":3"));
    ts.stop();
}

#[test]
fn validation_errors() {
    let mut ts = TestServer::start();
    // Missing messages.
    let (code, body) = post_json(&ts, "/v1/chat/completions", r#"{"model":"x"}"#);
    assert_eq!(code, 400);
    assert!(body.contains("messages"));

    // Bad role.
    let (code, _body) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "tool", "content": "x"}]}"#,
    );
    assert_eq!(code, 400);

    // max_tokens over the cap.
    let (code, _) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "x"}], "max_tokens": 100000}"#,
    );
    assert_eq!(code, 400);

    // Invalid JSON.
    let (code, body) = post_json(&ts, "/v1/chat/completions", "{not json");
    assert_eq!(code, 400);
    assert!(body.contains("invalid JSON"));

    // Method not allowed.
    let (code, _) = get(&ts, "/v1/chat/completions");
    assert_eq!(code, 400);
    ts.stop();
}

#[test]
fn api_key_enforcement() {
    let mut ts = TestServer::start_with(|c| ServerConfig {
        api_key: Some("test-key-12345".to_string()),
        ..c
    });
    // No key -> 401.
    let (code, _) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "x"}]}"#,
    );
    assert_eq!(code, 401);
    // Wrong key -> 401.
    let (code, _) = post_json_keyed(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}"#,
        "Bearer wrong",
    );
    assert_eq!(code, 401);
    // Right key -> 200. Health stays open.
    let (code, _) = post_json_keyed(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}"#,
        "Bearer test-key-12345",
    );
    assert_eq!(code, 200);
    let (code, _) = get(&ts, "/health");
    assert_eq!(code, 200);
    ts.stop();
}

fn post_json_keyed(ts: &TestServer, path: &str, body: &str, auth: &str) -> (u16, String) {
    let mut s = ts.connect();
    let raw = format!(
        "POST {} HTTP/1.1\r\nHost: t\r\nAuthorization: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        path,
        auth,
        body.len(),
        body
    );
    let resp = roundtrip(&mut s, &raw);
    parse_status_and_body(&resp)
}

#[test]
fn concurrent_requests_batch() {
    let mut ts = TestServer::start_with(|c| ServerConfig {
        scheduler: deepinfer_scheduler::SchedulerConfig {
            max_running_requests: 8,
            max_batch_tokens: 4096,
            chunked_prefill_size: 512,
            batch_invariant: false,
            zero_overhead_scheduling: true,
        },
        ..c
    });
    let addr = ("127.0.0.1", ts.port);
    let mut handles = Vec::new();
    for i in 0..2 {
        handles.push(std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).expect("connect");
            let body = format!(
                r#"{{"messages": [{{"role": "user", "content": "req {i}"}}], "temperature": 0.0, "max_tokens": 4}}"#
            );
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(raw.as_bytes()).unwrap();
            s.flush().unwrap();
            let resp = read_response(&mut s);
            let (code, body) = parse_status_and_body(&resp);
            assert_eq!(code, 200, "{body}");
            body
        }));
    }
    let bodies: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    // Every request produced a completion with 4 tokens.
    for b in &bodies {
        assert!(b.contains("\"completion_tokens\":4"), "{b}");
        assert!(!b.contains("\"finish_reason\":\"error\""), "{b}");
    }
    let content_of = |b: &str| -> String {
        let j = deepinfer_core::json::Json::parse(b).unwrap();
        j.get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap()
            .to_string()
    };
    assert_eq!(
        content_of(&bodies[0]).len(),
        4,
        "byte tokenizer: 4 tokens = 4 bytes"
    );
    ts.stop();
}

#[test]
fn client_disconnect_aborts_generation() {
    let mut ts = TestServer::start();
    // Open a streaming request and drop the socket after the first
    // chunks arrive; the engine must abort and free the slot.
    let mut s = ts.connect();
    let body = r#"{"messages": [{"role": "user", "content": "x"}], "temperature": 0.0, "max_tokens": 60, "stream": true}"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(raw.as_bytes()).unwrap();
    s.flush().unwrap();
    // Read a little (the SSE head + some chunks).
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut got = [0u8; 512];
    let _ = s.read(&mut got);
    drop(s); // client goes away

    // The abort must register in the metrics within a bounded time.
    let server = ts.server.as_ref().unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while server.metrics().aborted_requests.get() == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        server.metrics().aborted_requests.get() >= 1,
        "abort not registered"
    );
    // And the engine must drain back to zero active requests.
    let deadline = Instant::now() + Duration::from_secs(15);
    while server.metrics().engine_active.get() > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(server.metrics().engine_active.get(), 0, "request leaked");

    // The server keeps serving new requests afterwards.
    let (code, _) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "after"}], "temperature": 0.0, "max_tokens": 2}"#,
    );
    assert_eq!(code, 200);
    ts.stop();
}

#[test]
fn stop_string_truncates_completion() {
    let mut ts = TestServer::start();
    // First: what does the model produce?
    let (code, body) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"messages": [{"role": "user", "content": "S"}], "temperature": 0.0, "max_tokens": 8}"#,
    );
    assert_eq!(code, 200, "{body}");
    let j = deepinfer_core::json::Json::parse(&body).unwrap();
    let full = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap()
        .to_string();
    assert!(full.len() >= 2, "need at least 2 chars to stop on");

    // Stop on the LAST character: the completion must be everything
    // before its first occurrence (OpenAI stop semantics).
    let stop_on = full.chars().last().unwrap().to_string();
    let expected = match full.find(&stop_on) {
        Some(pos) => full[..pos].to_string(),
        None => full.clone(),
    };
    let req = format!(
        r#"{{"messages": [{{"role": "user", "content": "S"}}], "temperature": 0.0, "max_tokens": 8, "stop": {:?}}}"#,
        stop_on
    );
    let (code, body) = post_json(&ts, "/v1/chat/completions", &req);
    assert_eq!(code, 200, "{body}");
    let j = deepinfer_core::json::Json::parse(&body).unwrap();
    let stopped = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap()
        .to_string();
    assert_eq!(
        stopped, expected,
        "stop must truncate at the first match; full={full:?} stop_on={stop_on:?}"
    );
    assert!(body.contains("\"finish_reason\":\"stop\""));
    ts.stop();
}

#[test]
fn oversize_body_rejected() {
    let mut ts = TestServer::start_with(|c| ServerConfig {
        max_body_bytes: 2048,
        ..c
    });
    let big = "x".repeat(4096);
    let body = format!(
        r#"{{"messages": [{{"role": "user", "content": "{}"}}]}}"#,
        big
    );
    let (code, _) = post_json(&ts, "/v1/chat/completions", &body);
    assert_eq!(code, 413);
    ts.stop();
}

#[test]
fn keep_alive_serves_two_requests() {
    let mut ts = TestServer::start();
    let mut s = ts.connect();
    for _ in 0..2 {
        let body = r#"{"messages": [{"role": "user", "content": "ka"}], "temperature": 0.0, "max_tokens": 2}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp = roundtrip(&mut s, &raw);
        let (code, b) = parse_status_and_body(&resp);
        assert_eq!(code, 200, "{b}");
        assert!(b.contains("\"object\":\"chat.completion\""));
    }
    ts.stop();
}

#[test]
fn structured_output_json_schema() {
    let mut ts = TestServer::start();
    // A JSON schema accepting any object: the grammar must constrain
    // generation (here with the byte tokenizer the mask still applies).
    let (code, body) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{
            "messages": [{"role": "user", "content": "json"}],
            "temperature": 0.0,
            "max_tokens": 8,
            "response_format": {"type": "json_object"}
        }"#,
    );
    assert_eq!(code, 200, "{body}");
    // With a grammar active the completion must be valid JSON ({...}).
    let j = deepinfer_core::json::Json::parse(&body).unwrap();
    let content = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap()
        .to_string();
    assert!(
        deepinfer_core::json::Json::parse(&content).is_ok(),
        "grammar output must be valid JSON, got {content:?}"
    );
    ts.stop();
}

#[test]
fn graceful_shutdown_drains() {
    let mut ts = TestServer::start();
    // A short request in flight, then shutdown.
    let ts_addr = ("127.0.0.1", ts.port);
    let t = std::thread::spawn(move || {
        let mut s = TcpStream::connect(ts_addr).expect("connect");
        let body = r#"{"messages": [{"role": "user", "content": "drain"}], "temperature": 0.0, "max_tokens": 3}"#;
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let resp = read_response(&mut s);
        parse_status_and_body(&resp).0
    });
    // Give the request a moment to be admitted, then drain.
    std::thread::sleep(Duration::from_millis(200));
    let (code, _) = post_json(&ts, "/admin/shutdown", "{}");
    assert_eq!(code, 200);
    // The in-flight request must still complete.
    let final_code = t.join().unwrap();
    assert_eq!(final_code, 200);
    ts.stop();
}

#[test]
fn config_file_round_trip() {
    let dir = std::env::temp_dir().join("deepinfer-server-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cfg.json");
    std::fs::write(
        &path,
        r#"{"port": 9311, "model_name": "cfg-model", "max_tokens_cap": 32}"#,
    )
    .unwrap();
    let cfg = ServerConfig::from_file(Path::new(&path)).unwrap();
    assert_eq!(cfg.port, 9311);
    assert_eq!(cfg.model_name, "cfg-model");
    assert_eq!(cfg.max_tokens_cap, 32);
}

/// The P/D prefill role gates generation endpoints (503 with the role
/// hint) while health and metrics stay live.
#[test]
fn prefill_role_gates_generation() {
    let mut ts = TestServer::start_with(|mut cfg| {
        cfg.pd_role = "prefill".to_string();
        cfg
    });
    let (code, body) = post_json(
        &ts,
        "/v1/chat/completions",
        r#"{"model":"deepinfer-rs","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#,
    );
    assert_eq!(code, 503, "generation gated in the prefill role: {body}");
    assert!(
        body.contains("prefill role"),
        "the error names the role: {body}"
    );
    let (code, _body) = post_json(
        &ts,
        "/v1/completions",
        r#"{"model":"deepinfer-rs","prompt":"hi","max_tokens":4}"#,
    );
    assert_eq!(code, 503);
    // Ops endpoints stay live.
    let mut stream = ts.connect();
    let resp = roundtrip(
        &mut stream,
        "GET /health HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
    );
    assert!(resp.contains("200"), "health stays up: {resp}");
    let mut stream = ts.connect();
    let resp = roundtrip(
        &mut stream,
        "GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
    );
    assert!(
        resp.contains("deepinfer_pd_submissions_total"),
        "pd series exported: {resp}"
    );
    ts.stop();
}

#[test]
fn completions_penalties_logprobs_and_n() {
    let mut ts = TestServer::start();
    // n > 1, penalties, logprob bias and logprobs in one request.
    let body = r#"{
        "model": "deepinfer-rs",
        "prompt": "Once upon a time",
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": 77,
        "max_tokens": 6,
        "n": 3,
        "presence_penalty": 0.6,
        "frequency_penalty": 0.3,
        "repetition_penalty": 1.2,
        "logit_bias": {"65": 0.8, "66": -0.4},
        "logprobs": true,
        "top_logprobs": 2
    }"#;
    let (code, resp) = post_json(&ts, "/v1/completions", body);
    assert_eq!(code, 200, "{resp}");
    // Three choices, distinct by index.
    assert!(resp.contains("\"index\":0"), "{resp}");
    assert!(resp.contains("\"index\":1"), "{resp}");
    assert!(resp.contains("\"index\":2"), "{resp}");
    // Legacy logprobs arrays present and populated.
    assert!(resp.contains("\"logprobs\":"), "{resp}");
    assert!(resp.contains("\"token_logprobs\":"), "{resp}");
    assert!(resp.contains("\"top_logprobs\":"), "{resp}");
    // Usage sums all three choices.
    assert!(resp.contains("\"completion_tokens\":18"), "{resp}");

    // Determinism: the same request (same seed) replays identically
    // (ids and the created timestamp differ by design).
    let (code2, resp2) = post_json(&ts, "/v1/completions", body);
    assert_eq!(code2, 200);
    let strip = |r: &str| -> String {
        let id = r
            .split("\"id\":\"")
            .nth(1)
            .unwrap_or("")
            .split('"')
            .next()
            .unwrap_or("");
        let created: String = r
            .split("\"created\":")
            .nth(1)
            .unwrap_or("")
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        r.replace(&format!("\"id\":\"{id}"), "\"id\":\"X\"")
            .replace(&format!("\"created\":{created}"), "\"created\":0")
    };
    assert_eq!(
        strip(&resp),
        strip(&resp2),
        "seeded penalized replays match"
    );

    // Validation: out-of-range penalties, top_logprobs without logprobs,
    // and n past the cap are rejected with 400s.
    for bad in [
        r#"{"prompt":"x","max_tokens":2,"presence_penalty":2.5}"#,
        r#"{"prompt":"x","max_tokens":2,"frequency_penalty":-3.0}"#,
        r#"{"prompt":"x","max_tokens":2,"repetition_penalty":0.0}"#,
        r#"{"prompt":"x","max_tokens":2,"logit_bias":{"notanid":1.0}}"#,
        r#"{"prompt":"x","max_tokens":2,"logit_bias":{"65":1e9}}"#,
        r#"{"prompt":"x","max_tokens":2,"top_logprobs":5}"#,
        r#"{"prompt":"x","max_tokens":2,"top_logprobs":25,"logprobs":true}"#,
        r#"{"prompt":"x","max_tokens":2,"n":9}"#,
    ] {
        let (code_bad, body_bad) = post_json(&ts, "/v1/completions", bad);
        assert_eq!(code_bad, 400, "expected 400 for {bad}: {body_bad}");
    }
    ts.stop();
}
