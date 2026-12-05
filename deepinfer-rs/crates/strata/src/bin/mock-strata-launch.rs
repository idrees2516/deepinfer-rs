//! A mock `strata` CLI for the sidecar tests: the same launch
//! subcommand, the same flags (`--family`, `--model`, `--plan`,
//! `--yes`, `--no-tui`, `--port`, `--output json`, `--api-key-env`,
//! `--status`, `--stop`) and the same machine-mode JSON replies as
//! the real Terminal (v0.2.28, `terminal/strata_cli/launch/cmd.py`),
//! with a canned OpenAI-shaped HTTP server standing in for the
//! engine — no model, no download. It exists so
//! [`deepinfer_strata::sidecar`] is exercised end-to-end (plan,
//! spawn, health, chat, stream, status, stop, the failure shapes)
//! without installing Strata.
//!
//! Mock-only state: serve mode writes a tiny run-config line to the
//! file `$MOCK_STRATA_STATE` (the mock honors this env var), which
//! `--status --output json` reads back and `--stop` deletes — the
//! same lifecycles the real Terminal keeps in its store.
//!
//! `--family fail` answers the failure shape (`ok: false` with a
//! code and a message, exit code 2) for the error-path tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;

fn main() {
    let mut family = String::new();
    let mut model = String::new();
    let mut plan = false;
    let mut yes = false;
    let mut no_tui = false;
    let mut port: Option<u16> = None;
    let mut machine = false;
    let mut api_key_env: Option<String> = None;
    let mut subcommand = String::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "launch" => subcommand = "launch".to_string(),
            "--plan" => plan = true,
            "--yes" => yes = true,
            "--no-tui" => no_tui = true,
            "--output" => {
                machine = it.next().map(|v| v == "json").unwrap_or(false);
            }
            "--family" => family = it.next().cloned().unwrap_or_default(),
            "--model" => model = it.next().cloned().unwrap_or_default(),
            "--port" => port = it.next().and_then(|v| v.parse().ok()),
            "--api-key-env" => api_key_env = it.next().cloned(),
            "--status" => subcommand = "status".to_string(),
            "--stop" => subcommand = "stop".to_string(),
            _ => {}
        }
    }
    if subcommand != "launch" && subcommand != "status" && subcommand != "stop" {
        eprintln!("usage: mock-strata-launch launch [--family <f>] [--model <m>] [--plan] [--yes] [--no-tui] [--port <p>] [--output json] | --status | --stop");
        std::process::exit(2);
    }
    if !machine && (plan || (subcommand != "launch" && subcommand != "stop")) {
        eprintln!("mock-strata-launch: machine-mode tests pass --output json");
        std::process::exit(2);
    }
    let _ = (yes, no_tui);
    match subcommand.as_str() {
        "status" => status(),
        "stop" => stop(),
        _ => launch(&family, &model, plan, port, api_key_env),
    }
}

fn state_path() -> Option<PathBuf> {
    std::env::var_os("MOCK_STRATA_STATE").map(PathBuf::from)
}

fn launch(family: &str, model: &str, plan: bool, port: Option<u16>, api_key_env: Option<String>) {
    // The failure shape: ok:false + code + message, exit code 2.
    if family == "fail" {
        println!(
            "{}",
            json_line(
                r#"{"schema_version":1,"ok":false,"error":{"code":2,"message":"the catalog has no family 'fail'"}}"#
            )
        );
        std::process::exit(2);
    }
    let model = if model.is_empty() { "q2_0" } else { model };
    if plan {
        // The plan: nothing was changed.
        use deepinfer_core::json::Json;
        let plan = Json::Obj(vec![
            ("schema_version".into(), Json::U64(1)),
            ("ok".into(), Json::Bool(true)),
            (
                "plan".into(),
                Json::Obj(vec![
                    (
                        "model".into(),
                        Json::Obj(vec![
                            ("title".into(), Json::Str(format!("mock {family} {model}"))),
                            ("model_gb".into(), Json::F64(12.0)),
                        ]),
                    ),
                    (
                        "download".into(),
                        Json::Obj(vec![(
                            "text".into(),
                            Json::Str("mock download 12.0 GB".to_string()),
                        )]),
                    ),
                    ("drafting".into(), Json::Str("Drafting: Auto".to_string())),
                ]),
            ),
            (
                "warnings".into(),
                Json::Arr(vec![Json::Str("this is the mock plan".to_string())]),
            ),
        ]);
        println!("{}", plan.to_json_string());
        return;
    }
    let Some(port) = port else {
        eprintln!("mock-strata-launch: serve mode needs --port");
        std::process::exit(2);
    };
    let api_key_set = if let Some(name) = &api_key_env {
        if std::env::var_os(name).is_none() {
            eprintln!("mock-strata-launch: --api-key-env {name} but the env var is unset");
            std::process::exit(2);
        }
        true
    } else {
        false
    };
    // The server is up before the reply is printed (the real
    // Terminal's ordering: the reply says what is already serving).
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("mock-strata-launch: bind 127.0.0.1:{port}: {e}");
            std::process::exit(1);
        }
    };
    let name = format!("mock-{family}");
    let reply = format!(
        r#"{{"schema_version":1,"ok":true,"name":"{name}","profile":"tiered","urls":["http://127.0.0.1:{port}"],"reused":false,"api_key":{},"tuned":"not tuned"}}"#,
        if api_key_set { "\"set\"" } else { "null" }
    );
    println!("{}", json_line(&reply));
    // The run-config row for --status.
    if let Some(path) = state_path() {
        let _ = std::fs::write(path, format!("{name}\t{model}\t{port}\n"));
    }
    let model_label = format!("{family}-{model}");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if let Err(e) = serve(stream, &model_label) {
            eprintln!("mock-strata-launch: {e}");
        }
    }
}

fn status() {
    let mut running: Vec<String> = Vec::new();
    if let Some(path) = state_path() {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for line in text.lines().filter(|l| !l.is_empty()) {
                let mut parts = line.split('\t');
                let name = parts.next().unwrap_or("mock");
                let model = parts.next().unwrap_or("-");
                running.push(format!(
                    r#"{{"name":"{name}","model":"{model}","context":"32k","parallel":1,"tuned":"not tuned","last_used":"now"}}"#
                ));
            }
        }
    }
    println!(
        r#"{{"schema_version":1,"ok":true,"running":[{}]}}"#,
        running.join(",")
    );
}

fn stop() {
    if let Some(path) = state_path() {
        let _ = std::fs::remove_file(path);
    }
    println!("{{\"schema_version\":1,\"ok\":true}}");
}

fn json_line(raw: &str) -> String {
    // The mocks above are written as raw strings; parse + re-emit
    // through the same JSON layer the crate uses, so the printed
    // line is canonical.
    match deepinfer_core::json::Json::parse(raw) {
        Ok(v) => v.to_json_string(),
        Err(_) => raw.to_string(),
    }
}

fn serve(mut stream: TcpStream, model: &str) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let mut content_length = 0usize;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        if header.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).into_owned();
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let payload = r#"{"loaded":true,"model":"mock"}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        }
        ("GET", "/v1/models") => {
            let payload = format!(
                r#"{{"object":"list","data":[{{"id":"{model}","object":"model","owned_by":"strata"}}]}}"#
            );
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        }
        ("POST", "/v1/chat/completions") if body.contains("\"stream\":true") => {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )?;
            for i in 0..3 {
                let chunk = format!(
                    r#"{{"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{"content":"mock strata chunk {i} from {model}"}},"finish_reason":null}}]}}"#
                );
                write!(stream, "data: {chunk}\n\n")?;
                stream.flush()?;
            }
            write!(stream, "data: [DONE]\n\n")
        }
        ("POST", "/v1/chat/completions") => {
            let payload = format!(
                r#"{{"id":"chatcmpl-mock","object":"chat.completion","model":"{model}","choices":[{{"index":0,"message":{{"role":"assistant","content":"mock strata completion from {model}","reasoning_content":null}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":1,"completion_tokens":5,"total_tokens":6}}}}"#
            );
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        }
        _ => {
            let payload = r#"{"error":{"message":"not found"}}"#;
            write!(
                stream,
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        }
    }
}
