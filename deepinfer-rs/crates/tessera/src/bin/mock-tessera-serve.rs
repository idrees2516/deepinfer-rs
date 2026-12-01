//! A mock `tessera-serve` for the sidecar tests: the same CLI shape
//! (`--model`, `--host`, `--port`) and the same OpenAI-shaped HTTP
//! surface (`/health`, `/v1/chat/completions`, `/v1/completions`,
//! SSE streaming included) as the real frontend
//! (`tessera-src/frontend/serve`), with canned answers — no model, no
//! kernels. It exists so [`deepinfer_tessera::sidecar`] and the
//! server's proxy route are exercised end-to-end (spawn, readiness,
//! chat, stream, kill) without a tessera checkout.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

fn main() {
    let mut model = String::new();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().unwrap_or_default();
        match flag.as_str() {
            "--model" => model = value,
            "--host" => host = value,
            "--port" => port = value.parse().unwrap_or(8080),
            _ => {}
        }
    }
    if model.is_empty() {
        eprintln!("usage: mock-tessera-serve --model <dir> [--host <addr>] [--port <n>]");
        std::process::exit(2);
    }
    let listener = match TcpListener::bind((host.as_str(), port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("mock-tessera-serve: bind {host}:{port}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("mock-tessera-serve: model {model} on {host}:{port}");
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        if let Err(e) = serve(stream, &model) {
            eprintln!("mock-tessera-serve: {e}");
        }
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
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).to_string();
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => respond(&mut stream, 200, "application/json", "{\"status\":\"ok\"}"),
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            if body.contains("\"stream\"") && body.contains("true") {
                stream_sse(&mut stream, model)
            } else {
                respond(&mut stream, 200, "application/json", &canned(model))
            }
        }
        _ => respond(
            &mut stream,
            404,
            "application/json",
            "{\"error\":{\"message\":\"no such route\"}}",
        ),
    }
}

fn canned(model: &str) -> String {
    format!(
        "{{\"id\":\"mock\",\"object\":\"chat.completion\",\"model\":\"{model}\",\
         \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\
         \"content\":\"mock completion from {model}\"}},\"finish_reason\":\"stop\"}}]}}"
    )
}

fn respond(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        _ => "Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

fn stream_sse(stream: &mut TcpStream, model: &str) -> std::io::Result<()> {
    // Chunked transfer: one chunk per SSE event, then the terminator
    // (the shape an SSE HTTP response takes on the wire).
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    )?;
    for token in ["mock", "stream", "from"] {
        let event = format!(
            "data: {{\"id\":\"mock\",\"object\":\"chat.completion.chunk\",\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{token} \"}}}}]}}\n\n"
        );
        write_chunk(stream, event.as_bytes())?;
    }
    write_chunk(stream, b"data: [DONE]\n\n")?;
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn write_chunk(stream: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    write!(stream, "{:x}\r\n", bytes.len())?;
    stream.write_all(bytes)?;
    stream.write_all(b"\r\n")
}
