//! `bench_serving` — a zero-dependency load generator for the
//! deepinfer-server HTTP API (the server-level benchmark harness; the
//! measured line above the Proofline floors — see `docs/PROFILING.md`).
//!
//! ```text
//! # serve first, then:
//! cargo run --release -p deepinfer-server --example bench_serving -- \
//!     --url http://127.0.0.1:8080 --prompt-len 512 --gen 128 --concurrency 1,4,16
//! ```
//!
//! Per concurrency level: a warmup request, then N parallel workers each
//! streaming one `/v1/chat/completions` request; the harness measures
//! TTFT (time to the first SSE content delta) and TPOT (mean per-token
//! time after the first) and prints p50/p90/p99 plus throughput.
//! With `--shared-prefix` every worker reuses the same prompt, so the
//! warm run exercises the radix prefix cache (the hit-rate line in
//! `/metrics` should jump).
//!
//! All HTTP is hand-rolled std (`TcpStream`) matching the server's
//! zero-dependency contract; nothing here links against the server
//! internals, only the wire API.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// One level's knob set (worker prompt seed + generation length).
struct Level {
    prompt_len: usize,
    gen: usize,
    shared_prefix: bool,
}

fn parse_args() -> (String, Vec<usize>, Level) {
    let a: Vec<String> = std::env::args().collect();
    let val = |name: &str| -> Option<String> {
        a.iter()
            .position(|x| x == name)
            .and_then(|i| a.get(i + 1).cloned())
    };
    let url = val("--url").unwrap_or_else(|| "http://127.0.0.1:8080".into());
    let level = Level {
        prompt_len: val("--prompt-len")
            .and_then(|v| v.parse().ok())
            .unwrap_or(256),
        gen: val("--gen").and_then(|v| v.parse().ok()).unwrap_or(64),
        shared_prefix: a.iter().any(|x| x == "--shared-prefix"),
    };
    let concurrency: Vec<usize> = val("--concurrency")
        .map(|v| {
            v.split(',')
                .filter_map(|c| c.trim().parse().ok())
                .filter(|&c| c > 0)
                .collect()
        })
        .unwrap_or_else(|| vec![1, 4, 16]);
    (url, concurrency, level)
}

fn die(msg: &str) -> ! {
    eprintln!("bench_serving: {msg}");
    std::process::exit(2);
}

fn split_url(url: &str) -> (String, u16) {
    let rest = url.strip_prefix("http://").unwrap_or(url);
    match rest.split_once(':') {
        Some((h, p)) => (h.to_string(), p.parse().unwrap_or(8080)),
        None => (rest.to_string(), 8080),
    }
}

fn prompt_text(len: usize, worker: usize, shared: bool) -> String {
    let base = if shared {
        "The theory of invariance "
    } else {
        ""
    };
    let mut s = format!("{base}worker {worker} considers: ");
    while s.len() < len {
        s.push_str("the quick brown fox jumps over the lazy dog, and then it rests. ");
    }
    s.truncate(len.max(32));
    s
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((q * sorted.len() as f64).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

/// One streamed request; returns `(ttft_s, tpot_s, tokens)`.
fn run_one_stream(host: &str, port: u16, prompt: &str, gen: usize) -> (f64, f64, usize) {
    let mut stream =
        TcpStream::connect((host, port)).unwrap_or_else(|e| die(&format!("connect: {e}")));
    stream.set_read_timeout(Some(Duration::from_secs(300))).ok();
    // include_usage: the final usage chunk carries the server's true
    // `completion_tokens` (text deltas undercount tokens under byte
    // tokenizers, where multi-byte sequences flush late).
    let body = format!(
        r#"{{"model":"bench","messages":[{{"role":"user","content":"{}"}}],"stream":true,"max_tokens":{},"stream_options":{{"include_usage":true}}}}"#,
        prompt.replace('\\', "\\\\").replace('"', "\\\""),
        gen
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .unwrap_or_else(|e| die(&format!("write: {e}")));

    let started = Instant::now();
    let mut ttft: Option<f64> = None;
    let mut tokens = 0usize;
    let mut completion_tokens: Option<usize> = None;
    let mut buf: Vec<u8> = Vec::with_capacity(16 * 1024);
    let mut chunk = [0u8; 8192];
    'read: loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
        // Drain complete SSE events out of the buffer.
        while let Some(pos) = buf.windows(5).position(|w| w == b"data:") {
            let Some(rel) = buf[pos..].windows(2).position(|w| w == b"\n\n") else {
                continue 'read; // event still streaming in
            };
            let end = pos + rel + 2;
            let event = String::from_utf8_lossy(&buf[pos..end]).into_owned();
            buf.drain(..end);
            if let Some(n) = event
                .split("\"completion_tokens\":")
                .nth(1)
                .and_then(|rest| {
                    rest.chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect::<String>()
                        .parse::<usize>()
                        .ok()
                })
            {
                completion_tokens = Some(n);
            }
            if event.contains("[DONE]") {
                let total = started.elapsed().as_secs_f64();
                let t = ttft.unwrap_or(total);
                let n = completion_tokens.unwrap_or(tokens);
                let per_tok = if n > 1 {
                    (total - t) / (n - 1) as f64
                } else {
                    0.0
                };
                return (t, per_tok, n);
            }
            if event.contains("\"content\":\"") {
                if ttft.is_none() {
                    ttft = Some(started.elapsed().as_secs_f64());
                }
                tokens += 1;
            }
        }
    }
    let total = started.elapsed().as_secs_f64();
    let t = ttft.unwrap_or(total);
    let n = completion_tokens.unwrap_or(tokens);
    let per_tok = if n > 1 {
        (total - t) / (n - 1) as f64
    } else {
        0.0
    };
    (t, per_tok, n)
}

fn bench_level(host: &str, port: u16, level: &Level, conc: usize) {
    // Warmup (also fills the radix prefix under --shared-prefix).
    let warm = prompt_text(level.prompt_len, 0, level.shared_prefix);
    let short = 8.min(level.gen.max(1));
    let _ = run_one_stream(host, port, &warm, short);

    let (tx, rx) = mpsc::channel::<(f64, f64, usize)>();
    let mut handles = Vec::with_capacity(conc);
    let wall = Instant::now();
    for w in 0..conc {
        let tx = tx.clone();
        let host = host.to_string();
        let prompt = prompt_text(
            level.prompt_len,
            if level.shared_prefix { 0 } else { w },
            level.shared_prefix,
        );
        let gen = level.gen;
        handles.push(thread::spawn(move || {
            let r = run_one_stream(&host, port, &prompt, gen);
            let _ = tx.send(r);
        }));
    }
    drop(tx);
    let mut ttfts = Vec::with_capacity(conc);
    let mut tpots = Vec::with_capacity(conc);
    let mut toks = 0usize;
    for (ttft, tpot, n) in rx {
        ttfts.push(ttft);
        tpots.push(tpot);
        toks += n;
    }
    for h in handles {
        let _ = h.join();
    }
    let wall = wall.elapsed().as_secs_f64();
    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tpots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "| {conc:>4} | {:>8.1} | {:>8.1} | {:>8.1} | {:>7.1} | {:>7.1} | {:>7.1} | {:>8.1} | {:>6.1} |",
        percentile(&ttfts, 0.5) * 1e3,
        percentile(&ttfts, 0.9) * 1e3,
        percentile(&ttfts, 0.99) * 1e3,
        percentile(&tpots, 0.5) * 1e3,
        percentile(&tpots, 0.9) * 1e3,
        percentile(&tpots, 0.99) * 1e3,
        toks as f64 / wall,
        toks as f64 / wall / conc.max(1) as f64 * 1e3,
    );
}

fn main() {
    let (url, concurrency, level) = parse_args();
    let (host, port) = split_url(&url);
    println!("bench_serving -> {host}:{port}");
    println!(
        "prompt ~{} chars, gen {}, levels {:?}{}",
        level.prompt_len,
        level.gen,
        concurrency,
        if level.shared_prefix {
            ", shared prefix (radix-cache scenario)"
        } else {
            ""
        }
    );
    println!("| conc | TTFT p50 ms | p90 | p99 | TPOT p50 ms | p90 | p99 | tok/s | tok/s/req |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for conc in &concurrency {
        bench_level(&host, port, &level, *conc);
    }
    println!();
    println!("metrics: curl -s {url}/metrics | grep -E 'ttft|tpot|prefix'");
}
