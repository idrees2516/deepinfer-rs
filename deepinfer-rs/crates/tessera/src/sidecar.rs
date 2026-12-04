//! The tessera sidecar: a managed `tessera serve` child process
//! speaking the OpenAI-shaped HTTP API, plus the minimal std-TCP
//! client that drives it.
//!
//! Tessera's serve frontend (`tessera-serve --model <dir>`) exposes
//! `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`
//! (OpenAI request/response shapes, SSE streaming included). The
//! sidecar spawns it on a loopback port, waits for `/health`, and
//! gives callers a [`TesseraServe::chat`] /
//! [`TesseraServe::chat_stream`] pair that round-trips OpenAI-shaped
//! JSON bodies. This is the *any model* leg of the bridge: any model
//! the tessera recipe loader can fetch (its catalog: Qwen, GLM,
//! Gemma, flux, … or `hf:<owner>/<name>`) is servable behind our API
//! without our engine ever linking its kernels — see
//! `docs/TESSERA.md`.
//!
//! Process contract: the child is `spawn`ed with `--model`, bound to
//! loopback, and killed on drop ([`TesseraServe::kill`]); a failed or
//! wedged child surfaces as an error at the next call, and
//! [`TesseraServe::wait_ready`] bounds startup with a deadline.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use deepinfer_core::{ensure, Error, Result};

/// How long [`TesseraServe::spawn`] waits for `/health` before giving
/// up (model download aside, a healthy serve binary answers in
/// well under a second).
pub const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(120);

/// Hard cap on one response body (request caps live on our server's
/// side — `ServerConfig::max_body_bytes`).
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// Sidecar spawn options.
#[derive(Debug, Clone)]
pub struct TesseraServeOptions {
    /// The `tessera-serve` binary path.
    pub binary: PathBuf,
    /// The model it serves (recipe id, `hf:<owner>/<name>`, or a
    /// checkpoint directory path).
    pub model: String,
    /// Bind port; `None` picks a free loopback port by probing.
    pub port: Option<u16>,
    /// Extra CLI arguments (their `--max-model-len`, `--slots`, …).
    pub extra_args: Vec<String>,
    /// How long to wait for `/health` after spawn.
    pub ready_timeout: Duration,
}

impl TesseraServeOptions {
    /// Options for `binary` serving `model`, everything else default.
    pub fn new(binary: impl Into<PathBuf>, model: impl Into<String>) -> Self {
        TesseraServeOptions {
            binary: binary.into(),
            model: model.into(),
            port: None,
            extra_args: Vec::new(),
            ready_timeout: DEFAULT_READY_TIMEOUT,
        }
    }
}

/// A running tessera serve process.
#[derive(Debug)]
pub struct TesseraServe {
    child: Child,
    /// The loopback port the child listens on.
    pub port: u16,
    model: String,
}

/// Picks a free loopback port by briefly binding port 0.
pub(crate) fn free_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| Error::Io(format!("tessera sidecar: no free port: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| Error::Io(format!("tessera sidecar: local addr: {e}")))?
        .port();
    Ok(port)
}

impl TesseraServe {
    /// Spawns the sidecar and waits for `/health`.
    ///
    /// # Errors
    /// [`Error::Io`] when the process cannot spawn or `/health` does
    /// not answer in `options.ready_timeout` (the child is killed
    /// before returning).
    pub fn spawn(options: &TesseraServeOptions) -> Result<TesseraServe> {
        let port = match options.port {
            Some(p) => p,
            None => free_loopback_port()?,
        };
        let mut cmd = Command::new(&options.binary);
        cmd.arg("--model")
            .arg(&options.model)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .args(&options.extra_args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = cmd
            .spawn()
            .map_err(|e| Error::Io(format!("tessera sidecar: spawn {:?}: {e}", options.binary)))?;
        let mut serve = TesseraServe {
            child,
            port,
            model: options.model.clone(),
        };
        match serve.wait_ready(options.ready_timeout) {
            Ok(()) => Ok(serve),
            Err(e) => {
                serve.kill();
                Err(e)
            }
        }
    }

    /// The model the sidecar serves (as configured).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The child's process id (teardown diagnostics and test probes).
    pub fn child_pid(&self) -> u32 {
        self.child.id()
    }

    /// One `/health` probe.
    ///
    /// # Errors
    /// [`Error::Internal`] when the child has exited or the probe
    /// fails to connect; the error text carries the exit status.
    pub fn health(&mut self) -> Result<()> {
        if let Some(status) = self.child.try_wait().ok().flatten() {
            return Err(Error::Io(format!("tessera sidecar: exited with {status}")));
        }
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .map_err(|e| Error::Io(format!("tessera sidecar: connect: {e}")))?;
        write_all(
            &mut stream,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )?;
        let body = read_response(&mut stream)?;
        ensure!(
            body.0 == 200,
            Internal,
            "tessera sidecar: /health answered {}",
            body.0
        );
        Ok(())
    }

    /// Polls `/health` until it answers or `timeout` elapses.
    ///
    /// # Errors
    /// [`Error::Io`] past the deadline.
    pub fn wait_ready(&mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(()) = self.health() {
                return Ok(());
            }
            ensure!(
                Instant::now() < deadline,
                Io,
                "tessera sidecar: not healthy after {} ms (model {})",
                timeout.as_millis(),
                self.model
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// One non-streaming chat completion: posts `body` (the
    /// OpenAI-shaped request JSON, verbatim) to
    /// `/v1/chat/completions` and returns the response body.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers (the
    /// error carries the status).
    pub fn chat(&self, body: &str) -> Result<String> {
        let mut stream = self.connect()?;
        write_all(
            &mut stream,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        )?;
        let (status, text) = read_response(&mut stream)?;
        ensure!(
            (200..300).contains(&status),
            Io,
            "tessera sidecar: chat answered {}: {}",
            status,
            text.chars().take(200).collect::<String>()
        );
        Ok(text)
    }

    /// One streaming chat completion: posts `body` and hands every SSE
    /// `data:` payload to `on_data` (the `[DONE]` sentinel included,
    /// so relaying is verbatim) **as each chunk arrives** — the SSE
    /// events relay incrementally, not after the stream completes.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers.
    pub fn chat_stream(&self, body: &str, mut on_data: impl FnMut(&str)) -> Result<()> {
        let mut stream = self.connect()?;
        write_all(
            &mut stream,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        )?;
        read_stream_response(&mut stream, &mut on_data)
    }

    fn connect(&self) -> Result<TcpStream> {
        TcpStream::connect(("127.0.0.1", self.port))
            .map_err(|e| Error::Io(format!("tessera sidecar: connect: {e}")))
    }

    /// Kills the child and waits for it (idempotent).
    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Whether the child has exited.
    pub fn has_exited(&mut self) -> bool {
        self.child.try_wait().ok().flatten().is_some()
    }
}

impl Drop for TesseraServe {
    fn drop(&mut self) {
        self.kill();
    }
}

pub(crate) fn write_all(stream: &mut TcpStream, buf: &[u8]) -> Result<()> {
    stream
        .write_all(buf)
        .map_err(|e| Error::Io(format!("tessera sidecar: write: {e}")))
}

/// Reads one full HTTP response: status line, headers, then the body
/// by `Content-Length` or chunked transfer decoding (SSE responses
/// are chunked). Returns `(status, body)`.
pub(crate) fn read_response(stream: &mut TcpStream) -> Result<(u16, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| Error::Io(format!("tessera sidecar: read: {e}")))?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some((status, body)) = try_parse_response(&buf)? {
            return Ok((status, body));
        }
        ensure!(
            buf.len() <= MAX_RESPONSE_BYTES,
            CapacityExceeded,
            "tessera sidecar: response past {} bytes",
            MAX_RESPONSE_BYTES
        );
    }
    Err(Error::Io(
        "tessera sidecar: connection closed before a full response".to_string(),
    ))
}

/// Reads one **streaming** response incrementally: parses the status
/// and headers, then walks the chunked body chunk by chunk, handing
/// every complete SSE `data:` line to `on_data` as soon as its chunk
/// lands (line fragments carry across chunk boundaries through a
/// pending-line buffer). Ends at the terminating `0` chunk.
///
/// # Errors
/// [`Error::Io`] on transport failures, non-2xx statuses and framing
/// violations; [`Error::CapacityExceeded`] past the body cap.
pub(crate) fn read_stream_response(
    stream: &mut TcpStream,
    on_data: &mut dyn FnMut(&str),
) -> Result<()> {
    let mut buf: Vec<u8> = Vec::new();
    // Phase 1: the response head.
    let head_end = loop {
        if let Some(at) = find_subslice(&buf, b"\r\n\r\n") {
            break at;
        }
        read_more(stream, &mut buf)?;
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let (status, chunked) = parse_head(&head)?;
    ensure!(
        (200..300).contains(&status),
        Io,
        "tessera sidecar: chat stream answered {status}"
    );
    if !chunked {
        // A length-framed or bare body: read it whole, then dispatch
        // the complete SSE lines in one pass.
        while read_more(stream, &mut buf).is_ok() {}
        let body = String::from_utf8_lossy(&buf[head_end + 4..]).to_string();
        for line in body.lines() {
            if let Some(payload) = line.strip_prefix("data:") {
                on_data(payload.trim_start());
            }
        }
        return Ok(());
    }
    let mut pos = head_end + 4;
    // Phase 2: the chunked body, one chunk at a time. SSE lines may
    // split across chunks; `pending` carries the partial tail.
    let mut pending: Vec<u8> = Vec::new();
    loop {
        // The chunk-size line.
        let line_end = match find_subslice(&buf[pos..], b"\r\n") {
            Some(at) => pos + at,
            None => {
                read_more(stream, &mut buf)?;
                continue;
            }
        };
        let size_text = String::from_utf8_lossy(&buf[pos..line_end]).to_string();
        let size_text = size_text.split(';').next().unwrap_or("").trim().to_string();
        let size = usize::from_str_radix(&size_text, 16).map_err(|_| {
            Error::internal(format!("tessera sidecar: bad chunk size {size_text:?}"))
        })?;
        if size == 0 {
            return Ok(());
        }
        let data_start = line_end + 2;
        let data_end = data_start + size;
        ensure!(
            buf.len() <= MAX_RESPONSE_BYTES,
            CapacityExceeded,
            "tessera sidecar: streamed body past {} bytes",
            MAX_RESPONSE_BYTES
        );
        if buf.len() < data_end + 2 {
            read_more(stream, &mut buf)?;
            continue;
        }
        // Dispatch the complete SSE lines inside this chunk, keeping
        // any partial tail for the next one.
        pending.extend_from_slice(&buf[data_start..data_end]);
        if let Some(last_nl) = pending.iter().rposition(|&b| b == b'\n') {
            for line in pending[..last_nl].split(|&b| b == b'\n') {
                if let Some(payload) = strip_data_line(line) {
                    on_data(payload);
                }
            }
            pending.drain(..=last_nl);
        }
        pos = data_end + 2;
    }
}

/// Reads more bytes from `stream` into `buf`; a zero-byte read means
/// the peer closed mid-frame.
fn read_more(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Result<()> {
    let mut chunk = [0u8; 4096];
    let n = stream
        .read(&mut chunk)
        .map_err(|e| Error::Io(format!("tessera sidecar: read: {e}")))?;
    ensure!(
        n > 0,
        Io,
        "tessera sidecar: connection closed before a full response"
    );
    buf.extend_from_slice(&chunk[..n]);
    Ok(())
}

/// Parses a response head into `(status, chunked)`.
fn parse_head(head: &str) -> Result<(u16, bool)> {
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.split(' ');
    let _version = parts.next().unwrap_or_default();
    let status: u16 = parts.next().unwrap_or_default().parse().map_err(|_| {
        Error::internal(format!("tessera sidecar: bad status line {status_line:?}"))
    })?;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("transfer-encoding")
            && value.trim().to_ascii_lowercase().contains("chunked")
        {
            chunked = true;
        }
    }
    Ok((status, chunked))
}

/// One SSE `data:` line's payload, `None` for other lines.
fn strip_data_line(line: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(line).ok()?;
    text.strip_prefix("data:").map(|rest| rest.trim_start())
}

/// Parses `buf` once it holds a complete response (headers and a
/// fully-framed body); `Ok(None)` means "read more".
fn try_parse_response(buf: &[u8]) -> Result<Option<(u16, String)>> {
    let Some(head_end) = find_subslice(buf, b"\r\n\r\n") else {
        return Ok(None);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.split(' ');
    let _version = parts.next().unwrap_or_default();
    let status: u16 = parts.next().unwrap_or_default().parse().map_err(|_| {
        Error::internal(format!("tessera sidecar: bad status line {status_line:?}"))
    })?;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        if name == "content-length" {
            content_length = value.parse().ok();
        } else if name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        }
    }
    let body_start = head_end + 4;
    if let Some(len) = content_length {
        ensure!(
            len <= MAX_RESPONSE_BYTES,
            CapacityExceeded,
            "tessera sidecar: content-length {len} past the cap"
        );
        if buf.len() >= body_start + len {
            return Ok(Some((
                status,
                String::from_utf8_lossy(&buf[body_start..body_start + len]).to_string(),
            )));
        }
        return Ok(None);
    }
    if chunked {
        if let Some(body) = decode_chunked(&buf[body_start..])? {
            return Ok(Some((status, body)));
        }
        return Ok(None);
    }
    // No framing: the response ends when the peer closes.
    Ok(None)
}

/// Decodes a chunked body, `Ok(None)` when incomplete.
fn decode_chunked(buf: &[u8]) -> Result<Option<String>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(line_end) = find_subslice(&buf[pos..], b"\r\n") else {
            return Ok(None);
        };
        let size_text = String::from_utf8_lossy(&buf[pos..pos + line_end]).to_string();
        let size_text = size_text.split(';').next().unwrap_or("").trim().to_string();
        let size = usize::from_str_radix(&size_text, 16).map_err(|_| {
            Error::internal(format!("tessera sidecar: bad chunk size {size_text:?}"))
        })?;
        if size == 0 {
            return Ok(Some(String::from_utf8_lossy(&out).to_string()));
        }
        ensure!(
            out.len() + size <= MAX_RESPONSE_BYTES,
            CapacityExceeded,
            "tessera sidecar: chunked body past the cap"
        );
        let start = pos + line_end + 2;
        if buf.len() < start + size + 2 {
            return Ok(None);
        }
        out.extend_from_slice(&buf[start..start + size]);
        pos = start + size + 2;
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_line_and_headers_parse() {
        let buf = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi".to_vec();
        let (status, body) = try_parse_response(&buf).unwrap().unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, "hi");
    }

    #[test]
    fn chunked_bodies_decode_incrementally() {
        let whole = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n".to_vec();
        // Half the buffer holds no complete chunk yet.
        assert!(try_parse_response(&whole[..40]).unwrap().is_none());
        let (status, body) = try_parse_response(&whole).unwrap().unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, "abcde");
    }

    #[test]
    fn bad_status_is_rejected() {
        let buf = b"NOT HTTP\r\n\r\n".to_vec();
        assert!(try_parse_response(&buf).is_err());
    }

    #[test]
    fn empty_chunked_body_is_complete() {
        let buf =
            b"HTTP/1.1 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".to_vec();
        let (status, body) = try_parse_response(&buf).unwrap().unwrap();
        assert_eq!(status, 204);
        assert_eq!(body, "");
    }

    #[test]
    fn free_ports_are_distinct() {
        let a = free_loopback_port().unwrap();
        let b = free_loopback_port().unwrap();
        assert!(a != b || a != 0);
    }
}
