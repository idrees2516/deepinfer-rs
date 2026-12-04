//! The NInfer sidecar: a managed `ninfer-serve` child process speaking
//! the OpenAI-shaped HTTP API, plus the generic remote
//! OpenAI-compatible client used to attach *any* running engine.
//!
//! [NInfer](https://github.com/Neroued/ninfer) is the native
//! C++/CUDA single-GPU engine for RTX 5090 and DGX Spark (GB10,
//! `sm_121a`): CUDA-Graph decode, continuous batching over a
//! configurable resident-request capacity, shared-prefix caching, and
//! the MTP / DFlash / **DFlash2** / DSpark speculative backends with
//! companion drafter weights (Qwen3.6/Qwen3.8-27B, Qwen3.8-Flash-Next,
//! GLM-5.3-Flash, Inkling-2-Mini; v3 `.ninfer` artifacts carry weights,
//! tokenizer, chat template and components).
//!
//! Process contract (their `docs/serving.md`): the child is the
//! positional artifact path plus `--host 127.0.0.1 --port <n>
//! --model-id <id>`; `GET /health` answers `200 {"status":"ok"}` while
//! the Engine accepts work (`503 {"status":"unavailable"}` after an
//! engine-wide failure); `POST /v1/chat/completions` and
//! `/v1/completions` speak the OpenAI shapes with SSE streaming
//! (`x-request-id` on every response). The sidecar spawns it on a
//! loopback port, waits for `/health`, and gives callers a
//! [`NinferServe::chat`] / [`NinferServe::chat_stream`] pair that
//! round-trips OpenAI-shaped JSON bodies verbatim.
//!
//! [`OpenAiCompat`] is the **same** client surface pointed at an
//! already-running engine — attach a `vllm serve`, an
//! `sglang launch_server`, a llama.cpp `llama-server`, an ollama or a
//! remote tessera-serve by address: any OpenAI-compatible endpoint
//! becomes a servable model behind our API (the "any engine" leg of
//! `docs/ENGINES-2026.md`). No child is managed on this path.

use std::io::Write;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use deepinfer_core::{ensure, Error, Result};

use crate::sidecar::{
    free_loopback_port, read_response, read_stream_response, write_all, DEFAULT_READY_TIMEOUT,
    MAX_RESPONSE_BYTES,
};

/// The public model id NInfer advertises when a config carries no
/// explicit override: the artifact file stem
/// (`qwen3_8_27b.ninfer` → `qwen3_8_27b`; NInfer itself defaults to the
/// artifact's `metadata.name` — the sidecar pins `--model-id` so our
/// proxy routing is deterministic).
pub fn default_model_id(artifact: &str) -> String {
    let stem = artifact
        .rsplit('/')
        .next()
        .unwrap_or(artifact)
        .trim_end_matches(".ninfer");
    if stem.is_empty() {
        "ninfer".to_string()
    } else {
        stem.to_string()
    }
}

/// Sidecar spawn options.
#[derive(Debug, Clone)]
pub struct NinferServeOptions {
    /// The `ninfer-serve` binary path.
    pub binary: PathBuf,
    /// The v3 `.ninfer` artifact path (or name under its model dir).
    pub artifact: String,
    /// The public model id the sidecar advertises (`--model-id`);
    /// `None` uses [`default_model_id`].
    pub model_id: Option<String>,
    /// Bind port; `None` picks a free loopback port by probing.
    pub port: Option<u16>,
    /// Extra CLI arguments (`--spec dflash2`, `--draft-tokens 4`,
    /// `--max-context`, `--kv-dtype fp8`, `--vision`, …).
    pub extra_args: Vec<String>,
    /// How long to wait for `/health` after spawn.
    pub ready_timeout: Duration,
}

impl NinferServeOptions {
    /// Options for `binary` serving `artifact`, everything else default.
    pub fn new(binary: impl Into<PathBuf>, artifact: impl Into<String>) -> Self {
        NinferServeOptions {
            binary: binary.into(),
            artifact: artifact.into(),
            model_id: None,
            port: None,
            extra_args: Vec::new(),
            ready_timeout: DEFAULT_READY_TIMEOUT,
        }
    }

    /// The model id this configuration advertises.
    pub fn resolved_model_id(&self) -> String {
        self.model_id
            .clone()
            .unwrap_or_else(|| default_model_id(&self.artifact))
    }
}

/// A running `ninfer-serve` process.
#[derive(Debug)]
pub struct NinferServe {
    child: Child,
    /// The loopback port the child listens on.
    pub port: u16,
    model_id: String,
}

impl NinferServe {
    /// Spawns the sidecar and waits for `/health`.
    ///
    /// # Errors
    /// [`Error::Io`] when the process cannot spawn or `/health` does
    /// not answer in `options.ready_timeout` (the child is killed
    /// before returning).
    pub fn spawn(options: &NinferServeOptions) -> Result<NinferServe> {
        let model_id = options.resolved_model_id();
        ensure!(
            !model_id.is_empty(),
            InvalidArgument,
            "ninfer sidecar: model id must not be empty"
        );
        let port = match options.port {
            Some(p) => p,
            None => free_loopback_port()?,
        };
        let mut cmd = Command::new(&options.binary);
        cmd.arg(&options.artifact)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--model-id")
            .arg(&model_id)
            .args(&options.extra_args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = cmd
            .spawn()
            .map_err(|e| Error::Io(format!("ninfer sidecar: spawn {:?}: {e}", options.binary)))?;
        let mut serve = NinferServe {
            child,
            port,
            model_id,
        };
        match serve.wait_ready(options.ready_timeout) {
            Ok(()) => Ok(serve),
            Err(e) => {
                serve.kill();
                Err(e)
            }
        }
    }

    /// The model id the sidecar advertises (as configured).
    pub fn model(&self) -> &str {
        &self.model_id
    }

    /// The child's process id (teardown diagnostics and test probes).
    pub fn child_pid(&self) -> u32 {
        self.child.id()
    }

    /// One `/health` probe (NInfer answers `200 {"status":"ok"}` while
    /// the Engine accepts work).
    ///
    /// # Errors
    /// [`Error::Internal`] when the child has exited or the probe
    /// fails to connect; the error text carries the exit status.
    pub fn health(&mut self) -> Result<()> {
        if let Some(status) = self.child.try_wait().ok().flatten() {
            return Err(Error::Io(format!("ninfer sidecar: exited with {status}")));
        }
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .map_err(|e| Error::Io(format!("ninfer sidecar: connect: {e}")))?;
        write_all(
            &mut stream,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )?;
        let body = read_response(&mut stream)?;
        ensure!(
            body.0 == 200,
            Internal,
            "ninfer sidecar: /health answered {}",
            body.0
        );
        Ok(())
    }

    /// Polls `/health` until it answers or `timeout` elapses.
    ///
    /// # Errors
    /// [`Error::Io`] past the deadline.
    pub fn wait_ready(&mut self, timeout: Duration) -> Result<()> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Ok(()) = self.health() {
                return Ok(());
            }
            ensure!(
                std::time::Instant::now() < deadline,
                Io,
                "ninfer sidecar: not healthy after {} ms (model {})",
                timeout.as_millis(),
                self.model_id
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// One non-streaming chat completion: posts `body` (the
    /// OpenAI-shaped request JSON, verbatim) to
    /// `/v1/chat/completions` and returns the response body.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers.
    pub fn chat(&self, body: &str) -> Result<String> {
        let mut stream = open_request(
            "127.0.0.1",
            self.port,
            "/v1/chat/completions",
            body,
            "ninfer",
        )?;
        let (status, text) = read_response(&mut stream)?;
        ensure!(
            (200..300).contains(&status),
            Io,
            "ninfer sidecar: chat answered {}: {}",
            status,
            text.chars().take(200).collect::<String>()
        );
        Ok(text)
    }

    /// One streaming chat completion: posts `body` and hands every
    /// SSE `data:` payload to `on_data` (the `[DONE]` sentinel
    /// included) **as each chunk arrives**.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers.
    pub fn chat_stream(&self, body: &str, mut on_data: impl FnMut(&str)) -> Result<()> {
        let mut stream = open_request(
            "127.0.0.1",
            self.port,
            "/v1/chat/completions",
            body,
            "ninfer",
        )?;
        read_stream_response(&mut stream, &mut on_data)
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

impl Drop for NinferServe {
    fn drop(&mut self) {
        self.kill();
    }
}

/// A remote OpenAI-compatible engine endpoint: attach a running
/// `vllm serve`, `sglang launch_server`, llama.cpp `llama-server`,
/// ollama or a remote tessera-serve — any engine whose
/// `/v1/chat/completions` speaks the OpenAI shapes (SSE included).
/// No process is managed on this path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiCompat {
    host: String,
    port: u16,
    model: String,
}

impl OpenAiCompat {
    /// Wraps an endpoint (`host`, `port`) serving `model`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an empty host or model, or port
    /// `0`.
    pub fn new(host: &str, port: u16, model: &str) -> Result<Self> {
        ensure!(
            !host.is_empty(),
            InvalidArgument,
            "openai-compat: empty host"
        );
        ensure!(port != 0, InvalidArgument, "openai-compat: port 0");
        ensure!(
            !model.is_empty(),
            InvalidArgument,
            "openai-compat: empty model"
        );
        Ok(OpenAiCompat {
            host: host.to_string(),
            port,
            model: model.to_string(),
        })
    }

    /// Parses an endpoint from `host:port` (as
    /// `ModelSpec::parse("openai:…")` produces).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a missing or non-numeric port.
    pub fn parse_host_port(text: &str) -> Result<(String, u16)> {
        let (host, port) = text.rsplit_once(':').ok_or_else(|| {
            Error::invalid(format!("openai-compat endpoint {text:?}: wants host:port"))
        })?;
        ensure!(
            !host.is_empty(),
            InvalidArgument,
            "openai-compat: empty host"
        );
        let port: u16 = port
            .parse()
            .map_err(|_| Error::invalid(format!("openai-compat endpoint {text:?}: bad port")))?;
        ensure!(port != 0, InvalidArgument, "openai-compat: port 0");
        Ok((host.to_string(), port))
    }

    /// The model this endpoint serves (routing key).
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The endpoint's host.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The endpoint's port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// One non-streaming chat completion: posts `body` (OpenAI-shaped,
    /// verbatim) to `/v1/chat/completions` and returns the response.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers.
    pub fn chat(&self, body: &str) -> Result<String> {
        let mut stream = open_request(
            &self.host,
            self.port,
            "/v1/chat/completions",
            body,
            "openai-compat",
        )?;
        let (status, text) = read_response(&mut stream)?;
        ensure!(
            (200..300).contains(&status),
            Io,
            "openai-compat: chat answered {}: {}",
            status,
            text.chars().take(200).collect::<String>()
        );
        Ok(text)
    }

    /// One streaming chat completion: hands every SSE `data:` payload
    /// to `on_data` (the `[DONE]` sentinel included) as each chunk
    /// arrives.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failures or non-2xx answers.
    pub fn chat_stream(&self, body: &str, mut on_data: impl FnMut(&str)) -> Result<()> {
        let mut stream = open_request(
            &self.host,
            self.port,
            "/v1/chat/completions",
            body,
            "openai-compat",
        )?;
        read_stream_response(&mut stream, &mut on_data)
    }
}

/// Connects to `(host, port)` and writes one OpenAI-shaped JSON POST
/// request for `path`; the response stays on the returned stream for
/// either read mode.
fn open_request(host: &str, port: u16, path: &str, body: &str, label: &str) -> Result<TcpStream> {
    ensure!(
        body.len() <= MAX_RESPONSE_BYTES,
        CapacityExceeded,
        "{label}: request past {} bytes",
        MAX_RESPONSE_BYTES
    );
    let mut stream = TcpStream::connect((host, port))
        .map_err(|e| Error::Io(format!("{label}: connect {host}:{port}: {e}")))?;
    stream
        .write_all(
            format!(
                "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .as_bytes(),
        )
        .map_err(|e| Error::Io(format!("{label}: write: {e}")))?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_id_is_artifact_stem() {
        assert_eq!(default_model_id("models/qwen3_8_27b.ninfer"), "qwen3_8_27b");
        assert_eq!(default_model_id("glm53.ninfer"), "glm53");
        assert_eq!(default_model_id("bare"), "bare");
        assert_eq!(default_model_id("dir/.ninfer"), "ninfer");
    }

    #[test]
    fn options_resolve_model_id() {
        let mut o = NinferServeOptions::new("ninfer-serve", "models/qwen3_8_27b.ninfer");
        assert_eq!(o.resolved_model_id(), "qwen3_8_27b");
        o.model_id = Some("alias".to_string());
        assert_eq!(o.resolved_model_id(), "alias");
    }

    #[test]
    fn host_port_parsing() {
        assert!(OpenAiCompat::parse_host_port("127.0.0.1:8000").is_ok());
        assert_eq!(
            OpenAiCompat::parse_host_port("127.0.0.1:8000").unwrap(),
            ("127.0.0.1".to_string(), 8000)
        );
        assert!(OpenAiCompat::parse_host_port("127.0.0.1").is_err());
        assert!(OpenAiCompat::parse_host_port("127.0.0.1:abc").is_err());
        assert!(OpenAiCompat::parse_host_port("127.0.0.1:0").is_err());
        assert!(OpenAiCompat::parse_host_port(":8000").is_err());
    }

    #[test]
    fn compat_validates_fields() {
        assert!(OpenAiCompat::new("127.0.0.1", 8000, "qwen").is_ok());
        assert!(OpenAiCompat::new("", 8000, "qwen").is_err());
        assert!(OpenAiCompat::new("127.0.0.1", 0, "qwen").is_err());
        assert!(OpenAiCompat::new("127.0.0.1", 8000, "").is_err());
    }
}
