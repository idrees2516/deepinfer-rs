//! The Strata serving sidecar: a managed `strata launch` child
//! process, plan-first, plus the launch/status/stop JSON contracts
//! it speaks (all read out of the v0.2.28 Terminal,
//! `terminal/strata_cli/launch/cmd.py` — the `--output json`
//! machine mode):
//!
//! * **plan** (`strata launch --plan --output json …`):
//!   `{"schema_version":1,"ok":true,"plan":{…},"warnings":[…]}` —
//!   the dry-run: the model it would use, the download, the
//!   settings and the warnings, without changing anything. The
//!   forward-compatibility seam: the plan object is kept as raw
//!   JSON ([`Plan::get`]) with typed accessors for the stable
//!   fields, so a Strata that adds plan fields tomorrow still
//!   parses.
//! * **serve** (`strata launch --family <f> --model <m> --yes
//!   --no-tui --port <p> --output json`):
//!   `{"schema_version":1,"ok":true,"name":…,"profile":…,"urls":[…],"reused":…,"api_key":"set"|null,"tuned":…}`
//!   on success — or `{"ok":false,"error":{"code":…,"message":…}}`,
//!   or `{"ok":true,"serving":false,"engine_problem":…,"message":…}`
//!   when the server did not come up. **The launch command returns
//!   while the server keeps running** (the Terminal's design), and
//!   by the time the reply is printed the server is up — so the
//!   sidecar reads the reply line off the child's piped stdout and
//!   keeps the child handle for teardown.
//! * **the server** the child leaves behind: OpenAI Chat
//!   Completions + Responses, Anthropic Messages and a web page at
//!   `http://127.0.0.1:<port>`; `GET /health` answers `200
//!   {"loaded": bool, …}` — the readiness probe this sidecar waits
//!   on. Authentication: the launch reply deliberately does **not**
//!   carry the key (only `"set"` / `null`); a deployment that wants
//!   one passes it through an env var
//!   ([`StrataSidecarOptions::api_key`] → `--api-key-env`).
//! * **status / stop** (`strata launch --status --output json` /
//!   `--stop`): the running launches (rows), and a stop request.
//!
//! The lifecycle is exercised end-to-end by `tests/strata_test.rs`
//! against the mock `strata` CLI (`src/bin/mock-strata-launch.rs`),
//! which honors these contracts without downloading a model — the
//! same pattern as the NInfer sidecar's mock.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};

/// How long [`StrataSidecar::spawn`] waits for the server's
/// `/health` (a model load is tens of GB from disk; the download
/// happens before the server binds, so this bounds the load only).
pub const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(900);

/// Hard cap on one response body.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// The env var the sidecar passes the API key through
/// (`--api-key-env DEEPINFER_STRATA_KEY`).
pub const API_KEY_ENV: &str = "DEEPINFER_STRATA_KEY";

/// Sidecar spawn options (the `strata launch` flags).
#[derive(Debug, Clone)]
pub struct StrataSidecarOptions {
    /// The `strata` binary (PATH is used when bare; the Terminal's
    /// install puts it there).
    pub binary: PathBuf,
    /// The family selector (`qwen`, `coder`, `unsloth`, `gyro`,
    /// `swift`, `nvfp4`, `qwen36`, `hy4-flash`, `inkling-2-mini`,
    /// `qwen4`, … — whatever the installed Terminal knows).
    pub family: String,
    /// The model / pack selector (`q2_0`, `iq2_xs`, `ud-q4_k_xl`,
    /// `sq-96`, …). `None` leaves Strata's default.
    pub model: Option<String>,
    /// `--model-path`: serve files the user already has (the
    /// "Use model files I have" lane).
    pub model_path: Option<String>,
    /// Fixed server port; `None` picks a free loopback port and
    /// passes it via `--port`.
    pub port: Option<u16>,
    /// `--context 32k|64k|128k`.
    pub context: Option<String>,
    /// The API key the server requires. When set, the child gets
    /// `--api-key-env DEEPINFER_STRATA_KEY` and the key rides in
    /// that env var (the launch reply never carries it).
    pub api_key: Option<String>,
    /// Extra CLI arguments (`--parallel`, `--vision`, `--drafting`,
    /// `--access`, `--no-api-key`, …).
    pub extra_args: Vec<String>,
    /// How long to wait for `/health` after spawn.
    pub ready_timeout: Duration,
}

impl StrataSidecarOptions {
    /// Options for `binary` launching `family` (no model: the
    /// Terminal's default), everything else default.
    pub fn new(binary: impl Into<PathBuf>, family: impl Into<String>) -> Self {
        StrataSidecarOptions {
            binary: binary.into(),
            family: family.into(),
            model: None,
            model_path: None,
            port: None,
            context: None,
            api_key: None,
            extra_args: Vec::new(),
            ready_timeout: DEFAULT_READY_TIMEOUT,
        }
    }

    fn command(&self, extra: &[&str]) -> Command {
        let mut cmd = Command::new(&self.binary);
        cmd.arg("launch")
            .arg("--family")
            .arg(&self.family)
            .args(extra);
        if self.api_key.is_some() {
            cmd.arg("--api-key-env").arg(API_KEY_ENV);
            cmd.env(API_KEY_ENV, self.api_key.clone().unwrap_or_default());
        }
        if let Some(model) = &self.model {
            cmd.arg("--model").arg(model);
        }
        if let Some(path) = &self.model_path {
            cmd.arg("--model-path").arg(path);
        }
        if let Some(context) = &self.context {
            cmd.arg("--context").arg(context);
        }
        for a in &self.extra_args {
            cmd.arg(a);
        }
        cmd.stdin(Stdio::null());
        cmd
    }
}

/// A `--plan` reply (the dry-run). The plan object is kept raw —
/// Strata grows it release by release; the accessors read the
/// stable fields.
#[derive(Debug, Clone)]
pub struct Plan {
    /// The raw `plan` object.
    pub plan: Json,
    /// The warnings the flags themselves raised.
    pub warnings: Vec<String>,
}

impl Plan {
    /// A field of the plan object (e.g. `"model"`, `"download"`).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Json> {
        match &self.plan {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The model title the plan resolved.
    #[must_use]
    pub fn model_title(&self) -> Option<&str> {
        match self.get("model") {
            Some(Json::Obj(pairs)) => {
                pairs
                    .iter()
                    .find(|(k, _)| k == "title")
                    .and_then(|(_, v)| match v {
                        Json::Str(s) => Some(s.as_str()),
                        _ => None,
                    })
            }
            _ => None,
        }
    }
}

/// A parsed `--output json` reply of any machine-mode `strata
/// launch` subcommand.
#[derive(Debug, Clone)]
pub struct LaunchReply {
    /// `ok`.
    pub ok: bool,
    /// The serving URLs (`urls`) on a successful launch.
    pub urls: Vec<String>,
    /// Whether an already-running server was reused (`reused`).
    pub reused: bool,
    /// `"set"` when an API key is on, `None` otherwise (`api_key`).
    pub api_key: Option<String>,
    /// The run-config name (`name`).
    pub name: Option<String>,
    /// The error (`ok == false`): its code and message.
    pub error: Option<(u64, String)>,
    /// A `serving: false` reply: why the engine did not start.
    pub engine_problem: Option<String>,
    /// The whole reply, kept for forward compatibility.
    pub raw: Json,
}

impl LaunchReply {
    /// Parses one JSON reply line.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the line is not the
    /// machine-mode object.
    pub fn parse(line: &str) -> Result<LaunchReply> {
        let json = Json::parse(line.trim())?;
        let Json::Obj(pairs) = &json else {
            return Err(Error::invalid(
                "strata launch replied with a non-object JSON line",
            ));
        };
        let field = |name: &str| pairs.iter().find(|(k, _)| k == name).map(|(_, v)| v);
        let ok = matches!(field("ok"), Some(Json::Bool(true)));
        if !ok {
            let (code, message) = match field("error") {
                Some(Json::Obj(err)) => {
                    let code = err
                        .iter()
                        .find(|(k, _)| k == "code")
                        .and_then(|(_, v)| match v {
                            Json::U64(n) => Some(*n),
                            _ => None,
                        })
                        .unwrap_or(0);
                    let message = err
                        .iter()
                        .find(|(k, _)| k == "message")
                        .and_then(|(_, v)| match v {
                            Json::Str(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    (code, message)
                }
                _ => (0, String::new()),
            };
            return Ok(LaunchReply {
                ok,
                urls: Vec::new(),
                reused: false,
                api_key: None,
                name: None,
                error: Some((code, message)),
                engine_problem: None,
                raw: json,
            });
        }
        let urls = match field("urls") {
            Some(Json::Arr(list)) => list
                .iter()
                .filter_map(|v| match v {
                    Json::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let api_key = match field("api_key") {
            Some(Json::Str(s)) if s == "set" => Some(s.clone()),
            _ => None,
        };
        let name = match field("name") {
            Some(Json::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let engine_problem = match field("engine_problem") {
            Some(Json::Str(s)) => Some(s.clone()),
            _ => None,
        };
        Ok(LaunchReply {
            ok,
            urls,
            reused: matches!(field("reused"), Some(Json::Bool(true))),
            api_key,
            name,
            error: None,
            engine_problem,
            raw: json,
        })
    }

    /// The base URL of the serving server (the `127.0.0.1` one when
    /// several — the LAN/tunnel variants come after).
    #[must_use]
    pub fn base_url(&self) -> Option<&str> {
        self.urls
            .iter()
            .find(|u| u.contains("127.0.0.1"))
            .or_else(|| self.urls.first())
            .map(String::as_str)
    }
}

/// Runs `strata launch --plan … --output json` and parses the reply
/// (nothing is changed; the plan is the dry-run).
///
/// # Errors
/// [`Error::Io`] when the binary cannot run; [`Error::InvalidArgument`]
/// when the reply is not the machine-mode object or the plan failed.
pub fn plan(options: &StrataSidecarOptions) -> Result<Plan> {
    let mut cmd = options.command(&["--plan", "--yes", "--no-tui", "--output", "json"]);
    let out = run_capture(&mut cmd)?;
    let line = machine_line(&out)?;
    let reply = LaunchReply::parse(&line)?;
    ensure!(
        reply.ok,
        InvalidArgument,
        "the plan failed: {}",
        reply
            .error
            .as_ref()
            .map(|(_, m)| m.clone())
            .unwrap_or_else(|| "unknown error".to_string())
    );
    let warnings = match &reply.raw {
        Json::Obj(pairs) => pairs
            .iter()
            .find(|(k, _)| k == "warnings")
            .map(|(_, v)| match v {
                Json::Arr(list) => list
                    .iter()
                    .filter_map(|w| match w {
                        Json::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let plan_obj = reply
        .raw
        .get("plan")
        .cloned()
        .unwrap_or_else(|| Json::Obj(Vec::new()));
    Ok(Plan {
        plan: plan_obj,
        warnings,
    })
}

/// `strata launch --status --output json`: the running launches.
///
/// # Errors
/// [`Error::Io`] when the binary cannot run;
/// [`Error::InvalidArgument`] on a malformed reply.
pub fn status(binary: &Path, extra_args: &[String]) -> Result<Vec<Json>> {
    let mut cmd = Command::new(binary);
    cmd.arg("launch")
        .arg("--status")
        .arg("--output")
        .arg("json");
    for a in extra_args {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::null());
    let out = run_capture(&mut cmd)?;
    let json = Json::parse(machine_line(&out)?.trim())?;
    let Json::Obj(pairs) = &json else {
        return Err(Error::invalid(
            "strata launch --status replied with a non-object",
        ));
    };
    let ok = matches!(
        pairs.iter().find(|(k, _)| k == "ok"),
        Some((_, Json::Bool(true)))
    );
    ensure!(
        ok,
        InvalidArgument,
        "strata launch --status did not report ok"
    );
    Ok(match pairs.iter().find(|(k, _)| k == "running") {
        Some((_, Json::Arr(rows))) => rows.clone(),
        _ => Vec::new(),
    })
}

/// `strata launch --stop` (the reply shape is not machine-pinned; a
/// non-zero exit is surfaced).
///
/// # Errors
/// [`Error::Io`] when the binary cannot run or exits non-zero.
pub fn stop(binary: &Path, extra_args: &[String]) -> Result<()> {
    let mut cmd = Command::new(binary);
    cmd.arg("launch").arg("--stop");
    for a in extra_args {
        cmd.arg(a);
    }
    cmd.stdin(Stdio::null());
    let out = cmd
        .output()
        .map_err(|e| Error::Io(format!("run {}: {e}", cmd.get_program().to_string_lossy())))?;
    ensure!(
        out.status.success(),
        Io,
        "strata launch --stop exited with {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
            .chars()
            .take(256)
            .collect::<String>()
    );
    Ok(())
}

/// A running `strata launch` sidecar: the launch command runs to
/// completion while **the server keeps running behind it** (the
/// Terminal's design — the reply line is read off the child's
/// piped stdout, the child handle is kept, and the HTTP server on
/// the port is what [`StrataSidecar::chat`] /
/// [`StrataSidecar::chat_stream`] drive). [`StrataSidecar::stop`]
/// is the supported teardown (`strata launch --stop`).
#[derive(Debug)]
pub struct StrataSidecar {
    child: Option<Child>,
    port: u16,
    api_key: Option<String>,
    model_label: String,
    name: Option<String>,
}

impl StrataSidecar {
    /// Spawns `strata launch … --yes --no-tui --port <p> --output
    /// json`, parses the launch reply and waits for the server's
    /// `/health`.
    ///
    /// # Errors
    /// [`Error::Io`] when the binary cannot run; [`Error::InvalidArgument`]
    /// when the launch failed (`ok == false`), reported
    /// `serving: false`, or the server never became healthy in
    /// time.
    pub fn spawn(options: &StrataSidecarOptions) -> Result<StrataSidecar> {
        let port = match options.port {
            Some(p) => p,
            None => free_loopback_port()?,
        };
        let mut cmd = options.command(&[
            "--yes",
            "--no-tui",
            "--port",
            &port.to_string(),
            "--output",
            "json",
        ]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| Error::Io(format!("spawn strata: {e}")))?;
        // The launch prints one JSON object when the server is up
        // (a download's progress goes to stderr / the download
        // service), then exits and leaves the server running. Read
        // the reply line; the child handle is kept for teardown.
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Io("strata launch stdout was not piped".into()))?;
        let line = {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let deadline = Instant::now() + options.ready_timeout;
            loop {
                line.clear();
                let n = reader
                    .read_line(&mut line)
                    .map_err(|e| Error::Io(format!("read strata launch reply: {e}")))?;
                ensure!(
                    n > 0 || Instant::now() < deadline,
                    InvalidArgument,
                    "strata launch exited before printing its reply"
                );
                if n == 0 {
                    // Child gone without a reply.
                    break;
                }
                if line.contains("schema_version") {
                    break;
                }
            }
            line
        };
        let reply = LaunchReply::parse(&line)?;
        if !reply.ok {
            let (code, message) = reply.error.clone().unwrap_or((0, "unknown error".into()));
            return Err(Error::invalid(format!(
                "strata launch failed (code {code}): {message}"
            )));
        }
        if reply.engine_problem.is_some() || reply.base_url().is_none() {
            return Err(Error::invalid(format!(
                "strata launch did not serve: {}",
                reply
                    .engine_problem
                    .unwrap_or_else(|| "no serving URL in the reply".to_string())
            )));
        }
        let sidecar = StrataSidecar {
            child: Some(child),
            port,
            api_key: options.api_key.clone(),
            model_label: options
                .model
                .clone()
                .unwrap_or_else(|| options.family.clone()),
            name: reply.name,
        };
        sidecar.wait_ready(options.ready_timeout)?;
        Ok(sidecar)
    }

    /// The server port.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// The model label (the model selector, else the family) — the
    /// routing key of the proxy.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model_label
    }

    /// The run-config name the launch reported.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// The base URL of the server.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Waits for `GET /health` to answer 200 with a JSON body
    /// (`{"loaded": bool, …}`).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the deadline passes.
    pub fn wait_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok((status, body)) = self.http_get("/health") {
                if status == 200 && Json::parse(&body).is_ok() {
                    return Ok(());
                }
            }
            ensure!(
                Instant::now() < deadline,
                InvalidArgument,
                "the Strata server on port {} did not answer /health in {}s",
                self.port,
                timeout.as_secs()
            );
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    /// `GET /health`.
    ///
    /// # Errors
    /// [`Error::Io`] on transport failure.
    pub fn health(&self) -> Result<(u16, String)> {
        self.http_get("/health")
    }

    /// One non-streaming chat completion against
    /// `/v1/chat/completions` (the OpenAI-shaped body passed
    /// through verbatim).
    ///
    /// # Errors
    /// [`Error::Io`] on transport failure; [`Error::InvalidArgument`]
    /// on a non-2xx answer.
    pub fn chat(&self, body: &str) -> Result<String> {
        let (status, out) = self.http_post("/v1/chat/completions", body)?;
        ensure!(
            (200..300).contains(&status),
            InvalidArgument,
            "strata chat on port {} answered {status}: {}",
            self.port,
            out.chars().take(512).collect::<String>()
        );
        Ok(out)
    }

    /// One streaming chat completion: every SSE `data:` payload
    /// handed to `on_data` as it arrives (the `[DONE]` sentinel
    /// included).
    ///
    /// # Errors
    /// [`Error::Io`] on transport failure; [`Error::InvalidArgument`]
    /// on a non-2xx answer.
    pub fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()> {
        chat_stream_sse(self.port, &self.api_key, body, on_data)
    }

    /// Whether the child process has exited (the launch command —
    /// the server behind it outlives it by design).
    #[must_use]
    pub fn has_child_exited(&mut self) -> bool {
        self.child
            .as_mut()
            .map(|c| c.try_wait().map(|w| w.is_some()).unwrap_or(true))
            .unwrap_or(true)
    }

    /// Kills the launch child (the server it left behind is the
    /// Terminal's `strata launch --stop` to stop; [`stop`] wraps
    /// that).
    pub fn kill_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Requests `strata launch --stop` (the supported teardown: the
    /// server, not just the launcher, stops).
    ///
    /// # Errors
    /// [`Error::Io`] when the binary cannot run.
    pub fn stop(&mut self, binary: &Path, extra_args: &[String]) -> Result<()> {
        self.kill_child();
        stop(binary, extra_args)
    }

    fn http_get(&self, path: &str) -> Result<(u16, String)> {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .map_err(|e| Error::Io(format!("connect 127.0.0.1:{}: {e}", self.port)))?;
        write_all(
            &mut stream,
            &format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}Connection: close\r\n\r\n",
                self.port,
                auth_header(&self.api_key)
            ),
        )?;
        read_response(&mut stream, MAX_RESPONSE_BYTES)
    }

    fn http_post(&self, path: &str, body: &str) -> Result<(u16, String)> {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .map_err(|e| Error::Io(format!("connect 127.0.0.1:{}: {e}", self.port)))?;
        write_all(
            &mut stream,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}Content-Type: \
                 application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                self.port,
                auth_header(&self.api_key),
                body.len()
            ),
        )?;
        read_response(&mut stream, MAX_RESPONSE_BYTES)
    }
}

impl Drop for StrataSidecar {
    fn drop(&mut self) {
        self.kill_child();
    }
}

/// The `Authorization: Bearer …` header line when a key is set.
fn auth_header(api_key: &Option<String>) -> String {
    match api_key {
        Some(key) => format!("Authorization: Bearer {key}\r\n"),
        None => String::new(),
    }
}

/// The machine-mode JSON line out of a command's stdout (the first
/// line that carries `schema_version`).
fn machine_line(stdout: &str) -> Result<String> {
    stdout
        .lines()
        .find(|l| l.contains("schema_version"))
        .map(str::to_string)
        .ok_or_else(|| {
            Error::invalid(format!(
                "strata launch printed no machine-mode JSON line: {}",
                stdout.chars().take(256).collect::<String>()
            ))
        })
}

/// Runs a command and captures stdout (the machine-mode replies are
/// printed on stdout; stderr goes to our stderr). A non-zero exit is
/// **not** an error here: a machine-mode failure (`ok: false`) exits
/// with the error's code *and* prints its JSON line — the caller
/// parses the line first.
fn run_capture(cmd: &mut Command) -> Result<String> {
    let out = cmd
        .output()
        .map_err(|e| Error::Io(format!("run {}: {e}", cmd.get_program().to_string_lossy())))?;
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Picks a free loopback port by binding and dropping a listener.
fn free_loopback_port() -> Result<u16> {
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).map_err(|e| Error::Io(format!("bind: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| Error::Io(format!("local addr: {e}")))?
        .port();
    drop(listener);
    Ok(port)
}

/// Writes a request (all of it).
fn write_all(stream: &mut TcpStream, req: &str) -> Result<()> {
    stream
        .write_all(req.as_bytes())
        .map_err(|e| Error::Io(format!("write: {e}")))?;
    stream.flush().map_err(|e| Error::Io(format!("flush: {e}")))
}

/// Reads one HTTP response: status line, headers, body (bounded by
/// `max`; `Connection: close` semantics).
fn read_response(stream: &mut TcpStream, max: usize) -> Result<(u16, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| Error::Io(format!("read: {e}")))?;
        if n == 0 {
            break;
        }
        ensure!(
            buf.len() + n <= max,
            CapacityExceeded,
            "the Strata server's answer exceeds {max} bytes"
        );
        buf.extend_from_slice(&chunk[..n]);
        if let Some(header_end) = find_subslice(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
            if let Some(len) = content_length(&head) {
                if buf.len() >= header_end + 4 + len {
                    break;
                }
            }
        }
    }
    let header_end =
        find_subslice(&buf, b"\r\n\r\n").ok_or_else(|| Error::Io("no HTTP header end".into()))?;
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| Error::Io(format!("no HTTP status in {head:?}")))?;
    let body = buf[header_end + 4..].to_vec();
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(&body)?
    } else {
        body
    };
    Ok((status, String::from_utf8_lossy(&body).into_owned()))
}

/// One streaming chat completion, SSE `data:` payloads delivered as
/// they arrive (used by [`StrataSidecar::chat_stream`]; the plain
/// reader above cannot stream).
///
/// # Errors
/// [`Error::Io`] on transport failure; [`Error::InvalidArgument`] on
/// a non-2xx answer.
pub fn chat_stream_sse(
    port: u16,
    api_key: &Option<String>,
    body: &str,
    on_data: &mut dyn FnMut(&str),
) -> Result<()> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| Error::Io(format!("connect 127.0.0.1:{port}: {e}")))?;
    write_all(
        &mut stream,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{}Content-Type: \
             application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            auth_header(api_key),
            body.len()
        ),
    )?;
    let mut pending = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut saw_status = false;
    // The whole reply (header + events) may arrive in one burst, and
    // the sender may close right after — data lines are drained
    // after every read AND once more when the stream ends.
    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| Error::Io(format!("read: {e}")))?;
        if n > 0 {
            pending.extend_from_slice(&chunk[..n]);
        }
        if !saw_status {
            let Some(header_end) = find_subslice(&pending, b"\r\n\r\n") else {
                ensure!(n > 0, Io, "the Strata stream closed before its headers");
                continue;
            };
            let head = String::from_utf8_lossy(&pending[..header_end]).to_string();
            let status = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|c| c.parse::<u16>().ok())
                .unwrap_or(0);
            ensure!(
                (200..300).contains(&status),
                InvalidArgument,
                "strata stream on port {port} answered {status}"
            );
            pending.drain(..header_end + 4);
            saw_status = true;
        }
        if drain_sse_lines(&mut pending, on_data) {
            return Ok(());
        }
        ensure!(
            pending.len() <= MAX_RESPONSE_BYTES,
            CapacityExceeded,
            "the Strata server's stream exceeds {MAX_RESPONSE_BYTES} bytes"
        );
        if n == 0 {
            return Ok(());
        }
    }
}

/// Drains complete `data:` lines out of `pending`; `true` when the
/// `[DONE]` sentinel was among them.
fn drain_sse_lines(pending: &mut Vec<u8>, on_data: &mut dyn FnMut(&str)) -> bool {
    while let Some(pos) = find_subslice(pending, b"\n") {
        let line: Vec<u8> = pending.drain(..=pos).collect();
        let line = String::from_utf8_lossy(&line).trim().to_string();
        if let Some(payload) = line.strip_prefix("data:") {
            let payload = payload.trim();
            on_data(payload);
            if payload == "[DONE]" {
                return true;
            }
        }
    }
    false
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn content_length(head: &str) -> Option<usize> {
    for line in head.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                return v.trim().parse().ok();
            }
        }
    }
    None
}

/// RFC 7230 chunked decoding.
fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = body;
    loop {
        let line_end = find_subslice(rest, b"\r\n")
            .ok_or_else(|| Error::Io("chunked body without a size line".into()))?;
        let size_line = String::from_utf8_lossy(&rest[..line_end]).to_string();
        let size_hex = size_line.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|e| Error::Io(format!("chunk size {size_hex:?}: {e}")))?;
        let after = line_end + 2;
        if size == 0 {
            break;
        }
        ensure!(
            rest.len() >= after + size,
            Io,
            "chunked body cut short ({size_hex})"
        );
        out.extend_from_slice(&rest[after..after + size]);
        rest = &rest[after + size..];
        if rest.starts_with(b"\r\n") {
            rest = &rest[2..];
        }
    }
    Ok(out)
}
