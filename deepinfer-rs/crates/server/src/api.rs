//! The HTTP API layer: OpenAI-compatible routes on top of the serving
//! engine, with SSE streaming, stop sequences, cancellation, auth and
//! request limits.
//!
//! Routes:
//!
//! | Method | Path | Purpose |
//! |---|---|---|
//! | GET | `/health` | liveness + engine status |
//! | GET | `/v1/models` | model list (the served model) |
//! | POST | `/v1/chat/completions` | chat API (template + stream) |
//! | POST | `/v1/completions` | legacy completions API |
//! | GET | `/metrics` | Prometheus text |
//! | POST | `/admin/shutdown` | graceful drain (auth required) |
//!
//! Error bodies follow the OpenAI shape
//! `{"error":{"message","type","param","code"}}`.
//!
//! Cancellation: a streaming response whose write fails aborts the
//! generation; the request deadline (server config) bounds every
//! request. Stop strings are matched against the detokenized text and
//! truncate the completion (OpenAI semantics: the stop text is not
//! part of the completion).

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};
use deepinfer_sampler::{SamplingParams, SchemaType, StructuredOutputArgs};

use crate::chat::{render_chat_template, ChatMessage, DeltaDecoder};
use crate::config::ServerConfig;
use crate::engine::{Finish, ServingHandle, StreamEvent, Submit};
use crate::http::{ChunkedWriter, HttpRequest, Response};
use crate::metrics::{unix_now, SharedMetrics};
use crate::proxy::ProxyOutcome;

/// Per-connection context shared by all workers.
pub struct ApiCtx {
    /// Server configuration.
    pub cfg: ServerConfig,
    /// The serving engine.
    pub engine: ServingHandle,
    /// The tessera sidecar, when the server routes to one (see
    /// [`crate::tessera`] and `docs/TESSERA.md`).
    pub tessera: Option<Arc<deepinfer_tessera::sidecar::TesseraServe>>,
    /// The managed NInfer sidecar, when the server routes to one
    /// (see [`crate::foreign`] and `docs/ENGINES-2026.md`).
    pub ninfer: Option<Arc<deepinfer_tessera::ninfer::NinferServe>>,
    /// The attached remote OpenAI-compatible endpoint, when set
    /// (see [`crate::foreign`] and `docs/ENGINES-2026.md`).
    pub compat: Option<Arc<deepinfer_tessera::ninfer::OpenAiCompat>>,
    /// The managed Strata sidecar, when the server routes to one
    /// (see [`crate::foreign`], `deepinfer_strata::sidecar` and
    /// `docs/STRATA.md`).
    pub strata: Option<Arc<deepinfer_strata::sidecar::StrataSidecar>>,
    /// Metrics.
    pub metrics: SharedMetrics,
    /// Engine kind label (`cpu` / `gpu`).
    pub engine_kind: String,
    /// Tokenizer used to encode prompts / decode tokens.
    pub tokenizer: Box<dyn deepinfer_core::tokenizer::Tokenizer>,
    /// EOS token id.
    pub eos_id: u32,
    /// Per-token byte table (fast detokenization).
    pub vocab_bytes: Vec<Vec<u8>>,
    next_id: std::sync::atomic::AtomicU64,
}

impl ApiCtx {
    /// Builds the context.
    pub fn new(
        cfg: ServerConfig,
        engine: ServingHandle,
        metrics: SharedMetrics,
        engine_kind: &str,
        tokenizer: Box<dyn deepinfer_core::tokenizer::Tokenizer>,
        eos_id: u32,
        vocab_bytes: Vec<Vec<u8>>,
    ) -> ApiCtx {
        ApiCtx {
            cfg,
            engine,
            tessera: None,
            ninfer: None,
            compat: None,
            strata: None,
            metrics,
            engine_kind: engine_kind.to_string(),
            tokenizer,
            eos_id,
            vocab_bytes,
            next_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// Attaches a tessera sidecar (enables the proxy route; see
    /// [`crate::tessera`]).
    pub fn with_tessera(
        mut self,
        serve: Option<Arc<deepinfer_tessera::sidecar::TesseraServe>>,
    ) -> ApiCtx {
        self.tessera = serve;
        self
    }

    /// Attaches the foreign-engine proxy routes: the managed NInfer
    /// sidecar and the remote OpenAI-compatible endpoint (see
    /// [`crate::foreign`]).
    pub fn with_foreign(
        mut self,
        ninfer: Option<Arc<deepinfer_tessera::ninfer::NinferServe>>,
        compat: Option<Arc<deepinfer_tessera::ninfer::OpenAiCompat>>,
        strata: Option<Arc<deepinfer_strata::sidecar::StrataSidecar>>,
    ) -> ApiCtx {
        self.ninfer = ninfer;
        self.compat = compat;
        self.strata = strata;
        self
    }

    fn next_completion_id(&self, prefix: &str) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n:012}")
    }

    fn token_bytes(&self, tok: u32) -> &[u8] {
        self.vocab_bytes
            .get(tok as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

/// An OpenAI-style error body.
fn error_body(message: &str, kind: &str, code: &str) -> String {
    Json::Obj(vec![(
        "error".to_string(),
        Json::Obj(vec![
            ("message".to_string(), Json::Str(message.to_string())),
            ("type".to_string(), Json::Str(kind.to_string())),
            ("param".to_string(), Json::Null),
            ("code".to_string(), Json::Str(code.to_string())),
        ]),
    )])
    .to_json_string()
}

fn bad_request(message: &str, code: &str) -> Response {
    Response::json(400, error_body(message, "invalid_request_error", code))
}

fn unauthorized(message: &str) -> Response {
    Response::json(
        401,
        error_body(message, "invalid_request_error", "invalid_api_key"),
    )
}

fn unavailable(message: &str) -> Response {
    Response::json(
        503,
        error_body(message, "server_error", "service_unavailable"),
    )
}

fn internal_error(message: &str) -> Response {
    Response::json(500, error_body(message, "server_error", "internal_error"))
}

/// Adds the CORS header to a response.
fn cors(ctx: &ApiCtx, r: Response) -> Response {
    r.header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin)
}

/// Routes one request; returns `None` when the response was already
/// written to the socket (streaming).
pub fn route(ctx: &Arc<ApiCtx>, stream: &mut TcpStream, req: &HttpRequest) -> Option<Response> {
    let route_idx = crate::metrics::Metrics::route_index(&req.path);
    ctx.metrics.requests[route_idx].add(1);

    if req.method == "OPTIONS" {
        return Some(
            Response::empty(204)
                .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin)
                .header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                .header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type",
                )
                .header("Access-Control-Max-Age", "86400"),
        );
    }

    // Auth: the /v1 and /admin surfaces; health/metrics stay open.
    if req.path.starts_with("/v1/") || req.path.starts_with("/admin/") {
        if let Some(key) = &ctx.cfg.api_key {
            match req.bearer_token() {
                Some(t) if t == key => {}
                _ => {
                    ctx.metrics.failures[route_idx].add(1);
                    return Some(
                        unauthorized("missing or invalid API key")
                            .header("WWW-Authenticate", "Bearer")
                            .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin),
                    );
                }
            }
        }
    }

    // P/D prefill role: this process produces KV transfers, not
    // tokens — generation endpoints answer 503 with the role hint
    // (health, metrics and admin stay fully live).
    if matches!(
        crate::pd::PdRole::parse(&ctx.cfg.pd_role).unwrap_or_default(),
        crate::pd::PdRole::Prefill
    ) && matches!(
        (req.method.as_str(), req.path.as_str()),
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions")
    ) {
        ctx.metrics.failures[route_idx].add(1);
        return Some(unavailable(
            "this server runs the P/D prefill role; route generation to the decode-role peer",
        ));
    }

    // Tessera sidecar proxy: takes the generation routes for
    // model-matched (or route-all) requests; everything else falls
    // through to the native engine.
    match crate::tessera::try_route(ctx, stream, req) {
        ProxyOutcome::Native => {}
        ProxyOutcome::Handled(response) => return Some(cors(ctx, response)),
        ProxyOutcome::Streamed => return None,
    }

    // Foreign-engine proxies (NInfer sidecar, OpenAI-compatible
    // endpoint): the same generation-route rule, NInfer first then
    // the compat endpoint; native-model requests never match.
    match crate::foreign::try_route(ctx, stream, req) {
        ProxyOutcome::Native => {}
        ProxyOutcome::Handled(response) => return Some(cors(ctx, response)),
        ProxyOutcome::Streamed => return None,
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => Some(health(ctx)),
        ("GET", "/v1/models") => Some(list_models(ctx)),
        ("POST", "/v1/chat/completions") => chat_completions(ctx, stream, req),
        ("POST", "/v1/completions") => completions(ctx, stream, req),
        ("GET", "/metrics") => Some(metrics_endpoint(ctx)),
        ("POST", "/admin/shutdown") => {
            ctx.engine.shutdown();
            Some(Response::json(200, r#"{"status":"draining"}"#))
        }
        (m, p) if matches!(p, "/health" | "/v1/models" | "/metrics") => {
            ctx.metrics.failures[route_idx].add(1);
            Some(bad_request(
                &format!("method {m} not allowed on {p}"),
                "method_not_allowed",
            ))
        }
        _ => {
            ctx.metrics.failures[route_idx].add(1);
            Some(bad_request(
                &format!("unknown route {} {}", req.method, req.path),
                "not_found",
            ))
        }
    }
}

fn health(ctx: &ApiCtx) -> Response {
    let status = if ctx.engine.failed() {
        "degraded"
    } else {
        "ok"
    };
    let code = if ctx.engine.failed() { 503 } else { 200 };
    let mut fields = vec![
        ("status".to_string(), Json::Str(status.to_string())),
        ("engine".to_string(), Json::Str(ctx.engine_kind.clone())),
        ("model".to_string(), Json::Str(ctx.cfg.model_name.clone())),
        (
            "device_ordinal".to_string(),
            match ctx.cfg.device_ordinal {
                Some(o) => Json::U64(o as u64),
                None => Json::Null,
            },
        ),
        (
            "active_requests".to_string(),
            Json::U64(ctx.metrics.engine_active.get()),
        ),
        (
            "queued_requests".to_string(),
            Json::U64(ctx.metrics.engine_queued.get()),
        ),
        (
            "uptime_seconds".to_string(),
            Json::F64(ctx.metrics.uptime_secs()),
        ),
    ];
    if let (Some(size), Some(rank)) = (ctx.cfg.world_size, ctx.cfg.world_rank) {
        fields.push((
            "world".to_string(),
            Json::Obj(vec![
                ("size".to_string(), Json::U64(size as u64)),
                ("rank".to_string(), Json::U64(rank as u64)),
            ]),
        ));
    }
    let body = Json::Obj(fields).to_json_string();
    cors(ctx, Response::json(code, body))
}

fn list_models(ctx: &ApiCtx) -> Response {
    let body = Json::Obj(vec![
        ("object".to_string(), Json::Str("list".to_string())),
        (
            "data".to_string(),
            Json::Arr(vec![Json::Obj(vec![
                ("id".to_string(), Json::Str(ctx.cfg.model_name.clone())),
                ("object".to_string(), Json::Str("model".to_string())),
                ("created".to_string(), Json::U64(unix_now())),
                ("owned_by".to_string(), Json::Str("deepinfer".to_string())),
            ])]),
        ),
    ])
    .to_json_string();
    cors(ctx, Response::json(200, body))
}

fn metrics_endpoint(ctx: &ApiCtx) -> Response {
    let text =
        crate::metrics::render_prometheus(&ctx.metrics, &ctx.cfg.model_name, &ctx.engine_kind);
    Response::text(200, text)
}

// ---------------------------------------------------------------------------
// request-body parsing
// ---------------------------------------------------------------------------

/// Sampling knobs parsed from either API's JSON body.
#[derive(Debug, Clone)]
struct ApiParams {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<u64>,
    max_tokens: usize,
    stream: bool,
    stops: Vec<String>,
    so: Option<StructuredOutputArgs>,
    include_usage: bool,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    logit_bias: Vec<(u32, f32)>,
    logprobs: bool,
    top_logprobs: usize,
    /// Parallel completions per request (`1..=8`; OpenAI `n`).
    n: usize,
}

fn parse_api_params(ctx: &Arc<ApiCtx>, body: &Json) -> Result<ApiParams> {
    let mut p = ApiParams {
        temperature: body
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        top_p: body.get("top_p").and_then(|v| v.as_f64()).map(|v| v as f32),
        top_k: body
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        min_p: body.get("min_p").and_then(|v| v.as_f64()).map(|v| v as f32),
        seed: body.get("seed").and_then(|v| v.as_u64()),
        max_tokens: body
            .get("max_tokens")
            .or_else(|| body.get("max_completion_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(ctx.cfg.max_tokens_cap),
        stream: body
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        stops: Vec::new(),
        so: None,
        include_usage: false,
        presence_penalty: body
            .get("presence_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        frequency_penalty: body
            .get("frequency_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        repetition_penalty: body
            .get("repetition_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        logit_bias: Vec::new(),
        logprobs: body
            .get("logprobs")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        top_logprobs: body
            .get("top_logprobs")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0),
        n: body
            .get("n")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1),
    };
    ensure!(
        p.max_tokens >= 1,
        InvalidArgument,
        "max_tokens must be >= 1"
    );
    ensure!(
        p.max_tokens <= ctx.cfg.max_tokens_cap,
        InvalidArgument,
        "max_tokens {} exceeds the server cap {}",
        p.max_tokens,
        ctx.cfg.max_tokens_cap
    );
    if let Some(stops) = body.get("stop") {
        match stops {
            Json::Str(s) => p.stops.push(s.clone()),
            Json::Arr(items) => {
                ensure!(
                    items.len() <= 4,
                    InvalidArgument,
                    "at most 4 stop sequences"
                );
                for it in items {
                    let Some(s) = it.as_str() else {
                        return Err(Error::invalid("stop items must be strings"));
                    };
                    ensure!(
                        !s.is_empty(),
                        InvalidArgument,
                        "stop sequences must be non-empty"
                    );
                    p.stops.push(s.to_string());
                }
            }
            _ => {
                return Err(Error::invalid(
                    "stop must be a string or an array of strings",
                ))
            }
        }
    }
    if let Some(rf) = body.get("response_format") {
        let ty = rf.str_field("type").unwrap_or("");
        ensure!(
            ty == "json_schema" || ty == "json_object",
            InvalidArgument,
            "response_format.type must be json_schema or json_object"
        );
        let schema = if ty == "json_schema" {
            let js = rf
                .get("json_schema")
                .ok_or_else(|| Error::invalid("response_format.json_schema is required"))?;
            let inner = js.str_field("schema").unwrap_or("");
            if inner.trim().is_empty() {
                "{}"
            } else {
                inner
            }
        } else {
            "{}"
        };
        p.so = Some(StructuredOutputArgs {
            schema_type: SchemaType::Json,
            schema: schema.to_string(),
        });
    }
    if let Some(so) = body.get("structured_output") {
        // Native extension: {"structured_output": {"type": "ebnf"|"regex"|"json", "schema": "..."}}.
        let ty = so.str_field("type").unwrap_or("ebnf");
        let schema = so
            .str_field("schema")
            .ok_or_else(|| Error::invalid("structured_output.schema is required"))?;
        let st = match ty {
            "ebnf" => SchemaType::Ebnf,
            "regex" => SchemaType::Regex,
            "json" => SchemaType::Json,
            other => {
                return Err(Error::invalid(format!(
                    "structured_output.type must be ebnf|regex|json, got {other:?}"
                )))
            }
        };
        p.so = Some(StructuredOutputArgs {
            schema_type: st,
            schema: schema.to_string(),
        });
    }
    if let Some(opts) = body.get("stream_options") {
        if let Some(iu) = opts.get("include_usage").and_then(|v| v.as_bool()) {
            p.include_usage = iu;
        }
    }
    for (name, v) in [
        ("presence_penalty", p.presence_penalty),
        ("frequency_penalty", p.frequency_penalty),
    ] {
        if let Some(v) = v {
            ensure!(
                v.is_finite() && (-2.0..=2.0).contains(&v),
                InvalidArgument,
                "{name} must lie in [-2.0, 2.0] (got {v})"
            );
        }
    }
    if let Some(rp) = p.repetition_penalty {
        ensure!(
            rp.is_finite() && rp > 0.0 && rp <= 2.0,
            InvalidArgument,
            "repetition_penalty must lie in (0.0, 2.0] (got {rp})"
        );
    }
    if let Some(lb) = body.get("logit_bias") {
        let obj = match lb {
            Json::Null => Json::Obj(Vec::new()),
            Json::Obj(_) => lb.clone(),
            _ => {
                return Err(Error::invalid(
                    "logit_bias must be an object of {token_id: bias}",
                ))
            }
        };
        let Json::Obj(entries) = &obj else {
            unreachable!("matched above")
        };
        ensure!(
            entries.len() <= 300,
            InvalidArgument,
            "logit_bias supports at most 300 entries (got {})",
            entries.len()
        );
        for (k, v) in entries {
            let id: u32 = k
                .parse()
                .map_err(|_| Error::invalid("logit_bias keys must be numeric token ids"))?;
            let bias = v
                .as_f64()
                .ok_or_else(|| Error::invalid("logit_bias values must be numbers"))?;
            ensure!(
                bias.is_finite() && bias.abs() <= 100.0,
                InvalidArgument,
                "logit_bias for token {id} must be a finite value in [-100, 100] (got {bias})"
            );
            p.logit_bias.push((id, bias as f32));
        }
    }
    ensure!(
        p.top_logprobs <= 20,
        InvalidArgument,
        "top_logprobs must not exceed 20 (got {})",
        p.top_logprobs
    );
    ensure!(
        p.top_logprobs == 0 || p.logprobs,
        InvalidArgument,
        "top_logprobs requires logprobs = true"
    );
    ensure!(
        p.n >= 1 && p.n <= 8,
        InvalidArgument,
        "n (parallel completions) must lie in [1, 8] (got {})",
        p.n
    );
    Ok(p)
}

fn build_sampling(api: &ApiParams, choice: usize) -> SamplingParams {
    SamplingParams {
        temperature: api.temperature.unwrap_or(1.0),
        top_p: api.top_p.unwrap_or(1.0),
        top_k: api.top_k.unwrap_or(0),
        min_p: api.min_p.unwrap_or(0.0),
        seq_seed: match api.seed {
            Some(s) => Some(s.wrapping_add(choice as u64)),
            // n > 1 without an explicit seed pins per-choice streams to
            // (default base + choice index) so replays are reproducible
            // (the engine's seq-derived seeds depend on arrival order).
            None if choice == 0 => None,
            None => Some(deepinfer_sampler::DEFAULT_SEQ_SEED.wrapping_add(choice as u64)),
        },
        so_args: api.so.clone(),
        max_tokens: api.max_tokens,
        presence_penalty: api.presence_penalty.unwrap_or(0.0),
        frequency_penalty: api.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: api.repetition_penalty.unwrap_or(1.0),
        logit_bias: api.logit_bias.clone(),
        logprobs: api.logprobs,
        top_logprobs: api.top_logprobs,
    }
}

/// Encodes text, validating ids against the vocabulary and the
/// configured prompt-token cap (token-budget admission control: an
/// over-long prompt is rejected before it can squeeze the scheduler).
fn encode_prompt(ctx: &Arc<ApiCtx>, text: &str) -> Result<Vec<u32>> {
    let ids = ctx.tokenizer.encode(text)?;
    ensure!(
        !ids.is_empty(),
        InvalidArgument,
        "prompt encoded to zero tokens"
    );
    ensure!(
        ids.len() <= ctx.cfg.max_prompt_tokens,
        InvalidArgument,
        "prompt of {} tokens exceeds max_prompt_tokens ({}); raise \
         DEEPINFER_SERVER_MAX_PROMPT_TOKENS or shorten the prompt",
        ids.len(),
        ctx.cfg.max_prompt_tokens
    );
    Ok(ids)
}

// ---------------------------------------------------------------------------
// generation drivers
// ---------------------------------------------------------------------------

/// What a generation produced.
struct GenOutcome {
    text: String,
    completion_tokens: usize,
    finish: Finish,
    /// Per-token logprob payloads (empty unless `logprobs` was
    /// requested).
    logprobs: Vec<LogprobEntry>,
    /// The completion's token ids (the E3 scoring input).
    tokens: Vec<u32>,
    /// E3 (EBM rerank): the sequence energy the engine scored this
    /// choice with (`None` until rerank runs, or when this choice did
    /// not complete).
    energy: Option<f64>,
}

/// One token's logprob payload (the OpenAI `logprobs` contract).
#[derive(Debug, Clone)]
struct LogprobEntry {
    /// The token id.
    token: u32,
    /// `ln P(token)`; `None` when the engine could not report it.
    logprob: Option<f32>,
    /// The `top_logprobs` runner-ups (empty when not requested).
    top_logprobs: Vec<(u32, f32)>,
}

/// A streamed delta out of one generation: a text delta (which the
/// client may reject, aborting the generation), or — for `logprobs`
/// requests — a token-level logprob event riding alongside the text.
enum GenDelta<'a> {
    /// Decoded text bytes.
    Text(&'a str),
    /// One token's logprob payload.
    TokenLogprobs {
        /// The token id.
        token: u32,
        /// `ln P(token)`.
        logprob: Option<f32>,
        /// The runner-up list.
        top_logprobs: &'a [(u32, f32)],
    },
}

/// One generation's event drain: converts token events into text
/// deltas and logprob payloads, applies stop strings and the deadline,
/// and reports the outcome. `on_delta` receives every event (text and
/// logprobs); returning `false` on a **text** delta signals client
/// disconnect (the generation is aborted; the drain still consumes
/// `Finish`).
fn drain_generation(
    ctx: &Arc<ApiCtx>,
    rx: std::sync::mpsc::Receiver<StreamEvent>,
    api: &ApiParams,
    mut on_delta: impl FnMut(GenDelta<'_>) -> bool,
    deadline: Instant,
) -> GenOutcome {
    let mut decoder = DeltaDecoder::new();
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut finish: Option<Finish> = None;
    let mut request_id: Option<u64> = None;
    let mut stopped = false;
    let want_lp = api.logprobs;
    let mut logprobs = Vec::new();
    let mut tokens: Vec<u32> = Vec::new();

    loop {
        if Instant::now() > deadline {
            if let Some(id) = request_id {
                ctx.engine.abort(id);
            }
            ctx.metrics.aborted_requests.add(1);
            finish = Some(Finish::Error("request deadline exceeded".to_string()));
            break;
        }
        let ev = match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(ev) => ev,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match ev {
            StreamEvent::Started { id } => request_id = Some(id),
            StreamEvent::Token {
                token,
                logprob,
                top_logprobs,
                ..
            } => {
                completion_tokens += 1;
                tokens.push(token);
                if want_lp {
                    let top = top_logprobs.unwrap_or_default();
                    logprobs.push(LogprobEntry {
                        token,
                        logprob,
                        top_logprobs: top.clone(),
                    });
                    let _ = on_delta(GenDelta::TokenLogprobs {
                        token,
                        logprob,
                        top_logprobs: &top,
                    });
                }
                if !stopped && token != ctx.eos_id {
                    let delta = decoder.push(ctx.token_bytes(token));
                    if !delta.is_empty() {
                        text.push_str(&delta);
                        if !on_delta(GenDelta::Text(&delta)) {
                            if let Some(id) = request_id {
                                ctx.engine.abort(id);
                            }
                            ctx.metrics.aborted_requests.add(1);
                            finish = Some(Finish::Aborted);
                            stopped = true;
                        }
                    }
                }
                if !stopped {
                    if let Some(pos) = stop_position(&api.stops, &text) {
                        text.truncate(pos);
                        if let Some(id) = request_id {
                            ctx.engine.abort(id);
                        }
                        finish = Some(Finish::Stop);
                        stopped = true;
                    }
                }
            }
            StreamEvent::Finish {
                reason,
                completion_tokens: n,
                ..
            } => {
                completion_tokens = completion_tokens.max(n);
                finish = Some(reason);
                break;
            }
        }
    }
    if !stopped {
        let tail = decoder.finish();
        if !tail.is_empty() {
            text.push_str(&tail);
            let _ = on_delta(GenDelta::Text(&tail));
            // The flushed tail can itself complete a stop sequence.
            if let Some(pos) = stop_position(&api.stops, &text) {
                text.truncate(pos);
                finish = Some(Finish::Stop);
            }
        }
    }
    GenOutcome {
        text,
        completion_tokens,
        finish: finish.unwrap_or(Finish::Aborted),
        logprobs,
        tokens,
        energy: None,
    }
}

/// Byte position of the first occurrence of any stop sequence in
/// `text` (the OpenAI truncation point), or `None`.
fn stop_position(stops: &[String], text: &str) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize) -> (String, Json) {
    (
        "usage".to_string(),
        Json::Obj(vec![
            ("prompt_tokens".to_string(), Json::U64(prompt_tokens as u64)),
            (
                "completion_tokens".to_string(),
                Json::U64(completion_tokens as u64),
            ),
            (
                "total_tokens".to_string(),
                Json::U64((prompt_tokens + completion_tokens) as u64),
            ),
        ]),
    )
}

/// Parses and validates the request JSON body.
fn parse_body(req: &HttpRequest) -> std::result::Result<Json, Response> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| bad_request("body must be UTF-8 JSON", "invalid_request"))?;
    if text.trim().is_empty() {
        return Err(bad_request(
            "request body must be a JSON object",
            "invalid_request",
        ));
    }
    Json::parse(text).map_err(|e| bad_request(&format!("invalid JSON: {e}"), "invalid_json"))
}

// ---------------------------------------------------------------------------
// streaming helper
// ---------------------------------------------------------------------------

/// Drives a streaming request end-to-end over SSE. Returns the outcome
/// (the response is already written, including the finish chunk and
/// `[DONE]`), or `Err(status)` when the request could not even start
/// (submit failure — a clean JSON error is written in that case).
struct StreamShape {
    id: String,
    object: String,
    created: u64,
    model: String,
    /// Field carrying the delta text: `"content"` (chat) or `"text"` (completions).
    delta_field: &'static str,
}

/// Owned transport form of [`GenDelta`] (crossing a worker thread).
enum OwnedDelta {
    /// Decoded text bytes.
    Text(String),
    /// One token's logprob payload.
    Logprobs {
        /// The token id.
        token: u32,
        /// `ln P(token)`.
        logprob: Option<f32>,
        /// The runner-up list.
        top_logprobs: Vec<(u32, f32)>,
    },
}

/// A worker-thread event for one streaming choice.
enum ChoiceEvent {
    /// A delta (text or logprobs) for choice `usize`.
    Delta(usize, OwnedDelta),
    /// The choice finished.
    Done(usize, GenOutcome),
}

/// One logprob entry as the OpenAI chat `content` object
/// (`{"token": ..., "bytes": ..., "logprob": ..., "top_logprobs": [...]}`).
/// The `token` field carries the token id rendered through the
/// tokenizer's byte table (lossy for invalid UTF-8); `top_logprobs`
/// mirrors the entry shape.
fn logprob_entry_json(ctx: &ApiCtx, token: u32, logprob: Option<f32>, top: &[(u32, f32)]) -> Json {
    let tok_str = || String::from_utf8_lossy(ctx.token_bytes(token)).into_owned();
    let mut obj = vec![
        ("token".to_string(), Json::Str(tok_str())),
        (
            "logprob".to_string(),
            match logprob {
                Some(l) => Json::F64(l as f64),
                None => Json::Null,
            },
        ),
    ];
    obj.push((
        "top_logprobs".to_string(),
        Json::Arr(
            top.iter()
                .map(|(t, l)| {
                    Json::Obj(vec![
                        (
                            "token".to_string(),
                            Json::Str(String::from_utf8_lossy(ctx.token_bytes(*t)).into_owned()),
                        ),
                        ("logprob".to_string(), Json::F64(*l as f64)),
                    ])
                })
                .collect(),
        ),
    ));
    Json::Obj(obj)
}

/// Drives a streaming request end-to-end over SSE for **all** `api.n`
/// choices: submits the choices, interleaves their deltas (each chunk
/// carrying its choice `index`), streams per-token `logprobs` entries as
/// their own empty-delta chunks, and finishes with a finish chunk per
/// choice, an optional usage chunk and `[DONE]`. Returns the outcomes in
/// choice order (the response is already written). `Err(status)` is
/// returned when no choice could even start (a clean JSON error is
/// written in that case).
#[allow(clippy::too_many_arguments)]
fn stream_sse(
    ctx: &Arc<ApiCtx>,
    stream: &mut TcpStream,
    prompt: &[u32],
    prompt_tokens: usize,
    api: &ApiParams,
    shape: &StreamShape,
    deadline: Instant,
) -> std::result::Result<Vec<GenOutcome>, u16> {
    let n = api.n;
    // Submit every choice first so pre-stream failures become JSON
    // errors (all-or-nothing: a partial fleet of choices is not useful).
    let mut rxs = Vec::with_capacity(n);
    for choice in 0..n {
        let submit = Submit {
            prompt: prompt.to_vec(),
            params: build_sampling(api, choice),
        };
        match ctx.engine.submit(submit) {
            Ok(rx) => rxs.push(rx),
            Err(e) => {
                for rx in rxs {
                    drop(rx);
                }
                let status = if e.to_string().contains("engine failed") {
                    503u16
                } else {
                    400
                };
                return Err(status);
            }
        }
    }
    let mut writer = match ChunkedWriter::sse(stream) {
        Ok(w) => w,
        Err(_) => return Err(500),
    };

    // Per-choice chunk frame (the `index` field selects the choice).
    let chunk = |index: usize,
                 delta_field: &str,
                 delta: &str,
                 finish: Option<&str>,
                 logprobs: Option<Json>|
     -> String {
        let mut choice = vec![("index".to_string(), Json::U64(index as u64))];
        match delta_field {
            "content" => {
                let mut d = Vec::new();
                if !delta.is_empty() {
                    d.push(("content".to_string(), Json::Str(delta.to_string())));
                }
                choice.push(("delta".to_string(), Json::Obj(d)));
            }
            _ => {
                if !delta.is_empty() {
                    choice.push(("text".to_string(), Json::Str(delta.to_string())));
                }
            }
        }
        if let Some(lp) = logprobs {
            choice.push(("logprobs".to_string(), lp));
        }
        choice.push((
            "finish_reason".to_string(),
            match finish {
                Some(f) => Json::Str(f.to_string()),
                None => Json::Null,
            },
        ));
        Json::Obj(vec![
            ("id".to_string(), Json::Str(shape.id.clone())),
            ("object".to_string(), Json::Str(shape.object.clone())),
            ("created".to_string(), Json::U64(shape.created)),
            ("model".to_string(), Json::Str(shape.model.clone())),
            ("choices".to_string(), Json::Arr(vec![Json::Obj(choice)])),
        ])
        .to_json_string()
    };

    // Role chunk per choice (chat only): announces the assistant.
    if shape.delta_field == "content" {
        for choice in 0..n {
            let role_chunk = Json::Obj(vec![
                ("id".to_string(), Json::Str(shape.id.clone())),
                ("object".to_string(), Json::Str(shape.object.clone())),
                ("created".to_string(), Json::U64(shape.created)),
                ("model".to_string(), Json::Str(shape.model.clone())),
                (
                    "choices".to_string(),
                    Json::Arr(vec![Json::Obj(vec![
                        ("index".to_string(), Json::U64(choice as u64)),
                        (
                            "delta".to_string(),
                            Json::Obj(vec![(
                                "role".to_string(),
                                Json::Str("assistant".to_string()),
                            )]),
                        ),
                        ("finish_reason".to_string(), Json::Null),
                    ])]),
                ),
            ])
            .to_json_string();
            writer.event(&role_chunk);
        }
    }

    // Worker threads: one drain per choice, forwarding deltas (and the
    // finished outcome) through a shared channel; a per-choice
    // disconnect flag aborts that choice's generation.
    let (tx, ev_rx) = mpsc::channel::<ChoiceEvent>();
    let dead: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let dead = Arc::new(dead);
    let mut handles = Vec::with_capacity(n);
    for (choice, rx) in rxs.into_iter().enumerate() {
        let tx = tx.clone();
        let ctx = Arc::clone(ctx);
        let api = api.clone();
        let dead = Arc::clone(&dead);
        handles.push(thread::spawn(move || {
            let outcome = drain_generation(
                &ctx,
                rx,
                &api,
                |d| {
                    let owned = match d {
                        GenDelta::Text(t) => OwnedDelta::Text(t.to_string()),
                        GenDelta::TokenLogprobs {
                            token,
                            logprob,
                            top_logprobs,
                        } => OwnedDelta::Logprobs {
                            token,
                            logprob,
                            top_logprobs: top_logprobs.to_vec(),
                        },
                    };
                    tx.send(ChoiceEvent::Delta(choice, owned)).is_ok()
                        && !dead[choice].load(Ordering::Relaxed)
                },
                deadline,
            );
            let _ = tx.send(ChoiceEvent::Done(choice, outcome));
        }));
    }
    drop(tx);

    // The writer loop: chunks as deltas arrive; logprob events ride
    // their own empty-delta chunks (token boundaries and text deltas
    // do not align under byte detokenization — documented).
    let mut outcomes: Vec<Option<GenOutcome>> = (0..n).map(|_| None).collect();
    for ev in ev_rx {
        match ev {
            ChoiceEvent::Delta(i, OwnedDelta::Text(delta)) => {
                if !writer.is_ok() {
                    dead[i].store(true, Ordering::Relaxed);
                    continue;
                }
                let payload = chunk(i, shape.delta_field, &delta, None, None);
                writer.event(&payload);
                if !writer.is_ok() {
                    dead[i].store(true, Ordering::Relaxed);
                }
            }
            ChoiceEvent::Delta(
                i,
                OwnedDelta::Logprobs {
                    token,
                    logprob,
                    top_logprobs,
                },
            ) => {
                if !writer.is_ok() {
                    dead[i].store(true, Ordering::Relaxed);
                    continue;
                }
                let lp = logprob_entry_json(ctx, token, logprob, &top_logprobs);
                let payload = chunk(i, shape.delta_field, "", None, Some(lp));
                writer.event(&payload);
                if !writer.is_ok() {
                    dead[i].store(true, Ordering::Relaxed);
                }
            }
            ChoiceEvent::Done(i, outcome) => {
                outcomes[i] = Some(outcome);
            }
        }
    }
    for h in handles {
        let _ = h.join();
    }
    let outcomes: Vec<GenOutcome> = outcomes
        .into_iter()
        .map(|o| {
            o.unwrap_or(GenOutcome {
                text: String::new(),
                completion_tokens: 0,
                finish: Finish::Aborted,
                logprobs: Vec::new(),
                tokens: Vec::new(),
                energy: None,
            })
        })
        .collect();

    // Final chunk per choice (empty delta), optional usage chunk (the
    // sum over choices), then [DONE]. A dead writer skips the
    // terminator (the connection is gone anyway).
    if writer.is_ok() {
        for (i, o) in outcomes.iter().enumerate() {
            let fin = chunk(i, shape.delta_field, "", Some(o.finish.api_string()), None);
            writer.event(&fin);
        }
        if api.include_usage {
            let completion: usize = outcomes.iter().map(|o| o.completion_tokens).sum();
            let usage = Json::Obj(vec![
                ("id".to_string(), Json::Str(shape.id.clone())),
                ("object".to_string(), Json::Str(shape.object.clone())),
                ("created".to_string(), Json::U64(shape.created)),
                ("model".to_string(), Json::Str(shape.model.clone())),
                ("choices".to_string(), Json::Arr(vec![])),
                usage_json(prompt_tokens, completion),
            ])
            .to_json_string();
            writer.event(&usage);
        }
        let _ = writer.finish();
    }
    let _ = stream.flush();
    Ok(outcomes)
}

/// Runs all `api.n` choices of a non-streaming request in parallel (one
/// engine submission per choice; the per-choice Philox streams come from
/// [`build_sampling`]), recording TTFT on the first text delta of the
/// fleet. Outcomes return in choice order; a submit failure becomes that
/// choice's error outcome.
fn run_choices(
    ctx: &Arc<ApiCtx>,
    prompt: &[u32],
    api: &ApiParams,
    deadline: Instant,
    ttft_started: Instant,
) -> Vec<GenOutcome> {
    let n = api.n;
    let ttft_done = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(n);
    for choice in 0..n {
        let submit = Submit {
            prompt: prompt.to_vec(),
            params: build_sampling(api, choice),
        };
        let ctx = Arc::clone(ctx);
        let api = api.clone();
        let ttft_done = Arc::clone(&ttft_done);
        handles.push(thread::spawn(move || {
            let rx = match ctx.engine.submit(submit) {
                Ok(rx) => rx,
                Err(e) => {
                    return GenOutcome {
                        text: String::new(),
                        completion_tokens: 0,
                        finish: Finish::Error(e.to_string()),
                        logprobs: Vec::new(),
                        tokens: Vec::new(),
                        energy: None,
                    };
                }
            };
            drain_generation(
                &ctx,
                rx,
                &api,
                |d| {
                    if let GenDelta::Text(_) = d {
                        if !ttft_done.swap(true, Ordering::Relaxed) {
                            ctx.metrics
                                .ttft
                                .observe(ttft_started.elapsed().as_secs_f64());
                        }
                    }
                    true
                },
                deadline,
            )
        }));
    }
    let mut outcomes: Vec<GenOutcome> = handles
        .into_iter()
        .map(|h| {
            h.join().unwrap_or(GenOutcome {
                text: String::new(),
                completion_tokens: 0,
                finish: Finish::Aborted,
                logprobs: Vec::new(),
                tokens: Vec::new(),
                energy: None,
            })
        })
        .collect();

    // E3 (EBM rerank; absorbs D4): score every completed choice with
    // the sequence energy head and move the argmin-energy choice to
    // the front — the EBM-lens statement of verifier-BoN. Only
    // complete generations score (Stop/Length); aborted or failed
    // choices keep their arrival position behind them. Energies go
    // into the response (the `ebm_energy` field) so the pick is
    // auditable.
    if n > 1 && ctx.cfg.ebm_rerank {
        let mut scored = 0u64;
        for o in outcomes.iter_mut() {
            let complete = matches!(o.finish, Finish::Stop | Finish::Length);
            if complete && !o.tokens.is_empty() {
                if let Ok(e) = ctx.engine.score(prompt, &o.tokens) {
                    o.energy = Some(e);
                    scored += 1;
                }
            }
        }
        if scored > 0 {
            let best = outcomes
                .iter()
                .enumerate()
                .filter(|(_, o)| o.energy.is_some())
                .min_by(|a, b| {
                    a.1.energy
                        .partial_cmp(&b.1.energy)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            if let Some(i) = best {
                let b = outcomes.remove(i);
                outcomes.insert(0, b);
            }
            ctx.metrics.ebm_rerank_requests.add(1);
            ctx.metrics.ebm_rerank_choices.add(scored);
        }
    }
    outcomes
}

// ---------------------------------------------------------------------------
// /v1/chat/completions
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn chat_completions(
    ctx: &Arc<ApiCtx>,
    stream: &mut TcpStream,
    req: &HttpRequest,
) -> Option<Response> {
    let route_idx = crate::metrics::Metrics::route_index("/v1/chat/completions");
    let started = Instant::now();
    let ttft_started = started;

    let body = match parse_body(req) {
        Ok(b) => b,
        Err(resp) => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(resp);
        }
    };
    let api = match parse_api_params(ctx, &body) {
        Ok(p) => p,
        Err(e) => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(&e.to_string(), "invalid_request"));
        }
    };

    // ---- messages -> prompt -------------------------------------------------
    let mut messages: Vec<ChatMessage> = Vec::new();
    let raw_msgs = match body.get("messages").and_then(|m| m.as_arr()) {
        Some(m) if !m.is_empty() => m,
        _ => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(
                "messages must be a non-empty array",
                "invalid_request",
            ));
        }
    };
    for (i, m) in raw_msgs.iter().enumerate() {
        let role = m.str_field("role").unwrap_or("");
        let content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Arr(parts)) => {
                // Multimodal-shaped content: concatenate the text parts.
                let mut s = String::new();
                for p in parts {
                    if let Some(t) = p.str_field("text") {
                        s.push_str(t);
                    }
                }
                s
            }
            _ => String::new(),
        };
        if !matches!(role, "system" | "user" | "assistant") || content.is_empty() {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(
                &format!("messages[{i}]: role must be system|user|assistant and content non-empty"),
                "invalid_request",
            ));
        }
        messages.push(ChatMessage {
            role: role.to_string(),
            content,
        });
    }
    let prompt_text = render_chat_template(&messages, true);
    let prompt_ids = match encode_prompt(ctx, &prompt_text) {
        Ok(p) => p,
        Err(e) => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(&e.to_string(), "invalid_request"));
        }
    };

    if ctx.engine.failed() {
        ctx.metrics.failures[route_idx].add(1);
        return Some(unavailable("engine degraded; restart the server"));
    }

    let prompt_tokens = prompt_ids.len();
    let deadline = started + Duration::from_secs(ctx.cfg.request_timeout_secs);
    let shape = StreamShape {
        id: ctx.next_completion_id("chatcmpl"),
        object: "chat.completion.chunk".to_string(),
        created: unix_now(),
        model: ctx.cfg.model_name.clone(),
        delta_field: "content",
    };
    if api.stream {
        ctx.metrics.active_streams.add(1);
        let outcome = match stream_sse(
            ctx,
            stream,
            &prompt_ids,
            prompt_tokens,
            &api,
            &shape,
            deadline,
        ) {
            Ok(o) => o,
            Err(status) => {
                ctx.metrics.active_streams.sub(1);
                ctx.metrics.failures[route_idx].add(1);
                let msg = if status == 503 {
                    unavailable("engine degraded; restart the server")
                } else {
                    internal_error("generation could not start")
                };
                let body = String::from_utf8_lossy(&msg.body).into_owned();
                let _ = ChunkedWriter::sse_error(stream, status, &body);
                return None;
            }
        };
        ctx.metrics.active_streams.sub(1);
        ctx.metrics
            .request_latency
            .observe(started.elapsed().as_secs_f64());
        if outcome.iter().any(|o| matches!(o.finish, Finish::Error(_))) {
            ctx.metrics.failures[route_idx].add(1);
        }
        None
    } else {
        // n parallel completions (one engine submission per choice).
        let outcomes = run_choices(ctx, &prompt_ids, &api, deadline, ttft_started);
        ctx.metrics
            .request_latency
            .observe(started.elapsed().as_secs_f64());
        let error_detail = outcomes.iter().find_map(|o| match &o.finish {
            Finish::Error(msg) => Some(msg.clone()),
            _ => None,
        });
        if error_detail.is_some() {
            ctx.metrics.failures[route_idx].add(1);
        }
        let choices: Vec<Json> = outcomes
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let mut choice = vec![
                    ("index".to_string(), Json::U64(i as u64)),
                    (
                        "message".to_string(),
                        Json::Obj(vec![
                            ("role".to_string(), Json::Str("assistant".to_string())),
                            ("content".to_string(), Json::Str(o.text.clone())),
                        ]),
                    ),
                    (
                        "finish_reason".to_string(),
                        Json::Str(o.finish.api_string().to_string()),
                    ),
                ];
                if api.logprobs && !o.logprobs.is_empty() {
                    choice.push((
                        "logprobs".to_string(),
                        Json::Obj(vec![(
                            "content".to_string(),
                            Json::Arr(
                                o.logprobs
                                    .iter()
                                    .map(|e| {
                                        logprob_entry_json(ctx, e.token, e.logprob, &e.top_logprobs)
                                    })
                                    .collect(),
                            ),
                        )]),
                    ));
                }
                // E3: the sequence energy the rerank scored this choice
                // with (`ebm_rerank` requests only).
                if let Some(e) = o.energy {
                    choice.push(("ebm_energy".to_string(), Json::F64(e)));
                }
                Json::Obj(choice)
            })
            .collect();
        let completion: usize = outcomes.iter().map(|o| o.completion_tokens).sum();
        let mut resp_obj = vec![
            ("id".to_string(), Json::Str(shape.id)),
            (
                "object".to_string(),
                Json::Str("chat.completion".to_string()),
            ),
            ("created".to_string(), Json::U64(shape.created)),
            ("model".to_string(), Json::Str(shape.model)),
            ("choices".to_string(), Json::Arr(choices)),
            usage_json(prompt_tokens, completion),
        ];
        if let Some(detail) = error_detail {
            resp_obj.push((
                "error".to_string(),
                Json::Obj(vec![
                    ("message".to_string(), Json::Str(detail)),
                    ("type".to_string(), Json::Str("server_error".to_string())),
                ]),
            ));
        }
        let resp = Json::Obj(resp_obj).to_json_string();
        Some(cors(ctx, Response::json(200, resp)))
    }
}

// ---------------------------------------------------------------------------
// /v1/completions
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn completions(ctx: &Arc<ApiCtx>, stream: &mut TcpStream, req: &HttpRequest) -> Option<Response> {
    let route_idx = crate::metrics::Metrics::route_index("/v1/completions");
    let started = Instant::now();
    let ttft_started = started;

    let body = match parse_body(req) {
        Ok(b) => b,
        Err(resp) => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(resp);
        }
    };
    let api = match parse_api_params(ctx, &body) {
        Ok(p) => p,
        Err(e) => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(&e.to_string(), "invalid_request"));
        }
    };

    // prompt: string | string[] | int[] (token ids).
    let prompt_ids: Vec<u32> = match body.get("prompt") {
        Some(Json::Str(s)) => match encode_prompt(ctx, s) {
            Ok(p) => p,
            Err(e) => {
                ctx.metrics.failures[route_idx].add(1);
                return Some(bad_request(&e.to_string(), "invalid_request"));
            }
        },
        Some(Json::Arr(items)) if !items.is_empty() => {
            if items[0].as_str().is_some() {
                let s = items[0].as_str().unwrap_or("");
                match encode_prompt(ctx, s) {
                    Ok(p) => p,
                    Err(e) => {
                        ctx.metrics.failures[route_idx].add(1);
                        return Some(bad_request(&e.to_string(), "invalid_request"));
                    }
                }
            } else {
                let mut ids = Vec::with_capacity(items.len());
                let mut ok = true;
                for it in items {
                    match it.as_u64().and_then(|v| u32::try_from(v).ok()) {
                        Some(id) => ids.push(id),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || ids.is_empty() {
                    ctx.metrics.failures[route_idx].add(1);
                    return Some(bad_request(
                        "prompt array must be strings or valid token ids",
                        "invalid_request",
                    ));
                }
                ids
            }
        }
        _ => {
            ctx.metrics.failures[route_idx].add(1);
            return Some(bad_request(
                "prompt must be a string, string array or token-id array",
                "invalid_request",
            ));
        }
    };

    if ctx.engine.failed() {
        ctx.metrics.failures[route_idx].add(1);
        return Some(unavailable("engine degraded; restart the server"));
    }

    let prompt_tokens = prompt_ids.len();
    let deadline = started + Duration::from_secs(ctx.cfg.request_timeout_secs);
    let shape = StreamShape {
        id: ctx.next_completion_id("cmpl"),
        object: "text_completion".to_string(),
        created: unix_now(),
        model: ctx.cfg.model_name.clone(),
        delta_field: "text",
    };

    if api.stream {
        ctx.metrics.active_streams.add(1);
        let result = stream_sse(
            ctx,
            stream,
            &prompt_ids,
            prompt_tokens,
            &api,
            &shape,
            deadline,
        );
        ctx.metrics.active_streams.sub(1);
        match result {
            Ok(outcomes) => {
                ctx.metrics
                    .request_latency
                    .observe(started.elapsed().as_secs_f64());
                if outcomes
                    .iter()
                    .any(|o| matches!(o.finish, Finish::Error(_)))
                {
                    ctx.metrics.failures[route_idx].add(1);
                }
                None
            }
            Err(status) => {
                ctx.metrics.failures[route_idx].add(1);
                let msg = if status == 503 {
                    unavailable("engine degraded; restart the server")
                } else {
                    internal_error("generation could not start")
                };
                let body = String::from_utf8_lossy(&msg.body).into_owned();
                let _ = ChunkedWriter::sse_error(stream, status, &body);
                None
            }
        }
    } else {
        let outcomes = run_choices(ctx, &prompt_ids, &api, deadline, ttft_started);
        ctx.metrics
            .request_latency
            .observe(started.elapsed().as_secs_f64());
        let error_detail = outcomes.iter().find_map(|o| match &o.finish {
            Finish::Error(msg) => Some(msg.clone()),
            _ => None,
        });
        if error_detail.is_some() {
            ctx.metrics.failures[route_idx].add(1);
        }
        let choices: Vec<Json> = outcomes
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let mut choice = vec![
                    ("index".to_string(), Json::U64(i as u64)),
                    ("text".to_string(), Json::Str(o.text.clone())),
                    (
                        "finish_reason".to_string(),
                        Json::Str(o.finish.api_string().to_string()),
                    ),
                ];
                if api.logprobs && !o.logprobs.is_empty() {
                    // Legacy completions shape: parallel token/logprob
                    // arrays (empty string when the engine could not
                    // report a position).
                    choice.push((
                        "logprobs".to_string(),
                        Json::Obj(vec![
                            (
                                "tokens".to_string(),
                                Json::Arr(
                                    o.logprobs
                                        .iter()
                                        .map(|e| {
                                            Json::Str(
                                                String::from_utf8_lossy(ctx.token_bytes(e.token))
                                                    .into_owned(),
                                            )
                                        })
                                        .collect(),
                                ),
                            ),
                            (
                                "token_logprobs".to_string(),
                                Json::Arr(
                                    o.logprobs
                                        .iter()
                                        .map(|e| match e.logprob {
                                            Some(l) => Json::F64(l as f64),
                                            None => Json::Null,
                                        })
                                        .collect(),
                                ),
                            ),
                            (
                                "top_logprobs".to_string(),
                                Json::Arr(
                                    o.logprobs
                                        .iter()
                                        .map(|e| {
                                            Json::Arr(
                                                e.top_logprobs
                                                    .iter()
                                                    .map(|(t, l)| {
                                                        Json::Obj(vec![
                                                            (
                                                                "token".to_string(),
                                                                Json::Str(
                                                                    String::from_utf8_lossy(
                                                                        ctx.token_bytes(*t),
                                                                    )
                                                                    .into_owned(),
                                                                ),
                                                            ),
                                                            (
                                                                "logprob".to_string(),
                                                                Json::F64(*l as f64),
                                                            ),
                                                        ])
                                                    })
                                                    .collect(),
                                            )
                                        })
                                        .collect(),
                                ),
                            ),
                        ]),
                    ));
                }
                // E3: the sequence energy the rerank scored this choice with
                // (`ebm_rerank` requests only).
                if let Some(e) = o.energy {
                    choice.push(("ebm_energy".to_string(), Json::F64(e)));
                }
                Json::Obj(choice)
            })
            .collect();
        let completion: usize = outcomes.iter().map(|o| o.completion_tokens).sum();
        let mut resp_obj = vec![
            ("id".to_string(), Json::Str(shape.id)),
            (
                "object".to_string(),
                Json::Str("text_completion".to_string()),
            ),
            ("created".to_string(), Json::U64(shape.created)),
            ("model".to_string(), Json::Str(shape.model)),
            ("choices".to_string(), Json::Arr(choices)),
            usage_json(prompt_tokens, completion),
        ];
        if let Some(detail) = error_detail {
            resp_obj.push((
                "error".to_string(),
                Json::Obj(vec![
                    ("message".to_string(), Json::Str(detail)),
                    ("type".to_string(), Json::Str("server_error".to_string())),
                ]),
            ));
        }
        let resp = Json::Obj(resp_obj).to_json_string();
        Some(cors(ctx, Response::json(200, resp)))
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_matching() {
        let stops = vec!["\n\n".to_string()];
        assert_eq!(stop_position(&stops, "hello\n\n"), Some(5));
        assert_eq!(stop_position(&stops, "hello"), None);
        assert_eq!(stop_position(&stops, ""), None);
        // First occurrence wins even when repeated.
        assert_eq!(stop_position(&stops, "a\n\nb\n\n"), Some(1));
        // Earliest position across multiple stops.
        let multi = vec!["bb".to_string(), "aa".to_string()];
        assert_eq!(stop_position(&multi, "xaabb"), Some(1));
    }

    #[test]
    fn error_body_shape() {
        let b = error_body("boom", "invalid_request_error", "invalid_request");
        assert!(b.contains("\"message\":\"boom\""));
        assert!(b.contains("\"code\":\"invalid_request\""));
        assert!(b.contains("\"type\":\"invalid_request_error\""));
    }
}
