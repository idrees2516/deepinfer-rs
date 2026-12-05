//! The foreign-engine proxy core: one generic relay for every
//! OpenAI-compatible sidecar behind our HTTP surface.
//!
//! The tessera proxy route ([`crate::tessera`]) was the first engine
//! behind this relay; the NInfer sidecar and the remote
//! OpenAI-compatible endpoint ([`crate::foreign`]) share the same
//! contract: a `model` (the routing key the request's `model` field
//! must name, unless `route_all`), a non-streaming `chat` and a
//! streaming `chat_stream` that hands SSE `data:` payloads over
//! one at a time. [`ChatSidecar`] captures that contract;
//! [`try_route_sidecar`] is the whole proxy — model-matched routing,
//! verbatim body passthrough, incremental SSE relay, and `502`
//! failures in the OpenAI error shape.
//!
//! See `docs/ENGINES-2026.md` for the engine landscape and
//! `docs/TESSERA.md` for the original tessera-leg design.

use std::net::TcpStream;
use std::sync::Arc;

use deepinfer_core::json::Json;
use deepinfer_core::{Error, Result};

use crate::api::ApiCtx;
use crate::http::{ChunkedWriter, HttpRequest, Response};

/// Whether a request was proxied (used by [`crate::api::route`]).
#[derive(Debug)]
pub enum ProxyOutcome {
    /// Not this route's request: serve natively.
    Native,
    /// Proxied; write this response.
    Handled(Response),
    /// Proxied and streamed: the SSE events are already written.
    Streamed,
}

/// The proxy contract every foreign engine behind our API satisfies
/// (tessera sidecar, NInfer sidecar, remote OpenAI-compatible
/// endpoint).
pub trait ChatSidecar: Send + Sync {
    /// The engine label (error bodies and logs: `tessera`, `ninfer`,
    /// `openai-compat`).
    fn label(&self) -> &'static str;
    /// The model the engine serves — the routing key.
    fn model(&self) -> &str;
    /// One non-streaming chat completion: `body` verbatim in, the
    /// OpenAI-shaped response body out.
    ///
    /// # Errors
    /// Transport failures or non-2xx answers (surfaced as `502`).
    fn chat(&self, body: &str) -> Result<String>;
    /// One streaming chat completion: every SSE `data:` payload
    /// handed to `on_data` as it arrives (the `[DONE]` sentinel
    /// included).
    ///
    /// # Errors
    /// Transport failures or non-2xx answers (surfaced as `502`).
    fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()>;
}

impl ChatSidecar for deepinfer_tessera::sidecar::TesseraServe {
    fn label(&self) -> &'static str {
        "tessera"
    }
    fn model(&self) -> &str {
        self.model()
    }
    fn chat(&self, body: &str) -> Result<String> {
        self.chat(body)
    }
    fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()> {
        self.chat_stream(body, |payload| on_data(payload))
    }
}

impl ChatSidecar for deepinfer_strata::sidecar::StrataSidecar {
    fn label(&self) -> &'static str {
        "strata"
    }
    fn model(&self) -> &str {
        self.model()
    }
    fn chat(&self, body: &str) -> Result<String> {
        self.chat(body)
    }
    fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()> {
        self.chat_stream(body, on_data)
    }
}

impl ChatSidecar for deepinfer_tessera::ninfer::NinferServe {
    fn label(&self) -> &'static str {
        "ninfer"
    }
    fn model(&self) -> &str {
        self.model()
    }
    fn chat(&self, body: &str) -> Result<String> {
        self.chat(body)
    }
    fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()> {
        self.chat_stream(body, |payload| on_data(payload))
    }
}

impl ChatSidecar for deepinfer_tessera::ninfer::OpenAiCompat {
    fn label(&self) -> &'static str {
        "openai-compat"
    }
    fn model(&self) -> &str {
        self.model()
    }
    fn chat(&self, body: &str) -> Result<String> {
        self.chat(body)
    }
    fn chat_stream(&self, body: &str, on_data: &mut dyn FnMut(&str)) -> Result<()> {
        self.chat_stream(body, |payload| on_data(payload))
    }
}

/// Tries to proxy `req` to `sidecar` (the shared proxy rules):
/// generation routes only, `route_all` or the request's `model` field
/// naming the sidecar's model, verbatim body passthrough, streaming
/// answers relayed as our SSE events, sidecar failures as `502` in
/// the OpenAI error shape.
pub fn try_route_sidecar(
    ctx: &Arc<ApiCtx>,
    stream: &mut TcpStream,
    req: &HttpRequest,
    sidecar: &dyn ChatSidecar,
    route_all: bool,
) -> ProxyOutcome {
    let generation = matches!(
        (req.method.as_str(), req.path.as_str()),
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions")
    );
    if !generation {
        return ProxyOutcome::Native;
    }
    let label = sidecar.label();
    let body = String::from_utf8_lossy(&req.body).to_string();
    let model = Json::parse(&body)
        .ok()
        .and_then(|json| json.str_field("model").map(str::to_string));
    let takes = route_all || model.as_deref() == Some(sidecar.model());
    if !takes {
        return ProxyOutcome::Native;
    }
    let wants_stream = Json::parse(&body)
        .map(|json| json.bool_field("stream") == Some(true))
        .unwrap_or(false);
    if wants_stream {
        match relay_stream(sidecar, stream, &body, label) {
            Ok(()) => return ProxyOutcome::Streamed,
            Err(e) => return ProxyOutcome::Handled(bad_gateway(ctx, label, &e)),
        }
    }
    match sidecar.chat(&body) {
        Ok(answer) => ProxyOutcome::Handled(
            Response::json(200, answer)
                .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin),
        ),
        Err(e) => ProxyOutcome::Handled(bad_gateway(ctx, label, &e)),
    }
}

/// Relays a streaming answer as our SSE events (each sidecar `data:`
/// payload becomes one event, `[DONE]` included).
fn relay_stream(
    sidecar: &dyn ChatSidecar,
    stream: &mut TcpStream,
    body: &str,
    label: &str,
) -> Result<()> {
    let mut writer = ChunkedWriter::sse(stream)
        .map_err(|e| Error::Io(format!("{label} proxy: sse open: {e}")))?;
    // The writer prefixes `data: ` and frames each event; relay
    // failures surface on the next write, matching the native
    // streaming path's contract.
    let relay = |payload: &str| {
        writer.event(payload);
    };
    let mut relay = relay;
    sidecar.chat_stream(body, &mut relay)?;
    writer
        .finish()
        .map_err(|e| Error::Io(format!("{label} proxy: sse finish: {e}")))?;
    Ok(())
}

/// The `502` failure body in the OpenAI error shape, CORS-headered.
fn bad_gateway(ctx: &Arc<ApiCtx>, label: &str, e: &Error) -> Response {
    Response::json(
        502,
        format!(
            r#"{{"error":{{"message":"{label} sidecar: {e}","type":"server_error","code":"{}_bad_gateway"}}}}"#,
            label.replace('-', "_")
        ),
    )
    .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin)
}
