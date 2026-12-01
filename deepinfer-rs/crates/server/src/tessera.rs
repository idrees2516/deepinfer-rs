//! The tessera proxy route: generation requests routed to the managed
//! `tessera-serve` sidecar (the "any model on our system" leg of the
//! tessera bridge — `docs/TESSERA.md`).
//!
//! Routing rule: a configured sidecar ([`ApiCtx::tessera`], from
//! [`crate::config::TesseraConfig`]) takes the OpenAI generation
//! routes — `/v1/chat/completions` and `/v1/completions` — either for
//! every request (`route_all`) or only for requests whose `model`
//! field names the sidecar's model; everything else (the native
//! model, health, metrics, admin) is served exactly as before. The
//! request body is passed through verbatim (both sides speak the
//! OpenAI shapes), non-streaming answers map to plain `200` JSON,
//! streaming answers relay as our SSE events, and sidecar failures
//! surface as `502` with the OpenAI error shape.

use std::net::TcpStream;
use std::sync::Arc;

use deepinfer_core::json::Json;
use deepinfer_core::Error;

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

/// Tries to proxy `req` to the configured sidecar (see the module
/// docs for the routing rule).
pub fn try_route(ctx: &Arc<ApiCtx>, stream: &mut TcpStream, req: &HttpRequest) -> ProxyOutcome {
    let Some(serve) = ctx.tessera.clone() else {
        return ProxyOutcome::Native;
    };
    let generation = matches!(
        (req.method.as_str(), req.path.as_str()),
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions")
    );
    if !generation {
        return ProxyOutcome::Native;
    }
    let route_all = ctx
        .cfg
        .tessera
        .as_ref()
        .map(|t| t.route_all)
        .unwrap_or(false);
    // Body passthrough: the model name only gates the route.
    let body = String::from_utf8_lossy(&req.body).to_string();
    let model = Json::parse(&body)
        .ok()
        .and_then(|json| json.str_field("model").map(str::to_string));
    let takes = route_all || model.as_deref() == Some(serve.model());
    if !takes {
        return ProxyOutcome::Native;
    }
    let wants_stream = Json::parse(&body)
        .map(|json| json.bool_field("stream") == Some(true))
        .unwrap_or(false);
    if wants_stream {
        match relay_stream(&serve, stream, &body) {
            Ok(()) => return ProxyOutcome::Streamed,
            Err(e) => return ProxyOutcome::Handled(bad_gateway(ctx, &e)),
        }
    }
    match serve.chat(&body) {
        Ok(answer) => ProxyOutcome::Handled(
            Response::json(200, answer)
                .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin),
        ),
        Err(e) => ProxyOutcome::Handled(bad_gateway(ctx, &e)),
    }
}

/// Relays a streaming answer as our SSE events (each sidecar `data:`
/// payload becomes one event, `[DONE]` included).
fn relay_stream(
    serve: &Arc<deepinfer_tessera::sidecar::TesseraServe>,
    stream: &mut TcpStream,
    body: &str,
) -> Result<(), Error> {
    let mut writer = ChunkedWriter::sse(stream)
        .map_err(|e| Error::Io(format!("tessera proxy: sse open: {e}")))?;
    // The writer prefixes `data: ` and frames each event; relay
    // failures surface on the next write, matching the native
    // streaming path's contract.
    let relay = |payload: &str| {
        writer.event(payload);
    };
    serve.chat_stream(body, relay)?;
    writer
        .finish()
        .map_err(|e| Error::Io(format!("tessera proxy: sse finish: {e}")))?;
    Ok(())
}

fn bad_gateway(ctx: &Arc<ApiCtx>, e: &Error) -> Response {
    Response::json(
        502,
        format!(
            r#"{{"error":{{"message":"tessera sidecar: {e}","type":"server_error","code":"tessera_bad_gateway"}}}}"#
        ),
    )
    .header("Access-Control-Allow-Origin", &ctx.cfg.allow_origin)
}
