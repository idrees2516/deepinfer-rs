//! The tessera proxy route: generation requests routed to the managed
//! `tessera-serve` sidecar (the "any model on our system" leg of the
//! tessera bridge — `docs/TESSERA.md`), on the engine-generic proxy
//! core ([`crate::proxy`]).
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
//!
//! The relay itself ([`crate::proxy::try_route_sidecar`],
//! [`crate::proxy::ChatSidecar`]) is shared with the foreign-engine
//! routes ([`crate::foreign`]): one generic proxy, three engines
//! behind it (tessera, NInfer, OpenAI-compatible attach).

use std::net::TcpStream;
use std::sync::Arc;

use crate::api::ApiCtx;
use crate::http::HttpRequest;
pub use crate::proxy::ProxyOutcome;

/// Tries to proxy `req` to the configured sidecar (see the module
/// docs for the routing rule).
pub fn try_route(ctx: &Arc<ApiCtx>, stream: &mut TcpStream, req: &HttpRequest) -> ProxyOutcome {
    let Some(serve) = ctx.tessera.clone() else {
        return ProxyOutcome::Native;
    };
    let route_all = ctx
        .cfg
        .tessera
        .as_ref()
        .map(|t| t.route_all)
        .unwrap_or(false);
    crate::proxy::try_route_sidecar(
        ctx,
        stream,
        req,
        serve.as_ref() as &dyn crate::proxy::ChatSidecar,
        route_all,
    )
}
