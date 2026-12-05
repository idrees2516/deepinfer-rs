//! The foreign-engine proxy routes beyond tessera: the managed
//! NInfer sidecar and the remote OpenAI-compatible endpoint.
//!
//! * **NInfer** ([`deepinfer_tessera::ninfer::NinferServe`]) — the
//!   native C++/CUDA engine for RTX 5090 and DGX Spark, spawned and
//!   health-checked as a sidecar (`ninfer-serve <artifact> --model-id
//!   <id> [--spec dflash2 …]`). Serves the artifacts our native stack
//!   does not carry (Qwen3.6/Qwen3.8-27B, Qwen3.8-Flash-Next,
//!   GLM-5.3-Flash, Inkling-2-Mini) with MTP / DFlash2 / DSpark
//!   speculation.
//! * **OpenAI-compatible endpoints**
//!   ([`deepinfer_tessera::ninfer::OpenAiCompat`]) — any *running*
//!   engine attached by address (`vllm serve`, `sglang
//!   launch_server`, llama.cpp `llama-server`, ollama, a remote
//!   tessera-serve): no child is managed on this path.
//!
//! Routing mirrors the tessera leg ([`crate::tessera`]): generation
//! routes only, `route_all` or the request's `model` field naming the
//! engine's model, verbatim passthrough, incremental SSE relay, `502`
//! failures. Strata is tried first (the any-family lane), then
//! NInfer, then the compat endpoint, so a deployment can attach all
//! three; native-model requests never match any (their `model` field
//! names the native model).

use std::net::TcpStream;
use std::sync::Arc;

use crate::api::ApiCtx;
use crate::http::HttpRequest;
use crate::proxy::{try_route_sidecar, ChatSidecar, ProxyOutcome};

/// Tries to proxy `req` to the NInfer sidecar, then to the configured
/// OpenAI-compatible endpoint; `ProxyOutcome::Native` when neither
/// takes it.
pub fn try_route(ctx: &Arc<ApiCtx>, stream: &mut TcpStream, req: &HttpRequest) -> ProxyOutcome {
    // The Strata lane first: it is the any-family lane (every model
    // the installed Strata knows, present and future).
    if let Some(serve) = ctx.strata.clone() {
        let route_all = ctx
            .cfg
            .strata
            .as_ref()
            .map(|c| c.route_all)
            .unwrap_or(false);
        let outcome = try_route_sidecar(
            ctx,
            stream,
            req,
            serve.as_ref() as &dyn ChatSidecar,
            route_all,
        );
        if !matches!(outcome, ProxyOutcome::Native) {
            return outcome;
        }
    }
    if let Some(serve) = ctx.ninfer.clone() {
        let route_all = ctx
            .cfg
            .ninfer
            .as_ref()
            .map(|c| c.route_all)
            .unwrap_or(false);
        let outcome = try_route_sidecar(
            ctx,
            stream,
            req,
            serve.as_ref() as &dyn ChatSidecar,
            route_all,
        );
        if !matches!(outcome, ProxyOutcome::Native) {
            return outcome;
        }
    }
    if let Some(compat) = ctx.compat.clone() {
        let route_all = ctx
            .cfg
            .compat
            .as_ref()
            .map(|c| c.route_all)
            .unwrap_or(false);
        return try_route_sidecar(
            ctx,
            stream,
            req,
            compat.as_ref() as &dyn ChatSidecar,
            route_all,
        );
    }
    ProxyOutcome::Native
}
