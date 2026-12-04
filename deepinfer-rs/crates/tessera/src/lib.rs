//! Tessera interop for DeepInfer-rs: the bridge to the
//! multi-platform tessera inference engine
//! (github.com/kindlingai/tessera — "an engine to build engines",
//! Metal/ROCm/CUDA/CPU backends), so a DeepInfer deployment can serve
//! *any kind of model on any hardware* while keeping everything our
//! stack owns on the platforms it targets natively.
//!
//! Three bridges, one per axis of the integration (see
//! `docs/TESSERA.md` for the full architecture):
//!
//! * **Our models on any hardware** ([`config_map`], [`manifest`]):
//!   our DeepSeek-lineage model maps onto the tessera MLA model
//!   description, and the standalone bridge
//!   (`scripts/tessera-bridge.sh`) runs the real tessera tracer over
//!   the mapped description — producing the graph JSON the tessera
//!   backend stack (Metal, ROCm, CUDA or CPU) executes. The
//!   [`config_map::CoverageReport`] records what maps, what folds and
//!   what waits upstream.
//! * **Any model on our system** ([`route`], [`sidecar`]): model specs
//!   beyond our native family (`hf:<owner>/<name>`, `tessera:<recipe>`
//!   and local checkpoints) route to a managed `tessera serve`
//!   sidecar speaking the OpenAI API — spawned, health-checked and
//!   torn down by the server, proxied under our HTTP surface.
//! * **Heterogeneous prefill/decode** ([`kvhandoff`], [`route`]): our
//!   paged KV cache pages wrap into a self-describing portable frame
//!   with an explicit kept-rows descriptor, so prefill can stay on
//!   our CUDA path while decode runs on a tessera backend elsewhere
//!   (the P/D fleet layer on top of `deepinfer-pd`'s native wire).
//!
//! The crate is zero-dependency by project rule (core, pd and runtime
//! only); nothing here links, embeds or vendor-copies tessera — the
//! bridges are documented contracts (JSON forms and wire frames),
//! validated against the real tessera code by the standalone bridge
//! and its script.

pub mod config_map;
pub mod kvhandoff;
pub mod manifest;
pub mod ninfer;
pub mod route;
pub mod sidecar;
