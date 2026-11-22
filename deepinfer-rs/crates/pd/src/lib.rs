//! # deepinfer-pd
//!
//! Prefill/decode disaggregation for **DeepInfer-rs**: the
//! page-granular KV transfer protocol, session state machines and byte
//! transports that let one process prefill while another decodes —
//! the layer SGLang and vLLM build on NIXL/Mooncake, implemented here
//! as a zero-dependency Rust crate.
//!
//! ## Shape
//!
//! ```text
//! decode-role engine                    prefill-role engine
//! ------------------                    -------------------
//! PdClient::connect ── Hello ─────────▶ PdServerConn::accept
//!                       ◀─────────── Welcome (geometry-checked)
//! submit(req, tokens) ─ Submit ──────▶ PrefillAction::Run
//!                       ◀─ Unit(0..n) ─ (KV blocks streamed)
//!                       ◀─ Anchor ──── (last logits + hidden)
//!                       ◀─ Commit ────
//! drain() -> Ready{units, anchor}       (engine imports pages,
//!                                         samples first token,
//!                                         decodes locally)
//! ```
//!
//! On-the-fly streaming (P2-11 follow-up): with a
//! [`shipper::PdShipper`] attached to the connection, the prefill
//! role emits each `Unit` the moment its chunk finalizes — the
//! enqueue is a bounded channel op on the engine thread and a drain
//! thread overlaps the socket write with the next chunk's compute.
//! Without a shipper the connection keeps its synchronous
//! transfer-at-completion behavior (the CPU snapshot path).
//!
//! Failure is a first-class path, never an exception: `Rejected`
//! (capacity), `Abort` (either side, any reason) and link death all
//! degrade to a **local prefill fallback** on the decode side — a
//! disaggregated deployment never loses availability versus the
//! monolithic engine.
//!
//! ## Layering
//!
//! This crate is deliberately model-free: it moves validated byte
//! payloads ([`KvUnit`]) between [`EngineGeometry`]-checked peers and
//! leaves cache materialization to the engine adapters
//! (`deepinfer-runtime` for the paged GPU pools and the CPU golden
//! snapshot codec, `deepinfer-server` for the role wiring). Pure
//! `std` I/O, `#![forbid(unsafe_code)]`, no external dependencies —
//! the protocol surface is fully unit-testable without a device.
//!
//! ## Carriers
//!
//! TCP (`tcp://host:port`), Unix sockets (`unix:///path`) and an
//! in-memory duplex ( [`transport::duplex`] ) for tests and embedded
//! single-process topologies. The wire format is explicit
//! little-endian with length caps everywhere — the same hostile-input
//! posture as the server's HTTP parser.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod codec;
pub mod frame;
pub mod geometry;
pub mod link;
pub mod msg;
pub mod session;
pub mod shipper;
pub mod transport;
pub mod unit;
pub mod worker;

pub use geometry::{EngineGeometry, PROTOCOL_VERSION};
pub use link::{LinkCounters, PdClient, PdConnHandle, PdServerConn};
pub use msg::{Anchor, Msg};
pub use session::{DecodeAction, DecodeSide, PrefillAction, PrefillSide};
pub use shipper::PdShipper;
pub use transport::{duplex, PdAddr, PdListener, PdStream};
pub use unit::KvUnit;
pub use worker::PrefillWorker;
