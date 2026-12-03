//! Prefill/decode disaggregation wiring for the serving stack (P2-11).
//!
//! One deployment runs the same `deepinfer-server` binary in one of
//! three roles (see [`PdRole`]):
//!
//! * **monolithic** (default) — the familiar single-process engine;
//! * **prefill** — accepts generation work only through the P/D
//!   listener: prompts arrive as `Submit` frames, the engine prefills
//!   them under the normal continuous-batching loop (its own radix
//!   cache included) and ships the KV blocks + final anchor back; the
//!   request then ends with [`StopReason::Transferred`] instead of
//!   generating. HTTP stays up for `/health`, `/metrics` and admin;
//!   generation endpoints answer 503.
//! * **decode** — the user-facing role: every eligible prompt is
//!   submitted to the prefill peer over the link, the transferred
//!   chain is imported (page-granular, radix-tree-shared) and the
//!   first token is sampled locally from the anchor — then normal
//!   continuous-batch decoding. Any remote failure (reject, abort,
//!   link death) falls back to a local prefill, so a disaggregated
//!   deployment is never less available than the monolith.
//!
//! The payloads are engine-shaped ([`PdChain`]): the CPU golden engine
//! transfers whole-prefix snapshots (the bit-exact oracle — what the
//! parity tests pin), the GPU paged engine transfers 64-token pool
//! blocks (the production path). Both convert to/from the
//! `deepinfer-pd` wire units here, validated against the negotiated
//! geometry.

use std::sync::mpsc::Receiver;
use std::sync::Arc;

use deepinfer_core::{ensure, Error, Result};
use deepinfer_pd::{
    duplex, Anchor, DecodeAction, EngineGeometry, KvUnit, PdAddr, PdClient, PdServerConn,
};
use deepinfer_runtime::pd_wire;
use deepinfer_scheduler::StopReason;

/// Re-export (the scheduler stop reason a transferred request ends with).
pub use deepinfer_scheduler::StopReason as PdStopReason;

/// The serving role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PdRole {
    /// The single-process engine (no P/D).
    #[default]
    Monolithic,
    /// The prefill side: KV producer, no local generation.
    Prefill,
    /// The decode side: user-facing, imports transferred chains.
    Decode,
}

impl PdRole {
    /// Parses `monolithic` / `prefill` / `decode`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on anything else.
    pub fn parse(s: &str) -> Result<PdRole> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "monolithic" => Ok(PdRole::Monolithic),
            "prefill" => Ok(PdRole::Prefill),
            "decode" => Ok(PdRole::Decode),
            other => Err(Error::invalid(format!(
                "unknown pd role {other:?} (monolithic | prefill | decode)"
            ))),
        }
    }

    /// The configuration string form.
    pub fn as_str(&self) -> &'static str {
        match self {
            PdRole::Monolithic => "monolithic",
            PdRole::Prefill => "prefill",
            PdRole::Decode => "decode",
        }
    }
}

/// One remotely prefilled chain, in the engine's own cache currency.
#[derive(Clone)]
pub enum PdChain {
    /// A CPU-golden whole-prefix snapshot.
    Snapshot(Arc<deepinfer_runtime::PrefixState>),
    /// GPU paged-pool blocks (layer-major pool bytes, `k_sf` segments,
    /// endpoint rings on the final block).
    Blocks(Vec<deepinfer_runtime::PrefixBlock>),
}

impl PdChain {
    /// Number of prompt rows the chain covers.
    pub fn rows(&self) -> usize {
        match self {
            PdChain::Snapshot(s) => s.len,
            PdChain::Blocks(b) => b.len() * deepinfer_kernels::SERVE_PAGE,
        }
    }

    /// Converts to wire units (block order for the paged form).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a geometry
    /// mismatch (checked by the caller's negotiated geometry).
    pub fn to_units(&self, geometry: &EngineGeometry) -> Result<Vec<KvUnit>> {
        match self {
            PdChain::Snapshot(s) => {
                ensure!(
                    matches!(geometry, EngineGeometry::Snapshot { .. }),
                    InvalidArgument,
                    "snapshot chain against {geometry:?} geometry"
                );
                Ok(vec![KvUnit::Snapshot {
                    len: s.len,
                    bytes: pd_wire::encode_prefix_state(s),
                }])
            }
            PdChain::Blocks(blocks) => {
                ensure!(
                    matches!(geometry, EngineGeometry::Paged { .. }),
                    InvalidArgument,
                    "paged chain against {geometry:?} geometry"
                );
                Ok(blocks
                    .iter()
                    .map(|b| KvUnit::PagedBlock {
                        block: b.block.clone(),
                        k_sf: b.k_sf.clone(),
                        pools: b.pools.clone(),
                        rings: b.rings.clone(),
                    })
                    .collect())
            }
        }
    }

    /// Converts wire units (as delivered by a `Ready` action) into a
    /// chain, decoding snapshot bytes against the negotiated geometry.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on unit/geometry
    /// mismatches or a malformed snapshot payload.
    pub fn from_units(units: &[KvUnit], geometry: &EngineGeometry) -> Result<PdChain> {
        match geometry {
            EngineGeometry::Snapshot {
                n_self,
                n_cross,
                head_dim,
                hidden,
                index_dim,
                swa_window,
            } => {
                ensure!(
                    units.len() == 1,
                    InvalidArgument,
                    "a snapshot transfer carries one unit, got {}",
                    units.len()
                );
                let KvUnit::Snapshot { len, bytes } = &units[0] else {
                    return Err(Error::invalid("paged unit on a snapshot link"));
                };
                let snap = pd_wire::decode_prefix_state(
                    bytes,
                    *n_self,
                    *n_cross,
                    *head_dim,
                    *hidden,
                    *index_dim,
                    *swa_window,
                )?;
                ensure!(
                    snap.len == *len,
                    Internal,
                    "snapshot length disagreement ({})",
                    len
                );
                Ok(PdChain::Snapshot(Arc::new(snap)))
            }
            EngineGeometry::Paged { .. } => {
                let mut blocks = Vec::with_capacity(units.len());
                for u in units {
                    let KvUnit::PagedBlock {
                        block,
                        k_sf,
                        pools,
                        rings,
                    } = u
                    else {
                        return Err(Error::invalid("snapshot unit on a paged link"));
                    };
                    blocks.push(deepinfer_runtime::PrefixBlock {
                        block: block.clone(),
                        k_sf: k_sf.clone(),
                        pools: pools.clone(),
                        rings: rings.clone(),
                        last_used: 0,
                    });
                }
                Ok(PdChain::Blocks(blocks))
            }
        }
    }
}

/// The decode-role end of a P/D deployment, as the serving stack holds
/// it: the protocol client plus the admission cap the coordinator
/// enforces on top of the prefill side's own.
pub struct PdClientEnd {
    /// The protocol client (submit / drain / cancel).
    pub client: Arc<PdClient>,
    /// Maximum concurrently parked remote prefills.
    pub max_inflight: usize,
    /// The negotiated geometry (unit validation at import time).
    pub geometry: EngineGeometry,
}

/// The prefill-role end: a listener whose accepted, handshaked
/// connections the coordinator adopts and drains.
pub struct PdServiceEnd {
    /// Handshaked connections (adopted by the coordinator).
    pub conns: Receiver<PdServerConn>,
    /// The geometry this service handshakes against.
    pub geometry: EngineGeometry,
}

/// Connects a decode-role client to a prefill-role listener over a
/// real transport address.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on connect or handshake failure
/// (including a geometry mismatch — refused before any request flows).
pub fn connect_client(
    addr: &str,
    geometry: &EngineGeometry,
    max_inflight: usize,
) -> Result<Arc<PdClient>> {
    let parsed = PdAddr::parse(addr)?;
    let stream = parsed.connect()?;
    Ok(Arc::new(PdClient::connect(
        stream,
        geometry,
        max_inflight as u32,
    )?))
}

/// Connects decode-role clients to **multiple** prefill peers (the
/// multi-peer fleet): every address in `addrs` (comma- or
/// whitespace-separated) is dialed; a peer that refuses (down,
/// geometry mismatch) is skipped with a warning unless **none**
/// connect — a partial fleet serves, an empty one is fatal. Returns
/// the live clients in input order.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] when no peer could be connected.
pub fn connect_clients(
    addrs: &str,
    geometry: &EngineGeometry,
    max_inflight: usize,
) -> Result<Vec<Arc<PdClient>>> {
    let list: Vec<&str> = addrs
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    ensure!(
        !list.is_empty(),
        InvalidArgument,
        "no prefill peer addresses in {addrs:?}"
    );
    let mut clients = Vec::with_capacity(list.len());
    let mut last_err = String::new();
    for addr in &list {
        match connect_client(addr, geometry, max_inflight) {
            Ok(c) => clients.push(c),
            Err(e) => {
                eprintln!("deepinfer-pd: peer {addr} unavailable: {e}");
                last_err = format!("{addr}: {e}");
            }
        }
    }
    if clients.is_empty() {
        return Err(Error::Io(format!(
            "no prefill peer reachable (last: {last_err})"
        )));
    }
    if clients.len() < list.len() {
        eprintln!(
            "deepinfer-pd: {} of {} prefill peers up",
            clients.len(),
            list.len()
        );
    }
    Ok(clients)
}

/// Binds a prefill-role listener and starts its accept thread.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on bind failure.
pub fn start_service(addr: &str, geometry: &EngineGeometry) -> Result<PdServiceEnd> {
    let parsed = PdAddr::parse(addr)?;
    let listener = parsed.listen()?;
    let geom = geometry.clone();
    let (tx, conns) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("deepinfer-pd-accept".to_string())
        .spawn(move || loop {
            match listener.accept() {
                Ok(stream) => match PdServerConn::accept(stream, &geom) {
                    Ok(conn) => {
                        if tx.send(conn).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        eprintln!("deepinfer-pd: connection refused: {e}");
                    }
                },
                Err(e) => {
                    eprintln!("deepinfer-pd: accept failed: {e}");
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
        })
        .map_err(|e| Error::Io(format!("pd accept thread: {e}")))?;
    Ok(PdServiceEnd {
        conns,
        geometry: geometry.clone(),
    })
}

/// An in-memory prefill/decode pair over the duplex carrier — the
/// embedded topology and the test harness. The service end's accept
/// thread hands the connection to the returned receiver.
///
/// # Errors
/// Handshake failures (only on internal errors — the duplex carrier
/// cannot refuse).
pub fn duplex_pair(
    geometry: &EngineGeometry,
    max_inflight: usize,
) -> Result<(Arc<PdClient>, Receiver<PdServerConn>)> {
    let (client_stream, server_stream) = duplex();
    // The acceptor must run concurrently: the client's handshake
    // blocks until the server end answers.
    let geom = geometry.clone();
    let (tx, conns) = std::sync::mpsc::channel();
    std::thread::spawn(move || match PdServerConn::accept(server_stream, &geom) {
        Ok(conn) => {
            let _ = tx.send(conn);
        }
        Err(e) => eprintln!("deepinfer-pd: duplex accept failed: {e}"),
    });
    let client = Arc::new(PdClient::connect(
        client_stream,
        geometry,
        max_inflight as u32,
    )?);
    Ok((client, conns))
}

/// `n` in-memory prefill/decode pairs sharing one service feed — the
/// multi-peer test topology: the decode role sees `n` independent
/// client links, the prefill role drains `n` connections off one
/// receiver.
///
/// # Errors
/// Handshake failures (internal errors only).
pub fn duplex_pairs(
    geometry: &EngineGeometry,
    max_inflight: usize,
    n: usize,
) -> Result<(Vec<Arc<PdClient>>, Receiver<PdServerConn>)> {
    ensure!(n >= 1, InvalidArgument, "duplex_pairs needs n >= 1");
    let (tx, conns) = std::sync::mpsc::channel();
    let mut clients = Vec::with_capacity(n);
    for _ in 0..n {
        let (client_stream, server_stream) = duplex();
        let geom = geometry.clone();
        let tx = tx.clone();
        std::thread::spawn(move || match PdServerConn::accept(server_stream, &geom) {
            Ok(conn) => {
                let _ = tx.send(conn);
            }
            Err(e) => eprintln!("deepinfer-pd: duplex accept failed: {e}"),
        });
        clients.push(Arc::new(PdClient::connect(
            client_stream,
            geometry,
            max_inflight as u32,
        )?));
    }
    Ok((clients, conns))
}

/// What the decode-role coordinator does with one drained link action.
pub enum PdClientEvent {
    /// A remote prefill completed: admit the request with the chain
    /// imported at its first chunk (zero local prefill when the chain
    /// covers the whole prompt — the anchor then provides the first
    /// token's logits).
    Ready {
        /// The request id the coordinator submitted.
        req: u64,
        /// The decoded chain.
        chain: PdChain,
        /// The final forward result of the remote prefill.
        anchor: Anchor,
    },
    /// The remote path is unavailable: admit the request locally.
    Fallback {
        /// The request id.
        req: u64,
        /// Why (metrics label / diagnostics).
        reason: String,
    },
}

/// Converts drained [`DecodeAction`]s into coordinator events,
/// decoding units against the negotiated geometry (a decode failure
/// becomes a fallback — never a crash).
pub fn client_events(actions: Vec<DecodeAction>, geometry: &EngineGeometry) -> Vec<PdClientEvent> {
    actions
        .into_iter()
        .map(|a| match a {
            DecodeAction::Ready {
                req, units, anchor, ..
            } => match PdChain::from_units(&units, geometry) {
                Ok(chain) => PdClientEvent::Ready { req, chain, anchor },
                Err(e) => PdClientEvent::Fallback {
                    req,
                    reason: format!("chain decode failed: {e}"),
                },
            },
            DecodeAction::Fallback { req, reason } => PdClientEvent::Fallback { req, reason },
        })
        .collect()
}

/// The snapshot geometry of a model configuration (the CPU golden
/// engine's transfer layout).
pub fn snapshot_geometry_of(cfg: &deepinfer_runtime::ModelConfig) -> EngineGeometry {
    EngineGeometry::Snapshot {
        n_self: cfg.n_self_layers,
        n_cross: cfg.n_cross_layers,
        head_dim: cfg.head_dim,
        hidden: cfg.hidden_size,
        index_dim: cfg.dsa.num_heads * cfg.dsa.head_dim,
        swa_window: cfg.swa_window,
    }
}

/// Re-exported so the engine module can type the anchor it consumes.
pub use deepinfer_pd::Anchor as PdAnchor;

/// A transferred request's stop reason (the scheduler's variant).
pub const TRANSFERRED: StopReason = StopReason::Transferred;
