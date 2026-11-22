//! The P/D link: one connection, one reader thread, thread-safe
//! writers.
//!
//! Both ends share the same shape — a blocking reader thread that
//! folds frames into the session state machine and pushes actions
//! onto a bounded channel, plus a cloneable [`PdWrite`] handle the
//! engine threads use to submit requests or ship units. No async
//! runtime, no external crates: the engine loop polls the action
//! channel on its existing 10 ms cadence, so a slow or dead peer can
//! never stall a step.
//!
//! Shutdown is cooperative and deadlock-free by construction: the
//! handle's [`PdWrite`] is a **split** half — closing it half-closes
//! the socket (the peer's reader observes EOF, falls everything back
//! and exits) without ever needing a lock the local reader holds.
//! The local reader thread in turn exits once the peer closes its
//! side, so both threads always drain.
//!
//! * [`PdClient`] — the decode-role end: submits remote prefills and
//!   yields [`DecodeAction`]s (`Ready` to import, `Fallback` to
//!   prefill locally).
//! * [`PdServerConn`] — the prefill-role end: yields
//!   [`PrefillAction`]s (`Run` a worker, `Cancel` one) and ships the
//!   worker's units through the same writer.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use deepinfer_core::{Error, Result};

use crate::frame::{read_frame, write_frame, DEFAULT_MAX_FRAME};
use crate::geometry::EngineGeometry;
use crate::msg::{Anchor, Msg};
use crate::session::{DecodeAction, DecodeSide, PrefillAction, PrefillSide};
use crate::transport::{PdRead, PdStream, PdWrite};
use crate::unit::KvUnit;

/// Bounded action queue (a stalled engine must back-pressure the
/// reader, not let it buffer unbounded transfers).
const ACTION_QUEUE: usize = 64;

/// Debug-print helper (gated by DEEPINFER_PD_DEBUG=1; probes only —
/// remove before landing).
fn pd_debug(f: impl FnOnce()) {
    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
        f();
    }
}

/// Counters shared between the reader thread and the handle.
#[derive(Default)]
pub struct LinkCounters {
    /// Frames received.
    pub frames_rx: AtomicU64,
    /// Frames sent.
    pub frames_tx: AtomicU64,
    /// KV payload bytes received.
    pub bytes_rx: AtomicU64,
    /// KV payload bytes sent.
    pub bytes_tx: AtomicU64,
}

/// Shared link plumbing (one per connection).
struct Shared {
    writer: PdWrite,
    alive: Arc<AtomicBool>,
    counters: Arc<LinkCounters>,
}

impl Shared {
    /// Sends one message. A dead link is a no-op (the reader thread is
    /// the death authority and has already flushed fallbacks).
    fn send(&self, msg: &Msg) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }
        let payload = msg.encode();
        let sent = self.writer.with(|w| write_frame(w, &payload)).is_ok();
        if sent {
            self.counters.frames_tx.fetch_add(1, Ordering::Relaxed);
            if let Msg::Unit { unit, .. } = msg {
                self.counters
                    .bytes_tx
                    .fetch_add(unit.wire_bytes() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// The decode-role link end.
pub struct PdClient {
    shared: Arc<Shared>,
    session: Arc<Mutex<DecodeSide>>,
    /// The reader thread's action queue. Mutex-wrapped so the handle
    /// is `Sync` (an `Arc<PdClient>` crosses the coordinator/engine
    /// thread boundary).
    actions: Mutex<Receiver<DecodeAction>>,
}

impl PdClient {
    /// Connects on `stream` and handshakes: the client's geometry must
    /// match the server's or the link is refused before any request
    /// flows.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a version or
    /// geometry mismatch; [`deepinfer_core::Error::Io`] on stream
    /// failure.
    pub fn connect(
        mut stream: PdStream,
        geometry: &EngineGeometry,
        max_inflight: u32,
    ) -> Result<PdClient> {
        let hello = Msg::Hello {
            max_inflight,
            geometry: geometry.clone(),
        };
        write_frame(&mut stream, &hello.encode())?;
        let reply = read_frame(&mut stream, DEFAULT_MAX_FRAME)?
            .ok_or_else(|| Error::Io("pd handshake: peer closed".into()))?;
        match Msg::decode(&reply, geometry)? {
            Msg::Welcome => {}
            Msg::Refused(r) => {
                return Err(Error::invalid(format!("pd link refused: {r}")));
            }
            other => {
                return Err(Error::invalid(format!(
                    "pd handshake: unexpected {other:?}"
                )))
            }
        }
        let (rd, wr) = stream.split()?;
        let alive = Arc::new(AtomicBool::new(true));
        let shared = Arc::new(Shared {
            writer: wr,
            alive: alive.clone(),
            counters: Arc::new(LinkCounters::default()),
        });
        let session = Arc::new(Mutex::new(DecodeSide::new()));
        let (tx, actions) = std::sync::mpsc::sync_channel(ACTION_QUEUE);
        spawn_decode_reader(
            rd,
            shared.clone(),
            session.clone(),
            geometry.clone(),
            tx,
            alive,
        );
        Ok(PdClient {
            shared,
            session,
            actions: Mutex::new(actions),
        })
    }

    /// Whether the link is usable (a dead link never resurrects; the
    /// caller falls back to local prefills and reconnects at the
    /// deployment level).
    pub fn alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    /// Submits a remote prefill. Returns `false` (without submitting)
    /// when the link is dead or the request id is a duplicate.
    pub fn submit(&self, req: u64, tokens: &[u32]) -> bool {
        if !self.alive() {
            return false;
        }
        {
            let mut s = self.session.lock().expect("pd session lock");
            if s.submitted(req).is_err() {
                return false;
            }
        }
        self.shared.send(&Msg::Submit {
            req,
            tokens: tokens.to_vec(),
        });
        self.alive()
    }

    /// Cancels a submitted request (client disconnect, deadline): the
    /// prefill side stops any worker work for it.
    pub fn cancel(&self, req: u64) {
        self.shared.send(&Msg::Abort {
            req,
            reason: "decode side cancelled".into(),
        });
        self.session.lock().expect("pd session lock").cancelled(req);
    }

    /// Non-blocking action drain (the engine's step cadence).
    pub fn drain(&self) -> Vec<DecodeAction> {
        let mut out = Vec::new();
        let rx = self.actions.lock().expect("pd action lock");
        while let Ok(a) = rx.try_recv() {
            out.push(a);
        }
        out
    }

    /// Blocks for one action or the timeout (single-request tests and
    /// the offline path).
    ///
    /// # Errors
    /// Never returns an error; `None` on timeout or reader exit.
    pub fn recv_timeout(&self, to: std::time::Duration) -> Option<DecodeAction> {
        self.actions
            .lock()
            .expect("pd action lock")
            .recv_timeout(to)
            .ok()
    }

    /// Link counters.
    pub fn counters(&self) -> &LinkCounters {
        &self.shared.counters
    }

    /// In-flight remote prefills.
    pub fn inflight(&self) -> usize {
        self.session.lock().expect("pd session lock").inflight()
    }

    /// Orderly shutdown: say bye and half-close our writing side. The
    /// peer's reader drains, falls any pending requests back and
    /// exits; our own reader exits once the peer reciprocates.
    pub fn shutdown(&self) {
        self.shared.send(&Msg::Bye);
        self.shared.alive.store(false, Ordering::Release);
        self.shared.writer.close();
    }
}

impl Drop for PdClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The reader thread body for the decode side.
fn spawn_decode_reader(
    rd: PdRead,
    shared: Arc<Shared>,
    session: Arc<Mutex<DecodeSide>>,
    geometry: EngineGeometry,
    tx: SyncSender<DecodeAction>,
    alive: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut rd = rd;
        loop {
            let frame = read_frame(&mut rd, DEFAULT_MAX_FRAME);
            let payload = match frame {
                Ok(Some(p)) => p,
                Ok(None) => {
                    pd_debug(|| eprintln!("PROBE: decode reader EOF"));
                    break;
                }
                Err(e) => {
                    pd_debug(|| eprintln!("PROBE: decode reader err {e}"));
                    break;
                }
            };
            shared.counters.frames_rx.fetch_add(1, Ordering::Relaxed);
            let msg = match Msg::decode(&payload, &geometry) {
                Ok(m) => m,
                Err(e) => {
                    pd_debug(|| eprintln!("PROBE: decode frame decode err {e}"));
                    break; // protocol violation: link dies
                }
            };
            if let Msg::Unit { unit, .. } = &msg {
                shared
                    .counters
                    .bytes_rx
                    .fetch_add(unit.wire_bytes() as u64, Ordering::Relaxed);
            }
            let actions = session.lock().expect("pd session lock").on_msg(&msg);
            match actions {
                Ok(acts) => {
                    if matches!(msg, Msg::Ping) {
                        shared.send(&Msg::Pong);
                    }
                    for a in acts {
                        if tx.send(a).is_err() {
                            alive.store(false, Ordering::Release);
                            return; // consumer gone
                        }
                    }
                }
                Err(e) => {
                    pd_debug(|| eprintln!("PROBE: decode session violation: {e}"));
                    // Protocol violation: flush fallbacks, then die.
                    let acts = session
                        .lock()
                        .expect("pd session lock")
                        .fall_back_all("pd protocol violation");
                    for a in acts {
                        if tx.send(a).is_err() {
                            break;
                        }
                    }
                    break;
                }
            }
        }
        // Link death: everything pending falls back.
        let acts = session
            .lock()
            .expect("pd session lock")
            .fall_back_all("pd link closed");
        for a in acts {
            if tx.send(a).is_err() {
                break;
            }
        }
        alive.store(false, Ordering::Release);
        // Half-close so a still-blocked peer reader also drains.
        shared.writer.close();
    })
}

/// The prefill-role end of one accepted connection.
pub struct PdServerConn {
    shared: Arc<Shared>,
    session: Arc<Mutex<PrefillSide>>,
    geometry: EngineGeometry,
    actions: Receiver<PrefillAction>,
}

impl PdServerConn {
    /// Handshakes an accepted connection (version + geometry check).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on mismatch (the
    /// stream is then unusable); [`deepinfer_core::Error::Io`] on
    /// stream failure.
    pub fn accept(mut stream: PdStream, geometry: &EngineGeometry) -> Result<PdServerConn> {
        let hello = read_frame(&mut stream, DEFAULT_MAX_FRAME)?
            .ok_or_else(|| Error::Io("pd accept: client closed".into()))?;
        let (max_inflight, client_geom) = match Msg::decode(&hello, geometry)? {
            Msg::Hello {
                max_inflight,
                geometry,
            } => (max_inflight as usize, geometry),
            other => {
                return Err(Error::invalid(format!(
                    "pd accept: expected Hello, got {other:?}"
                )))
            }
        };
        if !geometry.compatible(&client_geom) {
            let refused = Msg::Refused(format!(
                "geometry mismatch: server {geometry:?} vs client {client_geom:?}"
            ));
            let _ = write_frame(&mut stream, &refused.encode());
            return Err(Error::invalid("pd geometry mismatch"));
        }
        write_frame(&mut stream, &Msg::Welcome.encode())?;
        let (rd, wr) = stream.split()?;
        let alive = Arc::new(AtomicBool::new(true));
        let shared = Arc::new(Shared {
            writer: wr,
            alive: alive.clone(),
            counters: Arc::new(LinkCounters::default()),
        });
        let session = Arc::new(Mutex::new(PrefillSide::new(max_inflight)));
        let (tx, actions) = std::sync::mpsc::sync_channel(ACTION_QUEUE);
        spawn_prefill_reader(
            rd,
            shared.clone(),
            session.clone(),
            geometry.clone(),
            tx,
            alive,
        );
        Ok(PdServerConn {
            shared,
            session,
            geometry: geometry.clone(),
            actions,
        })
    }

    /// Whether the connection is usable.
    pub fn alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    /// The negotiated geometry (the unit shape this end must emit).
    pub fn geometry(&self) -> &EngineGeometry {
        &self.geometry
    }

    /// Non-blocking action drain.
    pub fn drain(&self) -> Vec<PrefillAction> {
        let mut out = Vec::new();
        while let Ok(a) = self.actions.try_recv() {
            out.push(a);
        }
        out
    }

    /// Blocks for one action or the timeout.
    ///
    /// # Errors
    /// Never returns an error; `None` on timeout or reader exit.
    pub fn recv_timeout(&self, to: std::time::Duration) -> Option<PrefillAction> {
        self.actions.recv_timeout(to).ok()
    }

    /// Rejects a request the session could not admit (capacity): the
    /// decode side falls back to a local prefill.
    pub fn reject(&self, req: u64, reason: &str) {
        self.shared.send(&Msg::Rejected {
            req,
            reason: reason.to_string(),
        });
        self.session.lock().expect("pd session lock").finished(req);
    }

    /// Sends one KV unit for `req` at block `index`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the write fails.
    pub fn send_unit(&self, req: u64, index: u32, unit: KvUnit) -> Result<()> {
        if !self.alive() {
            return Err(Error::Io("pd link is down".into()));
        }
        let wire = unit.wire_bytes() as u64;
        self.shared.writer.with(|w| {
            write_frame(
                w,
                &Msg::Unit {
                    req,
                    index,
                    unit: unit.clone(),
                }
                .encode(),
            )
        })?;
        self.shared
            .counters
            .frames_tx
            .fetch_add(1, Ordering::Relaxed);
        self.shared
            .counters
            .bytes_tx
            .fetch_add(wire, Ordering::Relaxed);
        Ok(())
    }

    /// Sends the final anchor.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the write fails.
    pub fn send_anchor(&self, req: u64, anchor: Anchor) -> Result<()> {
        if !self.alive() {
            return Err(Error::Io("pd link is down".into()));
        }
        self.shared
            .writer
            .with(|w| write_frame(w, &Msg::AnchorMsg { req, anchor }.encode()))
    }

    /// Seals the transfer.
    pub fn send_commit(&self, req: u64, n_tokens: usize) {
        self.shared.send(&Msg::Commit { req, n_tokens });
        self.session.lock().expect("pd session lock").finished(req);
    }

    /// Aborts a request this side could not complete.
    pub fn send_abort(&self, req: u64, reason: &str) {
        self.shared.send(&Msg::Abort {
            req,
            reason: reason.to_string(),
        });
        self.session.lock().expect("pd session lock").finished(req);
    }

    /// Link counters.
    pub fn counters(&self) -> &LinkCounters {
        &self.shared.counters
    }

    /// In-flight admitted requests.
    pub fn inflight(&self) -> usize {
        self.session.lock().expect("pd session lock").inflight()
    }
}

impl PdServerConn {
    /// A `Send + Sync` handle to this connection's writer and session
    /// bookkeeping — what the serving engine threads hold to ship KV
    /// units while the connection object itself (with its action
    /// receiver) stays with the role coordinator that drains it.
    pub fn handle(&self) -> PdConnHandle {
        PdConnHandle {
            shared: Arc::clone(&self.shared),
            session: Arc::clone(&self.session),
        }
    }
}

/// The engine-thread side of a [`PdServerConn`]: unit/anchor/commit
/// shipping and admission bookkeeping, without the action receiver.
#[derive(Clone)]
pub struct PdConnHandle {
    shared: Arc<Shared>,
    session: Arc<Mutex<PrefillSide>>,
}

impl PdConnHandle {
    /// Whether the connection is usable.
    pub fn alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    /// Whether the decode peer still holds request `req` admitted (a
    /// cancel removes it): the export path skips transfers for
    /// cancelled requests instead of shipping unsolicited units.
    pub fn is_running(&self, req: u64) -> bool {
        self.session
            .lock()
            .expect("pd session lock")
            .is_running(req)
    }

    /// Sends one KV unit for `req` at block `index`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the write fails or the link
    /// is down (the decode side then falls back).
    pub fn send_unit(&self, req: u64, index: u32, unit: KvUnit) -> Result<()> {
        if !self.alive() {
            return Err(Error::Io("pd link is down".into()));
        }
        let wire = unit.wire_bytes() as u64;
        self.shared.writer.with(|w| {
            write_frame(
                w,
                &Msg::Unit {
                    req,
                    index,
                    unit: unit.clone(),
                }
                .encode(),
            )
        })?;
        self.shared
            .counters
            .frames_tx
            .fetch_add(1, Ordering::Relaxed);
        self.shared
            .counters
            .bytes_tx
            .fetch_add(wire, Ordering::Relaxed);
        Ok(())
    }

    /// Sends the final anchor.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the write fails.
    pub fn send_anchor(&self, req: u64, anchor: Anchor) -> Result<()> {
        if !self.alive() {
            return Err(Error::Io("pd link is down".into()));
        }
        self.shared
            .writer
            .with(|w| write_frame(w, &Msg::AnchorMsg { req, anchor }.encode()))
    }

    /// Seals the transfer and frees the admission slot.
    pub fn send_commit(&self, req: u64, n_tokens: usize) {
        self.shared.send(&Msg::Commit { req, n_tokens });
        self.session.lock().expect("pd session lock").finished(req);
    }

    /// Aborts a request this side could not complete.
    pub fn send_abort(&self, req: u64, reason: &str) {
        self.shared.send(&Msg::Abort {
            req,
            reason: reason.to_string(),
        });
        self.session.lock().expect("pd session lock").finished(req);
    }

    /// Transfer counters.
    pub fn counters(&self) -> &LinkCounters {
        &self.shared.counters
    }
}

impl Drop for PdServerConn {
    fn drop(&mut self) {
        if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
            eprintln!("PROBE: PdServerConn dropped");
        }
        self.shared.alive.store(false, Ordering::Release);
        self.shared.writer.close();
    }
}

/// The reader thread body for the prefill side.
fn spawn_prefill_reader(
    rd: PdRead,
    shared: Arc<Shared>,
    session: Arc<Mutex<PrefillSide>>,
    geometry: EngineGeometry,
    tx: SyncSender<PrefillAction>,
    alive: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut rd = rd;
        loop {
            let frame = read_frame(&mut rd, DEFAULT_MAX_FRAME);
            let payload = match frame {
                Ok(Some(p)) => p,
                Ok(None) => {
                    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                        eprintln!("PROBE: prefill reader EOF");
                    }
                    break;
                }
                Err(e) => {
                    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                        eprintln!("PROBE: prefill reader err {e}");
                    }
                    break;
                }
            };
            shared.counters.frames_rx.fetch_add(1, Ordering::Relaxed);
            let msg = match Msg::decode(&payload, &geometry) {
                Ok(m) => m,
                Err(e) => {
                    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                        eprintln!("PROBE: prefill reader decode err {e}");
                    }
                    break;
                }
            };
            let actions = session.lock().expect("pd session lock").on_msg(&msg);
            match actions {
                Ok(acts) => {
                    if matches!(msg, Msg::Ping) {
                        shared.send(&Msg::Pong);
                    }
                    for a in acts {
                        if tx.send(a).is_err() {
                            alive.store(false, Ordering::Release);
                            return;
                        }
                    }
                }
                Err(e) => {
                    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                        eprintln!("PROBE: prefill reader session violation: {e}");
                    }
                    break; // protocol violation: link dies
                }
            }
        }
        alive.store(false, Ordering::Release);
        shared.writer.close();
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::duplex;

    fn geom() -> EngineGeometry {
        EngineGeometry::Snapshot {
            n_self: 1,
            n_cross: 1,
            head_dim: 4,
            hidden: 8,
            swa_window: 4,
        }
    }

    fn unit(i: u8) -> KvUnit {
        KvUnit::Snapshot {
            len: 2,
            bytes: vec![i; 8],
        }
    }

    /// Connects a client and a server over an in-memory duplex with
    /// the acceptor on its own thread (the handshake is blocking on
    /// both carriers).
    fn pair() -> (PdClient, PdServerConn) {
        let (client_stream, server_stream) = duplex();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let conn = match PdServerConn::accept(server_stream, &geom()) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let _ = tx.send(Ok(conn));
        });
        let client = PdClient::connect(client_stream, &geom(), 4).expect("client handshake");
        let server = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("server handshake")
            .expect("server accept");
        (client, server)
    }

    #[test]
    fn end_to_end_happy_path_over_duplex() {
        let (client, server) = pair();

        assert!(client.submit(1, &[10, 11, 12]));
        let act = server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(
            act,
            PrefillAction::Run {
                req: 1,
                tokens: vec![10, 11, 12]
            }
        );
        server.send_unit(1, 0, unit(0)).unwrap();
        server.send_unit(1, 1, unit(1)).unwrap();
        server
            .send_anchor(
                1,
                Anchor {
                    logits: vec![1.0, 2.0],
                    hidden: vec![0.5],
                },
            )
            .unwrap();
        server.send_commit(1, 4);
        let act = client
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        match act {
            DecodeAction::Ready {
                req,
                units,
                anchor: got_anchor,
                n_tokens,
            } => {
                assert_eq!(req, 1);
                assert_eq!(units, vec![unit(0), unit(1)]);
                assert_eq!(got_anchor.logits, vec![1.0, 2.0]);
                assert_eq!(n_tokens, 4);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        assert_eq!(client.inflight(), 0);
        assert_eq!(server.inflight(), 0);
        assert_eq!(client.counters().bytes_rx.load(Ordering::Relaxed), 50);
        assert_eq!(server.counters().bytes_tx.load(Ordering::Relaxed), 50);
    }

    #[test]
    fn geometry_mismatch_is_refused() {
        let (client_stream, server_stream) = duplex();
        let other = EngineGeometry::Snapshot {
            n_self: 2,
            n_cross: 1,
            head_dim: 4,
            hidden: 8,
            swa_window: 4,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(PdServerConn::accept(server_stream, &geom()));
        });
        assert!(PdClient::connect(client_stream, &other, 1).is_err());
        assert!(rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .is_err());
    }

    #[test]
    fn server_abort_falls_back_on_client() {
        let (client, server) = pair();
        client.submit(7, &[1]);
        server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        server.send_abort(7, "worker exploded");
        let act = client
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(matches!(act, DecodeAction::Fallback { req: 7, .. }));
    }

    #[test]
    fn dropping_the_server_falls_everything_back() {
        let (client, server) = pair();
        client.submit(1, &[1]);
        client.submit(2, &[2]);
        server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        drop(server);
        let mut fallbacks = 0;
        while let Some(a) = client.recv_timeout(std::time::Duration::from_secs(5)) {
            assert!(matches!(a, DecodeAction::Fallback { .. }));
            fallbacks += 1;
        }
        assert_eq!(fallbacks, 2);
        assert!(!client.alive());
        // A dead link refuses new submits.
        assert!(!client.submit(3, &[3]));
    }

    #[test]
    fn cancel_reaches_the_server() {
        let (client, server) = pair();
        assert!(client.submit(5, &[1, 2]));
        let act = server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(matches!(act, PrefillAction::Run { req: 5, .. }));
        client.cancel(5);
        let act = server
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(act, PrefillAction::Cancel { req: 5 });
    }

    #[test]
    fn ping_is_ponged_and_shutdown_is_orderly() {
        let (client, server) = pair();
        // Inject a Ping through the client's writer.
        client
            .shared
            .writer
            .with(|w| write_frame(w, &Msg::Ping.encode()))
            .unwrap();
        // The server's reader replies Pong; the client's reader folds
        // it silently. Give both threads a beat.
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(client.alive() && server.alive());
        client.shutdown();
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(!server.alive(), "server sees the Bye as link death");
    }

    #[test]
    fn tcp_loopback_link_roundtrip() {
        let l = crate::transport::PdAddr::Tcp("127.0.0.1".into(), 0)
            .listen()
            .unwrap();
        let addr = l.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let stream = l.accept().unwrap();
            let conn = PdServerConn::accept(stream, &geom()).unwrap();
            let act = conn
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            match act {
                PrefillAction::Run { req, tokens } => {
                    conn.send_unit(req, 0, unit(0)).unwrap();
                    conn.send_anchor(
                        req,
                        Anchor {
                            logits: vec![3.0],
                            hidden: vec![0.1],
                        },
                    )
                    .unwrap();
                    conn.send_commit(req, tokens.len());
                }
                other => panic!("expected Run, got {other:?}"),
            }
            conn
        });
        let client = PdClient::connect(addr.connect().unwrap(), &geom(), 2).unwrap();
        assert!(client.submit(42, &[5, 6]));
        let act = client
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(matches!(act, DecodeAction::Ready { req: 42, .. }));
        client.shutdown();
        let conn = server.join().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while conn.alive() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!conn.alive(), "server link drained after client shutdown");
    }
}
