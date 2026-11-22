//! The background KV shipper (on-the-fly streaming, P2-11 follow-up).
//!
//! [`PdShipper`] decouples *producing* KV units from *writing them to
//! the socket*: the prefill-role engine thread enqueues blocks as its
//! prefill chunks finalize them (a bounded, cheap channel operation)
//! and immediately launches the next chunk's forward, while a
//! dedicated drain thread streams the bytes through the link. This is
//! the overlap Mooncake/NIXL-style on-the-fly transfer buys: the
//! socket time of block N hides behind the compute of chunk N+1.
//!
//! The queue is a FIFO with one writer thread per connection, so the
//! per-request ordering the protocol demands (units in block order,
//! then the anchor, then the commit) is preserved by construction —
//! every requester shares the same shipper and items are enqueued in
//! protocol order.
//!
//! Failure semantics match the synchronous path exactly: a dead link
//! discards queued items (the drain thread keeps draining so the
//! channel never wedges; the decode side observes the link death and
//! falls back to a local prefill — a partially-shipped transfer is
//! never trusted). `Stop` is a FIFO item, so a stop issued after the
//! final commit still flushes everything enqueued before it.

use std::sync::mpsc::{Receiver, RecvError, SyncSender};
use std::sync::Arc;

use deepinfer_core::{Error, Result};

use crate::link::PdConnHandle;
use crate::msg::Anchor;
use crate::unit::KvUnit;

/// Bounded queue depth (items). One item is one wire frame; a
/// full queue back-pressures the engine thread onto the socket's own
/// back-pressure — a slow decode peer slows the prefill producer the
/// same way a blocking write would, without any unbounded buffering.
const QUEUE_DEPTH: usize = 64;

/// One shipping instruction (FIFO per connection).
enum ShipItem {
    /// One KV unit for `req` at block `index`.
    Unit {
        req: u64,
        index: u32,
        unit: KvUnit,
    },
    /// The final anchor and the sealing commit.
    Seal {
        req: u64,
        anchor: Anchor,
        n_tokens: usize,
    },
    /// Abort a request this side could not complete.
    Abort {
        req: u64,
        reason: String,
    },
    /// Run the callback (flush acknowledgement) on the drain thread.
    Wake(Box<dyn FnOnce() + Send>),
    /// Drain the queue and exit (the coordinator drops the link).
    Stop,
}

/// The handle-side error set.
fn closed() -> Error {
    Error::Io("pd shipper is gone".into())
}

/// A background drain thread for one [`PdConnHandle`].
///
/// Cloneable (an `Arc` internally); the thread exits when [`Stop`]
/// (`PdShipper::stop`) arrives or every sender drops. All send
/// failures are silent: the link's own death authority (its reader
/// thread) is what reports the failure to the decode side.
pub struct PdShipper {
    tx: SyncSender<ShipItem>,
}

impl PdShipper {
    /// Spawns the drain thread for `handle`.
    pub fn spawn(handle: PdConnHandle) -> Arc<PdShipper> {
        let (tx, rx) = std::sync::mpsc::sync_channel(QUEUE_DEPTH);
        std::thread::Builder::new()
            .name("deepinfer-pd-shipper".to_string())
            .spawn(move || drain(handle, rx))
            .map_err(|e| Error::Io(format!("pd shipper thread: {e}")))
            .expect("pd shipper thread spawns");
        Arc::new(PdShipper { tx })
    }

    /// Enqueues one KV unit (block order is the caller's duty — one
    /// FIFO per connection keeps it trivially true).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the shipper has stopped
    /// (the link is dying; the caller treats it like a dead link).
    pub fn unit(&self, req: u64, index: u32, unit: KvUnit) -> Result<()> {
        self.tx
            .send(ShipItem::Unit { req, index, unit })
            .map_err(|_| closed())
    }

    /// Enqueues the final anchor + commit (seals the transfer).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when the shipper has stopped.
    pub fn seal(&self, req: u64, anchor: Anchor, n_tokens: usize) -> Result<()> {
        self.tx
            .send(ShipItem::Seal {
                req,
                anchor,
                n_tokens,
            })
            .map_err(|_| closed())
    }

    /// Enqueues an abort (never fails: an abort after the thread's
    /// exit is a no-op by definition).
    pub fn abort(&self, req: u64, reason: &str) {
        let _ = self.tx.send(ShipItem::Abort {
            req,
            reason: reason.to_string(),
        });
    }

    /// Enqueues the drain-and-exit marker. Everything enqueued before
    /// it still ships.
    pub fn stop(&self) {
        let _ = self.tx.send(ShipItem::Stop);
    }

    /// Blocks until the queue is empty and the drain thread has
    /// written everything it held (tests and graceful shutdown).
    pub fn flush(&self) {
        // Round-trip a callback through the same FIFO: when the drain
        // thread runs it, everything enqueued before has been sent.
        let (tx, rx) = std::sync::mpsc::channel();
        if self
            .tx
            .send(ShipItem::Wake(Box::new(move || {
                let _ = tx.send(());
            })))
            .is_ok()
        {
            let _ = rx.recv_timeout(std::time::Duration::from_secs(10));
        }
    }
}

/// The drain thread body: one blocking receive at a time, forever in
/// FIFO order.
fn drain(handle: PdConnHandle, rx: Receiver<ShipItem>) {
    loop {
        let item = match rx.recv() {
            Ok(i) => i,
            Err(RecvError) => {
                if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                    eprintln!("PROBE: shipper exiting (senders gone)");
                }
                return; // all senders gone
            }
        };
        if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
            eprintln!("PROBE: shipper item {:?}", std::mem::discriminant(&item));
        }
        match item {
            ShipItem::Unit { req, index, unit } => {
                if handle.send_unit(req, index, unit).is_err() {
                    if std::env::var("DEEPINFER_PD_DEBUG").is_ok() {
                        eprintln!("PROBE: shipper unit send failed");
                    }
                    // Dead link: keep draining (discard) so producers
                    // never wedge; the decode side already fell back.
                }
            }
            ShipItem::Seal {
                req,
                anchor,
                n_tokens,
            } => {
                if handle.send_anchor(req, anchor).is_ok() {
                    handle.send_commit(req, n_tokens);
                }
            }
            ShipItem::Abort { req, reason } => handle.send_abort(req, &reason),
            ShipItem::Wake(w) => w(),
            ShipItem::Stop => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::{PdClient, PdServerConn};
    use crate::session::DecodeAction;
    use crate::transport::duplex;
    use crate::EngineGeometry;
    use std::time::Duration;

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

    fn anchor() -> Anchor {
        Anchor {
            logits: vec![1.0, 2.0],
            hidden: vec![0.5],
        }
    }

    /// Client + (server conn, shipper) over an in-memory duplex.
    fn shipped_pair() -> (PdClient, PdServerConn, Arc<PdShipper>) {
        let (client_stream, server_stream) = duplex();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let conn = PdServerConn::accept(server_stream, &geom()).unwrap();
            let _ = tx.send(conn);
        });
        let client = PdClient::connect(client_stream, &geom(), 4).unwrap();
        let conn = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let shipper = PdShipper::spawn(conn.handle());
        (client, conn, shipper)
    }

    #[test]
    fn ships_units_in_order_and_seals() {
        let (client, _conn, shipper) = shipped_pair();
        assert!(client.submit(1, &[1, 2]));
        shipper.unit(1, 0, unit(0)).unwrap();
        shipper.unit(1, 1, unit(1)).unwrap();
        shipper.unit(1, 2, unit(2)).unwrap();
        shipper.seal(1, anchor(), 6).unwrap();
        shipper.flush();
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Ready {
                req,
                units,
                anchor: got,
                n_tokens,
            } => {
                assert_eq!(req, 1);
                assert_eq!(units, vec![unit(0), unit(1), unit(2)]);
                assert_eq!(got, anchor());
                assert_eq!(n_tokens, 6);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        assert_eq!(client.inflight(), 0);
    }

    #[test]
    fn interleave_enqueue_with_arrival() {
        // The on-the-fly contract: units are observable on the decode
        // side BEFORE the seal — a slow producer's early blocks are
        // already parked in the session while later chunks compute.
        let (client, _conn, shipper) = shipped_pair();
        assert!(client.submit(7, &[1, 2]));
        shipper.unit(7, 0, unit(0)).unwrap();
        shipper.flush();
        // No Ready yet (no commit), but the unit arrived: the session
        // holds it (inflight 1) and a duplicate index would now be a
        // protocol violation on the wire — observed as a dead link.
        assert_eq!(client.inflight(), 1);
        assert!(client.recv_timeout(Duration::from_millis(50)).is_none());
        shipper.unit(7, 1, unit(1)).unwrap();
        shipper.seal(7, anchor(), 4).unwrap();
        shipper.flush();
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Ready { req, units, .. } => {
                assert_eq!(req, 7);
                assert_eq!(units, vec![unit(0), unit(1)]);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
    }

    #[test]
    fn abort_reaches_the_decode_side() {
        let (client, _conn, shipper) = shipped_pair();
        assert!(client.submit(3, &[1, 2]));
        shipper.unit(3, 0, unit(0)).unwrap();
        shipper.abort(3, "worker exploded");
        shipper.flush();
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Fallback { req, reason } => {
                assert_eq!(req, 3);
                assert!(reason.contains("aborted"), "reason: {reason}");
            }
            other => panic!("expected Fallback, got {other:?}"),
        }
    }

    #[test]
    fn dead_link_discards_without_wedging() {
        let (client, conn, shipper) = shipped_pair();
        assert!(client.submit(5, &[1, 2]));
        drop(client); // kills the link (both readers observe EOF)
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while conn.alive() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!conn.alive());
        // Enqueues still succeed (bounded queue), sends fail silently,
        // and the shipper stays drainable — no wedge, no panic.
        for i in 0..8 {
            let _ = shipper.unit(5, i, unit(i as u8));
        }
        let _ = shipper.seal(5, anchor(), 16);
        shipper.stop();
        shipper.flush();
    }

    #[test]
    fn stop_flushes_pending_items_first() {
        let (client, _conn, shipper) = shipped_pair();
        assert!(client.submit(9, &[1, 2]));
        shipper.unit(9, 0, unit(0)).unwrap();
        shipper.seal(9, anchor(), 2).unwrap();
        shipper.stop(); // FIFO: the seal ships before the exit.
        shipper.flush();
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Ready { req, units, .. } => {
                assert_eq!(req, 9);
                assert_eq!(units, vec![unit(0)]);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
    }
}
