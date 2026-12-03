//! The prefill worker surface: what a prefill-role engine must
//! implement to serve remote prefills through a
//! [`PdServerConn`](crate::link::PdServerConn).
//!
//! The worker owns the model; the link owns the protocol. A worker
//! call prefills `tokens` for request `req` and, through the `sink`
//! closure, emits the KV units **in block order** as they finalize
//! (for the GPU paged engine: as chunks complete; for the CPU golden
//! engine: one snapshot unit at the end), then returns the anchor.
//! The caller (the server's prefill role) forwards the units, sends
//! the anchor and seals with a commit — or aborts on any error.

use deepinfer_core::Result;

use crate::msg::Anchor;
use crate::unit::KvUnit;

/// The engine-side prefill work behind a prefill-role link.
pub trait PrefillWorker {
    /// Prefills `tokens` for request `req`, emitting finalized KV
    /// units through `sink` (block order; `index` is the block
    /// position). Returns the last-position anchor on success.
    ///
    /// # Errors
    /// Any [`deepinfer_core::Error`] aborts the request (the caller
    /// ships an `Abort` and the decode side falls back to a local
    /// prefill).
    fn remote_prefill(
        &mut self,
        req: u64,
        tokens: &[u32],
        sink: &mut dyn FnMut(u32, KvUnit) -> Result<()>,
    ) -> Result<Anchor>;
}

/// A deterministic worker for tests: serves fixed units and an
/// anchor, optionally failing after `fail_after` units (the abort
/// path under test).
#[cfg(test)]
#[derive(Default)]
pub(crate) struct FakeWorker {
    /// Units to emit (one per block index).
    pub units: Vec<KvUnit>,
    /// The anchor to return.
    pub anchor: Option<Anchor>,
    /// When set, the worker fails after emitting this many units.
    pub fail_after: Option<usize>,
}

#[cfg(test)]
impl PrefillWorker for FakeWorker {
    fn remote_prefill(
        &mut self,
        _req: u64,
        _tokens: &[u32],
        sink: &mut dyn FnMut(u32, KvUnit) -> Result<()>,
    ) -> Result<Anchor> {
        for (i, u) in self.units.iter().enumerate() {
            if let Some(n) = self.fail_after {
                if i >= n {
                    return Err(deepinfer_core::Error::internal("fake worker failure"));
                }
            }
            sink(i as u32, u.clone())?;
        }
        if let Some(n) = self.fail_after {
            if self.units.len() >= n {
                return Err(deepinfer_core::Error::internal("fake worker failure"));
            }
        }
        Ok(self.anchor.clone().unwrap_or(Anchor {
            logits: vec![0.0],
            hidden: vec![0.0],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::{PdClient, PdServerConn};
    use crate::session::{DecodeAction, PrefillAction};
    use crate::transport::duplex;
    use crate::EngineGeometry;
    use std::time::Duration;

    fn geom() -> EngineGeometry {
        EngineGeometry::Snapshot {
            n_self: 1,
            n_cross: 1,
            head_dim: 4,
            hidden: 8,
            index_dim: 8,
            swa_window: 4,
        }
    }

    fn unit(i: u8) -> KvUnit {
        KvUnit::Snapshot {
            len: 2,
            bytes: vec![i; 8],
        }
    }

    /// Drives one request through a worker-backed server connection.
    fn serve(conn: &PdServerConn, worker: &mut dyn PrefillWorker) {
        match conn.recv_timeout(Duration::from_secs(5)).expect("action") {
            PrefillAction::Run { req, tokens } => {
                let mut sink = |i: u32, u: KvUnit| conn.send_unit(req, i, u);
                match worker.remote_prefill(req, &tokens, &mut sink) {
                    Ok(anchor) => {
                        conn.send_anchor(req, anchor).unwrap();
                        conn.send_commit(req, tokens.len());
                    }
                    Err(e) => conn.send_abort(req, &e.to_string()),
                }
            }
            other => panic!("expected Run, got {other:?}"),
        }
    }

    #[test]
    fn worker_driven_transfer_completes() {
        let (client_stream, server_stream) = duplex();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let conn = PdServerConn::accept(server_stream, &geom()).unwrap();
            let mut worker = FakeWorker {
                units: vec![unit(0), unit(1), unit(2)],
                anchor: Some(Anchor {
                    logits: vec![0.25, 0.75],
                    hidden: vec![1.5],
                }),
                fail_after: None,
            };
            serve(&conn, &mut worker);
            let _ = tx.send(conn);
        });
        let client = PdClient::connect(client_stream, &geom(), 1).unwrap();
        assert!(client.submit(9, &[3, 4, 5, 6]));
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Ready {
                req,
                units,
                anchor,
                n_tokens,
            } => {
                assert_eq!(req, 9);
                assert_eq!(units, vec![unit(0), unit(1), unit(2)]);
                assert_eq!(anchor.logits, vec![0.25, 0.75]);
                assert_eq!(anchor.hidden, vec![1.5]);
                assert_eq!(n_tokens, 6);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn worker_failure_aborts_and_falls_back() {
        let (client_stream, server_stream) = duplex();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let conn = PdServerConn::accept(server_stream, &geom()).unwrap();
            let mut worker = FakeWorker {
                units: vec![unit(0), unit(1)],
                anchor: None,
                fail_after: Some(1), // dies after one unit
            };
            serve(&conn, &mut worker);
            let _ = tx.send(conn);
        });
        let client = PdClient::connect(client_stream, &geom(), 1).unwrap();
        assert!(client.submit(3, &[1, 2]));
        match client.recv_timeout(Duration::from_secs(5)).unwrap() {
            DecodeAction::Fallback { req, reason } => {
                assert_eq!(req, 3);
                assert!(reason.contains("aborted"), "reason: {reason}");
            }
            other => panic!("expected Fallback, got {other:?}"),
        }
        let _ = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
