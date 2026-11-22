//! The two P/D session state machines.
//!
//! Both sides track their in-flight requests and translate an
//! inbound [`Msg`] stream into ordered, validated actions for the
//! engine layer. Every protocol violation (duplicate units, units
//! before `Accepted`, an anchor before the units, a commit for an
//! unknown request, ...) is a hard error: the caller kills the link
//! and every pending remote prefill falls back to a local one — a
//! wrong transfer can never be *partially* trusted.

use std::collections::HashMap;

use deepinfer_core::{ensure, Error, Result};

use crate::msg::{Anchor, Msg};

/// Cap on units buffered per request (a 3M-token context at 64 tokens
/// per block is ~48k blocks; anything beyond is hostile).
const MAX_UNITS_PER_REQ: usize = 1 << 20;

/// What the decode side should do with a request, produced by
/// [`DecodeSide::on_msg`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecodeAction {
    /// A remote prefill completed: import the units (in block order)
    /// into the sequence, then continue from the anchor — sample the
    /// first token from `anchor.logits` with the local sampler and
    /// grammar, exactly as a local `prompt_complete` would.
    Ready {
        /// Request id.
        req: u64,
        /// The KV units, block order.
        units: Vec<crate::unit::KvUnit>,
        /// The final forward result.
        anchor: Anchor,
        /// Prompt tokens covered by the transfer.
        n_tokens: usize,
    },
    /// The remote path is unavailable for this request: run a local
    /// prefill instead (rejected, aborted, or the link died).
    Fallback {
        /// Request id.
        req: u64,
        /// Why (diagnostics + metrics labels).
        reason: String,
    },
}

/// One in-flight remote prefill on the decode side.
struct PendingRemote {
    /// Units received so far, indexed by block (dense once complete).
    units: Vec<Option<crate::unit::KvUnit>>,
    /// Units actually received (density check for the commit).
    received: usize,
    /// The anchor, once it arrives (after all units).
    anchor: Option<Anchor>,
}

impl PendingRemote {
    fn new() -> PendingRemote {
        PendingRemote {
            units: Vec::new(),
            received: 0,
            anchor: None,
        }
    }

    fn place(&mut self, index: u32, unit: crate::unit::KvUnit) -> Result<()> {
        let i = index as usize;
        ensure!(
            i < MAX_UNITS_PER_REQ,
            CapacityExceeded,
            "remote prefill unit index {i} out of range"
        );
        if i >= self.units.len() {
            self.units.resize(i + 1, None);
        }
        ensure!(
            self.units[i].is_none(),
            InvalidArgument,
            "duplicate unit index {i}"
        );
        self.units[i] = Some(unit);
        self.received += 1;
        Ok(())
    }

    fn take_dense(&mut self) -> Result<Vec<crate::unit::KvUnit>> {
        ensure!(
            self.received == self.units.len(),
            InvalidArgument,
            "commit with {} of {} units",
            self.received,
            self.units.len()
        );
        Ok(self.units.drain(..).map(|u| u.expect("dense")).collect())
    }
}

/// The decode-side session: tracks the remote prefills this engine
/// has submitted and emits [`DecodeAction`]s.
pub struct DecodeSide {
    pending: HashMap<u64, PendingRemote>,
}

impl Default for DecodeSide {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeSide {
    /// An empty session.
    pub fn new() -> DecodeSide {
        DecodeSide {
            pending: HashMap::new(),
        }
    }

    /// Registers a freshly submitted request (must precede any of its
    /// messages).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a duplicate id.
    pub fn submitted(&mut self, req: u64) -> Result<()> {
        ensure!(
            !self.pending.contains_key(&req),
            InvalidArgument,
            "duplicate submit for request {req}"
        );
        self.pending.insert(req, PendingRemote::new());
        Ok(())
    }

    /// In-flight request count.
    pub fn inflight(&self) -> usize {
        self.pending.len()
    }

    /// Drops a submitted request without waiting for the peer's
    /// reply (local cancel: the abort was already sent by the caller;
    /// any late units for it are then a protocol violation, caught on
    /// arrival).
    pub fn cancelled(&mut self, req: u64) {
        self.pending.remove(&req);
    }

    /// Folds one inbound message into actions.
    ///
    /// `Bye` and unexpected messages produce fallbacks for **all**
    /// pending requests (the caller then drops the link).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on any protocol
    /// violation (the caller must treat the link as dead).
    pub fn on_msg(&mut self, msg: &Msg) -> Result<Vec<DecodeAction>> {
        match msg {
            Msg::Accepted { .. } | Msg::Welcome | Msg::Pong => Ok(Vec::new()),
            Msg::Ping => Ok(Vec::new()), // the link layer answers pings
            Msg::Rejected { req, reason } => {
                self.pending
                    .remove(req)
                    .ok_or_else(|| Error::invalid(format!("reject for unknown request {req}")))?;
                Ok(vec![DecodeAction::Fallback {
                    req: *req,
                    reason: format!("prefill side rejected: {reason}"),
                }])
            }
            Msg::Unit { req, index, unit } => {
                let p = self
                    .pending
                    .get_mut(req)
                    .ok_or_else(|| Error::invalid(format!("unit for unknown request {req}")))?;
                p.place(*index, unit.clone())?;
                Ok(Vec::new())
            }
            Msg::AnchorMsg { req, anchor } => {
                // Units stream first, the anchor closes them, the
                // commit seals the transfer (the worker's emit order).
                let p = self
                    .pending
                    .get_mut(req)
                    .ok_or_else(|| Error::invalid(format!("anchor for unknown request {req}")))?;
                ensure!(
                    p.received > 0,
                    InvalidArgument,
                    "anchor before any unit for request {req}"
                );
                ensure!(
                    p.anchor.is_none(),
                    InvalidArgument,
                    "duplicate anchor for request {req}"
                );
                p.anchor = Some(anchor.clone());
                Ok(Vec::new())
            }
            Msg::Commit { req, n_tokens: _ } => {
                let Some(mut p) = self.pending.remove(req) else {
                    return Err(Error::invalid(format!("commit for unknown request {req}")));
                };
                let anchor = p
                    .anchor
                    .take()
                    .ok_or_else(|| Error::invalid("commit without an anchor"))?;
                let units = p.take_dense()?;
                let n_tokens: usize = units
                    .iter()
                    .map(|u| match u {
                        crate::unit::KvUnit::PagedBlock { block, .. } => block.len(),
                        crate::unit::KvUnit::Snapshot { len, .. } => *len,
                    })
                    .sum();
                Ok(vec![DecodeAction::Ready {
                    req: *req,
                    units,
                    anchor,
                    n_tokens,
                }])
            }
            Msg::Abort { req, reason } => {
                self.pending
                    .remove(req)
                    .ok_or_else(|| Error::invalid(format!("abort for unknown request {req}")))?;
                Ok(vec![DecodeAction::Fallback {
                    req: *req,
                    reason: format!("prefill side aborted: {reason}"),
                }])
            }
            Msg::Bye => {
                let actions = self
                    .pending
                    .drain()
                    .map(|(req, _)| DecodeAction::Fallback {
                        req,
                        reason: "prefill side shut down".into(),
                    })
                    .collect();
                Ok(actions)
            }
            Msg::Hello { .. } | Msg::Refused(_) | Msg::Submit { .. } => Err(Error::invalid(
                "decode side received a prefill-side message",
            )),
        }
    }

    /// Drops every pending request into fallbacks (link death). Also
    /// used on handshake failure.
    pub fn fall_back_all(&mut self, reason: &str) -> Vec<DecodeAction> {
        self.pending
            .drain()
            .map(|(req, _)| DecodeAction::Fallback {
                req,
                reason: reason.to_string(),
            })
            .collect()
    }
}

/// What the prefill side should do, produced by [`PrefillSide::on_msg`].
#[derive(Debug, Clone, PartialEq)]
pub enum PrefillAction {
    /// A request was accepted: run the prefill worker on it and ship
    /// the units + anchor + commit through the link.
    Run {
        /// Request id.
        req: u64,
        /// Prompt token ids.
        tokens: Vec<u32>,
    },
    /// A request was cancelled by the decode side (abort any worker
    /// work and free the slot).
    Cancel {
        /// Request id.
        req: u64,
    },
    /// A request could not be admitted (the session is at its
    /// concurrency cap): the caller sends `Msg::Rejected` so the
    /// decode side falls back to a local prefill.
    Reject {
        /// Request id.
        req: u64,
    },
}

/// The prefill-side session: admission control plus request bookkeeping.
pub struct PrefillSide {
    max_inflight: usize,
    running: HashMap<u64, ()>,
}

impl PrefillSide {
    /// A session admitting at most `max_inflight` concurrent remote
    /// prefills.
    pub fn new(max_inflight: usize) -> PrefillSide {
        PrefillSide {
            max_inflight,
            running: HashMap::new(),
        }
    }

    /// Whether another request may be admitted.
    pub fn has_capacity(&self) -> bool {
        self.running.len() < self.max_inflight
    }

    /// In-flight request count.
    pub fn inflight(&self) -> usize {
        self.running.len()
    }

    /// Folds one inbound message into actions. `Submit` beyond the
    /// admission cap is answered with a rejection action for the
    /// caller to send.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on any protocol
    /// violation (the caller must treat the link as dead).
    pub fn on_msg(&mut self, msg: &Msg) -> Result<Vec<PrefillAction>> {
        match msg {
            Msg::Submit { req, tokens } => {
                ensure!(
                    !tokens.is_empty(),
                    InvalidArgument,
                    "empty submit for request {req}"
                );
                ensure!(
                    !self.running.contains_key(req),
                    InvalidArgument,
                    "duplicate submit for request {req}"
                );
                if !self.has_capacity() {
                    return Ok(vec![PrefillAction::Reject { req: *req }]);
                }
                self.running.insert(*req, ());
                Ok(vec![PrefillAction::Run {
                    req: *req,
                    tokens: tokens.clone(),
                }])
            }
            Msg::Abort { req, .. } => {
                if self.running.remove(req).is_none() {
                    return Err(Error::invalid(format!("abort for unknown request {req}")));
                }
                Ok(vec![PrefillAction::Cancel { req: *req }])
            }
            Msg::Ping | Msg::Pong | Msg::Bye | Msg::Accepted { .. } => Ok(Vec::new()),
            Msg::Hello { .. }
            | Msg::Welcome
            | Msg::Refused(_)
            | Msg::Unit { .. }
            | Msg::AnchorMsg { .. }
            | Msg::Commit { .. }
            | Msg::Rejected { .. } => Err(Error::invalid(
                "prefill side received a decode-side message",
            )),
        }
    }

    /// Marks a request finished (its commit/abort was sent) — frees
    /// the admission slot.
    pub fn finished(&mut self, req: u64) {
        self.running.remove(&req);
    }

    /// Whether a request is currently admitted.
    pub fn is_running(&self, req: u64) -> bool {
        self.running.contains_key(&req)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit::KvUnit;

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

    #[test]
    fn happy_path_assembles_in_order() {
        let mut d = DecodeSide::new();
        d.submitted(1).unwrap();
        assert!(d.on_msg(&Msg::Accepted { req: 1 }).unwrap().is_empty());
        assert!(d
            .on_msg(&Msg::Unit {
                req: 1,
                index: 1,
                unit: unit(1)
            })
            .unwrap()
            .is_empty());
        assert!(d
            .on_msg(&Msg::Unit {
                req: 1,
                index: 0,
                unit: unit(0)
            })
            .unwrap()
            .is_empty());
        assert!(d
            .on_msg(&Msg::AnchorMsg {
                req: 1,
                anchor: anchor()
            })
            .unwrap()
            .is_empty());
        let acts = d
            .on_msg(&Msg::Commit {
                req: 1,
                n_tokens: 4,
            })
            .unwrap();
        assert_eq!(acts.len(), 1);
        match &acts[0] {
            DecodeAction::Ready {
                req,
                units,
                anchor: got_anchor,
                n_tokens,
            } => {
                assert_eq!(*req, 1);
                assert_eq!(units, &vec![unit(0), unit(1)]);
                assert_eq!(*got_anchor, anchor());
                assert_eq!(*n_tokens, 4);
            }
            other => panic!("expected Ready, got {other:?}"),
        }
        assert_eq!(d.inflight(), 0);
    }

    #[test]
    fn reject_abort_and_bye_fall_back() {
        let mut d = DecodeSide::new();
        d.submitted(1).unwrap();
        d.submitted(2).unwrap();
        let acts = d
            .on_msg(&Msg::Rejected {
                req: 1,
                reason: "full".into(),
            })
            .unwrap();
        assert_eq!(
            acts,
            vec![DecodeAction::Fallback {
                req: 1,
                reason: "prefill side rejected: full".into()
            }]
        );
        let acts = d
            .on_msg(&Msg::Abort {
                req: 2,
                reason: "boom".into(),
            })
            .unwrap();
        assert_eq!(
            acts,
            vec![DecodeAction::Fallback {
                req: 2,
                reason: "prefill side aborted: boom".into()
            }]
        );
        // Bye flushes everything still pending.
        d.submitted(3).unwrap();
        let acts = d.on_msg(&Msg::Bye).unwrap();
        assert_eq!(acts.len(), 1);
        assert!(matches!(acts[0], DecodeAction::Fallback { .. }));
        assert_eq!(d.inflight(), 0);
        assert!(d.fall_back_all("dead").is_empty());
    }

    #[test]
    fn protocol_violations_are_hard_errors() {
        // Unit for an unknown request.
        let mut d = DecodeSide::new();
        assert!(d
            .on_msg(&Msg::Unit {
                req: 9,
                index: 0,
                unit: unit(0)
            })
            .is_err());
        // Duplicate unit index.
        d.submitted(1).unwrap();
        d.on_msg(&Msg::Unit {
            req: 1,
            index: 0,
            unit: unit(0),
        })
        .unwrap();
        assert!(
            d.on_msg(&Msg::Unit {
                req: 1,
                index: 0,
                unit: unit(0),
            })
            .is_err(),
            "duplicate index refused"
        );
        // Anchor before units.
        let mut d = DecodeSide::new();
        d.submitted(1).unwrap();
        assert!(d
            .on_msg(&Msg::AnchorMsg {
                req: 1,
                anchor: anchor()
            })
            .is_err());
        // Commit without anchor.
        let mut d = DecodeSide::new();
        d.submitted(1).unwrap();
        d.on_msg(&Msg::Unit {
            req: 1,
            index: 0,
            unit: unit(0),
        })
        .unwrap();
        assert!(d
            .on_msg(&Msg::Commit {
                req: 1,
                n_tokens: 2
            })
            .is_err());
        // Decode-side message on the prefill side and vice versa.
        let mut p = PrefillSide::new(4);
        assert!(p.on_msg(&Msg::Welcome).is_err());
        assert!(d
            .on_msg(&Msg::Submit {
                req: 2,
                tokens: vec![1]
            })
            .is_err());
    }

    #[test]
    fn prefill_side_admission_control() {
        let mut p = PrefillSide::new(1);
        let acts = p
            .on_msg(&Msg::Submit {
                req: 1,
                tokens: vec![1, 2],
            })
            .unwrap();
        assert_eq!(
            acts,
            vec![PrefillAction::Run {
                req: 1,
                tokens: vec![1, 2]
            }]
        );
        assert!(!p.has_capacity());
        // Beyond capacity: a Reject action (the caller sends the
        // rejection; the decode side falls back locally).
        assert_eq!(
            p.on_msg(&Msg::Submit {
                req: 2,
                tokens: vec![3]
            })
            .unwrap(),
            vec![PrefillAction::Reject { req: 2 }]
        );
        // Duplicate submit refused.
        assert!(p
            .on_msg(&Msg::Submit {
                req: 1,
                tokens: vec![1]
            })
            .is_err());
        // Finish frees the slot; abort of an unknown request errors.
        p.finished(1);
        assert!(p.has_capacity());
        assert!(p
            .on_msg(&Msg::Abort {
                req: 9,
                reason: String::new()
            })
            .is_err());
        let acts = p
            .on_msg(&Msg::Submit {
                req: 2,
                tokens: vec![3],
            })
            .unwrap();
        assert_eq!(acts.len(), 1);
        let acts = p
            .on_msg(&Msg::Abort {
                req: 2,
                reason: "client gone".into(),
            })
            .unwrap();
        assert_eq!(acts, vec![PrefillAction::Cancel { req: 2 }]);
    }
}
