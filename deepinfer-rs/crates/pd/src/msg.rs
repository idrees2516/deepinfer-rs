//! The P/D protocol messages.
//!
//! Life of a remote prefill (the happy path):
//!
//! ```text
//! decode side                         prefill side
//! ------------                        -------------
//! Submit{req, tokens}        ->
//!                            <-      Accepted{req}
//!                            <-      Unit{req, 0, ..}   (streamed blocks)
//!                            <-      Unit{req, 1, ..}
//!                            <-      Anchor{req, logits, hidden}
//!                            <-      Commit{req, n_tokens}
//! (import units; sample the first
//!  token from the anchor logits)
//! ```
//!
//! Failure shapes: `Rejected` (the prefill side is at capacity — the
//! decode side falls back to a local prefill), `Abort` from either
//! side mid-transfer (worker failure / client disconnect), and link
//! death (every pending remote prefill falls back locally — graceful
//! degradation is a hard requirement, not a nice-to-have). `Ping` /
//! `Pong` keep NAT-free idle links honest; `Bye` shuts one down
//! orderly.

use deepinfer_core::{ensure, Error, Result};

use crate::codec::{Dec, Enc};
use crate::geometry::{EngineGeometry, PROTOCOL_VERSION};
use crate::unit::KvUnit;

/// Cap on prompt-token vectors (matches the server's prompt guard).
const MAX_TOKENS: usize = 4 << 20;
/// Cap on anchor vectors (vocab-sized logits).
const MAX_LOGITS: usize = 4 << 20;
/// Cap on reason strings.
const MAX_REASON: usize = 4096;

/// The last-position forward result shipped with a completed remote
/// prefill: the decode side samples its first token from `logits`
/// (with its own sampler and grammar — sampling policy stays at the
/// decode side, exactly as in the monolithic engine) and seeds
/// speculative drafting from `hidden`.
#[derive(Debug, Clone, PartialEq)]
pub struct Anchor {
    /// Next-position logits `[vocab]`.
    pub logits: Vec<f32>,
    /// Residual hidden state `[hidden]` (the MTP draft input).
    pub hidden: Vec<f32>,
}

/// One protocol message.
#[derive(Debug, Clone, PartialEq)]
pub enum Msg {
    /// Link setup: protocol version + the sender's engine geometry.
    Hello {
        /// Sender's maximum concurrent remote prefills.
        max_inflight: u32,
        /// The sender's engine geometry (decode side sends its own so
        /// the prefill side can refuse a mismatched pair).
        geometry: EngineGeometry,
    },
    /// Geometry and version accepted.
    Welcome,
    /// Version/geometry mismatch (terminal; the link then closes).
    Refused(String),
    /// A remote prefill request (decode -> prefill).
    Submit {
        /// Request id (assigned by the decode side).
        req: u64,
        /// Prompt token ids.
        tokens: Vec<u32>,
    },
    /// The prefill side took the request.
    Accepted {
        /// Request id.
        req: u64,
    },
    /// The prefill side refuses the request (capacity): the decode
    /// side falls back to a local prefill.
    Rejected {
        /// Request id.
        req: u64,
        /// Refusal reason (diagnostics).
        reason: String,
    },
    /// One KV unit of request `req`, at block index `index` (streamed
    /// in order; a snapshot transfer carries a single unit at 0).
    Unit {
        /// Request id.
        req: u64,
        /// Block index (ordering key).
        index: u32,
        /// The payload.
        unit: KvUnit,
    },
    /// The final forward result of the prefill.
    AnchorMsg {
        /// Request id.
        req: u64,
        /// The anchor.
        anchor: Anchor,
    },
    /// The remote prefill completed; `n_tokens` prompt tokens were
    /// covered (all units were already sent).
    Commit {
        /// Request id.
        req: u64,
        /// Prompt tokens covered.
        n_tokens: usize,
    },
    /// Abort a request mid-flight (either side).
    Abort {
        /// Request id.
        req: u64,
        /// Why (diagnostics; surfaces in fallback metrics).
        reason: String,
    },
    /// Liveness probe.
    Ping,
    /// Liveness reply.
    Pong,
    /// Orderly shutdown.
    Bye,
}

impl Msg {
    /// Encodes the message into a frame payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::new();
        match self {
            Msg::Hello {
                max_inflight,
                geometry,
            } => {
                e.u8(1);
                e.u32(PROTOCOL_VERSION);
                e.u32(*max_inflight);
                e.bytes(&geometry.encode());
            }
            Msg::Welcome => e.u8(2),
            Msg::Refused(r) => {
                e.u8(3);
                e.bytes(r.as_bytes());
            }
            Msg::Submit { req, tokens } => {
                e.u8(4);
                e.u64(*req);
                e.u32s(tokens);
            }
            Msg::Accepted { req } => {
                e.u8(5);
                e.u64(*req);
            }
            Msg::Rejected { req, reason } => {
                e.u8(6);
                e.u64(*req);
                e.bytes(reason.as_bytes());
            }
            Msg::Unit { req, index, unit } => {
                e.u8(7);
                e.u64(*req);
                e.u32(*index);
                e.bytes(&unit.encode());
            }
            Msg::AnchorMsg { req, anchor } => {
                e.u8(8);
                e.u64(*req);
                e.f32s(&anchor.logits);
                e.f32s(&anchor.hidden);
            }
            Msg::Commit { req, n_tokens } => {
                e.u8(9);
                e.u64(*req);
                e.usize(*n_tokens);
            }
            Msg::Abort { req, reason } => {
                e.u8(10);
                e.u64(*req);
                e.bytes(reason.as_bytes());
            }
            Msg::Ping => e.u8(11),
            Msg::Pong => e.u8(12),
            Msg::Bye => e.u8(13),
        }
        e.into_vec()
    }

    /// Decodes a message from a frame payload, validating against the
    /// negotiated geometry (for unit payloads).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on malformed input;
    /// [`deepinfer_core::Error::CapacityExceeded`] past the caps.
    pub fn decode(buf: &[u8], geom: &EngineGeometry) -> Result<Msg> {
        let mut d = Dec::new(buf);
        let msg = match d.u8()? {
            1 => {
                let version = d.u32()?;
                ensure!(
                    version == PROTOCOL_VERSION,
                    InvalidArgument,
                    "protocol version {version} != {PROTOCOL_VERSION}"
                );
                let max_inflight = d.u32()?;
                let raw = d.bytes(1 << 16, "geometry")?;
                Msg::Hello {
                    max_inflight,
                    geometry: EngineGeometry::decode(&raw)?,
                }
            }
            2 => Msg::Welcome,
            3 => Msg::Refused(reason_string(&mut d)?),
            4 => {
                let req = d.u64()?;
                Msg::Submit {
                    req,
                    tokens: d.u32s(MAX_TOKENS, "tokens")?,
                }
            }
            5 => Msg::Accepted { req: d.u64()? },
            6 => {
                let req = d.u64()?;
                Msg::Rejected {
                    req,
                    reason: reason_string(&mut d)?,
                }
            }
            7 => {
                let req = d.u64()?;
                let index = d.u32()?;
                let raw = d.bytes(1usize << 31, "unit")?;
                Msg::Unit {
                    req,
                    index,
                    unit: KvUnit::decode(&raw, geom)?,
                }
            }
            8 => {
                let req = d.u64()?;
                let logits = d.f32s(MAX_LOGITS, "logits")?;
                let hidden = d.f32s(MAX_LOGITS, "hidden")?;
                Msg::AnchorMsg {
                    req,
                    anchor: Anchor { logits, hidden },
                }
            }
            9 => {
                let req = d.u64()?;
                let n_tokens = d.usize()?;
                ensure!(n_tokens <= MAX_TOKENS, OutOfRange, "commit length");
                Msg::Commit { req, n_tokens }
            }
            10 => {
                let req = d.u64()?;
                Msg::Abort {
                    req,
                    reason: reason_string(&mut d)?,
                }
            }
            11 => Msg::Ping,
            12 => Msg::Pong,
            13 => Msg::Bye,
            tag => return Err(Error::invalid(format!("unknown message tag {tag}"))),
        };
        d.finish()?;
        Ok(msg)
    }
}

/// Decodes a capped, UTF-8 reason string.
fn reason_string(d: &mut Dec<'_>) -> Result<String> {
    let raw = d.bytes(MAX_REASON, "reason")?;
    String::from_utf8(raw).map_err(|_| Error::invalid("reason is not UTF-8"))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn control_messages_roundtrip() {
        let g = geom();
        let msgs = vec![
            Msg::Hello {
                max_inflight: 4,
                geometry: g.clone(),
            },
            Msg::Welcome,
            Msg::Refused("version mismatch".into()),
            Msg::Submit {
                req: 7,
                tokens: vec![1, 2, 3],
            },
            Msg::Accepted { req: 7 },
            Msg::Rejected {
                req: 7,
                reason: "at capacity".into(),
            },
            Msg::AnchorMsg {
                req: 7,
                anchor: Anchor {
                    logits: vec![1.0, 2.5],
                    hidden: vec![-1.0],
                },
            },
            Msg::Commit {
                req: 7,
                n_tokens: 3,
            },
            Msg::Abort {
                req: 7,
                reason: "worker OOM".into(),
            },
            Msg::Ping,
            Msg::Pong,
            Msg::Bye,
        ];
        for m in msgs {
            assert_eq!(Msg::decode(&m.encode(), &g).unwrap(), m);
        }
    }

    #[test]
    fn unit_message_roundtrip() {
        let g = geom();
        let m = Msg::Unit {
            req: 9,
            index: 2,
            unit: KvUnit::Snapshot {
                len: 4,
                bytes: vec![1, 2, 3, 4],
            },
        };
        assert_eq!(Msg::decode(&m.encode(), &g).unwrap(), m);
    }

    #[test]
    fn hostile_payloads_fail_closed() {
        let g = geom();
        // Unknown tag.
        assert!(Msg::decode(&[99], &g).is_err());
        // Truncated everywhere.
        for cut in 1..8 {
            let raw = Msg::Submit {
                req: 1,
                tokens: vec![5; 32],
            }
            .encode();
            if cut < raw.len() {
                assert!(Msg::decode(&raw[..cut], &g).is_err());
            }
        }
        // Wrong protocol version refused.
        let mut raw = Msg::Hello {
            max_inflight: 1,
            geometry: g.clone(),
        }
        .encode();
        raw[1] = 9;
        assert!(Msg::decode(&raw, &g).is_err());
        // Oversized token vector refused.
        let mut e = Enc::new();
        e.u8(4);
        e.u64(1);
        e.usize(MAX_TOKENS + 1);
        assert!(Msg::decode(&e.into_vec(), &g).is_err());
        // Non-UTF8 reason refused.
        let mut e = Enc::new();
        e.u8(3);
        e.bytes(&[0xff, 0xfe]);
        assert!(Msg::decode(&e.into_vec(), &g).is_err());
    }
}
