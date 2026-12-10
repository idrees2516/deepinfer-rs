//! The LookAtMyQuant packed-format implementation.
//!
//! * [`st`] — the safetensors reader (zero-dependency).
//! * [`fmt`] — the trellis / Lloyd-Max / NVFP4 codecs, the fast
//!   Walsh-Hadamard transforms and the sign arrays, bit-exact against
//!   the reference NumPy (the oracle fixtures in `tests/`).
//! * [`linear`] — one packed weight matrix with its incoherence
//!   rotations and stage-4 corrections.
//! * [`store`] — the tensor registry served through virtual regions,
//!   the bucketed embedding / output head, and the cold-expert slabs.

pub mod exec;
pub mod fmt;
pub mod loader;
pub mod linear;
pub mod moe;
pub mod ple_table;
pub mod st;
pub mod store;
