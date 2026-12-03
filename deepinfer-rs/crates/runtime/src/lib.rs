//! # deepinfer-runtime
//!
//! The integration crate of **DeepInfer-rs**: the DeepSeek-V4.1-Flash
//! model (YOCO self/cross decoder split, MLA + DSA sparse attention,
//! DeepSeekMoE experts, optional MTP/DSpark speculative decoding),
//! checkpoint loading, structured-output-constrained generation, and the
//! offline-inference example mirroring upstream
//! `examples/offline_inference.py`.
//!
//! Layering: [`generate`] is a deliberately simple, deterministic
//! sequential loop (batch-invariant by construction on the CPU path);
//! the `deepinfer-scheduler` crate provides the continuous-batching
//! engine for service deployments on top of [`DeepSeekModel`].
//!
//! See `SPEC.md` for the workspace-wide contracts and the per-crate
//! ground-truth references (FlashMLA README, DeepInfer README, DSA /
//! DeepGEMM / DeepEP / EPLB repositories).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod block_alloc;
pub mod config;
pub mod copy_stream;
pub mod device_model;
pub mod generate;
pub mod gpu_span;
pub mod hc;
pub mod loader;
pub mod model;
pub mod pd_wire;
pub mod prefix_cache;
pub mod roofline;
pub mod serve;
pub mod weights;

pub use config::ModelConfig;
pub use device_model::{DeviceModel, Precision, DEVICE_MAX_PREFILL_TOKENS, MOE_CHUNK_TOKENS};
pub use generate::{generate, GenerateOutput, GenerateRequest};
pub use model::{DeepSeekModel, ForwardOut, PrefixState};
/// The paged-pool block transfer unit (P/D + L2 tier): public alias of the
/// internally-generated blob type.
pub use prefix_cache::L2Blob as PrefixBlock;
pub use prefix_cache::PrefixCacheStats;
pub use serve::{SampledOut, SampledStep};
