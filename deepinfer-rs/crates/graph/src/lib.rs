//! # deepinfer-graph — the compute-graph optimizer for DeepInfer-rs
//!
//! Three pieces, one contract: **the same mathematics, executed in a better order** — every pass preserves the per-output accumulation order, so an optimized graph is bit-identical to the naive one (pinned by tests, in the same spirit as the rest of the workspace).
//!
//! 1. **The op graph** ([`Op`], [`Graph`]): a transformer layer program
//!    as a typed node list — the shape the model forwards lower into.
//!    Ops reference virtual buffers ([`Buf`]); edges are implicit in the
//!    read/write sets.
//! 2. **The peephole passes** ([`optimize`]): dead-op elimination
//!    (ops whose outputs nothing live reads), elementwise fusion
//!    (adjacent `Add`/`RmsNorm` and `Add`/`Add` chains collapse into one
//!    pass over memory), and constant folding of the static geometry
//!    ops (positions, masks). Pure functions on the graph, idempotent,
//!    order-stable.
//! 3. **The buffer planner** ([`plan_buffers`]) plus the CUDA/HIP graph
//!    **bucket planner** ([`bucket`]): liveness analysis assigns every
//!    virtual buffer to one of a minimal set of scratch slots — buffers
//!    whose live ranges are disjoint share a slot, so the executed
//!    schedule allocates once and reuses; the bucket planner maps a
//!    request shape to the padded capture bucket (SGLang-style
//!    "breakable" prefill graphs) so a handful of captured graphs
//!    covers all input lengths.

#![forbid(unsafe_code)]

pub mod bucket;
pub mod graph;
pub mod plan;

pub use bucket::{bucket_for, plan_prefill, BUCKETS};
pub use graph::{optimize, Buf, Graph, Op};
pub use plan::{plan_buffers, Plan};
