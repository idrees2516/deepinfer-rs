//! # deepinfer-qwen4
//!
//! Native execution of the `qwen4exp` architecture — the family of
//! Qwen3.8-Flash-Next / **Qwen4-35B-A3B** (and its fine-tunes), read out of
//! llama.cpp's `src/models/qwen4exp.cpp` + `conversion/qwen4exp.py` (the
//! reference implementation, cross-checked against the MiniMax MSA-v2 /
//! MFlashKV reports our `m4` crate pins) and run on our own CPU runtime
//! with an **MFlashKV-style out-of-core weight tier**: the model streams
//! from the GGUF on abundant storage (network/SSD/PolarFS) through a
//! bounded LRU block cache, so a 33 GB quantized 35B model runs inside a
//! few GB of RAM — the "big models on most abundant storages" goal.
//!
//! The architecture (all bit-level specs pinned by tests):
//!
//! * **Hyper-connections** (`hc` = 4 residual streams): every layer runs
//!   two dynamic mixers (before the token mixer, before the MoE) — a
//!   grouped RMSNorm readout, a low-rank gate head
//!   (`down 8192→260 → SiLU → up 260→8192`, sigmoid-gated per stream,
//!   mean-collapsed) plus a per-stream inject scalar; the combine adds
//!   the block output scaled by `2·sigmoid(inject)`. The **final mixer
//!   is the output norm** (`output_hc_norm`/`hc_head_down`/`hc_head_up`).
//! * **3:1 hybrid layers** (40 total): 30 `linear_attention`
//!   (Gated DeltaNet: 16 key heads × 128, 32 value heads × 128, causal
//!   conv 4, sigmoid output gate — the Qwen3.5 GDN with the one
//!   numerical difference llama.cpp names) and 10 `full_attention`
//!   (every 4th) running **QSA**: a lightning indexer (4 heads × 128,
//!   MQA shared key, budget 2048, compress ratio 4) that pools indexer
//!   keys per 4 cells, scores with rectified head sums and attends to
//!   the top 512 pools plus the 3-cell tail — dense GQA (16 q × 2 kv ×
//!   256, partial IMRoPE 64/256, per-head sigmoid output gate from the
//!   split `attn_q` projection).
//! * **PLE n-gram hash embeddings** on one early layer (the 20B-row
//!   `per_layer_token_embd` table, 16 rows gathered per token through
//!   the tier — exactly llama.cpp's `TENSOR_READ_LAZY` pattern), with
//!   the signed-sqrt sigmoid gate and the dilated (×3) depthwise conv.
//! * **MoE**: softmax over 256 experts, top-8 (descending, ties to the
//!   lower id), weights normalized by the clamped top-k sum, plus a
//!   shared expert gated by its own sigmoid scalar router.
//!
//! Storage tier ([`tier`]): GGUF tensors are block-quantized (K-quants,
//! Q8_0, IQ4_NL, … via `deepinfer-strata`'s reference dequantizers).
//! The tier caches **block-aligned pages** (~64 KiB) under a CLOCK /
//! second-chance policy (the decode sweep is cyclic; the reference bit
//! protects the dense working set), serves quantized GEMV
//! (dequant-in-loop, deterministic per-row accumulation, optionally
//! parallel over disjoint rows), row gathers for the embedding / engram
//! (an exact-length row cache — a 64 B engram row never pulls a 64 KiB
//! page), and whole-region f32 dequant for prefill GEMMs. A region can
//! be **pinned** (the lm head stays resident, like llama.cpp keeping it
//! in RAM). Routed MoE experts ride a dedicated **expert-slab cache**
//! with frequency admission above the pages. The MTP head ([`mtp`])
//! drives speculative decoding off the same tier.
//!
//! Determinism: every kernel accumulates in a fixed sequential order
//! per output element; parallelism splits only disjoint output rows, so
//! identical inputs give bit-identical outputs (the workspace contract).
//!
//! The GGUF contract (names, hparams, merged-tensor shapes, the split
//! `engram` shard and the optional `--ple` table swap) is validated in
//! [`config`] / [`tensors`] with llama.cpp's own error messages.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod engine;
pub mod gdn;
pub mod hc;
pub mod lamq;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod qsa;
pub mod requant;
pub mod rope;
pub mod tensors;
pub mod testutil;
pub mod tier;
pub mod tokenizer;

pub use config::Qwen4Config;
pub use engine::{GenerateOptions, Qwen4Engine};
pub use model::Qwen4Model;
pub use tensors::TensorMap;
pub use tier::WeightTier;
