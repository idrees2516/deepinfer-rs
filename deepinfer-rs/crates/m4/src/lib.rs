//! # deepinfer-m4
//!
//! The MiniMax-M4 serving lane (arXiv:2612.08765): **MSA2** (MiniMax Sparse Attention 2) and **MFlashKV** — the attention and storage co-design the paper credits for its long-context serving efficiency, ported as a deterministic CPU reference under the house contract (`#![forbid(unsafe_code)]`, bit-exact goldens, Philox-deterministic weights).
//!
//! ## MSA2 (§2.1, Eq. 1–6)
//!
//! * **Shared-KV MQA with rotary-free values** ([`attn`]) — `H_q =
//!   128` query heads share ONE key-value head; every token caches a
//!   single `c_j ∈ R^{d_h=256}` vector per layer, RoPE rotating the
//!   first `d_R = 64` dims; the value is the rotary-FREE tail of the
//!   SAME tensor (`v_j = c_j^N ∈ R^{192}`), so `K` and `V` share one
//!   underlying tensor (§3.1) and no inverse rotation is ever needed.
//! * **Fine-grained block-sparse attention** (Eq. 2) — `B_k = 16`-token
//!   blocks, `k = 128` selected blocks shared across all query heads
//!   (the 2,048-token attention budget at 8× finer granularity than
//!   MSA), exact softmax over `S_i = { j ≤ p_i : j ∈ ∪_{b∈A_i} B_b }`.
//! * **Compressed multi-head indexer** ([`indexer`]) — `H_I = 16`
//!   index query heads over a single `d_I = 128` index key head, with
//!   4× key-sequence compression: each window of `W = 4` consecutive
//!   index keys *within a document* is pooled into one representative
//!   key by a softmax over the learned query `q̂` (Eq. 4) — four
//!   compressed keys per 16-token block; each block's score is the
//!   max scaled dot product over heads and windows (Eq. 5).
//! * **FP16 packed-u32 TopK** ([`select`]) — each score's
//!   order-preserving 16-bit encoding packs with its 16-bit block ID
//!   into a single 32-bit key (`(!score_u16 << 16) | block`), so the
//!   top-k is the k smallest native `u32` comparisons with
//!   deterministic ID tie-breaks (§3.1); the first block of the
//!   sequence (the sink) and the query's local blocks are always in
//!   `A_i`.
//! * **Indexer lookahead** ([`lookahead`]) — the block selection of
//!   layer `n` is computed at layer `n − m` (`m = 2`) from the
//!   pre-MoE residual `x'_{n−m}` under layer `n`'s attention-input
//!   norm (Eq. 6), moving index scoring and KV transfers off the
//!   decoding critical path.
//! * **Speculative online softmax** ([`attn`]) — because TopK emits
//!   blocks in descending indexer-score order, the running softmax
//!   reference `m` is frozen after the first visited block and later
//!   blocks accumulate in a single pass, falling back to the full
//!   online-softmax update only when a logit violates the assumption
//!   (§3.3.1; the paper measures ~10% kernel speedup — this port
//!   measures the fallback rate in [`SpeculativeStats`]).
//!
//! ## The Index-Branch training lane ([`kl`])
//!
//! The MSA2 paper's training objective, ported exactly: the group-averaged Main-Branch teacher distills into the multi-head indexer through a KL whose per-head normalizers are REGULARIZED to a shared LSE (so the exp-free Max-Max block selection the serving lane uses stays aligned with training), evaluated at the token level (Eq. 9–12) or the window level over the compressed index keys (Eq. 18 — the local block excluded), with the Softmax-Pool backward into the member keys and the probe `q̂`, the calibration-mean initializer `q̂ = 𝔼[q^I]`, and the full projection backward (RoPE-conjugate → RMSNorm backward → weight outer products). The analytic gradient `∂L/∂s = (p̃ − p)/H_I` is verified against finite differences; the shared-LSE form is verified against the two-term `L_distill + L_head` form.
//!
//! ## MFlashKV (§3.3.2 + the companion paper)
//!
//! Long-context KV lives on the SSD tier as **4 KiB pages** — one 16-token block of the 8-bit shared KV (`16 × 256 = 4096` B) per page — while HBM holds the active session's **slot cache** with pinned sink/local blocks, reserved reads, and LRU historical blocks. The planner dedupes selections across query positions, resolves hits, and reserves+submits the missing page reads; the submission kernel returns immediately, virtual time advances with model computation, and the completion kernel validates before the consuming attention (Figure 11). See [`mflashkv`].
//!
//! The companion-paper mechanisms on top of that skeleton:
//!
//! * **HBM-resident layers** — the first `hbm_layers` layers (M4: 2) keep their KV in a resident store outside the LRU pool and never SSD-page (MFlashKV §5.2: layers with no lookahead source "index from their own inputs and keep their KV in HBM").
//! * **The async write-back lane** ([`iobatch`]'s write links) — decode commits completed blocks by staging the page and submitting on the layer's low-priority write link: bounded outstanding (the write link's wave capacity), FUA completion (the page becomes visible in the tier only at the completion), write-pinned slots until then ("blocks awaiting writeback leave the LRU chain until released"), and a step-boundary drain whose waits never charge the read fetch window (§7.2).
//! * **History generations** — a pause bumps the pool's generation and every slot invalidates in O(1), aging out at the cold end; probes reclaim stale entries on sight (§6.2).
//! * **Best-effort tail warm-up** — the per-layer ledger records the last prompt token that selected each block (the atomicMax), and the prefill→decode handoff installs the tail-selected warm set (capped at the per-layer quota) at the hot end of the LRU (§6.3).
//! * **The request lifecycle** (§4.1) — append prefill (a later turn continues the retained history; the planner loads the missing historical pages), pause (backing writes complete → the HBM state is reclaimed; the KV and the serialized compressed index live on the SSD tier), and resume on any node (the index pages reload bit-exactly, the history pages through the read lane).
//!
//! ## Storage accounting (§3.1/§3.3.2; MFlashKV §5.3)
//!
//! The deployed per-token per-layer footprint is `256 + 18 = 274` B: the shared 8-bit KV vector plus the **FP4 block-scaled pooled index** (72 B per pooled key — 64 packed E2M1 nibbles + 8 E4M3 scale bytes — one pooled key per `W = 4` tokens; 288 B per 16-token block, the 14.2× reduction). One 4 KiB page per block, 65,536 block candidates at the 1M-token context — [`config::Msa2Config`] exposes the accounting and [`config::Msa2Config::m4_default`] pins the paper's operating point. The 8-bit index form (`256 + 32 = 288` B/token/layer) stays exposed as the pre-FP4 reference point.
//!
//! ## The serving seam ([`serve`])
//!
//! [`serve::Msa2Serving`] ties the pieces into the per-token decode loop with the Figure-11 timeline: commit the token's shared-KV row through the async write-back lane (the hot tail stays in HBM), consume the selection planned `m` layers ago (or the own-input selection for the first `m` layers), attend through the paged [`attn::KvBlockSource`] view with the speculative kernel, observe `x'_l`, and plan layer `l+m`'s selection + prefetch right then. The seam runs the deployed FP4 index numerics end to end ([`indexer::IndexKeyState::new_fp4`]), serves multi-turn agents (`prefill_append` — bit-identical to a cold prefill of the concatenated tokens), and pauses/resumes sessions on the SSD tier.
//!
//! ## Determinism contract
//!
//! Every stage is a deterministic function of its inputs with a pinned arithmetic order: the compressed indexer's pooled keys, the packed-u32 TopK (a total order over candidates), the reference softmax (position-ascending two-pass) and the speculative kernel (fixed descending traversal) are all bit-deterministic, and the incremental states (`IndexKeyState`, `SharedKvCache`) are bit-identical to cold rebuilds at every prefix with exact truncate-then-reappend rollback. The speculative kernel and the E4M3-refetched page path trade ULP-level differences for speed / capacity — both are deterministic given the same call sequence, and both are bounded against the canonical reference by tolerance-checked goldens.
//!
//! ## Modeling choices
//!
//! * RoPE pairing is rotate-half (`neox`; the paper does not pin the
//!   pairing) with base 10000, via [`deepinfer_core::rope::Rope`].
//! * Per-head RMSNorm (eps 1e-6, no gain) models Eq. 3's `Norm` and
//!   Eq. 2's "per-head normalization"; the per-layer attention-input
//!   norm gains (`attn_norm_w`, near-identity at init) model Eq. 6's
//!   `RMSNorm_n` (the QK-Norm parameters the training strategy
//!   weight-decays).
//! * MSA2 is full MQA: `kv_heads == 1` is enforced (the paper's
//!   shared-KV design, `G = H_q/H_kv = 128`).
//! * A compression window's block is the block of its first member
//!   key (exact for the paper's aligned `W = 4 | B_k = 16` layout).
//! * The MoE blocks are out of scope of the attention lane:
//!   [`serve::Msa2Serving`] models the residual stream without them
//!   (`x'_l = x_{l+1}`), so lookahead scheduling, page accounting
//!   and prefetch overlap are exercised on the attention path alone.
//! * The E4M3 page form is the deployed 8-bit KV; refetched blocks
//!   carry its (deterministic) round trip. The FP4 block-scaled
//!   pooled index is the deployed index form (M4 report §2.4.2);
//!   the f32 pooled lane remains the bit-exact reference.
//! * The pause snapshots the HBM-resident layers' KV to pages (the
//!   resume form) — the modeling choice reconciling §5.2's
//!   non-paged layers with §4.1's reclaim-on-pause ("resume on any
//!   node" needs the resident history backed somewhere).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod attn;
pub mod config;
pub mod fp4index;
pub mod indexer;
pub mod iobatch;
pub mod kl;
pub mod lookahead;
pub mod mflashkv;
pub mod select;
pub mod serve;
pub mod weights;

pub use attn::{
    project_c_rows, project_main_queries, project_output, selected_attention_probs, selected_attention_reference,
    selected_attention_speculative, KvBlockSource, SharedKvCache, SpeculativeStats,
};
pub use config::Msa2Config;
pub use fp4index::{dequantize_pooled_key_fp4, fp4_group, fp4_key_bytes, quantize_pooled_key_fp4};
pub use indexer::{
    index_key_rows, index_query_rows, index_scores, scores_over_pooled, IndexKeyState, IndexPageSet, Window,
};
pub use iobatch::{
    BatchIoEngine, IoBatch, IoCode, IoLink, IoRequest, IoStatus, IoWriteBatch, WriteStaging, DEFAULT_QUEUE_DEPTH,
};
pub use kl::{
    group_average, indexer_kl_window_loss, projection_backward, qhat_calibration_mean, shared_lse_kl,
    softmax_pool_backward, window_level_kl, IndexerKl, KlTerm, LossWindow, PoolBackward, ProjectionGradients,
};
pub use lookahead::LookaheadFeeder;
pub use mflashkv::{
    dequantize_block_page, quantize_block_page, MFlashKV, PagedLayerView, SlotCache, SsdTier, WarmupPolicy,
};
pub use select::{
    pack_desc, score_to_u16, select_blocks, select_blocks_filtered, unpack_block, unpack_score_u16, BlockSelection,
    FilterStats,
};
pub use serve::Msa2Serving;
pub use weights::Msa2Weights;

/// RMSNorm epsilon shared by the MSA2 normalizations (the per-head query/key norms and the Eq. 6 attention-input norms).
pub(crate) const NORM_EPS: f32 = 1e-6;

/// Checked multiplication for allocation-size math (DoS guard).
pub(crate) fn checked_dim(a: usize, b: usize, what: &str) -> deepinfer_core::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| deepinfer_core::Error::CapacityExceeded(format!("{what}: {a} * {b} overflows usize")))
}

/// Ensures every element of `x` is finite.
pub(crate) fn ensure_finite(x: &[f32], name: &str) -> deepinfer_core::Result<()> {
    for (i, &v) in x.iter().enumerate() {
        deepinfer_core::ensure!(v.is_finite(), Numerical, "{name}[{i}] is not finite ({v})");
    }
    Ok(())
}

/// Ensures every element is finite or exactly `-inf` (the causal-mask sentinel).
pub(crate) fn ensure_scores_valid(x: &[f32], name: &str) -> deepinfer_core::Result<()> {
    for (i, &v) in x.iter().enumerate() {
        deepinfer_core::ensure!(
            v.is_finite() || v == f32::NEG_INFINITY,
            Numerical,
            "{name}[{i}] must be finite or -inf (got {v})"
        );
    }
    Ok(())
}

/// Row-major `X @ W^T` projection — the house register-blocked form (4 independent accumulators per token; every output element still accumulates strictly `u`-ascending, so the result is bit-identical to the sequential-order determinism contract — the 4-row block is ILP, not reassociation).
pub(crate) fn project_xwt(out: &mut [f32], w: &[f32], x: &[f32], n: usize, cols: usize, rows: usize) {
    for t in 0..n {
        let xr = &x[t * cols..t * cols + cols];
        let or_ = &mut out[t * rows..t * rows + rows];
        let mut r = 0usize;
        while r + 4 <= rows {
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0, 0.0, 0.0);
            let (w0, w1, w2, w3) = (
                &w[r * cols..r * cols + cols],
                &w[(r + 1) * cols..(r + 2) * cols],
                &w[(r + 2) * cols..(r + 3) * cols],
                &w[(r + 3) * cols..(r + 4) * cols],
            );
            for u in 0..cols {
                let xv = xr[u];
                a0 += w0[u] * xv;
                a1 += w1[u] * xv;
                a2 += w2[u] * xv;
                a3 += w3[u] * xv;
            }
            or_[r] = a0;
            or_[r + 1] = a1;
            or_[r + 2] = a2;
            or_[r + 3] = a3;
            r += 4;
        }
        while r < rows {
            or_[r] = deepinfer_core::math::dot(&w[r * cols..r * cols + cols], xr);
            r += 1;
        }
    }
}
