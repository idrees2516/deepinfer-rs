//! DeepSeek-V4.1-Flash model configuration, parsed from HF-style
//! `config.json` documents.
//!
//! Ground truth: the FlashMLA README (github.com/deepseek-ai/FlashMLA)
//! pins the V4.1-Flash attention geometry — absorbed per-head width 512
//! (448 latent + 64 interleaved rope dims), q-LoRA 1536, 8 output groups
//! of 512 — and the DeepInfer upstream README pins the YOCO self/cross
//! decoder split with SWA bounded replay (see the `deepinfer-swa` crate).
//! Every key accepted by [`ModelConfig::from_json`] carries a documented
//! default, so partial configs (and the empty object) parse; unknown keys
//! are ignored, and the parsed configuration is always run through
//! [`ModelConfig::validate`] before use.

use deepinfer_core::json::Json;
use deepinfer_core::{ensure, Error, Result};
use deepinfer_dsa::{LayerMode, LayerPlan, LightningIndexerConfig, ModeDefaults};
use deepinfer_mla::CacheFormat;
use deepinfer_moe::MoeConfig;
use deepinfer_mtp::MtpConfig;

/// FlashMLA page size (tokens per KV-cache page) used by the runtime.
pub(crate) const PAGE_SIZE: usize = 64;

/// Default cross-attention key window — the documented CPU-tractability
/// cap on how many recent self-decoder KV rows a cross-decoder layer
/// attends over densely (see [`ModelConfig::cross_attn_window`]).
pub const DEFAULT_CROSS_ATTN_WINDOW: usize = 512;

/// Default sliding-window size of the cross-decoder's local self-attention.
pub const DEFAULT_SWA_WINDOW: usize = 128;

/// Upper bound on `hidden_size` accepted by [`ModelConfig::validate`].
pub const MAX_HIDDEN_SIZE: usize = 8192;
/// Upper bound on `vocab_size` accepted by [`ModelConfig::validate`]
/// (matches `deepinfer_mtp::config::MAX_VOCAB`).
pub const MAX_VOCAB_SIZE: usize = 1 << 21;
/// Upper bound on the layer count.
pub const MAX_LAYERS: usize = 128;
/// Upper bound on the head count.
pub const MAX_HEADS: usize = 128;
/// Upper bound on the absorbed per-head width.
pub const MAX_HEAD_DIM: usize = 1024;
/// Upper bound on the query-LoRA rank.
pub const MAX_Q_LORA_RANK: usize = 8192;
/// Upper bound on `max_position_embeddings`.
pub const MAX_POSITIONS: usize = 1 << 20;
/// Upper bound on any attention window field.
pub const MAX_WINDOW: usize = 1 << 16;

/// Loop topology of the self-decoder stack (L1, the looped-transformer
/// family: GLM-5.4, Inkling 2 Mini, SenseNova Loop-9B — a fixed pre
/// stack, a core block re-executed `loop_k` times on shared weight
/// views, a fixed post stack; vLLM shipped day-0 support for exactly
/// this shape).
///
/// The stored weights stay `n_self_layers` deep: the *virtual* layer
/// sequence the model executes is
/// `[0, loop_pre) + loop_k x [loop_pre, loop_pre + loop_core) +
/// [loop_pre + loop_core, n_self_layers)`, and every **virtual layer
/// slot carries its own KV plane** (a distinct cache — the plane
/// mapping of L2), so pass `p` of the core block sees exactly the cache
/// state a distinct stored duplicate would: looped(K) is bit-identical
/// to the unrolled reference (the golden of this lane).
///
/// `input_injection` is the fidelity flag: re-add the core block's
/// entry input to each pass's output (`h <- h + h_loop_in`, the
/// looped-transformer recurrence trick) instead of pure recurrence.
/// Default: the plain un-looped stack (identity mapping, K = 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopSpec {
    /// Fixed self layers before the looped core block.
    pub loop_pre: usize,
    /// Self layers in the looped core block (executed `loop_k` times).
    pub loop_core: usize,
    /// Core re-execution count K (`1` = the plain stack).
    pub loop_k: usize,
    /// Re-inject the core entry input at every pass boundary.
    pub input_injection: bool,
}

impl Default for LoopSpec {
    fn default() -> Self {
        LoopSpec {
            loop_pre: 0,
            loop_core: 0,
            loop_k: 1,
            input_injection: false,
        }
    }
}

/// Hard bound on the loop re-execution count (DoS guard; the production
/// dials observed so far are 1-4).
pub const MAX_LOOP_K: usize = 8;

/// A3 residual-stream readiness spec (the HC -> mHC -> xHC lane:
/// arXiv:2409.19606 HC, DeepSeek's Dec-2025 mHC doubly-stochastic
/// variant, arXiv:2607.14530 xHC with N as a scaling axis).
///
/// Streams and mixing matrices are **checkpoint weights** — the Sinkhorn
/// projection is a train-time constraint that never runs at inference;
/// serving cost is N x activation memory plus per-layer
/// `[N x (N+1)]` mixing matmuls. `n_streams == 1` is the vanilla
/// residual stack (the bit-identity default); the runtime refuses
/// `n_streams > 1` at model construction until the stream planes land
/// (see `crates/runtime/src/hc.rs` for the mixer math and
/// `MAX_STREAMS` for the xHC cap — memory math first: N = 2 doubles
/// activation DRAM in serve graphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSpec {
    /// Number of parallel residual streams, `1..=MAX_STREAMS`.
    pub n_streams: usize,
    /// Whether the per-token mixing head is enabled (the MHC-D shape).
    pub token_wise: bool,
}

impl Default for StreamSpec {
    fn default() -> Self {
        StreamSpec {
            n_streams: 1,
            token_wise: false,
        }
    }
}

/// Hard bound on HC residual streams (the xHC N-scaling axis is capped
/// here; every plane is graph-static activation memory).
pub const MAX_STREAMS: usize = 4;

impl StreamSpec {
    /// Validates the stream spec.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `n_streams` is outside
    /// `[1, MAX_STREAMS]`.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.n_streams >= 1 && self.n_streams <= MAX_STREAMS,
            OutOfRange,
            "hc_streams must be in [1, {MAX_STREAMS}] (got {})",
            self.n_streams
        );
        Ok(())
    }
}

impl LoopSpec {
    /// The number of virtual self layers the model executes:
    /// `loop_pre + loop_k * loop_core + post`.
    pub fn n_virtual(&self, n_self_layers: usize) -> usize {
        let post = n_self_layers - self.loop_pre - self.loop_core;
        self.loop_pre + self.loop_k * self.loop_core + post
    }

    /// The stored (weight) layer a virtual slot executes — the shared
    /// weight view.
    pub fn stored_layer(&self, v: usize) -> usize {
        if v < self.loop_pre {
            v
        } else if v < self.loop_pre + self.loop_k * self.loop_core {
            self.loop_pre + (v - self.loop_pre) % self.loop_core.max(1)
        } else {
            v - (self.loop_k - 1) * self.loop_core
        }
    }

    /// Whether an input-injection boundary sits between virtual layers
    /// `v` and `v + 1` (the end of a core pass that is not the last).
    pub fn injection_boundary(&self, v: usize) -> bool {
        if !self.input_injection || self.loop_core == 0 || self.loop_k < 2 {
            return false;
        }
        let core_end = self.loop_pre + self.loop_k * self.loop_core;
        if v < self.loop_pre || v + 1 >= core_end {
            return false;
        }
        (v + 1 - self.loop_pre) % self.loop_core == 0
    }
}

/// Full configuration of the DeepSeek-V4.1-Flash runtime model: the YOCO
/// layer split, MLA geometry, DSA indexer, MoE and MTP sub-configurations.
///
/// The first `n_self_layers` layers form the self-decoder (MLA attention
/// with DSA sparse selection + MoE); the remaining `n_cross_layers` form
/// the cross-decoder (cross-attention into the self-decoder KV + SWA local
/// self-attention + MoE) — the "You Only Cache Once" layout (Sun et al.,
/// arXiv:2405.05254).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Model hidden width.
    pub hidden_size: usize,
    /// Total layer count (`n_self_layers + n_cross_layers`).
    pub n_layers: usize,
    /// Self-decoder layers (MLA + DSA + MoE).
    pub n_self_layers: usize,
    /// Cross-decoder layers (cross-attn + SWA + MoE).
    pub n_cross_layers: usize,
    /// Loop topology of the self stack (L1; default = the plain
    /// un-looped stack).
    pub loop_spec: LoopSpec,
    /// CSA2 layer-mode plan over the self stack (A1; one mode per
    /// **virtual** layer; default = all-`Dsa`, bit-identical to the
    /// pre-CSA2 runtime).
    pub layer_plan: LayerPlan,
    /// HC residual-stream spec (A3 readiness; default = the vanilla
    /// 1-stream stack).
    pub hc: StreamSpec,
    /// Attention heads per layer.
    pub n_heads: usize,
    /// Absorbed per-head attention width (latent + rope; V4.1: 512).
    pub head_dim: usize,
    /// Query-LoRA rank (V4.1: 1536).
    pub q_lora_rank: usize,
    /// Rotated dims per head row (V4.1: 64, interleaved).
    pub rope_dim: usize,
    /// RoPE base (`theta`; V4.1: 10000).
    pub rope_base: f64,
    /// RMSNorm epsilon (V4.1: 1e-4).
    pub rms_eps: f32,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum supported absolute token position.
    pub max_position_embeddings: usize,
    /// MLA output-LoRA groups (`n_wv_group`; V4.1: 8).
    pub o_groups: usize,
    /// MLA output-LoRA rank (V4.1: 512).
    pub o_lora_rank: usize,
    /// SWA window of the cross-decoder's local self-attention.
    pub swa_window: usize,
    /// Cross-attention key cap: each cross-decoder layer densely attends
    /// the most recent `cross_attn_window` rows of the self-decoder KV
    /// cache (a documented CPU-tractability simplification of the YOCO
    /// cross-attention, which reads the full encoder cache).
    pub cross_attn_window: usize,
    /// Whether `lm_head` is tied to the token embedding.
    pub tie_word_embeddings: bool,
    /// KV-cache row format (`bf16` reference, or the V4.1 FP8/FP4 rows).
    pub cache: CacheFormat,
    /// DSA lightning-indexer configuration (hidden pinned to
    /// `hidden_size`).
    pub dsa: LightningIndexerConfig,
    /// MoE configuration (hidden pinned to `hidden_size`).
    pub moe: MoeConfig,
    /// MTP (NEXTN) draft-module shape configuration. The *effective*
    /// draft length is always read from the environment
    /// (`DEEPINFER_USE_NEXTN_DECODE`) at generation time; `draft_len`
    /// here only records the default (5, matching `Env::default`).
    pub mtp: MtpConfig,
}

impl ModelConfig {
    /// Parses an HF-style `config.json` document. Missing keys fall back
    /// to V4.1-Flash-ish defaults; the result is validated
    /// ([`ModelConfig::validate`]) before being returned.
    ///
    /// # Errors
    /// [`Error::Checkpoint`] on unreadable/malformed values (the
    /// document describes an impossible model), [`Error::OutOfRange`] /
    /// [`Error::InvalidArgument`] / [`Error::CapacityExceeded`] bubbling
    /// from validation.
    pub fn from_json(json: &Json) -> Result<Self> {
        let cfg = Self::parse_relaxed(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Small self-test configuration exercising every architectural
    /// element (MLA + DSA + SWA + MoE + MTP) at toy scale: hidden 64,
    /// 2 self + 2 cross layers, 2 heads over the full V4.1 absorbed
    /// head width 512 (latent 448 + rope 64), byte-level vocab 256,
    /// context 256, 4 routed experts of which 2 are active.
    pub fn v41_tiny() -> Self {
        ModelConfig {
            hidden_size: 64,
            n_layers: 4,
            n_self_layers: 2,
            n_cross_layers: 2,
            loop_spec: LoopSpec::default(),
            layer_plan: LayerPlan::all_dsa(8, 2),
            hc: StreamSpec::default(),
            n_heads: 2,
            head_dim: 512,
            q_lora_rank: 32,
            rope_dim: 64,
            rope_base: 10_000.0,
            rms_eps: 1e-4,
            vocab_size: 256,
            max_position_embeddings: 256,
            o_groups: 1,
            o_lora_rank: 32,
            swa_window: 16,
            cross_attn_window: DEFAULT_CROSS_ATTN_WINDOW,
            tie_word_embeddings: false,
            cache: CacheFormat::Bf16,
            dsa: LightningIndexerConfig {
                hidden_size: 64,
                num_heads: 2,
                head_dim: 8,
                block_size: 4,
                topk_tokens: 8,
                preselect_per_block: 2,
                quant_block: 2048,
                conv_kernels: vec![3],
                extrapolation_window: None,
            },
            moe: MoeConfig {
                hidden: 64,
                intermediate: 16,
                num_routed: 4,
                num_activated: 2,
                num_shared: 1,
                group_size: 1,
                use_noaux_tc_bias: true,
            },
            mtp: MtpConfig {
                hidden: 64,
                vocab: 256,
                draft_len: 5,
            },
        }
    }

    /// Latent (KV-LoRA) rank: `head_dim - rope_dim` (V4.1 absorbed
    /// geometry: the cached KV row is `[latent | rope]`).
    pub fn kv_lora_rank(&self) -> usize {
        self.head_dim - self.rope_dim
    }

    /// Base softmax scale of the MLA attention paths: `1/sqrt(head_dim)`.
    /// (The DSA mscale is folded in on top of this by the self-decoder
    /// layers; see `deepinfer_dsa::mscale`.)
    pub fn sm_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Pages allocatable per paged KV cache: enough for one
    /// `max_position_embeddings`-token sequence at the FlashMLA page
    /// size of 64.
    pub fn max_pages(&self) -> usize {
        self.max_position_embeddings.div_ceil(PAGE_SIZE).max(1)
    }

    /// Validates every field and cross-field invariant.
    ///
    /// Checks: positive/bounded dimensions; `rope_dim` even and strictly
    /// inside `head_dim`; `n_self_layers + n_cross_layers == n_layers`
    /// with at least one self layer (the cross layers read its KV);
    /// `o_groups` divides `n_heads`; sub-config hidden/vocab fields
    /// agree with the model; MoE divisibility; RoPE base > 1; finite
    /// epsilon.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] / [`Error::OutOfRange`] /
    /// [`Error::CapacityExceeded`] with a message naming the offending
    /// field.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_size >= 1 && self.hidden_size <= MAX_HIDDEN_SIZE,
            OutOfRange,
            "hidden_size must be in [1, {MAX_HIDDEN_SIZE}] (got {})",
            self.hidden_size
        );
        ensure!(
            self.vocab_size >= 1 && self.vocab_size <= MAX_VOCAB_SIZE,
            OutOfRange,
            "vocab_size must be in [1, {MAX_VOCAB_SIZE}] (got {})",
            self.vocab_size
        );
        ensure!(
            self.n_layers >= 1 && self.n_layers <= MAX_LAYERS,
            OutOfRange,
            "n_layers must be in [1, {MAX_LAYERS}] (got {})",
            self.n_layers
        );
        ensure!(
            self.n_self_layers + self.n_cross_layers == self.n_layers,
            InvalidArgument,
            "yoco split inconsistent: {} self + {} cross != {} layers",
            self.n_self_layers,
            self.n_cross_layers,
            self.n_layers
        );
        ensure!(
            self.n_self_layers >= 1,
            InvalidArgument,
            "at least one self-decoder layer is required (cross layers read its KV cache)"
        );
        ensure!(
            self.n_heads >= 1 && self.n_heads <= MAX_HEADS,
            OutOfRange,
            "n_heads must be in [1, {MAX_HEADS}] (got {})",
            self.n_heads
        );
        ensure!(
            self.head_dim >= 2 && self.head_dim <= MAX_HEAD_DIM,
            OutOfRange,
            "head_dim must be in [2, {MAX_HEAD_DIM}] (got {})",
            self.head_dim
        );
        ensure!(
            self.rope_dim >= 2 && self.rope_dim % 2 == 0 && self.rope_dim < self.head_dim,
            InvalidArgument,
            "rope_dim must be even and strictly below head_dim (got rope {} / head {})",
            self.rope_dim,
            self.head_dim
        );
        ensure!(
            self.q_lora_rank >= 1 && self.q_lora_rank <= MAX_Q_LORA_RANK,
            OutOfRange,
            "q_lora_rank must be in [1, {MAX_Q_LORA_RANK}] (got {})",
            self.q_lora_rank
        );
        ensure!(
            self.max_position_embeddings >= 1 && self.max_position_embeddings <= MAX_POSITIONS,
            OutOfRange,
            "max_position_embeddings must be in [1, {MAX_POSITIONS}] (got {})",
            self.max_position_embeddings
        );
        ensure!(
            self.o_groups >= 1 && self.n_heads % self.o_groups == 0,
            InvalidArgument,
            "o_groups ({}) must divide n_heads ({})",
            self.o_groups,
            self.n_heads
        );
        ensure!(
            self.o_lora_rank >= 1 && self.o_lora_rank <= MAX_Q_LORA_RANK,
            OutOfRange,
            "o_lora_rank must be in [1, {MAX_Q_LORA_RANK}] (got {})",
            self.o_lora_rank
        );
        ensure!(
            self.swa_window >= 1 && self.swa_window <= MAX_WINDOW,
            OutOfRange,
            "swa_window must be in [1, {MAX_WINDOW}] (got {})",
            self.swa_window
        );
        ensure!(
            self.cross_attn_window >= 1 && self.cross_attn_window <= MAX_WINDOW,
            OutOfRange,
            "cross_attn_window must be in [1, {MAX_WINDOW}] (got {})",
            self.cross_attn_window
        );
        ensure!(
            self.rope_base.is_finite() && self.rope_base > 1.0,
            InvalidArgument,
            "rope_base must be finite and > 1 (got {})",
            self.rope_base
        );
        ensure!(
            self.rms_eps.is_finite() && self.rms_eps > 0.0,
            InvalidArgument,
            "rms_eps must be finite and positive (got {})",
            self.rms_eps
        );
        // Sub-configuration consistency.
        ensure!(
            self.dsa.hidden_size == self.hidden_size,
            InvalidArgument,
            "dsa.hidden_size ({}) must equal hidden_size ({})",
            self.dsa.hidden_size,
            self.hidden_size
        );
        for (name, v) in [
            ("num_heads", self.dsa.num_heads),
            ("head_dim", self.dsa.head_dim),
            ("block_size", self.dsa.block_size),
            ("topk_tokens", self.dsa.topk_tokens),
            ("preselect_per_block", self.dsa.preselect_per_block),
            ("quant_block", self.dsa.quant_block),
        ] {
            ensure!(
                (1..=MAX_WINDOW).contains(&v),
                OutOfRange,
                "dsa.{name} must be in [1, {MAX_WINDOW}] (got {v})"
            );
        }
        ensure!(
            !self.dsa.conv_kernels.is_empty()
                && self
                    .dsa
                    .conv_kernels
                    .iter()
                    .all(|k| *k >= 1 && *k <= MAX_WINDOW),
            OutOfRange,
            "dsa.conv_kernels entries must be in [1, {MAX_WINDOW}]"
        );
        if let Some(xw) = self.dsa.extrapolation_window {
            ensure!(
                (1..=MAX_WINDOW).contains(&xw),
                OutOfRange,
                "dsa.extrapolation_window must be in [1, {MAX_WINDOW}] (got {xw})"
            );
        }
        // A1 (CSA2): one mode per VIRTUAL self layer; selection modes
        // never widen past the indexer's configured top-k; with cross
        // layers present the LAST self layer's read horizon must cover
        // the cross stack's dense window (the only cross-stack reader
        // reads through `cross_attn_window`; the full rollback reserve
        // is added on top by the retention planner — see
        // `deepinfer_dsa::LayerPlan::retention_bounds`).
        let n_virtual = self.loop_spec.n_virtual(self.n_self_layers);
        ensure!(
            self.layer_plan.modes.len() == n_virtual,
            InvalidArgument,
            "layer_plan has {} modes but the self stack executes {} virtual layers",
            self.layer_plan.modes.len(),
            n_virtual
        );
        self.layer_plan.validate()?;
        for (l, m) in self.layer_plan.modes.iter().enumerate() {
            if let LayerMode::Dsa { topk } | LayerMode::Cascade { topk } = m {
                ensure!(
                    *topk <= self.dsa.topk_tokens,
                    InvalidArgument,
                    "layer {l}: mode topk ({topk}) exceeds dsa.topk_tokens ({})",
                    self.dsa.topk_tokens
                );
            }
            if let LayerMode::Swa { window } = m {
                ensure!(
                    *window <= MAX_WINDOW,
                    OutOfRange,
                    "layer {l}: swa window ({window}) must be <= {MAX_WINDOW}"
                );
            }
        }
        if self.n_cross_layers > 0 {
            let last = n_virtual - 1;
            if let Some(bound) = self.layer_plan.modes[last].mode_bound(self.dsa.extrapolation_window) {
                ensure!(
                    bound >= self.cross_attn_window,
                    InvalidArgument,
                    "layer {last} (the cross reader) is bounded to {bound} rows but the cross                      stack densely reads cross_attn_window = {}",
                    self.cross_attn_window
                );
            }
        }
        // A3 (HC streams): parse-and-validate readiness.
        self.hc.validate()?;
        let m = &self.moe;
        ensure!(
            m.hidden == self.hidden_size,
            InvalidArgument,
            "moe.hidden ({}) must equal hidden_size ({})",
            m.hidden,
            self.hidden_size
        );
        ensure!(
            m.intermediate >= 1 && m.intermediate <= MAX_HIDDEN_SIZE,
            OutOfRange,
            "moe.intermediate must be in [1, {MAX_HIDDEN_SIZE}] (got {})",
            m.intermediate
        );
        ensure!(
            m.num_routed >= 1 && m.num_routed <= MAX_WINDOW,
            OutOfRange,
            "moe.num_routed must be in [1, {MAX_WINDOW}] (got {})",
            m.num_routed
        );
        ensure!(
            m.num_activated >= 1 && m.num_activated <= m.num_routed,
            InvalidArgument,
            "moe.num_activated ({}) must be in [1, num_routed {}]",
            m.num_activated,
            m.num_routed
        );
        ensure!(
            m.num_shared <= MAX_WINDOW,
            OutOfRange,
            "moe.num_shared must be <= {MAX_WINDOW} (got {})",
            m.num_shared
        );
        ensure!(
            m.group_size >= 1,
            InvalidArgument,
            "moe.group_size must be >= 1 (got {})",
            m.group_size
        );
        ensure!(
            m.num_routed % m.group_size == 0 && m.num_activated % m.group_size == 0,
            InvalidArgument,
            "moe.group_size ({}) must divide num_routed ({}) and num_activated ({})",
            m.group_size,
            m.num_routed,
            m.num_activated
        );
        self.mtp.validate()?;
        ensure!(
            self.mtp.hidden == self.hidden_size && self.mtp.vocab == self.vocab_size,
            InvalidArgument,
            "mtp shape ({}, {}) must match the model ({}, {})",
            self.mtp.hidden,
            self.mtp.vocab,
            self.hidden_size,
            self.vocab_size
        );
        Ok(())
    }

    /// Field-by-field parse with defaults; no validation.
    fn parse_relaxed(json: &Json) -> Result<Self> {
        let usize_of = |v: u64, what: &str| -> Result<usize> {
            ensure!(
                v <= usize::MAX as u64,
                Checkpoint,
                "{what} value {v} exceeds usize"
            );
            Ok(v as usize)
        };
        let field = |keys: &[&str]| -> Option<u64> {
            for k in keys {
                if let Some(v) = json.u64_field(k) {
                    return Some(v);
                }
            }
            None
        };

        let hidden_size = match field(&["hidden_size"]) {
            Some(v) => usize_of(v, "hidden_size")?,
            None => 4096,
        };
        let n_layers = match field(&["n_layers", "num_hidden_layers"]) {
            Some(v) => usize_of(v, "n_layers")?,
            None => 48,
        };
        let n_self_layers = match field(&["n_self_layers", "num_self_decoder_layers"]) {
            Some(v) => usize_of(v, "n_self_layers")?,
            None => n_layers.div_ceil(2),
        };
        let n_cross_layers = match field(&["n_cross_layers", "num_cross_decoder_layers"]) {
            Some(v) => usize_of(v, "n_cross_layers")?,
            None => n_layers - n_self_layers,
        };
        let n_heads = match field(&["num_attention_heads", "n_heads"]) {
            Some(v) => usize_of(v, "num_attention_heads")?,
            None => 64,
        };
        let head_dim = match field(&["head_dim", "qk_head_dim"]) {
            Some(v) => usize_of(v, "head_dim")?,
            None => 512,
        };
        let rope_dim = match field(&["rope_dim", "qk_rope_head_dim"]) {
            Some(v) => usize_of(v, "rope_dim")?,
            None => 64,
        };
        let q_lora_rank = match field(&["q_lora_rank"]) {
            Some(v) => usize_of(v, "q_lora_rank")?,
            None => 1536,
        };
        if let Some(kv_lora) = field(&["kv_lora_rank"]) {
            let kv_lora = usize_of(kv_lora, "kv_lora_rank")?;
            ensure!(
                kv_lora + rope_dim == head_dim,
                Checkpoint,
                "absorbed V4.1 geometry violated: kv_lora_rank ({kv_lora}) + rope_dim ({rope_dim}) != head_dim ({head_dim})"
            );
        }
        let rope_base = json.f64_field("rope_theta").unwrap_or(10_000.0);
        let rms_eps = json.f64_field("rms_norm_eps").unwrap_or(1e-4) as f32;
        let vocab_size = match field(&["vocab_size"]) {
            Some(v) => usize_of(v, "vocab_size")?,
            None => 129_280,
        };
        let max_position_embeddings = match field(&["max_position_embeddings"]) {
            Some(v) => usize_of(v, "max_position_embeddings")?,
            None => 163_840,
        };
        let o_groups = match field(&["o_groups", "n_wv_group"]) {
            Some(v) => usize_of(v, "o_groups")?,
            None => 8,
        };
        let o_lora_rank = match field(&["o_lora_rank"]) {
            Some(v) => usize_of(v, "o_lora_rank")?,
            None => 512,
        };
        let swa_window = match field(&["swa_window", "sliding_window"]) {
            Some(v) => usize_of(v, "swa_window")?,
            None => DEFAULT_SWA_WINDOW,
        };
        let cross_attn_window = match field(&["cross_attn_window"]) {
            Some(v) => usize_of(v, "cross_attn_window")?,
            None => DEFAULT_CROSS_ATTN_WINDOW,
        };
        let tie_word_embeddings = json.bool_field("tie_word_embeddings").unwrap_or(false);
        let cache = match json
            .str_field("kv_cache_dtype")
            .or_else(|| json.str_field("cache_format"))
            .unwrap_or("auto")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "auto" | "bf16" | "f16" | "fp16" => CacheFormat::Bf16,
            "fp8" | "e4m3" => CacheFormat::Fp8Group32,
            "fp4" | "e2m1" => CacheFormat::Fp4Group16,
            other => {
                return Err(Error::Checkpoint(format!(
                    "unsupported kv cache dtype {other:?} (expected auto/bf16/fp8/fp4)"
                )))
            }
        };

        let loop_spec = Self::parse_loop(json, n_self_layers)?;
        let dsa = Self::parse_dsa(json, hidden_size)?;
        // A1: the layer-mode plan over the VIRTUAL self stack (looped
        // stacks included), defaulting to all-Dsa(topk) — bit-identical
        // to the pre-CSA2 behavior on every checkpoint without the keys.
        let layer_plan = {
            let defaults = ModeDefaults::new(dsa.topk_tokens, swa_window);
            LayerPlan::parse(json, loop_spec.n_virtual(n_self_layers), &defaults)?
        };
        // A3: the HC residual-stream spec (readiness; 1 = the vanilla
        // stack). JSON keys `hc_streams` / `hc_token_wise`.
        let hc = StreamSpec {
            n_streams: match json.u64_field("hc_streams") {
                Some(v) => usize::try_from(v)
                    .map_err(|_| Error::Checkpoint("hc_streams overflows usize".into()))?,
                None => 1,
            },
            token_wise: json.bool_field("hc_token_wise").unwrap_or(false),
        };
        let moe = Self::parse_moe(json, hidden_size)?;

        Ok(ModelConfig {
            hidden_size,
            n_layers,
            n_self_layers,
            n_cross_layers,
            n_heads,
            head_dim,
            q_lora_rank,
            rope_dim,
            rope_base,
            rms_eps,
            vocab_size,
            max_position_embeddings,
            o_groups,
            o_lora_rank,
            swa_window,
            cross_attn_window,
            tie_word_embeddings,
            loop_spec,
            layer_plan,
            hc,
            cache,
            dsa,
            moe,
            mtp: MtpConfig {
                hidden: hidden_size,
                vocab: vocab_size,
                // Placeholder only — the effective draft length always
                // comes from DEEPINFER_USE_NEXTN_DECODE at generation time.
                draft_len: 5,
            },
        })
    }

    /// Loop-topology section (L1): flat `loop_pre`/`loop_core`/`loop_k`/
    /// `loop_input_injection` keys (defaults = the plain un-looped
    /// stack); validated against the self-layer count.
    fn parse_loop(json: &Json, n_self_layers: usize) -> Result<LoopSpec> {
        let mut ls = LoopSpec::default();
        if let Some(v) = json.u64_field("loop_pre") {
            ls.loop_pre = usize::try_from(v)
                .map_err(|_| Error::Checkpoint("loop_pre overflows usize".into()))?;
        }
        if let Some(v) = json.u64_field("loop_core") {
            ls.loop_core = usize::try_from(v)
                .map_err(|_| Error::Checkpoint("loop_core overflows usize".into()))?;
        }
        if let Some(v) = json.u64_field("loop_k") {
            ls.loop_k = usize::try_from(v)
                .map_err(|_| Error::Checkpoint("loop_k overflows usize".into()))?;
        }
        if let Some(raw) = json.get("loop_input_injection").and_then(|v| v.as_bool()) {
            ls.input_injection = raw;
        }
        ensure!(
            ls.loop_pre + ls.loop_core <= n_self_layers,
            InvalidArgument,
            "loop topology (pre {} + core {}) exceeds the self stack ({})",
            ls.loop_pre,
            ls.loop_core,
            n_self_layers
        );
        ensure!(
            (1..=MAX_LOOP_K).contains(&ls.loop_k),
            OutOfRange,
            "loop_k must be in [1, {MAX_LOOP_K}] (got {})",
            ls.loop_k
        );
        Ok(ls)
    }

    /// DSA lightning-indexer section: nested `dsa`/`indexer` object with
    /// V3.2 defaults, hidden pinned to the model.
    fn parse_dsa(json: &Json, hidden: usize) -> Result<LightningIndexerConfig> {
        let default = LightningIndexerConfig::v32_default(hidden);
        let Some(node) = json.get("dsa").or_else(|| json.get("indexer")) else {
            return Ok(default);
        };
        let get = |keys: &[&str]| -> Option<u64> {
            for k in keys {
                if let Some(v) = node.u64_field(k) {
                    return Some(v);
                }
            }
            None
        };
        let usize_of = |v: u64, what: &str| -> Result<usize> {
            ensure!(
                v <= usize::MAX as u64,
                Checkpoint,
                "{what} value {v} exceeds usize"
            );
            Ok(v as usize)
        };
        let conv_kernels = match node.get("conv_kernels").and_then(Json::as_arr) {
            Some(arr) => {
                let mut ks = Vec::with_capacity(arr.len());
                for v in arr {
                    let raw = v.as_u64().ok_or_else(|| {
                        Error::Checkpoint("dsa.conv_kernels entries must be integers".into())
                    })?;
                    ks.push(usize_of(raw, "conv_kernels")?);
                }
                ks
            }
            None => default.conv_kernels,
        };
        Ok(LightningIndexerConfig {
            hidden_size: hidden,
            num_heads: match get(&["num_heads"]) {
                Some(v) => usize_of(v, "dsa.num_heads")?,
                None => default.num_heads,
            },
            head_dim: match get(&["head_dim"]) {
                Some(v) => usize_of(v, "dsa.head_dim")?,
                None => default.head_dim,
            },
            block_size: match get(&["block_size"]) {
                Some(v) => usize_of(v, "dsa.block_size")?,
                None => default.block_size,
            },
            topk_tokens: match get(&["topk_tokens"]) {
                Some(v) => usize_of(v, "dsa.topk_tokens")?,
                None => default.topk_tokens,
            },
            preselect_per_block: match get(&["preselect_per_block"]) {
                Some(v) => usize_of(v, "dsa.preselect_per_block")?,
                None => default.preselect_per_block,
            },
            quant_block: match get(&["quant_block"]) {
                Some(v) => usize_of(v, "dsa.quant_block")?,
                None => default.quant_block,
            },
            conv_kernels,
            extrapolation_window: match node.u64_field("extrapolation_window") {
                Some(v) => Some(usize_of(v, "dsa.extrapolation_window")?),
                None => None,
            },
        })
    }

    /// MoE section: nested `moe` object (preferred) with top-level
    /// DeepSeek-style fallbacks, hidden pinned to the model.
    fn parse_moe(json: &Json, hidden: usize) -> Result<MoeConfig> {
        let default = MoeConfig::v41_default(hidden);
        let node = json.get("moe").or_else(|| json.get("mlp"));
        // Reads through the nested node when present, else top level.
        let get = |keys: &[&str]| -> Option<u64> {
            for k in keys {
                if let Some(n) = node {
                    if let Some(v) = n.u64_field(k) {
                        return Some(v);
                    }
                }
                if let Some(v) = json.u64_field(k) {
                    return Some(v);
                }
            }
            None
        };
        let get_bool = |keys: &[&str]| -> Option<bool> {
            for k in keys {
                if let Some(n) = node {
                    if let Some(v) = n.bool_field(k) {
                        return Some(v);
                    }
                }
                if let Some(v) = json.bool_field(k) {
                    return Some(v);
                }
            }
            None
        };
        let usize_of = |v: u64, what: &str| -> Result<usize> {
            ensure!(
                v <= usize::MAX as u64,
                Checkpoint,
                "{what} value {v} exceeds usize"
            );
            Ok(v as usize)
        };
        Ok(MoeConfig {
            hidden,
            intermediate: match get(&["intermediate", "moe_intermediate_size"]) {
                Some(v) => usize_of(v, "moe.intermediate")?,
                None => default.intermediate,
            },
            num_routed: match get(&["num_routed", "n_routed_experts"]) {
                Some(v) => usize_of(v, "moe.num_routed")?,
                None => default.num_routed,
            },
            num_activated: match get(&[
                "num_activated",
                "num_experts_per_tok",
                "n_activated_experts",
            ]) {
                Some(v) => usize_of(v, "moe.num_activated")?,
                None => default.num_activated,
            },
            num_shared: match get(&["num_shared", "n_shared_experts"]) {
                Some(v) => usize_of(v, "moe.num_shared")?,
                None => default.num_shared,
            },
            group_size: match get(&["group_size", "expert_group_size"]) {
                Some(v) => usize_of(v, "moe.group_size")?,
                None => default.group_size,
            },
            use_noaux_tc_bias: get_bool(&["use_noaux_tc_bias", "noaux_tc"]).unwrap_or(true),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_json_parses_realistic_v41_flash_config() {
        let text = r#"{
            "architectures": ["DeepseekV41ForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 61,
            "num_self_decoder_layers": 32,
            "num_cross_decoder_layers": 29,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "kv_lora_rank": 448,
            "q_lora_rank": 1536,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-4,
            "vocab_size": 129280,
            "max_position_embeddings": 163840,
            "n_wv_group": 8,
            "o_lora_rank": 512,
            "sliding_window": 128,
            "cross_attn_window": 512,
            "tie_word_embeddings": false,
            "kv_cache_dtype": "fp8",
            "dsa": {
                "num_heads": 64,
                "head_dim": 112,
                "block_size": 64,
                "topk_tokens": 2048,
                "preselect_per_block": 8,
                "quant_block": 2048,
                "conv_kernels": [3, 7, 15],
                "extrapolation_window": 8192
            },
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": 1024,
            "expert_group_size": 1
        }"#;
        let json = Json::parse(text).unwrap();
        let cfg = ModelConfig::from_json(&json).unwrap();
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.n_layers, 61);
        assert_eq!(cfg.n_self_layers, 32);
        assert_eq!(cfg.n_cross_layers, 29);
        assert_eq!(cfg.n_heads, 64);
        assert_eq!(cfg.head_dim, 512);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.kv_lora_rank(), 448);
        assert_eq!(cfg.q_lora_rank, 1536);
        assert_eq!(cfg.rope_base, 10_000.0);
        assert!((cfg.rms_eps - 1e-4).abs() < 1e-12);
        assert_eq!(cfg.vocab_size, 129_280);
        assert_eq!(cfg.max_position_embeddings, 163_840);
        assert_eq!(cfg.o_groups, 8);
        assert_eq!(cfg.o_lora_rank, 512);
        assert_eq!(cfg.swa_window, 128);
        assert_eq!(cfg.cross_attn_window, 512);
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.cache, CacheFormat::Fp8Group32);
        assert_eq!(cfg.dsa.hidden_size, 4096);
        assert_eq!(cfg.dsa.num_heads, 64);
        assert_eq!(cfg.dsa.head_dim, 112);
        assert_eq!(cfg.dsa.topk_tokens, 2048);
        assert_eq!(cfg.dsa.conv_kernels, vec![3, 7, 15]);
        assert_eq!(cfg.dsa.extrapolation_window, Some(8192));
        assert_eq!(cfg.moe.hidden, 4096);
        assert_eq!(cfg.moe.num_routed, 256);
        assert_eq!(cfg.moe.num_activated, 8);
        assert_eq!(cfg.moe.num_shared, 1);
        assert_eq!(cfg.moe.intermediate, 1024);
        assert_eq!(cfg.mtp.hidden, 4096);
        assert_eq!(cfg.mtp.vocab, 129_280);
        assert!((cfg.sm_scale() - 1.0 / 512.0f32.sqrt()).abs() < 1e-12);
        assert_eq!(cfg.max_pages(), 163_840usize.div_ceil(PAGE_SIZE));
    }

    #[test]
    fn from_json_defaults_on_empty_object() {
        let cfg = ModelConfig::from_json(&Json::parse("{}").unwrap()).unwrap();
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.n_layers, 48);
        assert_eq!(cfg.n_self_layers, 24);
        assert_eq!(cfg.n_cross_layers, 24);
        assert_eq!(cfg.n_heads, 64);
        assert_eq!(cfg.head_dim, 512);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.q_lora_rank, 1536);
        assert_eq!(cfg.vocab_size, 129_280);
        assert_eq!(cfg.o_groups, 8);
        assert_eq!(cfg.o_lora_rank, 512);
        assert_eq!(cfg.swa_window, DEFAULT_SWA_WINDOW);
        assert_eq!(cfg.cross_attn_window, DEFAULT_CROSS_ATTN_WINDOW);
        assert_eq!(cfg.cache, CacheFormat::Bf16);
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.dsa.topk_tokens, 2048);
        assert_eq!(cfg.dsa.conv_kernels.len(), 8);
        assert_eq!(cfg.moe.num_routed, 256);
        assert_eq!(cfg.moe.num_activated, 8);
        assert_eq!(cfg.moe.intermediate, 1024); // hidden / 4
    }

    #[test]
    fn from_json_rejects_inconsistent_yoco_split() {
        let json =
            Json::parse(r#"{"n_layers": 4, "n_self_layers": 3, "n_cross_layers": 3}"#).unwrap();
        assert!(ModelConfig::from_json(&json).is_err());
    }

    #[test]
    fn from_json_rejects_absorbed_dim_mismatch() {
        let json =
            Json::parse(r#"{"head_dim": 512, "rope_dim": 64, "kv_lora_rank": 384}"#).unwrap();
        let err = ModelConfig::from_json(&json).unwrap_err();
        assert!(err.to_string().contains("kv_lora_rank"), "{err}");
    }

    #[test]
    fn from_json_rejects_bad_cache_dtype() {
        let json = Json::parse(r#"{"kv_cache_dtype": "int4"}"#).unwrap();
        assert!(ModelConfig::from_json(&json).is_err());
    }

    #[test]
    fn v41_tiny_fields() {
        let cfg = ModelConfig::v41_tiny();
        assert_eq!(cfg.hidden_size, 64);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.n_self_layers, 2);
        assert_eq!(cfg.n_cross_layers, 2);
        assert_eq!(cfg.n_heads, 2);
        assert_eq!(cfg.head_dim, 512);
        assert_eq!(cfg.kv_lora_rank(), 448);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.vocab_size, 256);
        assert_eq!(cfg.max_position_embeddings, 256);
        assert_eq!(cfg.dsa.topk_tokens, 8);
        assert_eq!(cfg.dsa.block_size, 4);
        assert_eq!(cfg.moe.num_routed, 4);
        assert_eq!(cfg.moe.num_activated, 2);
        assert_eq!(cfg.mtp.vocab, 256);
        assert_eq!(cfg.max_pages(), 4);
        cfg.validate().unwrap();
    }

    #[test]
    fn validate_rejects_bad_configs() {
        let bad = |mutate: fn(&mut ModelConfig)| {
            let mut cfg = ModelConfig::v41_tiny();
            mutate(&mut cfg);
            assert!(cfg.validate().is_err(), "{cfg:?}");
        };
        bad(|c| c.hidden_size = 0);
        bad(|c| c.vocab_size = 0);
        bad(|c| c.n_cross_layers = 3); // split mismatch
        bad(|c| {
            c.n_self_layers = 0;
            c.n_cross_layers = 4;
        });
        bad(|c| c.rope_dim = 63); // odd
        bad(|c| c.rope_dim = 512); // >= head_dim
        bad(|c| c.o_groups = 3); // does not divide 2 heads
        bad(|c| c.swa_window = 0);
        bad(|c| c.cross_attn_window = 0);
        bad(|c| c.rope_base = 1.0);
        bad(|c| c.rms_eps = -1.0);
        bad(|c| c.moe.num_activated = 5);
        bad(|c| c.moe.group_size = 3);
        bad(|c| c.dsa.topk_tokens = 0);
        bad(|c| c.dsa.hidden_size = 32);
        bad(|c| c.mtp.vocab = 128);
        bad(|c| c.max_position_embeddings = 0);
    }

    #[test]
    fn layer_plan_parses_and_validates() {
        // Default (no keys): all-Dsa with the checkpoint top-k — the
        // bit-identity golden.
        let cfg = ModelConfig::from_json(&Json::parse("{}").unwrap()).unwrap();
        assert_eq!(cfg.dsa.topk_tokens, 2048);
        assert!(cfg
            .layer_plan
            .modes
            .iter()
            .all(|m| matches!(m, LayerMode::Dsa { topk: 2048 })));
        // layer_modes strings (on a 5-layer pure-self model: the plan
        // length must equal the virtual self-layer count).
        let json = Json::parse(
            r#"{"n_layers": 5, "n_self_layers": 5, "n_cross_layers": 0,
                "layer_modes": ["full", "dsa:1024", "swa:512", "cascade:512", "moba:4:2"]}"#,
        )
        .unwrap();
        let cfg = ModelConfig::from_json(&json).unwrap();
        assert_eq!(
            cfg.layer_plan.modes,
            vec![
                LayerMode::Full,
                LayerMode::Dsa { topk: 1024 },
                LayerMode::Swa { window: 512 },
                LayerMode::Cascade { topk: 512 },
                LayerMode::Moba {
                    blocks: 4,
                    keep: 2
                },
            ]
        );
        // hybrid_ratio 3:1 over 48 layers -> 12 full layers, evenly
        // interleaved (the Qwen3-Next/Kimi shape).
        let json = Json::parse(r#"{"hybrid_ratio": "3:1"}"#).unwrap();
        let cfg = ModelConfig::from_json(&json).unwrap();
        assert_eq!(cfg.n_self_layers, 24); // n_virtual under the default loop
        let fulls = cfg
            .layer_plan
            .modes
            .iter()
            .filter(|m| **m == LayerMode::Full)
            .count();
        assert_eq!(fulls, 6, "24-layer stack at 3:1 -> 6 full layers");
        // Widening a layer topk past the checkpoint k: rejected.
        let json = Json::parse(
            r#"{"layer_modes": ["full", "dsa:4096"], "dsa": {"topk_tokens": 2048}}"#,
        )
        .unwrap();
        assert!(ModelConfig::from_json(&json).is_err());
        // Wrong plan length: rejected.
        let json = Json::parse(r#"{"layer_modes": ["full"]}"#).unwrap();
        assert!(ModelConfig::from_json(&json).is_err());
        // Last self layer bounded below the cross window: rejected.
        let mut bad = ModelConfig::from_json(&Json::parse("{}").unwrap()).unwrap();
        let last = bad.loop_spec.n_virtual(bad.n_self_layers) - 1;
        bad.layer_plan.modes[last] = LayerMode::Swa { window: 128 };
        assert!(bad.validate().is_err());
        // ... a window covering the cross stack is fine.
        bad.layer_plan.modes[last] = LayerMode::Swa {
            window: DEFAULT_CROSS_ATTN_WINDOW,
        };
        bad.validate().unwrap();
        // HC stream spec: parse + bound.
        let json = Json::parse(r#"{"hc_streams": 2, "hc_token_wise": true}"#).unwrap();
        let cfg = ModelConfig::from_json(&json).unwrap();
        assert_eq!(cfg.hc.n_streams, 2);
        assert!(cfg.hc.token_wise);
        assert!(
            cfg.validate().is_ok(),
            "config-level readiness: the model constructor owns the n>1 refusal"
        );
        let json = Json::parse(&format!(r#"{{"hc_streams": {}}}"#, MAX_STREAMS + 1)).unwrap();
        assert!(ModelConfig::from_json(&json).is_err());
    }

    #[test]
    fn validate_accepts_no_cross_layers() {
        // A pure self-decoder model (n_cross == 0) is legal.
        let mut cfg = ModelConfig::v41_tiny();
        cfg.n_layers = 2;
        cfg.n_self_layers = 2;
        cfg.n_cross_layers = 0;
        cfg.validate().unwrap();
    }
}

#[cfg(test)]
mod loop_tests {
    use super::*;

    #[test]
    fn parse_loop_defaults_and_rejections() {
        // Defaults: the plain un-looped stack.
        let json = Json::parse("{}").unwrap();
        assert_eq!(
            ModelConfig::parse_loop(&json, 4).unwrap(),
            LoopSpec::default()
        );
        // The loop fields parse.
        let json = Json::parse(
            r#"{"loop_pre": 1, "loop_core": 2, "loop_k": 3, "loop_input_injection": true}"#,
        )
        .unwrap();
        let ls = ModelConfig::parse_loop(&json, 4).unwrap();
        assert_eq!(
            ls,
            LoopSpec {
                loop_pre: 1,
                loop_core: 2,
                loop_k: 3,
                input_injection: true,
            }
        );
        assert_eq!(ls.n_virtual(4), 1 + 3 * 2 + 1);
        // pre + core beyond the self stack: rejected.
        let json = Json::parse(r#"{"loop_pre": 2, "loop_core": 3}"#).unwrap();
        assert!(ModelConfig::parse_loop(&json, 4).is_err());
        // K bounds.
        let json = Json::parse(r#"{"loop_k": 0}"#).unwrap();
        assert!(ModelConfig::parse_loop(&json, 4).is_err());
        let json = Json::parse(&format!(r#"{{"loop_k": {}}}"#, MAX_LOOP_K + 1)).unwrap();
        assert!(ModelConfig::parse_loop(&json, 4).is_err());
    }
}
