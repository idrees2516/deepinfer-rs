//! The DeepSeek-V4.1-Flash runtime model: the YOCO-layered decoder stack,
//! paged KV caches, prefill/decode entry points and MTP rollback.
//!
//! Architecture (DeepInfer upstream README + FlashMLA README + YOCO paper,
//! Sun et al., arXiv:2405.05254):
//!
//! * The first [`ModelConfig::n_self_layers`] layers form the
//!   **self-decoder**: MLA attention (absorbed 512-wide latent+rope rows,
//!   DSA sparse top-k selection with the V3.2 mscale folded into the
//!   softmax scale) over a per-layer paged KV cache, then a DeepSeekMoE
//!   FFN. The DSA indexer consumes the layer's residual-stream input and
//!   scores it against a per-layer cache of the same rows, so selection
//!   stays causal and deterministic.
//! * The remaining layers form the **cross-decoder**: each cross layer
//!   has its own `q_proj`/`o_proj` and attends (with RoPE + the O-RoPE
//!   conjugate) into the **last self-decoder layer's KV cache** — the
//!   YOCO "you only cache once" trick — plus a sliding-window local
//!   self-attention over a ring of recent normed hidden rows
//!   (`deepinfer_swa::swa_attention`); the two attention outputs are
//!   summed before the MoE FFN.
//! * The final RMSNorm + LM head produce next-token logits.
//!
//! Documented CPU-reference simplifications:
//! * Cross-attention is **dense over the most recent
//!   [`ModelConfig::cross_attn_window`] (512) self-decoder KV rows**
//!   instead of the full encoder cache — a tractability cap.
//! * MoE runs **locally** (`deepinfer_moe::moe_forward`, no expert
//!   parallelism) — the single-process CPU path; the `deepinfer-ep`
//!   crate provides dispatch/combine for distributed deployments.
//! * MTP rollback truncates the per-layer paged caches in place
//!   ([`MlaPagedCache::truncate`], with page recycling), so a rejected
//!   draft leaves the model bit-identical to the state the plain
//!   autoregressive path would have reached — the foundation both the
//!   offline DSpark loop and the batched serving spec path rely on.

use std::collections::BTreeMap;
use std::path::Path;

use deepinfer_core::math::dot;
use deepinfer_core::norm::rmsnorm;
use deepinfer_core::rope::Rope;
use deepinfer_core::tokenizer::Tokenizer;
use deepinfer_core::{ensure, Error, Result};
use deepinfer_dsa::{mscale, LayerMode};
use deepinfer_mla::{
    flash_mla_decode, flash_mla_dense_prefill, flash_mla_sparse_prefill, o_rope_conjugate,
    MlaPagedCache,
};
use deepinfer_swa::{swa_attention, SwaRingCache};

use crate::config::{ModelConfig, PAGE_SIZE};
use crate::generate::draft_token;
use crate::loader;
use crate::weights::{
    matvec, matvec_into, zeros, CrossLayerWeights, ModelWeights, SelfLayerWeights,
};

/// Maximum number of tokens one `forward` call may process (CPU reference
/// chunk bound; longer prompts must be chunked by the caller — the
/// scheduler crate implements chunked prefill for service deployments).
pub const MAX_PREFILL_TOKENS: usize = 8192;

/// One forward result for the speculative-decoding surface: the
/// next-token logits at a position together with the residual (pre-norm)
/// hidden state of that position — the two signals a DSpark draft step
/// consumes.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardOut {
    /// Next-token logits `[vocab]` at the forwarded position.
    pub logits: Vec<f32>,
    /// Residual hidden state `[hidden]` at the forwarded position (the
    /// MTP draft module's input).
    pub hidden: Vec<f32>,
}

/// A reusable snapshot of one sequence's first `len` tokens — the
/// prefix-cache materialization (see [`DeepSeekModel::snapshot_prefix`]
/// / [`DeepSeekModel::restore_prefix`]). Plain data: cheap to `Arc`
/// and share across the serving threads.
#[derive(Debug, Clone)]
pub struct PrefixState {
    /// Snapshot length in tokens.
    pub len: usize,
    /// `[n_self][len * head_dim]` — exact f32 KV shadow rows.
    pub kv_shadow: Vec<Vec<f32>>,
    /// `[n_self]` — DSA indexer key states (the per-layer incremental
    /// forms: raw projected rows, per-head norm, quantized complete
    /// blocks, conv features).
    pub indexer_k: Vec<deepinfer_dsa::IndexerKeyParts>,
    /// `[n_cross]` — SWA rings rolled back to `len`.
    pub rings: Vec<deepinfer_swa::SwaRingCache>,
}

/// Per-sequence runtime state: the logical length, per-self-layer caches
/// (exact f32 KV shadow rows for rollback + residual rows feeding the DSA
/// indexer) and per-cross-layer SWA rings.
struct SeqState {
    len: usize,
    /// `[n_self][len * head_dim]` — exact f32 KV rows as appended (the
    /// pre-quantization source of truth for cache rebuilds).
    kv_shadow: Vec<Vec<f32>>,
    /// `[n_self]` — DSA indexer key states: every per-row form the
    /// score stage consumes, materialized once at append time (raw
    /// projected rows, per-head norm, quantized complete blocks, conv
    /// features) — the decode path pays an O(index_dim) append per token
    /// instead of re-deriving the whole history per step.
    indexer_k: Vec<deepinfer_dsa::IndexerKeyState>,
    /// `[n_cross]` — SWA rings over the normed hidden rows.
    rings: Vec<SwaRingCache>,
}

impl SeqState {
    fn new(cfg: &ModelConfig) -> SeqState {
        SeqState {
            len: 0,
            // L1: the per-slot arrays follow the VIRTUAL self stack
            // (pre + K*core + post): each (core layer, pass) pair gets
            // its own KV plane — exactly the unrolled reference's state.
            kv_shadow: vec![Vec::new(); cfg.loop_spec.n_virtual(cfg.n_self_layers)],
            indexer_k: indexer_states(cfg),
            rings: (0..cfg.n_cross_layers)
                .map(|_| SwaRingCache::new(cfg.swa_window, cfg.hidden_size))
                .collect(),
        }
    }
}

/// One empty incremental indexer key state per virtual self layer (the
/// geometry comes from the config; the weights enter at append time).
fn indexer_states(cfg: &ModelConfig) -> Vec<deepinfer_dsa::IndexerKeyState> {
    let max_kernel = cfg.dsa.conv_kernels.iter().copied().max().unwrap_or(1);
    (0..cfg.loop_spec.n_virtual(cfg.n_self_layers))
        .map(|_| {
            deepinfer_dsa::IndexerKeyState::new(
                cfg.dsa.num_heads,
                cfg.dsa.head_dim,
                cfg.dsa.quant_block,
                max_kernel,
            )
            .expect("indexer geometry is validated at construction")
        })
        .collect()
}

/// The DeepSeek-V4.1-Flash model: weights, per-layer caches and
/// per-sequence state. Tokenizer-independent — structured-output vocab
/// bytes can be attached separately via [`DeepSeekModel::set_vocab_bytes`].
pub struct DeepSeekModel {
    /// Model configuration.
    config: ModelConfig,
    /// Full weight set.
    pub(crate) weights: ModelWeights,
    /// One paged KV cache per self-decoder layer (each layer owns its own
    /// page pool; sequences allocate pages from their layer's pool).
    self_caches: Vec<MlaPagedCache>,
    /// Per-sequence state, keyed by sequence id (deterministic order).
    seqs: BTreeMap<u32, SeqState>,
    /// Optional vocabulary byte table for structured-output masking.
    vocab_bytes: Option<Vec<Vec<u8>>>,
}

impl DeepSeekModel {
    /// Loads a model from a checkpoint directory (safetensors shards +
    /// optional `config.json` cross-check). See [`loader`] for the
    /// accepted tensor-name mapping.
    ///
    /// # Errors
    /// [`Error::Checkpoint`] when the directory or tensors are missing or
    /// shaped inconsistently with `cfg`.
    pub fn load_checkpoint(dir: &Path, cfg: &ModelConfig) -> Result<Self> {
        cfg.validate()?;
        let config_path = dir.join("config.json");
        if config_path.is_file() {
            let text = std::fs::read_to_string(&config_path).map_err(|e| {
                Error::Checkpoint(format!("reading {}: {e}", config_path.display()))
            })?;
            let json = deepinfer_core::json::Json::parse(&text)?;
            let disk = ModelConfig::from_json(&json)?;
            ensure!(
                disk.hidden_size == cfg.hidden_size,
                Checkpoint,
                "config.json hidden_size {} disagrees with the provided config ({})",
                disk.hidden_size,
                cfg.hidden_size
            );
            ensure!(
                disk.vocab_size == cfg.vocab_size,
                Checkpoint,
                "config.json vocab_size {} disagrees with the provided config ({})",
                disk.vocab_size,
                cfg.vocab_size
            );
            ensure!(
                disk.n_layers == cfg.n_layers,
                Checkpoint,
                "config.json n_layers {} disagrees with the provided config ({})",
                disk.n_layers,
                cfg.n_layers
            );
        }
        let cp = deepinfer_core::safetensors::CheckpointDir::open(dir)?;
        let weights = loader::load_weights(&cp, cfg)?;
        Self::from_parts(cfg.clone(), weights)
    }

    /// Deterministic random initialization (self-test path; see
    /// [`crate::weights`]). `cfg` is validated and the total parameter
    /// count is bounded before any allocation.
    ///
    /// # Errors
    /// [`Error::CapacityExceeded`] when the configuration is too large
    /// for a random init; validation errors from
    /// [`ModelConfig::validate`].
    pub fn random_init(cfg: &ModelConfig, seed: u64) -> Result<Self> {
        cfg.validate()?;
        let weights = crate::weights::random_init(cfg, seed)?;
        Self::from_parts(cfg.clone(), weights)
    }

    fn from_parts(config: ModelConfig, weights: ModelWeights) -> Result<Self> {
        // A3 (HC streams): readiness is config-level; the model refuses
        // to serve stream planes until the wiring lands (no silent
        // wrong-serving).
        ensure!(
            config.hc.n_streams == 1,
            InvalidArgument,
            "HC stream planes (hc_streams = {}) are not wired in this runtime yet;              only hc_streams = 1 is servable",
            config.hc.n_streams
        );
        let self_caches = (0..config.loop_spec.n_virtual(config.n_self_layers))
            .map(|_| MlaPagedCache::new(config.cache, PAGE_SIZE, config.max_pages()))
            .collect();
        Ok(DeepSeekModel {
            config,
            weights,
            self_caches,
            seqs: BTreeMap::new(),
            vocab_bytes: None,
        })
    }

    /// The model configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Number of tokens cached for `seq` (0 for unknown sequences).
    pub fn seq_len(&self, seq: u32) -> usize {
        self.seqs.get(&seq).map(|s| s.len).unwrap_or(0)
    }

    /// Total tokens in the first self-decoder layer's paged cache (all
    /// layers stay in lockstep; 0 when there is no self layer).
    pub fn total_cached_tokens(&self) -> usize {
        self.self_caches
            .first()
            .map(|c| c.total_tokens())
            .unwrap_or(0)
    }

    /// Whether the model carries MTP (NEXTN) draft weights.
    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Whether the model carries the DFlash block-diffusion drafter
    /// (loaded checkpoints only — see [`DeepSeekModel::set_block_drafter`]).
    pub fn has_block_drafter(&self) -> bool {
        self.weights.block_drafter.is_some()
    }

    /// Attaches or replaces the DFlash block-diffusion drafter. Loaded
    /// checkpoints get theirs from [`crate::load_checkpoint`]; this is
    /// the test/example attach path.
    pub fn set_block_drafter(&mut self, drafter: deepinfer_mtp::BlockDrafter) {
        self.weights.block_drafter = Some(drafter);
    }

    /// Attaches a vocabulary byte table (`token id -> bytes`) used for
    /// structured-output masking. The EOS token should have empty bytes
    /// (see [`DeepSeekModel::vocab_bytes_from_tokenizer`], which arranges
    /// this).
    pub fn set_vocab_bytes(&mut self, vocab_bytes: Vec<Vec<u8>>) {
        self.vocab_bytes = Some(vocab_bytes);
    }

    /// The attached vocabulary byte table, if any.
    pub fn vocab_bytes(&self) -> Option<&[Vec<u8>]> {
        self.vocab_bytes.as_deref()
    }

    /// Derives a vocabulary byte table from a tokenizer using
    /// [`Tokenizer::decode_token_bytes`] (exact bytes, never lossy):
    /// * `vocab == 256` with no specials — the byte-level table
    ///   (`id t` ↔ byte `t`), matching a plain
    ///   [`deepinfer_core::tokenizer::ByteTokenizer`];
    /// * otherwise — the exact decoded bytes of each single-token id
    ///   (byte-level BPE or a byte tokenizer with special pieces).
    ///
    /// The EOS token's bytes are emptied so the grammar mask can gate EOS
    /// on accepting states only.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] on a bad `eos_id`; tokenizer decode errors
    /// are wrapped as [`Error::Checkpoint`].
    pub fn vocab_bytes_from_tokenizer(tok: &dyn Tokenizer, eos_id: u32) -> Result<Vec<Vec<u8>>> {
        let vocab = tok.vocab_size();
        ensure!(
            vocab >= 1 && (eos_id as usize) < vocab,
            OutOfRange,
            "eos_id {eos_id} outside vocab [0, {vocab})"
        );
        let mut out = Vec::with_capacity(vocab);
        if vocab == 256 {
            for t in 0..256u32 {
                out.push(vec![t as u8]);
            }
        } else {
            for t in 0..vocab as u32 {
                let bytes = tok.decode_token_bytes(t).map_err(|e| {
                    Error::Checkpoint(format!("decoding token {t} for vocab bytes: {e}"))
                })?;
                out.push(bytes);
            }
        }
        out[eos_id as usize] = Vec::new();
        Ok(out)
    }

    /// Clears all sequence state: per-sequence caches, SWA rings and the
    /// paged KV caches. Weights and the vocab byte table are kept.
    pub fn reset(&mut self) {
        self.seqs.clear();
        let (format, pages) = (self.config.cache, self.config.max_pages());
        for cache in &mut self.self_caches {
            *cache = MlaPagedCache::new(format, PAGE_SIZE, pages);
        }
    }

    /// Prefills `tokens` for `seq` (appending to any existing state) and
    /// returns the next-token logits `[vocab]` for the final position.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an empty token slice;
    /// [`Error::OutOfRange`] on tokens outside the vocabulary;
    /// [`Error::CapacityExceeded`] when the position or chunk bound would
    /// be exceeded.
    pub fn prefill(&mut self, seq: u32, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty(),
            InvalidArgument,
            "prefill requires at least one prompt token"
        );
        let (logits, _) = self.forward_tokens(seq, tokens)?;
        Ok(logits)
    }

    /// Decodes one `token` for `seq` (appends to the caches) and returns
    /// the next-token logits `[vocab]`.
    ///
    /// # Errors
    /// [`Error::OutOfRange`] when `token` is outside the vocabulary;
    /// [`Error::CapacityExceeded`] when the position bound would be
    /// exceeded.
    pub fn decode_step(&mut self, seq: u32, token: u32) -> Result<Vec<f32>> {
        let (logits, _) = self.forward_tokens(seq, &[token])?;
        Ok(logits)
    }

    /// Prefill variant returning the full speculative-decoding anchor:
    /// the next-token logits **and** the residual hidden state of the
    /// final position (see [`ForwardOut`]).
    ///
    /// # Errors
    /// Same as [`DeepSeekModel::prefill`].
    pub fn prefill_out(&mut self, seq: u32, tokens: &[u32]) -> Result<ForwardOut> {
        ensure!(
            !tokens.is_empty(),
            InvalidArgument,
            "prefill requires at least one prompt token"
        );
        let (logits, hidden) = self.forward_tokens(seq, tokens)?;
        Ok(ForwardOut { logits, hidden })
    }

    /// Decode variant returning the full speculative-decoding anchor
    /// (logits + residual hidden, see [`ForwardOut`]).
    ///
    /// # Errors
    /// Same as [`DeepSeekModel::decode_step`].
    pub fn decode_out(&mut self, seq: u32, token: u32) -> Result<ForwardOut> {
        let (logits, hidden) = self.forward_tokens(seq, &[token])?;
        Ok(ForwardOut { logits, hidden })
    }

    /// Speculative-verification forward: processes the draft chain
    /// `tokens` and returns the per-position logit rows. Row `j` is the
    /// distribution over the token after `tokens[j]` — the verification
    /// contract `deepinfer_mtp::verify_greedy` / `verify_stochastic`
    /// expect when prefixed with the anchor row.
    ///
    /// **Golden-path semantics**: each position is forwarded with the
    /// same single-token kernel the plain autoregressive decode path
    /// uses, so the rows are *bit-identical* to sequential
    /// [`DeepSeekModel::decode_step`] calls — the property the DSpark
    /// greedy-parity contract (spec output == plain output) is pinned
    /// against. The GPU serve path (`DeviceModel::serve_verify`) makes
    /// the same contract one chunked multi-row forward instead; on the
    /// CPU the multi-token prefill kernel accumulates in a different
    /// order than the decode kernel and is not bit-comparable.
    ///
    /// The sequence advances by `tokens.len()` positions; rejected
    /// tails are rolled back with [`DeepSeekModel::rollback_seq`].
    ///
    /// # Errors
    /// Same as [`DeepSeekModel::prefill`].
    pub fn verify_tokens(&mut self, seq: u32, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !tokens.is_empty(),
            InvalidArgument,
            "verify_tokens requires at least one draft token"
        );
        let mut rows = Vec::with_capacity(tokens.len());
        for &t in tokens {
            let (logits, _) = self.forward_tokens(seq, &[t])?;
            rows.push(logits);
        }
        Ok(rows)
    }

    /// One MTP draft step: proposes the token following
    /// `(last_token, hidden)` with the checkpoint's MTP (NEXTN) module —
    /// the exact semantics of `deepinfer_mtp::NextNetDraft::draft_step`
    /// over the model's shared embedding table. Greedy argmax with
    /// softmax confidence (ties resolve to the lowest id).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the model has no MTP weights;
    /// [`Error::OutOfRange`] on an out-of-vocabulary anchor token;
    /// shape/numerical errors from the MTP forward.
    pub fn draft_step(
        &mut self,
        last_token: u32,
        hidden: &[f32],
    ) -> Result<deepinfer_mtp::DraftToken> {
        let vocab = self.config.vocab_size;
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| Error::invalid("draft_step: the model has no MTP weights"))?;
        draft_token(
            mtp,
            &self.weights.embed,
            vocab,
            self.config.hidden_size,
            last_token,
            hidden,
        )
    }

    /// DFlash parallel draft block: proposes `k` tokens after
    /// `(last_token, hidden)` in **one forward pass** of the
    /// block-diffusion drafter (the noise input is the anchor embedding
    /// followed by `k` mask embeddings, conditioned on the anchor's
    /// target hidden state — see `deepinfer_mtp::block`). The returned
    /// [`deepinfer_mtp::DraftToken`]s verify through exactly the same
    /// path as the MTP chain.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the model has no drafter;
    /// parameter/shape violations from the drafter forward.
    pub fn draft_block(
        &mut self,
        anchor: u32,
        hidden: &[f32],
        k: usize,
    ) -> Result<Vec<deepinfer_mtp::DraftToken>> {
        let drafter = self
            .weights
            .block_drafter
            .as_ref()
            .ok_or_else(|| Error::invalid("draft_block: the model has no DFlash drafter"))?;
        let ctx = [hidden];
        drafter.draft_block(&self.weights.embed, anchor, &ctx, k)
    }

    /// Attaches or replaces the P-EAGLE-class parallel draft head (A4).
    pub fn set_parallel_drafter(&mut self, drafter: deepinfer_mtp::ParallelDraftHead) {
        self.weights.parallel_drafter = Some(drafter);
    }

    /// Whether the model carries the P-EAGLE-class parallel draft head.
    pub fn has_parallel_drafter(&self) -> bool {
        self.weights.parallel_drafter.is_some()
    }

    /// P-EAGLE-class parallel drafting (A4): proposes `k` tokens after
    /// `(anchor, hidden)` in **one** forward pass of the shared-state
    /// draft head ([`deepinfer_mtp::ParallelDraftHead::propose_k`]) — the
    /// same [`deepinfer_mtp::DraftToken`] shape the chain and block
    /// drafters produce, verified through exactly the same path.
    /// Parallel drafts are *less conditioned* per position (acceptance
    /// typically drops; the win is fewer sequential drafter passes);
    /// greedy parity holds per draft source, never cross-drafter.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the model has no parallel draft
    /// head; the drafter's shape/numerical errors otherwise.
    pub fn draft_parallel(
        &mut self,
        anchor: u32,
        hidden: &[f32],
        k: usize,
    ) -> Result<Vec<deepinfer_mtp::DraftToken>> {
        ensure!(
            k >= 1,
            InvalidArgument,
            "draft_parallel: k must be >= 1 (got {k})"
        );
        let drafter = self.weights.parallel_drafter.as_ref().ok_or_else(|| {
            Error::invalid("draft_parallel: the model has no parallel draft head")
        })?;
        ensure!(
            k <= drafter.heads.len(),
            InvalidArgument,
            "draft_parallel: k ({k}) exceeds the parallel head count ({})",
            drafter.heads.len()
        );
        Ok(drafter
            .propose_k(anchor, hidden)?
            .into_iter()
            .take(k)
            .collect())
    }

    /// Shared forward path: embeds `tokens`, runs the layer stack and the
    /// final norm + LM head. Returns `(next-token logits, final residual
    /// hidden state of the last position)` — the hidden state feeds the
    /// MTP draft module.
    pub(crate) fn forward_tokens(
        &mut self,
        seq: u32,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let s = tokens.len();
        ensure!(
            s >= 1,
            InvalidArgument,
            "forward_tokens requires at least one token"
        );
        ensure!(
            s <= MAX_PREFILL_TOKENS,
            CapacityExceeded,
            "forward chunk of {s} tokens exceeds the {MAX_PREFILL_TOKENS}-token CPU bound; \
             split the prefill"
        );
        for &t in tokens {
            ensure!(
                (t as usize) < cfg.vocab_size,
                OutOfRange,
                "token {t} is outside the vocabulary ({})",
                cfg.vocab_size
            );
        }
        self.seqs.entry(seq).or_insert_with(|| SeqState::new(cfg));
        let pos0 = self
            .seqs
            .get(&seq)
            .map(|st| st.len)
            .ok_or_else(|| Error::internal("sequence state missing after insertion"))?;
        let end = pos0
            .checked_add(s)
            .ok_or_else(|| Error::CapacityExceeded("position overflow".into()))?;
        ensure!(
            end <= cfg.max_position_embeddings,
            CapacityExceeded,
            "position {end} would exceed max_position_embeddings ({})",
            cfg.max_position_embeddings
        );

        // Embedding lookup.
        let h_len = s
            .checked_mul(hidden)
            .ok_or_else(|| Error::CapacityExceeded("s*hidden overflows".into()))?;
        let mut h = zeros(h_len)?;
        {
            let _prof = deepinfer_prof::span(deepinfer_prof::Category::CpuOp, "embedding");
            for (i, &t) in tokens.iter().enumerate() {
                let src = t as usize * hidden;
                h[i * hidden..(i + 1) * hidden]
                    .copy_from_slice(&self.weights.embed[src..src + hidden]);
            }
        }

        // Self-decoder layers (weights / caches / sequence state are
        // disjoint fields, so the split borrows below are legal).
        {
            let st = self
                .seqs
                .get_mut(&seq)
                .ok_or_else(|| Error::internal("sequence state missing after insertion"))?;
            // L1: the looped stack executes the virtual sequence
            // pre + K x core + post over shared weight views; each
            // virtual slot keeps its own cache plane (the unrolled
            // reference's state). Input injection re-adds the core's
            // entry input at every pass boundary.
            let ls = cfg.loop_spec;
            let n_virtual = ls.n_virtual(cfg.n_self_layers);
            let loop_input: Option<Vec<f32>> =
                if ls.input_injection && ls.loop_core > 0 && ls.loop_k > 1 {
                    Some(h.clone())
                } else {
                    None
                };
            for l in 0..n_virtual {
                let _prof =
                    deepinfer_prof::span(deepinfer_prof::Category::CpuOp, format!("self_layer{l}"));
                let w = &self.weights.self_layers[ls.stored_layer(l)];
                let cache = &mut self.self_caches[l];
                let k_rows = &mut st.indexer_k[l];
                let kv_shadow = &mut st.kv_shadow[l];
                // A1 (CSA2): the layer's read-sparsity policy.
                let mode = &cfg.layer_plan.modes[l];
                h = self_layer_forward(cfg, mode, w, cache, k_rows, kv_shadow, seq, &h, s, pos0)?;
                if ls.injection_boundary(l) {
                    let li = loop_input.as_deref().expect("loop input at a boundary");
                    for (hv, lv) in h.iter_mut().zip(li.iter()) {
                        *hv += *lv;
                    }
                }
            }
        }
        // Cross-decoder layers (attending to the LAST self layer's cache).
        if cfg.n_cross_layers > 0 {
            // L1: the cross stack attends to the last VIRTUAL self
            // layer's cache plane (the final pass's).
            let last = cfg.loop_spec.n_virtual(cfg.n_self_layers) - 1;
            let st = self
                .seqs
                .get_mut(&seq)
                .ok_or_else(|| Error::internal("sequence state missing after insertion"))?;
            for l in 0..cfg.n_cross_layers {
                let _prof = deepinfer_prof::span(
                    deepinfer_prof::Category::CpuOp,
                    format!("cross_layer{l}"),
                );
                let w = &self.weights.cross_layers[l];
                let rope = &self.weights.rope;
                let ring = &mut st.rings[l];
                h = cross_layer_forward(
                    cfg,
                    w,
                    rope,
                    &self.self_caches[last],
                    ring,
                    seq,
                    &h,
                    s,
                    pos0,
                )?;
            }
        }

        // Final norm + LM head over the last position.
        let (logits, residual) = {
            let _prof = deepinfer_prof::span(deepinfer_prof::Category::CpuOp, "final_norm_lm_head");
            let mut normed = h[(s - 1) * hidden..s * hidden].to_vec();
            rmsnorm(&mut normed, &self.weights.final_norm, cfg.rms_eps);
            let logits = matvec(&self.weights.lm_head, &normed, cfg.vocab_size, hidden)?;
            // The residual (pre-norm) hidden state feeds the MTP module.
            let residual = h[(s - 1) * hidden..s * hidden].to_vec();
            (logits, residual)
        };
        self.seqs
            .get_mut(&seq)
            .ok_or_else(|| Error::internal("sequence state missing after forward"))?
            .len += s;
        Ok((logits, residual))
    }

    /// Frees every cached row of `seq`, leaving the sequence id reusable
    /// as if freshly created (the serving engine's slot-recycling call).
    /// The per-layer paged caches are truncated in place with page
    /// recycling, so a re-prefill writes the rows a cold start would.
    ///
    /// # Errors
    /// Cache-truncation errors. No-op for an unknown sequence.
    pub fn free_seq(&mut self, seq: u32) -> Result<()> {
        if self.seqs.remove(&seq).is_none() {
            return Ok(());
        }
        for cache in &mut self.self_caches {
            cache.truncate(seq, 0)?;
        }
        Ok(())
    }

    /// Rolls back the newest `n` tokens of `seq` (MTP rejection): drops
    /// shadow/indexer rows, rolls back the SWA rings and truncates the
    /// per-layer paged caches in place (freed pages return to their
    /// layer's free list), so the model is bit-identical to the state
    /// before the rejected tokens — the invariant the offline DSpark
    /// loop and the batched serving spec path both rely on.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an unknown sequence or when `n`
    /// exceeds the stored length; cache-truncation errors.
    pub fn rollback_seq(&mut self, seq: u32, n: usize) -> Result<()> {
        let cfg = &self.config;
        let hd = cfg.head_dim;
        let st = self
            .seqs
            .get_mut(&seq)
            .ok_or_else(|| Error::invalid("rollback on unknown sequence {seq}"))?;
        ensure!(
            n <= st.len,
            InvalidArgument,
            "cannot roll back {n} tokens: sequence {seq} only holds {}",
            st.len
        );
        st.len -= n;
        for l in 0..cfg.loop_spec.n_virtual(cfg.n_self_layers) {
            st.kv_shadow[l].truncate(st.len * hd);
            st.indexer_k[l].truncate(st.len);
        }
        for l in 0..cfg.n_cross_layers {
            st.rings[l].rollback(n)?;
        }
        for cache in &mut self.self_caches {
            cache.truncate(seq, st.len)?;
        }
        Ok(())
    }

    /// The MTP weights (speculative path).
    pub(crate) fn mtp(&self) -> Option<&deepinfer_mtp::MtpWeights> {
        self.weights.mtp.as_ref()
    }

    /// Snapshots the first `n` tokens of `seq` as a reusable prefix
    /// state — the serving layer's **prefix cache** materialization
    /// (SGLang RadixAttention / vLLM automatic prefix caching, at
    /// state-copy granularity): the exact f32 KV shadow rows, the DSA
    /// indexer key rows and the SWA rings of positions `[0, n)`.
    ///
    /// A later [`DeepSeekModel::restore_prefix`] on a fresh sequence
    /// id rebuilds that state bit-identically (rows re-quantize the
    /// same on re-append), so a prompt sharing the prefix prefills
    /// only its suffix — a memory-bound copy instead of a full
    /// compute-bound forward.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on an unknown sequence or `n` beyond
    /// the stored length.
    pub fn snapshot_prefix(&self, seq: u32, n: usize) -> Result<PrefixState> {
        let st = self
            .seqs
            .get(&seq)
            .ok_or_else(|| Error::invalid("snapshot_prefix on unknown sequence {seq}"))?;
        ensure!(
            n <= st.len,
            InvalidArgument,
            "cannot snapshot {n} tokens: sequence {seq} only holds {}",
            st.len
        );
        let hd = self.config.head_dim;
        let kv_shadow = st
            .kv_shadow
            .iter()
            .map(|rows| rows[..n * hd].to_vec())
            .collect();
        let indexer_k = st.indexer_k.iter().map(|s| s.parts()).collect();
        // The SWA rings hold the *newest* rows, so a prefix shorter than
        // the live sequence must roll the rings back to length `n` (the
        // same primitive `rollback_seq` uses).
        let mut rings = st.rings.clone();
        if n < st.len {
            for r in &mut rings {
                r.rollback(st.len - n)?;
            }
        }
        Ok(PrefixState {
            len: n,
            kv_shadow,
            indexer_k,
            rings,
        })
    }

    /// Restores a snapshotted prefix into `seq` (which must hold no
    /// tokens): rebuilds the per-layer paged cache rows by re-appending
    /// the shadow rows (deterministic re-quantization — the restored
    /// cache is bit-identical to a cold prefill of the same tokens),
    /// then installs the indexer rows, the SWA rings and the length.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `seq` is not empty or the
    /// snapshot's geometry disagrees with the model configuration;
    /// cache-capacity errors on append.
    pub fn restore_prefix(&mut self, seq: u32, snap: &PrefixState) -> Result<()> {
        let cfg = &self.config;
        let n = snap.len;
        ensure!(
            self.seqs.get(&seq).map(|s| s.len).unwrap_or(0) == 0,
            InvalidArgument,
            "restore_prefix needs an empty sequence (seq {seq} holds tokens)"
        );
        ensure!(
            snap.kv_shadow.len() == cfg.loop_spec.n_virtual(cfg.n_self_layers)
                && snap.indexer_k.len() == cfg.loop_spec.n_virtual(cfg.n_self_layers)
                && snap.rings.len() == cfg.n_cross_layers,
            InvalidArgument,
            "prefix snapshot geometry disagrees with the model config"
        );
        let hd = cfg.head_dim;
        let mut st = SeqState::new(cfg);
        for l in 0..cfg.loop_spec.n_virtual(cfg.n_self_layers) {
            ensure!(
                snap.kv_shadow[l].len() == n * hd,
                InvalidArgument,
                "prefix snapshot row lengths disagree with the model config"
            );
            let cache = &mut self.self_caches[l];
            for pos in 0..n {
                let row = &snap.kv_shadow[l][pos * hd..(pos + 1) * hd];
                cache.append(seq, row)?;
            }
            st.kv_shadow[l] = snap.kv_shadow[l].clone();
            // Rebuild the incremental indexer key state with the model
            // geometry in hand (the full semantic validation of the
            // parts happens inside `from_parts`).
            let p = &snap.indexer_k[l];
            st.indexer_k[l] = deepinfer_dsa::IndexerKeyState::from_parts(
                p.raw.clone(),
                p.normed.clone(),
                p.quantized.clone(),
                p.cfeat.clone(),
                cfg.dsa.num_heads,
                cfg.dsa.head_dim,
                cfg.dsa.quant_block,
                cfg.dsa.conv_kernels.iter().copied().max().unwrap_or(1),
            )
            .map_err(|e| {
                Error::invalid(format!(
                    "layer {l}: prefix snapshot indexer state disagrees with the config: {e}"
                ))
            })?;
        }
        st.rings = snap.rings.clone();
        st.len = n;
        self.seqs.insert(seq, st);
        Ok(())
    }

    /// Resolves the vocabulary byte table for structured outputs: the
    /// attached table, or the byte-level fallback for 256-entry
    /// vocabularies.
    pub(crate) fn resolve_vocab_bytes(&self, eos_id: u32) -> Result<Vec<Vec<u8>>> {
        if let Some(vb) = &self.vocab_bytes {
            ensure!(
                vb.len() == self.config.vocab_size,
                InvalidArgument,
                "attached vocab byte table has {} entries but the model vocab is {}",
                vb.len(),
                self.config.vocab_size
            );
            return Ok(vb.clone());
        }
        ensure!(
            self.config.vocab_size == 256,
            InvalidArgument,
            "structured outputs need a vocabulary byte table: call \
             DeepSeekModel::set_vocab_bytes (or vocab_bytes_from_tokenizer)"
        );
        let mut vb: Vec<Vec<u8>> = (0..256u32).map(|t| vec![t as u8]).collect();
        vb[eos_id as usize] = Vec::new();
        Ok(vb)
    }
}

/// One self-decoder layer forward (MLA + DSA + MoE) over `s` tokens
/// starting at absolute position `pos0`.
fn self_layer_forward(
    cfg: &ModelConfig,
    mode: &LayerMode,
    w: &SelfLayerWeights,
    cache: &mut MlaPagedCache,
    k_rows: &mut deepinfer_dsa::IndexerKeyState,
    kv_shadow: &mut Vec<f32>,
    seq: u32,
    h_in: &[f32],
    s: usize,
    pos0: usize,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let hd = cfg.head_dim;
    let latent = hd - cfg.rope_dim;
    let rope = &w.mla.rope;

    // 1. Pre-attention RMSNorm.
    let mut x = h_in.to_vec();
    for i in 0..s {
        rmsnorm(
            &mut x[i * hidden..(i + 1) * hidden],
            &w.attn_norm,
            cfg.rms_eps,
        );
    }

    // 2. KV projection (latent slice normed inside), rope, cache append.
    let mut kv = zeros(s * hd)?;
    w.mla.project_kv(&x, s, &mut kv)?;
    let kv_positions: Vec<u32> = (pos0..pos0 + s).map(|p| p as u32).collect();
    rope.apply_at(&kv_positions, &mut kv, hd, latent)?;
    for i in 0..s {
        let row = kv[i * hd..(i + 1) * hd].to_vec();
        cache.append(seq, &row)?;
        kv_shadow.extend_from_slice(&row);
    }
    // DSA indexer key side — the A2-incremental path: only the selection
    // modes accumulate indexer state (Full/Swa layers skip both the
    // indexer cost and the per-layer key-side memory). Each new token's
    // row is projected through the layer's `wk` ONCE and appended in its
    // materialized forms (per-head norm, quantized complete blocks,
    // conv features) — bit-identical to re-deriving the whole history
    // per call, at O(index_dim) per token instead of
    // O(total x index_dim x hidden) per step.
    if mode.is_indexed() {
        let index_dim = cfg.dsa.num_heads * cfg.dsa.head_dim;
        let mut rows = Vec::with_capacity(s * index_dim);
        deepinfer_dsa::project_k_rows_append(&w.indexer.wk, h_in, s, hidden, index_dim, &mut rows)?;
        let gain = deepinfer_dsa::conv_norm_gain_from_wk(&w.indexer.wk, index_dim, hidden);
        for i in 0..s {
            k_rows.append(
                &rows[i * index_dim..(i + 1) * index_dim],
                &w.indexer.conv_weights,
                &gain,
            )?;
        }
    }

    // 3. Q projection + rope on each head's rope slice.
    let mut q = zeros(s * cfg.n_heads * hd)?;
    w.mla.project_q(&x, s, &mut q)?;
    let q_positions: Vec<u32> = (0..s * cfg.n_heads)
        .map(|r| (pos0 + r / cfg.n_heads) as u32)
        .collect();
    rope.apply_at(&q_positions, &mut q, hd, latent)?;

    // 4. CSA2 layer-mode selection (A1). Full/Swa skip the indexer
    //    entirely; the selection modes go through the A2 TopKIndexer
    //    seam's INCREMENTAL twin with the layer's blend exponent (the
    //    key rows are pre-projected above) and select through
    //    `mode_select`. The mscale rule (a real semantic decision): the
    //    selection modes use `mscale(k_l)` with the LAYER's own k;
    //    Full/Swa use the raw `sm_scale` — never a global mscale across
    //    mixed modes.
    let total = pos0 + s;
    let mix_exponent = if matches!(mode, LayerMode::Cascade { .. }) {
        deepinfer_dsa::CASCADE_MIX_EXPONENT
    } else {
        1.0
    };
    let sel = match mode {
        LayerMode::Full | LayerMode::Swa { .. } => {
            deepinfer_dsa::mode_select(mode, &[], s, total, &cfg.dsa)?
        }
        LayerMode::Dsa { .. } | LayerMode::Cascade { .. } | LayerMode::Moba { .. } => {
            let scores = deepinfer_dsa::TopKIndexer::scores_ex_prepared(
                &w.indexer,
                &cfg.dsa,
                h_in,
                k_rows,
                s,
                mix_exponent,
            )?;
            deepinfer_dsa::mode_select(mode, &scores, s, total, &cfg.dsa)?
        }
    };
    let topk = sel.len() / s;
    ensure!(
        topk >= 1,
        Internal,
        "layer-mode selection produced an empty index set"
    );

    // 5. Sparse attention (mscale folded into the softmax scale, DSA V3.2).
    let mut attn = zeros(s * cfg.n_heads * hd)?;
    let sm_eff = match mode.mscale_k(total) {
        Some(k_l) => cfg.sm_scale() * mscale(k_l),
        None => cfg.sm_scale(),
    };
    if s == 1 {
        let mut phys = vec![-1i32; topk];
        for (t, &v) in sel.iter().enumerate() {
            if v >= 0 {
                phys[t] = cache.physical_index(seq, v as usize)?;
            }
        }
        let mut lse = zeros(cfg.n_heads)?;
        flash_mla_decode(
            &q,
            cache,
            &phys,
            1,
            1,
            topk,
            sm_eff,
            w.mla.attn_sink.as_deref(),
            &mut attn,
            &mut lse,
        )?;
    } else if matches!(mode, LayerMode::Full)
        || matches!(mode, LayerMode::Swa { window } if *window >= total)
    {
        // A1: the Full prefill arm — the mla crate's dense causal kernel
        // (no selection gather; plain sm_scale, no mscale). A Swa layer
        // whose window covers the whole sequence reads the same causal
        // rows, so it takes the same dense arm: bit-identical to Full
        // (and cheaper than the gather-driven sparse prefill).
        let mut kv_all = zeros(total * hd)?;
        for p in 0..total {
            let phys = cache.physical_index(seq, p)?;
            let row = cache.row_f32(phys)?;
            kv_all[p * hd..(p + 1) * hd].copy_from_slice(&row);
        }
        flash_mla_dense_prefill(
            &q,
            &kv_all,
            s,
            cfg.n_heads,
            hd,
            total,
            pos0,
            sm_eff,
            &mut attn,
        )?;
    } else {
        let mut kv_all = zeros(total * hd)?;
        for p in 0..total {
            let phys = cache.physical_index(seq, p)?;
            let row = cache.row_f32(phys)?;
            kv_all[p * hd..(p + 1) * hd].copy_from_slice(&row);
        }
        let (out, _max_logits, _lse) = flash_mla_sparse_prefill(
            &q,
            &kv_all,
            &sel,
            s,
            cfg.n_heads,
            hd,
            total,
            topk,
            sm_eff,
            w.mla.attn_sink.as_deref(),
            None,
        )?;
        attn.copy_from_slice(&out);
    }

    // 6. O-RoPE conjugate + output projection + residual.
    o_rope_conjugate(rope, &q_positions, &mut attn, s * cfg.n_heads, hd)?;
    let mut proj = zeros(s * hidden)?;
    w.mla.project_o(&attn, s, &mut proj)?;
    let mut h_out = h_in.to_vec();
    for (o, p) in h_out.iter_mut().zip(proj.iter()) {
        *o += p;
    }

    // 7. Pre-FFN norm + local MoE (no expert parallelism on the CPU path)
    //    + residual.
    let mut x2 = h_out.clone();
    for i in 0..s {
        rmsnorm(
            &mut x2[i * hidden..(i + 1) * hidden],
            &w.ffn_norm,
            cfg.rms_eps,
        );
    }
    let moe_out = deepinfer_moe::moe_forward(&w.moe, &cfg.moe, &x2, s)?;
    for (o, m) in h_out.iter_mut().zip(moe_out.iter()) {
        *o += m;
    }
    Ok(h_out)
}

/// One cross-decoder layer forward: SWA local self-attention + dense
/// cross-attention into the last self-decoder layer's KV cache, summed,
/// then the MoE FFN.
fn cross_layer_forward(
    cfg: &ModelConfig,
    w: &CrossLayerWeights,
    rope: &Rope,
    self_cache: &MlaPagedCache,
    ring: &mut SwaRingCache,
    seq: u32,
    h_in: &[f32],
    s: usize,
    pos0: usize,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let hd = cfg.head_dim;
    let latent = hd - cfg.rope_dim;
    let total = pos0 + s;

    // 1. Pre-attention RMSNorm (the ring stores the normed rows).
    let mut x = h_in.to_vec();
    for i in 0..s {
        rmsnorm(
            &mut x[i * hidden..(i + 1) * hidden],
            &w.attn_norm,
            cfg.rms_eps,
        );
    }

    // 2. SWA local self-attention over the ring.
    for i in 0..s {
        ring.push(&x[i * hidden..(i + 1) * hidden])?;
    }
    let rows = ring.window_rows();
    let n = rows.len();
    let start = ring.start_position(total - 1);
    let kv_positions: Vec<usize> = (start..start + n).collect();
    let kv_flat: Vec<f32> = rows.concat();
    let swa_out = swa_attention(
        &x,
        &kv_flat,
        &kv_positions,
        pos0,
        s,
        1,
        hidden,
        cfg.swa_window,
        1.0 / (hidden as f32).sqrt(),
    )?;

    // 3. Cross-attention: q from the layer's own projection, keys/values
    //    from the self-decoder's (last layer) KV cache, dense over the
    //    most recent `cross_attn_window` positions (documented cap).
    let qhd = cfg.n_heads * hd;
    let mut q = zeros(s * qhd)?;
    for i in 0..s {
        matvec_into(
            &w.q_proj,
            &x[i * hidden..(i + 1) * hidden],
            qhd,
            hidden,
            &mut q[i * qhd..(i + 1) * qhd],
        )?;
    }
    let q_positions: Vec<u32> = (0..s * cfg.n_heads)
        .map(|r| (pos0 + r / cfg.n_heads) as u32)
        .collect();
    rope.apply_at(&q_positions, &mut q, hd, latent)?;

    let lo = total.saturating_sub(cfg.cross_attn_window);
    let nkeys = total - lo;
    let mut kv_keys = zeros(nkeys * hd)?;
    for (j, p) in (lo..total).enumerate() {
        let phys = self_cache.physical_index(seq, p)?;
        let row = self_cache.row_f32(phys)?;
        kv_keys[j * hd..(j + 1) * hd].copy_from_slice(&row);
    }
    let key_positions: Vec<usize> = (lo..total).collect();
    let q_pos_usize: Vec<usize> = (0..s).map(|i| pos0 + i).collect();
    let mut attn = zeros(s * qhd)?;
    cross_attention_dense(
        &q,
        &kv_keys,
        &key_positions,
        &q_pos_usize,
        cfg.n_heads,
        hd,
        cfg.sm_scale(),
        &mut attn,
    )?;
    o_rope_conjugate(rope, &q_positions, &mut attn, s * cfg.n_heads, hd)?;

    let mut proj = zeros(s * hidden)?;
    for i in 0..s {
        matvec_into(
            &w.o_proj,
            &attn[i * qhd..(i + 1) * qhd],
            hidden,
            qhd,
            &mut proj[i * hidden..(i + 1) * hidden],
        )?;
    }

    // 4. Sum the two attention outputs, add the residual.
    let mut h_out = h_in.to_vec();
    for i in 0..s * hidden {
        h_out[i] += proj[i] + swa_out[i];
    }

    // 5. Pre-FFN norm + MoE + residual.
    let mut x2 = h_out.clone();
    for i in 0..s {
        rmsnorm(
            &mut x2[i * hidden..(i + 1) * hidden],
            &w.ffn_norm,
            cfg.rms_eps,
        );
    }
    let moe_out = deepinfer_moe::moe_forward(&w.moe, &cfg.moe, &x2, s)?;
    for (o, m) in h_out.iter_mut().zip(moe_out.iter()) {
        *o += m;
    }
    Ok(h_out)
}

/// Dense causal attention of `q [s, h, d]` rows against `kv [n, d]` rows
/// at absolute `key_positions` / `q_positions` (per-query causal mask:
/// key `j` is visible to query `i` iff `key_positions[j] <= q_positions[i]`).
/// Two-pass max-subtracted softmax, ascending key order — deterministic.
fn cross_attention_dense(
    q: &[f32],
    kv: &[f32],
    key_positions: &[usize],
    q_positions: &[usize],
    h: usize,
    d: usize,
    sm_scale: f32,
    out: &mut [f32],
) -> Result<()> {
    let s = q_positions.len();
    let n = key_positions.len();
    let q_len = s
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .ok_or_else(|| Error::DimensionMismatch("s*h*d overflows".into()))?;
    ensure!(
        q.len() == q_len,
        DimensionMismatch,
        "q has {} elems, expected s*h*d = {q_len}",
        q.len()
    );
    let kv_len = n
        .checked_mul(d)
        .ok_or_else(|| Error::DimensionMismatch("n*d overflows".into()))?;
    ensure!(
        kv.len() == kv_len,
        DimensionMismatch,
        "kv has {} elems, expected n*d = {kv_len}",
        kv.len()
    );
    ensure!(
        out.len() == q.len(),
        DimensionMismatch,
        "out has {} elems, expected {}",
        out.len(),
        q.len()
    );
    let mut acc = vec![0.0f32; d];
    for i in 0..s {
        let qpos = q_positions[i];
        for hh in 0..h {
            let qrow = &q[(i * h + hh) * d..(i * h + hh + 1) * d];
            let orow = &mut out[(i * h + hh) * d..(i * h + hh + 1) * d];
            // Pass 1: max of the scaled scores over the causal window.
            let mut max = f32::NEG_INFINITY;
            for (j, &kp) in key_positions.iter().enumerate() {
                if kp > qpos {
                    continue;
                }
                let score = dot(qrow, &kv[j * d..(j + 1) * d]) * sm_scale;
                if score > max {
                    max = score;
                }
            }
            if max == f32::NEG_INFINITY {
                orow.fill(0.0);
                continue;
            }
            // Pass 2: softmax weights and the weighted KV sum.
            let mut sum = 0.0f32;
            acc.iter_mut().for_each(|a| *a = 0.0);
            for (j, &kp) in key_positions.iter().enumerate() {
                if kp > qpos {
                    continue;
                }
                let score = dot(qrow, &kv[j * d..(j + 1) * d]) * sm_scale;
                let wgt = (score - max).exp();
                sum += wgt;
                let krow = &kv[j * d..(j + 1) * d];
                for (a, k) in acc.iter_mut().zip(krow.iter()) {
                    *a += wgt * k;
                }
            }
            let inv = 1.0 / sum;
            for (o, a) in orow.iter_mut().zip(acc.iter()) {
                *o = a * inv;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model(seed: u64) -> DeepSeekModel {
        DeepSeekModel::random_init(&ModelConfig::v41_tiny(), seed).unwrap()
    }

    #[test]
    fn prefill_decode_cache_growth() {
        let mut m = tiny_model(42);
        let prompt: Vec<u32> = (0..4u32).map(|t| (t * 37) % 250).collect();
        let logits = m.prefill(7, &prompt).unwrap();
        assert_eq!(logits.len(), 256);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(m.seq_len(7), 4);
        assert_eq!(m.total_cached_tokens(), 4);
        for l in 0..m.config.n_self_layers {
            assert_eq!(m.self_caches[l].seq_len(7), 4);
        }
        for _ in 0..3 {
            m.decode_step(7, 200).unwrap();
        }
        assert_eq!(m.seq_len(7), 7);
        assert_eq!(m.total_cached_tokens(), 7);
        // Unknown sequences read as empty.
        assert_eq!(m.seq_len(999), 0);
    }

    #[test]
    fn reset_clears_state() {
        let mut m = tiny_model(42);
        m.prefill(0, &[1, 2, 3]).unwrap();
        m.decode_step(0, 4).unwrap();
        assert_eq!(m.seq_len(0), 4);
        m.reset();
        assert_eq!(m.seq_len(0), 0);
        assert_eq!(m.total_cached_tokens(), 0);
        // The model is usable again and independent of the old state.
        let a = m.prefill(0, &[1, 2, 3]).unwrap();
        let mut fresh = tiny_model(42);
        let b = fresh.prefill(0, &[1, 2, 3]).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn prefill_validates_inputs() {
        let mut m = tiny_model(42);
        assert!(m.prefill(0, &[]).is_err());
        assert!(m.prefill(0, &[256]).is_err()); // vocab
        assert!(m.decode_step(0, 999).is_err()); // vocab
                                                 // Position bound: max_position_embeddings = 256.
        let long: Vec<u32> = vec![1; 250];
        m.prefill(0, &long).unwrap();
        for _ in 0..6 {
            m.decode_step(0, 1).unwrap(); // 251..=256
        }
        assert!(m.decode_step(0, 1).is_err()); // 257 > 256
    }

    #[test]
    fn forward_is_bit_deterministic() {
        let prompt: Vec<u32> = (0..6u32).map(|t| (t * 61) % 256).collect();
        let mut a = tiny_model(7);
        let mut b = tiny_model(7);
        let la = a.prefill(0, &prompt).unwrap();
        let lb = b.prefill(0, &prompt).unwrap();
        assert_eq!(la, lb);
        let mut ta = 5u32;
        let mut tb = 5u32;
        for _ in 0..4 {
            let xa = a.decode_step(0, ta).unwrap();
            let xb = b.decode_step(0, tb).unwrap();
            assert_eq!(xa, xb);
            ta = deepinfer_core::math::argmax(&xa).unwrap() as u32;
            tb = deepinfer_core::math::argmax(&xb).unwrap() as u32;
            assert_eq!(ta, tb);
        }
        // Different seeds differ.
        let mut c = tiny_model(8);
        assert_ne!(c.prefill(0, &prompt).unwrap(), la);
    }

    #[test]
    fn verify_tokens_rows_match_sequential_decodes() {
        // The spec-decode correctness core: one chunked multi-position
        // forward must produce exactly the logit rows the sequential
        // single-token decodes produce, for every position.
        let prompt: Vec<u32> = (0..6u32).map(|t| (t * 23) % 256).collect();
        let mut chunked = tiny_model(5);
        let mut seq = tiny_model(5);
        chunked.prefill(1, &prompt).unwrap();
        seq.prefill(1, &prompt).unwrap();
        let drafts = [140u32, 12, 201, 7];
        let rows = chunked.verify_tokens(1, &drafts).unwrap();
        assert_eq!(rows.len(), drafts.len());
        for (j, &d) in drafts.iter().enumerate() {
            let expect = seq.decode_step(1, d).unwrap();
            assert_eq!(
                rows[j], expect,
                "verify row {j} must equal the sequential decode logits"
            );
        }
        assert_eq!(chunked.seq_len(1), seq.seq_len(1));
        // A rejected tail rolls back to the exact pre-verify state.
        chunked.rollback_seq(1, drafts.len()).unwrap();
        assert_eq!(chunked.seq_len(1), prompt.len());
        let after = chunked.decode_step(1, 140).unwrap();
        let direct = {
            let mut m = tiny_model(5);
            m.prefill(1, &prompt).unwrap();
            m.decode_step(1, 140).unwrap()
        };
        assert_eq!(after, direct, "rollback must restore the pre-verify state");
        // Empty draft chains are rejected.
        assert!(chunked.verify_tokens(1, &[]).is_err());
    }

    #[test]
    fn prefill_decode_out_expose_hidden_anchor() {
        let mut m = tiny_model(9);
        let out = m.prefill_out(2, &[3, 4, 5]).unwrap();
        assert_eq!(out.logits.len(), m.config.vocab_size);
        assert_eq!(out.hidden.len(), m.config.hidden_size);
        assert!(out.hidden.iter().all(|v| v.is_finite()));
        // The plain paths agree on logits.
        let mut plain = tiny_model(9);
        assert_eq!(plain.prefill(2, &[3, 4, 5]).unwrap(), out.logits);
        let d = m.decode_out(2, 77).unwrap();
        assert_eq!(d.logits, plain.decode_step(2, 77).unwrap());
        assert_eq!(d.hidden.len(), m.config.hidden_size);
    }

    /// L1 mapping goldens: pre = 1, core = 2, K = 2 over 4 stored
    /// self layers executes the virtual sequence
    /// [0 | 1 2 | 1 2 | 3] — the shared weight views and the one
    /// injection boundary (after pass 0, not after the last pass).
    #[test]
    fn loopspec_mapping_goldens() {
        use crate::config::LoopSpec;
        let ls = LoopSpec {
            loop_pre: 1,
            loop_core: 2,
            loop_k: 2,
            input_injection: true,
        };
        assert_eq!(ls.n_virtual(4), 6);
        let stored: Vec<usize> = (0..ls.n_virtual(4)).map(|v| ls.stored_layer(v)).collect();
        assert_eq!(stored, vec![0, 1, 2, 1, 2, 3]);
        let boundaries: Vec<bool> = (0..ls.n_virtual(4))
            .map(|v| ls.injection_boundary(v))
            .collect();
        assert_eq!(
            boundaries,
            vec![false, false, true, false, false, false],
            "one injection boundary after pass 0 only"
        );
        // Without injection (or K < 2), no boundaries anywhere.
        let ls_noinj = LoopSpec {
            input_injection: false,
            ..ls
        };
        assert!((0..ls.n_virtual(4)).all(|v| !ls_noinj.injection_boundary(v)));
        // K = 1 is the identity mapping whatever pre/core say.
        let ls_k1 = LoopSpec { loop_k: 1, ..ls };
        assert_eq!(ls_k1.n_virtual(4), 4);
        let k1_stored: Vec<usize> = (0..4).map(|v| ls_k1.stored_layer(v)).collect();
        assert_eq!(k1_stored, vec![0, 1, 2, 3]);
    }

    /// L1: a K = 1 loop spec over any pre/core partition executes the
    /// plain stack — bit-identical forwards to a loopless model of the
    /// same seed.
    #[test]
    fn loop_k1_is_bit_identical_to_plain() {
        let mut plain_cfg = ModelConfig::v41_tiny();
        plain_cfg.loop_spec = crate::config::LoopSpec::default();
        let mut looped_cfg = ModelConfig::v41_tiny();
        looped_cfg.loop_spec = crate::config::LoopSpec {
            loop_pre: 1,
            loop_core: 1,
            loop_k: 1,
            input_injection: true,
        };
        let mut a = DeepSeekModel::random_init(&plain_cfg, 77).unwrap();
        let mut b = DeepSeekModel::random_init(&looped_cfg, 77).unwrap();
        let prompt = vec![1u32, 2, 3];
        let la = a.prefill(0, &prompt).unwrap();
        let lb = b.prefill(0, &prompt).unwrap();
        assert_eq!(la, lb);
        for tok in [4u32, 5, 6] {
            let ra = a.decode_step(0, tok).unwrap();
            let rb = b.decode_step(0, tok).unwrap();
            assert_eq!(ra, rb);
        }
    }

    /// THE L1 golden: a looped model (pre 1, core 1, K 2 — 3 virtual
    /// self layers over the tiny config's 2 stored) is bit-identical to
    /// the UNROLLED reference: a plain 3-self-layer model whose stored
    /// layers are the looped model's weights with the core duplicated,
    /// every step of a prefill + decode chain.
    #[test]
    fn looped_k2_matches_the_unrolled_reference() {
        use crate::config::LoopSpec;
        use deepinfer_dsa::LayerPlan;
        let looped_cfg = ModelConfig {
            loop_spec: LoopSpec {
                loop_pre: 1,
                loop_core: 1,
                loop_k: 2,
                input_injection: false,
            },
            // One mode per VIRTUAL layer: pre + 2 x core = 3.
            layer_plan: LayerPlan::all_dsa(8, 3),
            ..ModelConfig::v41_tiny()
        };
        let unrolled_cfg = ModelConfig {
            n_self_layers: 3,
            n_layers: 3 + ModelConfig::v41_tiny().n_cross_layers,
            loop_spec: LoopSpec::default(),
            layer_plan: LayerPlan::all_dsa(8, 3),
            ..ModelConfig::v41_tiny()
        };

        let looped = DeepSeekModel::random_init(&looped_cfg, 101).unwrap();
        let mut unrolled = DeepSeekModel::random_init(&unrolled_cfg, 101).unwrap();
        // Unroll the weights: [l0 | l1 | l1'] — the core duplicated as
        // a shared weight view materialized once.
        let stored = &looped.weights.self_layers;
        unrolled.weights.self_layers =
            vec![stored[0].clone(), stored[1].clone(), stored[1].clone()];
        // Everything else identical.
        unrolled.weights.embed = looped.weights.embed.clone();
        unrolled.weights.final_norm = looped.weights.final_norm.clone();
        unrolled.weights.lm_head = looped.weights.lm_head.clone();
        unrolled.weights.cross_layers = looped.weights.cross_layers.clone();
        unrolled.weights.mtp = looped.weights.mtp.clone();
        unrolled.weights.block_drafter = looped.weights.block_drafter.clone();

        let mut a = looped;
        let prompt = vec![2u32, 5, 9, 1];
        let la = a.prefill(0, &prompt).unwrap();
        let lb = unrolled.prefill(0, &prompt).unwrap();
        assert_eq!(la, lb, "looped prefill must equal the unrolled reference");
        for tok in [3u32, 7, 8, 4] {
            let ra = a.decode_step(0, tok).unwrap();
            let rb = unrolled.decode_step(0, tok).unwrap();
            assert_eq!(ra, rb, "looped decode must match after {tok}");
        }
        // The looped model ran 3 virtual cache planes, exactly like the
        // unrolled reference's 3 stored layers.
        assert_eq!(a.self_caches.len(), 3);
        assert_eq!(a.self_caches.len(), unrolled.self_caches.len());
    }

    /// Input injection (the fidelity flag) changes the pass-2 forward
    /// and stays deterministic.
    #[test]
    fn input_injection_changes_the_forward_deterministically() {
        use crate::config::LoopSpec;
        use deepinfer_dsa::LayerPlan;
        let mk = |inj: bool| {
            let cfg = ModelConfig {
                loop_spec: LoopSpec {
                    loop_pre: 1,
                    loop_core: 1,
                    loop_k: 2,
                    input_injection: inj,
                },
                layer_plan: LayerPlan::all_dsa(8, 3),
                ..ModelConfig::v41_tiny()
            };
            let mut m = DeepSeekModel::random_init(&cfg, 55).unwrap();
            let l = m.prefill(0, &[1, 2, 3]).unwrap();
            let r = m.decode_step(0, 4).unwrap();
            (l, r)
        };
        let (l0, r0) = mk(false);
        let (l1, r1) = mk(true);
        assert_ne!(l0, l1, "injection runs on every forward (prefill included)");
        assert_ne!(r0, r1, "injection must change the decode forward");
        // Determinism: the same flag twice is bit-identical.
        let (la, ra) = mk(true);
        let (lb, rb) = mk(true);
        assert_eq!((la, ra), (lb, rb));
    }

    #[test]
    fn draft_step_matches_the_mtp_module() {
        // The runtime draft step must equal the mtp crate's concrete
        // draft network on the same weights — the offline DSpark loop
        // and the serving spec path share it.
        let mut m = tiny_model(13);
        assert!(m.has_mtp(), "v41_tiny must carry MTP weights");
        let hidden: Vec<f32> = (0..m.config.hidden_size)
            .map(|i| (i as f32 * 0.11) - 0.5)
            .collect();
        let a = m.draft_step(30, &hidden).unwrap();
        let b = m.draft_step(30, &hidden).unwrap();
        assert_eq!(a.token, b.token);
        assert_eq!(a.logits, b.logits, "draft_step must be deterministic");
        assert!((a.token as usize) < m.config.vocab_size);
        assert!(a.confidence > 0.0 && a.confidence <= 1.0 + 1e-5);
        // Validation.
        assert!(m.draft_step(256, &hidden).is_err(), "token == vocab");
        assert!(m
            .draft_step(0, &hidden[..m.config.hidden_size - 1])
            .is_err());
    }

    #[test]
    fn free_seq_with_page_recycling_roundtrip() {
        // free_seq must leave the slot exactly as cold: same logits on a
        // re-prefill (the truncate-based teardown keeps this contract).
        let prompt: Vec<u32> = (0..7u32).map(|t| (t * 29) % 256).collect();
        let mut m = tiny_model(21);
        m.prefill(3, &prompt).unwrap();
        m.decode_step(3, 99).unwrap();
        m.decode_step(3, 98).unwrap();
        m.free_seq(3).unwrap();
        assert_eq!(m.seq_len(3), 0);
        let re = m.prefill(3, &prompt).unwrap();
        let cold = tiny_model(21).prefill(3, &prompt).unwrap();
        assert_eq!(re, cold, "re-prefill after free must match a cold start");
        // free_seq on an unknown sequence is a no-op.
        m.free_seq(777).unwrap();
    }

    #[test]
    fn rollback_restores_exact_state() {
        // Appending 3 tokens then rolling back 2 must equal appending 1:
        // the next decode after rollback reproduces the pre-rollback
        // logits bit-for-bit.
        let prompt: Vec<u32> = (0..5u32).map(|t| (t * 17) % 256).collect();
        let mut m = tiny_model(3);
        m.prefill(0, &prompt).unwrap();
        let l1 = m.decode_step(0, 11).unwrap();
        let l2 = m.decode_step(0, 12).unwrap();
        let l3 = m.decode_step(0, 13).unwrap();
        assert_eq!(m.seq_len(0), 8);
        m.rollback_seq(0, 2).unwrap();
        assert_eq!(m.seq_len(0), 6);
        let after = m.decode_step(0, 12).unwrap();
        assert_eq!(after, l2, "rollback must restore the exact state");
        assert_ne!(l1, l3);
        // Rolling back more than stored is an error; state is preserved.
        assert!(m.rollback_seq(0, 100).is_err());
        assert_eq!(m.seq_len(0), 7);
        // Rolling back the whole sequence empties it.
        m.rollback_seq(0, 7).unwrap();
        assert_eq!(m.seq_len(0), 0);
        assert!(m.rollback_seq(0, 1).is_err());
    }

    #[test]
    fn prefix_snapshot_restore_is_bit_identical() {
        // The prefix-cache contract: restore + suffix prefill must equal
        // a cold prefill of the prefix + the same suffix prefill,
        // bit-for-bit, and subsequent decodes must stay identical too.
        // (Comparing against a single unchunked prefill of the whole
        // prompt would be wrong: the CPU multi-token kernel is not
        // chunk-invariant — the DSA indexer's chunk-relative
        // quantization — which is exactly why the comparison pins the
        // chunk boundary.)
        let prompt: Vec<u32> = (0..9u32).map(|t| (t * 31) % 256).collect();
        let mut m = tiny_model(5);
        let cold_prefix = m.prefill(0, &prompt[..6]).unwrap();
        let snap = m.snapshot_prefix(0, 6).unwrap();
        assert_eq!(snap.len, 6);
        // Restore into a fresh sequence of the SAME model (page pools
        // shared, rows re-appended) and prefill only the suffix.
        m.restore_prefix(1, &snap).unwrap();
        assert_eq!(m.seq_len(1), 6);
        let warm = m.prefill(1, &prompt[6..]).unwrap();
        let cold = {
            let mut m2 = tiny_model(5);
            let p = m2.prefill(0, &prompt[..6]).unwrap();
            assert_eq!(p, cold_prefix, "determinism");
            m2.prefill(0, &prompt[6..]).unwrap()
        };
        assert_eq!(warm, cold, "restored suffix prefill must match cold logits");
        // Bring seq 0 to the same 9-token state, then verify subsequent
        // decodes stay identical.
        m.prefill(0, &prompt[6..]).unwrap();
        for k in 0..4u32 {
            let a = m.decode_step(0, 40 + k).unwrap();
            let b = m.decode_step(1, 40 + k).unwrap();
            assert_eq!(a, b, "decode {k} diverges after a restored prefill");
        }
    }

    #[test]
    fn prefix_snapshot_of_head_and_validation() {
        let prompt: Vec<u32> = (0..6u32).map(|t| (t * 13) % 256).collect();
        let mut m = tiny_model(9);
        m.prefill(2, &prompt).unwrap();
        // Validation first (before any decode grows the sequence):
        // over-long snapshot, restore into a non-empty seq.
        assert!(m.snapshot_prefix(2, 7).is_err());
        assert!(m.snapshot_prefix(99, 1).is_err(), "unknown sequence");
        // Head snapshot (n == len) keeps the rings as they are.
        let head = m.snapshot_prefix(2, 6).unwrap();
        assert!(
            m.restore_prefix(2, &head).is_err(),
            "restore into a non-empty sequence"
        );
        m.restore_prefix(3, &head).unwrap();
        assert_eq!(m.seq_len(3), 6);
        let a = m.decode_step(2, 7).unwrap();
        let b = m.decode_step(3, 7).unwrap();
        assert_eq!(a, b, "head snapshot must restore exactly");
        // A snapshot from another geometry is rejected.
        let bad = PrefixState {
            len: 1,
            kv_shadow: vec![vec![0.0; 7]],
            indexer_k: vec![deepinfer_dsa::IndexerKeyParts::default(); 2],
            rings: Vec::new(),
        };
        assert!(m.restore_prefix(4, &bad).is_err());
        // Zero-length snapshot restores as a no-op.
        let zero = m.snapshot_prefix(2, 0).unwrap();
        m.restore_prefix(5, &zero).unwrap();
        assert_eq!(m.seq_len(5), 0);
    }

    #[test]
    fn cross_attention_dense_is_causal_and_normalized() {
        // 1 head, d = 2; keys at positions [0, 1, 2], queries at [1, 2].
        let q = vec![1.0, 0.0, 1.0, 0.0];
        let kv = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut out = vec![0.0f32; 4];
        cross_attention_dense(&q, &kv, &[0, 1, 2], &[1, 2], 1, 2, 1.0, &mut out).unwrap();
        // Query at pos 1 sees keys 0 (score 1) and 1 (score 0):
        // weights [e/(e+1), 1/(e+1)] over rows [1,0] and [0,1].
        let e = std::f32::consts::E;
        assert!((out[0] - e / (e + 1.0)).abs() < 1e-5);
        assert!((out[1] - 1.0 / (e + 1.0)).abs() < 1e-5);
        // Query at pos 2 sees keys 0,1,2 (scores 1, 0, 1): weights
        // [p, w, p] with p = e/(2e+1), w = 1/(2e+1).
        let p = e / (2.0 * e + 1.0);
        let w = 1.0 / (2.0 * e + 1.0);
        assert!((out[2] - 2.0 * p).abs() < 1e-5);
        assert!((out[3] - (w + p)).abs() < 1e-5);
        // A query with no visible keys produces a zero row.
        let mut z = vec![0.0f32; 2];
        cross_attention_dense(&q[..2], &kv[2..], &[1, 2], &[0], 1, 2, 1.0, &mut z).unwrap();
        assert_eq!(z, vec![0.0f32; 2]);
        // Shape validation.
        assert!(cross_attention_dense(&q, &kv, &[0, 1, 2], &[1, 2], 1, 3, 1.0, &mut out).is_err());
    }

    /// A1 (CSA2) battery entry 1: the default plan is bit-identical to the
    /// explicitly-parsed all-Dsa plan, and both match the pre-CSA2
    /// behavior's shape contract (topk from the indexer config).
    #[test]
    fn default_layer_plan_is_bit_identical_to_all_dsa() {
        use deepinfer_dsa::{LayerMode, LayerPlan};
        let mut a = tiny_model(31);
        let mut b = tiny_model(31);
        // Same effective plan, two construction routes.
        assert_eq!(
            a.config.layer_plan,
            LayerPlan::all_dsa(a.config.dsa.topk_tokens, a.config.n_self_layers)
        );
        let prompt = vec![3u32, 9, 5, 1];
        assert_eq!(
            a.prefill(0, &prompt).unwrap(),
            b.prefill(0, &prompt).unwrap()
        );
        for t in [7u32, 2, 8] {
            assert_eq!(a.decode_step(0, t).unwrap(), b.decode_step(0, t).unwrap());
        }
        assert!(a
            .config
            .layer_plan
            .modes
            .iter()
            .all(|m| matches!(m, LayerMode::Dsa { .. })));
    }

    /// A1 battery entry 2: a Full layer is bit-identical to a Swa layer
    /// whose window covers the whole sequence (both read every causal
    /// row, plain sm_scale) — and Full/Swa layers never touch the DSA
    /// indexer (the mode-conditional indexer skip).
    #[test]
    fn full_layer_equals_wide_swa_and_skips_the_indexer() {
        use deepinfer_dsa::LayerMode;
        let mk = |modes: Vec<LayerMode>| {
            let mut cfg = ModelConfig::v41_tiny();
            cfg.layer_plan.modes = modes;
            DeepSeekModel::random_init(&cfg, 63).unwrap()
        };
        let n = ModelConfig::v41_tiny().n_self_layers;
        let mut a = mk(vec![LayerMode::Full; n]);
        let mut b = mk(vec![LayerMode::Swa { window: 512 }; n]); // >= max positions & cross window
        let prompt = vec![4u32, 2, 7, 1];
        // Prefill arms: the Full mode uses the dense causal kernel while
        // Swa uses the sparse kernel with an identity-window index set —
        // different accumulation orders, both causal-exact; not
        // bit-comparable, so pin finiteness here.
        let la = a.prefill(0, &prompt).unwrap();
        let lb = b.prefill(0, &prompt).unwrap();
        assert!(la.iter().all(|v| v.is_finite()));
        assert!(lb.iter().all(|v| v.is_finite()));
        // Decode arms: both modes use `flash_mla_decode` over the SAME
        // all-causal index set with the same plain sm_scale (window
        // covers the whole sequence) — bit-identical by construction.
        for t in [9u32, 5, 3] {
            assert_eq!(
                a.decode_step(0, t).unwrap(),
                b.decode_step(0, t).unwrap(),
                "wide-swa reads every causal row exactly like Full at {t}"
            );
        }
        // The indexer-skip golden: Full/Swa layers never accumulate
        // indexer key rows (the O(total x index_dim) CPU indexer cost and
        // the per-layer key-side memory are both gone).
        for l in 0..a.config.n_self_layers {
            let empty = a.seqs.get(&0).map(|st| st.indexer_k[l].rows() == 0);
            assert_eq!(
                empty,
                Some(true),
                "layer {l} must not accumulate indexer rows"
            );
        }
    }

    /// A1 battery entry 3: a mixed plan (one of each mode) runs, is
    /// deterministic, and rolls back across mode boundaries exactly.
    #[test]
    fn mixed_plan_deterministic_and_rollback_exact() {
        use deepinfer_dsa::LayerMode;
        let mut cfg = ModelConfig::v41_tiny();
        cfg.n_self_layers = 4; // one mode per layer below
        cfg.n_layers = 4 + cfg.n_cross_layers;
        cfg.layer_plan.modes = vec![
            LayerMode::Full,
            LayerMode::Dsa { topk: 8 },
            LayerMode::Swa { window: 512 },
            LayerMode::Cascade { topk: 8 },
        ];
        let mut a = DeepSeekModel::random_init(&cfg, 77).unwrap();
        let mut b = DeepSeekModel::random_init(&cfg, 77).unwrap();
        let prompt = vec![1u32, 6, 2];
        let la = a.prefill(0, &prompt).unwrap();
        let lb = b.prefill(0, &prompt).unwrap();
        assert_eq!(la, lb);
        let mut ta = 5u32;
        let mut tb = 5u32;
        for _ in 0..4 {
            let xa = a.decode_step(0, ta).unwrap();
            let xb = b.decode_step(0, tb).unwrap();
            assert_eq!(xa, xb);
            ta = deepinfer_core::math::argmax(&xa).unwrap() as u32;
            tb = deepinfer_core::math::argmax(&xb).unwrap() as u32;
        }
        // Rollback across the mixed-mode boundary: appending 3 and
        // rolling back 2 then replaying the same 2 tokens must be
        // bit-identical to the original 3-token forward (the MTP
        // rejection contract).
        let s1 = a.decode_step(0, 11).unwrap();
        let s12 = a.decode_step(0, 12).unwrap();
        let s123 = a.decode_step(0, 13).unwrap();
        a.rollback_seq(0, 2).unwrap();
        let replayed = a.decode_step(0, 12).unwrap();
        assert_eq!(replayed, s12, "rollback of 2 then re-append must be exact");
        let replayed2 = a.decode_step(0, 13).unwrap();
        assert_eq!(replayed2, s123, "the full replay chain must be exact");
        assert_ne!(s1, s123);
    }

    /// A1 battery entry 4: the Cascade mode re-weights the gate blend
    /// (conv-primary) — the mixed-mode model differs from the same model
    /// with Dsa layers at the same k, deterministically.
    #[test]
    fn cascade_mode_changes_selection_deterministically() {
        // A hand-crafted flip fixture: at tiny scale the random gates sit
        // near 0.5/0.5, where the exponent only perturbs the blend by
        // ~0.1% and the top-k never flips (verified: 0/256 query-rows over
        // 32 seeds). So the layer-0 indexer is crafted to force the flip:
        // thunder ranks key A over key B, the conv branch ranks B over A,
        // and the gates are extreme (g_thunder ~ 0.011) — the neutral
        // blend is conv-dominant (selects B) while the cascade exponent
        // (gates^0.5) lifts the thunder share above the crossover
        // (selects A). Both selections carry wide margins, so the
        // end-to-end difference is deterministic.
        use deepinfer_dsa::LayerMode;
        let mk = |mode: LayerMode| {
            let mut cfg = ModelConfig::v41_tiny();
            let n = cfg.n_self_layers;
            cfg.dsa.conv_kernels = vec![1]; // single-tap cascade for the craft
            cfg.layer_plan.modes = vec![mode; n];
            let mut m = DeepSeekModel::random_init(&cfg, 55).unwrap();
            // Residual rows: token 0 -> e_1, token 1 -> e_0.
            let h = 64usize;
            for (t, c) in [(0usize, 1usize), (1, 0)] {
                for v in m.weights.embed[t * h..(t + 1) * h].iter_mut() {
                    *v = 0.0;
                }
                m.weights.embed[t * h + c] = 1.0;
            }
            let idx = cfg.dsa.num_heads * cfg.dsa.head_dim; // 16
            let w = &mut m.weights.self_layers[0].indexer;
            // wq: query (token 1 -> e_0) projects to [head0: 1s, head1: 2s].
            for r in 0..idx {
                for c in 0..h {
                    w.wq[r * h + c] = 0.0;
                    w.wk[r * h + c] = 0.0;
                }
                w.wq[r * h] = if r < 8 { 1.0 } else { 2.0 };
            }
            // wk: token 1 -> e_0 projects to key B (head1-aligned);
            //      token 0 -> e_1 projects to key A (head0-aligned).
            for r in 8..idx {
                w.wk[r * h] = 1.0; // col 0 -> head1
            }
            for r in 0..8 {
                w.wk[r * h + 1] = 1.0; // col 1 -> head0
            }
            // Per-query head weights: thunder(A) = 8*25 = 200,
            // thunder(B) = 8*1.25 = 10.
            for v in w.weights_proj.iter_mut() {
                *v = 0.0;
            }
            for r in 0..8 {
                w.weights_proj[r] = 3.125;
            }
            for r in 8..idx {
                w.weights_proj[idx + r] = 0.078_125;
            }
            // Gates: raw_t = -4.5 (g_t ~ 0.011), raw_c = +4.5 (g_c ~ 0.989).
            for v in w.gate_proj.iter_mut() {
                *v = 0.0;
            }
            w.gate_proj[0] = -3.0;
            w.gate_proj[h] = -3.0;
            w.gate_proj[2 * h] = 3.0;
            w.gate_proj[2 * h + h] = 3.0;
            // Single-tap conv with unit weight.
            w.conv_weights = vec![vec![1.0]];
            let l = m.prefill(0, &[0, 1]).unwrap();
            let r = m.decode_step(0, 3).unwrap();
            (l, r)
        };
        let (dl, dr) = mk(LayerMode::Dsa { topk: 1 });
        let (cl, cr) = mk(LayerMode::Cascade { topk: 1 });
        assert_ne!(dl, cl, "the cascade blend must change the forward");
        assert_ne!(dr, cr);
        // Determinism of each mode.
        assert_eq!(mk(LayerMode::Cascade { topk: 1 }), (cl, cr));
        assert_eq!(mk(LayerMode::Dsa { topk: 1 }), (dl, dr));
    }

    /// A1 battery entry 5: a moba study-mode layer runs and stays causal
    /// + deterministic (the study arm is exercised end-to-end).
    #[test]
    fn moba_study_mode_runs_deterministically() {
        use deepinfer_dsa::LayerMode;
        let mut cfg = ModelConfig::v41_tiny();
        cfg.layer_plan.modes = vec![
            LayerMode::Dsa { topk: 8 },
            LayerMode::Moba { blocks: 2, keep: 1 },
        ];
        let mut a = DeepSeekModel::random_init(&cfg, 19).unwrap();
        let mut b = DeepSeekModel::random_init(&cfg, 19).unwrap();
        let prompt = vec![5u32, 1, 9];
        let la = a.prefill(0, &prompt).unwrap();
        let lb = b.prefill(0, &prompt).unwrap();
        assert_eq!(la, lb);
        assert!(la.iter().all(|v| v.is_finite()));
        let r = a.decode_step(0, 4).unwrap();
        assert_eq!(r, b.decode_step(0, 4).unwrap());
    }

    /// A4 battery entry: the parallel draft head attaches and proposes k
    /// valid tokens in one pass; greedy verification accepts/rejects them
    /// through the ordinary path.
    #[test]
    fn parallel_drafter_attaches_and_proposes() {
        use deepinfer_mtp::ParallelDraftHead;
        let mut m = tiny_model(23);
        assert!(!m.has_parallel_drafter());
        let mtp_cfg = deepinfer_mtp::MtpConfig {
            hidden: m.config.hidden_size,
            vocab: m.config.vocab_size,
            draft_len: 4,
        };
        let mut rng = deepinfer_core::rng::Philox::new(0xEA61, 2);
        let head = ParallelDraftHead::from_config(&mtp_cfg, 4, &mut rng);
        m.set_parallel_drafter(head);
        assert!(m.has_parallel_drafter());
        let hidden: Vec<f32> = (0..m.config.hidden_size)
            .map(|i| (i as f32 * 0.09) - 0.4)
            .collect();
        let toks = m.draft_parallel(30, &hidden, 3).unwrap();
        assert_eq!(toks.len(), 3);
        for (j, d) in toks.iter().enumerate() {
            assert!((d.token as usize) < m.config.vocab_size, "head {j}");
            assert!(d.confidence > 0.0 && d.confidence <= 1.0 + 1e-5);
        }
        // Determinism + k bounds.
        let again = m.draft_parallel(30, &hidden, 3).unwrap();
        assert_eq!(
            toks.iter().map(|d| d.token).collect::<Vec<_>>(),
            again.iter().map(|d| d.token).collect::<Vec<_>>()
        );
        assert!(m.draft_parallel(30, &hidden, 0).is_err());
        assert!(m.draft_parallel(30, &hidden, 9).is_err());
    }

    /// A3 battery entry: `hc_streams > 1` is refused by the model
    /// constructor (the honest guard; the readiness lane).
    #[test]
    fn hc_stream_planes_are_refused_at_construction() {
        let mut cfg = ModelConfig::v41_tiny();
        assert_eq!(cfg.hc.n_streams, 1);
        cfg.hc.n_streams = 2;
        assert!(DeepSeekModel::random_init(&cfg, 5).is_err());
    }

    #[test]
    fn vocab_bytes_helpers() {
        let tok = deepinfer_core::tokenizer::ByteTokenizer::new(0).unwrap();
        let vb = DeepSeekModel::vocab_bytes_from_tokenizer(&tok, 0).unwrap();
        assert_eq!(vb.len(), 256);
        assert_eq!(vb[65], vec![b'A']);
        assert!(vb[0].is_empty(), "EOS bytes must be empty");
        let mut m = tiny_model(1);
        assert!(m.vocab_bytes().is_none());
        m.set_vocab_bytes(vb.clone());
        assert_eq!(m.vocab_bytes().unwrap().len(), 256);
        assert_eq!(m.resolve_vocab_bytes(0).unwrap(), vb);
        assert!(DeepSeekModel::vocab_bytes_from_tokenizer(&tok, 256).is_err());
    }
}
