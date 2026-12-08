//! The `qwen4exp` model configuration, parsed (and validated exactly like
//! llama.cpp's `load_arch_hparams`) from a GGUF v3 file's `qwen4exp.*` keys.
//!
//! Every field names the GGUF key it comes from; the validations mirror the
//! reference (`must be greater than zero`, `QSA layers must share one
//! compress ratio`, `only one PLE layer is supported`, the PLE head-range
//! checks, the `full_attention_interval` fallback).

use deepinfer_core::{ensure, Error, Result};
use deepinfer_strata::gguf::{GgufFile, MetaValue};

/// The GGUF architecture string this engine runs.
pub const ARCH: &str = "qwen4exp";

/// Which mixer a layer runs (the hybrid 3:1 pattern).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention` — Gated DeltaNet.
    Recurrent,
    /// `full_attention` — QSA sparse attention with the lightning indexer.
    Full,
}

/// The PLE n-gram hash module: constants and layout, straight from the
/// GGUF metadata (the reference stores 45-bit multipliers as i64).
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    /// The single layer the module sits on (0-based, from `qwen4exp.ple.layers`).
    pub layer: usize,
    /// `qwen4exp.ple.ngram_size` (3: unigram context is the token itself).
    pub ngram: usize,
    /// `qwen4exp.ple.heads_per_ngram` (8 heads per gram level).
    pub heads_per_gram: usize,
    /// `(ngram - 1) * heads_per_gram` — total gathered rows per token (16).
    pub heads: usize,
    /// `qwen4exp.ple.conv_kernel` (4).
    pub conv_kernel: usize,
    /// The n-gram table row width (2048; `embedding_length_per_layer_input`
    /// or the tensor's own `ne[0]`).
    pub head_dim: usize,
    /// `qwen4exp.ple.layer_multipliers` — i64[3], exact.
    pub multipliers: Vec<u64>,
    /// `qwen4exp.ple.head_offsets` — i64[16], absolute row offsets.
    pub offsets: Vec<u64>,
    /// `qwen4exp.ple.head_vocab_sizes` — i64[16], buckets per head.
    pub vocabs: Vec<u64>,
    /// `qwen4exp.ple.eos_token_id` — resets the n-gram window.
    pub eos: u32,
    /// `qwen4exp.ple.image_token_id` (optional stand-in for embd-only batches).
    pub image: Option<u32>,
}

impl PleConfig {
    /// The 16 `(offset, vocab)` head ranges as pairs.
    #[must_use]
    pub fn head_ranges(&self) -> Vec<(u64, u64)> {
        self.offsets.iter().copied().zip(self.vocabs.iter().copied()).collect()
    }
}

/// The full `qwen4exp` hyperparameter set.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    /// `qwen4exp.embedding_length` (2048).
    pub n_embd: usize,
    /// The vocabulary width. Absent in Qwen4 GGUFs (no `qwen4exp.vocab_size`
    /// key) — resolved at load from `output.weight`'s shape.
    pub vocab: usize,
    /// `qwen4exp.block_count` — the trunk layers (40; the MTP block, when
    /// present in the file, is `block_count + 1` layers and is skipped).
    pub n_layer: usize,
    /// `general.file_type`, for logs.
    pub file_type: u32,

    // Hyper-connections (`qwen4exp.hyper_connection.*`).
    /// Stream count (4).
    pub hc: usize,
    /// Low-rank of the hc gate heads (256).
    pub hc_lr: usize,

    // Full attention.
    /// Query heads (16).
    pub n_head: usize,
    /// KV heads (2, GQA 8:1).
    pub n_kv_head: usize,
    /// `qwen4exp.attention.key_length` (256).
    pub head_dim: usize,
    /// Rotary dims: `key_length * partial_rotary_factor` (64 = 32 pairs).
    pub n_rot: usize,
    /// `qwen4exp.rope.freq_base` (1e7).
    pub rope_theta: f32,
    /// `qwen4exp.rope.dimension_sections` — 4 entries (text [11, 11, 10, 0]).
    pub rope_sections: [u32; 4],
    /// `qwen4exp.attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,

    // The hybrid layer pattern.
    /// Per-layer mixer kinds (length `n_layer`).
    pub layers: Vec<LayerKind>,

    // Gated DeltaNet (`qwen4exp.ssm.*` — llama.cpp reuses mamba names).
    /// `ssm.group_count` → number of key heads (16).
    pub k_heads: usize,
    /// `ssm.state_size` → key head dim (128).
    pub k_dim: usize,
    /// `ssm.time_step_rank` → number of value heads (32).
    pub v_heads: usize,
    /// `ssm.state_size` → value head dim (128).
    pub v_dim: usize,
    /// `ssm.inner_size` (4096 = v_heads × v_dim).
    pub d_inner: usize,
    /// `ssm.conv_kernel` (4).
    pub d_conv: usize,

    // The QSA lightning indexer.
    /// `attention.indexer.head_count` (4).
    pub idx_heads: usize,
    /// `attention.indexer.key_length` (128).
    pub idx_dim: usize,
    /// `attention.indexer.top_k` — the budget (2048 selected cells).
    pub idx_topk: usize,
    /// The shared compress ratio (`attention.compress_ratios`, one value
    /// for every QSA layer; 0 on GDN layers).
    pub kpool: usize,

    // MoE.
    /// `qwen4exp.expert_count` (256).
    pub n_expert: usize,
    /// `qwen4exp.expert_used_count` (8).
    pub n_expert_used: usize,
    /// `qwen4exp.expert_feed_forward_length` (512; per-layer array flattened).
    pub n_ff_exp: usize,
    /// `qwen4exp.expert_shared_feed_forward_length` (512).
    pub n_ff_shexp: usize,

    /// The PLE module, when the file has one.
    pub ple: Option<PleConfig>,
}

/// Reads one scalar metadata value as `usize` (named for the error).
fn kv_usize(g: &GgufFile, key: &str) -> Result<usize> {
    let v = g
        .get(key)
        .and_then(MetaValue::as_u64)
        .ok_or_else(|| Error::invalid(format!("qwen4 config: {key} is missing or not an integer")))?;
    ensure!(v <= usize::MAX as u64, InvalidArgument, "qwen4 config: {key} = {v} does not fit usize");
    Ok(v as usize)
}

/// Reads an optional scalar (missing → `None`).
fn kv_opt_usize(g: &GgufFile, key: &str) -> Option<usize> {
    g.get(key).and_then(MetaValue::as_u64).map(|v| v as usize)
}

/// Reads one f32 metadata value.
fn kv_f32(g: &GgufFile, key: &str) -> Result<f32> {
    let v = g
        .get(key)
        .and_then(|v| match v {
            MetaValue::F32(f) => Some(*f),
            MetaValue::F64(f) => Some(*f as f32),
            MetaValue::U32(f) => Some(*f as f32),
            MetaValue::U64(f) => Some(*f as f32),
            _ => None,
        })
        .ok_or_else(|| Error::invalid(format!("qwen4 config: {key} is missing or not a number")))?;
    Ok(v)
}

/// Reads an i64 array (the PLE hash constants are 45-bit — must stay exact).
fn kv_i64_array(g: &GgufFile, key: &str, min: usize) -> Result<Vec<u64>> {
    let arr = g.get(key).ok_or_else(|| Error::invalid(format!("qwen4 config: {key} is missing")))?;
    let MetaValue::Arr(items) = arr else {
        return Err(Error::invalid(format!("qwen4 config: {key} is not an array")));
    };
    ensure!(items.len() >= min, InvalidArgument, "{key} has {} entries, but at least {min} are required", items.len());
    items
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| Error::invalid(format!("qwen4 config: {key} holds a non-integer entry"))))
        .collect()
}

/// Parses the configuration from the GGUF metadata (the first/metadata
/// shard of a split set carries every key).
///
/// # Errors
/// [`Error::InvalidArgument`] — with llama.cpp's own message texts — on any
/// missing key, zero where nonzero is required, a mismatched compress
/// ratio, more than one PLE layer, or out-of-range PLE head ranges.
pub fn config_from_gguf(g: &GgufFile) -> Result<Qwen4Config> {
    ensure!(
        g.arch() == Some(ARCH),
        InvalidArgument,
        "this engine runs architecture '{ARCH}', the file declares {:?}",
        g.arch().unwrap_or_default()
    );
    let a = |k: &str| format!("{ARCH}.{k}");

    let n_embd = kv_usize(g, &a("embedding_length"))?;
    let vocab = kv_opt_usize(g, &a("vocab_size")).unwrap_or(0);
    let block_count = kv_usize(g, &a("block_count"))?;
    // `nextn_predict_layers` MTP blocks ride at the tail of the directory
    // (`blk.<n_layer>…`); the trunk runs without them.
    let nextn = kv_opt_usize(g, &a("nextn_predict_layers")).unwrap_or(0);
    ensure!(
        nextn < block_count,
        InvalidArgument,
        "{} = {nextn} leaves no trunk in {block_count} blocks",
        a("nextn_predict_layers")
    );
    let n_layer = block_count - nextn;
    let file_type = kv_opt_usize(g, "general.file_type").unwrap_or(0) as u32;

    // --- hyper-connections -------------------------------------------------
    let hc = kv_usize(g, &a("hyper_connection.count"))?;
    let hc_lr = kv_usize(g, &a("hyper_connection.low_rank"))?;
    // "a count of 1 has nothing to mix" — the reference refuses it.
    ensure!(hc > 1, InvalidArgument, "{} must be greater than one, got {hc}", a("hyper_connection.count"));
    ensure!(hc_lr > 0, InvalidArgument, "{} must be greater than zero, got {hc_lr}", a("hyper_connection.low_rank"));

    // --- attention ---------------------------------------------------------
    let n_head = kv_usize(g, &a("attention.head_count"))?;
    let n_kv_head = kv_usize(g, &a("attention.head_count_kv"))?;
    let head_dim = kv_usize(g, &a("attention.key_length"))?;
    let value_len = kv_usize(g, &a("attention.value_length"))?;
    ensure!(
        head_dim == value_len,
        InvalidArgument,
        "qwen4 expects attention.key_length == value_length, got {head_dim} and {value_len}"
    );
    let rms_eps = kv_f32(g, &a("attention.layer_norm_rms_epsilon"))?;
    let rope_theta = g
        .get(&a("rope.freq_base"))
        .and_then(|v| match v {
            MetaValue::F32(f) => Some(*f),
            MetaValue::F64(f) => Some(*f as f32),
            _ => None,
        })
        .unwrap_or(1_000_000.0);

    let mut rope_sections = [0u32; 4];
    if let Some(MetaValue::Arr(items)) = g.get(&a("rope.dimension_sections")) {
        ensure!(
            items.len() == 4,
            InvalidArgument,
            "{} must hold 4 entries, got {}",
            a("rope.dimension_sections"),
            items.len()
        );
        for (o, v) in rope_sections.iter_mut().zip(items.iter()) {
            *o = u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0);
        }
    }
    // Partial rotary: the GGUF carries no explicit factor; the reference
    // derives n_rot from the file's sections * 2 (pairs) — 4 sections with
    // sections[3] the (unused here) extra/vision one.
    let pairs: u32 = rope_sections.iter().sum();
    let n_rot = kv_opt_usize(g, &a("rope.dimension_count")).unwrap_or((pairs as usize) * 2).min(head_dim);
    ensure!(
        n_rot % 2 == 0 && n_rot > 0,
        InvalidArgument,
        "qwen4 rope needs an even, positive rotary width, got {n_rot}"
    );
    ensure!(
        (n_rot / 2) as u32 == pairs,
        InvalidArgument,
        "rope.dimension_sections sum {pairs} does not match the rotary width {n_rot}/2"
    );

    // --- the hybrid layer pattern ------------------------------------------
    // `attention.recurrent_layers` (a bool array) wins; otherwise the
    // interval form: every full_attention_interval-th layer is full.
    let mut layers = vec![LayerKind::Recurrent; n_layer];
    let mut have_recr = false;
    if let Some(MetaValue::Arr(items)) = g.get(&a("attention.recurrent_layers")) {
        ensure!(
            items.len() >= n_layer,
            InvalidArgument,
            "{} has {} entries, the model has {n_layer} layers",
            a("attention.recurrent_layers"),
            items.len()
        );
        for (i, v) in items.iter().take(n_layer).enumerate() {
            let rec = matches!(v, MetaValue::Bool(true)) || v.as_u64() == Some(1);
            layers[i] = if rec { LayerKind::Recurrent } else { LayerKind::Full };
        }
        have_recr = true;
    }
    if !have_recr {
        let interval = kv_usize(g, &a("full_attention_interval"))?;
        ensure!(
            interval > 0,
            InvalidArgument,
            "{} must be greater than zero, got {interval}",
            a("full_attention_interval")
        );
        for (i, l) in layers.iter_mut().enumerate() {
            *l = if (i + 1) % interval == 0 { LayerKind::Full } else { LayerKind::Recurrent };
        }
    }

    // --- Gated DeltaNet -----------------------------------------------------
    let k_heads = kv_usize(g, &a("ssm.group_count"))?;
    let k_dim = kv_usize(g, &a("ssm.state_size"))?;
    let v_heads = kv_usize(g, &a("ssm.time_step_rank"))?;
    let v_dim = kv_usize(g, &a("ssm.state_size"))?;
    let d_inner = kv_usize(g, &a("ssm.inner_size"))?;
    let d_conv = kv_usize(g, &a("ssm.conv_kernel"))?;
    for (k, v) in [
        ("ssm.conv_kernel", d_conv),
        ("ssm.inner_size", d_inner),
        ("ssm.state_size", k_dim),
        ("ssm.time_step_rank", v_heads),
        ("ssm.group_count", k_heads),
    ] {
        ensure!(v > 0, InvalidArgument, "{} must be greater than zero, got {v}", a(k));
    }
    ensure!(
        v_dim * v_heads == d_inner,
        InvalidArgument,
        "ssm.inner_size {d_inner} != value heads {v_heads} × head dim {v_dim}"
    );

    // --- the QSA indexer -----------------------------------------------------
    let idx_heads = kv_usize(g, &a("attention.indexer.head_count"))?;
    let idx_dim = kv_usize(g, &a("attention.indexer.key_length"))?;
    let idx_topk = kv_usize(g, &a("attention.indexer.top_k"))?;
    for (k, v) in [
        ("attention.indexer.head_count", idx_heads),
        ("attention.indexer.key_length", idx_dim),
        ("attention.indexer.top_k", idx_topk),
    ] {
        ensure!(v > 0, InvalidArgument, "{} must be greater than zero, got {v}", a(k));
    }
    // `attention.compress_ratios`: one value per layer (+ the MTP block);
    // every QSA layer must share one ratio above 1 that divides the budget.
    let mut kpool = 0usize;
    if let Some(MetaValue::Arr(items)) = g.get(&a("attention.compress_ratios")) {
        ensure!(
            items.len() >= n_layer,
            InvalidArgument,
            "{} has {} entries, the model has {n_layer} layers",
            a("attention.compress_ratios"),
            items.len()
        );
        for (i, v) in items.iter().take(n_layer).enumerate() {
            let r = v.as_u64().unwrap_or(0) as usize;
            if r == 0 {
                continue;
            }
            if kpool != 0 && r != kpool {
                return Err(Error::invalid(format!("QSA layers must share one compress ratio, got {kpool} and {r}")));
            }
            ensure!(
                matches!(layers.get(i), Some(LayerKind::Full)),
                InvalidArgument,
                "compress ratio {r} on layer {i}, which is not a full-attention layer"
            );
            kpool = r;
        }
    }
    // kpool == 0: an all-GDN model (no QSA layers) — llama.cpp's reader
    // allows it too; every QSA layer that exists must share one ratio.
    if kpool == 1 || (kpool > 1 && idx_topk % kpool != 0) {
        return Err(Error::invalid(format!(
            "QSA needs a compress ratio above 1 that divides the budget, got {kpool} and {idx_topk}"
        )));
    }

    // --- MoE -----------------------------------------------------------------
    let n_expert = kv_usize(g, &a("expert_count"))?;
    let n_expert_used = kv_usize(g, &a("expert_used_count"))?;
    let n_ff_exp = kv_usize(g, &a("expert_feed_forward_length"))?;
    let n_ff_shexp = g.get(&a("expert_shared_feed_forward_length")).and_then(MetaValue::as_u64).unwrap_or(0) as usize;
    ensure!(
        n_expert > 0 && n_expert_used > 0 && n_expert_used <= n_expert,
        InvalidArgument,
        "expert counts must satisfy 0 < used {n_expert_used} <= experts {n_expert}"
    );
    ensure!(n_ff_exp > 0, InvalidArgument, "{} must be greater than zero", a("expert_feed_forward_length"));

    // --- PLE -----------------------------------------------------------------
    let mut ple = None;
    if let Some(MetaValue::Arr(items)) = g.get(&a("ple.layers")) {
        ensure!(
            items.len() == 1,
            InvalidArgument,
            "{} lists {} layers, but only one PLE layer is supported",
            a("ple.layers"),
            items.len()
        );
        let layer = items[0].as_u64().unwrap_or(0) as usize;
        ensure!(layer < n_layer, InvalidArgument, "PLE layer {layer} is out of range");
        ensure!(
            matches!(layers.get(layer), Some(LayerKind::Recurrent)),
            InvalidArgument,
            "PLE layer {layer} is not a linear attention layer"
        );

        let ngram = kv_usize(g, &a("ple.ngram_size"))?;
        let heads_per_gram = kv_usize(g, &a("ple.heads_per_ngram"))?;
        let conv_kernel = kv_usize(g, &a("ple.conv_kernel"))?;
        let eos = kv_usize(g, &a("ple.eos_token_id"))? as u32;
        let image = kv_opt_usize(g, &a("ple.image_token_id")).map(|v| v as u32);
        let head_dim = kv_opt_usize(g, &a("embedding_length_per_layer_input")).unwrap_or(n_embd);
        let heads = (ngram - 1) * heads_per_gram;
        ensure!((2..=8).contains(&ngram), InvalidArgument, "PLE n-gram size {ngram} is out of range");
        ensure!(heads > 0 && heads <= 64, InvalidArgument, "PLE head count {heads} is out of range");
        ensure!(conv_kernel > 0, InvalidArgument, "{} must be greater than zero", a("ple.conv_kernel"));
        ensure!(
            head_dim > 0,
            InvalidArgument,
            "{} must be greater than zero",
            a("ple.embedding_length_per_layer_input")
        );

        let multipliers = kv_i64_array(g, &a("ple.layer_multipliers"), ngram)?;
        let offsets = kv_i64_array(g, &a("ple.head_offsets"), heads)?;
        let vocabs = kv_i64_array(g, &a("ple.head_vocab_sizes"), heads)?;
        for h in 0..heads {
            ensure!(
                vocabs[h] > 0 && offsets[h] + vocabs[h] <= i32::MAX as u64,
                InvalidArgument,
                "PLE head {h} range does not fit the int32 row index"
            );
        }
        ple = Some(PleConfig {
            layer,
            ngram,
            heads_per_gram,
            heads,
            conv_kernel,
            head_dim,
            multipliers,
            offsets,
            vocabs,
            eos,
            image,
        });
    }

    Ok(Qwen4Config {
        n_embd,
        vocab,
        n_layer,
        file_type,
        hc,
        hc_lr,
        n_head,
        n_kv_head,
        head_dim,
        n_rot,
        rope_theta,
        rope_sections,
        rms_eps,
        layers,
        k_heads,
        k_dim,
        v_heads,
        v_dim,
        d_inner,
        d_conv,
        idx_heads,
        idx_dim,
        idx_topk,
        kpool,
        n_expert,
        n_expert_used,
        n_ff_exp,
        n_ff_shexp,
        ple,
    })
}

impl Qwen4Config {
    /// The GDN key width (`k_heads × k_dim`, 2048).
    #[must_use]
    pub fn key_dim(&self) -> usize {
        self.k_heads * self.k_dim
    }
    /// The GDN value width (`v_heads × v_dim`, 4096).
    #[must_use]
    pub fn value_dim(&self) -> usize {
        self.v_heads * self.v_dim
    }
    /// The GDN conv channel count (`2*key_dim + value_dim`, 8192).
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// The wide residual width (`hc * n_embd`, 8192).
    #[must_use]
    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
    /// Indices of the full-attention (QSA) layers, ascending.
    #[must_use]
    pub fn qsa_layers(&self) -> Vec<usize> {
        self.layers.iter().enumerate().filter(|(_, k)| **k == LayerKind::Full).map(|(i, _)| i).collect()
    }
    /// Indices of the linear-attention (GDN) layers, ascending.
    #[must_use]
    pub fn gdn_layers(&self) -> Vec<usize> {
        self.layers.iter().enumerate().filter(|(_, k)| **k == LayerKind::Recurrent).map(|(i, _)| i).collect()
    }
    /// Number of selected pools per QSA token (`idx_topk / kpool`, 512).
    #[must_use]
    pub fn n_top_pool(&self) -> usize {
        self.idx_topk / self.kpool
    }
    /// The conv history the PLE module carries (`(kernel - 1) * ngram`).
    #[must_use]
    pub fn ple_hist(&self) -> usize {
        self.ple.as_ref().map(|p| (p.conv_kernel - 1) * p.ngram).unwrap_or(0)
    }
}
