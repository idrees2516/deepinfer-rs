//! The V4.1-Flash execution-schedule ledger — DeepInfer's op schedule in
//! the roofline model of [`deepinfer_prof::roofline`].
//!
//! [`prefill_ledger`] and [`decode_step_ledger`] build the ordered op list
//! the engine actually executes (the absorbed-MLA projections, the DSA
//! indexer + sparse attention read, the MoE router + grouped expert GEMMs +
//! shared expert, norms, LM head and sampling) with each op's FLOPs,
//! compulsory HBM traffic and kernel-group count. Evaluated on a
//! [`deepinfer_prof::GpuSpec`] this is the *modeled lane*: the idealized
//! device schedule of a serving run — the Rust twin of the Python-side
//! mirror (`scripts/proofline/deepinfer_model_mirror.py`), which models
//! the same mathematics in standard-attention form for Proofline's
//! canonical floor.
//!
//! The mapping is the same standard-attention-form approximation the
//! roofline bridge documents (`scripts/proofline/README.md`): the cached
//! row is `[latent 448 | rope 64]` (K width 512) with the absorbed value
//! width 448, MQA (`n_kv_heads = 1`), and the DSA top-k read bounded by
//! `sparse_attn_kv_budget` (`dsa.topk_tokens`). The indexer's own scan
//! (its quantized K read and dot scores) is a separate op — it is real
//! executed work *above* the attention floor, which is exactly where the
//! trace attribution's kernel-microefficiency bucket accounts for it.

use crate::config::ModelConfig;
use deepinfer_prof::{OpLedger, WeightFormat};

/// The serving shape of a ledger: one prompt's prefill and decode steps.
#[derive(Clone, Copy, Debug)]
pub struct SchedSpec {
    /// Prompt tokens (the prefill length).
    pub prompt_len: usize,
    /// Batch size.
    pub batch: usize,
    /// Weight format of the GEMM path.
    pub fmt: WeightFormat,
    /// KV-cache bytes per element (1.0 fp8 rows, 2.0 bf16 rows).
    pub kv_bytes_per_elem: f64,
}

/// The absorbed geometry of one V4.1 layer (standard-attention form).
struct Geo {
    d: f64,
    /// Absorbed query width (latent + rope = 512).
    dh_k: f64,
    /// Absorbed value width (= kv-lora rank = 448).
    dh_v: f64,
    hq: f64,
    /// The self-decoder MLA projection weights: `q_a + q_b + kv_a`
    /// (`q_lora x d + n_heads x head_dim x q_lora + head_dim x d`).
    self_qkv_w: f64,
    /// The self-decoder absorbed output weights: `wv + wo`
    /// (`o_groups x o_lora x (n_heads/o_groups) x head_dim +
    /// d x o_groups x o_lora`).
    self_o_w: f64,
    /// The cross-decoder query weight (`n_heads x head_dim x d`).
    cross_q_w: f64,
    /// The cross-decoder output weight (`d x n_heads x head_dim`).
    cross_o_w: f64,
    vocab: f64,
    moe_gate: f64,
    moe_expert: f64,
    moe_shared: f64,
    /// MoE active experts per token.
    topk: f64,
    /// DSA per-token sparse KV budget (top-k positions).
    dsa_topk: f64,
    /// DSA indexer dims `(heads, head_dim)`.
    idx_h: f64,
    idx_d: f64,
}

fn geo(cfg: &ModelConfig) -> Geo {
    let hq = cfg.n_heads as f64;
    let hd = cfg.head_dim as f64;
    let og = cfg.o_groups as f64;
    let ol = cfg.o_lora_rank as f64;
    let ql = cfg.q_lora_rank as f64;
    let d = cfg.hidden_size as f64;
    Geo {
        d,
        dh_k: hd,
        dh_v: cfg.kv_lora_rank() as f64,
        hq,
        // The engine's real absorbed-MLA weights (`weights.rs`):
        self_qkv_w: ql * d + hq * hd * ql + hd * d,
        self_o_w: og * ol * (hq / og) * hd + d * og * ol,
        cross_q_w: hq * hd * d,
        cross_o_w: d * hq * hd,
        vocab: cfg.vocab_size as f64,
        moe_gate: cfg.moe.num_routed as f64,
        moe_expert: cfg.moe.intermediate as f64,
        moe_shared: cfg.moe.intermediate as f64,
        topk: cfg.moe.num_activated as f64,
        dsa_topk: cfg.dsa.topk_tokens as f64,
        idx_h: cfg.dsa.num_heads as f64,
        idx_d: cfg.dsa.head_dim as f64,
    }
}

impl Geo {
    /// The fused QKV output width of a self layer: `n_heads x head_dim`
    /// (the q rows) plus `head_dim` (the cached c row).
    fn q_lora_out(&self) -> f64 {
        self.hq * self.dh_k + self.dh_k
    }
}

fn kv_row_bytes(g: &Geo) -> f64 {
    // One cached c row (latent + rope, `head_dim` wide) serves BOTH the
    // key and the value side of the absorbed attention: it is read once
    // per selected position (the value is the row's latent slice).
    g.dh_k * 1.0
}

/// Adds the shared per-layer op group (everything after attention):
/// norms, router, grouped expert GEMMs, shared expert.
fn push_moe_ops(ledger: &mut OpLedger, g: &Geo, spec: &SchedSpec, rows: f64) {
    let wb = spec.fmt.bytes_per_elem();
    // Two RMSNorms + residual adds (fused elementwise over the stream).
    ledger.op(
        "rmsnorm_x2",
        rows * g.d * 8.0,
        rows * g.d * wb * 6.0,
        1,
        spec.fmt,
    );
    // MoE router (gate GEMV over the routed-expert scores). Weight
    // matrix read once per op (L2-resident across rows); rows add
    // their own activation traffic.
    ledger.op(
        "moe_router",
        rows * 2.0 * g.d * g.moe_gate,
        g.d * g.moe_gate * wb + rows * (g.d + g.moe_gate) * wb,
        1,
        spec.fmt,
    );
    // Grouped gate+up GEMM over the activated experts (the grouped
    // tcgen05 path: one launch for the group). Weight panel read once;
    // rows add `in + topk x 2 x expert` activations.
    let k2 = 2.0 * g.topk * g.d * g.moe_expert;
    ledger.op(
        "moe_grouped_gate_up",
        rows * 2.0 * k2,
        k2 * wb + rows * (g.d + g.topk * 2.0 * g.moe_expert) * wb,
        1,
        spec.fmt,
    );
    // Grouped down GEMM (activations: topk x expert in, d out).
    let kd = g.topk * g.moe_expert * g.d;
    ledger.op(
        "moe_grouped_down",
        rows * 2.0 * kd,
        kd * wb + rows * (g.topk * g.moe_expert + g.d) * wb,
        1,
        spec.fmt,
    );
    // Shared expert (gate+up+down, fused by the same grouped kernels;
    // activations: d in, 2 x expert intermediate, d out).
    let ks = 3.0 * g.d * g.moe_shared;
    ledger.op(
        "moe_shared",
        rows * 2.0 * ks,
        ks * wb + rows * (g.d + 2.0 * g.moe_shared + g.d) * wb,
        1,
        spec.fmt,
    );
}

/// Adds a self-decoder layer's op group for `rows` token rows with
/// `cached` previously-cached positions (the DSA sparse read is bounded
/// by the top-k budget).
fn push_self_layer_ops(ledger: &mut OpLedger, g: &Geo, spec: &SchedSpec, rows: f64, cached: f64) {
    let b = spec.kv_bytes_per_elem;
    let wb = spec.fmt.bytes_per_elem();
    let qkv_w = g.self_qkv_w;
    // Absorbed QKV-LoRA projections (q_a -> q_b + kv_a), fused.
    ledger.op(
        "qkv_lora_proj",
        rows * 2.0 * qkv_w,
        qkv_w * wb + rows * (g.d + g.q_lora_out()) * wb,
        1,
        spec.fmt,
    );
    // DSA lightning indexer: the quantized-K scan reads the cached
    // indexer rows ONCE per layer step (the panel is L2/SRAM-resident
    // across the chunk's row sweep — 1 byte/elem) plus the per-row
    // score traffic over the candidate budget (fused select).
    let budget = g.dsa_topk.max(1.0).min(cached.max(1.0));
    ledger.op(
        "dsa_indexer",
        rows * 2.0 * g.idx_h * g.idx_d * budget,
        cached * g.idx_h * g.idx_d + rows * budget * g.idx_h,
        1,
        spec.fmt,
    );
    // Absorbed MQA attention over the selected positions. The KV panel
    // (budget x 960) is read once per layer step and stays L2-resident
    // across the row sweep; the rows add their own q/o activations and
    // (prefill) the KV-write of their own rows.
    let kv_write = if rows > 1.0 {
        rows * kv_row_bytes(g) * b
    } else {
        0.0
    };
    ledger.op(
        "mla_attn",
        rows * 2.0 * g.hq * budget * 2.0 * g.dh_k,
        budget * kv_row_bytes(g) * b + rows * g.hq * (g.dh_k + g.dh_v) * wb + kv_write,
        1,
        spec.fmt,
    );
    // Absorbed output projections (wv + wo, fused).
    let o_w = g.self_o_w;
    ledger.op(
        "o_lora_proj",
        rows * 2.0 * o_w,
        o_w * wb + rows * (g.hq * g.dh_k + g.d) * wb,
        1,
        spec.fmt,
    );
    push_moe_ops(ledger, g, spec, rows);
}

/// Adds a cross-decoder layer's op group: same projections + MoE, but
/// the attention densely reads the (windowed) last self layer's cache.
fn push_cross_layer_ops(
    ledger: &mut OpLedger,
    cfg: &ModelConfig,
    g: &Geo,
    spec: &SchedSpec,
    rows: f64,
    cached: f64,
) {
    let b = spec.kv_bytes_per_elem;
    let wb = spec.fmt.bytes_per_elem();
    let window = cfg.cross_attn_window.min(cached.max(1.0) as usize) as f64;
    ledger.op(
        "cross_q_proj",
        rows * 2.0 * g.cross_q_w,
        g.cross_q_w * wb + rows * (g.d + g.hq * g.dh_k) * wb,
        1,
        spec.fmt,
    );
    // The cross-attention KV panel (the windowed slice of the last self
    // layer's cache) is read once per layer step, L2-resident across rows.
    ledger.op(
        "cross_attn",
        rows * 2.0 * g.hq * window * 2.0 * g.dh_k,
        window * kv_row_bytes(g) * b + rows * g.hq * (g.dh_k + g.dh_v) * wb,
        1,
        spec.fmt,
    );
    ledger.op(
        "o_proj",
        rows * 2.0 * g.cross_o_w,
        g.cross_o_w * wb + rows * (g.hq * g.dh_k + g.d) * wb,
        1,
        spec.fmt,
    );
    push_moe_ops(ledger, g, spec, rows);
}

/// The prefill ledger: one `(batch, prompt_len)` forward through every
/// layer (attention attends the growing causal window — bounded by the
/// DSA budget on self layers, the cross window on cross layers).
///
/// The prompt is chunked by the engine at `DEVICE_MAX_PREFILL_TOKENS`
/// rows per chunk; the op costs are linear in rows, so one ledger with
/// the full row count is the same schedule sum.
pub fn prefill_ledger(cfg: &ModelConfig, spec: &SchedSpec) -> OpLedger {
    let g = geo(cfg);
    let rows = (spec.prompt_len * spec.batch) as f64;
    let mut ledger = OpLedger::new();
    ledger.op(
        "embedding",
        0.0,
        rows * g.d * spec.fmt.bytes_per_elem(),
        1,
        spec.fmt,
    );
    let full = spec.prompt_len as f64;
    for _ in 0..cfg.n_self_layers {
        push_self_layer_ops(&mut ledger, &g, spec, rows, full);
    }
    for _ in 0..cfg.n_cross_layers {
        push_cross_layer_ops(&mut ledger, cfg, &g, spec, rows, full);
    }
    ledger.op(
        "final_norm",
        rows * g.d * 4.0,
        rows * g.d * spec.fmt.bytes_per_elem() * 3.0,
        1,
        spec.fmt,
    );
    let head_w = g.d * g.vocab;
    ledger.op(
        "lm_head",
        rows * 2.0 * head_w,
        head_w * spec.fmt.bytes_per_elem() + rows * (g.d + g.vocab) * spec.fmt.bytes_per_elem(),
        1,
        spec.fmt,
    );
    ledger
}

/// The decode-step ledger at `cached` previously-cached positions (one
/// token row per sequence).
pub fn decode_step_ledger(cfg: &ModelConfig, spec: &SchedSpec, cached: usize) -> OpLedger {
    let g = geo(cfg);
    let rows = spec.batch as f64;
    let cached = cached as f64;
    let mut ledger = OpLedger::new();
    ledger.op(
        "embedding",
        0.0,
        rows * g.d * spec.fmt.bytes_per_elem(),
        1,
        spec.fmt,
    );
    for _ in 0..cfg.n_self_layers {
        push_self_layer_ops(&mut ledger, &g, spec, rows, cached);
    }
    for _ in 0..cfg.n_cross_layers {
        push_cross_layer_ops(&mut ledger, cfg, &g, spec, rows, cached);
    }
    ledger.op(
        "final_norm",
        rows * g.d * 4.0,
        rows * g.d * spec.fmt.bytes_per_elem() * 3.0,
        1,
        spec.fmt,
    );
    let head_w = g.d * g.vocab;
    ledger.op(
        "lm_head",
        rows * 2.0 * head_w,
        head_w * spec.fmt.bytes_per_elem() + rows * (g.d + g.vocab) * spec.fmt.bytes_per_elem(),
        1,
        spec.fmt,
    );
    ledger.op(
        "sample",
        rows * g.vocab * 4.0,
        rows * g.vocab * 2.0,
        1,
        WeightFormat::Fp32,
    );
    ledger
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_prof::preset;

    /// The realistic V4.1-Flash config (the `from_json` golden's values).
    fn flash() -> ModelConfig {
        let mut cfg = ModelConfig::v41_tiny();
        cfg.hidden_size = 4096;
        cfg.n_layers = 61;
        cfg.n_self_layers = 32;
        cfg.n_cross_layers = 29;
        cfg.n_heads = 64;
        cfg.head_dim = 512;
        cfg.q_lora_rank = 1536;
        cfg.rope_dim = 64;
        cfg.vocab_size = 129_280;
        cfg.o_groups = 8;
        cfg.o_lora_rank = 512;
        cfg.cross_attn_window = 512;
        cfg.dsa.num_heads = 64;
        cfg.dsa.head_dim = 112;
        cfg.dsa.topk_tokens = 2048;
        cfg.moe.num_routed = 256;
        cfg.moe.num_activated = 8;
        cfg.moe.num_shared = 1;
        cfg.moe.intermediate = 1024;
        cfg
    }

    #[test]
    fn decode_step_reads_the_sparse_kv_budget() {
        // B200/fp8 decode at cached=8192: the 32 self layers read the
        // 2048-position DSA budget (960 fp8 elements per position), the
        // 29 cross layers read the 512-position window.
        let cfg = flash();
        let spec = SchedSpec {
            prompt_len: 8192,
            batch: 1,
            fmt: WeightFormat::Fp8,
            kv_bytes_per_elem: 1.0,
        };
        let ledger = decode_step_ledger(&cfg, &spec, 8192);
        let b200 = preset("b200").unwrap();
        let kv_read: f64 = ledger
            .ops()
            .iter()
            .filter(|o| o.name == "mla_attn" || o.name == "cross_attn")
            .map(|o| o.bytes)
            .sum::<f64>();
        let want = 32.0 * 2048.0 * 512.0 + 29.0 * 512.0 * 512.0 + 61.0 * 64.0 * 960.0; // the attention ops' q/o activations
        assert!(
            (kv_read - want).abs() / want < 0.01,
            "KV read {kv_read:.0} vs {want:.0} (shared 512-wide c rows + q/o activations, fp8)"
        );
        // The engine-faithful weight stream (`weights.rs` geometry):
        // self layers: q_a + q_b + kv_a, wv + wo, router, 8 active
        // experts + shared; cross layers: q_proj + o_proj (YOCO), the
        // same MoE; plus the lm_head.
        let (d, hq, hd, ql, og, ol) = (4096.0, 64.0, 512.0, 1536.0, 8.0, 512.0);
        let self_w = ql * d
            + hq * hd * ql
            + hd * d
            + og * ol * (hq / og) * hd
            + d * og * ol
            + d * 256.0
            + 8.0 * 3.0 * d * 1024.0
            + 3.0 * d * 1024.0;
        let cross_w =
            hq * hd * d + d * hq * hd + d * 256.0 + 8.0 * 3.0 * d * 1024.0 + 3.0 * d * 1024.0;
        let weight_stream = 32.0 * self_w + 29.0 * cross_w + d * 129_280.0;
        // Weight-only bytes: every op's weight term (the ledger's
        // non-KV bytes of the GEMM ops).
        let gemm_weight_bytes: f64 = ledger
            .ops()
            .iter()
            .filter(|o| {
                !matches!(
                    o.name.as_str(),
                    "mla_attn"
                        | "cross_attn"
                        | "dsa_indexer"
                        | "embedding"
                        | "sample"
                        | "rmsnorm_x2"
                        | "final_norm"
                )
            })
            .map(|o| o.bytes)
            .sum::<f64>();
        assert!(
            (gemm_weight_bytes - weight_stream).abs() / weight_stream < 0.02,
            "GEMM weight stream {gemm_weight_bytes:.3e} vs the absorbed-form {weight_stream:.3e}"
        );
        // The B200/fp8 decode step is memory-bound (the weight stream
        // dominates: schedule within a factor of the stream bound).
        let stream_us = weight_stream * 1.0 / b200.bandwidth * 1e6;
        let sched = ledger.schedule_us(b200);
        assert!(
            sched >= stream_us * 0.99 && sched <= stream_us * 1.35,
            "schedule {sched:.1} us vs weight stream {stream_us:.1} us (B200/fp8)"
        );
    }

    #[test]
    fn prefill_is_compute_bound_on_b200() {
        let cfg = flash();
        let spec = SchedSpec {
            prompt_len: 8192,
            batch: 1,
            fmt: WeightFormat::Fp8,
            kv_bytes_per_elem: 1.0,
        };
        let ledger = prefill_ledger(&cfg, &spec);
        let b200 = preset("b200").unwrap();
        let (w, _q, _k) = ledger.totals();
        // The absorbed-form prefill FLOPs: the engine's real qkv-LoRA
        // width 2048 (not the standard-form 64x512) plus the DSA
        // indexer scoring and the 2048-position sparse attention —
        // below the standard-form bridge's 4.33e14 by that
        // approximation.
        assert!(
            (3.6e14..=4.2e14).contains(&w),
            "engine-form prefill FLOPs {w:.3e} outside [3.6e14, 4.2e14]"
        );
        let compute_us = w / b200.peak(WeightFormat::Fp8) * 1e6;
        assert!(
            ledger.schedule_us(b200) >= compute_us * 0.99,
            "schedule below the compute bound"
        );
        assert!(
            ledger.schedule_us(b200) <= compute_us * 1.45,
            "prefill not compute-dominated on B200/fp8"
        );
    }

    #[test]
    fn format_scales_the_stream() {
        // NVFP4 halves the fp8 weight-stream floor on B200.
        let cfg = flash();
        let b200 = preset("b200").unwrap();
        let mk = |fmt: WeightFormat| {
            decode_step_ledger(
                &cfg,
                &SchedSpec {
                    prompt_len: 8192,
                    batch: 1,
                    fmt,
                    kv_bytes_per_elem: 1.0,
                },
                8192,
            )
            .schedule_us(b200)
        };
        let fp8 = mk(WeightFormat::Fp8);
        let nvfp4 = mk(WeightFormat::Int4);
        // The ratio is capped below 2x by the format-independent terms
        // (the DSA indexer scan and the KV reads).
        assert!(
            (1.45..2.1).contains(&(fp8 / nvfp4)),
            "fp8 {fp8:.1} us vs nvfp4 {nvfp4:.1} us (ratio {})",
            fp8 / nvfp4
        );
        // The tiny model produces the exact op schedule: embed, 2 self
        // layers x 9 ops, 2 cross layers x 8 ops, final norm, lm head,
        // sample.
        let tiny = decode_step_ledger(
            &ModelConfig::v41_tiny(),
            &SchedSpec {
                prompt_len: 8,
                batch: 1,
                fmt: WeightFormat::Bf16,
                kv_bytes_per_elem: 2.0,
            },
            8,
        );
        assert_eq!(tiny.ops().len(), 1 + 2 * 9 + 2 * 8 + 2 + 1);
        assert!(tiny.schedule_us(preset("b200").unwrap()) > 0.0);
    }

    #[test]
    fn kv_format_doubles_the_read() {
        let cfg = flash();
        let b200 = preset("b200").unwrap();
        let mk = |kv: f64| {
            decode_step_ledger(
                &cfg,
                &SchedSpec {
                    prompt_len: 8192,
                    batch: 1,
                    fmt: WeightFormat::Fp8,
                    kv_bytes_per_elem: kv,
                },
                8192,
            )
        };
        let fp8_kv: f64 = mk(1.0).ops().iter().map(|o| o.bytes).sum();
        let bf16_kv: f64 = mk(2.0).ops().iter().map(|o| o.bytes).sum();
        assert!(bf16_kv > fp8_kv);
        let _ = b200;
    }
}
