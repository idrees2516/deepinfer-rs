//! The LAMQ model loader: turns a `qwen4-packed-1-split` directory into
//! a [`Qwen4Model`] whose every weight is a **virtual region** into
//! the LAMQ store — the engine's frozen graph (`gdn` / `qsa` / `hc` /
//! `ple` math, verified bit-level against llama.cpp) runs unchanged on
//! the packed codecs.
//!
//! Mappings (each verified against the reference runtime's
//! `PackedQwen4*` classes):
//!
//! * GDN: `in_proj_qkv` + `in_proj_z` (packed) → `qkv_gate`; `in_proj_b`
//!   then `in_proj_a` rows → the merged `beta_alpha`; `a = -exp(A_log)`;
//!   `conv1d [conv_dim, 1, d_conv]` flattens row-major.
//! * QSA: `q_proj` keeps its per-head `q|gate` interleave; the fused
//!   `indexer.index_qk_proj` splits q-rows first then k-rows.
//! * HC: `input_mix_weight_down/up` (packed) + `block_inject_weight`
//!   (steering, bf16→f32 dense) + `hc_norm` folded as `1 + w`.
//! * MoE: hot experts as slab views, cold experts through the
//!   `ColdStore`, routers per mode from steering (`split.routers.*`).
//! * The input embedding and the output head are the bucketed readers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use deepinfer_core::{ensure, Error, Result};

use crate::config::{LayerKind, PleConfig, Qwen4Config};
use deepinfer_strata::quant::GgmlType;
use crate::gdn::GdnWeights;
use crate::hc::HcWeights;
use crate::lamq::fmt as lf;
use crate::lamq::linear::{i8_signs, LamqLinear, Nvfp4};
use crate::lamq::ple_table::PleTable;
use crate::lamq::st::{mini_json, StFile};
use crate::lamq::store::{ColdStore, EmbedBucket, HeadBucket, LamqEmbed, LamqHead, LamqStore, LamqTensor, LAMQ_SHARD};
use crate::moe::MoeWeights;
use crate::model::{LayerWeights, Qwen4Model};
use crate::ple::PleWeights;
use crate::qsa::QsaWeights;
use crate::rope::ImRope;
use crate::tier::{Region, WeightTier};

/// Load options for a packed model.
#[derive(Debug, Clone)]
pub struct LamqOptions {
    /// The pack directory.
    pub dir: PathBuf,
    /// The router mode (`stock`, `balanced`, `fast`).
    pub router_mode: String,
    /// Bytes to pin of the PLE table's hottest buckets.
    pub ple_pin_bytes: usize,
    /// The cold-expert LRU budget.
    pub cold_cache_bytes: usize,
}

impl Default for LamqOptions {
    fn default() -> Self {
        LamqOptions {
            dir: PathBuf::new(),
            router_mode: "stock".into(),
            ple_pin_bytes: 256 * 1024 * 1024,
            cold_cache_bytes: 256 * 1024 * 1024,
        }
    }
}

/// A virtual region into store slot `idx` (shape `[m, n]`).
fn vregion(store_idx: usize, m: usize, n: usize) -> Region {
    Region { shard: LAMQ_SHARD, start: store_idx as u64, len: (m * n * 4) as u64, ty: GgmlType::F32, in_len: n, out_len: m }
}

/// The on-disk format id -> name map (the pack's `FMT_TO_ID`).
pub fn fmt_name(id: u8) -> Result<&'static str> {
    Ok(match id {
        0 => "rtr1",
        1 => "rtr2",
        2 => "rtr3",
        3 => "rtr4",
        4 => "lm4",
        5 => "lm5",
        6 => "lm6",
        7 => "lm8",
        8 => "nvfp4r",
        9 => "fp16",
        10 => "mean",
        11 => "rtr1p5",
        12 => "rtr2p25",
        13 => "rtr2p5",
        14 => "rtr2p75",
        15 => "rtr3p5",
        16 => "rtr5",
        other => return Err(Error::invalid(format!("unknown format id {other}"))),
    })
}

/// Loads the packed model.
///
/// # Errors
/// Every error names the missing file or tensor and the bad shape.
pub fn load(dir: &Path, opts: &LamqOptions, tier: &WeightTier) -> Result<Qwen4Model> {
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| Error::Io(format!("read config.json: {e}")))?;
    let jcfg = mini_json::from_slice(cfg_text.as_bytes())?;
    let tc = jcfg.get("text_config").unwrap_or(&jcfg);
    let mut store = LamqStore::default();

    // ---- the shared LUTs -------------------------------------------------
    let luts_st = StFile::open(dir.join("luts.safetensors"))?;
    for name in luts_st.tensors.keys() {
        let vals = luts_st.read_f32(name)?;
        store.add_lut(name, vals)?;
    }

    // ---- the steering smalls ----------------------------------------------
    let steering = StFile::open(dir.join("steering.safetensors"))?;
    let st_f32 = |name: &str| -> Result<Vec<f32>> { steering.read_f32(name) };

    // ---- the config (validated against the pack's shapes) ----------------
    let n_layer = get_usize(tc, "num_hidden_layers", 40);
    let d = get_usize(tc, "hidden_size", 2048);
    let full_every = get_usize(tc, "full_attention_interval", 4);
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        layers.push(if (i + 1) % full_every == 0 { LayerKind::Full } else { LayerKind::Recurrent });
    }
    // The PLE layer: wherever the steering carries ple weights.
    let ple_layer = steering
        .tensors
        .keys()
        .filter_map(|k| k.strip_prefix("model.language_model.layers.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()))
        .filter(|_| true)
        .min();
    let ple_layer = {
        let mut found = None;
        for k in steering.tensors.keys() {
            if let Some(rest) = k.strip_prefix("model.language_model.layers.") {
                if let Some(li) = rest.split('.').next().and_then(|n| n.parse::<usize>().ok()) {
                    if rest.contains(".ple.") {
                        found = Some(li);
                        break;
                    }
                }
            }
        }
        found
    };

    let mut cfg = Qwen4Config {
        n_embd: d,
        vocab: get_usize(tc, "vocab_size", 248320),
        n_layer,
        file_type: 0,
        hc: get_usize(tc, "hc_count", 4),
        hc_lr: get_usize(tc, "hc_lowrank", 256),
        n_head: get_usize(tc, "num_attention_heads", 16),
        n_kv_head: get_usize(tc, "num_key_value_heads", 2),
        head_dim: get_usize(tc, "head_dim", 256),
        n_rot: (get_f64(tc, "partial_rotary_factor", 0.25) * get_usize(tc, "head_dim", 256) as f64) as usize,
        rope_theta: get_f64(tc, "rope_theta", 1e7) as f32,
        rope_sections: [11, 11, 10, 0],
        rms_eps: get_f64(tc, "rms_norm_eps", 1e-6) as f32,
        layers,
        k_heads: get_usize(tc, "linear_num_key_heads", 16),
        k_dim: get_usize(tc, "linear_key_head_dim", 128),
        v_heads: get_usize(tc, "linear_num_value_heads", 32),
        v_dim: get_usize(tc, "linear_value_head_dim", 128),
        d_inner: 4096,
        d_conv: get_usize(tc, "linear_conv_kernel_dim", 4),
        idx_heads: get_usize(tc, "indexer_n_heads", 4),
        idx_dim: get_usize(tc, "indexer_head_dim", 128),
        idx_topk: get_usize(tc, "indexer_budget", 2048),
        kpool: get_usize(tc, "indexer_compress_ratio", 4),
        n_expert: get_usize(tc, "num_experts", 256),
        n_expert_used: get_usize(tc, "num_experts_per_tok", 8),
        n_ff_exp: get_usize(tc, "moe_intermediate_size", 512),
        n_ff_shexp: get_usize(tc, "shared_expert_intermediate_size", 512),
        ple: ple_layer.map(|layer| PleConfig {
            layer,
            ngram: get_usize(tc, "ngram_size", 3),
            heads_per_gram: get_usize(tc, "heads_per_ngram", 8),
            heads: (get_usize(tc, "ngram_size", 3) - 1) * get_usize(tc, "heads_per_ngram", 8),
            conv_kernel: get_usize(tc, "ple_conv_kernel_size", 4),
            head_dim: get_usize(tc, "ple_embed_dim", 2048),
            multipliers: Vec::new(),
            offsets: Vec::new(),
            vocabs: Vec::new(),
            eos: get_usize(tc, "eos_token_id", 248044) as u32,
            image: None,
        }),
    };
    // The PLE hashing parameters from steering (exact i64).
    if let Some(pcfg) = cfg.ple.as_mut() {
        let pref = format!("model.language_model.layers.{}.ple.ple_embedding", pcfg.layer);
        pcfg.multipliers = steering.read_i64(&format!("{pref}.layer_multipliers"))?.iter().map(|&v| v as u64).collect();
        pcfg.vocabs = steering.read_i64(&format!("{pref}.ngram_heads_vocab_sizes"))?.iter().map(|&v| v as u64).collect();
        pcfg.offsets = steering.read_i64(&format!("{pref}.ngram_heads_offsets"))?.iter().map(|&v| v as u64).collect();
    }

    // ---- the per-layer weights ---------------------------------------------
    let mut layer_metas = Vec::new();
    let mut lw_layers = Vec::new();
    let mut gdn_slot = Vec::new();
    let mut qsa_slot = Vec::new();
    let mut n_gdn = 0usize;
    let mut n_qsa = 0usize;
    let mut lamq_moes: Vec<Arc<LamqMoe>> = Vec::new();

    for li in 0..n_layer {
        let meta_text = std::fs::read_to_string(dir.join(format!("layer_{li:02}_meta.json")))
            .map_err(|e| Error::Io(format!("read layer_{li:02}_meta.json: {e}")))?;
        let meta = mini_json::from_slice(meta_text.as_bytes())?;
        layer_metas.push(meta.clone());
        let st_ = StFile::open(dir.join(format!("layer_{li:02}_packed.safetensors")))?;
        let pref = format!("model.language_model.layers.{li}");

        let mut hc = |which: &str| -> Result<HcWeights> {
            let sub_down = format!("{which}_hyper_connection.input_mix_weight_down");
            let sub_up = format!("{which}_hyper_connection.input_mix_weight_up");
            let down = packed_linear(&mut store, &st_, &meta, &sub_down, &steering, li)?;
            let up = packed_linear(&mut store, &st_, &meta, &sub_up, &steering, li)?;
            let inj = st_f32(&format!("{pref}.{which}_hyper_connection.block_inject_weight.weight"))?;
            ensure!(inj.len() == cfg.hc * cfg.hc_dim(), InvalidArgument, "hc inject len {}", inj.len());
            let gamma = st_f32(&format!("{pref}.{which}_hyper_connection.hc_norm.weight"))?;
            ensure!(gamma.len() == cfg.hc_dim(), InvalidArgument, "hc norm len {}", gamma.len());
            Ok(HcWeights {
                gamma: gamma.iter().map(|w| 1.0 + w).collect(),
                down_inject: None,
                down: Some(vregion(down.1, down.0.m, down.0.n)),
                inject: Some(dense_region(&mut store, inj, cfg.hc, cfg.hc_dim())),
                up: vregion(up.1, up.0.m, up.0.n),
                hc: cfg.hc,
                n_embd: d,
                hc_lr: cfg.hc_lr,
            })
        };

        let hc_attn = hc("attn")?;
        let hc_ffn = hc("mlp")?;
        let (gdn, qsa) = if cfg.layers[li] == LayerKind::Recurrent {
            // GDN.
            let qkv = packed_linear(&mut store, &st_, &meta, "linear_attn.in_proj_qkv", &steering, li)?;
            let z = packed_linear(&mut store, &st_, &meta, "linear_attn.in_proj_z", &steering, li)?;
            let outp = packed_linear(&mut store, &st_, &meta, "linear_attn.out_proj", &steering, li)?;
            let b = st_f32(&format!("{pref}.linear_attn.in_proj_b.weight"))?;
            let a = st_f32(&format!("{pref}.linear_attn.in_proj_a.weight"))?;
            ensure!(b.len() == cfg.v_heads * d && a.len() == cfg.v_heads * d, InvalidArgument, "gdn ba shapes");
            let mut ba = b;
            ba.extend_from_slice(&a);
            let a_log = st_f32(&format!("{pref}.linear_attn.A_log"))?;
            let dt = st_f32(&format!("{pref}.linear_attn.dt_bias"))?;
            let conv = st_f32(&format!("{pref}.linear_attn.conv1d.weight"))?;
            let norm = st_f32(&format!("{pref}.linear_attn.norm.weight"))?;
            ensure!(conv.len() == cfg.d_conv * cfg.conv_dim(), InvalidArgument, "gdn conv len");
            ensure!(norm.len() == cfg.v_dim, InvalidArgument, "gdn norm len");
            let w = GdnWeights {
                qkv_gate: None,
                qkv: Some(vregion(qkv.1, qkv.0.m, qkv.0.n)),
                gate: Some(vregion(z.1, z.0.m, z.0.n)),
                beta_alpha: Some(dense_region(&mut store, ba, 2 * cfg.v_heads, d)),
                beta: None,
                alpha: None,
                dt,
                a: a_log.iter().map(|&l| -l.exp()).collect(),
                conv1d: conv,
                norm,
                out: vregion(outp.1, outp.0.m, outp.0.n),
            };
            w.validate(&cfg)?;
            gdn_slot.push(Some(n_gdn));
            n_gdn += 1;
            qsa_slot.push(None);
            (Some(w), None)
        } else {
            // QSA.
            let wq = packed_linear(&mut store, &st_, &meta, "self_attn.q_proj", &steering, li)?;
            let wk = packed_linear(&mut store, &st_, &meta, "self_attn.k_proj", &steering, li)?;
            let wv = packed_linear(&mut store, &st_, &meta, "self_attn.v_proj", &steering, li)?;
            let wo = packed_linear(&mut store, &st_, &meta, "self_attn.o_proj", &steering, li)?;
            let q_norm = st_f32(&format!("{pref}.self_attn.q_norm.weight"))?;
            let k_norm = st_f32(&format!("{pref}.self_attn.k_norm.weight"))?;
            // The fused indexer projection: q rows first, then k.
            let idx = st_f32(&format!("{pref}.self_attn.indexer.index_qk_proj.weight"))?;
            let idx_q_rows = cfg.idx_heads * cfg.idx_dim;
            let idx_k_rows = cfg.idx_dim;
            ensure!(
                idx.len() == (idx_q_rows + idx_k_rows) * d,
                InvalidArgument,
                "indexer fused shape {}",
                idx.len()
            );
            let idx_q = dense_region(&mut store, idx[..idx_q_rows * d].to_vec(), idx_q_rows, d);
            let idx_k = dense_region(&mut store, idx[idx_q_rows * d..].to_vec(), idx_k_rows, d);
            let idx_q_norm = st_f32(&format!("{pref}.self_attn.indexer.q_layernorm.weight"))?;
            let idx_k_norm = st_f32(&format!("{pref}.self_attn.indexer.k_layernorm.weight"))?;
            let w = QsaWeights {
                wq: vregion(wq.1, wq.0.m, wq.0.n),
                wk: vregion(wk.1, wk.0.m, wk.0.n),
                wv: vregion(wv.1, wv.0.m, wv.0.n),
                wo: vregion(wo.1, wo.0.m, wo.0.n),
                q_norm,
                k_norm,
                idx_q,
                idx_k,
                idx_q_norm: idx_q_norm.iter().map(|w| 1.0 + w).collect(),
                idx_k_norm: idx_k_norm.iter().map(|w| 1.0 + w).collect(),
            };
            qsa_slot.push(Some(n_qsa));
            n_qsa += 1;
            gdn_slot.push(None);
            (None, Some(w))
        };

        // The shared expert (three packed linears).
        let sg = packed_linear(&mut store, &st_, &meta, "mlp.shared_expert.gate_proj", &steering, li)?;
        let su = packed_linear(&mut store, &st_, &meta, "mlp.shared_expert.up_proj", &steering, li)?;
        let sd = packed_linear(&mut store, &st_, &meta, "mlp.shared_expert.down_proj", &steering, li)?;
        let sh_gate_w = st_f32(&format!("{pref}.mlp.shared_expert_gate.weight"))?;
        let sh_gate = dense_region(&mut store, sh_gate_w, 1, d);
        let moe_l = build_lamq_moe(&mut store, &st_, &meta, li, &cfg, &opts.router_mode, &pref, &steering)?;
        lamq_moes.push(Arc::new(moe_l));

        lw_layers.push(LayerWeights {
            hc_attn,
            hc_ffn,
            gdn,
            qsa,
            moe: MoeWeights {
                router: dense_region(&mut store, vec![0.0], 1, 1),
                gate_exps: None,
                up_exps: None,
                gate_up_exps: None,
                down_exps: dense_region(&mut store, vec![0.0], 1, 1),
                shexp_router: sh_gate,
                sh_gate: vregion(sg.1, sg.0.m, sg.0.n),
                sh_up: vregion(su.1, su.0.m, su.0.n),
                sh_down: vregion(sd.1, sd.0.m, sd.0.n),
            },
        });
    }

    // ---- the head mixer, embedding, lm head, PLE ---------------------------
    let head_gamma = st_f32("model.language_model.hyper_connection_mixer.hc_norm.weight")?;
    let head_down = st_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?;
    let head_up = st_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?;
    ensure!(head_gamma.len() == cfg.hc_dim() && head_down.len() == cfg.hc_lr * cfg.hc_dim(), InvalidArgument, "head mixer shapes");
    let head_mix = HcWeights {
        gamma: head_gamma.iter().map(|w| 1.0 + w).collect(),
        down_inject: None,
        down: Some(dense_region(&mut store, head_down, cfg.hc_lr, cfg.hc_dim())),
        inject: None,
        up: dense_region(&mut store, head_up, cfg.hc_dim(), cfg.hc_lr),
        hc: cfg.hc,
        n_embd: d,
        hc_lr: cfg.hc_lr,
    };
    head_mix.validate()?;

    // The embedding.
    let embed_meta_text = std::fs::read_to_string(dir.join("embed_meta.json"))
        .map_err(|e| Error::Io(format!("read embed_meta.json: {e}")))?;
    let embed_meta = mini_json::from_slice(embed_meta_text.as_bytes())?;
    let shape = embed_meta
        .get("shape")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let (v_emb, dim_emb) = (
        shape.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize,
    );
    let embed = build_embed(&mut store, dir, v_emb, dim_emb)?;
    let embed_region = vregion(embed, v_emb, dim_emb);

    // The output head.
    let head = build_head(&mut store, dir, cfg.vocab, d)?;
    let head_region = vregion(head, cfg.vocab, d);

    // The PLE module: key/value are packed linears on the PLE layer;
    // the table is the bucketed PleTable reader.
    let mut ple = None;
    if let Some(pcfg) = cfg.ple.as_ref() {
        let pref = format!("model.language_model.layers.{}", pcfg.layer);
        let ple_st = StFile::open(dir.join(format!("layer_{:02}_packed.safetensors", pcfg.layer)))?;
        let ple_meta_text = std::fs::read_to_string(dir.join(format!("layer_{:02}_meta.json", pcfg.layer)))?;
        let ple_meta = mini_json::from_slice(ple_meta_text.as_bytes())?;
        let key = packed_linear(&mut store, &ple_st, &ple_meta, "ple.key_proj", &steering, pcfg.layer)?;
        let value = packed_linear(&mut store, &ple_st, &ple_meta, "ple.value_proj", &steering, pcfg.layer)?;
        let norm_key = st_f32(&format!("{pref}.ple.norm_key.weight"))?;
        let norm_query = st_f32(&format!("{pref}.ple.norm_query.weight"))?;
        let norm_conv = st_f32(&format!("{pref}.ple.norm_conv.weight"))?;
        let conv = st_f32(&format!("{pref}.ple.conv1d.weight"))?;
        let fold = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|w| 1.0 + w).collect() };
        let mut luts_owned = std::collections::HashMap::new();
        for (k, v) in &store.luts {
            luts_owned.insert(k.clone(), v.as_ref().clone());
        }
        let table = PleTable::open(dir, luts_owned, opts.ple_pin_bytes)?;
        let num_rows = table.num_rows;
        let tdim = table.dim;
        // The module's row width is the table's own (128), not the
        // embedding dim the HF config names.
        cfg.ple.as_mut().map(|p| p.head_dim = tdim);
        let slot = store.push(LamqTensor::Ple(Arc::new(std::sync::Mutex::new(table))));
        ple = Some(PleWeights {
            key: vregion(key.1, key.0.m, key.0.n),
            value: vregion(value.1, value.0.m, value.0.n),
            norm_key: fold(norm_key),
            norm_query: fold(norm_query),
            norm_conv: fold(norm_conv),
            conv1d: conv,
            table: vregion(slot, num_rows, tdim),
            table_scale: None,
        });
    }

    // The rope (our frozen IMRoPE).
    let rope = ImRope::new(cfg.rope_theta, cfg.rope_sections, cfg.n_rot)?;

    // Attach the store to the tier.
    tier.set_lamq(Arc::new(store));

    // The cold store: one shared LRU across the layers.
    let cold = Arc::new(ColdStore::open(dir, &layer_metas)?);
    for m in lamq_moes.iter_mut() {
        Arc::get_mut(m).map(|mm| mm.cold = Some(Arc::clone(&cold)));
    }

    // The LAMQ MoEs ride beside the GGUF-shaped MoeWeights.
    let model = Qwen4Model {
        cfg,
        tier: tier.clone(),
        layers: lw_layers,
        gdn_slot,
        qsa_slot,
        ple,
        lm_head: head_region,
        head_mix,
        embed: embed_region,
        rope,
        lamq_moe: lamq_moes,
    };
    Ok(model)
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn get_usize(v: &mini_json::Value, key: &str, default: usize) -> usize {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(default)
}

fn get_f64(v: &mini_json::Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}

/// Registers a dense f32 matrix, returning its virtual region.
fn dense_region(store: &mut LamqStore, vals: Vec<f32>, m: usize, n: usize) -> Region {
    let idx = store.push(LamqTensor::Dense(Arc::new(vals), m, n));
    vregion(idx, m, n)
}

/// The `Region` constructor for F32-shaped virtual regions.
fn vregion2(store_idx: usize, m: usize, n: usize) -> Region {
    vregion(store_idx, m, n)
}

/// Loads one packed linear (`lin.<sub>.*`) and registers it.
fn packed_linear(
    store: &mut LamqStore,
    st: &StFile,
    meta: &mini_json::Value,
    sub: &str,
    steering: &StFile,
    layer: usize,
) -> Result<(std::rc::Rc<LamqLinear>, usize)> {
    let info = meta
        .get("linears")
        .and_then(|l| l.get(sub))
        .ok_or_else(|| Error::invalid(format!("layer {layer} linear {sub} missing from meta")))?;
    let fmt = info.get("fmt").and_then(|f| f.as_str()).ok_or_else(|| Error::invalid("linear fmt"))?.to_string();
    let shape = info
        .get("shape")
        .and_then(|s| s.as_array())
        .ok_or_else(|| Error::invalid("linear shape"))?;
    let m = shape.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let n = shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let codes = st.read_raw(&format!("lin.{sub}.codes"))?;
    let scales_u16: Vec<u16> = if st.has(&format!("lin.{sub}.scales")) {
        st.read_raw(&format!("lin.{sub}.scales"))?
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    } else {
        Vec::new() // nvfp4r carries block_scales/outer instead
    };
    let s_in = if st.has(&format!("lin.{sub}.s_in")) {
        i8_signs(&st.read_raw(&format!("lin.{sub}.s_in"))?)
    } else {
        Vec::new() // nvfp4r rotates per 16-block through s_blk
    };
    let own_lut = if st.has(&format!("lin.{sub}.lut")) {
        Some(Arc::new(st.read_f32(&format!("lin.{sub}.lut"))?))
    } else {
        None
    };
    let lora_a = if steering.has(&format!("lora.{layer}.{sub}.A")) {
        Some(Arc::new(steering.read_f32(&format!("lora.{layer}.{sub}.A"))?))
    } else {
        None
    };
    let lora_b = if steering.has(&format!("lora.{layer}.{sub}.B")) {
        Some(Arc::new(steering.read_f32(&format!("lora.{layer}.{sub}.B"))?))
    } else {
        None
    };
    let row_scale = if steering.has(&format!("stage4_row_scale.{layer}.{sub}")) {
        Some(Arc::new(steering.read_f32(&format!("stage4_row_scale.{layer}.{sub}"))?))
    } else {
        None
    };
    let nv = if fmt == "nvfp4r" {
        let block_scales = st.read_raw(&format!("lin.{sub}.block_scales"))?;
        let outer = st.read_f32(&format!("lin.{sub}.outer"))?;
        let s_blk_raw = st.read_raw(&format!("lin.{sub}.s_blk"))?;
        let mut s_blk = [1.0f32; 16];
        for (s, b) in s_blk.iter_mut().zip(s_blk_raw.iter()) {
            *s = if i8::from_le_bytes([*b]) >= 0 { 1.0 } else { -1.0 };
        }
        Some(Nvfp4 { codes: Arc::new(codes.clone()), block_scales: Arc::new(block_scales), outer: outer[0], s_blk })
    } else {
        None
    };
    let lin = LamqLinear {
        fmt,
        m,
        n,
        codes: Arc::new(codes),
        scales: Arc::new(scales_u16),
        lut: own_lut,
        s_in: Arc::new(s_in),
        s_out: None,
        row_scale,
        lora_a,
        lora_b,
        nv,
    };
    let idx = store.push(LamqTensor::Packed(Arc::new(lin.clone_shallow())));
    Ok((std::rc::Rc::new(lin), idx))
}

/// Builds the bucketed embedding store entry.
fn build_embed(store: &mut LamqStore, dir: &Path, vocab: usize, dim: usize) -> Result<usize> {
    let st = StFile::open(dir.join("embed_packed.safetensors"))?;
    let meta_text = std::fs::read_to_string(dir.join("embed_meta.json"))
        .map_err(|e| Error::Io(format!("read embed_meta.json: {e}")))?;
    let meta = mini_json::from_slice(meta_text.as_bytes())?;
    let mut buckets = Vec::new();
    let mut row_to_bucket = vec![0u8; vocab];
    let mut row_to_local = vec![0u32; vocab];
    for b in meta.get("buckets").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let kb = b.get("bucket").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let fmt = b.get("fmt").and_then(|x| x.as_str()).unwrap_or("fp16").to_string();
        let m = b.get("rows").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let lut = if st.has(&format!("b{kb}.lut")) {
            Some(Arc::new(st.read_f32(&format!("b{kb}.lut"))?))
        } else {
            None
        };
        // The bucket's rows tensor carries its vocab ids.
        let rows: Vec<u32> = st
            .read_raw(&format!("b{kb}.rows"))?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (loc, &vr) in rows.iter().enumerate() {
            if (vr as usize) < vocab {
                row_to_bucket[vr as usize] = kb as u8;
                row_to_local[vr as usize] = loc as u32;
            }
        }
        let payload = if fmt == "fp16" {
            st.read_raw(&format!("b{kb}.dense"))?
        } else {
            st.read_raw(&format!("b{kb}.codes"))?
        };
        let scales = if fmt == "fp16" {
            Vec::new()
        } else {
            st.read_raw(&format!("b{kb}.scales"))?
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let signs = if fmt == "fp16" { Vec::new() } else { i8_signs(&st.read_raw(&format!("b{kb}.s_in"))?) };
        buckets.push(EmbedBucket {
            fmt,
            m,
            codes: Arc::new(payload),
            scales: Arc::new(scales),
            s_in: Arc::new(signs),
            lut,
        });
    }
    let embed = LamqEmbed {
        dim,
        row_to_bucket: Arc::new(row_to_bucket),
        row_to_local: Arc::new(row_to_local),
        buckets,
    };
    Ok(store.push(LamqTensor::Embed(Arc::new(embed))))
}

/// Builds the bucketed output-head store entry.
fn build_head(store: &mut LamqStore, dir: &Path, vocab: usize, dim: usize) -> Result<usize> {
    let st = StFile::open(dir.join("head_packed.safetensors"))?;
    let meta_text = std::fs::read_to_string(dir.join("head_meta.json"))
        .map_err(|e| Error::Io(format!("read head_meta.json: {e}")))?;
    let meta = mini_json::from_slice(meta_text.as_bytes())?;
    let mut buckets = Vec::new();
    for b in meta.get("buckets").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let kb = b.get("bucket").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let fmt = b.get("fmt").and_then(|x| x.as_str()).unwrap_or("fp16").to_string();
        let m = b.get("rows").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let lut = if st.has(&format!("b{kb}.lut")) {
            Some(Arc::new(st.read_f32(&format!("b{kb}.lut"))?))
        } else {
            None
        };
        let fmt_name = fmt.clone();
        buckets.push(HeadBucket {
            fmt: fmt_name,
            m,
            rows: Arc::new(
                st.read_raw(&format!("b{kb}.rows"))?
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            ),
            codes: Arc::new(if fmt == "fp16" {
                st.read_raw(&format!("b{kb}.dense"))?
            } else {
                st.read_raw(&format!("b{kb}.codes"))?
            }),
            scales: Arc::new(if fmt == "fp16" {
                Vec::new()
            } else {
                st.read_raw(&format!("b{kb}.scales"))?
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect()
            }),
            s_in: Arc::new(if fmt == "fp16" { Vec::new() } else { i8_signs(&st.read_raw(&format!("b{kb}.s_in"))?) }),
            lut,
        });
    }
    Ok(store.push(LamqTensor::Head(Arc::new(LamqHead { dim, vocab, buckets }))))
}

/// The LAMQ MoE for one layer.
pub struct LamqMoe {
    /// The router (dense f32) for the active mode.
    pub router: Region,
    /// The shared expert's sigmoid-gate router region.
    pub shexp_router: Region,
    /// Shared expert gate/up/down regions.
    pub sh_gate: Region,
    pub sh_up: Region,
    pub sh_down: Region,
    /// Per-expert gu format ids.
    pub gu_fmt: Vec<u8>,
    /// Per-expert dn format ids.
    pub dn_fmt: Vec<u8>,
    /// Per-expert hot gu slot (-1 cold).
    pub gu_slot: Vec<i32>,
    /// Per-expert hot dn slot.
    pub dn_slot: Vec<i32>,
    /// The shared gu input signs.
    pub gu_s_in: Arc<Vec<f32>>,
    /// Hot slabs per side per format: (fmt, codes, scales, s_out, s_in).
    pub gu_slabs: Vec<HotSlab>,
    pub dn_slabs: Vec<HotSlab>,
    /// The cold store (shared across layers).
    pub cold: Option<Arc<ColdStore>>,
    /// The store (LUTs).
    pub store: Option<Arc<LamqStore>>,
    /// The layer index.
    pub layer: usize,
}

impl LamqMoe {
    /// Attaches the shared store (LUTs).
    pub fn set_store(&mut self, store: Arc<LamqStore>) {
        self.store = Some(store);
    }
}

/// One hot expert slab (per side, per format).
pub struct HotSlab {
    /// The format.
    pub fmt: String,
    /// Rows per expert (2I for gu, H for dn).
    pub rows: usize,
    /// The columns.
    pub n: usize,
    /// The codes (slots × rows × row-bytes).
    pub codes: Arc<Vec<u8>>,
    /// Per-slot per-row f16 scales.
    pub scales: Arc<Vec<u16>>,
    /// Per-slot output signs (when rotated).
    pub s_out: Option<Arc<Vec<Vec<f32>>>>,
    /// Per-slot input signs (dn side only).
    pub s_in: Option<Arc<Vec<Vec<f32>>>>,
}

impl LamqLinear {
    /// A shallow clone for registration (the Arcs share, the NVFP4
    /// parts carry over).
    fn clone_shallow(&self) -> LamqLinear {
        LamqLinear {
            fmt: self.fmt.clone(),
            m: self.m,
            n: self.n,
            codes: Arc::clone(&self.codes),
            scales: Arc::clone(&self.scales),
            lut: self.lut.clone(),
            s_in: Arc::clone(&self.s_in),
            s_out: self.s_out.clone(),
            row_scale: self.row_scale.clone(),
            lora_a: self.lora_a.clone(),
            lora_b: self.lora_b.clone(),
            nv: self.nv.as_ref().map(|v| Nvfp4 {
                codes: Arc::clone(&v.codes),
                block_scales: Arc::clone(&v.block_scales),
                outer: v.outer,
                s_blk: v.s_blk,
            }),
        }
    }
}

fn build_lamq_moe(
    store: &mut LamqStore,
    st: &StFile,
    meta: &mini_json::Value,
    layer: usize,
    cfg: &Qwen4Config,
    mode: &str,
    pref: &str,
    steering: &StFile,
) -> Result<LamqMoe> {
    let _ = pref;
    // The router for the requested mode.
    let router_w = steering.read_f32(&format!("split.routers.{mode}.layer_{layer:02}"))?;
    ensure!(router_w.len() == cfg.n_expert * cfg.n_embd, InvalidArgument, "router {layer} shape");
    let router = dense_region(store, router_w, cfg.n_expert, cfg.n_embd);
    let sh_gate_w = steering.read_f32(&format!("model.language_model.layers.{layer}.mlp.shared_expert_gate.weight"))?;
    let shexp_router = dense_region(store, sh_gate_w, 1, cfg.n_embd);

    let gu_fmt = st.read_raw("exp.gu.fmt")?;
    let dn_fmt = st.read_raw("exp.dn.fmt")?;
    let gu_slot: Vec<i32> = read_i32(st, "exp.gu.hot_slot")?;
    let dn_slot: Vec<i32> = read_i32(st, "exp.dn.hot_slot")?;
    let gu_s_in = Arc::new(i8_signs(&st.read_raw("exp.gu.s_in")?));
    let h = cfg.n_embd;
    let i_ff = cfg.n_ff_exp;

    let mut gu_slabs = Vec::new();
    let mut dn_slabs = Vec::new();
    let exp = meta.get("experts").ok_or_else(|| Error::invalid("experts meta"))?;
    for side in 0..2 {
        let side_name = if side == 0 { "gu" } else { "dn" };
        let formats = exp
            .get(&format!("{side_name}_formats"))
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        for (fmt, _info) in formats {
            let present = st.has(&format!("exp.{side_name}.{fmt}.codes"));
            if !present {
                continue;
            }
            let codes = Arc::new(st.read_raw(&format!("exp.{side_name}.{fmt}.codes"))?);
            let scales = Arc::new(
                st.read_raw(&format!("exp.{side_name}.{fmt}.scales"))?
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            );
            let (rows, n) = if side == 0 { (2 * i_ff, h) } else { (h, i_ff) };
            let s_out = if st.has(&format!("exp.{side_name}.{fmt}.s_out_bits")) {
                let bits = st.read_raw(&format!("exp.{side_name}.{fmt}.s_out_bits"))?;
                let width = if side == 0 { 2 * i_ff } else { h };
                let per = width.div_ceil(8);
                let n_slots = bits.len() / per;
                let mut all = Vec::with_capacity(n_slots);
                for s in 0..n_slots {
                    all.push(lf::unpack_signs(&bits[s * per..(s + 1) * per], width));
                }
                Some(Arc::new(all))
            } else {
                None
            };
            let s_in = if st.has(&format!("exp.{side_name}.{fmt}.s_in_bits")) {
                let bits = st.read_raw(&format!("exp.{side_name}.{fmt}.s_in_bits"))?;
                let width = i_ff;
                let per = width.div_ceil(8);
                let n_slots = bits.len() / per;
                let mut all = Vec::with_capacity(n_slots);
                for s in 0..n_slots {
                    all.push(lf::unpack_signs(&bits[s * per..(s + 1) * per], width));
                }
                Some(Arc::new(all))
            } else {
                None
            };
            let slab = HotSlab { fmt: fmt.clone(), rows, n, codes, scales, s_out, s_in };
            if side == 0 {
                gu_slabs.push(slab);
            } else {
                dn_slabs.push(slab);
            }
        }
    }
    // The shared expert linears (registered as regular packed linears).
    let sg = packed_linear(store, st, meta, "mlp.shared_expert.gate_proj", steering, layer)?;
    let su = packed_linear(store, st, meta, "mlp.shared_expert.up_proj", steering, layer)?;
    let sd = packed_linear(store, st, meta, "mlp.shared_expert.down_proj", steering, layer)?;

    Ok(LamqMoe {
        router,
        shexp_router,
        sh_gate: vregion2(sg.1, sg.0.m, sg.0.n),
        sh_up: vregion2(su.1, su.0.m, su.0.n),
        sh_down: vregion2(sd.1, sd.0.m, sd.0.n),
        gu_fmt,
        dn_fmt,
        gu_slot,
        dn_slot,
        gu_s_in,
        gu_slabs,
        dn_slabs,
        cold: None,
        store: None,
        layer,
    })
}

fn read_i32(st: &StFile, name: &str) -> Result<Vec<i32>> {
    Ok(st
        .read_raw(name)?
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
