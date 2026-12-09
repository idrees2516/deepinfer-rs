//! The MTP (multi-token prediction) head of qwen4exp — the block that
//! rides at `blk.<n_layer>` with `nextn_predict_layers = 1`, read out of
//! llama.cpp's `llama_model_qwen4exp::graph_mtp` + the `draft-mtp` driver
//! of `common/speculative.cpp`.
//!
//! One MTP step at position `r` pairs the **target's** final wide
//! residual `h_nextn(r-1)` (`[hhc * n_embd]`, pre head-mixer) with the
//! embedding of the token at `r`:
//!
//! ```text
//! e_norm = rmsnorm(embd(tok_r), enorm)          ([n_embd], flat)
//! h_norm = rmsnorm(h(r-1),      hnorm)          ([hc*n_embd], flat — not grouped)
//! res[c] = W_eh · [e_norm ; h_norm_c]           (per stream, e first — eh_proj)
//! → the block: hc attn mix → mixer (GDN or QSA, own state) → combine
//!              hc ffn mix  → MoE                    → combine
//! h_out   = res                                (the next step's h; the anchor
//!                                               the verifier re-extracts)
//! logits = lm_head(head_mix(h_out))            (the shared head)
//! ```
//!
//! The catch-up contract: the MTP block keeps its own state in sync with
//! the committed sequence by processing committed tokens with the
//! target's `h_nextn` rows as their `h` inputs (position `r` pairs with
//! `h(r-1)`; the first position pairs with zeros). Drafting chains its
//! own `h_out` from step to step. Rejected drafts leave stale cells
//! beyond the committed prefix, which later processing overwrites
//! positionally — they are never visible to a causal read.

use deepinfer_core::{ensure, Error, Result};

use crate::config::Qwen4Config;
use crate::gdn::{forward_chunk as gdn_forward, GdnScratch, GdnState, GdnWeights};
use crate::hc::{HcScratch, HcWeights};
use crate::model::dequant_f32;
use crate::moe::{forward_chunk as moe_forward, MoeScratch, MoeWeights};
use crate::qsa::{forward_chunk as qsa_forward, QsaCache, QsaScratch, QsaWeights};
use crate::rope::{rmsnorm_into, ImRope};
use crate::tensors::TensorMap;
use crate::tier::{project, Region, WeightTier};

/// The MTP head: the `nextn` projection plus the full block at
/// `blk.<n_layer>` and its own head mixer.
#[derive(Debug, Clone)]
pub struct MtpWeights {
    /// `nextn.eh_proj` `[2*n_embd, n_embd]`.
    pub eh_proj: Region,
    /// `nextn.enorm` `[n_embd]` (flat over the embedding row).
    pub enorm: Vec<f32>,
    /// `nextn.hnorm` `[hc*n_embd]` (flat over the whole wide residual).
    pub hnorm: Vec<f32>,
    /// The block's pre-attention hc mixer.
    pub hc_attn: HcWeights,
    /// The block's pre-FFN hc mixer.
    pub hc_ffn: HcWeights,
    /// The GDN mixer (when the block is a linear-attention layer).
    pub gdn: Option<GdnWeights>,
    /// The QSA mixer (when the block is a full-attention layer).
    pub qsa: Option<QsaWeights>,
    /// The block's MoE.
    pub moe: MoeWeights,
    /// `nextn.hc_head_*` — the block's own output head mixer.
    pub head_mix: HcWeights,
}

impl MtpWeights {
    /// Resolves the MTP block at `blk.<cfg.n_layer>` (the loader's trunk
    /// stops at `n_layer`, so the whole block belongs to this head).
    ///
    /// # Errors
    /// Every loader error names the missing tensor or the bad shape.
    pub fn load(map: &TensorMap, cfg: &Qwen4Config, tier: &WeightTier) -> Result<MtpWeights> {
        let il = cfg.n_layer;
        let d = cfg.n_embd;
        let name = |p: &str| format!("blk.{il}.{p}");
        let span = |p: &str| map.span(p);
        let opt = |p: &str| map.opt_span(p);
        let small = |p: &str| -> Result<Vec<f32>> {
            dequant_f32(tier, span(p)?).map_err(|e| Error::invalid(format!("mtp {p}: {e}")))
        };

        let eh_proj = Region::from_span(span(&name("nextn.eh_proj.weight"))?)?;
        ensure!(eh_proj.in_len == 2 * d, InvalidArgument, "mtp eh_proj in {}", eh_proj.in_len);
        ensure!(eh_proj.out_len == d, InvalidArgument, "mtp eh_proj out {}", eh_proj.out_len);
        let enorm = small(&name("nextn.enorm.weight"))?;
        ensure!(enorm.len() == d, InvalidArgument, "mtp enorm size {}", enorm.len());
        let hnorm = small(&name("nextn.hnorm.weight"))?;
        ensure!(hnorm.len() == cfg.hc_dim(), InvalidArgument, "mtp hnorm size {}", hnorm.len());

        let hc = |which: &str| -> Result<HcWeights> {
            let w = HcWeights {
                gamma: small(&name(&format!("hc_{which}_norm.weight")))?,
                down_inject: opt(&name(&format!("hc_{which}_down_inject.weight")))
                    .map(Region::from_span)
                    .transpose()?,
                down: opt(&name(&format!("hc_{which}_down.weight"))).map(Region::from_span).transpose()?,
                inject: opt(&name(&format!("hc_{which}_inject.weight"))).map(Region::from_span).transpose()?,
                up: Region::from_span(span(&name(&format!("hc_{which}_up.weight")))?)?,
                hc: cfg.hc,
                n_embd: d,
                hc_lr: cfg.hc_lr,
            };
            w.validate()?;
            Ok(w)
        };

        let mut gdn = None;
        let mut qsa = None;
        if opt(&name("attn_q.weight")).is_some() {
            let w = QsaWeights {
                wq: Region::from_span(span(&name("attn_q.weight"))?)?,
                wk: Region::from_span(span(&name("attn_k.weight"))?)?,
                wv: Region::from_span(span(&name("attn_v.weight"))?)?,
                wo: Region::from_span(span(&name("attn_output.weight"))?)?,
                q_norm: dequant_f32(tier, span(&name("attn_q_norm.weight"))?)?,
                k_norm: dequant_f32(tier, span(&name("attn_k_norm.weight"))?)?,
                idx_q: Region::from_span(span(&name("indexer.q_proj.weight"))?)?,
                idx_k: Region::from_span(span(&name("indexer.k_proj.weight"))?)?,
                idx_q_norm: dequant_f32(tier, span(&name("indexer.q_norm.weight"))?)?,
                idx_k_norm: dequant_f32(tier, span(&name("indexer.k_norm.weight"))?)?,
            };
            qsa = Some(w);
        } else {
            let w = GdnWeights {
                qkv_gate: opt(&name("attn_qkv_gate.weight")).map(Region::from_span).transpose()?,
                qkv: opt(&name("attn_qkv.weight")).map(Region::from_span).transpose()?,
                gate: opt(&name("attn_gate.weight")).map(Region::from_span).transpose()?,
                beta_alpha: opt(&name("ssm_beta_alpha.weight")).map(Region::from_span).transpose()?,
                beta: opt(&name("ssm_beta.weight")).map(Region::from_span).transpose()?,
                alpha: opt(&name("ssm_alpha.weight")).map(Region::from_span).transpose()?,
                dt: dequant_f32(tier, span(&name("ssm_dt.bias"))?)?,
                a: dequant_f32(tier, span(&name("ssm_a"))?)?,
                conv1d: dequant_f32(tier, span(&name("ssm_conv1d.weight"))?)?,
                norm: dequant_f32(tier, span(&name("ssm_norm.weight"))?)?,
                out: Region::from_span(span(&name("ssm_out.weight"))?)?,
            };
            w.validate(cfg)?;
            gdn = Some(w);
        }

        let moe = MoeWeights {
            router: Region::from_span(span(&name("ffn_gate_inp.weight"))?)?,
            gate_exps: opt(&name("ffn_gate_exps.weight")).map(Region::from_span).transpose()?,
            up_exps: opt(&name("ffn_up_exps.weight")).map(Region::from_span).transpose()?,
            gate_up_exps: opt(&name("ffn_gate_up_exps.weight")).map(Region::from_span).transpose()?,
            down_exps: Region::from_span(span(&name("ffn_down_exps.weight"))?)?,
            shexp_router: Region::from_span(span(&name("ffn_gate_inp_shexp.weight"))?)?,
            sh_gate: Region::from_span(span(&name("ffn_gate_shexp.weight"))?)?,
            sh_up: Region::from_span(span(&name("ffn_up_shexp.weight"))?)?,
            sh_down: Region::from_span(span(&name("ffn_down_shexp.weight"))?)?,
        };
        moe.validate(cfg)?;

        let head_mix = HcWeights {
            gamma: small(&name("nextn.hc_head_norm.weight"))?,
            down_inject: None,
            down: Some(Region::from_span(span(&name("nextn.hc_head_down.weight"))?)?),
            inject: None,
            up: Region::from_span(span(&name("nextn.hc_head_up.weight"))?)?,
            hc: cfg.hc,
            n_embd: d,
            hc_lr: cfg.hc_lr,
        };
        head_mix.validate()?;

        Ok(MtpWeights { eh_proj, enorm, hnorm, hc_attn: hc("attn")?, hc_ffn: hc("ffn")?, gdn, qsa, moe, head_mix })
    }
}

/// The MTP block's own state (the mixer's cache; there is no PLE here).
pub struct MtpState {
    /// The GDN state (when the block is linear attention).
    pub gdn: Option<GdnState>,
    /// The QSA cache (when the block is full attention).
    pub qsa: Option<QsaCache>,
}

impl MtpState {
    /// Allocates for `cap` context positions, matching the block's mixer.
    #[must_use]
    pub fn new(cfg: &Qwen4Config, cap: usize, w: &MtpWeights) -> MtpState {
        MtpState {
            gdn: w.gdn.as_ref().map(|_| GdnState::new(cfg)),
            qsa: w.qsa.as_ref().map(|_| QsaCache::new(cfg, cap)),
        }
    }
}

/// Reusable MTP scratch.
#[derive(Default)]
pub struct MtpScratch {
    hc: HcScratch,
    gdn: GdnScratch,
    qsa: QsaScratch,
    moe: MoeScratch,
    emb: Vec<f32>,
    e_norm: Vec<f32>,
    h_norm: Vec<f32>,
    eh_in: Vec<f32>,
    res: Vec<f32>,
    mixed: Vec<f32>,
    inject: Vec<f32>,
    block: Vec<f32>,
    head: Vec<f32>,
    inj_head: Vec<f32>,
    dequant: Vec<f32>,
    logits: Vec<f32>,
}

/// Forward a chunk of `tokens` at positions `[pos_start, pos_start + T)`
/// through the MTP block; `h_in` holds one `[hc * n_embd]` row per token
/// (the pairing h of that position — the target's `h_nextn(r-1)` for
/// catch-up, the previous step's own `h_out` for drafting). Returns the
/// block's wide residual `h_out` per token (`T * hc * n_embd` values).
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier errors; capacity errors
/// when the QSA cache overflows.
pub fn forward_chunk(
    tier: &WeightTier,
    w: &MtpWeights,
    cfg: &Qwen4Config,
    st: &mut MtpState,
    sc: &mut MtpScratch,
    embed: &Region,
    rope: &ImRope,
    tokens: &[u32],
    h_in: &[f32],
    pos_start: usize,
) -> Result<Vec<f32>> {
    let d = cfg.n_embd;
    let hc = cfg.hc;
    let hcd = hc * d;
    let t_count = tokens.len();
    ensure!(t_count > 0, InvalidArgument, "an mtp forward needs at least one token");
    ensure!(
        h_in.len() == t_count * hcd,
        DimensionMismatch,
        "mtp h_in has {} values, {t_count} x {hcd} expected",
        h_in.len()
    );

    // 1. The embeddings and both norms, per token.
    sc.emb.clear();
    sc.emb.resize(t_count * d, 0.0);
    let rows: Vec<u64> = tokens.iter().map(|&t| u64::from(t)).collect();
    tier.gather_rows(embed, &rows, &mut sc.emb)?;
    sc.e_norm.clear();
    sc.e_norm.resize(t_count * d, 0.0);
    sc.h_norm.clear();
    sc.h_norm.resize(t_count * hcd, 0.0);
    for t in 0..t_count {
        rmsnorm_into(&sc.emb[t * d..(t + 1) * d], &w.enorm, cfg.rms_eps, &mut sc.e_norm[t * d..(t + 1) * d]);
        rmsnorm_into(&h_in[t * hcd..(t + 1) * hcd], &w.hnorm, cfg.rms_eps, &mut sc.h_norm[t * hcd..(t + 1) * hcd]);
    }

    // 2. eh_proj per (token, stream): x = [e_norm ; h_norm_c], one row
    //    each. T == 1 runs per-stream GEMVs (the decode path); larger
    //    chunks batch every (t, c) row through the GEMM path.
    sc.eh_in.clear();
    sc.eh_in.resize(t_count * hc * 2 * d, 0.0);
    for t in 0..t_count {
        for c in 0..hc {
            let row = t * hc + c;
            let dst = &mut sc.eh_in[row * 2 * d..(row + 1) * 2 * d];
            dst[..d].copy_from_slice(&sc.e_norm[t * d..(t + 1) * d]);
            dst[d..].copy_from_slice(&sc.h_norm[t * hcd + c * d..t * hcd + (c + 1) * d]);
        }
    }
    sc.res.clear();
    sc.res.resize(t_count * hcd, 0.0);
    if t_count == 1 {
        for c in 0..hc {
            let src = &sc.eh_in[c * 2 * d..(c + 1) * 2 * d];
            let dst = &mut sc.res[c * d..(c + 1) * d];
            tier.gemv(&w.eh_proj, src, dst)?;
        }
    } else {
        let mut out = vec![0.0f32; t_count * hc * d];
        project(tier, &w.eh_proj, &sc.eh_in, t_count * hc, &mut out, &mut sc.dequant)?;
        for t in 0..t_count {
            for c in 0..hc {
                let row = t * hc + c;
                sc.res[t * hcd + c * d..t * hcd + (c + 1) * d].copy_from_slice(&out[row * d..(row + 1) * d]);
            }
        }
    }

    // 3. The block: attn mix → mixer → combine, ffn mix → MoE → combine.
    sc.mixed.clear();
    sc.mixed.resize(t_count * d, 0.0);
    sc.inject.clear();
    sc.inject.resize(t_count * hc, 0.0);
    w.hc_attn.mix_chunk(tier, &sc.res, cfg.rms_eps, &mut sc.mixed, &mut sc.inject, &mut sc.hc)?;
    sc.block.clear();
    sc.block.resize(t_count * d, 0.0);
    match (&w.gdn, &w.qsa, &mut st.gdn, &mut st.qsa) {
        (Some(g), None, Some(gs), None) => {
            gdn_forward(tier, g, cfg, gs, &mut sc.gdn, &sc.mixed, &mut sc.block)?;
        }
        (None, Some(q), None, Some(qc)) => {
            qsa_forward(tier, q, cfg, qc, rope, &mut sc.qsa, &sc.mixed, pos_start, &mut sc.block)?;
        }
        _ => return Err(Error::invalid("the mtp block has no mixer")),
    }
    for t in 0..t_count {
        HcWeights::combine(
            &mut sc.res[t * hcd..(t + 1) * hcd],
            &sc.block[t * d..(t + 1) * d],
            &sc.inject[t * hc..(t + 1) * hc],
        );
    }
    w.hc_ffn.mix_chunk(tier, &sc.res, cfg.rms_eps, &mut sc.mixed, &mut sc.inject, &mut sc.hc)?;
    sc.block.fill(0.0);
    moe_forward(tier, &w.moe, cfg, &mut sc.moe, &sc.mixed, &mut sc.block)?;
    for t in 0..t_count {
        HcWeights::combine(
            &mut sc.res[t * hcd..(t + 1) * hcd],
            &sc.block[t * d..(t + 1) * d],
            &sc.inject[t * hc..(t + 1) * hc],
        );
    }
    Ok(std::mem::take(&mut sc.res))
}

/// The draft head: the block's own head mixer over its wide residual,
/// then the shared lm head — the logits of the token **after** the last
/// position the block processed.
///
/// # Errors
/// Tier errors; [`Error::DimensionMismatch`] on shapes.
pub fn logits_for(
    tier: &WeightTier,
    w: &MtpWeights,
    cfg: &Qwen4Config,
    sc: &mut MtpScratch,
    lm_head: &Region,
    h_row: &[f32],
) -> Result<Vec<f32>> {
    let d = cfg.n_embd;
    ensure!(h_row.len() == cfg.hc_dim(), DimensionMismatch, "mtp head h row has {} values", h_row.len());
    sc.head.clear();
    sc.head.resize(d, 0.0);
    sc.inj_head.clear();
    sc.inj_head.resize(cfg.hc, 0.0);
    w.head_mix.mix_chunk(tier, h_row, cfg.rms_eps, &mut sc.head, &mut sc.inj_head, &mut sc.hc)?;
    sc.logits.clear();
    sc.logits.resize(cfg.vocab, 0.0);
    tier.gemv_par(lm_head, &sc.head, &mut sc.logits)?;
    Ok(sc.logits.clone())
}
