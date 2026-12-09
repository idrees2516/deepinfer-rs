//! The MoE layer: softmax routing over 256 experts, top-8 selection
//! (descending, ties to the lower expert id), weights normalized by the
//! clamped top-k sum, plus a shared expert gated by its own sigmoid
//! scalar router — exactly `build_moe_ffn(… SOFTMAX …)` +
//! the Qwen3Next shared-expert wiring.
//!
//! Expert weights stream through the tier as per-expert sub-regions:
//! routing notes each expert in the admission sketch and the prefetch
//! lane either admits it to the slab cache (re-selected = hot) or warms
//! its pages as a CLOCK transient — the expert-locality tier over the
//! most abundant storage. Prefill keeps the same per-(token, expert)
//! order as decode, so both paths are bit-identical per call.

use deepinfer_core::{ensure, Result};

use crate::config::Qwen4Config;
use crate::rope::silu;
use crate::tier::{project, Region, WeightTier};

/// The clamp floor of the routing-weight normalization (the smallest F16
/// normal, as the reference's `weights_sum` clamp).
const WEIGHT_SUM_FLOOR: f32 = 1.0 / 16384.0; // 2^-14, the F16 smallest normal

/// One MoE layer's weights.
#[derive(Debug, Clone)]
pub struct MoeWeights {
    /// The router `[n_embd, n_expert]`.
    pub router: Region,
    /// The per-expert gate `[n_embd, n_ff, n_expert]` (when unmerged).
    pub gate_exps: Option<Region>,
    /// The per-expert up `[n_embd, n_ff, n_expert]` (when unmerged).
    pub up_exps: Option<Region>,
    /// The merged per-expert gate|up `[n_embd, 2*n_ff, n_expert]`
    /// (gate rows first — the converter's `create_tensor_gate_up_exps`).
    pub gate_up_exps: Option<Region>,
    /// The per-expert down `[n_ff, n_embd, n_expert]`.
    pub down_exps: Region,
    /// The shared-expert scalar router `[n_embd, 1]`.
    pub shexp_router: Region,
    /// The shared expert gate `[n_embd, n_ff_shexp]`.
    pub sh_gate: Region,
    /// The shared expert up `[n_embd, n_ff_shexp]`.
    pub sh_up: Region,
    /// The shared expert down `[n_ff_shexp, n_embd]`.
    pub sh_down: Region,
}

impl MoeWeights {
    /// Validates the expert geometry.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a missing gate/up source or a shape
    /// disagreement.
    pub fn validate(&self, cfg: &Qwen4Config) -> Result<()> {
        ensure!(
            self.gate_up_exps.is_some() || (self.gate_exps.is_some() && self.up_exps.is_some()),
            InvalidArgument,
            "moe needs the merged gate_up experts or both separate halves"
        );
        if let Some(g) = &self.gate_up_exps {
            ensure!(g.in_len == cfg.n_embd, InvalidArgument, "moe gate_up in {}", g.in_len);
            ensure!(g.out_len == 2 * cfg.n_ff_exp * cfg.n_expert, InvalidArgument, "moe gate_up out {}", g.out_len);
        }
        Ok(())
    }

    fn expert_rows(&self, cfg: &Qwen4Config, e: usize) -> Result<(Option<Region>, Region)> {
        let n_ff = cfg.n_ff_exp;
        let gate_up = self.gate_up_exps.as_ref().map(|r| r.sub_rows(e * 2 * n_ff, 2 * n_ff)).transpose()?;
        let down = self.down_exps.sub_rows(e * cfg.n_embd, cfg.n_embd)?;
        Ok((gate_up, down))
    }

    fn expert_gate_up(
        &self,
        cfg: &Qwen4Config,
        e: usize,
        gate: &mut Vec<f32>,
        up: &mut Vec<f32>,
        tier: &WeightTier,
        x: &[f32],
    ) -> Result<()> {
        let n_ff = cfg.n_ff_exp;
        if let Some(gu) = self.gate_up_exps.as_ref().map(|r| r.sub_rows(e * 2 * n_ff, 2 * n_ff)).transpose()? {
            let mut both = vec![0.0f32; 2 * n_ff];
            tier.gemv(&gu, x, &mut both)?;
            gate.clear();
            gate.extend_from_slice(&both[..n_ff]);
            up.clear();
            up.extend_from_slice(&both[n_ff..]);
        } else {
            gate.clear();
            gate.resize(n_ff, 0.0);
            let gr = self.gate_exps.as_ref().expect("validated").sub_rows(e * n_ff, n_ff)?;
            tier.gemv(&gr, x, gate)?;
            up.clear();
            up.resize(n_ff, 0.0);
            let ur = self.up_exps.as_ref().expect("validated").sub_rows(e * n_ff, n_ff)?;
            tier.gemv(&ur, x, up)?;
        }
        Ok(())
    }
}

/// The routing result for one token: selected experts (descending score,
/// ties to the lower id) and their normalized weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// Selected expert ids, score-descending.
    pub experts: Vec<usize>,
    /// The normalized weights, parallel to `experts`.
    pub weights: Vec<f32>,
}

/// Softmax-top-k routing for one token's router logits.
#[must_use]
pub fn route(logits: &[f32], n_used: usize) -> Routing {
    let n = logits.len();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = probs.iter().map(|v| f64::from(*v)).sum();
    let inv = 1.0 / sum;
    for p in &mut probs {
        *p *= inv as f32;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    order.truncate(n_used);
    let total: f32 = order.iter().map(|&i| probs[i]).sum();
    let denom = total.max(WEIGHT_SUM_FLOOR);
    let weights = order.iter().map(|&i| probs[i] / denom).collect();
    Routing { experts: order, weights }
}

/// Reusable scratch for one MoE layer forward.
#[derive(Debug, Default)]
pub struct MoeScratch {
    logits: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    expert_out: Vec<f32>,
    shexp: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_up: Vec<f32>,
    sh_hidden: Vec<f32>,
    dequant: Vec<f32>,
}

/// Forward one chunk (`x [T * n_embd]` in, `out [T * n_embd]` out).
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier errors.
pub fn forward_chunk(
    tier: &WeightTier,
    w: &MoeWeights,
    cfg: &Qwen4Config,
    s: &mut MoeScratch,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let d = cfg.n_embd;
    let t_count = x.len() / d;
    ensure!(x.len() == t_count * d, DimensionMismatch, "moe x shape");
    ensure!(out.len() == t_count * d, DimensionMismatch, "moe out shape");
    out.fill(0.0);

    // Router logits, batched.
    s.logits.clear();
    s.logits.resize(t_count * cfg.n_expert, 0.0);
    project(tier, &w.router, x, t_count, &mut s.logits, &mut s.dequant)?;

    // Per token: top-8 experts (desc), weighted sum in that order, then
    // the sigmoid-gated shared expert.
    for t in 0..t_count {
        let xt = &x[t * d..(t + 1) * d];
        let r = route(&s.logits[t * cfg.n_expert..(t + 1) * cfg.n_expert], cfg.n_expert_used);
        // Expert streaming: note the routed experts and warm them (slab
        // for the hot ones, pages for the transients) while the earlier
        // experts of this token compute.
        let n_ff = cfg.n_ff_exp;
        for &e in &r.experts {
            let gu = w.gate_up_exps.as_ref().map(|r| r.sub_rows(e * 2 * n_ff, 2 * n_ff)).transpose().ok().flatten();
            if let Some(g) = gu {
                tier.prefetch_expert(&g);
            } else {
                let g = w.gate_exps.as_ref().map(|r| r.sub_rows(e * n_ff, n_ff)).transpose().ok().flatten();
                let u = w.up_exps.as_ref().map(|r| r.sub_rows(e * n_ff, n_ff)).transpose().ok().flatten();
                if let Some(g) = g {
                    tier.prefetch_expert(&g);
                }
                if let Some(u) = u {
                    tier.prefetch_expert(&u);
                }
            }
            if let Ok(dn) = w.down_exps.sub_rows(e * cfg.n_embd, cfg.n_embd) {
                tier.prefetch_expert(&dn);
            }
        }
        let mut acc = vec![0.0f32; d];
        for (k, &e) in r.experts.iter().enumerate() {
            w.expert_gate_up(cfg, e, &mut s.gate, &mut s.up, tier, xt)?;
            s.hidden.clear();
            s.hidden.resize(cfg.n_ff_exp, 0.0);
            for i in 0..cfg.n_ff_exp {
                s.hidden[i] = silu(s.gate[i]) * s.up[i];
            }
            let (gu, down) = w.expert_rows(cfg, e)?;
            let _ = gu;
            s.expert_out.clear();
            s.expert_out.resize(d, 0.0);
            tier.gemv(&down, &s.hidden, &mut s.expert_out)?;
            let wgt = r.weights[k];
            for (a, v) in acc.iter_mut().zip(s.expert_out.iter()) {
                *a += wgt * v;
            }
        }
        // The shared expert and its scalar sigmoid gate.
        let mut shgate = [0.0f32; 1];
        let mut shr = vec![0.0f32; 1];
        tier.gemv(&w.shexp_router, xt, &mut shr)?;
        shgate[0] = 1.0 / (1.0 + (-shr[0]).exp());
        s.sh_gate.clear();
        s.sh_gate.resize(cfg.n_ff_shexp, 0.0);
        project(tier, &w.sh_gate, xt, 1, &mut s.sh_gate, &mut s.dequant)?;
        s.sh_up.clear();
        s.sh_up.resize(cfg.n_ff_shexp, 0.0);
        project(tier, &w.sh_up, xt, 1, &mut s.sh_up, &mut s.dequant)?;
        s.sh_hidden.clear();
        s.sh_hidden.resize(cfg.n_ff_shexp, 0.0);
        for i in 0..cfg.n_ff_shexp {
            s.sh_hidden[i] = silu(s.sh_gate[i]) * s.sh_up[i];
        }
        s.shexp.clear();
        s.shexp.resize(d, 0.0);
        project(tier, &w.sh_down, &s.sh_hidden, 1, &mut s.shexp, &mut s.dequant)?;
        for (o, v) in out[t * d..(t + 1) * d].iter_mut().zip(acc.iter()) {
            *o += v;
        }
        let g = shgate[0];
        for (o, v) in out[t * d..(t + 1) * d].iter_mut().zip(s.shexp.iter()) {
            *o += g * v;
        }
    }
    Ok(())
}
