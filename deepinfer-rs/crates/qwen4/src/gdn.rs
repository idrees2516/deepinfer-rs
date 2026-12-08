//! The Gated DeltaNet layer (`linear_attention` in the hybrid pattern) —
//! the Qwen3.5/4 GDN with the one numerical difference llama.cpp names:
//! **sigmoid output gate** (not SiLU).
//!
//! Per token (all shapes from the config):
//!
//! ```text
//! qkv|z = W_qkvz x          (merged [n_embd, 2·key + value | value])
//! β      = sigmoid(ba[0..v_heads])                    (ba = W_ba x, 2·v_heads rows)
//! g      = softplus(ba[v_heads..] + dt) · a            (a = -exp(A_log))
//! conv   = silu(causal depthwise conv1d(4) over [state | qkv])
//! q, k   = l2norm(conv[..key | key..2·key])           (per 128-head)
//! S     ← exp(g)·S                                     (per v-head)
//! δ_j    = (v_j − (Sᵀk)_j)·β                           (k-head h%16)
//! S     ← S + k·δᵀ
//! y_j    = (Sᵀq)_j / √128                              (post-update state)
//! out    = rmsnorm(y)·sigmoid(z) → W_out
//! ```
//!
//! The recurrence is sequential per token and per head, with sequential
//! f32 accumulation in every dot — bit-deterministic. The projections are
//! batched over the chunk (GEMV on the decode path).

use deepinfer_core::{ensure, Result};

use crate::config::Qwen4Config;
use crate::rope::{l2norm, rmsnorm_into, silu, softplus};
use crate::tier::{project, Region, WeightTier};

/// One GDN layer's weights (references into the tier; small tensors are
/// dequantized once at load).
#[derive(Debug, Clone)]
pub struct GdnWeights {
    /// The merged `[n_embd, conv_dim + value_dim]` qkv+z weight.
    pub qkv_gate: Option<Region>,
    /// The separate qkv `[n_embd, conv_dim]`.
    pub qkv: Option<Region>,
    /// The separate z gate `[n_embd, value_dim]`.
    pub gate: Option<Region>,
    /// The merged beta|alpha `[n_embd, 2 * v_heads]` (beta rows first).
    pub beta_alpha: Option<Region>,
    /// The separate beta `[n_embd, v_heads]`.
    pub beta: Option<Region>,
    /// The separate alpha `[n_embd, v_heads]`.
    pub alpha: Option<Region>,
    /// The per-value-head `dt` bias.
    pub dt: Vec<f32>,
    /// The per-value-head `a` (`ssm_a`, `-exp(A_log)`).
    pub a: Vec<f32>,
    /// The depthwise conv weight `[d_conv * conv_dim]`, tap fastest.
    pub conv1d: Vec<f32>,
    /// The per-head output norm `[v_dim]`.
    pub norm: Vec<f32>,
    /// The output projection `[value_dim, n_embd]`.
    pub out: Region,
}

impl GdnWeights {
    /// Validates shapes against the config.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on missing or mismatched references.
    pub fn validate(&self, cfg: &Qwen4Config) -> Result<()> {
        let conv = cfg.conv_dim();
        let value = cfg.value_dim();
        let vh = cfg.v_heads;
        ensure!(vh <= 64, InvalidArgument, "gdn supports up to 64 value heads, got {vh}");
        ensure!(
            self.qkv_gate.is_some() || (self.qkv.is_some() && self.gate.is_some()),
            InvalidArgument,
            "gdn needs the merged attn_qkv_gate weight or both halves"
        );
        if let Some(m) = &self.qkv_gate {
            ensure!(m.in_len == cfg.n_embd, InvalidArgument, "gdn qkv_gate in {}", m.in_len);
            ensure!(m.out_len == conv + value, InvalidArgument, "gdn qkv_gate out {}", m.out_len);
        }
        ensure!(
            self.beta_alpha.is_some() || (self.beta.is_some() && self.alpha.is_some()),
            InvalidArgument,
            "gdn needs the merged beta_alpha weight or both halves"
        );
        ensure!(self.dt.len() == vh && self.a.len() == vh, InvalidArgument, "gdn dt/a lengths");
        ensure!(
            self.conv1d.len() == cfg.d_conv * conv,
            InvalidArgument,
            "gdn conv1d has {} values, want d_conv x conv_dim",
            self.conv1d.len()
        );
        ensure!(self.norm.len() == cfg.v_dim, InvalidArgument, "gdn norm size");
        ensure!(self.out.in_len == value, InvalidArgument, "gdn out in {}", self.out.in_len);
        ensure!(self.out.out_len == cfg.n_embd, InvalidArgument, "gdn out out {}", self.out.out_len);
        Ok(())
    }
}

/// The per-sequence GDN state: the conv history and the delta-rule state.
#[derive(Debug, Clone)]
pub struct GdnState {
    /// `[d_conv - 1][conv_dim]` — the causal conv history (pre-conv, pre-silu).
    pub conv: Vec<f32>,
    /// `[v_heads][v_dim][k_dim]` — `M[h][j * k_dim + i] = S[i][j]`
    /// (the transposed storage the delta rule's rows address).
    pub ssm: Vec<f32>,
}

impl GdnState {
    /// Allocates zeroed state for the config.
    #[must_use]
    pub fn new(cfg: &Qwen4Config) -> GdnState {
        GdnState {
            conv: vec![0.0; (cfg.d_conv - 1) * cfg.conv_dim()],
            ssm: vec![0.0; cfg.v_heads * cfg.v_dim * cfg.k_dim],
        }
    }
}

/// Reusable scratch for one GDN layer forward.
#[derive(Debug, Default)]
pub struct GdnScratch {
    qkvz: Vec<f32>,
    z: Vec<f32>,
    conv_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    normed: Vec<f32>,
    delta: Vec<f32>,
    hbuf: Vec<f32>,
    dequant: Vec<f32>,
}

/// Forward one chunk of `T` tokens (`x [T * n_embd]` in, `out [T * n_embd]`
/// out); the state carries across calls.
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier/GEMV errors.
pub fn forward_chunk(
    tier: &WeightTier,
    w: &GdnWeights,
    cfg: &Qwen4Config,
    st: &mut GdnState,
    s: &mut GdnScratch,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let d = cfg.n_embd;
    let key = cfg.key_dim();
    let conv = cfg.conv_dim();
    let value = cfg.value_dim();
    let kd = cfg.k_dim;
    let vd = cfg.v_dim;
    let kh_n = cfg.k_heads;
    let vh = cfg.v_heads;
    let eps = cfg.rms_eps;
    let dc = cfg.d_conv;
    let t_count = x.len() / d;
    ensure!(x.len() == t_count * d, DimensionMismatch, "gdn x not a multiple of n_embd");
    ensure!(out.len() == t_count * d, DimensionMismatch, "gdn out shape");

    // Phase A — the projections, batched over the chunk.
    s.qkvz.clear();
    s.qkvz.resize(t_count * conv, 0.0);
    s.z.clear();
    s.z.resize(t_count * value, 0.0);
    if let Some(m) = &w.qkv_gate {
        let mut qkvz = vec![0.0f32; t_count * (conv + value)];
        project(tier, m, x, t_count, &mut qkvz, &mut s.dequant)?;
        for t in 0..t_count {
            let row = &qkvz[t * (conv + value)..(t + 1) * (conv + value)];
            s.qkvz[t * conv..(t + 1) * conv].copy_from_slice(&row[..conv]);
            s.z[t * value..(t + 1) * value].copy_from_slice(&row[conv..]);
        }
    } else {
        project(tier, w.qkv.as_ref().expect("validated"), x, t_count, &mut s.qkvz, &mut s.dequant)?;
        project(tier, w.gate.as_ref().expect("validated"), x, t_count, &mut s.z, &mut s.dequant)?;
    }
    let mut ba = vec![0.0f32; t_count * 2 * vh];
    if let Some(m) = &w.beta_alpha {
        project(tier, m, x, t_count, &mut ba, &mut s.dequant)?;
    } else {
        let mut b = vec![0.0f32; t_count * vh];
        project(tier, w.beta.as_ref().expect("validated"), x, t_count, &mut b, &mut s.dequant)?;
        let mut a = vec![0.0f32; t_count * vh];
        project(tier, w.alpha.as_ref().expect("validated"), x, t_count, &mut a, &mut s.dequant)?;
        for t in 0..t_count {
            ba[t * 2 * vh..t * 2 * vh + vh].copy_from_slice(&b[t * vh..(t + 1) * vh]);
            ba[t * 2 * vh + vh..(t + 1) * 2 * vh].copy_from_slice(&a[t * vh..(t + 1) * vh]);
        }
    }

    // Phase B — the sequential conv + recurrence, one token at a time.
    let mut y_all = vec![0.0f32; t_count * value];
    let scale = 1.0f32 / (kd as f32).sqrt();
    for t in 0..t_count {
        // 1. beta and the decay gate.
        let mut beta = [0.0f32; 64];
        let mut decay = [0.0f32; 64];
        for h in 0..vh {
            beta[h] = 1.0 / (1.0 + (-ba[t * 2 * vh + h]).exp());
            decay[h] = softplus(ba[t * 2 * vh + vh + h] + w.dt[h]) * w.a[h];
        }
        // 2. The causal depthwise conv: window = [hist | chunk qkv] with
        //    taps k = 0..dc reading positions t-(dc-1)+k.
        s.conv_out.clear();
        s.conv_out.resize(conv, 0.0);
        let hist_rows = dc - 1;
        for c in 0..conv {
            let wbase = c * dc;
            let mut acc = 0.0f32;
            for k in 0..dc {
                let back = hist_rows - k;
                let src = if back <= t {
                    s.qkvz[(t - back) * conv + c]
                } else {
                    st.conv[(back - t - 1) * conv + c]
                };
                acc += w.conv1d[wbase + k] * src;
            }
            s.conv_out[c] = silu(acc);
        }
        // 3. Split q/k/v, L2-normalize q and k per head.
        s.q.clear();
        s.q.extend_from_slice(&s.conv_out[..key]);
        s.k.clear();
        s.k.extend_from_slice(&s.conv_out[key..2 * key]);
        s.v.clear();
        s.v.extend_from_slice(&s.conv_out[2 * key..]);
        s.hbuf.resize(kd, 0.0);
        for h in 0..kh_n {
            l2norm(&s.q[h * kd..(h + 1) * kd], eps, &mut s.hbuf);
            s.q[h * kd..(h + 1) * kd].copy_from_slice(&s.hbuf);
            l2norm(&s.k[h * kd..(h + 1) * kd], eps, &mut s.hbuf);
            s.k[h * kd..(h + 1) * kd].copy_from_slice(&s.hbuf);
        }
        // 4. The delta rule per value head (k-head h % kh_n).
        s.delta.clear();
        s.delta.resize(vd, 0.0);
        for h in 0..vh {
            let kh = h % kh_n;
            let m = &mut st.ssm[h * vd * kd..(h + 1) * vd * kd];
            let qh = &s.q[kh * kd..(kh + 1) * kd];
            let kv = &s.k[kh * kd..(kh + 1) * kd];
            let vh_ = &s.v[h * vd..(h + 1) * vd];
            let lambda = decay[h].exp();
            for v in m.iter_mut() {
                *v *= lambda;
            }
            for j in 0..vd {
                let row = &m[j * kd..(j + 1) * kd];
                let mut dot = 0.0f32;
                for (mv, kk) in row.iter().zip(kv.iter()) {
                    dot += mv * kk;
                }
                s.delta[j] = (vh_[j] - dot) * beta[h];
            }
            for j in 0..vd {
                let dj = s.delta[j];
                let row = &mut m[j * kd..(j + 1) * kd];
                for (mv, kk) in row.iter_mut().zip(kv.iter()) {
                    *mv += kk * dj;
                }
            }
            let yh = &mut y_all[t * value + h * vd..t * value + (h + 1) * vd];
            for j in 0..vd {
                let row = &m[j * kd..(j + 1) * kd];
                let mut dot = 0.0f32;
                for (mv, qq) in row.iter().zip(qh.iter()) {
                    dot += mv * qq;
                }
                yh[j] = dot * scale;
            }
        }
    }
    // The conv history carries the last hist_rows rows of
    // [state | chunk qkv] (older rows fall off the window).
    {
        let hist_rows = dc - 1;
        if t_count >= hist_rows {
            st.conv.copy_from_slice(&s.qkvz[(t_count - hist_rows) * conv..t_count * conv]);
        } else {
            let from_state = hist_rows - t_count;
            st.conv.copy_within(t_count * conv..hist_rows * conv, 0);
            st.conv[from_state * conv..].copy_from_slice(&s.qkvz);
        }
    }

    // Phase C — the gated norm, batched over tokens, then W_out.
    let mut normed_all = vec![0.0f32; t_count * value];
    for t in 0..t_count {
        for h in 0..vh {
            let yh = &y_all[t * value + h * vd..t * value + (h + 1) * vd];
            let zh = &s.z[t * value + h * vd..t * value + (h + 1) * vd];
            s.normed.resize(vd, 0.0);
            rmsnorm_into(yh, &w.norm, eps, &mut s.normed);
            for j in 0..vd {
                s.normed[j] *= 1.0 / (1.0 + (-zh[j]).exp());
            }
            normed_all[t * value + h * vd..t * value + (h + 1) * vd].copy_from_slice(&s.normed);
        }
    }
    project(tier, &w.out, &normed_all, t_count, out, &mut s.dequant)?;
    Ok(())
}
