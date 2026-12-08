//! PLE — the per-layer n-gram hash embedding module (the 20B-row Engram
//! table of Qwen4-35B-A3B, `per_layer_token_embd`), read out of
//! llama.cpp's `llm_graph_input_qwen4exp_ple` + `build_ple`.
//!
//! Each token gathers `(ngram - 1) * heads_per_ngram = 16` rows of the
//! shared table through the tier (the MFlashKV-pattern sparse read):
//!
//! ```text
//! ctx   = [tok, prev1, prev2]                      (EOS/missing resets the window)
//! mixed_n = ctx[0]·m[0] ^ … ^ ctx[n-1]·m[n-1]      (u64, exact 45-bit multipliers)
//! row_h = mixed_n % vocab[h] + offset[h]
//! ```
//!
//! then `key = W_key·emb` (per-stream grouped norm) gates the broadcast
//! `value = W_value·emb` by `sigmoid(sgn(s)·sqrt(clamp(|s|, 1e-6)))`, and
//! a dilated (×ngram) depthwise causal conv adds temporal context before
//! the sum lands in the residual streams.

use deepinfer_core::{ensure, Result};

use crate::config::{PleConfig, Qwen4Config};
use crate::rope::{rmsnorm_into, silu};
use crate::tier::{Region, WeightTier};

/// The PLE weights of the single module layer.
#[derive(Debug, Clone)]
pub struct PleWeights {
    /// `[heads * head_dim, hc * n_embd]`.
    pub key: Region,
    /// `[heads * head_dim, n_embd]`.
    pub value: Region,
    /// The key-side grouped-norm gammas `[n_embd * hc]` (folded `1+w`).
    pub norm_key: Vec<f32>,
    /// The query-side grouped-norm gammas `[n_embd * hc]`.
    pub norm_query: Vec<f32>,
    /// The conv-side grouped-norm gammas `[n_embd * hc]`.
    pub norm_conv: Vec<f32>,
    /// `[kernel * hc_dim]` depthwise taps (`w[k + c * kernel]`).
    pub conv1d: Vec<f32>,
    /// The `per_layer_token_embd` table region.
    pub table: Region,
    /// The optional FP8 per-tensor scale (applied after the gather).
    pub table_scale: Option<f32>,
}

/// The per-sequence PLE state (the dilated conv history).
#[derive(Debug, Clone)]
pub struct PleState {
    /// `[hist][hc_dim]` — normed-gated history rows, oldest first.
    pub conv: Vec<f32>,
}

impl PleState {
    /// Allocates for the config.
    #[must_use]
    pub fn new(cfg: &Qwen4Config) -> PleState {
        let p = cfg.ple.as_ref().expect("ple configured");
        PleState { conv: vec![0.0; (p.conv_kernel - 1) * p.ngram * cfg.hc_dim()] }
    }
}

/// The 16 n-gram table rows one token reads (the exact reference hash:
/// u64 wrapping multiplies, XOR, per-head modulo; EOS resets the window).
#[must_use]
pub fn hash_rows(p: &PleConfig, token: u32, prev: &[Option<u32>], eos: u32) -> Vec<u64> {
    let ngram = p.ngram;
    let mut ctx: Vec<u32> = Vec::with_capacity(ngram);
    ctx.push(token);
    let mut cut = false;
    for s in 1..ngram {
        let t = prev.get(s - 1).copied().flatten();
        let bad = cut || t.is_none_or(|t| t == eos);
        cut = bad;
        ctx.push(if bad { eos } else { t.expect("checked") });
    }
    let mut rows = vec![0u64; p.heads];
    for n in 2..=ngram {
        let mut mixed = u64::from(ctx[0]).wrapping_mul(p.multipliers[0]);
        for j in 1..n {
            mixed ^= u64::from(ctx[j]).wrapping_mul(p.multipliers[j]);
        }
        let base = (n - 2) * p.heads_per_gram;
        for g in 0..p.heads_per_gram {
            let h = base + g;
            rows[h] = mixed % p.vocabs[h] + p.offsets[h];
        }
    }
    rows
}

/// Reusable scratch.
#[derive(Debug, Default)]
pub struct PleScratch {
    emb: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    normed: Vec<f32>,
    query: Vec<f32>,
    win: Vec<f32>,
}

/// Forward the PLE module over one chunk: `res [T][hc * n_embd]` streams
/// updated in place (the module runs **before** the layer's hc attention
/// mix), with `tokens` the full sequence history including this chunk at
/// `[pos_start, pos_start + T)`.
///
/// # Errors
/// [`Error::DimensionMismatch`] on shapes; tier errors.
pub fn forward_chunk(
    tier: &WeightTier,
    w: &PleWeights,
    cfg: &Qwen4Config,
    p: &PleConfig,
    st: &mut PleState,
    s: &mut PleScratch,
    res: &mut [f32],
    tokens: &[u32],
    pos_start: usize,
) -> Result<()> {
    let d = cfg.n_embd;
    let hc = cfg.hc;
    let hcd = hc * d;
    let t_count = res.len() / hcd;
    ensure!(
        res.len() == t_count * hcd,
        DimensionMismatch,
        "ple res not a multiple of hc x n_embd"
    );
    ensure!(
        tokens.len() >= pos_start + t_count,
        DimensionMismatch,
        "ple needs {} tokens, got {}",
        pos_start + t_count,
        tokens.len()
    );
    let eos = p.eos;
    let kern = p.conv_kernel;
    let dil = p.ngram;
    let hist_len = (kern - 1) * dil;
    let w_in = p.heads * p.head_dim;
    let scale = 1.0f32 / (d as f32).sqrt();

    for t in 0..t_count {
        let pos = pos_start + t;
        let token = tokens[pos];
        // 1. The hash rows and the table gather (16 rows of head_dim).
        let prev = [pos.checked_sub(1).map(|i| tokens[i]), pos.checked_sub(2).map(|i| tokens[i])];
        let rows = hash_rows(p, token, &prev, eos);
        s.emb.resize(w_in, 0.0);
        tier.gather_rows(&w.table, &rows, &mut s.emb)?;
        if let Some(sc) = w.table_scale {
            if sc != 1.0 {
                for v in &mut s.emb {
                    *v *= sc;
                }
            }
        }
        // 2. The key / value projections.
        s.key.resize(hcd, 0.0);
        tier.gemv(&w.key, &s.emb, &mut s.key)?;
        s.value.resize(d, 0.0);
        tier.gemv(&w.value, &s.emb, &mut s.value)?;
        // 3. The per-stream gate: s_c = Σ_d key_n·query, scaled 1/sqrt(d),
        //    then sigmoid(sgn(s) · sqrt(clamp(|s|, 1e-6))).
        let mut gates = vec![0.0f32; hc];
        s.normed.resize(d, 0.0);
        s.query.resize(d, 0.0);
        for c in 0..hc {
            let kb = c * d;
            rmsnorm_into(&s.key[kb..kb + d], &w.norm_key[kb..kb + d], cfg.rms_eps, &mut s.normed);
            let stream = &res[t * hcd + kb..t * hcd + kb + d];
            rmsnorm_into(stream, &w.norm_query[kb..kb + d], cfg.rms_eps, &mut s.query);
            let mut dot = 0.0f32;
            for (a, b) in s.normed.iter().zip(s.query.iter()) {
                dot += a * b;
            }
            let sc = dot * scale;
            let mag = sc.abs().max(1e-6).sqrt();
            let sign = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
            gates[c] = 1.0 / (1.0 + (-(sign * mag)).exp());
        }
        // 4. gated = value ⊗ gate_c, broadcast to the streams.
        let mut gated = vec![0.0f32; hcd];
        for c in 0..hc {
            for j in 0..d {
                gated[c * d + j] = s.value[j] * gates[c];
            }
        }
        // 5. The grouped norm of the gated rows feeds the dilated conv.
        let mut normed_all = vec![0.0f32; hcd];
        for c in 0..hc {
            rmsnorm_into(
                &gated[c * d..(c + 1) * d],
                &w.norm_conv[c * d..(c + 1) * d],
                cfg.rms_eps,
                &mut normed_all[c * d..(c + 1) * d],
            );
        }
        // 6. The dilated depthwise causal conv over the rolling window:
        //    win[0..hist_len] = the rows before the chunk (state), then
        //    this chunk's rows; token t's own row is the current one.
        if t == 0 {
            s.win.clear();
            s.win.extend_from_slice(&st.conv);
        }
        let mut conv_out = vec![0.0f32; hcd];
        for cd in 0..hcd {
            let wbase = cd * kern;
            let mut acc = 0.0f32;
            for k in 0..kern {
                let back = (kern - 1 - k) * dil;
                let src = if back == 0 {
                    normed_all[cd]
                } else {
                    s.win[(hist_len + t - back) * hcd + cd]
                };
                acc += w.conv1d[wbase + k] * src;
            }
            conv_out[cd] = silu(acc);
        }
        s.win.extend_from_slice(&normed_all);
        // 7. The residual update: res += gated + conv_out.
        for (r, (g, cv)) in res[t * hcd..(t + 1) * hcd]
            .iter_mut()
            .zip(gated.iter().zip(conv_out.iter()))
        {
            *r += g + cv;
        }
    }
    // Persist the trailing history for the next chunk.
    let keep = st.conv.len();
    if s.win.len() >= keep {
        let from = s.win.len() - keep;
        st.conv.copy_from_slice(&s.win[from..]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ple_cfg() -> PleConfig {
        PleConfig {
            layer: 1,
            ngram: 3,
            heads_per_gram: 8,
            heads: 16,
            conv_kernel: 4,
            head_dim: 4,
            multipliers: vec![11, 22, 33],
            offsets: vec![0; 16],
            vocabs: vec![97; 16],
            eos: 7,
            image: None,
        }
    }

    #[test]
    fn hash_is_exact_and_eos_resets() {
        let p = ple_cfg();
        // Deterministic reference values.
        let a = hash_rows(&p, 5, &[Some(3), Some(2)], 7);
        let b = hash_rows(&p, 5, &[Some(3), Some(2)], 7);
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
        // The bigram heads (0..8) use ctx[0], ctx[1]; the trigram heads
        // (8..16) add ctx[2].
        let mixed2 = 5u64.wrapping_mul(11) ^ 3u64.wrapping_mul(22);
        let mixed3 = mixed2 ^ 2u64.wrapping_mul(33);
        assert_eq!(a[0], mixed2 % 97);
        assert_eq!(a[8], mixed3 % 97);
        // An EOS predecessor resets the window: both older ctxs read EOS.
        let c = hash_rows(&p, 5, &[Some(7), Some(2)], 7);
        let m2e = 5u64.wrapping_mul(11) ^ 7u64.wrapping_mul(22);
        let m3e = m2e ^ 7u64.wrapping_mul(33);
        assert_eq!(c[0], m2e % 97);
        assert_eq!(c[8], m3e % 97);
    }
}
