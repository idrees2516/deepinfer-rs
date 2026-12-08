//! Hyper-connections (the `hc` = 4 residual streams) — the dynamic mixer
//! form llama.cpp's `qwen4exp` runs (arXiv:2409.19606 with the low-rank
//! gated head of the Qwen4 family, `hyper_connection.low_rank = 256`).
//!
//! Two modules per layer (before the token mixer, before the MoE) plus the
//! model-level final mixer that replaces the output norm. Each mix:
//!
//! ```text
//! xn[c]      = rmsnorm(res[c]) · gamma[c]            (grouped norm)
//! lo|inject  = (W_di^T xn) · 1/hc                    (merged rows [0, lr) | [lr, lr+hc))
//! gate       = W_up^T silu(lo)                       ([hc_dim])
//! gated[c]   = xn[c] ⊙ sigmoid(gate[c])
//! mixed      = (Σ_c gated[c]) · 1/hc                 (stream-sum then scale)
//! ```
//!
//! The combine scatters the block output scaled by `2·sigmoid(inject_c)`
//! into every stream (a zero injection is a plain residual add).

use deepinfer_core::{ensure, Result};

use crate::rope::{rmsnorm_into, silu};
use crate::tier::{project, Region, WeightTier};

/// The hyper-connection weights of one mix point (attn or FFN), all
/// references resolved: merged-or-separate down/inject, the up head, and
/// the folded grouped-norm gamma.
#[derive(Debug, Clone)]
pub struct HcWeights {
    /// `[n_embd * hc]` — the folded `(1 + w)` grouped-norm gamma
    /// (`gamma[d + c * n_embd]`).
    pub gamma: Vec<f32>,
    /// The merged `[hc_dim, hc_lr + hc]` down+inject weight.
    pub down_inject: Option<Region>,
    /// The separate down `[hc_dim, hc_lr]` (when unmerged).
    pub down: Option<Region>,
    /// The separate inject `[hc_dim, hc]` (when unmerged).
    pub inject: Option<Region>,
    /// The up `[hc_lr, hc_dim]` head.
    pub up: Region,
    /// Streams (4).
    pub hc: usize,
    /// Hidden width (2048).
    pub n_embd: usize,
    /// The low rank (256).
    pub hc_lr: usize,
}

impl HcWeights {
    /// Validates the geometry.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when no down/inject pair is present or
    /// the shapes disagree.
    pub fn validate(&self) -> Result<()> {
        // The layer mixes carry an inject (merged, or as the separate
        // half); the final head mixer has none — its combine is unused.
        let merged = self.down_inject.as_ref();
        ensure!(
            merged.is_some() || self.down.is_some(),
            InvalidArgument,
            "hc mix needs the merged down+inject weight or a separate down"
        );
        if let Some(m) = merged {
            ensure!(m.in_len == self.hc * self.n_embd, InvalidArgument, "hc down_inject in {}", m.in_len);
            ensure!(m.out_len == self.hc_lr + self.hc, InvalidArgument, "hc down_inject out {}", m.out_len);
        }
        if let Some(d) = self.down.as_ref() {
            ensure!(d.out_len == self.hc_lr, InvalidArgument, "hc down out {}", d.out_len);
        }
        if let Some(i) = self.inject.as_ref() {
            ensure!(i.out_len == self.hc, InvalidArgument, "hc inject out {}", i.out_len);
        }
        ensure!(self.up.in_len == self.hc_lr, InvalidArgument, "hc up in {}", self.up.in_len);
        ensure!(self.up.out_len == self.hc * self.n_embd, InvalidArgument, "hc up out {}", self.up.out_len);
        ensure!(self.gamma.len() == self.hc * self.n_embd, InvalidArgument, "hc gamma size");
        Ok(())
    }

    /// The mix over one chunk: `res [T][hc * n_embd]` streams in,
    /// `mixed [T][n_embd]` and `inject [T][hc]` out. `T == 1` is the
    /// decode fast path (GEMV projections).
    ///
    /// # Errors
    /// Tier/GEMV errors, or [`Error::DimensionMismatch`] on shapes.
    pub fn mix_chunk(
        &self,
        tier: &WeightTier,
        res: &[f32],
        eps: f32,
        mixed: &mut [f32],
        inject: &mut [f32],
        s: &mut HcScratch,
    ) -> Result<()> {
        let d = self.n_embd;
        let hcd = self.hc * d;
        let t_count = res.len() / hcd;
        ensure!(res.len() == t_count * hcd, DimensionMismatch, "hc mix: {} residual values", res.len());
        ensure!(mixed.len() == t_count * d, DimensionMismatch, "hc mix: mixed shape");
        ensure!(inject.len() == t_count * self.hc, DimensionMismatch, "hc mix: inject shape");
        let inv_hc = 1.0f32 / self.hc as f32;
        let lr = self.hc_lr;

        // 1. Grouped norm of every stream of every token.
        s.xn.clear();
        s.xn.resize(t_count * hcd, 0.0);
        for t in 0..t_count {
            for c in 0..self.hc {
                let src = &res[t * hcd + c * d..t * hcd + (c + 1) * d];
                let dst = &mut s.xn[t * hcd + c * d..t * hcd + (c + 1) * d];
                rmsnorm_into(src, &self.gamma[c * d..(c + 1) * d], eps, dst);
            }
        }

        // 2. The low-rank head: down(+inject), then up.
        s.lo.clear();
        s.lo.resize(t_count * lr, 0.0);
        if let Some(m) = &self.down_inject {
            s.li.clear();
            s.li.resize(t_count * (lr + self.hc), 0.0);
            project(tier, m, &s.xn, t_count, &mut s.li, &mut s.dequant)?;
            for t in 0..t_count {
                let row = &s.li[t * (lr + self.hc)..(t + 1) * (lr + self.hc)];
                for i in 0..lr {
                    s.lo[t * lr + i] = silu(row[i] * inv_hc);
                }
                for i in 0..self.hc {
                    inject[t * self.hc + i] = row[lr + i] * inv_hc;
                }
            }
        } else {
            project(tier, self.down.as_ref().expect("validated"), &s.xn, t_count, &mut s.lo, &mut s.dequant)?;
            for v in s.lo.iter_mut() {
                *v = silu(*v * inv_hc);
            }
            match self.inject.as_ref() {
                Some(i) => {
                    let mut inj = std::mem::take(&mut s.li);
                    inj.clear();
                    inj.resize(t_count * self.hc, 0.0);
                    project(tier, i, &s.xn, t_count, &mut inj, &mut s.dequant)?;
                    for v in inj.iter_mut() {
                        *v *= inv_hc;
                    }
                    inject.copy_from_slice(&inj);
                    s.li = inj;
                }
                None => inject.fill(0.0),
            }
        }
        // 3. gate = up(lo), batched.
        s.gate.clear();
        s.gate.resize(t_count * hcd, 0.0);
        project(tier, &self.up, &s.lo, t_count, &mut s.gate, &mut s.dequant)?;
        // 4. gated mean per token (streams in order, then the scale).
        for t in 0..t_count {
            for j in 0..d {
                mixed[t * d + j] = 0.0;
            }
            for c in 0..self.hc {
                let base = t * hcd + c * d;
                for j in 0..d {
                    let g = 1.0f32 / (1.0f32 + (-s.gate[base + j]).exp());
                    mixed[t * d + j] += s.xn[base + j] * g;
                }
            }
            for j in 0..d {
                mixed[t * d + j] *= inv_hc;
            }
        }
        Ok(())
    }

    /// The combine: `res[c] += block_out · 2·sigmoid(inject[c])` in place,
    /// for one token (`res [hc * n_embd]`, `block_out [n_embd]`).
    pub fn combine(res: &mut [f32], block_out: &[f32], inject: &[f32]) {
        debug_assert_eq!(inject.len() * block_out.len(), res.len());
        let d = block_out.len();
        for (c, &i) in inject.iter().enumerate() {
            let w = 2.0f32 / (1.0f32 + (-i).exp());
            let stream = &mut res[c * d..(c + 1) * d];
            for (s, b) in stream.iter_mut().zip(block_out.iter()) {
                *s += w * b;
            }
        }
    }
}

/// Reusable scratch for the hc mixes.
#[derive(Debug, Default)]
pub struct HcScratch {
    xn: Vec<f32>,
    lo: Vec<f32>,
    li: Vec<f32>,
    gate: Vec<f32>,
    dequant: Vec<f32>,
}
