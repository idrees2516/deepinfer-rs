//! MSA2 weight storage and deterministic random initialization.
//!
//! The layouts mirror the M4 checkpoint tensors (§2.1): the Main-Branch
//! query projection into `H_q · d_h`, the shared-KV projection producing
//! the per-token `c_j ∈ R^{d_h}` vector (the single underlying tensor
//! keys and values read from), the output projection from the
//! concatenated `H_q · (d_h - d_R)` head outputs, the Index-Branch
//! projections `W^{IQ}` (`H_I · d_I`) and `W^{IK}` (`d_I`, one key
//! head), the learned per-layer compression query `q̂ ∈ R^{d_I}`
//! (Eq. 4), and the per-layer attention-input RMSNorm gains that the
//! lookahead feeder applies (Eq. 6).

use crate::config::Msa2Config;
use deepinfer_core::rng::Philox;

/// MSA2 weights of one attention layer (all buffers row-major).
#[derive(Debug, Clone)]
pub struct Msa2Weights {
    /// Main-Branch query projection `[H_q·d_h, hidden]`.
    pub wq: Vec<f32>,
    /// Shared-KV projection `[H_kv·d_h, hidden]` — produces the
    /// per-token `c_j` vector (keys read the rotary part rotated,
    /// values the rotary-free tail of the SAME rows).
    pub wk_shared: Vec<f32>,
    /// Output projection `[hidden, H_q·(d_h - d_R)]`.
    pub wo: Vec<f32>,
    /// Index-Branch query projection `[H_I·d_I, hidden]` (Eq. 3).
    pub w_iq: Vec<f32>,
    /// Index-Branch key projection `[d_I, hidden]` (Eq. 3, single key
    /// head).
    pub w_ik: Vec<f32>,
    /// Learned compression query `q̂ [d_I]` (Eq. 4).
    pub qhat: Vec<f32>,
    /// Per-layer attention-input RMSNorm gains `[hidden]` applied by
    /// the lookahead feeder (Eq. 6, `RMSNorm_n`).
    pub attn_norm_w: Vec<f32>,
}

impl Msa2Weights {
    /// Deterministic random initialization from `rng`.
    ///
    /// Each projection is filled with uniform values in `[-b, b]` with
    /// `b = 1/sqrt(fan_in)` (fan-in `hidden` for `wq`/`wk_shared`/
    /// `w_iq`/`w_ik`, `H_q·value_dim` for `wo`, `d_I` for `qhat`); the
    /// norm gains start at `1 + U(-0.1, 0.1)` (near-identity, the
    /// QK-Norm parameters the training strategy weight-decays). The
    /// generator is consumed in the fixed order
    /// `wq, wk_shared, wo, w_iq, w_ik, qhat, attn_norm_w`, so identical
    /// `(seed, stream)` pairs always produce bit-identical weights.
    ///
    /// Degenerate configs (zero dims, or buffer sizes that overflow
    /// `usize`) yield empty buffers instead of panicking; the entry
    /// points then reject them with a dimension-mismatch error.
    pub fn from_config(cfg: &Msa2Config, rng: &mut Philox) -> Self {
        let degenerate = || Msa2Weights {
            wq: Vec::new(),
            wk_shared: Vec::new(),
            wo: Vec::new(),
            w_iq: Vec::new(),
            w_ik: Vec::new(),
            qhat: Vec::new(),
            attn_norm_w: Vec::new(),
        };
        let (Some(hidden), Some(q_dim), Some(kv_dim), Some(value_dim), Some(iq_dim)) = (
            Some(cfg.hidden_size).filter(|&h| h > 0),
            cfg.q_heads
                .checked_mul(cfg.head_dim)
                .filter(|_| cfg.head_dim > 0),
            cfg.kv_heads
                .checked_mul(cfg.head_dim)
                .filter(|_| cfg.head_dim > 0),
            cfg.q_heads
                .checked_mul(cfg.value_dim())
                .filter(|_| cfg.rotary_dim < cfg.head_dim),
            cfg.index_heads
                .checked_mul(cfg.index_dim)
                .filter(|_| cfg.index_dim > 0),
        ) else {
            return degenerate();
        };
        let (Some(wq_len), Some(wk_len), Some(wo_len), Some(iq_len), Some(ik_len)) = (
            q_dim.checked_mul(hidden),
            kv_dim.checked_mul(hidden),
            hidden.checked_mul(value_dim),
            iq_dim.checked_mul(hidden),
            cfg.index_dim.checked_mul(hidden),
        ) else {
            return degenerate();
        };
        let mut w = Msa2Weights {
            wq: vec![0.0; wq_len],
            wk_shared: vec![0.0; wk_len],
            wo: vec![0.0; wo_len],
            w_iq: vec![0.0; iq_len],
            w_ik: vec![0.0; ik_len],
            qhat: vec![0.0; cfg.index_dim],
            attn_norm_w: vec![0.0; hidden],
        };
        let b_h = 1.0 / (hidden as f32).sqrt();
        rng.fill_uniform(&mut w.wq, -b_h, b_h);
        rng.fill_uniform(&mut w.wk_shared, -b_h, b_h);
        let b_o = 1.0 / (value_dim as f32).sqrt();
        rng.fill_uniform(&mut w.wo, -b_o, b_o);
        rng.fill_uniform(&mut w.w_iq, -b_h, b_h);
        rng.fill_uniform(&mut w.w_ik, -b_h, b_h);
        let b_q = 1.0 / (cfg.index_dim as f32).sqrt();
        rng.fill_uniform(&mut w.qhat, -b_q, b_q);
        // Norm gains near identity (the QK-Norm parameters).
        rng.fill_uniform(&mut w.attn_norm_w, -0.1, 0.1);
        for g in w.attn_norm_w.iter_mut() {
            *g += 1.0;
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Msa2Config;

    fn small_cfg() -> Msa2Config {
        Msa2Config::m4_default(32, 64).unwrap()
    }

    #[test]
    fn from_config_shapes_and_determinism() {
        let cfg = small_cfg();
        let mut a = Philox::new(0x4D4, 7);
        let mut b = Philox::new(0x4D4, 7);
        let wa = Msa2Weights::from_config(&cfg, &mut a);
        let wb = Msa2Weights::from_config(&cfg, &mut b);
        assert_eq!(wa.wq, wb.wq);
        assert_eq!(wa.wk_shared, wb.wk_shared);
        assert_eq!(wa.wo, wb.wo);
        assert_eq!(wa.w_iq, wb.w_iq);
        assert_eq!(wa.w_ik, wb.w_ik);
        assert_eq!(wa.qhat, wb.qhat);
        assert_eq!(wa.attn_norm_w, wb.attn_norm_w);

        assert_eq!(wa.wq.len(), 128 * 256 * 32);
        assert_eq!(wa.wk_shared.len(), 256 * 32);
        assert_eq!(wa.wo.len(), 32 * 128 * 192);
        assert_eq!(wa.w_iq.len(), 16 * 128 * 32);
        assert_eq!(wa.w_ik.len(), 128 * 32);
        assert_eq!(wa.qhat.len(), 128);
        assert_eq!(wa.attn_norm_w.len(), 32);
        // Norm gains near identity.
        assert!(wa.attn_norm_w.iter().all(|&g| (0.9..1.1).contains(&g)));

        // A different stream produces different weights.
        let mut c = Philox::new(0x4D4, 8);
        let wc = Msa2Weights::from_config(&cfg, &mut c);
        assert_ne!(wa.wq, wc.wq);
    }

    #[test]
    fn from_config_degenerate_configs_do_not_panic() {
        let base = Msa2Config::m4_default(32, 64).unwrap();
        let zero_hidden = Msa2Weights::from_config(
            &Msa2Config {
                hidden_size: 0,
                ..base.clone()
            },
            &mut Philox::new(1, 1),
        );
        assert!(zero_hidden.wq.is_empty());
        let huge = Msa2Weights::from_config(
            &Msa2Config {
                head_dim: usize::MAX,
                ..base
            },
            &mut Philox::new(1, 1),
        );
        assert!(huge.wq.is_empty() && huge.wk_shared.is_empty());
    }
}
