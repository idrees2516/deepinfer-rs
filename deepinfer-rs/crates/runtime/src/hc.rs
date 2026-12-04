//! A3 — HC residual-stream mixing (the pure mixer core).
//!
//! HC (arXiv:2409.19606, ICLR'25) expands the residual stream into N
//! parallel streams with learned per-layer mixing; mHC (DeepSeek, Dec
//! 2025) constrains the mixing matrices to a manifold (doubly stochastic
//! via Sinkhorn at *train* time — never at inference); xHC
//! (arXiv:2607.14530) treats the expansion rate N as a scaling axis.
//! For an inference engine the whole lane is a **readiness** property:
//! streams and mixing matrices are checkpoint weights, and serving cost
//! is N x activation memory plus per-layer `[N x (N+1)]` mixing
//! matmuls — which is why [`crate::config::StreamSpec`] parses and
//! validates but the model constructor refuses `n_streams > 1` until
//! the planes land.
//!
//! This module pins the math so the wiring is mechanical:
//! * pre-layer **readout**: `r = sum_n pre[n][m] * x[m]` (row of the
//!   `[N x N]` pre-mix; the layer runs on `r`);
//! * post-layer **mix**: `x'[n] = sum_m post[n][m] * x[m] + post[n][N] *
//!   layer_out` (the `[N x (N+1)]` matrix; the last column is the layer
//!   output — the dynamic-HC shape);
//! * mix matrices are **stored-layer-indexed**: looped cores share the
//!   weights exactly like every other per-layer tensor, so
//!   `LoopSpec::stored_layer` maps virtual slots to mixes too;
//! * `HcMix::identity(1)` degenerates to the vanilla residual stream
//!   **exactly** (the bit-identity golden below).

use crate::config::LoopSpec;
use deepinfer_core::{ensure, Result};

/// Per-layer mixing weights: `pre` is `[N x N]` (the readout row set),
/// `post` is `[N x (N+1)]` (the stream update, last column = layer
/// output).
#[derive(Debug, Clone, PartialEq)]
pub struct HcMix {
    /// Number of streams `N`.
    pub n: usize,
    /// `[N * N]`: readout coefficients `pre[n][m]`.
    pub pre: Vec<f32>,
    /// `[N * (N+1)]`: stream-update coefficients `post[n][m]`,
    /// `post[n][N]` weights the layer output into stream `n`.
    pub post: Vec<f32>,
}

impl HcMix {
    /// The vanilla-residual mix for `N` streams: `pre = I` (stream 0
    /// reads out) and `post[n] = e_n + e_0-side layer coupling` — for
    /// `N = 1` exactly `r = x[0]; x'[0] = x[0] + layer_out`.
    pub fn identity(n: usize) -> HcMix {
        let mut pre = vec![0.0f32; n * n];
        let mut post = vec![0.0f32; n * (n + 1)];
        for i in 0..n {
            pre[i * n + i] = 1.0;
            post[i * (n + 1) + i] = 1.0;
            post[i * (n + 1) + n] = 1.0;
        }
        HcMix { n, pre, post }
    }

    /// Validates the shapes (`pre.len() == N*N`, `post.len() ==
    /// N*(N+1)`) and finiteness.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] / [`Error::Numerical`].
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.pre.len() == self.n * self.n,
            DimensionMismatch,
            "hc pre has {} floats, expected N*N = {}",
            self.pre.len(),
            self.n * self.n
        );
        ensure!(
            self.post.len() == self.n * (self.n + 1),
            DimensionMismatch,
            "hc post has {} floats, expected N*(N+1) = {}",
            self.post.len(),
            self.n * (self.n + 1)
        );
        ensure!(
            self.pre
                .iter()
                .chain(self.post.iter())
                .all(|v| v.is_finite()),
            Numerical,
            "hc mix weights must be finite"
        );
        Ok(())
    }

    /// The pre-layer readout `r = sum_m pre[n][m] * x[m]` for stream row
    /// `n` over the `planes` (each `[len]`, fixed order m = 0..N).
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on a plane-count or length mismatch.
    pub fn readout(&self, planes: &[Vec<f32>], n: usize) -> Result<Vec<f32>> {
        ensure!(
            planes.len() == self.n,
            DimensionMismatch,
            "readout: {} planes but the mix has {} streams",
            planes.len(),
            self.n
        );
        let len = planes[0].len();
        let mut r = vec![0.0f32; len];
        for (m, plane) in planes.iter().enumerate() {
            ensure!(
                plane.len() == len,
                DimensionMismatch,
                "readout: plane {m} has length {}, expected {len}",
                plane.len()
            );
            let c = self.pre[n * self.n + m];
            for (rv, xv) in r.iter_mut().zip(plane.iter()) {
                *rv += c * xv;
            }
        }
        Ok(r)
    }

    /// The post-layer mix in place: for every stream `n`,
    /// `x'[n] = sum_m post[n][m] * x[m] + post[n][N] * layer_out`.
    /// Fixed (n-then-m) accumulation order — deterministic.
    ///
    /// # Errors
    /// [`Error::DimensionMismatch`] on shape mismatches.
    pub fn update(&self, planes: &mut [Vec<f32>], layer_out: &[f32]) -> Result<()> {
        ensure!(
            planes.len() == self.n,
            DimensionMismatch,
            "update: {} planes but the mix has {} streams",
            planes.len(),
            self.n
        );
        let old: Vec<Vec<f32>> = planes.to_vec();
        for n in 0..self.n {
            let len = old[n].len();
            ensure!(
                layer_out.len() == len,
                DimensionMismatch,
                "update: layer output has length {}, expected {len}",
                layer_out.len()
            );
            let mut acc = vec![0.0f32; len];
            for m in 0..self.n {
                let c = self.post[n * (self.n + 1) + m];
                for (a, xv) in acc.iter_mut().zip(old[m].iter()) {
                    *a += c * xv;
                }
            }
            let c = self.post[n * (self.n + 1) + self.n];
            for (a, lv) in acc.iter_mut().zip(layer_out.iter()) {
                *a += c * lv;
            }
            planes[n] = acc;
        }
        Ok(())
    }
}

/// The stored-layer mix mapping: virtual slot `v` uses the mix of
/// [`LoopSpec::stored_layer`] — looped cores share the mixing weights
/// exactly like every other per-layer tensor.
pub fn stored_mix_index(ls: &LoopSpec, v: usize) -> usize {
    ls.stored_layer(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_n1_is_the_vanilla_residual_exactly() {
        // THE A3 golden: with N = 1 and the identity mix, the
        // readout/update pair reproduces the vanilla residual stream
        // bit-for-bit.
        let mix = HcMix::identity(1);
        mix.validate().unwrap();
        let mut planes = vec![vec![1.0f32, 2.0, 3.0]];
        for step in 0..4 {
            let r = mix.readout(&planes, 0).unwrap();
            assert_eq!(r, planes[0], "readout must be the identity at step {step}");
            let layer_out: Vec<f32> = r.iter().map(|v| v * 2.0).collect();
            mix.update(&mut planes, &layer_out).unwrap();
            let want: Vec<f32> = r.iter().map(|v| v + v * 2.0).collect();
            assert_eq!(planes[0], want, "x + f(x) at step {step}");
        }
    }

    #[test]
    fn two_stream_mix_shapes_and_mapping() {
        let mix = HcMix::identity(2);
        mix.validate().unwrap();
        let mut planes = vec![vec![1.0f32, 1.0], vec![2.0, 2.0]];
        let r0 = mix.readout(&planes, 0).unwrap();
        assert_eq!(r0, planes[0]);
        let layer_out = vec![0.5f32, 0.5];
        mix.update(&mut planes, &layer_out).unwrap();
        assert_eq!(planes[0], vec![1.5f32, 1.5]);
        assert_eq!(planes[1], vec![2.5f32, 2.5]);
        // A non-identity readout mixes streams.
        let mut mixed = HcMix::identity(2);
        mixed.pre = vec![0.5, 0.5, 0.5, 0.5];
        let r = mixed.readout(&planes, 0).unwrap();
        assert_eq!(r, vec![2.0f32, 2.0], "the mean of both streams");
        // Shape validation.
        let bad = HcMix {
            n: 2,
            pre: vec![0.0; 3],
            post: vec![0.0; 6],
        };
        assert!(bad.validate().is_err());
        let mut planes1 = vec![vec![0.0f32; 2]];
        assert!(mix.readout(&planes1, 0).is_err());
        assert!(mix.update(&mut planes1, &[0.0]).is_err());
    }

    #[test]
    fn stored_layer_mapping_covers_loop_slots() {
        let ls = LoopSpec {
            loop_pre: 1,
            loop_core: 2,
            loop_k: 2,
            input_injection: false,
        };
        // 6 stored layers -> the virtual sequence [0 | 1 2 | 1 2 | 3 4 5]
        // (n_virtual = 1 + 2*2 + 3 = 8); virtual -> stored mix index maps
        // exactly like the weights.
        assert_eq!(ls.n_virtual(6), 8);
        let mapping: Vec<usize> = (0..ls.n_virtual(6))
            .map(|v| stored_mix_index(&ls, v))
            .collect();
        assert_eq!(mapping, vec![0, 1, 2, 1, 2, 3, 4, 5]);
    }
}
