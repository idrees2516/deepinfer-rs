//! IMRoPE — the interleaved multi-section rope of the Qwen4 family
//! (`rope.dimension_sections` with 4 entries, partial rotary 64/256).
//!
//! For text-only batches every section axis carries the same position
//! (llama.cpp: "for text-only tokens the batch expands each position to
//! `[p, p, p, 0]`"), so the rotation degenerates to one ladder:
//! `angle_j = pos · theta^(−j/pairs)` for the `pairs` rotary pairs, each
//! rotating the split-half pair `(j, j + n_rot/2)` within the first
//! `n_rot` dims — dims beyond stay untouched. The section table is kept
//! (validated) for the multimodal extension.

use deepinfer_core::{ensure, Result};

/// One rope: theta, sections and the pair geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct ImRope {
    /// `rope.freq_base` (1e7).
    pub theta: f32,
    /// `rope.dimension_sections` — text models: `[11, 11, 10, 0]`.
    pub sections: [u32; 4],
    /// Rotary width in dims (64) — always even.
    pub n_rot: usize,
    /// `n_rot / 2` pairs (32).
    pub pairs: usize,
}

impl ImRope {
    /// Validates `sections` against the pair count (`sum(sections[..3]) ==
    /// pairs`, the fourth entry the unused extra/vision axis).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on a mismatch.
    pub fn new(theta: f32, sections: [u32; 4], n_rot: usize) -> Result<ImRope> {
        ensure!(n_rot % 2 == 0 && n_rot > 0, InvalidArgument, "rope needs a positive even width, got {n_rot}");
        let pairs = n_rot / 2;
        let sum: u32 = sections.iter().take(3).sum();
        ensure!(
            sum == pairs as u32,
            InvalidArgument,
            "rope.dimension_sections sum {sum} does not match {pairs} rotary pairs"
        );
        Ok(ImRope { theta, sections, n_rot, pairs })
    }

    /// Rotates one vector (a head, `[dim]`, `dim >= n_rot`) in place for
    /// text position `pos`.
    pub fn rotate(&self, v: &mut [f32], pos: u64) {
        let mut ladder = Vec::with_capacity(self.pairs);
        self.fill_ladder(pos, &mut ladder);
        self.rotate_with_ladder(v, &ladder);
    }

    /// Fills `out` with the pairs' `(cos, sin)` ladder for `pos`.
    pub fn fill_ladder(&self, pos: u64, out: &mut Vec<(f32, f32)>) {
        out.clear();
        let theta_scale = self.theta.powf(-2.0 / self.n_rot as f32);
        let mut angle = pos as f32;
        for _ in 0..self.pairs {
            out.push((angle.cos(), angle.sin()));
            angle *= theta_scale;
        }
    }

    /// Rotates many equal-width head slices of `buf` (head `h` at
    /// `[h * head_dim, (h+1) * head_dim)`) for one position — the common
    /// attention shape.
    pub fn rotate_heads(&self, buf: &mut [f32], head_dim: usize, pos: u64, scratch: &mut Vec<(f32, f32)>) {
        self.fill_ladder(pos, scratch);
        for h in buf.chunks_exact_mut(head_dim) {
            self.rotate_with_ladder(h, scratch);
        }
    }

    /// Rotates `v` in place given a prepared ladder.
    pub fn rotate_with_ladder(&self, v: &mut [f32], ladder: &[(f32, f32)]) {
        let half = self.pairs;
        for (j, &(cos, sin)) in ladder.iter().enumerate() {
            let x0 = v[j];
            let x1 = v[j + half];
            v[j] = x0 * cos - x1 * sin;
            v[j + half] = x0 * sin + x1 * cos;
        }
    }

}

/// RMSNorm with the grouped (per-stream) gamma already folded to the
/// multiplier form: `y = x / sqrt(mean(x²) + eps) · w` (the sum in f64,
/// exactly ggml's `rms_norm` + `mul`).
pub fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    let sum: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let inv = (sum / x.len() as f64 + f64::from(eps)).sqrt().recip() as f32;
    for ((o, xv), wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *o = xv * inv * wv;
    }
}

/// RMSNorm without a weight (the indexer norms use a weight; this form
/// serves the PLE intermediate).
pub fn rmsnorm_plain(x: &[f32], eps: f32, out: &mut [f32]) {
    let sum: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let inv = (sum / x.len() as f64 + f64::from(eps)).sqrt().recip() as f32;
    for (o, xv) in out.iter_mut().zip(x.iter()) {
        *o = xv * inv;
    }
}

/// The GDN per-head L2 norm: `y = x / max(‖x‖₂, eps)` (the norm in f64,
/// eps a floor — ggml's `l2_norm` for the delta net, not the RMS form).
pub fn l2norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let sum: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let n = (sum as f32).sqrt().max(eps);
    let inv = 1.0 / n;
    for (o, xv) in out.iter_mut().zip(x.iter()) {
        *o = xv * inv;
    }
}

/// SiLU.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Softplus with the overflow guard (`x > 20 → x`), the mamba/gdn form.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_identity_at_zero_and_pair_split() {
        let r = ImRope::new(1e7, [11, 11, 10, 0], 64).expect("valid");
        let mut v = vec![1.0f32; 128];
        r.rotate(&mut v, 0);
        assert!(v.iter().all(|x| *x == 1.0));
        // Pair (2, 34) rotates within the first 64 dims; dims ≥ 64 unchanged.
        let mut v = vec![0.0f32; 128];
        v[2] = 1.0;
        v[70] = 5.0; // past the rotary width
        let mut w = v.clone();
        r.rotate(&mut w, 1);
        assert_ne!(w[2], v[2], "the rotary dim rotates");
        assert_eq!(w[70], v[70], "dims beyond n_rot pass through");
    }

    #[test]
    fn rms_and_l2_forms() {
        let x = [3.0f32, 4.0];
        let mut o = [0.0f32; 2];
        rmsnorm_plain(&x, 1e-6, &mut o);
        let n = o[0] * o[0] + o[1] * o[1];
        assert!((n - 2.0).abs() < 1e-5, "rmsnorm unit rms: {n}");
        l2norm(&x, 1e-6, &mut o);
        let n = (o[0] * o[0] + o[1] * o[1]).sqrt();
        assert!((n - 1.0).abs() < 1e-6, "l2norm unit norm: {n}");
    }
}
