//! The **FP4 block-scaled pooled index-key form** — the deployed index storage of MiniMax-M4.
//!
//! The M4 report pins the deployed index numerics (§2.4.2): *"Both indexer queries and keys undergo block-scaled FP4 quantization. Their dequantized representations are used for BF16 score computation, exposing sparse selection to index quantization error during training."* MFlashKV §5.3 pins the accounting: each pooled `d_I = 128`-dim key stores as FP4 with scales in **72 B** (`64` packed E2M1 nibbles + `8` E4M3 scale bytes), i.e. **18 B per token per layer** after the 4× Softmax Pool and **288 B per 16-token block** — *"a 14.2× overall reduction"* over the FP16 token form.
//!
//! ## The codec (the house FlashMLA-adjacent recipe)
//!
//! Per scale group of `group` consecutive dims (M4: 16): the scale is `E4M3_rne(amax / 6)` clamped to `[2^-9, 448]` (`6` is the largest E2M1 magnitude), each dim packs as the E2M1 nibble of `v / scale` with the **even-indexed dim in the low nibble**, and dequantization is `e2m1(nibble) · e4m3(scale)` — bit-identical to round-tripping the value through the deployed form. An all-zero group takes the smallest scale and zero nibbles (exact).
//!
//! ## Determinism
//!
//! The codec is a pure elementwise function of its inputs with a fixed visit order, so identical inputs produce bit-identical bytes; quantizing a dequantized key reproduces its bytes exactly (the codec is idempotent on its own range).

use deepinfer_core::format::{e2m1_to_f32, e4m3_to_f32, f32_to_e2m1_rne, f32_to_e4m3_rne};
use deepinfer_core::{ensure, Result};

/// Largest E2M1 magnitude.
const E2M1_MAX: f32 = 6.0;
/// Smallest positive E4M3 (the all-zero-group scale floor).
const E4M3_MIN_SUBNORMAL: f32 = 1.0 / 512.0; // 2^-9
/// Largest finite E4M3 (the scale ceiling).
const E4M3_MAX: f32 = 448.0;

/// The FP4 scale group for a `d_I`-dim pooled key: the largest of `{16, 8, 4, 2}` dividing `d` (the deployed M4 group is 16; smaller test geometries keep a power-of-two group).
///
/// # Errors
/// [`deepinfer_core::Error::InvalidArgument`] on a zero/odd `d` or one with no power-of-two group.
pub fn fp4_group(d_index: usize) -> Result<usize> {
    ensure!(d_index >= 1, InvalidArgument, "index_dim must be >= 1 (got {d_index})");
    for g in [16usize, 8, 4, 2] {
        if d_index % g == 0 {
            return Ok(g);
        }
    }
    Err(deepinfer_core::Error::InvalidArgument(format!(
        "index_dim {d_index} admits no power-of-two FP4 scale group (need an even dim divisible by 16, 8, 4 or 2)"
    )))
}

/// The byte length of one pooled key's FP4 form: `ceil(d/2)` packed nibbles + `d/group` E4M3 scales (M4: `64 + 8 = 72`).
///
/// # Errors
/// Propagates [`fp4_group`].
pub fn fp4_key_bytes(d_index: usize) -> Result<usize> {
    let group = fp4_group(d_index)?;
    Ok(d_index.div_ceil(2) + d_index / group)
}

/// Quantizes one pooled index key (`d` dims) into its FP4 block-scaled form — `[d/2]` packed E2M1 bytes (even dim low) followed by `[d/group]` E4M3 scale bytes.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on a wrong row width; [`deepinfer_core::Error::InvalidArgument`] on a non-positive width or a non-finite value (the append path already validates finiteness); [`deepinfer_core::Error::Numerical`] never — the scale recipe saturates rather than degenerating.
pub fn quantize_pooled_key_fp4(k: &[f32], group: usize) -> Result<Vec<u8>> {
    let d = k.len();
    ensure!(d >= 1, InvalidArgument, "pooled key must hold at least one dim (got {d})");
    ensure!(d % group == 0, DimensionMismatch, "pooled key width {d} is not a multiple of the scale group {group}");
    let mut out = vec![0u8; d / 2 + d / group];
    for g in 0..d / group {
        let seg = &k[g * group..(g + 1) * group];
        let mut amax = 0.0f32;
        for &v in seg {
            ensure!(v.is_finite(), Numerical, "pooled key dim is not finite ({v}) — cannot quantize");
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        // amax / 6 clamped to the E4M3 range: amax == 0 takes the floor
        // scale (zero nibbles stay exact), a huge amax saturates at 448.
        let scale_val = (amax / E2M1_MAX).clamp(E4M3_MIN_SUBNORMAL, E4M3_MAX);
        let scale_byte = f32_to_e4m3_rne(scale_val, true);
        let scale = e4m3_to_f32(scale_byte);
        out[d / 2 + g] = scale_byte;
        for (kk, &v) in seg.iter().enumerate() {
            let nib = f32_to_e2m1_rne(v / scale);
            let idx = g * group + kk;
            if idx % 2 == 0 {
                out[idx / 2] = nib; // low nibble (byte was zero-initialized)
            } else {
                out[idx / 2] |= nib << 4; // high nibble
            }
        }
    }
    Ok(out)
}

/// Reverses [`quantize_pooled_key_fp4`] exactly: `k[i] = e2m1(nibble(i)) · e4m3(scale(i/group))`, the even dim read from the low nibble.
///
/// # Errors
/// [`deepinfer_core::Error::DimensionMismatch`] on a wrong byte length; [`deepinfer_core::Error::InvalidArgument`] on a non-positive width or group.
pub fn dequantize_pooled_key_fp4(bytes: &[u8], d: usize, group: usize) -> Result<Vec<f32>> {
    ensure!(d >= 1, InvalidArgument, "pooled key must hold at least one dim (got {d})");
    ensure!(group >= 1, InvalidArgument, "scale group must be >= 1 (got {group})");
    ensure!(d % group == 0, DimensionMismatch, "width {d} is not a multiple of the scale group {group}");
    let expect = d / 2 + d / group;
    ensure!(
        bytes.len() == expect,
        DimensionMismatch,
        "FP4 pooled key holds {} bytes, expected d/2 + d/group = {expect}",
        bytes.len()
    );
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        let nib = if i % 2 == 0 { bytes[i / 2] & 0x0F } else { bytes[i / 2] >> 4 };
        out[i] = e2m1_to_f32(nib) * e4m3_to_f32(bytes[d / 2 + i / group]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepinfer_core::prop::{prop, random_vec};
    use deepinfer_core::rng::Philox;

    #[test]
    fn group_and_bytes_match_the_paper() {
        // M4: group 16, 72 B per pooled key (64 packed + 8 scales).
        assert_eq!(fp4_group(128).unwrap(), 16);
        assert_eq!(fp4_key_bytes(128).unwrap(), 72);
        // Smaller geometries degrade to the largest dividing group.
        assert_eq!(fp4_group(8).unwrap(), 8);
        assert_eq!(fp4_key_bytes(8).unwrap(), 5);
        assert_eq!(fp4_group(4).unwrap(), 4);
        assert_eq!(fp4_group(2).unwrap(), 2);
        assert!(fp4_group(0).is_err());
        assert!(fp4_group(7).is_err());
    }

    #[test]
    fn round_trip_is_exact_on_the_lattice_and_idempotent_everywhere() {
        prop("fp4_pooled_key_round_trip", 0xF4, 64, |_it: u32, rng: &mut Philox| {
            let d = 128;
            let group = fp4_group(d).unwrap();
            let k = random_vec(rng, d, 3.0);
            let q = quantize_pooled_key_fp4(&k, group).unwrap();
            assert_eq!(q.len(), 72);
            let back = dequantize_pooled_key_fp4(&q, d, group).unwrap();
            // Idempotence: the codec's own range re-quantizes exactly.
            let q2 = quantize_pooled_key_fp4(&back, group).unwrap();
            assert_eq!(q, q2, "quantize(dequantize(q)) must reproduce the bytes");
            // Bounded relative error of the E2M1 lattice with the E4M3
            // scale: |back - k| <= 6 * scale * (relative step), checked
            // empirically against the per-group amax.
            for g in 0..d / group {
                let scale = e4m3_to_f32(q[d / 2 + g]);
                let step = 1.0 * scale; // the coarsest E2M1 rounding distance (the 4-to-6 midpoint)
                for i in g * group..(g + 1) * group {
                    assert!(
                        (back[i] - k[i]).abs() <= step + f32::EPSILON * scale.abs(),
                        "dim {i}: |{} - {}| exceeds the E2M1 step {step}",
                        back[i],
                        k[i]
                    );
                }
            }
            // Non-finite inputs are rejected.
            let bad = vec![f32::NAN; d];
            assert!(quantize_pooled_key_fp4(&bad, group).is_err());
            assert!(dequantize_pooled_key_fp4(&q[..71], d, group).is_err());
            Ok(())
        });
    }

    #[test]
    fn zero_key_is_exact() {
        let d = 128;
        let group = fp4_group(d).unwrap();
        let q = quantize_pooled_key_fp4(&vec![0.0; d], group).unwrap();
        assert_eq!(dequantize_pooled_key_fp4(&q, d, group).unwrap(), vec![0.0; d]);
    }
}
