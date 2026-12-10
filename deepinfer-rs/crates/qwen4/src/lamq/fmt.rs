//! The LAMQ codecs: the periodic **row-trellis** codes, the **Lloyd-Max**
//! scalar codes, **NVFP4** blocks, the fast Walsh-Hadamard transform and
//! the bit-packed ±1 sign arrays — each a bit-exact port of the
//! reference NumPy implementation (`runtime_cuda/qwen4/codec.py`,
//! `runtime_cuda/format_metadata.py`).
//!
//! A *trellis* row packs one 12-bit state per column at periodic,
//! format-dependent bit widths (`rtr2p5` alternates 2- and 3-bit
//! steps): decoding gathers the 4096-entry shared codebook at each
//! column's 12-bit window and multiplies the row's f16 scale. A
//! *Lloyd-Max* row packs plain k-bit codebook indices (k ∈ 4, 5, 6, 8).
//! *NVFP4* packs two E2M1 values per byte with E4M3 block scales and
//! one outer scalar. Every rotated matrix carries ±1 sign arrays:
//! `s_in` on the input side, `s_out` on the output side, applied around
//! a normalized Walsh-Hadamard transform.

use deepinfer_core::{ensure, Error, Result};

use super::st::half_to_f32;

/// The periodic trellis bit-step sequences per format (the widths run in
/// column order; a period's last column occupies the row's low bits).
#[must_use]
pub fn kseq(fmt: &str) -> Option<&'static [u32]> {
    Some(match fmt {
        "rtr1" => &[1],
        "rtr2" => &[2],
        "rtr3" => &[3],
        "rtr4" => &[4],
        "rtr5" => &[5],
        "rtr1p5" => &[1, 2],
        "rtr2p25" => &[2, 2, 2, 3],
        "rtr2p5" => &[2, 3],
        "rtr2p75" => &[2, 3, 3, 3],
        "rtr3p5" => &[3, 4],
        _ => return None,
    })
}

/// Whether `fmt` is a trellis format.
#[must_use]
pub fn is_rtr_fmt(fmt: &str) -> bool {
    kseq(fmt).is_some()
}

/// The bit offset of each state relative to the low bit of its period
/// (the reference `rtr_period_offsets`).
#[must_use]
fn period_offsets(steps: &[u32]) -> Vec<u32> {
    (0..steps.len()).map(|i| steps[i + 1..].iter().sum()).collect()
}

/// The number of 32-bit words in an unpadded scalar trellis row of `n`
/// columns (the reference `rtr_wpr`).
///
/// # Errors
/// [`Error::InvalidArgument`] when the row does not span whole periods
/// and whole words.
pub fn rtr_wpr(n: usize, fmt: &str) -> Result<usize> {
    let steps = kseq(fmt).ok_or_else(|| Error::invalid(format!("not a trellis format: {fmt}")))?;
    ensure!(n > 0, InvalidArgument, "a trellis row needs columns");
    let (periods, partial) = (n / steps.len(), n % steps.len());
    let total: u32 = steps.iter().sum();
    let (words, tail_bits) = ((periods * total as usize) / 32, (periods * total as usize) % 32);
    ensure!(
        partial == 0 && tail_bits == 0,
        InvalidArgument,
        "{fmt} row of {n} columns must span whole periods and whole 32-bit words"
    );
    Ok(words)
}

/// The per-column bit positions of a trellis row of `n` columns: period
/// `p`'s base is `(n/L - 1 - p) * sum(steps)` (the periods run
/// backward, the last period at the low bits), each column offset by
/// its state's offset inside the period (the reference `decode_trellis`
/// `base`/`bp` arrays).
#[must_use]
fn trellis_bit_positions(n: usize, fmt: &str) -> Vec<u64> {
    let steps = kseq(fmt).expect("checked by the caller");
    let per = steps.len();
    let total: u64 = steps.iter().sum::<u32>() as u64;
    let offs = period_offsets(steps);
    let mut bp = vec![0u64; n];
    for c in 0..n {
        let p = c / per;
        let j = c % per;
        bp[c] = ((n / per - 1 - p) as u64) * total + u64::from(offs[j]);
    }
    bp
}

/// Decodes one trellis row (`words` = `rtr_wpr(n, fmt)` little-endian
/// u32 words) into `out[..n]` — each column gathers the 4096-entry f32
/// `lut` at its 12-bit window and multiplies the row's f16 `scale`.
/// Bit-exact against `decode_trellis_np`.
///
/// # Errors
/// [`Error::InvalidArgument`] on a wrong word count.
pub fn decode_trellis_row(words: &[u8], scale: u16, lut: &[f32; 4096], n: usize, fmt: &str, out: &mut [f32]) -> Result<()> {
    let wpr = rtr_wpr(n, fmt)?;
    ensure!(
        words.len() == wpr * 4,
        InvalidArgument,
        "trellis row of {n} columns needs {wpr} words, got {}",
        words.len() / 4
    );
    ensure!(out.len() >= n, InvalidArgument, "trellis out buffer too small");
    let sc = half_to_f32(scale);
    let bp = trellis_bit_positions(n, fmt);
    // The bit positions are < n*max_steps <= 2^24, so u64 pairs cover any
    // window (the reference reads a u64 pair per column, zero-padded
    // past the row's last word).
    let word = |i: usize| -> u64 {
        if i >= wpr {
            return 0;
        }
        u64::from(u32::from_le_bytes([words[i * 4], words[i * 4 + 1], words[i * 4 + 2], words[i * 4 + 3]]))
    };
    for (c, &bits) in bp.iter().enumerate() {
        let wi = (bits / 32) as usize;
        let off = bits % 32;
        let pair = word(wi) | (word(wi + 1) << 32);
        let state = ((pair >> off) & 4095) as usize;
        out[c] = lut[state] * sc;
    }
    Ok(())
}

/// Unpacks Lloyd-Max codes into per-column indices (k ∈ 4, 5, 6, 8),
/// bit-exact against `unpack_lm_codes_np`.
///
/// # Errors
/// [`Error::InvalidArgument`] on an unsupported bit width.
pub fn lm_indices(packed: &[u8], n: usize, bits: u32, out: &mut [u32]) -> Result<()> {
    ensure!(out.len() >= n, InvalidArgument, "lm index buffer too small");
    match bits {
        8 => {
            for (o, b) in out.iter_mut().zip(packed.iter()).take(n) {
                *o = u32::from(*b);
            }
        }
        4 => {
            for c in 0..n {
                let b = packed[c / 2];
                out[c] = u32::from(if c % 2 == 0 { b & 15 } else { b >> 4 });
            }
        }
        6 => {
            // 4 codes per 3 bytes.
            ensure!(packed.len() >= (n / 4) * 3, InvalidArgument, "lm6 payload too short");
            for g in 0..n / 4 {
                let base = g * 3;
                let v = u32::from(packed[base]) | (u32::from(packed[base + 1]) << 8) | (u32::from(packed[base + 2]) << 16);
                out[g * 4] = v & 63;
                out[g * 4 + 1] = (v >> 6) & 63;
                out[g * 4 + 2] = (v >> 12) & 63;
                out[g * 4 + 3] = (v >> 18) & 63;
            }
        }
        5 => {
            // 5-bit fields in a little-endian u32 stream.
            let words = packed.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).collect::<Vec<_>>();
            let need = (n * 5 + 31) / 32;
            ensure!(words.len() >= need, InvalidArgument, "lm5 payload too short");
            let mut ext = words.clone();
            ext.push(0);
            for c in 0..n {
                let bits = (c * 5) as u64;
                let wi = (bits / 32) as usize;
                let off = bits % 32;
                let pair = ext[wi] | (ext[wi + 1] << 32);
                out[c] = ((pair >> off) & 31) as u32;
            }
        }
        other => return Err(Error::invalid(format!("unsupported lm bits={other}"))),
    }
    Ok(())
}

/// Decodes one Lloyd-Max row: `lut[idx] × scale` per column (the LUT is
/// the format's 2^k-entry codebook).
///
/// # Errors
/// As [`lm_indices`].
pub fn decode_lm_row(packed: &[u8], scale: u16, lut: &[f32], n: usize, bits: u32, out: &mut [f32]) -> Result<()> {
    let mut idx = vec![0u32; n];
    lm_indices(packed, n, bits, &mut idx)?;
    let sc = half_to_f32(scale);
    for (o, &i) in out.iter_mut().zip(idx.iter()).take(n) {
        *o = lut[i as usize] * sc;
    }
    Ok(())
}

/// The E2M1 four-bit floats (NVFP4's mantissa values).
pub const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The E4M3 byte table (256 entries; the NaN code reads as 0, matching
/// `e4m3_table_np`).
#[must_use]
pub fn e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let (exp, mant) = ((b >> 3) & 0xF, b & 0x7);
        t[b] = if exp == 15 && mant == 7 {
            0.0
        } else if exp == 0 {
            sign * (mant as f32 / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
        };
    }
    t
}

/// Unpacks bit-packed ±1 signs (`uint8[..., n/8]`, little bit order)
/// into `±1.0` f32s — the reference `unpack_signs_np`.
#[must_use]
pub fn unpack_signs(packed: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![1.0f32; n];
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let byte = packed[i / 8];
        *o = if (byte >> (i % 8)) & 1 != 0 { 1.0 } else { -1.0 };
    }
    out
}

/// The in-place fast Walsh-Hadamard transform on a power-of-two `x`
/// (Sylvester order, normalized by `1/sqrt(n)`) — the reference
/// `fwht_pow2_np`.
///
/// # Errors
/// [`Error::InvalidArgument`] when `x.len()` is not a power of two.
pub fn fwht(x: &mut [f32]) -> Result<()> {
    let n = x.len();
    ensure!(n.is_power_of_two(), InvalidArgument, "fwht needs a power-of-two length, got {n}");
    let mut h = 1usize;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in 0..h {
                let a = x[i + j];
                let b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let inv = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
    Ok(())
}

/// The random-Hadamard input transform: multiply by the ±1 signs, then
/// the normalized FWHT (`rht_in`).
///
/// # Errors
/// As [`fwht`].
pub fn rht_in(x: &mut [f32], signs: &[f32]) -> Result<()> {
    ensure!(signs.len() >= x.len(), InvalidArgument, "rht_in: {} signs for {} values", signs.len(), x.len());
    for (v, s) in x.iter_mut().zip(signs.iter()) {
        *v *= s;
    }
    fwht(x)
}

/// The output transform: the normalized FWHT, then multiply by the
/// ±1 signs (`rht_out`).
///
/// # Errors
/// As [`fwht`].
pub fn rht_out(y: &mut [f32], signs: &[f32]) -> Result<()> {
    fwht(y)?;
    ensure!(signs.len() >= y.len(), InvalidArgument, "rht_out: too few signs");
    for (v, s) in y.iter_mut().zip(signs.iter()) {
        *v *= s;
    }
    Ok(())
}

/// The 16x16 normalized Sylvester Hadamard matrix, `H/4` — the NVFP4
/// block rotation's basis (`h16_matrix_np`).
#[must_use]
pub fn h16() -> [f32; 256] {
    let mut h = [0.0f32; 256];
    // Sylvester: H[i][j] = (-1)^popcount(i & j).
    for i in 0..16 {
        for j in 0..16 {
            h[i * 16 + j] = if (i & j).count_ones() % 2 == 0 { 0.25 } else { -0.25 };
        }
    }
    h
}

/// The per-16-block input rotation for NVFP4 rows:
/// `x_blk · diag(s_blk) · H^T` (the reference `_block16_rht_in`).
///
/// # Errors
/// [`Error::InvalidArgument`] on a length that is not a 16 multiple.
pub fn block16_rht_in(x: &mut [f32], s_blk: &[f32; 16]) -> Result<()> {
    ensure!(x.len() % 16 == 0, InvalidArgument, "block16 needs a 16 multiple");
    let h = h16();
    let n = x.len() / 16;
    let mut tmp = vec![0.0f32; 16];
    for b in 0..n {
        let blk = &mut x[b * 16..(b + 1) * 16];
        for j in 0..16 {
            blk[j] *= s_blk[j];
        }
        for i in 0..16 {
            let mut acc = 0.0f32;
            for j in 0..16 {
                acc += blk[j] * h[i * 16 + j];
            }
            tmp[i] = acc;
        }
        blk.copy_from_slice(&tmp);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trellis bit-position schedule matches the reference arrays
    /// for `rtr2p5` (the (2,3) format).
    #[test]
    fn trellis_positions_match_reference() {
        // Reference: base = arange(n/L - 1, -1, -1) * sum(steps);
        // bp = (base[:, None] + offsets).reshape(n)
        let n = 8;
        let bp = trellis_bit_positions(n, "rtr2p5");
        // L=2, total=5, offsets=(3, 0): periods 3,2,1,0 at bits
        // 15,10,5,0; column 0 of a period at +3, column 1 at +0.
        assert_eq!(bp, vec![18, 15, 13, 10, 8, 5, 3, 0]);
    }

    /// Words-per-row math matches `rtr_wpr` for the real widths.
    #[test]
    fn wpr_matches() {
        assert_eq!(rtr_wpr(2048, "rtr2").unwrap(), 128);
        assert_eq!(rtr_wpr(2048, "rtr3").unwrap(), 192);
        assert_eq!(rtr_wpr(512, "rtr3").unwrap(), 48);
        assert_eq!(rtr_wpr(2048, "rtr2p5").unwrap(), 160);
        assert!(rtr_wpr(100, "rtr2p5").is_err());
    }

    /// A tiny trellis row decodes by hand: the 12-bit window of a
    /// column includes the following columns' state bits (the trellis
    /// context), exactly as the reference gather.
    #[test]
    fn trellis_row_decodes() {
        let n = 32;
        let fmt = "rtr2";
        let mut words = vec![0u8; 8]; // wpr = 64 bits / 32 = 2 words
        // Column 31 (last) is at bits [0, 2): state 0b01; column 30 at
        // bits [2, 4): state 0b10.
        words[0] = 0b0000_1001;
        let mut lut = [0.0f32; 4096];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = i as f32;
        }
        let mut out = vec![0.0; 32];
        decode_trellis_row(&words, 0x3c00 /* 1.0 */, &lut, n, fmt, &mut out).unwrap();
        // Column 31's 12-bit window = 0b1001 = 9 (its own 2 bits plus
        // column 30's 2 bits); column 30's window shifts them out.
        assert_eq!(out[31], 9.0);
        assert_eq!(out[30], 2.0);
        // Columns whose windows sit fully in zeroed bits gather LUT[0].
        assert_eq!(out[0], 0.0);
    }

    /// LM nibble unpacking (low nibble first).
    #[test]
    fn lm_nibbles() {
        let packed = [0x21u8, 0x43];
        let mut idx = [0u32; 4];
        lm_indices(&packed, 4, 4, &mut idx).unwrap();
        assert_eq!(idx, [1, 2, 3, 4]);
    }

    /// Signs unpack little-bit-first.
    #[test]
    fn signs_unpack() {
        let packed = [0b1010_1010u8];
        let s = unpack_signs(&packed, 8);
        assert_eq!(s, [-1.0f32, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    }

    /// The FWHT equals the dense Sylvester product on a small vector.
    #[test]
    fn fwht_matches_dense() {
        let x0 = [1.0f32, 2.0, -1.0, 0.5, 3.0, -2.0, 0.25, 1.5];
        let mut x = x0;
        fwht(&mut x).unwrap();
        let n = x0.len();
        for i in 0..n {
            let mut acc = 0.0f32;
            for (j, &v) in x0.iter().enumerate() {
                // Sylvester H[i][j] = (-1)^(popcount(i & j)) / sqrt(n)
                let bit = (i & j).count_ones() % 2;
                let h = if bit == 0 { 1.0 } else { -1.0 } / (n as f32).sqrt();
                acc += h * v;
            }
            assert!((acc - x[i]).abs() < 1e-6, "fwht[{i}] = {} want {acc}", x[i]);
        }
    }

    /// The H16 matrix equals the Sylvester recursion / 4.
    #[test]
    fn h16_shape() {
        let h = h16();
        assert_eq!(h[0], 0.25);
        // H[i][j] = (-1)^popcount(i & j) / 4.
        assert_eq!(h[255], 0.25); // popcount(15) = 4, even.
        assert_eq!(h[16], 0.25); // H[1][0]: popcount(0) even.
        assert_eq!(h[17], -0.25); // H[1][1]: popcount(1) odd.
        // Orthonormal rows: H H^T = I.
        let mut g = [0.0f32; 256];
        for i in 0..16 {
            for j in 0..16 {
                let mut acc = 0.0;
                for k in 0..16 {
                    acc += h[i * 16 + k] * h[j * 16 + k];
                }
                g[i * 16 + j] = acc;
            }
        }
        for i in 0..16 {
            for j in 0..16 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((g[i * 16 + j] - want).abs() < 1e-6);
            }
        }
    }
}
