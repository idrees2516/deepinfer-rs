//! The packed linear: one LAMQ-quantized weight matrix (`y = x @ W_effᵀ`)
//! with its incoherence rotations, stage-4 corrections and codecs.
//!
//! Operationally (the reference `_packed_matvec_or_matmul`):
//!
//! ```text
//! xr = rht_in(x, s_in)          — H·diag(s_in)·x   (the rotated basis)
//! y  = xr @ Qᵀ                  — Q = decode(codes, scales, lut)
//! y  = rht_out(y, s_out)        — H·diag(s_out)·y  (when the side rotates)
//! y *= row_scale                 — the stage-4 per-row correction
//! y += (x @ Aᵀ) @ Bᵀ             — the stage-4 rank-r LoRA adapter
//! ```
//!
//! The NVFP4 form rotates the input per 16-value block instead
//! (`block16_rht_in` with per-block signs) and skips the output
//! rotation; the fp16 form is a plain dense matrix. The decode of a row
//! is bit-exact ([`super::fmt`]); the accumulation uses the tier's
//! lane-16 dot, so results are deterministic everywhere.

use std::sync::Arc;

use deepinfer_core::{ensure, Error, Result};

use super::fmt as lf;
use super::st::half_to_f32;

/// The dot over one row, deterministic (the tier's lane-16 kernel —
/// copied here so the lamq module owns its whole compute path).
#[inline]
fn dot_row(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut lane = [0.0f32; 16];
    let n16 = n & !15;
    let mut c = 0;
    while c < n16 {
        for t in 0..16 {
            lane[t] += a[c + t] * b[c + t];
        }
        c += 16;
    }
    while c < n {
        lane[(c - n16) & 15] += a[c] * b[c];
        c += 1;
    }
    let mut t = 0.0f32;
    for v in lane {
        t += v;
    }
    t
}

/// The NVFP4 side-parts (the unrotated native 4-bit form).
pub struct Nvfp4 {
    /// Two 4-bit E2M1 values per byte, low nibble first: `[m, n/2]`.
    pub codes: Arc<Vec<u8>>,
    /// E4M3 block scales: `[m, n/16]`.
    pub block_scales: Arc<Vec<u8>>,
    /// One outer scalar per leading index.
    pub outer: f32,
    /// The 16 ±1 signs shared by every block's rotation.
    pub s_blk: [f32; 16],
}

/// One packed weight matrix plus every correction around it.
pub struct LamqLinear {
    /// The format id (`"rtr2"`, `"lm6"`, `"nvfp4r"`, `"fp16"`).
    pub fmt: String,
    /// Rows (out features).
    pub m: usize,
    /// Columns (in features).
    pub n: usize,
    /// The packed codes, row-major: trellis rows are `wpr` little-endian
    /// u32 words; lm rows are the k-bit payload; fp16 rows are bf16
    /// bytes; nvfp4 rows are `n/2` bytes.
    pub codes: Arc<Vec<u8>>,
    /// One f16 scale per row (raw bits).
    pub scales: Arc<Vec<u16>>,
    /// The codebook (4096 for trellis, 2^k for lm) when not shared.
    pub lut: Option<Arc<Vec<f32>>>,
    /// The input-side ±1 signs (`n` values, ±1.0).
    pub s_in: Arc<Vec<f32>>,
    /// The output-side ±1 signs (`m` values) when the side rotates.
    pub s_out: Option<Arc<Vec<f32>>>,
    /// The per-row stage-4 scale.
    pub row_scale: Option<Arc<Vec<f32>>>,
    /// The LoRA adapter's `A` (`[r, n]`).
    pub lora_a: Option<Arc<Vec<f32>>>,
    /// The LoRA adapter's `B` (`[m, r]`).
    pub lora_b: Option<Arc<Vec<f32>>>,
    /// The NVFP4 parts (when `fmt == "nvfp4r"`).
    pub nv: Option<Nvfp4>,
}

impl LamqLinear {
    /// Decodes rows `[row0, row0 + count)` into `out` (`count * n`
    /// values, row-major). The basis stays rotated (the caller applies
    /// the input/output transforms).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on codec shape mismatches.
    pub fn decode_rows(&self, lut_global: &[f32; 4096], row0: usize, count: usize, out: &mut [f32]) -> Result<()> {
        ensure!(out.len() == count * self.n, DimensionMismatch, "decode_rows buffer");
        if self.fmt == "fp16" {
            for r in 0..count {
                let base = (row0 + r) * self.n * 2;
                for (c, o) in out[r * self.n..(r + 1) * self.n].iter_mut().enumerate() {
                    let h = u16::from_le_bytes([self.codes[base + c * 2], self.codes[base + c * 2 + 1]]);
                    *o = f32::from_bits(u32::from(h) << 16);
                }
            }
            return Ok(());
        }
        if self.fmt == "nvfp4r" {
            let nv = self.nv.as_ref().expect("nvfp4r parts");
            let e4m3 = lf::e4m3_table();
            for r in 0..count {
                let row = row0 + r;
                let base = row * self.n / 2;
                for b in 0..self.n / 2 {
                    let byte = nv.codes[base + b];
                    out[r * self.n + b * 2] = lf::E2M1[(byte & 0xF) as usize];
                    out[r * self.n + b * 2 + 1] = lf::E2M1[(byte >> 4) as usize];
                }
                // Scale per 16-value block.
                for blk in 0..self.n / 16 {
                    let bs = e4m3[nv.block_scales[row * (self.n / 16) + blk] as usize];
                    for j in 0..16 {
                        out[r * self.n + blk * 16 + j] *= bs;
                    }
                }
                for v in out[r * self.n..(r + 1) * self.n].iter_mut() {
                    *v *= nv.outer;
                }
            }
            return Ok(());
        }
        let lut: &[f32] = match &self.lut {
            Some(l) => l,
            None => lut_global,
        };
        if lf::is_rtr_fmt(&self.fmt) {
            let wpr = lf::rtr_wpr(self.n, &self.fmt)?;
            for r in 0..count {
                let row = row0 + r;
                let bytes = &self.codes[row * wpr * 4..(row + 1) * wpr * 4];
                lf::decode_trellis_row(
                    bytes,
                    self.scales[row],
                    lut.try_into().map_err(|_| Error::invalid("trellis lut is not 4096 entries"))?,
                    self.n,
                    &self.fmt,
                    &mut out[r * self.n..(r + 1) * self.n],
                )?;
            }
            return Ok(());
        }
        if let Some(bits) = self.fmt.strip_prefix("lm") {
            let bits: u32 = bits
                .parse()
                .map_err(|_| Error::invalid(format!("bad lm format {}", self.fmt)))?;
            let per_row = lm_row_bytes(self.n, bits)?;
            for r in 0..count {
                let row = row0 + r;
                let bytes = &self.codes[row * per_row..(row + 1) * per_row];
                lf::decode_lm_row(
                    bytes,
                    self.scales[row],
                    lut,
                    self.n,
                    bits,
                    &mut out[r * self.n..(r + 1) * self.n],
                )?;
            }
            return Ok(());
        }
        Err(Error::invalid(format!("unknown lamq format {}", self.fmt)))
    }

    /// The number of bytes one lm row occupies.
    #[must_use]
    pub fn code_row_bytes(&self) -> usize {
        if self.fmt == "fp16" {
            self.n * 2
        } else if self.fmt == "nvfp4r" {
            self.n / 2
        } else if lf::is_rtr_fmt(&self.fmt) {
            lf::rtr_wpr(self.n, &self.fmt).unwrap_or(0) * 4
        } else {
            self.fmt
                .strip_prefix("lm")
                .and_then(|b| b.parse::<u32>().ok())
                .and_then(|b| lm_row_bytes(self.n, b).ok())
                .unwrap_or(0)
        }
    }

    /// `y = x @ W_effᵀ` for one token — the decode fused with the
    /// lane-16 dot, the rotations and the corrections. `y.len() == m`.
    ///
    /// # Errors
    /// Codec errors; shape mismatches.
    pub fn gemv(&self, lut_global: &[f32; 4096], x: &[f32], y: &mut [f32]) -> Result<()> {
        ensure!(x.len() == self.n && y.len() == self.m, DimensionMismatch, "lamq gemv shapes");
        let mut xr = x.to_vec();
        self.rotate_in(&mut xr)?;
        let mut wrow = vec![0.0f32; self.n];
        let mut lane_rows: Vec<f32> = Vec::with_capacity(self.m);
        for r in 0..self.m {
            self.decode_rows(lut_global, r, 1, &mut wrow)?;
            lane_rows.push(dot_row(&wrow, &xr));
        }
        y.copy_from_slice(&lane_rows);
        self.post(y, x)
    }

    /// The input rotation (identity for nvfp4r — its blocks rotate in
    /// [`LamqLinear::rotate_in_blocks`]... which the GEMM path handles
    /// separately).
    ///
    /// # Errors
    /// As [`lf::rht_in`].
    pub fn rotate_in(&self, x: &mut [f32]) -> Result<()> {
        if self.fmt == "nvfp4r" {
            let nv = self.nv.as_ref().expect("nvfp4 parts");
            return lf::block16_rht_in(x, &nv.s_blk);
        }
        lf::rht_in(x, &self.s_in)
            .map_err(|e| Error::invalid(format!("rotate_in({} m={} n={} x={}): {e}", self.fmt, self.m, self.n, x.len())))
    }

    /// The output transform and the stage-4 corrections.
    ///
    /// # Errors
    /// Shape errors; [`lf::rht_out`].
    pub fn post(&self, y: &mut [f32], x: &[f32]) -> Result<()> {
        if let Some(s_out) = &self.s_out {
            lf::rht_out(y, s_out)?;
        }
        if let Some(rs) = &self.row_scale {
            for (v, s) in y.iter_mut().zip(rs.iter()) {
                *v *= s;
            }
        }
        if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
            let r = b.len() / self.m;
            ensure!(a.len() == r * self.n && x.len() == self.n, DimensionMismatch, "lora shapes");
            let mut dx = vec![0.0f32; r];
            for (o, arow) in dx.iter_mut().zip(a.chunks_exact(self.n)) {
                *o = dot_row(arow, x);
            }
            for (i, yv) in y.iter_mut().enumerate() {
                // B is [m, r] row-major.
                let brow = &b[i * r..(i + 1) * r];
                *yv += dot_row(brow, &dx);
            }
        }
        Ok(())
    }
}

/// The packed bytes one lm row of `n` values at `bits` occupies.
///
/// # Errors
/// [`Error::InvalidArgument`] on an unsupported width.
pub fn lm_row_bytes(n: usize, bits: u32) -> Result<usize> {
    Ok(match bits {
        4 => n / 2,
        5 => (n * 5 + 31) / 32 * 4,
        6 => (n / 4) * 3,
        8 => n,
        other => return Err(Error::invalid(format!("lm{other} row bytes"))),
    })
}

/// The bf16 decode helper for the fp16 format rows.
#[must_use]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Re-exported for the loader's sign conversions (the packs store ±1
/// as int8).
#[must_use]
pub fn i8_signs(bytes: &[u8]) -> Vec<f32> {
    bytes
        .iter()
        .map(|&b| if i8::from_le_bytes([b]) >= 0 { 1.0f32 } else { -1.0f32 })
        .collect()
}

/// The unused-scale warning silencer (scales are read via index).
#[allow(dead_code)]
fn _scale_h(scale: u16) -> f32 {
    half_to_f32(scale)
}
