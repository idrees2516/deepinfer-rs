//! Strata's quantization formats, exactly as the v0.2.28 engine
//! (engine 0.1.74) defines them: the GGUF tensor-type ids (all 34
//! live ids of ggml's `enum ggml_type`, including Strata's own
//! additions 39–42), the block layouts of
//! `engine/include/strata/quant/strata-quant-common.h` (generated
//! from the type tables; every `static_assert` size is mirrored by
//! the [`GgmlType::bytes_per_block`] table), and the scalar
//! reference dequantizers of `engine/src/quant/dequant.cpp` /
//! `sk_codecs.cpp` — the same float operations, so a requantizer
//! built on them gives the same bytes.
//!
//! Strata-specific formats this module owns beyond stock ggml:
//!
//! * **Q2_0 (id 42)** — the *PrismML* 2-bit ternary encoding
//!   (`00=-1, 01=0, 10=+1, 11=+2` times one fp16 scale, 64 values per
//!   block — gguf-py cannot even represent the type). **Q1_0 (id
//!   41)** is its 1-bit sibling (128 values per block); the engine's
//!   own `can_dequant` set does not include it, so ours does not
//!   either (block math only).
//! * **NVFP4 (40) / MXFP4 (39)** — E2M1 nibbles with UE4M3-per-16 /
//!   E8M0-per-32 block scales (the halved decoders ggml uses).
//! * **The S_K / SF4 / MX8 codecs** (`engine/src/quant/sk_codecs.cpp`)
//!   — the `.strata` v1.0/v1.1 native expert codecs: 256-weight
//!   super-blocks (4 × 64 sub-groups, one fp16 scale + four u8
//!   sub-scale bytes per super-block) in S1_25/S1_5/S2_K…S6_K/S8_K,
//!   lossless NVFP4 (SF4) and MXFP8 (MX8), and the GGUF_RAW expert
//!   body (a 32-byte `GgufExpertHeader` followed by native ggml
//!   block bodies of the per-expert quant types).
//!
//! The IQ1/IQ2/IQ3 family (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/
//! IQ3_XXS/IQ3_S) ships block math and identification only — their
//! value decoders (the 2D-lattice grids and sign packs of ggml's
//! `ggml-common.h` part 2) are the documented follow-up lane;
//! [`GgmlType::dequant_row`] returns a structured error naming the
//! type. Q8_1/Q8_K/TQ1_0/TQ2_0 are activation/ternary formats the
//! engine never dequantizes row-wise; they get the same treatment.

use deepinfer_core::{ensure, Error, Result};

/// The 256-value super-block of the K-quants and the S_K codecs
/// (`QK_K`).
pub const QK_K: usize = 256;

// ---------------------------------------------------------------------------
// fp16 / bf16 / float8 decode — exact ports of the engine's helpers
// ---------------------------------------------------------------------------

/// IEEE 754 binary16 → f32, exact (subnormals included). Port of
/// the engine's `fp16_to_fp32` (`sk_codecs.cpp`), itself the ggml
/// half decoder.
#[must_use]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize.
            let mut e = 127 - 14;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf / NaN: keep the payload.
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// bfloat16 → f32 (the top half of an f32).
#[must_use]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// The E2M1 value table (times two, integral — ggml's `kvalues_fp4`:
/// MXFP4 and NVFP4 nibble decode).
const KVALUES_FP4_2X: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The E2M1 value table (float values, ggml's E2M1 with the sign
/// nibble).
const KVALUES_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The IQ4_NL codebook (`kvalues_iq4nl`: 16 non-linear levels).
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// ggml's UE4M3 (NVFP4 sub-block scale) decoder, halved as ggml does
/// (`ue4m3_formula`, `internal.hpp`): E4M3FN with the 0x7F NaN
/// sentinel mapped to 0. Exact.
#[must_use]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = u32::from((x >> 3) & 0xf);
    let man = f32::from(x & 0x7);
    let raw = if exp == 0 {
        man / 512.0 // ldexp(man, -9)
    } else {
        (1.0 + man / 8.0) * (2f32).powi(exp as i32 - 7) // ldexp(1+man/8, exp-7)
    };
    raw * 0.5
}

/// ggml's E8M0 (MXFP4 block scale) decoder, halved as ggml does
/// (`e8m0_to_fp32_half`): 2^(x-2) for x<2, else 2^(x-1) — the table
/// in `internal.hpp` written as the bit pattern it builds.
#[must_use]
pub fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

/// The plain E4M3FN decoder the SF4/MX8 codecs use
/// (`E4M3Table::E4M3Table`, `sk_codecs.cpp`): subnormals at man/512,
/// 0x7F → 0 (the NaN sentinel the encoder guards), sign bit applied.
#[must_use]
pub fn e4m3(x: u8) -> f32 {
    let exp = u32::from((x & 0x7f) >> 3);
    let man = u32::from(x & 0x07);

    let val = if (x & 0x7f) == 0x7f {
        0.0
    } else if exp == 0 {
        f32::from(man as u8) * (1.0 / 512.0)
    } else {
        let shift = exp as i32 - 7;
        let base = 1.0 + f32::from(man as u8) * 0.125;
        base * (2f32).powi(shift)
    };
    if x & 0x80 != 0 {
        -val
    } else {
        val
    }
}

/// The plain UE8M0 decoder the MX8 codec uses (`ue8m0_to_f32`):
/// 2^(e-127), with 0 → 2^-127 and 255 → 0.
#[must_use]
pub fn ue8m0(x: u8) -> f32 {
    match x {
        0 => 5.877_472e-39, // 2^-127
        255 => 0.0,
        e => f32::from_bits(u32::from(e) << 23),
    }
}

// ---------------------------------------------------------------------------
// GgmlType — the GGUF tensor types
// ---------------------------------------------------------------------------

/// A GGUF tensor type: ggml's `enum ggml_type` ids, including the
/// four Strata added (MXFP4 39, NVFP4 40, Q1_0 41, Q2_0 42) — ids
/// 4/5/31/32/33/36/37/38 are removed types the engine's
/// `gguf_type_name` never names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    /// 32-bit float.
    F32 = 0,
    /// 16-bit float.
    F16 = 1,
    /// 4-bit values, one scale.
    Q4_0 = 2,
    /// 4-bit values, a scale and a minimum.
    Q4_1 = 3,
    /// 5-bit values, the fifth bits in `qh`.
    Q5_0 = 6,
    /// 5-bit values, a scale and a minimum.
    Q5_1 = 7,
    /// 8-bit values, one scale.
    Q8_0 = 8,
    /// 8-bit activations (scale + d·Σqs).
    Q8_1 = 9,
    /// 16 groups of 16: 4-bit scales/minimums, 2-bit values.
    Q2K = 10,
    /// 16 groups of 16: 6-bit scales, 3-bit values.
    Q3K = 11,
    /// 8 groups of 32: 6-bit scales/minimums, 4-bit values.
    Q4K = 12,
    /// 8 groups of 32: 6-bit scales/minimums, 5-bit values.
    Q5K = 13,
    /// 16 groups of 16: 8-bit scales, 6-bit values.
    Q6K = 14,
    /// 8-bit activations with per-16 sums.
    Q8K = 15,
    /// IQ2_XXS: grid indices, signs and scales packed in `qs`.
    Iq2Xxs = 16,
    /// IQ2_XS: 9-bit grid indices with signs, 4-bit scales.
    Iq2Xs = 17,
    /// IQ3_XXS: 8-bit grid indices, then packed signs and scales.
    Iq3Xxs = 18,
    /// IQ1_S: 11-bit grid indices, 3-bit scales, a shift sign.
    Iq1S = 19,
    /// IQ4_NL: 4-bit indices into `kvalues_iq4nl`.
    Iq4Nl = 20,
    /// IQ3_S: 9-bit grid indices, sign bytes, 4-bit scales.
    Iq3S = 21,
    /// IQ2_S: 10-bit grid indices, sign bytes, 4-bit scales.
    Iq2S = 22,
    /// IQ4_XS: 4-bit indices into `kvalues_iq4nl`, 6-bit scales.
    Iq4Xs = 23,
    /// 8-bit signed integer.
    I8 = 24,
    /// 16-bit signed integer.
    I16 = 25,
    /// 32-bit signed integer.
    I32 = 26,
    /// 64-bit signed integer.
    I64 = 27,
    /// 64-bit float.
    F64 = 28,
    /// IQ1_M: 11-bit grid indices with shift bits, spread fp16 scale.
    Iq1M = 29,
    /// bfloat16.
    Bf16 = 30,
    /// TQ1_0: ternary, five values per byte in `qs`, four in `qh`.
    Tq1_0 = 34,
    /// TQ2_0: ternary, 2 bits per value.
    Tq2_0 = 35,
    /// MXFP4: E2M1 values with one E8M0 exponent (1 block).
    Mxfp4 = 39,
    /// NVFP4: E2M1 values with a UE4M3 scale per 16 (4 blocks).
    Nvfp4 = 40,
    /// Strata's 1-bit type: 1 bit per value and one scale.
    Q1_0 = 41,
    /// Strata's 2-bit ternary type (PrismML): 2 bits per value and
    /// one scale.
    Q2_0 = 42,
}

impl GgmlType {
    /// The type for a GGUF tensor-directory id.
    #[must_use]
    pub fn from_id(id: u32) -> Option<GgmlType> {
        Some(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            15 => GgmlType::Q8K,
            16 => GgmlType::Iq2Xxs,
            17 => GgmlType::Iq2Xs,
            18 => GgmlType::Iq3Xxs,
            19 => GgmlType::Iq1S,
            20 => GgmlType::Iq4Nl,
            21 => GgmlType::Iq3S,
            22 => GgmlType::Iq2S,
            23 => GgmlType::Iq4Xs,
            24 => GgmlType::I8,
            25 => GgmlType::I16,
            26 => GgmlType::I32,
            27 => GgmlType::I64,
            28 => GgmlType::F64,
            29 => GgmlType::Iq1M,
            30 => GgmlType::Bf16,
            34 => GgmlType::Tq1_0,
            35 => GgmlType::Tq2_0,
            39 => GgmlType::Mxfp4,
            40 => GgmlType::Nvfp4,
            41 => GgmlType::Q1_0,
            42 => GgmlType::Q2_0,
            _ => return None,
        })
    }

    /// The GGUF id.
    #[must_use]
    pub fn id(self) -> u32 {
        self as u32
    }

    /// The spelling the engine's `gguf_type_name` (and every Strata
    /// surface: fingerprints, catalog, `expert_bytes`) uses.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q8_1 => "Q8_1",
            GgmlType::Q2K => "Q2_K",
            GgmlType::Q3K => "Q3_K",
            GgmlType::Q4K => "Q4_K",
            GgmlType::Q5K => "Q5_K",
            GgmlType::Q6K => "Q6_K",
            GgmlType::Q8K => "Q8_K",
            GgmlType::Iq2Xxs => "IQ2_XXS",
            GgmlType::Iq2Xs => "IQ2_XS",
            GgmlType::Iq3Xxs => "IQ3_XXS",
            GgmlType::Iq1S => "IQ1_S",
            GgmlType::Iq4Nl => "IQ4_NL",
            GgmlType::Iq3S => "IQ3_S",
            GgmlType::Iq2S => "IQ2_S",
            GgmlType::Iq4Xs => "IQ4_XS",
            GgmlType::I8 => "I8",
            GgmlType::I16 => "I16",
            GgmlType::I32 => "I32",
            GgmlType::I64 => "I64",
            GgmlType::F64 => "F64",
            GgmlType::Iq1M => "IQ1_M",
            GgmlType::Bf16 => "BF16",
            GgmlType::Tq1_0 => "TQ1_0",
            GgmlType::Tq2_0 => "TQ2_0",
            GgmlType::Mxfp4 => "MXFP4",
            GgmlType::Nvfp4 => "NVFP4",
            GgmlType::Q1_0 => "Q1_0",
            GgmlType::Q2_0 => "Q2_0",
        }
    }

    /// Values per block (the `QK*` constants of
    /// `strata-quant-common.h`; 1 for the plain scalar types).
    #[must_use]
    pub fn elements_per_block(self) -> usize {
        match self {
            GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::I8
            | GgmlType::I16
            | GgmlType::I32
            | GgmlType::I64
            | GgmlType::F64 => 1,
            GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q8_1
            | GgmlType::Iq4Nl
            | GgmlType::Mxfp4 => 32,
            GgmlType::Nvfp4 => 64,
            GgmlType::Q2_0 => 64,
            GgmlType::Q1_0 => 128,
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq1S
            | GgmlType::Iq3S
            | GgmlType::Iq2S
            | GgmlType::Iq4Xs
            | GgmlType::Iq1M
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0 => QK_K,
        }
    }

    /// Bytes per block — every `static_assert` size of
    /// `strata-quant-common.h`, mirrored.
    #[must_use]
    pub fn bytes_per_block(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::I32 => 4,
            GgmlType::F16 | GgmlType::Bf16 | GgmlType::I16 => 2,
            GgmlType::I8 => 1,
            GgmlType::I64 | GgmlType::F64 => 8,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q8_1 => 36,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::Q8K => 292,
            GgmlType::Iq2Xxs => 66,
            GgmlType::Iq2Xs => 74,
            GgmlType::Iq2S => 82,
            GgmlType::Iq3Xxs => 98,
            GgmlType::Iq1S => 50,
            GgmlType::Iq4Nl => 18,
            GgmlType::Iq3S => 110,
            GgmlType::Iq4Xs => 136,
            GgmlType::Iq1M => 56,
            GgmlType::Tq1_0 => 54,
            GgmlType::Tq2_0 => 66,
            GgmlType::Mxfp4 => 17,
            GgmlType::Nvfp4 => 36,
            GgmlType::Q1_0 => 18,
            GgmlType::Q2_0 => 18,
        }
    }

    /// Effective bits per weight (the catalog's `bpw` figure, block
    /// bytes × 8 / values).
    #[must_use]
    pub fn bits_per_weight(self) -> f64 {
        (self.bytes_per_block() as f64 * 8.0) / self.elements_per_block() as f64
    }

    /// Bytes a row of `n` values occupies (n must divide the block
    /// size, exactly as the engine's geometry asserts).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `n` is not a block multiple.
    pub fn row_bytes(self, n: u64) -> Result<u64> {
        let el = self.elements_per_block() as u64;
        ensure!(
            n % el == 0,
            InvalidArgument,
            "{} row length {n} is not a multiple of its block size {el}",
            self.name()
        );
        Ok(n / el * self.bytes_per_block() as u64)
    }

    /// Whether [`GgmlType::dequant_row`] decodes this type — the
    /// engine's `can_dequant` set, minus the IQ1/IQ2/IQ3 family
    /// (their lattice-grid decoders are the follow-up lane) and
    /// minus the activation/ternary formats the engine itself never
    /// dequantizes row-wise (Q8_1, Q8_K, TQ1_0, TQ2_0, Q1_0).
    #[must_use]
    pub fn can_dequant(self) -> bool {
        matches!(
            self,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q8_0
                | GgmlType::Q2_0
                | GgmlType::Mxfp4
                | GgmlType::Nvfp4
                | GgmlType::Q2K
                | GgmlType::Q3K
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Iq4Nl
                | GgmlType::Iq4Xs
        )
    }

    /// Reference dequantization of one row of `n` values (n a block
    /// multiple; `src` exactly [`GgmlType::row_bytes`] long) — the
    /// engine's scalar reference, ported (same float operations).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `n` is not a block multiple
    /// or `src` has the wrong length; [`Error::Unsupported`] naming
    /// the type when [`GgmlType::can_dequant`] is false.
    pub fn dequant_row(self, src: &[u8], out: &mut [f32], n: u64) -> Result<()> {
        ensure!(
            n % self.elements_per_block() as u64 == 0,
            InvalidArgument,
            "{} row length {n} is not a multiple of its block size {}",
            self.name(),
            self.elements_per_block()
        );
        let want = self.row_bytes(n)?;
        ensure!(
            src.len() as u64 == want,
            InvalidArgument,
            "{} row needs {want} bytes (got {})",
            self.name(),
            src.len()
        );
        ensure!(
            out.len() as u64 >= n,
            InvalidArgument,
            "output buffer holds {} values for a {n}-value row",
            out.len()
        );
        if !self.can_dequant() {
            return Err(Error::UnsupportedDType(format!(
                "{} dequantization is not implemented yet (block math is: {} bytes per {} values)",
                self.name(),
                self.bytes_per_block(),
                self.elements_per_block()
            )));
        }
        let n = n as usize;
        match self {
            GgmlType::F32 => {
                for (i, v) in src.chunks_exact(4).take(n).enumerate() {
                    out[i] = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                }
            }
            GgmlType::F16 => {
                for i in 0..n {
                    out[i] = fp16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                }
            }
            GgmlType::Bf16 => {
                for i in 0..n {
                    out[i] = bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                }
            }
            GgmlType::Q4_0 => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 18));
                    let qs = &src[b * 18 + 2..b * 18 + 18];
                    for j in 0..16 {
                        out[b * 32 + j] = ((qs[j] & 0x0f) as i32 - 8) as f32 * d;
                        out[b * 32 + j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
            GgmlType::Q4_1 => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 20));
                    let m = fp16_to_f32(le_u16(src, b * 20 + 2));
                    let qs = &src[b * 20 + 4..b * 20 + 20];
                    for j in 0..16 {
                        out[b * 32 + j] = f32::from(qs[j] & 0x0f) * d + m;
                        out[b * 32 + j + 16] = f32::from(qs[j] >> 4) * d + m;
                    }
                }
            }
            GgmlType::Q5_0 => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 22));
                    let qh = u32::from_le_bytes([
                        src[b * 22 + 2],
                        src[b * 22 + 3],
                        src[b * 22 + 4],
                        src[b * 22 + 5],
                    ]);
                    let qs = &src[b * 22 + 6..b * 22 + 22];
                    for j in 0..16 {
                        let xh0 = ((qh >> j) << 4) & 0x10;
                        let xh1 = (qh >> (j + 12)) & 0x10;
                        let x0 = ((qs[j] & 0x0f) as u32 | xh0) as i32 - 16;
                        let x1 = ((qs[j] >> 4) as u32 | xh1) as i32 - 16;
                        out[b * 32 + j] = x0 as f32 * d;
                        out[b * 32 + j + 16] = x1 as f32 * d;
                    }
                }
            }
            GgmlType::Q5_1 => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 24));
                    let m = fp16_to_f32(le_u16(src, b * 24 + 2));
                    let qh = u32::from_le_bytes([
                        src[b * 24 + 4],
                        src[b * 24 + 5],
                        src[b * 24 + 6],
                        src[b * 24 + 7],
                    ]);
                    let qs = &src[b * 24 + 8..b * 24 + 24];
                    for j in 0..16 {
                        let xh0 = ((qh >> j) << 4) & 0x10;
                        let xh1 = (qh >> (j + 12)) & 0x10;
                        let x0 = (qs[j] & 0x0f) as u32 | xh0;
                        let x1 = (qs[j] >> 4) as u32 | xh1;
                        out[b * 32 + j] = x0 as f32 * d + m;
                        out[b * 32 + j + 16] = x1 as f32 * d + m;
                    }
                }
            }
            GgmlType::Q8_0 => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 34));
                    for j in 0..32 {
                        out[b * 32 + j] = f32::from(src[b * 34 + 2 + j] as i8) * d;
                    }
                }
            }
            GgmlType::Q2_0 => {
                // Strata's PrismML ternary: 00=-1, 01=0, 10=+1, 11=+2.
                for b in 0..n / 64 {
                    let d = fp16_to_f32(le_u16(src, b * 18));
                    let qs = &src[b * 18 + 2..b * 18 + 18];
                    for j in 0..64 {
                        let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                        out[b * 64 + j] = (i32::from(q) - 1) as f32 * d;
                    }
                }
            }
            GgmlType::Mxfp4 => {
                for b in 0..n / 32 {
                    let d = e8m0_half(src[b * 17]);
                    let qs = &src[b * 17 + 1..b * 17 + 17];
                    for j in 0..16 {
                        out[b * 32 + j] = f32::from(KVALUES_FP4_2X[(qs[j] & 0x0f) as usize]) * d;
                        out[b * 32 + j + 16] = f32::from(KVALUES_FP4_2X[(qs[j] >> 4) as usize]) * d;
                    }
                }
            }
            GgmlType::Nvfp4 => {
                const QK: usize = 64;
                const SUB: usize = 16;
                for b in 0..n / QK {
                    for s in 0..QK / SUB {
                        let d = ue4m3_half(src[b * 36 + s]);
                        let yb = &mut out[b * QK + s * SUB..b * QK + (s + 1) * SUB];
                        for j in 0..SUB / 2 {
                            let byte = src[b * 36 + 4 + s * (SUB / 2) + j];
                            yb[j] = f32::from(KVALUES_FP4_2X[(byte & 0x0f) as usize]) * d;
                            yb[j + SUB / 2] = f32::from(KVALUES_FP4_2X[(byte >> 4) as usize]) * d;
                        }
                    }
                }
            }
            GgmlType::Q2K => dequant_q2k(src, out, n),
            GgmlType::Q3K => dequant_q3k(src, out, n),
            GgmlType::Q4K => dequant_q4k(src, out, n),
            GgmlType::Q5K => dequant_q5k(src, out, n),
            GgmlType::Q6K => dequant_q6k(src, out, n),
            GgmlType::Iq4Nl => {
                for b in 0..n / 32 {
                    let d = fp16_to_f32(le_u16(src, b * 18));
                    let qs = &src[b * 18 + 2..b * 18 + 18];
                    for j in 0..16 {
                        out[b * 32 + j] = f32::from(KVALUES_IQ4NL[(qs[j] & 0x0f) as usize]) * d;
                        out[b * 32 + j + 16] = f32::from(KVALUES_IQ4NL[(qs[j] >> 4) as usize]) * d;
                    }
                }
            }
            GgmlType::Iq4Xs => {
                for b in 0..n / QK_K {
                    let d = fp16_to_f32(le_u16(src, b * 136));
                    let scales_h = u16::from_le_bytes([src[b * 136 + 2], src[b * 136 + 3]]);
                    let scales_l = &src[b * 136 + 4..b * 136 + 8];
                    let qs = &src[b * 136 + 8..b * 136 + 136];
                    let mut y = &mut out[b * QK_K..b * QK_K + QK_K];
                    for ib in 0..QK_K / 32 {
                        let ls = ((u16::from(scales_l[ib / 2]) >> (4 * (ib % 2))) & 0xf) as u32
                            | ((((scales_h >> (2 * ib)) & 3) as u32) << 4);
                        let dl = d * (ls as i32 - 32) as f32;
                        let qb = &qs[ib * 16..ib * 16 + 16];
                        for j in 0..16 {
                            y[j] = dl * f32::from(KVALUES_IQ4NL[(qb[j] & 0x0f) as usize]);
                            y[j + 16] = dl * f32::from(KVALUES_IQ4NL[(qb[j] >> 4) as usize]);
                        }
                        y = &mut y[32..];
                    }
                }
            }
            _ => unreachable!("can_dequant checked above"),
        }
        Ok(())
    }
}

/// Little-endian u16 at `at` in `src`.
fn le_u16(src: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([src[at], src[at + 1]])
}

/// ggml's 6-bit (scale, min) pair reader of the Q4_K/Q5_K scales
/// bytes (`get_scale_min_k4`).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Q2_K: {scales[16], qs[64], d, dmin} — 16 groups of 16.
fn dequant_q2k(src: &[u8], out: &mut [f32], n: usize) {
    for b in 0..n / QK_K {
        let base = b * 84;
        let d = fp16_to_f32(le_u16(src, base + 80));
        let min = fp16_to_f32(le_u16(src, base + 82));
        let scales = &src[base..base + 16];
        let mut q = base + 16;
        let mut y = b * QK_K;
        let mut is = 0;
        for _n in (0..QK_K).step_by(128) {
            let mut shift = 0u32;
            for _ in 0..4 {
                let mut sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0f);
                let ml = min * f32::from(sc >> 4);
                for l in 0..16 {
                    out[y] = dl * f32::from((src[q + l] >> shift) & 3) - ml;
                    y += 1;
                }
                sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0f);
                let ml = min * f32::from(sc >> 4);
                for l in 0..16 {
                    out[y] = dl * f32::from((src[q + l + 16] >> shift) & 3) - ml;
                    y += 1;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

/// Q3_K: {hmask[32], qs[64], scales[12], d} — 16 groups of 16, the
/// high bit of each 4-bit value in `hmask`.
fn dequant_q3k(src: &[u8], out: &mut [f32], n: usize) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    for b in 0..n / QK_K {
        let base = b * 110;
        let d_all = fp16_to_f32(le_u16(src, base + 108));
        let mut q = base + 32;
        let hm = base;
        // 12 scale bytes → 16 6-bit scales (the ggml aux shuffle;
        // only aux[0..3] are read — aux[3] is fully rebuilt).
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes([
                src[base + 96 + 4 * i],
                src[base + 97 + 4 * i],
                src[base + 98 + 4 * i],
                src[base + 99 + 4 * i],
            ]);
        }
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales = [0i8; 16];
        for i in 0..16 {
            scales[i] = (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
        }
        let mut y = b * QK_K;
        let mut is = 0;
        let mut m = 1u8;
        for _n in (0..QK_K).step_by(128) {
            let mut shift = 0u32;
            for _ in 0..4 {
                let dl = d_all * (i32::from(scales[is]) - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((src[q + l] >> shift) & 3) as i8;
                    let hm_bit = if src[hm + l] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (i32::from(qv) - hm_bit) as f32;
                    y += 1;
                }
                let dl = d_all * (i32::from(scales[is]) - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((src[q + l + 16] >> shift) & 3) as i8;
                    let hm_bit = if src[hm + l + 16] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (i32::from(qv) - hm_bit) as f32;
                    y += 1;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

/// Q4_K: {d, dmin, scales[12], qs[128]} — 8 groups of 32.
fn dequant_q4k(src: &[u8], out: &mut [f32], n: usize) {
    for b in 0..n / QK_K {
        let base = b * 144;
        let d = fp16_to_f32(le_u16(src, base));
        let min = fp16_to_f32(le_u16(src, base + 2));
        let scales = &src[base + 4..base + 16];
        let mut q = base + 16;
        let mut y = b * QK_K;
        let mut is = 0;
        for _ in (0..QK_K).step_by(64) {
            let (sc, m) = scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = min * f32::from(m);
            let (sc, m) = scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = min * f32::from(m);
            // One byte holds two 4-bit values: the low nibble feeds
            // the first 32, the high nibble the next 32 (q advances
            // 32 bytes per 64 values).
            for l in 0..32 {
                out[y] = d1 * f32::from(src[q + l] & 0x0f) - m1;
                y += 1;
            }
            for l in 0..32 {
                out[y] = d2 * f32::from(src[q + l] >> 4) - m2;
                y += 1;
            }
            q += 32;
            is += 2;
        }
    }
}

/// Q5_K: {d, dmin, scales[12], qh[32], qs[128]} — 8 groups of 32.
fn dequant_q5k(src: &[u8], out: &mut [f32], n: usize) {
    for b in 0..n / QK_K {
        let base = b * 176;
        let d = fp16_to_f32(le_u16(src, base));
        let min = fp16_to_f32(le_u16(src, base + 2));
        let scales = &src[base + 4..base + 16];
        // qh's 32 bytes are shared: each group pair reads two bits of
        // each byte (u1/u2 walk the bits); qs advances 32 bytes per
        // 64 values (low nibble first, high nibble second).
        let qh = base + 16;
        let mut q = base + 48;
        let mut y = b * QK_K;
        let mut is = 0;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _ in (0..QK_K).step_by(64) {
            let (sc, m) = scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = min * f32::from(m);
            let (sc, m) = scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = min * f32::from(m);
            for l in 0..32 {
                let qh_bit = if src[qh + l] & u1 != 0 { 16 } else { 0 };
                out[y] = d1 * (u32::from(src[q + l] & 0x0f) + qh_bit) as f32 - m1;
                y += 1;
            }
            for l in 0..32 {
                let qh_bit = if src[qh + l] & u2 != 0 { 16 } else { 0 };
                out[y] = d2 * (u32::from(src[q + l] >> 4) + qh_bit) as f32 - m2;
                y += 1;
            }
            q += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Q6_K: {ql[128], qh[64], scales[16] (i8), d} — 16 groups of 16.
fn dequant_q6k(src: &[u8], out: &mut [f32], n: usize) {
    for b in 0..n / QK_K {
        let base = b * 210;
        let d = fp16_to_f32(le_u16(src, base + 208));
        let mut y = b * QK_K;
        for g in 0..QK_K / 128 {
            let ql = base + g * 64;
            let qh = base + 128 + g * 32;
            let sc = base + 192 + g * 8;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((src[ql + l] & 0x0f) as u32) | (((src[qh + l]) & 3) as u32) << 4) as i8
                    as i32
                    - 32;
                let q2 = (((src[ql + l + 32] & 0x0f) as u32)
                    | (((src[qh + l] >> 2) & 3) as u32) << 4) as i8 as i32
                    - 32;
                let q3 = (((src[ql + l] >> 4) as u32) | (((src[qh + l] >> 4) & 3) as u32) << 4)
                    as i8 as i32
                    - 32;
                let q4 = (((src[ql + l + 32] >> 4) as u32) | (((src[qh + l] >> 6) & 3) as u32) << 4)
                    as i8 as i32
                    - 32;
                out[y + l] = d * f32::from(src[sc + is] as i8) * q1 as f32;
                out[y + l + 32] = d * f32::from(src[sc + is + 2] as i8) * q2 as f32;
                out[y + l + 64] = d * f32::from(src[sc + is + 4] as i8) * q3 as f32;
                out[y + l + 96] = d * f32::from(src[sc + is + 6] as i8) * q4 as f32;
            }
            y += 128;
        }
    }
}

// ---------------------------------------------------------------------------
// SkCode — the .strata native codecs
// ---------------------------------------------------------------------------

/// The `.strata` expert-body codec (`enum class SkCode`,
/// `sk_codecs.hpp`). Values 0–8 are the 256-weight super-block
/// codecs (6-byte header: fp16 `d` + four u8 sub-group scales
/// `u[0..4]`, payload after); 15/16 are the v1.1 lossless native
/// codecs; 20 wraps raw ggml block bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SkCode {
    /// 48 B: 6 B hdr + 40 B 4D-lattice 5-bit indices + 2 B fine
    /// nibble multipliers.
    S1_25 = 0,
    /// 58 B: 6 B hdr + 52 B base-3 ternary, 5 trits/byte.
    S1_5 = 1,
    /// 70 B: 6 B hdr + 64 B 2-bit symmetric half-integer q in 0..3.
    S2K = 2,
    /// 102 B: 6 B hdr + 96 B 3-bit symmetric half-integer q in 0..7.
    S3K = 3,
    /// 134 B: 6 B hdr + 128 B 4-bit symmetric half-integer q in 0..15.
    S4K = 4,
    /// 166 B: 6 B hdr + 160 B 5-bit symmetric half-integer q in 0..31.
    S5K = 5,
    /// 198 B: 6 B hdr + 192 B 6-bit symmetric half-integer q in 0..63.
    S6K = 6,
    /// 262 B: 6 B hdr + 256 B 8-bit signed q in [-127..127].
    S8K = 8,
    /// Lossless NVFP4: E2M1 nibbles + F8_E4M3/16w block scales +
    /// F32 amax/denom (.strata v1.1).
    Sf4 = 15,
    /// Lossless MXFP8: F8_E4M3 weights + UE8M0/32w block scales
    /// (.strata v1.1).
    Mx8 = 16,
    /// Lossless native GGUF block expert body (Q8_0/Q4_K/Q5_K/
    /// Q6_K/IQ3_S/IQ4_NL/IQ4_XS/MXFP4), behind a
    /// [`GgufExpertHeader`].
    GgufRaw = 20,
}

impl SkCode {
    /// The codec for an id (`SkCode` byte).
    #[must_use]
    pub fn from_id(id: u8) -> Option<SkCode> {
        Some(match id {
            0 => SkCode::S1_25,
            1 => SkCode::S1_5,
            2 => SkCode::S2K,
            3 => SkCode::S3K,
            4 => SkCode::S4K,
            5 => SkCode::S5K,
            6 => SkCode::S6K,
            8 => SkCode::S8K,
            15 => SkCode::Sf4,
            16 => SkCode::Mx8,
            20 => SkCode::GgufRaw,
            _ => return None,
        })
    }

    /// The id.
    #[must_use]
    pub fn id(self) -> u8 {
        self as u8
    }

    /// The spelling used in engine diagnostics.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            SkCode::S1_25 => "S1_25",
            SkCode::S1_5 => "S1_5",
            SkCode::S2K => "S2_K",
            SkCode::S3K => "S3_K",
            SkCode::S4K => "S4_K",
            SkCode::S5K => "S5_K",
            SkCode::S6K => "S6_K",
            SkCode::S8K => "S8_K",
            SkCode::Sf4 => "SF4",
            SkCode::Mx8 => "MX8",
            SkCode::GgufRaw => "GGUF_RAW",
        }
    }

    /// `superblock_bytes` (the S_K codecs; 0 for the others, whose
    /// row layout is not a 6-byte-header super-block).
    #[must_use]
    pub fn superblock_bytes(self) -> usize {
        match self {
            SkCode::S1_25 => 48,
            SkCode::S1_5 => 58,
            SkCode::S2K => 70,
            SkCode::S3K => 102,
            SkCode::S4K => 134,
            SkCode::S5K => 166,
            SkCode::S6K => 198,
            SkCode::S8K => 262,
            SkCode::Sf4 | SkCode::Mx8 | SkCode::GgufRaw => 0,
        }
    }

    /// Weights per super-block (`QK_S`, 256; 4 × 64 sub-groups).
    pub const SUPERBLOCK: usize = 256;

    /// Bytes one row of `n` weights occupies in this codec.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `n` is not a 256 multiple
    /// (S_K) or a 16/32 multiple (SF4/MX8); [`Error::Unsupported`]
    /// for GGUF_RAW, whose length is the header's to say.
    pub fn row_bytes(self, n: u64) -> Result<u64> {
        match self {
            SkCode::S1_25
            | SkCode::S1_5
            | SkCode::S2K
            | SkCode::S3K
            | SkCode::S4K
            | SkCode::S5K
            | SkCode::S6K
            | SkCode::S8K => {
                ensure!(
                    n % Self::SUPERBLOCK as u64 == 0,
                    InvalidArgument,
                    "{} row length {n} is not a multiple of the 256-weight super-block",
                    self.name()
                );
                Ok(n / Self::SUPERBLOCK as u64 * self.superblock_bytes() as u64)
            }
            SkCode::Sf4 => {
                // E2M1 nibbles + one E4M3 scale per 16 weights.
                ensure!(
                    n % 16 == 0,
                    InvalidArgument,
                    "SF4 row length {n} is not a multiple of 16"
                );
                Ok(n / 2 + n / 16)
            }
            SkCode::Mx8 => {
                // E4M3 bytes + one UE8M0 scale per 32 weights.
                ensure!(
                    n % 32 == 0,
                    InvalidArgument,
                    "MX8 row length {n} is not a multiple of 32"
                );
                Ok(n + n / 32)
            }
            SkCode::GgufRaw => Err(Error::UnsupportedDType(
                "GGUF_RAW row length is the GgufExpertHeader's to say (gu/dn types, per-expert scales)"
                    .to_string(),
            )),
        }
    }
}

/// The 32-byte aligned header prepended to `SkCode::GgufRaw` expert
/// bodies (`struct GgufExpertHeader`, `sk_codecs.hpp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GgufExpertHeader {
    /// `0x47475546` ("GGUF" little-endian).
    pub magic: u32,
    /// ggml type of the gate/up weights.
    pub gu_type: GgmlType,
    /// ggml type of the down weights.
    pub dn_type: GgmlType,
    /// Bit 0: 1 = interleaved (even rows gate, odd rows up), 0 =
    /// split ([gate rows 0..F-1; up rows F..2F-1]).
    pub flags: u32,
    /// Per-expert scale for gate (1.0 when absent).
    pub gate_scale: f32,
    /// Per-expert scale for up (1.0 when absent).
    pub up_scale: f32,
    /// Per-expert scale for down (1.0 when absent).
    pub dn_scale: f32,
    /// Padding to 32 bytes.
    pub reserved: u32,
}

impl GgufExpertHeader {
    /// The magic every GGUF_RAW expert header carries.
    pub const MAGIC: u32 = 0x4747_5546; // "GGUF" (LE)

    /// Parse the 32-byte header.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on the wrong length or magic, or
    /// unknown ggml type ids.
    pub fn parse(bytes: &[u8]) -> Result<GgufExpertHeader> {
        ensure!(
            bytes.len() >= 32,
            InvalidArgument,
            "GgufExpertHeader needs 32 bytes (got {})",
            bytes.len()
        );
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        ensure!(
            magic == Self::MAGIC,
            InvalidArgument,
            "GgufExpertHeader magic is not GGUF (got {magic:#x})"
        );
        let gu_raw = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let dn_raw = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        Ok(GgufExpertHeader {
            magic,
            gu_type: GgmlType::from_id(gu_raw).ok_or_else(|| {
                Error::invalid(format!(
                    "GgufExpertHeader gu_type id {gu_raw} is not a ggml type"
                ))
            })?,
            dn_type: GgmlType::from_id(dn_raw).ok_or_else(|| {
                Error::invalid(format!(
                    "GgufExpertHeader dn_type id {dn_raw} is not a ggml type"
                ))
            })?,
            flags: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            gate_scale: f32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            up_scale: f32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            dn_scale: f32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            reserved: u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
        })
    }
}

/// The S1_25 4D-lattice codebook (`kS125Codebook`, exact match to
/// `S125_CODEBOOK` in `tools/squant/codecs.py`): 32 entries × 4
/// values, 5-bit indices — 16 sign corners, 8 axis magnitudes, the
/// zero, 7 paired corners.
const S125_CODEBOOK: [[i8; 4]; 32] = [
    [-1, -1, -1, -1],
    [-1, -1, -1, 1],
    [-1, -1, 1, -1],
    [-1, -1, 1, 1],
    [-1, 1, -1, -1],
    [-1, 1, -1, 1],
    [-1, 1, 1, -1],
    [-1, 1, 1, 1],
    [1, -1, -1, -1],
    [1, -1, -1, 1],
    [1, -1, 1, -1],
    [1, -1, 1, 1],
    [1, 1, -1, -1],
    [1, 1, -1, 1],
    [1, 1, 1, -1],
    [1, 1, 1, 1],
    [2, 0, 0, 0],
    [-2, 0, 0, 0],
    [0, 2, 0, 0],
    [0, -2, 0, 0],
    [0, 0, 2, 0],
    [0, 0, -2, 0],
    [0, 0, 0, 2],
    [0, 0, 0, -2],
    [0, 0, 0, 0],
    [2, 2, 0, 0],
    [-2, -2, 0, 0],
    [0, 0, 2, 2],
    [0, 0, -2, -2],
    [2, -2, 0, 0],
    [0, 0, 2, -2],
    [2, 0, 2, 0],
];

/// The base-3 ternary decode of one S1_5 payload byte
/// (`Trit5Table`: value j of byte b is (b / 3^j) % 3 - 1; bytes
/// 243–255 are unused, and byte 51 reuses trit 0 for q[255]).
#[must_use]
pub fn trit5(byte: u8, j: usize) -> i8 {
    let mut x = u32::from(byte);
    for _ in 0..j {
        x /= 3;
    }
    ((x % 3) as i32 - 1) as i8
}

/// Reference dequantization of one S_K super-block payload
/// (`dequant_sk_row`): header = fp16 `d` + four u8 sub-group scales
/// (effective scale `d · u[g]/255`), then the codec payload.
fn dequant_sk_superblock(code: SkCode, block: &[u8], out: &mut [f32; 256]) {
    let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let u = [block[2], block[3], block[4], block[5]];
    let pl = &block[6..];
    let sub = |g: usize| -> f32 { d * f32::from(u[g]) / 255.0 };
    match code {
        SkCode::S8K => {
            for g in 0..4 {
                let eff = sub(g);
                for i in 0..64 {
                    out[g * 64 + i] = f32::from(pl[g * 64 + i] as i8) * eff;
                }
            }
        }
        SkCode::S1_5 => {
            let mut q = [0i8; 256];
            for i in 0..51 {
                for j in 0..5 {
                    q[5 * i + j] = trit5(pl[i], j);
                }
            }
            q[255] = trit5(pl[51], 0);
            for g in 0..4 {
                let eff = sub(g);
                for i in 0..64 {
                    out[g * 64 + i] = f32::from(q[g * 64 + i]) * eff;
                }
            }
        }
        SkCode::S1_25 => {
            let mut q = [0i8; 256];
            let mut fine = [0f32; 4];
            for g in 0..8 {
                let p = &pl[g * 5..g * 5 + 5];
                let bits40 = u64::from(p[0])
                    | (u64::from(p[1]) << 8)
                    | (u64::from(p[2]) << 16)
                    | (u64::from(p[3]) << 24)
                    | (u64::from(p[4]) << 32);
                for j in 0..8 {
                    let idx = ((bits40 >> (5 * j)) & 0x1f) as usize;
                    let c = &S125_CODEBOOK[idx];
                    let base = (g * 8 + j) * 4;
                    q[base] = c[0];
                    q[base + 1] = c[1];
                    q[base + 2] = c[2];
                    q[base + 3] = c[3];
                }
            }
            let (f0, f1) = (pl[40], pl[41]);
            fine[0] = 0.5 + f32::from(f0 & 0x0f) / 15.0;
            fine[1] = 0.5 + f32::from(f0 >> 4) / 15.0;
            fine[2] = 0.5 + f32::from(f1 & 0x0f) / 15.0;
            fine[3] = 0.5 + f32::from(f1 >> 4) / 15.0;
            for g in 0..4 {
                let eff = sub(g) * fine[g];
                for i in 0..64 {
                    out[g * 64 + i] = f32::from(q[g * 64 + i]) * eff;
                }
            }
        }
        SkCode::S2K | SkCode::S3K | SkCode::S4K | SkCode::S5K | SkCode::S6K => {
            let mut q = [0u8; 256];
            let half = match code {
                SkCode::S2K => {
                    for i in 0..64 {
                        let b = pl[i];
                        q[4 * i] = b & 3;
                        q[4 * i + 1] = (b >> 2) & 3;
                        q[4 * i + 2] = (b >> 4) & 3;
                        q[4 * i + 3] = (b >> 6) & 3;
                    }
                    1.5f32
                }
                SkCode::S3K => {
                    for i in 0..64 {
                        let b = pl[i];
                        q[4 * i] = b & 3;
                        q[4 * i + 1] = (b >> 2) & 3;
                        q[4 * i + 2] = (b >> 4) & 3;
                        q[4 * i + 3] = (b >> 6) & 3;
                    }
                    let hi = &pl[64..96];
                    for i in 0..32 {
                        for b in 0..8 {
                            if (hi[i] >> b) & 1 != 0 {
                                q[8 * i + b] |= 4;
                            }
                        }
                    }
                    3.5f32
                }
                SkCode::S4K | SkCode::S5K => {
                    for i in 0..128 {
                        let b = pl[i];
                        q[2 * i] = b & 0x0f;
                        q[2 * i + 1] = b >> 4;
                    }
                    if code == SkCode::S5K {
                        let hi = &pl[128..160];
                        for i in 0..32 {
                            for b in 0..8 {
                                if (hi[i] >> b) & 1 != 0 {
                                    q[8 * i + b] |= 16;
                                }
                            }
                        }
                        15.5f32
                    } else {
                        7.5f32
                    }
                }
                _ => {
                    // S6K: nibbles + 2-bit high halves.
                    for i in 0..128 {
                        let b = pl[i];
                        q[2 * i] = b & 0x0f;
                        q[2 * i + 1] = b >> 4;
                    }
                    let hi = &pl[128..192];
                    for i in 0..64 {
                        let h = hi[i];
                        q[4 * i] |= (h & 3) << 4;
                        q[4 * i + 1] |= ((h >> 2) & 3) << 4;
                        q[4 * i + 2] |= ((h >> 4) & 3) << 4;
                        q[4 * i + 3] |= ((h >> 6) & 3) << 4;
                    }
                    31.5f32
                }
            };
            for g in 0..4 {
                let eff = sub(g);
                for i in 0..64 {
                    out[g * 64 + i] = (f32::from(q[g * 64 + i]) - half) * eff;
                }
            }
        }
        SkCode::Sf4 | SkCode::Mx8 | SkCode::GgufRaw => unreachable!("not super-block codecs"),
    }
}

/// Exact dequantization of `n` weights (a 256 multiple) from S_K
/// wire bytes (`dequant_sk_row`).
///
/// # Errors
/// [`Error::InvalidArgument`] on wrong lengths or an unknown code.
pub fn dequant_sk_row(raw: &[u8], code: SkCode, out: &mut [f32], n: u64) -> Result<()> {
    ensure!(
        n % SkCode::SUPERBLOCK as u64 == 0,
        InvalidArgument,
        "{} row length {n} is not a multiple of the 256-weight super-block",
        code.name()
    );
    let n_sb = (n / SkCode::SUPERBLOCK as u64) as usize;
    let sb = code.superblock_bytes();
    ensure!(
        raw.len() >= n_sb * sb,
        InvalidArgument,
        "{} row needs {} bytes (got {})",
        code.name(),
        n_sb * sb,
        raw.len()
    );
    ensure!(
        out.len() >= n as usize,
        InvalidArgument,
        "output buffer holds {} values for a {n}-value row",
        out.len()
    );
    let mut block = [0f32; 256];
    for s in 0..n_sb {
        dequant_sk_superblock(code, &raw[s * sb..], &mut block);
        out[s * 256..s * 256 + 256].copy_from_slice(&block);
    }
    Ok(())
}

/// SF4 (lossless NVFP4) row decode: `packed_e2m1` holds one nibble
/// per weight (low nibble first), `scales_e4m3` one E4M3FN scale per
/// 16 weights, `outer_scale` the amax/denom (`dequant_sf4_row`).
///
/// # Errors
/// [`Error::InvalidArgument`] on wrong lengths.
pub fn dequant_sf4_row(
    packed_e2m1: &[u8],
    scales_e4m3: &[u8],
    outer_scale: f32,
    out: &mut [f32],
) -> Result<()> {
    let ncols = out.len();
    ensure!(
        ncols % 16 == 0,
        InvalidArgument,
        "SF4 row length {ncols} is not a multiple of 16"
    );
    ensure!(
        packed_e2m1.len() * 2 >= ncols,
        InvalidArgument,
        "SF4 packed nibbles need {} bytes (got {})",
        ncols / 2,
        packed_e2m1.len()
    );
    ensure!(
        scales_e4m3.len() * 16 >= ncols,
        InvalidArgument,
        "SF4 scales need {} bytes (got {})",
        ncols / 16,
        scales_e4m3.len()
    );
    for b in 0..ncols / 16 {
        let sc = e4m3(scales_e4m3[b]) * outer_scale;
        for j in 0..8 {
            let byte = packed_e2m1[b * 8 + j];
            out[b * 16 + 2 * j] = KVALUES_E2M1[(byte & 0x0f) as usize] * sc;
            out[b * 16 + 2 * j + 1] = KVALUES_E2M1[(byte >> 4) as usize] * sc;
        }
    }
    Ok(())
}

/// MX8 (lossless MXFP8) row decode: E4M3FN weight bytes with one
/// UE8M0 scale per 32 (`dequant_mx8_row`).
///
/// # Errors
/// [`Error::InvalidArgument`] on wrong lengths.
pub fn dequant_mx8_row(weights_e4m3: &[u8], scales_ue8m0: &[u8], out: &mut [f32]) -> Result<()> {
    let ncols = out.len();
    ensure!(
        ncols % 32 == 0,
        InvalidArgument,
        "MX8 row length {ncols} is not a multiple of 32"
    );
    ensure!(
        weights_e4m3.len() >= ncols,
        InvalidArgument,
        "MX8 weights need {ncols} bytes (got {})",
        weights_e4m3.len()
    );
    ensure!(
        scales_ue8m0.len() * 32 >= ncols,
        InvalidArgument,
        "MX8 scales need {} bytes (got {})",
        ncols / 32,
        scales_ue8m0.len()
    );
    for b in 0..ncols / 32 {
        let sc = ue8m0(scales_ue8m0[b]);
        for j in 0..32 {
            out[b * 32 + j] = e4m3(weights_e4m3[b * 32 + j]) * sc;
        }
    }
    Ok(())
}
