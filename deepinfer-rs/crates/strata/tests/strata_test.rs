//! Strata integration goldens: the quant formats (block math +
//! reference dequant, hand-computed vectors), the GGUF v3 container
//! (roundtrip against a writer built here, error shapes, shard
//! naming, the family guard), the `.strata` container (4 KiB and
//! 16 KiB layouts, the expert directory, GGUF_RAW expert bodies),
//! the catalog (the **real v0.2.28 fingerprint + sources fixtures**
//! under `fixtures/`, extracted from
//! `Niko1221/Strata@v0.2.28/terminal/data/`), the folder scan, and
//! the sidecar lifecycle against the mock `strata` CLI
//! (`src/bin/mock-strata-launch.rs`).

use deepinfer_strata::artifact::{
    parse_header_frame, section, StrataFile, MAGIC, NUM_SECTIONS, PAGE_4K, SECTION_ENTRY_BYTES,
    TABLE_OFFSET_4K,
};
use deepinfer_strata::catalog::{scan_folder, FamilySources, Fingerprints};
use deepinfer_strata::gguf::{
    shard_paths, GgufFile, MetaValue, ModelFamily, GGUF_MAGIC, GGUF_VERSION,
};
use deepinfer_strata::quant::{
    bf16_to_f32, dequant_mx8_row, dequant_sf4_row, dequant_sk_row, e4m3, e8m0_half, fp16_to_f32,
    trit5, ue4m3_half, ue8m0, GgmlType, SkCode,
};
use deepinfer_strata::sidecar::{plan, status, StrataSidecar, StrataSidecarOptions};

// ===========================================================================
// quant: block math
// ===========================================================================

#[test]
fn block_math_matches_the_engine_static_asserts() {
    // (type, elements per block, bytes per block) — every
    // static_assert of strata-quant-common.h.
    let table = [
        (GgmlType::F32, 1, 4),
        (GgmlType::F16, 1, 2),
        (GgmlType::Bf16, 1, 2),
        (GgmlType::I8, 1, 1),
        (GgmlType::I16, 1, 2),
        (GgmlType::I32, 1, 4),
        (GgmlType::I64, 1, 8),
        (GgmlType::F64, 1, 8),
        (GgmlType::Q4_0, 32, 18),
        (GgmlType::Q4_1, 32, 20),
        (GgmlType::Q5_0, 32, 22),
        (GgmlType::Q5_1, 32, 24),
        (GgmlType::Q8_0, 32, 34),
        (GgmlType::Q8_1, 32, 36),
        (GgmlType::Q2K, 256, 84),
        (GgmlType::Q3K, 256, 110),
        (GgmlType::Q4K, 256, 144),
        (GgmlType::Q5K, 256, 176),
        (GgmlType::Q6K, 256, 210),
        (GgmlType::Q8K, 256, 292),
        (GgmlType::Iq2Xxs, 256, 66),
        (GgmlType::Iq2Xs, 256, 74),
        (GgmlType::Iq2S, 256, 82),
        (GgmlType::Iq3Xxs, 256, 98),
        (GgmlType::Iq1S, 256, 50),
        (GgmlType::Iq4Nl, 32, 18),
        (GgmlType::Iq3S, 256, 110),
        (GgmlType::Iq4Xs, 256, 136),
        (GgmlType::Iq1M, 256, 56),
        (GgmlType::Tq1_0, 256, 54),
        (GgmlType::Tq2_0, 256, 66),
        (GgmlType::Mxfp4, 32, 17),
        (GgmlType::Nvfp4, 64, 36),
        (GgmlType::Q1_0, 128, 18),
        (GgmlType::Q2_0, 64, 18),
    ];
    for (ty, els, bytes) in table {
        assert_eq!(ty.elements_per_block(), els, "{ty:?}");
        assert_eq!(ty.bytes_per_block(), bytes, "{ty:?}");
        assert_eq!(ty.id(), ty as u32, "{ty:?}");
        assert_eq!(GgmlType::from_id(ty.id()), Some(ty), "from_id({})", ty.id());
        assert_eq!(ty.name().parse_name(), Some(ty), "{}", ty.name());
    }
    // The ids the engine's gguf_type_name never names stay unknown.
    // The ids ggml removed (4, 5, 31..33, 36..38) and everything
    // past 42 stay unknown.
    for id in [4u32, 5, 31, 32, 33, 36, 37, 38, 43, 99] {
        assert_eq!(GgmlType::from_id(id), None, "id {id}");
    }
}

#[test]
fn q2_0_is_225_bpw_like_the_fingerprint_says() {
    // The Q2_0 fingerprint's experts_bpw: 2.25 bits/weight.
    assert_eq!(GgmlType::Q2_0.bits_per_weight(), 2.25);
    // Q1_0: (128 + 16) / 128 = 1.125.
    assert_eq!(GgmlType::Q1_0.bits_per_weight(), 1.125);
    // NVFP4: 36*8/64 = 4.5 (the format's figure).
    assert_eq!(GgmlType::Nvfp4.bits_per_weight(), 4.5);
}

#[test]
fn row_bytes_requires_block_multiples() {
    assert_eq!(GgmlType::Q8_0.row_bytes(64).unwrap(), 68);
    assert!(GgmlType::Q8_0.row_bytes(33).is_err());
    assert!(GgmlType::Q2K.row_bytes(255).is_err());
    assert_eq!(GgmlType::Q2_0.row_bytes(128).unwrap(), 36);
}

trait NameParse {
    fn parse_name(&self) -> Option<GgmlType>;
}
impl NameParse for &str {
    fn parse_name(&self) -> Option<GgmlType> {
        use std::sync::OnceLock;
        static ALL: OnceLock<Vec<GgmlType>> = OnceLock::new();
        let all = ALL.get_or_init(|| {
            use GgmlType::*;
            vec![
                F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K, Iq2Xxs,
                Iq2Xs, Iq3Xxs, Iq1S, Iq4Nl, Iq3S, Iq2S, Iq4Xs, I8, I16, I32, I64, F64, Iq1M, Bf16,
                Tq1_0, Tq2_0, Mxfp4, Nvfp4, Q1_0, Q2_0,
            ]
        });
        all.iter().copied().find(|t| t.name() == *self)
    }
}

// ===========================================================================
// quant: reference dequant, hand-computed goldens
// ===========================================================================

/// fp16 bits for a value (exact powers of two and simple fractions).
fn h16(bits: u16) -> Vec<u8> {
    vec![(bits & 0xff) as u8, (bits >> 8) as u8]
}

#[test]
fn fp16_and_bf16_decode() {
    // 1.0, 2.0, 0.5, -1.0, subnormal 2^-24.
    assert_eq!(fp16_to_f32(0x3c00), 1.0);
    assert_eq!(fp16_to_f32(0x4000), 2.0);
    assert_eq!(fp16_to_f32(0x3800), 0.5);
    assert_eq!(fp16_to_f32(0xbc00), -1.0);
    assert_eq!(fp16_to_f32(0x0001), 2f32.powi(-24));
    assert!(fp16_to_f32(0x7c01).is_nan());
    assert_eq!(fp16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(bf16_to_f32(0x3f80), 1.0);
    assert_eq!(bf16_to_f32(0xc000), -2.0);
}

#[test]
fn float8_scales_decode_like_ggml() {
    // ue4m3 (NVFP4 sub-block scales), halved as ggml does.
    assert_eq!(ue4m3_half(0), 0.0);
    assert_eq!(ue4m3_half(0x7f), 0.0); // the NaN sentinel
    assert_eq!(ue4m3_half(0x20), 0.0625); // (1+0)*2^-3 * 0.5
    assert_eq!(ue4m3_half(0x38), 0.5); // (1)*2^0 * 0.5
                                       // e8m0 (MXFP4 block scales), halved as ggml does.
    assert_eq!(e8m0_half(127), 0.5);
    assert_eq!(e8m0_half(129), 2.0);
    // The plain E4M3FN and UE8M0 of the SF4/MX8 codecs.
    assert_eq!(e4m3(0x50), 8.0);
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x03), 3.0 / 512.0); // subnormal: 3/512
    assert_eq!(e4m3(0x80), -0.0);
    assert_eq!(ue8m0(128), 2.0);
    assert_eq!(ue8m0(127), 1.0);
    assert_eq!(ue8m0(255), 0.0);
}

#[test]
fn dequant_q4_0_q4_1_q5_0_goldens() {
    // One block, d = 2.0 (fp16 0x4000).
    let mut src = h16(0x4000);
    src.extend(vec![0x21; 16]);
    let mut out = [0f32; 32];
    GgmlType::Q4_0.dequant_row(&src, &mut out, 32).unwrap();
    assert_eq!(out[0], (0x1 - 8) as f32 * 2.0); // low nibble of qs[0]
    assert_eq!(out[15], (0x1 - 8) as f32 * 2.0); // low nibble of qs[15]
    assert_eq!(out[16], (0x2 - 8) as f32 * 2.0); // high nibble of qs[0]
    assert_eq!(out[31], (0x2 - 8) as f32 * 2.0); // high nibble of qs[15]

    // Q4_1: d = 1.0, m = 4.0.
    let mut src = h16(0x3c00);
    src.extend(h16(0x4400)); // 4.0
    src.extend(vec![0x21; 16]);
    GgmlType::Q4_1.dequant_row(&src, &mut out, 32).unwrap();
    assert_eq!(out[0], 1.0 + 4.0);
    assert_eq!(out[16], 2.0 + 4.0);

    // Q5_0: d = 1.0; qh bit 0 set raises out[0] by 16.
    let mut src = h16(0x3c00);
    src.extend(vec![1u8, 0, 0, 0]); // qh: bit 0
    src.extend(vec![0x21; 16]);
    GgmlType::Q5_0.dequant_row(&src, &mut out, 32).unwrap();
    // j=0: the qh bit 0 raises out[0] by 16; out[1] reads qs[1]'s
    // low nibble (1).
    assert_eq!(out[0], (1 | 16) as f32 - 16.0);
    assert_eq!(out[1], (1 - 16) as f32);
}

#[test]
fn dequant_q8_0_golden() {
    let mut src = h16(0x3800); // 0.5
    let mut qs = vec![2u8, 254, 127, 129]; // 2, -2, 127, -127
    qs.extend(vec![0u8; 28]);
    src.extend(qs);
    let mut out = [0f32; 32];
    GgmlType::Q8_0.dequant_row(&src, &mut out, 32).unwrap();
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], -1.0);
    assert_eq!(out[2], 63.5);
    assert_eq!(out[3], -63.5);
}

#[test]
fn dequant_q2_0_prismml_ternary() {
    // Strata's Q2_0: 00=-1, 01=0, 10=+1, 11=+2, times fp16 d.
    // Byte 0xE4 = 11 10 01 00 (LSB first): j0=00, j1=01, j2=10, j3=11.
    let mut src = h16(0x4000); // d = 2.0
    src.extend(vec![0xE4; 16]);
    let mut out = [0f32; 64];
    GgmlType::Q2_0.dequant_row(&src, &mut out, 64).unwrap();
    assert_eq!(out[0], -2.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[2], 2.0);
    assert_eq!(out[3], 4.0);
    assert_eq!(out[4], -2.0); // the pattern repeats each byte
                              // Wrong lengths are refused.
    assert!(GgmlType::Q2_0.dequant_row(&src, &mut out, 63).is_err());
    assert!(GgmlType::Q2_0
        .dequant_row(&src[..17], &mut out, 64)
        .is_err());
}

#[test]
fn dequant_mxfp4_and_nvfp4_goldens() {
    // MXFP4: e = 129 → 2.0 (halved E8M0), nibbles via the 2x table.
    let mut src = vec![129u8];
    let mut qs = vec![0x10u8, 0x76]; // 0x10: [0, 1], 0x76: [6, 7]
    qs.extend(vec![0u8; 14]);
    src.extend(qs);
    let mut out = [0f32; 32];
    GgmlType::Mxfp4.dequant_row(&src, &mut out, 32).unwrap();
    // qs[0] = 0x10: out[0] = kv[0]·2, out[16] = kv[1]·2; qs[1] =
    // 0x76: out[1] = kv[6]·2, out[17] = kv[7]·2.
    assert_eq!(out[0], 0.0);
    assert_eq!(out[16], 1.0 * 2.0);
    assert_eq!(out[1], 8.0 * 2.0);
    assert_eq!(out[17], 12.0 * 2.0);

    // NVFP4: d[0] = 0x38 → 0.5 (halved UE4M3); qs nibbles low-first.
    let mut src = vec![0x38u8, 0, 0, 0];
    let mut qs = vec![0x10u8, 0x32];
    qs.extend(vec![0u8; 30]); // sub 0: [0,1],[2,3]
    src.extend(qs);
    let mut out = [0f32; 64];
    GgmlType::Nvfp4.dequant_row(&src, &mut out, 64).unwrap();
    // qs[0] = 0x10: low nibble 0 → out[0], high nibble 1 → out[8];
    // qs[1] = 0x32: low 2 → out[1], high 3 → out[9].
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 2.0 * 0.5);
    assert_eq!(out[8], 1.0 * 0.5);
    assert_eq!(out[9], 3.0 * 0.5);
}

#[test]
fn dequant_k_quants_goldens() {
    // Q2_K: one block, 16 scale bytes = {lo=4, hi=2} for group 0.
    // y[0] = d*(sc&0xF)*((q>>0)&3) - min*(sc>>4).
    let mut src = vec![0u8; 84];
    src[0] = 4 | (2 << 4); // scales[0]: sc=4, min=2
    src[1] = 4 | (2 << 4); // scales[1]: pair 0's second 16 values
    src[4] = 4 | (2 << 4); // scales[4]: pair 2 (out[64]..)
    src[16] = 1; // qs[0]: value 0's bits 0..1 = 1
    src[17] = 2; // qs[1]: value 1's bits 0..1 = 2
                 // d = 2.0 at 80, dmin = 0.5 at 82.
    src[80..82].copy_from_slice(&h16(0x4000));
    src[82..84].copy_from_slice(&h16(0x3800));
    let mut out = [0f32; 256];
    GgmlType::Q2K.dequant_row(&src, &mut out, 256).unwrap();
    assert_eq!(out[0], 2.0 * 4.0 * 1.0 - 0.5 * 2.0);
    assert_eq!(out[1], 2.0 * 4.0 * 2.0 - 0.5 * 2.0);
    // The same byte's bits 2..3 feed group pair 1 (value 0 again).
    assert_eq!(out[64], 2.0 * 4.0 * 0.0 - 0.5 * 2.0);

    // Q4_K: {d, dmin, scales[12], qs[128]} — j=0: q[0]&63, q[4]&63
    // → sc=12, m=1.
    let mut src = vec![0u8; 144];
    src[0..2].copy_from_slice(&h16(0x4000)); // d = 2.0
    src[2..4].copy_from_slice(&h16(0x3800)); // dmin = 0.5
    src[4] = 12; // scales[0] (group 0's scale)
    src[8] = 1; // scales[4] (group 0's min)
    src[5] = 12; // scales[1] (group 1's scale)
    src[9] = 1; // scales[5] (group 1's min)
    src[16] = 0x15; // qs[0]: low nibble 5, high nibble 1
    let mut out = [0f32; 256];
    GgmlType::Q4K.dequant_row(&src, &mut out, 256).unwrap();
    assert_eq!(out[0], 2.0 * 12.0 * 5.0 - 0.5 * 1.0);
    assert_eq!(out[32], 2.0 * 12.0 * 1.0 - 0.5 * 1.0);

    // Q6_K: ql/qh nibbles + i8 scales; d = 1.0.
    let mut src = vec![0u8; 210];
    src[208..210].copy_from_slice(&h16(0x3c00)); // d = 1.0
    src[0] = 0x20; // ql[0]: lo=0, hi=2
    src[128] = 0x00; // qh[0]: hi nibbles 0
    for k in 0..8 {
        src[192 + k] = 10; // scales[0..8] = 10 (the first 128 values)
    }
    let mut out = [0f32; 256];
    GgmlType::Q6K.dequant_row(&src, &mut out, 256).unwrap();
    // q1 = (ql[0]&0xF) | (qh bits) - 32 = 0 - 32; y[0] = d*sc[0]*q1.
    assert_eq!(out[0], 1.0 * 10.0 * (0.0 - 32.0));
    // q3 = (ql[0]>>4) - 32 = 2 - 32; y[64] = d*sc[is+4]*q3, is=0.
    assert_eq!(out[64], 1.0 * 10.0 * (2.0 - 32.0));
}

#[test]
fn dequant_iq4_goldens() {
    // IQ4_NL: the non-linear codebook.
    let mut src = h16(0x3c00); // d = 1.0
    src.extend(vec![0x98; 16]);
    let mut out = [0f32; 32];
    GgmlType::Iq4Nl.dequant_row(&src, &mut out, 32).unwrap();
    assert_eq!(out[0], 1.0); // kv[8]
    assert_eq!(out[16], 13.0); // kv[9]

    // IQ4_XS: the 32-groups' 6-bit scales: 4 bits from a scales_l
    // nibble, 2 bits from scales_h. ls = 32 → dl = 0; ls = 2 → -30.
    let mut src = vec![0u8; 136];
    src[0..2].copy_from_slice(&h16(0x3c00)); // d = 1.0
    src[2..4].copy_from_slice(&2u16.to_le_bytes()); // scales_h bits → ls 32
    src[4] = 0x20; // scales_l[0]: group 0 nibble 0, group 1 nibble 2
    src[8] = 0x98; // group 0's qs[0]
    src[8 + 16] = 0x98; // group 1's qs[0]
    let mut out = [0f32; 256];
    GgmlType::Iq4Xs.dequant_row(&src, &mut out, 256).unwrap();
    assert_eq!(out[0], 0.0); // group 0: ls = 0 | (2 << 4) = 32 → dl 0
    assert_eq!(out[32], -30.0 * 1.0); // group 1: ls = 2 → dl = -30
}

#[test]
fn unsupported_dequants_are_structured() {
    for ty in [
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq1M,
        GgmlType::Q8_1,
        GgmlType::Q1_0,
    ] {
        assert!(!ty.can_dequant(), "{ty:?}");
        let src = vec![0u8; ty.bytes_per_block()];
        let mut out = [0f32; 256];
        let err = ty
            .dequant_row(&src, &mut out, ty.elements_per_block() as u64)
            .unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("not implemented"), "{ty:?}: {msg}");
    }
}

// ===========================================================================
// quant: the S_K / SF4 / MX8 codecs
// ===========================================================================

/// One S_K super-block wire buffer: fp16 d, u[4] sub-scales, then
/// `payload` bytes.
fn sk_block(d: f32, u: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = h16(f32_to_fp16_bits(d));
    out.extend_from_slice(&u);
    out.extend_from_slice(payload);
    out
}

fn f32_to_fp16_bits(v: f32) -> u16 {
    // Exact for the simple test values (1.0, 2.0, 4.0).
    match v {
        1.0 => 0x3c00,
        2.0 => 0x4000,
        4.0 => 0x4200,
        _ => panic!("test helper: add bits for {v}"),
    }
}

#[test]
fn dequant_sk_s2k_and_s8k() {
    // S2_K: u = 255 → eff = d; payload byte 0xE4 → q ∈ {0,1,2,3}.
    let payload = [0xE4u8; 64];
    let block = sk_block(2.0, [255; 4], &payload);
    let mut out = [0f32; 256];
    dequant_sk_row(&block, SkCode::S2K, &mut out, 256).unwrap();
    // (q - 1.5) * d: 00 → -1.5*2, 01 → -0.5*2, 10 → +0.5*2, 11 → +1.5*2.
    assert_eq!(out[0], -3.0);
    assert_eq!(out[1], -1.0);
    assert_eq!(out[2], 1.0);
    assert_eq!(out[3], 3.0);
    // Sub-group scales: u/255.
    let block = sk_block(2.0, [255, 127, 0, 255], &payload);
    dequant_sk_row(&block, SkCode::S2K, &mut out, 256).unwrap();
    assert!((out[64] - (-3.0 * 127.0 / 255.0)).abs() < 1e-6);
    assert_eq!(out[128], 0.0); // u = 0 kills the group

    // S8_K: payload = 256 int8s.
    let payload = vec![7u8; 256];
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S8K, &mut out, 256).unwrap();
    assert_eq!(out[0], 7.0);
    assert_eq!(out[255], 7.0);

    // Lengths are enforced.
    assert!(dequant_sk_row(&block, SkCode::S8K, &mut out, 255).is_err());
    assert!(dequant_sk_row(&block[..100], SkCode::S8K, &mut out, 256).is_err());
}

#[test]
fn dequant_sk_s3k_s4k_s5k_s6k_sub_bits() {
    let mut out = [0f32; 256];
    // S4_K: nibbles + hi masks: pl[128..160] bit b sets bit 4 of q[8i+b].
    // S4_K: plain nibbles (no bit-5 mask — that is S5_K's 160 B).
    let mut payload = [0u8; 128];
    payload[0] = 0x21; // q0 = 1, q1 = 2
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S4K, &mut out, 256).unwrap();
    assert_eq!(out[0], 1.0 - 7.5);
    assert_eq!(out[1], 2.0 - 7.5);

    // S3_K: 2-bit lows + a bit-4 mask at pl[64..96].
    let mut payload = [0u8; 96];
    payload[0] = 0xE4; // q0=0, q1=1, q2=2, q3=3
    payload[64] = 0x01; // q[0] |= 4
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S3K, &mut out, 256).unwrap();
    assert_eq!(out[0], 4.0 - 3.5);
    assert_eq!(out[1], 1.0 - 3.5);

    // S6_K: nibbles + 2-bit highs at pl[128..192].
    let mut payload = [0u8; 192];
    payload[0] = 0x21;
    payload[128] = 0x01; // q[0] |= 1<<4
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S6K, &mut out, 256).unwrap();
    assert_eq!(out[0], (1.0 + 16.0) - 31.5);
    assert_eq!(out[1], 2.0 - 31.5);

    // S5_K: nibbles + bit-5 mask at pl[128..160].
    let mut payload = [0u8; 160];
    payload[0] = 0x21;
    payload[128] = 0x01; // q[0] |= 16
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S5K, &mut out, 256).unwrap();
    assert_eq!(out[0], (1.0 + 16.0) - 15.5);
}

#[test]
fn dequant_sk_s1_5_ternary_and_s1_25_lattice() {
    // S1_5: base-3 trits, 5 per byte, value = (b/3^j) % 3 - 1.
    assert_eq!(trit5(0, 0), -1);
    assert_eq!(trit5(0, 4), -1);
    assert_eq!(trit5(1, 0), 0);
    assert_eq!(trit5(3, 0), -1);
    assert_eq!(trit5(3, 1), 0);
    assert_eq!(trit5(242, 0), 1);
    let mut payload = [0u8; 52];
    payload[0] = 1; // trits (0, 0, 0, 0, 0)
    payload[1] = 242; // trits (1, 1, 1, 1, 1)
    let block = sk_block(2.0, [255; 4], &payload);
    let mut out = [0f32; 256];
    dequant_sk_row(&block, SkCode::S1_5, &mut out, 256).unwrap();
    assert_eq!(out[0], 0.0);
    assert_eq!(out[5], 2.0);
    // The 256th weight reuses trit 0 of byte 51.
    assert_eq!(out[255], -2.0);

    // S1_25: 8 groups × 5-byte little-endian 40-bit index streams,
    // index 16 = codebook [2, 0, 0, 0], fine nibbles scale.
    let mut payload = [0u8; 42];
    // Group 0's 8 indices: all 16 → [2,0,0,0] each → weights [2,0,0,0]*8.
    for j in 0..8 {
        let at = j * 5;
        let bits: u64 = if j == 0 { 16 } else { 0 };
        for k in 0..5 {
            payload[at + k] = ((bits >> (8 * k)) & 0xff) as u8;
        }
    }
    // Groups 1..7: index 0 → [-1,-1,-1,-1].
    payload[40] = 0; // fine[0] = 0.5 + 0/15
    payload[41] = 0; // fine[1..3] = 0.5
    let block = sk_block(1.0, [255; 4], &payload);
    dequant_sk_row(&block, SkCode::S1_25, &mut out, 256).unwrap();
    // Group 0, first lattice point: q = [2,0,0,0], eff = 1.0*0.5.
    assert_eq!(out[0], 2.0 * 0.5);
    assert_eq!(out[1], 0.0);
    // Group 1 (offset 64), index 0: [-1,-1,-1,-1] * 0.5.
    assert_eq!(out[64], -0.5);
}

#[test]
fn dequant_sf4_and_mx8_rows() {
    // SF4: value = e2m1(nibble) × e4m3(scale) × outer.
    let mut packed = vec![0x10u8, 0x76]; // nibbles [0,1],[6,7]
    packed.extend(vec![0u8; 6]);
    let scales = [0x50u8]; // e4m3 = 8.0
    let mut out = [0f32; 16];
    dequant_sf4_row(&packed, &scales, 2.0, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 0.5 * 8.0 * 2.0);
    assert_eq!(out[2], 4.0 * 8.0 * 2.0); // e2m1 nibble 6 = 4.0
    assert_eq!(out[3], 6.0 * 8.0 * 2.0); // e2m1 nibble 7 = 6.0

    // MX8: value = e4m3(w) × ue8m0(scale).
    let mut weights = vec![0x50u8, 0xd0]; // 8.0, -8.0
    weights.extend(vec![0u8; 30]);
    let scales = [128u8]; // ue8m0 = 2.0
    let mut out = [0f32; 32];
    dequant_mx8_row(&weights, &scales, &mut out).unwrap();
    assert_eq!(out[0], 16.0);
    assert_eq!(out[1], -16.0);
    // Length contracts.
    assert!(dequant_sf4_row(&packed, &scales, 1.0, &mut [0f32; 15]).is_err());
    assert!(dequant_mx8_row(&weights, &scales, &mut [0f32; 31]).is_err());
}

#[test]
fn sk_code_block_math() {
    assert_eq!(SkCode::from_id(2), Some(SkCode::S2K));
    assert_eq!(SkCode::from_id(7), None);
    assert_eq!(SkCode::S2K.superblock_bytes(), 70);
    assert_eq!(SkCode::S8K.superblock_bytes(), 262);
    assert_eq!(SkCode::Sf4.name(), "SF4");
    assert_eq!(SkCode::S2K.row_bytes(512).unwrap(), 140);
    assert_eq!(SkCode::Sf4.row_bytes(16).unwrap(), 16 / 2 + 1);
    assert_eq!(SkCode::Mx8.row_bytes(32).unwrap(), 32 + 1);
    assert!(SkCode::GgufRaw.row_bytes(256).is_err());
}

// ===========================================================================
// gguf: container roundtrip, errors, shards, families
// ===========================================================================

/// One tensor in the test writer's directory: (name, n_dims, dims,
/// type id, data).
type WrittenTensor = (String, u32, Vec<u64>, u32, Vec<u8>);

/// A GGUF v3 writer (test-side): the reader's mirror.
struct GgufWriter {
    kv: Vec<(String, MetaValue)>,
    tensors: Vec<WrittenTensor>,
    alignment: u64,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    fn new() -> Self {
        GgufWriter {
            kv: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        // 1. The tensor offsets: every tensor's data is aligned
        // inside the data section (relative to its start).
        let mut offsets = Vec::new();
        let mut cur = 0u64;
        for (_, _, _, _, data) in &self.tensors {
            let aligned = cur.div_ceil(self.alignment) * self.alignment;
            offsets.push(aligned);
            cur = aligned + data.len() as u64;
        }
        // 2. Header + metadata + directory. The v3 header carries
        // the tensor count first, then the metadata count.
        let mut out = Vec::new();
        put_u32(&mut out, GGUF_MAGIC);
        put_u32(&mut out, GGUF_VERSION);
        put_u64(&mut out, self.tensors.len() as u64);
        put_u64(&mut out, self.kv.len() as u64);
        for (k, v) in &self.kv {
            put_str(&mut out, k);
            put_value(&mut out, v);
        }
        for (i, (name, n_dims, dims, ty, _)) in self.tensors.iter().enumerate() {
            put_str(&mut out, name);
            put_u32(&mut out, *n_dims);
            for d in &dims[..*n_dims as usize] {
                put_u64(&mut out, *d);
            }
            put_u32(&mut out, *ty);
            put_u64(&mut out, offsets[i]);
        }
        // 3. The data section (aligned start).
        while out.len() % self.alignment as usize != 0 {
            out.push(0);
        }
        let data_start = out.len() as u64;
        for (i, (_, _, _, _, data)) in self.tensors.iter().enumerate() {
            while (out.len() as u64) < data_start + offsets[i] {
                out.push(0);
            }
            out.extend_from_slice(data);
        }
        out
    }
}

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

fn put_value(b: &mut Vec<u8>, v: &MetaValue) {
    if let MetaValue::Arr(items) = v {
        // Arrays carry one element type up front; the elements are
        // bare payloads.
        let elem = elem_type(&items[0]);
        put_u32(b, 9);
        put_u32(b, elem);
        put_u64(b, items.len() as u64);
        for it in items {
            put_elem(b, it, elem);
        }
        return;
    }
    let ty = elem_type(v);
    put_u32(b, ty);
    put_elem(b, v, ty);
}

/// One bare payload (no type tag).
fn put_elem(b: &mut Vec<u8>, v: &MetaValue, ty: u32) {
    match (ty, v) {
        (0, MetaValue::U8(x)) => b.push(*x),
        (1, MetaValue::I8(x)) => b.push(*x as u8),
        (2, MetaValue::U16(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (3, MetaValue::I16(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (4, MetaValue::U32(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (5, MetaValue::I32(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (6, MetaValue::F32(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (7, MetaValue::Bool(x)) => b.push(u8::from(*x)),
        (8, MetaValue::Str(s)) => put_str(b, s),
        (10, MetaValue::U64(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (11, MetaValue::I64(x)) => b.extend_from_slice(&x.to_le_bytes()),
        (12, MetaValue::F64(x)) => b.extend_from_slice(&x.to_le_bytes()),
        _ => unreachable!("elem type mismatch"),
    }
}

fn elem_type(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::Str(_) => 8,
        MetaValue::Arr(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "deepinfer-strata-test-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn gguf_roundtrip_all_value_types_and_tensors() {
    let dir = tmp_dir("gguf-roundtrip");
    let mut w = GgufWriter::new();
    w.kv.push((
        "general.architecture".into(),
        MetaValue::Str("qwen4exp".into()),
    ));
    w.kv.push(("general.alignment".into(), MetaValue::U64(32)));
    w.kv.push(("qwen4exp.block_count".into(), MetaValue::U32(28)));
    w.kv.push(("some.flag".into(), MetaValue::Bool(true)));
    w.kv.push(("some.i8".into(), MetaValue::I8(-3)));
    w.kv.push(("some.i16".into(), MetaValue::I16(-300)));
    w.kv.push(("some.i32".into(), MetaValue::I32(-70000)));
    w.kv.push(("some.f32".into(), MetaValue::F32(0.25)));
    w.kv.push(("some.f64".into(), MetaValue::F64(-1.5)));
    w.kv.push(("some.i64".into(), MetaValue::I64(-5)));
    w.kv.push(("some.u16".into(), MetaValue::U16(300)));
    w.kv.push((
        "tokenizer.ggml.tokens".into(),
        MetaValue::Arr(vec![MetaValue::Str("a".into()), MetaValue::Str("b".into())]),
    ));
    w.kv.push((
        "some.ids".into(),
        MetaValue::Arr(vec![
            MetaValue::U64(1),
            MetaValue::U64(2),
            MetaValue::U64(3),
        ]),
    ));
    // One F32 tensor [4], one Q2_0 tensor [64, 2]: 64 elements per
    // block, 2 rows.
    let q2_0_block = {
        let mut b = h16(0x4000); // d = 2.0
        b.extend(vec![0xE4; 16]);
        b
    };
    let f32_data: Vec<u8> = [0f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    w.tensors
        .push(("values".into(), 1, vec![4], 0, f32_data.clone()));
    assert_eq!(f32_data.len(), 8);
    w.tensors.push((
        "blk.0.experts.w".into(),
        2,
        vec![64, 2],
        42,
        [q2_0_block.clone(), q2_0_block.clone()].concat(),
    ));
    let path = dir.join("model.gguf");
    std::fs::write(&path, w.bytes()).unwrap();

    let g = GgufFile::open(&path).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.alignment, 32);
    assert_eq!(g.arch(), Some("qwen4exp"));
    assert_eq!(g.family(), ModelFamily::Qwen4Exp);
    assert_eq!(g.kv.len(), 13);
    assert_eq!(g.get("qwen4exp.block_count").unwrap().as_u64(), Some(28));
    assert_eq!(g.get("some.flag"), Some(&MetaValue::Bool(true)));
    assert_eq!(g.get("some.i8"), Some(&MetaValue::I8(-3)));
    assert_eq!(g.tensors.len(), 2);
    let t = &g.tensors[1];
    assert_eq!(t.name, "blk.0.experts.w");
    assert_eq!(t.ty, GgmlType::Q2_0);
    assert_eq!(t.nbytes().unwrap(), 36); // 2 rows × 18 B
                                         // Read the tensor back and dequantize through the same codec.
    let raw = g.read_tensor("blk.0.experts.w", 1024).unwrap();
    assert_eq!(raw.len(), 36);
    let mut out = [0f32; 128];
    GgmlType::Q2_0.dequant_row(&raw, &mut out, 128).unwrap();
    assert_eq!(out[0], -2.0);
    assert_eq!(out[64], -2.0);
    assert_eq!(out[66], 2.0);
}

#[test]
fn gguf_error_shapes() {
    let dir = tmp_dir("gguf-errors");
    let mut w = GgufWriter::new();
    w.kv.push((
        "general.architecture".into(),
        MetaValue::Str("qwen4exp".into()),
    ));
    let good = w.bytes();

    // Bad magic.
    let mut bad = good.clone();
    bad[0] = b'X';
    let p = dir.join("bad-magic.gguf");
    std::fs::write(&p, &bad).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("not a GGUF file"), "{err}");

    // Wrong version.
    let mut bad = good.clone();
    bad[4..8].copy_from_slice(&2u32.to_le_bytes());
    let p = dir.join("bad-version.gguf");
    std::fs::write(&p, &bad).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("this reader handles v3"), "{err}");

    // Truncated into the data-section padding of a metadata-only
    // file (no tensors): opens — the split shard rule; only a file
    // with tensors would fail the span check.
    let p = dir.join("truncated.gguf");
    std::fs::write(&p, &good[..good.len() - 3]).unwrap();
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.tensors.len(), 0);
    assert_eq!(g.data_start, g.file_len);

    // Absurd tensor / kv counts (the v3 header carries the tensor
    // count first, then the metadata count).
    let mut bad = good.clone();
    bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    let p = dir.join("absurd-tensors.gguf");
    std::fs::write(&p, &bad).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("tensors"), "{err}");
    let mut bad = good.clone();
    bad[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    let p = dir.join("absurd-kv.gguf");
    std::fs::write(&p, &bad).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("metadata pairs"), "{err}");

    // Unknown tensor type id.
    let mut w = GgufWriter::new();
    w.tensors.push(("t".into(), 1, vec![4], 99, vec![0; 16]));
    let p = dir.join("bad-type.gguf");
    std::fs::write(&p, w.bytes()).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("unknown type id 99"), "{err}");

    // Tensor past EOF (the writer would pad; hand-extend a bad one).
    let mut w = GgufWriter::new();
    w.tensors.push(("t".into(), 1, vec![64], 42, vec![0u8; 18]));
    let mut bytes = w.bytes();
    // Truncate the data section: the last tensor then ends past EOF.
    let cut = bytes.len() - 6;
    bytes.truncate(cut);
    let p = dir.join("past-eof.gguf");
    std::fs::write(&p, &bytes).unwrap();
    let err = GgufFile::open(&p).unwrap_err();
    assert!(format!("{err}").contains("past the end"), "{err}");
}

#[test]
fn gguf_shard_names_and_missing_shards_error() {
    let dir = tmp_dir("shards");
    for i in 1..=3 {
        let name = format!("model-{i:05}-of-00003.gguf");
        std::fs::write(dir.join(&name), b"x").unwrap();
    }
    let shards = shard_paths(&dir.join("model-00002-of-00003.gguf")).unwrap();
    assert_eq!(shards.len(), 3);
    assert!(shards[0].ends_with("model-00001-of-00003.gguf"));

    // A missing shard is an error that names it.
    std::fs::remove_file(dir.join("model-00002-of-00003.gguf")).unwrap();
    let err = shard_paths(&dir.join("model-00001-of-00003.gguf")).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("missing model shard"), "{msg}");
    assert!(msg.contains("00002"), "{msg}");

    // Not a shard name: itself.
    let one = dir.join("plain.gguf");
    assert_eq!(shard_paths(&one).unwrap(), vec![one]);
    // Split keys read back from a split-style metadata file.
    let mut w = GgufWriter::new();
    w.kv.push(("split.no".into(), MetaValue::U64(2)));
    w.kv.push(("split.count".into(), MetaValue::U64(2)));
    w.kv.push(("split.tensors.count".into(), MetaValue::U64(1)));
    let p = dir.join("model-00001-of-00002.gguf");
    std::fs::write(&p, w.bytes()).unwrap();
    let g = GgufFile::open(&p).unwrap();
    let split = g.split().unwrap();
    assert_eq!((split.no, split.count, split.tensors), (2, 2, 1));
}

#[test]
fn model_families_map_and_refuse() {
    assert_eq!(ModelFamily::from_arch("qwen4exp"), ModelFamily::Qwen4Exp);
    assert_eq!(ModelFamily::from_arch("qwen35moe"), ModelFamily::Qwen35Moe);
    assert_eq!(ModelFamily::from_arch("hy_v4_flash"), ModelFamily::Hy4Flash);
    assert_eq!(
        ModelFamily::from_arch("inkling2_loop_text"),
        ModelFamily::Inkling2Loop
    );
    assert_eq!(
        ModelFamily::from_arch("bailing_moe_v3"),
        ModelFamily::Ling32Air
    );
    assert_eq!(ModelFamily::from_arch("weird"), ModelFamily::Unknown);
    assert_eq!(ModelFamily::Qwen4Exp.title(), "Qwen3.8-Flash-Next");
    assert!(ModelFamily::Qwen4Exp.runs());
    assert!(ModelFamily::Qwen4Exp.not_supported().is_none());
    let refusal = ModelFamily::Hy4Flash.not_supported().unwrap();
    assert!(refusal.contains("-DSTRATA_BUILD_HY4_FLASH=ON"), "{refusal}");
    assert!(refusal.contains("Tencent Hy4-Flash"));
    assert!(!ModelFamily::Ling32Air.runs());
}

// ===========================================================================
// artifact: the .strata container
// ===========================================================================

/// A .strata writer (test-side): the reader's mirror.
struct StrataWriter {
    layout_16k: bool,
    profile: u16,
    sections: Vec<Option<Vec<u8>>>, // id → bytes
    section3_flags: u32,
}

impl StrataWriter {
    fn new() -> Self {
        StrataWriter {
            layout_16k: false,
            profile: 0,
            sections: vec![None; NUM_SECTIONS],
            section3_flags: 0,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let page = if self.layout_16k { 16384 } else { PAGE_4K };
        let table_at = if self.layout_16k {
            0x20
        } else {
            TABLE_OFFSET_4K
        };
        let mut frame = vec![0u8; PAGE_4K as usize];
        frame[..8].copy_from_slice(&MAGIC);
        frame[8..12].copy_from_slice(&1u32.to_le_bytes()); // flags: v1.1
        frame[12..14].copy_from_slice(&self.profile.to_le_bytes());
        frame[14..16].copy_from_slice(&(NUM_SECTIONS as u16).to_le_bytes());
        if self.layout_16k {
            frame[0x10..0x12].copy_from_slice(&7u16.to_le_bytes()); // tile id
        }
        // Place sections at page boundaries after the frame.
        let mut out = vec![0u8; PAGE_4K as usize];
        let mut cursor = page.max(PAGE_4K);
        let mut placed: Vec<(u64, u64, u32)> = Vec::new(); // offset, len, id
        for (id, bytes) in self.sections.iter().enumerate() {
            let Some(bytes) = bytes else { continue };
            while cursor < PAGE_4K {
                cursor += page;
            }
            let pad = cursor % page;
            if pad != 0 {
                cursor += page - pad;
            }
            placed.push((cursor, bytes.len() as u64, id as u32));
            while out.len() < cursor as usize {
                out.push(0);
            }
            out.extend_from_slice(bytes);
            cursor += bytes.len() as u64;
        }
        // All six entries, empty ones too: the evidence probe
        // requires every section_id to equal its index, empty
        // sections included.
        for id in 0..NUM_SECTIONS {
            let at = table_at as usize + id * SECTION_ENTRY_BYTES as usize;
            let Some((offset, len)) = placed
                .iter()
                .find(|(_, _, pid)| *pid == id as u32)
                .map(|(o, l, _)| (*o, *l))
            else {
                frame[at + 48..at + 52].copy_from_slice(&(id as u32).to_le_bytes());
                continue;
            };
            frame[at..at + 8].copy_from_slice(&offset.to_le_bytes());
            frame[at + 8..at + 16].copy_from_slice(&len.to_le_bytes());
            // sha256 pattern (not a real hash; the reader records it).
            for k in 0..32 {
                frame[at + 16 + k] = 0x11 * (id as u8 + 1) + k as u8;
            }
            frame[at + 48..at + 52].copy_from_slice(&(id as u32).to_le_bytes());
            let flags = if id == 3 { self.section3_flags } else { 0 };
            frame[at + 52..at + 56].copy_from_slice(&flags.to_le_bytes());
        }
        // Engram sha after the table.
        let sha_at = table_at as usize + NUM_SECTIONS * SECTION_ENTRY_BYTES as usize;
        for k in 0..32 {
            frame[sha_at + k] = 0xAA;
        }
        // Splice the frame (the sections were placed after it).
        out[..PAGE_4K as usize].copy_from_slice(&frame);
        out
    }
}

fn expert_row(id: u16, gu: u8, dn: u8, body_offset: u64, body_bytes: u32) -> [u8; 32] {
    let mut e = [0u8; 32];
    e[0..2].copy_from_slice(&id.to_le_bytes());
    e[2] = gu;
    e[3] = dn;
    e[6..8].copy_from_slice(&0u16.to_le_bytes()); // flags
    e[8..16].copy_from_slice(&body_offset.to_le_bytes());
    e[16..20].copy_from_slice(&body_bytes.to_le_bytes());
    e
}

#[test]
fn strata_container_4k_layout_roundtrip() {
    let dir = tmp_dir("strata-4k");
    let mut w = StrataWriter::new();
    w.sections[0] = Some(vec![0x28, 0xb5, 0x2f, 0xfd, 1, 2, 3]); // zstd-looking manifest
                                                                 // Section 3: two experts.
    let dir3 = [
        expert_row(0, 2, 4, 0, 74),     // S2_K gate/up, S4_K down
        expert_row(1, 8, 15, 128, 262), // S8_K / SF4
    ]
    .concat();
    w.sections[3] = Some(dir3);
    // Section 4: bodies (offsets relative to Section 4 start).
    let mut bodies = vec![0u8; 128 + 262];
    for b in bodies.iter_mut().take(74) {
        *b = 1;
    }
    w.sections[4] = Some(bodies);
    let path = dir.join("model.strata");
    std::fs::write(&path, w.bytes()).unwrap();

    let f = StrataFile::open(&path).unwrap();
    let h = f.header();
    assert_eq!(h.format_minor(), 1);
    assert!(!h.is_vision_shard());
    assert_eq!(h.section(section::MANIFEST).byte_length, 7);
    assert!(f.manifest_is_zstd());
    assert_eq!(h.section(section::EXPERTS).byte_length, 64);
    assert!(!h.has_vram_order());
    assert_eq!(f.experts().len(), 2);
    assert_eq!(f.vram_load_order().len(), 0);
    let e0 = f.experts()[0];
    assert_eq!((e0.expert_id, e0.gu_code_id, e0.dn_code_id), (0, 2, 4));
    assert_eq!((e0.body_offset, e0.body_bytes), (0, 74));
    let e1 = f.experts()[1];
    assert_eq!(e1.gu_code_id, 8);
    assert_eq!(SkCode::from_id(e1.dn_code_id), Some(SkCode::Sf4));
    // Body read is bounded by the directory row.
    let body = f.read_expert_body(0, 4096).unwrap();
    assert_eq!(body.len(), 74);
    assert!(f.read_expert_body(5, 4096).is_err());
}

#[test]
fn strata_container_vram_order_and_16k_layout() {
    let dir = tmp_dir("strata-16k");
    // vram order: Section 3 flags bit 0, entries + u16 table.
    let mut w = StrataWriter::new();
    w.profile = 3; // VisionShard
    w.section3_flags = 1;
    let mut dir3 = expert_row(0, 2, 2, 0, 70).to_vec();
    dir3.extend_from_slice(&expert_row(1, 2, 2, 70, 70));
    dir3.extend_from_slice(&1u16.to_le_bytes());
    dir3.extend_from_slice(&0u16.to_le_bytes());
    w.sections[3] = Some(dir3);
    w.sections[4] = Some(vec![7u8; 140]);
    let path = dir.join("v.strata");
    std::fs::write(&path, w.bytes()).unwrap();
    let f = StrataFile::open(&path).unwrap();
    assert!(f.header().is_vision_shard());
    assert!(f.header().has_vram_order());
    assert_eq!(f.experts().len(), 2);
    assert_eq!(f.vram_load_order(), &[1, 0]);

    // The 16 KiB layout: table at 0x20, sections 16 KiB aligned.
    let mut w = StrataWriter::new();
    w.layout_16k = true;
    w.sections[3] = Some(expert_row(0, 6, 6, 0, 64).to_vec());
    w.sections[4] = Some(vec![9u8; 64]);
    let path = dir.join("w.strata");
    std::fs::write(&path, w.bytes()).unwrap();
    let f = StrataFile::open(&path).unwrap();
    assert_eq!(
        f.header().layout,
        deepinfer_strata::artifact::StrataLayout::Page16K
    );
    assert_eq!(f.header().tile_layout_id, 7);
    assert_eq!(f.experts().len(), 1);
}

#[test]
fn strata_header_error_shapes() {
    let mut w = StrataWriter::new();
    w.sections[3] = Some(expert_row(0, 2, 2, 0, 64).to_vec());
    let good = w.bytes();

    // Bad magic.
    let mut bad = good.clone();
    bad[0] = b'X';
    let err = parse_header_frame(&bad, bad.len() as u64).unwrap_err();
    assert!(format!("{err}").contains("magic"), "{err}");

    // Short frame.
    let err = parse_header_frame(&good[..100], good.len() as u64).unwrap_err();
    assert!(format!("{err}").contains("short"), "{err}");

    // Wrong num_sections.
    let mut bad = good.clone();
    bad[14..16].copy_from_slice(&5u16.to_le_bytes());
    let err = parse_header_frame(&bad, bad.len() as u64).unwrap_err();
    assert!(format!("{err}").contains("num_sections"), "{err}");

    // Unknown profile.
    let mut bad = good.clone();
    bad[12..14].copy_from_slice(&9u16.to_le_bytes());
    let err = parse_header_frame(&bad, bad.len() as u64).unwrap_err();
    assert!(format!("{err}").contains("profile"), "{err}");

    // No sections at all → neither layout.
    let mut empty = good.clone();
    for i in 0..6 {
        let at = TABLE_OFFSET_4K as usize + i * SECTION_ENTRY_BYTES as usize;
        empty[at + 8..at + 16].copy_from_slice(&0u64.to_le_bytes());
    }
    let err = parse_header_frame(&empty, empty.len() as u64).unwrap_err();
    assert!(format!("{err}").contains("neither"), "{err}");

    // A truncated file (section ends past EOF): the header frame
    // still parses under the old-4K fallback (a torn file opens and
    // fails later where it is short) — the read of the section is
    // what refuses it.
    let h = parse_header_frame(&good, 4096).unwrap();
    assert_eq!(h.layout, deepinfer_strata::artifact::StrataLayout::Page4K);
    let dir = tmp_dir("strata-truncated");
    let mut bytes = good.clone();
    bytes.truncate(PAGE_4K as usize + 8);
    let path = dir.join("torn.strata");
    std::fs::write(&path, &bytes).unwrap();
    let err = StrataFile::open(&path).unwrap_err();
    assert!(format!("{err}").contains("past the end"), "{err}");

    // Overlapping sections alone keep the old-4K fallback (a torn
    // old file opens and fails later where it is short — the
    // reference rule). Break alignment too and neither layout holds.
    let mut overlap = good.clone();
    let at3 = TABLE_OFFSET_4K as usize + 3 * SECTION_ENTRY_BYTES as usize;
    let at4 = TABLE_OFFSET_4K as usize + 4 * SECTION_ENTRY_BYTES as usize;
    overlap.copy_within(at3..at3 + 16, at4);
    overlap[at4 + 48..at4 + 52].copy_from_slice(&4u32.to_le_bytes());
    assert!(parse_header_frame(&overlap, overlap.len() as u64).is_ok());
    overlap[at3] = 0x01; // Section 3 at 4097: not 4 KiB aligned
    let err = parse_header_frame(&overlap, overlap.len() as u64).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("neither"), "{msg}");
    assert!(msg.contains("not 4 KiB aligned"), "{msg}");
}

#[test]
fn gguf_expert_header_parses() {
    use deepinfer_strata::quant::GgufExpertHeader;
    let mut b = vec![0u8; 32];
    b[0..4].copy_from_slice(&GgufExpertHeader::MAGIC.to_le_bytes());
    b[4..8].copy_from_slice(&8u32.to_le_bytes()); // gu = Q8_0
    b[8..12].copy_from_slice(&12u32.to_le_bytes()); // dn = Q4_K
    b[12..16].copy_from_slice(&1u32.to_le_bytes()); // interleaved
    b[16..20].copy_from_slice(&1.0f32.to_le_bytes());
    let h = GgufExpertHeader::parse(&b).unwrap();
    assert_eq!(h.gu_type, GgmlType::Q8_0);
    assert_eq!(h.dn_type, GgmlType::Q4K);
    assert_eq!(h.flags, 1);
    assert_eq!(h.gate_scale, 1.0);
    assert!(GgufExpertHeader::parse(&b[..16]).is_err());
    let mut bad = b.clone();
    bad[0] = 9;
    assert!(GgufExpertHeader::parse(&bad).is_err());
}

// ===========================================================================
// catalog: the real v0.2.28 fixtures
// ===========================================================================

fn fixture(name: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read_to_string(&p).unwrap()
}

#[test]
fn fingerprints_parse_the_real_catalog() {
    let fps = Fingerprints::parse(&fixture("gguf_fingerprints.json")).unwrap();
    let keys = fps.keys();
    assert_eq!(keys.len(), 23);
    // The Qwen3.8-Flash-Next ISTA-DASLab Q2_0 pack.
    let q2 = fps.get("qwen/Q2_0").unwrap();
    assert_eq!(q2.arch, "qwen4exp");
    assert_eq!(q2.tensors, 1224);
    assert_eq!(q2.bytes, 66_412_853_760);
    assert_eq!(q2.files.len(), 2);
    assert!(q2.files[0].contains("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"));
    assert_eq!(q2.repo, "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF");
    assert_eq!(q2.expert_bytes.get("Q2_0"), Some(&33_973_862_400));
    assert_eq!(q2.experts_bpw, Some(2.25));
    assert_eq!(q2.bpw, Some(3.003));
    // The Swift fine-tune is its own entry.
    assert!(fps.get("swift/Q2_0").is_some());
    // Malformed entries are refused.
    assert!(Fingerprints::parse("{\"a/b\": 3}").is_err());
    assert!(Fingerprints::parse("[]").is_err());
}

#[test]
fn sources_parse_the_release_switch() {
    let q4 = FamilySources::parse(&fixture("qwen4-sources.json")).unwrap();
    assert!(q4.released);
    assert_eq!(q4.sources.len(), 1);
    assert_eq!(q4.sources[0].kind, "http");
    assert!(q4.sources[0]
        .base
        .starts_with("https://huggingface.co/strata-engine/"));

    let ling = FamilySources::parse(&fixture("ling32-sources.json")).unwrap();
    assert!(ling.released);
    assert_eq!(ling.sources[0].kind, "http-parts");

    // The hy4 sources file carries no release switch: not published
    // through the sources lane (its builds are the .strata packs).
    let hy4 = FamilySources::parse(&fixture("hy4-sources.json")).unwrap();
    assert!(!hy4.released);
    assert_eq!(hy4.sources.len(), 1);
}

#[test]
fn scan_identifies_builds_missing_files_and_custom() {
    let fps = Fingerprints::parse(&fixture("gguf_fingerprints.json")).unwrap();
    let q2 = fps.get("qwen/Q2_0").unwrap();

    // Both shards present with the published total: the build, size
    // verified.
    let files = vec![
        ("IQ2_XS/other-file.gguf".to_string(), 1),
        (q2.files[0].clone(), q2.bytes / 2),
        (q2.files[1].clone(), q2.bytes - q2.bytes / 2),
    ];
    let scan = scan_folder(&files, &fps);
    let build = scan
        .builds
        .iter()
        .find(|b| b.key == "qwen/Q2_0")
        .expect("the build is identified");
    assert!(build.can_start);
    assert!(build.files.iter().all(|f| f.verified == "size"));
    assert!(build.missing.is_empty());
    // The stray file is not claimed.
    assert!(scan.other.iter().any(|f| f.name.contains("other-file")));

    // One shard missing: named, cannot start.
    let files = vec![(q2.files[0].clone(), q2.bytes / 2)];
    let scan = scan_folder(&files, &fps);
    let build = scan.builds.iter().find(|b| b.key == "qwen/Q2_0").unwrap();
    assert!(!build.can_start);
    assert_eq!(build.missing.len(), 1);
    assert_eq!(build.missing[0].name, q2.files[1]);
    assert_eq!(build.missing[0].verified, "missing");

    // Basenames match too (files dropped into one folder).
    let base0 = q2.files[0].rsplit('/').next().unwrap().to_string();
    let base1 = q2.files[1].rsplit('/').next().unwrap().to_string();
    let files = vec![(base0, q2.bytes / 2), (base1, q2.bytes / 2)];
    let scan = scan_folder(&files, &fps);
    let build = scan.builds.iter().find(|b| b.key == "qwen/Q2_0").unwrap();
    assert!(build.can_start);

    // An own build: a .gguf no fingerprint claims is custom, never a
    // failure.
    let files = vec![("my-own-quant.gguf".to_string(), 12345)];
    let scan = scan_folder(&files, &fps);
    let custom = scan
        .builds
        .iter()
        .find(|b| b.custom)
        .expect("own files are their own build");
    assert!(custom.can_start);
    assert_eq!(custom.files[0].name, "my-own-quant.gguf");

    // An empty folder: nothing.
    let scan = scan_folder(&[], &fps);
    assert!(scan.builds.is_empty());
}

// ===========================================================================
// sidecar: the lifecycle against the mock CLI
// ===========================================================================

fn mock_binary() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_mock-strata-launch"))
}

fn options() -> StrataSidecarOptions {
    StrataSidecarOptions::new(mock_binary(), "qwen")
}

#[test]
fn plan_dry_run_parses() {
    let mut opts = options();
    opts.model = Some("q2_0".to_string());
    let p = plan(&opts).unwrap();
    assert_eq!(p.model_title(), Some("mock qwen q2_0"));
    assert_eq!(p.warnings, vec!["this is the mock plan".to_string()]);
    assert!(p.get("download").is_some());

    // The failure shape: ok:false + code + message.
    let mut opts = options();
    opts.family = "fail".to_string();
    let err = plan(&opts).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("no family 'fail'"), "{msg}");
}

#[test]
fn launch_reply_shapes() {
    use deepinfer_strata::sidecar::LaunchReply;
    let ok = LaunchReply::parse(
        r#"{"schema_version":1,"ok":true,"name":"n","profile":"tiered","urls":["http://127.0.0.1:8080","http://lan:8080"],"reused":false,"api_key":"set","tuned":"not tuned"}"#,
    )
    .unwrap();
    assert!(ok.ok);
    assert_eq!(ok.base_url(), Some("http://127.0.0.1:8080"));
    assert_eq!(ok.api_key.as_deref(), Some("set"));
    let err = LaunchReply::parse(
        r#"{"schema_version":1,"ok":false,"error":{"code":2,"message":"nope"}}"#,
    )
    .unwrap();
    assert!(!err.ok);
    assert_eq!(err.error, Some((2, "nope".to_string())));
    let not_serving = LaunchReply::parse(
        r#"{"schema_version":1,"ok":true,"serving":false,"name":"n","profile":"p","engine_problem":"oom","message":"m"}"#,
    )
    .unwrap();
    assert_eq!(not_serving.engine_problem.as_deref(), Some("oom"));
    assert!(LaunchReply::parse("nope").is_err());
}

#[test]
fn sidecar_lifecycle_plan_serve_chat_stream_status_stop() {
    // One test owns the mock's state file (env is process-global).
    let state = tmp_dir("sidecar-lifecycle").join("mock-state");
    std::env::set_var("MOCK_STRATA_STATE", &state);

    let binary = mock_binary();
    let mut opts = options();
    opts.model = Some("q2_0".to_string());
    opts.ready_timeout = std::time::Duration::from_secs(30);

    let mut serve = StrataSidecar::spawn(&opts).unwrap();
    serve.health().unwrap();
    assert!(!serve.has_child_exited());
    assert_eq!(serve.model(), "q2_0");
    assert_eq!(
        serve.base_url(),
        format!("http://127.0.0.1:{}", serve.port())
    );

    // Chat (verbatim OpenAI-shaped passthrough).
    let body = r#"{"model":"qwen-q2_0","messages":[{"role":"user","content":"hi"}]}"#;
    let answer = serve.chat(body).unwrap();
    assert!(
        answer.contains("mock strata completion from qwen-q2_0"),
        "{answer}"
    );
    assert!(answer.contains("\"chat.completion\""));

    // Streaming: 3 chunks + [DONE].
    let stream_body =
        r#"{"model":"qwen-q2_0","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let mut payloads = Vec::new();
    serve
        .chat_stream(stream_body, &mut |p| payloads.push(p.to_string()))
        .unwrap();
    assert_eq!(payloads.len(), 4);
    assert!(payloads[0].contains("chunk 0"));
    assert_eq!(payloads[3], "[DONE]");

    // Status sees the running launch; stop ends it.
    let rows = status(&binary, &[]).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].to_json_string().contains("mock-qwen"));
    serve.stop(&binary, &[]).unwrap();
    assert_eq!(status(&binary, &[]).unwrap().len(), 0);

    // The error shape: family fail.
    let mut bad = StrataSidecarOptions::new(mock_binary(), "fail");
    bad.ready_timeout = std::time::Duration::from_secs(30);
    let err = StrataSidecar::spawn(&bad).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("code 2") && msg.contains("no family 'fail'"),
        "{msg}"
    );
}

#[test]
fn sidecar_api_key_env_contract() {
    // --api-key-env requires the env var; the mock enforces it.
    let mut opts = options();
    opts.model = Some("q2_0".to_string());
    opts.api_key = Some("sekrit".to_string());
    opts.ready_timeout = std::time::Duration::from_secs(30);
    let serve = StrataSidecar::spawn(&opts).unwrap();
    // The key rides in DEEPINFER_STRATA_KEY (Bearer auth against the
    // server; the mock does not enforce it, the contract is pinned).
    assert_eq!(
        deepinfer_strata::sidecar::API_KEY_ENV,
        "DEEPINFER_STRATA_KEY"
    );
    let (status, _) = serve.health().unwrap();
    assert_eq!(status, 200);
}
