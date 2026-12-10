//! Bit-exact oracle tests for the LAMQ codecs against the reference
//! NumPy implementation (`lookatmyquant`'s `runtime_cuda/qwen4/codec.py`).
//!
//! The fixture file (`lamq_oracle_fixture.txt`, committed) was produced
//! by `scripts/make_lamq_fixtures.py` with seed 20261210; every case
//! must match to the last bit — these formats are the model.

use std::collections::HashMap;

use deepinfer_qwen4::lamq::fmt as lf;
use deepinfer_qwen4::lamq::st::half_to_f32;

struct Case {
    name: String,
    fields: HashMap<String, (String, Vec<f64>)>,
}

fn parse_fixture() -> Vec<Case> {
    let text = include_str!("lamq_oracle_fixture.txt");
    let mut cases = Vec::new();
    for block in text.split("\n\n") {
        let mut lines = block.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        let Some(header) = lines.next() else { continue };
        if !header.starts_with("case ") {
            continue;
        }
        let mut fields = HashMap::new();
        for line in lines {
            let Some((key, rest)) = line.split_once(": ") else { continue };
            let mut parts = rest.splitn(2, ' ');
            let ty = parts.next().unwrap_or("");
            let values = parts.next().unwrap_or("");
            let vals: Vec<f64> = values.split_whitespace().map(|v| v.parse().unwrap_or(0.0)).collect();
            fields.insert(key.to_string(), (ty.to_string(), vals));
        }
        cases.push(Case { name: header["case ".len()..].to_string(), fields });
    }
    cases
}

fn get_f32(c: &Case, key: &str) -> Vec<f32> {
    c.fields.get(key).map(|(_, v)| v.iter().map(|&x| x as f32).collect()).unwrap_or_default()
}

fn get_usize(c: &Case, key: &str) -> usize {
    c.fields.get(key).and_then(|(_, v)| v.first().map(|&x| x as usize)).unwrap_or(0)
}

fn get_u32(c: &Case, key: &str) -> Vec<u32> {
    c.fields.get(key).map(|(_, v)| v.iter().map(|&x| x as u32).collect()).unwrap_or_default()
}

fn get_u16(c: &Case, key: &str) -> u16 {
    c.fields.get(key).and_then(|(_, v)| v.first().map(|&x| x as u16)).unwrap_or(0)
}

fn get_u8(c: &Case, key: &str) -> Vec<u8> {
    c.fields.get(key).map(|(_, v)| v.iter().map(|&x| x as u8).collect()).unwrap_or_default()
}

fn get_i64(c: &Case, key: &str) -> Vec<i64> {
    c.fields.get(key).map(|(_, v)| v.iter().map(|&x| x as i64).collect()).unwrap_or_default()
}

/// Every trellis case decodes bit-exactly.
#[test]
fn oracle_trellis_matches() {
    let cases = parse_fixture();
    let mut checked = 0;
    for c in &cases {
        let Some(fmt) = c.name.strip_prefix("trellis_") else { continue };
        let n = get_usize(c, "n_u");
        let words = get_u32(c, "words_u32");
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let scale = get_u16(c, "scale_u16");
        let lut_f = get_f32(c, "lut_f32");
        let mut lut = [0.0f32; 4096];
        for (l, v) in lut.iter_mut().zip(lut_f.iter()) {
            *l = *v;
        }
        let want = get_f32(c, "out_f32");
        let mut out = vec![0.0f32; n];
        lf::decode_trellis_row(&bytes, scale, &lut, n, fmt, &mut out)
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        for (i, (a, b)) in out.iter().zip(want.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{}[{}] got {a} want {b}", c.name, i);
        }
        checked += 1;
    }
    assert_eq!(checked, 5, "the fixture carries five trellis cases");
}

/// Every Lloyd-Max case decodes bit-exactly.
#[test]
fn oracle_lm_matches() {
    let cases = parse_fixture();
    let mut checked = 0;
    for c in &cases {
        let Some(bits_str) = c.name.strip_prefix("lm") else { continue };
        let bits: u32 = bits_str.parse().unwrap();
        let n = get_usize(c, "n_u");
        let codes = get_u8(c, "codes_u8");
        let scale = get_u16(c, "scale_u16");
        let lut = get_f32(c, "lut_f32");
        let want = get_f32(c, "out_f32");
        let mut out = vec![0.0f32; n];
        lf::decode_lm_row(&codes, scale, &lut, n, bits, &mut out)
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        for (i, (a, b)) in out.iter().zip(want.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{}[{}] got {a} want {b}", c.name, i);
        }
        checked += 1;
    }
    assert_eq!(checked, 3, "the fixture carries three lm cases");
}

/// The FWHT matches the reference exactly.
#[test]
fn oracle_fwht_matches() {
    let cases = parse_fixture();
    let c = cases.iter().find(|c| c.name == "fwht").expect("fwht case");
    let mut x = get_f32(c, "in_f32");
    let want = get_f32(c, "out_f32");
    lf::fwht(&mut x).unwrap();
    for (i, (a, b)) in x.iter().zip(want.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "fwht[{i}] got {a} want {b}");
    }
}

/// Sign unpacking matches.
#[test]
fn oracle_signs_match() {
    let cases = parse_fixture();
    let c = cases.iter().find(|c| c.name == "signs").expect("signs case");
    let packed = get_u8(c, "packed_u8");
    let want = get_f32(c, "out_f32");
    let got = lf::unpack_signs(&packed, 64);
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "signs[{i}]");
    }
}

/// The n-gram hashing matches the reference (the exact signed-int64
/// mixing, modulos and offsets our PLE relies on).
#[test]
fn oracle_ngram_matches() {
    let cases = parse_fixture();
    let c = cases.iter().find(|c| c.name == "ngram").expect("ngram case");
    let ids = get_i64(c, "in_i64");
    let prev = get_i64(c, "prev_i64");
    let mult = get_i64(c, "mult_i64");
    let vsizes = get_i64(c, "vsizes_i64");
    let offsets = get_i64(c, "offsets_i64");
    let want = get_i64(c, "out_i64");

    let eos: i64 = 248044;
    let t = ids.len();
    let mut hist: Vec<i64> = prev.clone();
    hist.extend_from_slice(&ids);
    let s = hist.len();
    // Position-in-segment (an EOS restarts the segment): shifted tokens
    // read as EOS before the segment start.
    let mut last_eos: i64 = -1;
    let mut pos_in_seg = vec![0i64; s];
    for (i, &h) in hist.iter().enumerate() {
        if h == eos {
            last_eos = i as i64;
        }
        pos_in_seg[i] = i as i64 - (last_eos + 1);
    }
    let shifted = |p: usize, j: usize| -> i64 {
        if j == 0 {
            hist[p]
        } else if p >= j && pos_in_seg[p] >= j as i64 {
            hist[p - j]
        } else {
            eos
        }
    };
    let mut got = Vec::with_capacity(t * 16);
    for t_i in 0..t {
        let p = t_i + (s - t);
        for ng in 2..=3usize {
            for h in 0..8usize {
                let mut mixed = shifted(p, 0).wrapping_mul(mult[0]);
                mixed ^= shifted(p, 1).wrapping_mul(mult[1]);
                if ng == 3 {
                    mixed ^= shifted(p, 2).wrapping_mul(mult[2]);
                }
                let col = (ng - 2) * 8 + h;
                got.push(mixed.rem_euclid(vsizes[col]) + offsets[col]);
            }
        }
    }
    assert_eq!(got.len(), want.len(), "column count");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(a, b, "ngram[{i}] got {a} want {b}");
    }
}

/// The f16 widening used by the scales matches NumPy's float16 -> f32
/// (the fixture carries the reference widening).
#[test]
fn oracle_half_widening() {
    let cases = parse_fixture();
    let c = cases.iter().find(|c| c.name.starts_with("trellis_")).expect("trellis case");
    let raw = get_u16(c, "scale_u16");
    let want = get_f32(c, "scale_f32");
    assert_eq!(want.len(), 1);
    assert_eq!(half_to_f32(raw).to_bits(), want[0].to_bits());
}
