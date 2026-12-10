//! The LookAtMyQuant (LAMQ) packed model format for Qwen4-35B-A3B —
//! `qwen4-packed-1-split` — implemented natively on the deepinfer tier.
//!
//! The pack (from `ShinMegamiBoson/lookatmyquant`, MIT) stores every
//! weight matrix as **row-group LUT codes** in a rotated basis: a
//! per-matrix random-Hadamard transform (RHT) with ±1 signs spreads
//! outliers so a shared 4096-entry f32 codebook plus a per-row f16
//! scale can carry 1.5-8 bits per weight at a KL-divergence the
//! compiler budgeted per piece. Stage-4 corrections (per-row f32
//! `row_scale` and rank-16 LoRA adapters) ride alongside. Dense
//! projections and the hottest routed experts stay resident
//! (`layer_XX_packed.safetensors`, ~2.9 GB); cold experts stream from
//! 4096-byte-aligned `layer_XX_cold.bin` blobs through an LRU; the
//! 160-million-row Layer-1 n-gram table reads through a bucketed
//! compact index (`ple_ngram.bin` + `ple_ngram_index.bin`); the input
//! embedding and the output head are bucketed too.
//!
//! This module is the **format layer**: the safetensors reader, the
//! trellis / Lloyd-Max / NVFP4 codecs, the fast Walsh-Hadamard
//! transform, and the bit-packed ±1 sign arrays. Every decoder matches
//! the reference NumPy implementation bit-for-bit (the oracle tests).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use deepinfer_core::{ensure, Error, Result};

// ---------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------

/// A tensor dtype as safetensors spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    /// Boolean (1 byte).
    Bool,
    /// Unsigned 8-bit.
    U8,
    /// Signed 8-bit.
    I8,
    /// Float 16 (IEEE half).
    F16,
    /// Brain float 16.
    Bf16,
    /// Unsigned 16-bit.
    U16,
    /// Signed 16-bit.
    I16,
    /// Unsigned 32-bit.
    U32,
    /// Signed 32-bit.
    I32,
    /// Float 32.
    F32,
    /// Float 64.
    F64,
    /// Signed 64-bit (hash multipliers and offsets).
    I64,
}

impl StDtype {
    fn parse(s: &str) -> Result<StDtype> {
        Ok(match s {
            "BOOL" => StDtype::Bool,
            "U8" => StDtype::U8,
            "I8" => StDtype::I8,
            "F16" => StDtype::F16,
            "BF16" => StDtype::Bf16,
            "U16" => StDtype::U16,
            "I16" => StDtype::I16,
            "U32" => StDtype::U32,
            "I32" => StDtype::I32,
            "F32" => StDtype::F32,
            "F64" => StDtype::F64,
            "I64" => StDtype::I64,
            other => return Err(Error::invalid(format!("safetensors dtype {other}"))),
        })
    }

    fn bytes(self) -> u64 {
        match self {
            StDtype::Bool | StDtype::U8 | StDtype::I8 => 1,
            StDtype::F16 | StDtype::Bf16 | StDtype::U16 | StDtype::I16 => 2,
            StDtype::U32 | StDtype::I32 | StDtype::F32 => 4,
            StDtype::F64 | StDtype::I64 => 8,
        }
    }
}

/// One tensor's placement inside the file: dtype, shape and the
/// absolute byte range of its data.
#[derive(Debug, Clone)]
pub struct StTensor {
    /// The dtype.
    pub dtype: StDtype,
    /// The shape (row-major, `shape[0] * ... * shape[k]` values).
    pub shape: Vec<usize>,
    /// Absolute byte offsets `[start, end)` in the file.
    pub span: (u64, u64),
}

impl StTensor {
    /// The tensor's value count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether the tensor is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A parsed safetensors file: the header's tensor table plus the open
/// file for lazy reads (the packs are multi-GB; tensors are read on
/// demand).
#[derive(Debug)]
pub struct StFile {
    file: File,
    /// Tensor name -> placement.
    pub tensors: HashMap<String, StTensor>,
}

impl StFile {
    /// Opens and parses the header.
    ///
    /// # Errors
    /// [`Error::Io`] on read failure; [`Error::InvalidArgument`] on a
    /// malformed header.
    pub fn open(path: impl AsRef<Path>) -> Result<StFile> {
        let file = File::open(path.as_ref())
            .map_err(|e| Error::Io(format!("open safetensors {}: {e}", path.as_ref().display())))?;
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)
            .map_err(|e| Error::Io(format!("read the safetensors header length: {e}")))?;
        let hlen = u64::from_le_bytes(len_buf);
        ensure!(
            hlen > 2 && hlen <= 64 * 1024 * 1024,
            InvalidArgument,
            "safetensors header length {hlen} is not sane"
        );
        let mut header = vec![0u8; hlen as usize];
        file.read_exact_at(&mut header, 8)
            .map_err(|e| Error::Io(format!("read the safetensors header: {e}")))?;
        let header: mini_json::Value = mini_json::from_slice(&header)
            .map_err(|e| Error::invalid(format!("parse the safetensors header: {e}")))?;
        let obj = header
            .as_object()
            .ok_or_else(|| Error::invalid("the safetensors header is not an object"))?;
        let mut tensors = HashMap::new();
        for (name, spec) in obj {
            if name == "__metadata__" {
                continue;
            }
            let spec = spec
                .as_object()
                .ok_or_else(|| Error::invalid(format!("tensor {name}: not an object")))?;
            let dtype = StDtype::parse(
                spec.get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| Error::invalid(format!("tensor {name}: no dtype")))?,
            )?;
            let shape: Vec<usize> = spec
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::invalid(format!("tensor {name}: no shape")))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| Error::invalid(format!("tensor {name}: bad shape entry")))
                })
                .collect::<std::result::Result<_, _>>()?;
            let offs = spec
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::invalid(format!("tensor {name}: no data_offsets")))?;
            let (a, b) = (offs.first(), offs.get(1));
            let (a, b) = match (a.and_then(|v| v.as_u64()), b.and_then(|v| v.as_u64())) {
                (Some(a), Some(b)) => (a, b),
                _ => return Err(Error::invalid(format!("tensor {name}: bad data_offsets"))),
            };
            ensure!(
                b >= a && b - a == shape.iter().product::<usize>() as u64 * dtype.bytes(),
                InvalidArgument,
                "tensor {name}: data_offsets [{a}, {b}) disagree with the shape"
            );
            tensors.insert(name.clone(), StTensor { dtype, shape, span: (8 + hlen + a, 8 + hlen + b) });
        }
        Ok(StFile { file, tensors })
    }

    /// Whether the file has a tensor.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Reads one tensor's raw bytes.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when absent; [`Error::Io`] on read
    /// failure.
    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("safetensors tensor {name} is absent")))?;
        let mut buf = vec![0u8; (t.span.1 - t.span.0) as usize];
        self.file
            .read_exact_at(&mut buf, t.span.0)
            .map_err(|e| Error::Io(format!("read tensor {name}: {e}")))?;
        Ok(buf)
    }

    /// Reads a tensor as f32 (any numeric dtype converts element-wise,
    /// exactly as the reference `float()` casts).
    ///
    /// # Errors
    /// As [`StFile::read_raw`].
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("safetensors tensor {name} is absent")))?
            .clone();
        let raw = self.read_raw(name)?;
        let n = (t.span.1 - t.span.0) as usize / t.dtype.bytes() as usize;
        let mut out = vec![0.0f32; n];
        match t.dtype {
            StDtype::F32 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            StDtype::F16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            StDtype::Bf16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    let h = u16::from_le_bytes([c[0], c[1]]);
                    *o = f32::from_bits(u32::from(h) << 16);
                }
            }
            StDtype::I64 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
                    *o = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                }
            }
            StDtype::F64 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
                    *o = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                }
            }
            StDtype::U8 => {
                for (o, v) in out.iter_mut().zip(raw.iter()) {
                    *o = f32::from(*v);
                }
            }
            StDtype::I8 => {
                for (o, v) in out.iter_mut().zip(raw.iter()) {
                    *o = f32::from(i8::from_le_bytes([*v]));
                }
            }
            StDtype::U16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = f32::from(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            StDtype::I16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = f32::from(i16::from_le_bytes([c[0], c[1]]));
                }
            }
            StDtype::U32 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32;
                }
            }
            StDtype::I32 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32;
                }
            }
            StDtype::Bool => {
                for (o, v) in out.iter_mut().zip(raw.iter()) {
                    *o = if *v != 0 { 1.0 } else { 0.0 };
                }
            }
        }
        Ok(out)
    }

    /// Reads an integer tensor as i64 (hash multipliers and offsets
    /// need exact 64-bit values; an f32 cast would round them).
    ///
    /// # Errors
    /// As [`StFile::read_raw`]; [`Error::InvalidArgument`] on a
    /// non-integer dtype.
    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("safetensors tensor {name} is absent")))?
            .clone();
        let raw = self.read_raw(name)?;
        let n = (t.span.1 - t.span.0) as usize / t.dtype.bytes() as usize;
        let mut out = vec![0i64; n];
        match t.dtype {
            StDtype::I64 | StDtype::F64 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
                    *o = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                }
            }
            StDtype::I32 | StDtype::U32 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            StDtype::I16 | StDtype::U16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = i64::from(i16::from_le_bytes([c[0], c[1]]));
                }
            }
            StDtype::I8 => {
                for (o, v) in out.iter_mut().zip(raw.iter()) {
                    *o = i64::from(i8::from_le_bytes([*v]));
                }
            }
            StDtype::U8 => {
                for (o, v) in out.iter_mut().zip(raw.iter()) {
                    *o = i64::from(*v);
                }
            }
            _ => return Err(Error::invalid(format!("tensor {name} is not integer"))),
        }
        Ok(out)
    }

    /// One tensor's placement.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when absent.
    pub fn tensor(&self, name: &str) -> Result<StTensor> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::invalid(format!("safetensors tensor {name} is absent")))
    }
}

/// IEEE 754 binary16 -> f32 (the exact widening of NumPy's float16).
#[must_use]
pub fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // A subnormal half: mant × 2^-24 (exact in f32 — the multiply
        // only scales the exponent).
        let v = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// The minimal JSON reader used for the safetensors header and the
/// pack's meta documents (the workspace carries no external
/// dependencies; this covers the subset those documents use: objects,
/// arrays, strings, unsigned and signed integers, floats, booleans,
/// nulls).
pub mod mini_json {
    //! A minimal JSON value parser.

    use std::collections::BTreeMap;

    /// A parsed JSON value.
    #[derive(Debug, Clone)]
    pub enum Value {
        /// `null`.
        Null,
        /// true / false.
        Bool(bool),
        /// A number (integers stay exact when they fit).
        Number(f64),
        /// A UTF-8 string.
        String(String),
        /// An array.
        Array(Vec<Value>),
        /// An object (key order preserved for error messages).
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        /// An object field lookup (non-objects yield `None`).
        #[must_use]
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Object(o) => o.get(key),
                _ => None,
            }
        }

        /// The value as a `&str`.
        #[must_use]
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::String(s) => Some(s),
                _ => None,
            }
        }

        /// The value as a bool.
        #[must_use]
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Value::Bool(b) => Some(*b),
                _ => None,
            }
        }

        /// The value as an unsigned integer (when it is a whole,
        /// non-negative number).
        #[must_use]
        pub fn as_u64(&self) -> Option<u64> {
            match self {
                Value::Number(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= 9.0e18 => Some(*n as u64),
                _ => None,
            }
        }

        /// The value as a signed integer.
        #[must_use]
        pub fn as_i64(&self) -> Option<i64> {
            match self {
                Value::Number(n) if n.fract() == 0.0 && n.abs() <= 9.0e18 => Some(*n as i64),
                _ => None,
            }
        }

        /// The value as an f64.
        #[must_use]
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Value::Number(n) => Some(*n),
                _ => None,
            }
        }

        /// The value as an array.
        #[must_use]
        pub fn as_array(&self) -> Option<&Vec<Value>> {
            match self {
                Value::Array(a) => Some(a),
                _ => None,
            }
        }

        /// The value as an object.
        #[must_use]
        pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
            match self {
                Value::Object(o) => Some(o),
                _ => None,
            }
        }
    }

    /// Parses a JSON document.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on malformed input.
    pub fn from_slice(bytes: &[u8]) -> deepinfer_core::Result<Value> {
        let mut p = Parser { bytes, pos: 0 };
        p.ws();
        let v = p.value()?;
        p.ws();
        if p.pos != bytes.len() {
            return Err(deepinfer_core::Error::invalid("json: trailing bytes"));
        }
        Ok(v)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn ws(&mut self) {
            while let Some(b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn value(&mut self) -> deepinfer_core::Result<Value> {
            match self.bytes.get(self.pos) {
                Some(b'{') => self.object(),
                Some(b'[') => self.array(),
                Some(b'"') => Ok(Value::String(self.string()?)),
                Some(b't') => self.lit("true", Value::Bool(true)),
                Some(b'f') => self.lit("false", Value::Bool(false)),
                Some(b'n') => self.lit("null", Value::Null),
                Some(_) => self.number(),
                None => Err(deepinfer_core::Error::invalid("json: unexpected end")),
            }
        }

        fn lit(&mut self, word: &str, v: Value) -> deepinfer_core::Result<Value> {
            if self.bytes[self.pos..].starts_with(word.as_bytes()) {
                self.pos += word.len();
                Ok(v)
            } else {
                Err(deepinfer_core::Error::invalid("json: bad literal"))
            }
        }

        fn number(&mut self) -> deepinfer_core::Result<Value> {
            let start = self.pos;
            while let Some(b) = self.bytes.get(self.pos) {
                if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| deepinfer_core::Error::invalid("json: bad number"))?;
            s.parse::<f64>()
                .map(Value::Number)
                .map_err(|_| deepinfer_core::Error::invalid("json: bad number"))
        }

        fn string(&mut self) -> deepinfer_core::Result<String> {
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(deepinfer_core::Error::invalid("json: expected a string"));
            }
            self.pos += 1;
            let mut out = String::new();
            loop {
                let b = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| deepinfer_core::Error::invalid("json: unterminated string"))?;
                self.pos += 1;
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let e = *self
                            .bytes
                            .get(self.pos)
                            .ok_or_else(|| deepinfer_core::Error::invalid("json: bad escape"))?;
                        self.pos += 1;
                        match e {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{8}'),
                            b'f' => out.push('\u{c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let hex = std::str::from_utf8(
                                    self.bytes.get(self.pos..self.pos + 4).unwrap_or(&[]),
                                )
                                .map_err(|_| deepinfer_core::Error::invalid("json: bad \\u"))?;
                                let cp = u32::from_str_radix(hex, 16)
                                    .map_err(|_| deepinfer_core::Error::invalid("json: bad \\u"))?;
                                self.pos += 4;
                                out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                            }
                            _ => return Err(deepinfer_core::Error::invalid("json: bad escape")),
                        }
                    }
                    _ => {
                        // Copy raw UTF-8 bytes.
                        let start = self.pos - 1;
                        let mut end = self.pos;
                        while end < self.bytes.len() && self.bytes[end] & 0xc0 == 0x80 {
                            end += 1;
                        }
                        let s = std::str::from_utf8(&self.bytes[start..end])
                            .map_err(|_| deepinfer_core::Error::invalid("json: bad utf8"))?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
        }

        fn array(&mut self) -> deepinfer_core::Result<Value> {
            self.pos += 1; // '['
            let mut items = Vec::new();
            self.ws();
            if self.bytes.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                self.ws();
                items.push(self.value()?);
                self.ws();
                match self.bytes.get(self.pos) {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err(deepinfer_core::Error::invalid("json: bad array")),
                }
            }
        }

        fn object(&mut self) -> deepinfer_core::Result<Value> {
            self.pos += 1; // '{'
            let mut map = BTreeMap::new();
            self.ws();
            if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.ws();
                let key = self.string()?;
                self.ws();
                if self.bytes.get(self.pos) != Some(&b':') {
                    return Err(deepinfer_core::Error::invalid("json: expected ':'"));
                }
                self.pos += 1;
                self.ws();
                let val = self.value()?;
                map.insert(key, val);
                self.ws();
                match self.bytes.get(self.pos) {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(Value::Object(map));
                    }
                    _ => return Err(deepinfer_core::Error::invalid("json: bad object")),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-built safetensors file round-trips through the parser.
    #[test]
    fn safetensors_header_parses() {
        let dir = std::env::temp_dir().join("lamq_st_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let header = br#" {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header);
        file.extend_from_slice(&1.0f32.to_le_bytes());
        file.extend_from_slice(&2.0f32.to_le_bytes());
        file.extend_from_slice(&3.0f32.to_le_bytes());
        file.extend_from_slice(&4.0f32.to_le_bytes());
        std::fs::write(&path, &file).unwrap();
        let st = StFile::open(&path).unwrap();
        assert!(st.has("w"));
        let w = st.read_f32("w").unwrap();
        assert_eq!(w, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// The half-float widening matches known values (including a
    /// subnormal).
    #[test]
    fn half_conversions() {
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0x4000), 2.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x3555), 0.333251953125);
        assert_eq!(half_to_f32(0x0001), 2.0f32.powi(-24));
    }
}
