//! Little-endian wire primitives shared by the P/D codecs.
//!
//! Every field is length-prefixed and bounds-checked against a caller
//! supplied cap, so a hostile or corrupted frame can never make the
//! decoder allocate unbounded memory — the same posture as the HTTP
//! parser in `deepinfer-server`. All integers travel little-endian
//! (explicit byte order: the two sides of a link may run on different
//! hosts one day).

use deepinfer_core::{ensure, Result};

/// A reader over a frame payload with a hard remaining-bytes cap.
pub struct Dec<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    /// Wraps a payload slice.
    pub fn new(buf: &'a [u8]) -> Dec<'a> {
        Dec { buf, pos: 0 }
    }

    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(
            self.remaining() >= n,
            CapacityExceeded,
            "pd frame truncated: need {n} bytes, have {}",
            self.remaining()
        );
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// Reads one `u8`.
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    /// Reads one `u32`.
    pub fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads one `u64`.
    pub fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Reads one `usize` (wire form: `u64`, range-checked).
    pub fn usize(&mut self) -> Result<usize> {
        let v = self.u64()?;
        ensure!(
            v <= usize::MAX as u64,
            OutOfRange,
            "pd frame usize overflows the platform"
        );
        Ok(v as usize)
    }

    /// Reads one `f32` (bit pattern; no NaN/inf validation — logits are
    /// validated by the consumer).
    pub fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a length-prefixed byte vector, capped at `cap` bytes.
    pub fn bytes(&mut self, cap: usize, what: &str) -> Result<Vec<u8>> {
        let n = self.usize()?;
        ensure!(
            n <= cap,
            CapacityExceeded,
            "pd frame {what} of {n} bytes exceeds the {cap}-byte cap"
        );
        Ok(self.take(n)?.to_vec())
    }

    /// Reads a length-prefixed `u32` vector, capped at `cap` elements.
    pub fn u32s(&mut self, cap: usize, what: &str) -> Result<Vec<u32>> {
        let n = self.usize()?;
        ensure!(
            n <= cap,
            CapacityExceeded,
            "pd frame {what} of {n} elements exceeds the {cap}-element cap"
        );
        let mut v = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            v.push(self.u32()?);
        }
        Ok(v)
    }

    /// Reads a length-prefixed `f32` vector, capped at `cap` elements.
    pub fn f32s(&mut self, cap: usize, what: &str) -> Result<Vec<f32>> {
        let n = self.usize()?;
        ensure!(
            n <= cap,
            CapacityExceeded,
            "pd frame {what} of {n} elements exceeds the {cap}-element cap"
        );
        let mut v = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }

    /// Fails unless the whole payload was consumed (trailing bytes are
    /// a protocol violation — they hide length confusion).
    pub fn finish(&self) -> Result<()> {
        ensure!(
            self.remaining() == 0,
            InvalidArgument,
            "pd frame has {} trailing bytes",
            self.remaining()
        );
        Ok(())
    }
}

/// A writer appending to a growable payload.
pub struct Enc {
    out: Vec<u8>,
}

impl Default for Enc {
    fn default() -> Self {
        Self::new()
    }
}

impl Enc {
    /// An empty payload.
    pub fn new() -> Enc {
        Enc { out: Vec::new() }
    }

    /// Appends one `u8`.
    pub fn u8(&mut self, v: u8) {
        self.out.push(v);
    }

    /// Appends one `u32`.
    pub fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends one `u64`.
    pub fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends one `usize` (wire form: `u64`).
    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    /// Appends one `f32`.
    pub fn f32(&mut self, v: f32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a length-prefixed byte slice.
    pub fn bytes(&mut self, v: &[u8]) {
        self.usize(v.len());
        self.out.extend_from_slice(v);
    }

    /// Appends a length-prefixed `u32` slice.
    pub fn u32s(&mut self, v: &[u32]) {
        self.usize(v.len());
        for &t in v {
            self.u32(t);
        }
    }

    /// Appends a length-prefixed `f32` slice.
    pub fn f32s(&mut self, v: &[f32]) {
        self.usize(v.len());
        for &x in v {
            self.f32(x);
        }
    }

    /// Consumes the writer, yielding the payload.
    pub fn into_vec(self) -> Vec<u8> {
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_scalars_and_vectors() {
        let mut e = Enc::new();
        e.u8(7);
        e.u32(0xdead_beef);
        e.u64(0x0123_4567_89ab_cdef);
        e.usize(42);
        e.f32(1.5);
        e.bytes(&[9, 8, 7]);
        e.u32s(&[1, 2, 3]);
        e.f32s(&[0.25, -0.5]);
        let raw = e.into_vec();
        let mut d = Dec::new(&raw);
        assert_eq!(d.u8().unwrap(), 7);
        assert_eq!(d.u32().unwrap(), 0xdead_beef);
        assert_eq!(d.u64().unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(d.usize().unwrap(), 42);
        assert_eq!(d.f32().unwrap(), 1.5);
        assert_eq!(d.bytes(16, "b").unwrap(), vec![9, 8, 7]);
        assert_eq!(d.u32s(16, "u").unwrap(), vec![1, 2, 3]);
        assert_eq!(d.f32s(16, "f").unwrap(), vec![0.25, -0.5]);
        d.finish().unwrap();
    }

    #[test]
    fn truncation_and_caps_fail_closed() {
        let mut e = Enc::new();
        e.u32s(&[1, 2, 3, 4]);
        let raw = e.into_vec();
        // Truncated mid-vector.
        let mut d = Dec::new(&raw[..7]);
        assert!(d.u32s(16, "u").is_err());
        // Cap violated.
        let mut d = Dec::new(&raw);
        assert!(d.u32s(3, "u").is_err());
        // Trailing bytes refused.
        let mut e2 = Enc::new();
        e2.u8(1);
        e2.u8(2);
        let raw2 = e2.into_vec();
        let mut d = Dec::new(&raw2);
        d.u8().unwrap();
        assert!(d.finish().is_err());
        // A declared length beyond the payload fails without allocating.
        let mut e3 = Enc::new();
        e3.usize(usize::MAX);
        let raw3 = e3.into_vec();
        let mut d = Dec::new(&raw3);
        assert!(d.bytes(1 << 20, "b").is_err());
    }
}
