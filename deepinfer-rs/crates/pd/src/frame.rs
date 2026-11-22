//! Length-prefixed frame codec for the P/D byte streams.
//!
//! Wire form: `u32 little-endian payload length` + payload. The reader
//! enforces a caller-configurable maximum frame size and never
//! allocates beyond the bytes actually received, so a hostile peer
//! cannot wedge the reader thread with an oversized length declaration
//! (the same denial-of-service posture as the HTTP parser).

use std::io::{Read, Write};

use deepinfer_core::{ensure, Error, Result};

/// Default maximum frame payload (a paged block of the production
/// engine's pools with FP8 KV is a few MiB; 256 MiB leaves room for
/// whole-prompt snapshot units of very long contexts).
pub const DEFAULT_MAX_FRAME: usize = 256 << 20;

/// Writes one frame.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on stream failure or a payload over
/// `u32::MAX`.
pub fn write_frame<W: Write + ?Sized>(w: &mut W, payload: &[u8]) -> Result<()> {
    ensure!(
        payload.len() <= u32::MAX as usize,
        CapacityExceeded,
        "pd frame payload of {} bytes overflows the u32 length prefix",
        payload.len()
    );
    let hdr = (payload.len() as u32).to_le_bytes();
    w.write_all(&hdr)
        .and_then(|_| w.write_all(payload))
        .map_err(|e| Error::Io(format!("pd frame write: {e}")))?;
    w.flush()
        .map_err(|e| Error::Io(format!("pd frame flush: {e}")))
}

/// Reads one frame, enforcing `max` as the payload cap.
///
/// A declared length beyond `max` fails immediately without reading
/// the body. A clean EOF before the first header byte returns `Ok(None)`
/// (an orderly peer shutdown); EOF mid-header or mid-payload is an
/// error (a truncated transfer).
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on stream failure or truncation;
/// [`deepinfer_core::Error::CapacityExceeded`] past the frame cap.
pub fn read_frame<R: Read + ?Sized>(r: &mut R, max: usize) -> Result<Option<Vec<u8>>> {
    let mut hdr = [0u8; 4];
    if !read_exact_or_eof(r, &mut hdr)? {
        return Ok(None);
    }
    let len = u32::from_le_bytes(hdr) as usize;
    ensure!(
        len <= max,
        CapacityExceeded,
        "pd frame declares {len} bytes, cap is {max}"
    );
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| Error::Io(format!("pd frame body truncated ({e})")))?;
    Ok(Some(buf))
}

/// `read_exact` that treats a clean EOF at the first byte as `false`.
fn read_exact_or_eof<R: Read + ?Sized>(r: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut got = 0usize;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => {
                if got == 0 {
                    return Ok(false);
                }
                return Err(Error::Io("pd frame header truncated".into()));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(format!("pd frame read: {e}"))),
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream that hands out one byte per read (slow-drip reader).
    struct Drip<'a>(&'a [u8]);

    impl Read for Drip<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.0.is_empty() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.0[0];
            self.0 = &self.0[1..];
            Ok(1)
        }
    }

    #[test]
    fn roundtrip_and_streaming() {
        let mut buf = Vec::new();
        write_frame(&mut buf, b"hello").unwrap();
        write_frame(&mut buf, &[]).unwrap();
        write_frame(&mut buf, &[0xff; 1000]).unwrap();
        let mut cur = std::io::Cursor::new(buf);
        assert_eq!(read_frame(&mut cur, 1024).unwrap().unwrap(), b"hello");
        assert_eq!(read_frame(&mut cur, 1024).unwrap().unwrap(), b"");
        assert_eq!(
            read_frame(&mut cur, 1024).unwrap().unwrap(),
            vec![0xffu8; 1000]
        );
        assert!(read_frame(&mut cur, 1024).unwrap().is_none(), "clean EOF");
    }

    #[test]
    fn slow_drip_reader_works() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &[1, 2, 3]).unwrap();
        let mut drip = Drip(&buf);
        assert_eq!(read_frame(&mut drip, 16).unwrap().unwrap(), vec![1u8, 2, 3]);
        assert!(read_frame(&mut drip, 16).unwrap().is_none());
    }

    #[test]
    fn oversize_declaration_fails_without_reading_body() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(0xffff_ffffu32).to_le_bytes());
        buf.extend_from_slice(&[0xba; 16]);
        let mut cur = std::io::Cursor::new(buf);
        let err = read_frame(&mut cur, 1024).unwrap_err();
        assert!(matches!(err, Error::CapacityExceeded(_)));
        // Nothing was consumed past the header: the reader stays sane.
        assert_eq!(cur.position(), 4);
    }

    #[test]
    fn truncated_body_is_an_error() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &[0u8; 64]).unwrap();
        let mut cur = std::io::Cursor::new(&buf[..buf.len() - 10]);
        assert!(read_frame(&mut cur, 1024).is_err());
        // Header-only truncation too.
        let mut cur = std::io::Cursor::new(&buf[..2]);
        assert!(read_frame(&mut cur, 1024).is_err());
    }
}
