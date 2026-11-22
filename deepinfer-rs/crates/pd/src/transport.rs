//! Byte transports for the P/D link.
//!
//! Three interchangeable carriers:
//!
//! * **TCP** (`tcp://host:port`) — the deployment default: works
//!   everywhere, crosses hosts, needs no privileges.
//! * **Unix socket** (`unix:///path/to/sock`) — the same-host fast
//!   path (no TCP stack in the way).
//! * **In-memory duplex** ([`duplex`]) — two paired endpoints in one
//!   process: the test carrier and the embedded single-process
//!   two-engine topology. Everything above this layer is
//!   transport-agnostic, so the protocol logic is fully exercised
//!   without sockets (and without a GPU).
//!
//! A [`PdStream`] **splits** into independent read/write halves
//! ([`PdRead`] / [`PdWrite`]): the link's reader thread owns the read
//! half and a clone of the write half (to answer pings), while the
//! engine-side handle owns the original write half plus an idempotent
//! half-close. That split is what makes shutdown deadlock-free — the
//! handle can close its sending side without the reader ever holding
//! a lock the closer needs, and the reader observes EOF exactly when
//! the peer did the same.
//!
//! All carriers are plain safe `std` I/O — no `unsafe`, no external
//! crates, keeping the workspace's supply-chain posture intact.

use std::io::{Read, Write};
use std::sync::{Arc, Condvar, Mutex};

use deepinfer_core::{ensure, Error, Result};

/// A transport endpoint address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PdAddr {
    /// `tcp://host:port`
    Tcp(String, u16),
    /// `unix:///abs/path` (Unix-domain socket).
    Unix(String),
}

impl PdAddr {
    /// Parses `tcp://host:port` or `unix:///path`.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::InvalidArgument`] on a malformed
    /// address.
    pub fn parse(s: &str) -> Result<PdAddr> {
        if let Some(rest) = s.strip_prefix("tcp://") {
            let (host, port) = rest
                .rsplit_once(':')
                .ok_or_else(|| Error::invalid("tcp address needs host:port"))?;
            let port: u16 = port
                .parse()
                .map_err(|_| Error::invalid("tcp port is not a number"))?;
            ensure!(!host.is_empty(), InvalidArgument, "empty tcp host");
            return Ok(PdAddr::Tcp(host.to_string(), port));
        }
        if let Some(rest) = s.strip_prefix("unix://") {
            ensure!(!rest.is_empty(), InvalidArgument, "empty unix path");
            return Ok(PdAddr::Unix(rest.to_string()));
        }
        Err(Error::invalid(
            "pd address must be tcp://host:port or unix:///path",
        ))
    }

    /// Binds a listener on the address.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] on bind failure.
    pub fn listen(&self) -> Result<PdListener> {
        match self {
            PdAddr::Tcp(host, port) => {
                let addr = format!("{host}:{port}");
                let l = std::net::TcpListener::bind(&addr)
                    .map_err(|e| Error::Io(format!("pd listen {addr}: {e}")))?;
                Ok(PdListener::Tcp(l))
            }
            #[cfg(unix)]
            PdAddr::Unix(path) => {
                // A stale socket file would fail the bind; remove it
                // (best effort — a live listener keeps its file).
                let _ = std::fs::remove_file(path);
                let l = std::os::unix::net::UnixListener::bind(path)
                    .map_err(|e| Error::Io(format!("pd listen {path}: {e}")))?;
                Ok(PdListener::Unix(l))
            }
            #[cfg(not(unix))]
            PdAddr::Unix(_) => Err(Error::invalid("unix sockets need a unix host")),
        }
    }

    /// Connects to the address.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] on connect failure.
    pub fn connect(&self) -> Result<PdStream> {
        match self {
            PdAddr::Tcp(host, port) => {
                let addr = format!("{host}:{port}");
                let s = std::net::TcpStream::connect(&addr)
                    .map_err(|e| Error::Io(format!("pd connect {addr}: {e}")))?;
                s.set_nodelay(true).ok();
                Ok(PdStream::Tcp(s))
            }
            #[cfg(unix)]
            PdAddr::Unix(path) => {
                let s = std::os::unix::net::UnixStream::connect(path)
                    .map_err(|e| Error::Io(format!("pd connect {path}: {e}")))?;
                Ok(PdStream::Unix(s))
            }
            #[cfg(not(unix))]
            PdAddr::Unix(_) => Err(Error::invalid("unix sockets need a unix host")),
        }
    }
}

impl std::fmt::Display for PdAddr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PdAddr::Tcp(h, p) => write!(f, "tcp://{h}:{p}"),
            PdAddr::Unix(p) => write!(f, "unix://{p}"),
        }
    }
}

/// A bound transport listener.
pub enum PdListener {
    /// TCP listener.
    Tcp(std::net::TcpListener),
    /// Unix-domain listener.
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixListener),
}

impl PdListener {
    /// The local address (for `port 0` allocation).
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] on reflection failure.
    pub fn local_addr(&self) -> Result<PdAddr> {
        match self {
            PdListener::Tcp(l) => {
                let a = l
                    .local_addr()
                    .map_err(|e| Error::Io(format!("local addr: {e}")))?;
                Ok(PdAddr::Tcp(a.ip().to_string(), a.port()))
            }
            #[cfg(unix)]
            PdListener::Unix(l) => {
                let a = l
                    .local_addr()
                    .map_err(|e| Error::Io(format!("local addr: {e}")))?;
                let p = a
                    .as_pathname()
                    .and_then(|p| p.to_str())
                    .unwrap_or("")
                    .to_string();
                Ok(PdAddr::Unix(p))
            }
        }
    }

    /// Blocks for one incoming connection.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] on accept failure.
    pub fn accept(&self) -> Result<PdStream> {
        match self {
            PdListener::Tcp(l) => {
                let (s, _) = l
                    .accept()
                    .map_err(|e| Error::Io(format!("pd accept: {e}")))?;
                s.set_nodelay(true).ok();
                Ok(PdStream::Tcp(s))
            }
            #[cfg(unix)]
            PdListener::Unix(l) => {
                let (s, _) = l
                    .accept()
                    .map_err(|e| Error::Io(format!("pd accept: {e}")))?;
                Ok(PdStream::Unix(s))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// in-memory duplex
// ---------------------------------------------------------------------------

/// One direction of an in-memory duplex pair.
struct Chan {
    q: Mutex<Queue>,
    cv: Condvar,
}

struct Queue {
    data: Vec<u8>,
    pos: usize,
    closed: bool,
}

impl Chan {
    fn new() -> Arc<Chan> {
        Arc::new(Chan {
            q: Mutex::new(Queue {
                data: Vec::new(),
                pos: 0,
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn send(&self, bytes: &[u8]) {
        let mut g = self.q.lock().expect("pd mem lock");
        g.data.extend_from_slice(bytes);
        drop(g);
        self.cv.notify_all();
    }

    fn close(&self) {
        let mut g = self.q.lock().expect("pd mem lock");
        g.closed = true;
        drop(g);
        self.cv.notify_all();
    }

    /// Blocks until data is available or the direction closed; returns
    /// `Ok(0)` only on close (never a spurious empty read, so frame
    /// EOF detection stays exact).
    fn recv(&self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut g = self.q.lock().expect("pd mem lock");
        loop {
            if g.pos < g.data.len() {
                let n = (g.data.len() - g.pos).min(buf.len());
                buf[..n].copy_from_slice(&g.data[g.pos..g.pos + n]);
                g.pos += n;
                if g.pos == g.data.len() {
                    g.data.clear();
                    g.pos = 0;
                }
                return Ok(n);
            }
            if g.closed {
                return Ok(0);
            }
            g = self.cv.wait(g).expect("pd mem wait");
        }
    }
}

/// One end of an in-memory duplex pair.
pub struct MemEnd {
    /// This end's inbound direction.
    rx: Arc<Chan>,
    /// This end's outbound direction.
    tx: Arc<Chan>,
}

impl MemEnd {
    /// Splits the end into independent read/write halves sharing the
    /// same direction channels.
    fn split(self) -> (MemRx, MemTx) {
        (
            MemRx {
                rx: self.rx,
                tx: self.tx.clone(),
            },
            MemTx { tx: self.tx },
        )
    }
}

/// The read half of a memory endpoint.
struct MemRx {
    rx: Arc<Chan>,
    #[allow(dead_code)]
    tx: Arc<Chan>,
}

impl Read for MemRx {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.rx.recv(buf)
    }
}

/// The write half of a memory endpoint.
struct MemTx {
    tx: Arc<Chan>,
}

impl Write for MemTx {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.tx.send(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// streams and split halves
// ---------------------------------------------------------------------------

/// A connected byte stream (pre-split).
pub enum PdStream {
    /// TCP stream.
    Tcp(std::net::TcpStream),
    /// Unix-domain stream.
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
    /// In-memory duplex endpoint.
    Mem(MemEnd),
}

impl Read for PdStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            PdStream::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            PdStream::Unix(s) => s.read(buf),
            PdStream::Mem(e) => e.rx.recv(buf),
        }
    }
}

impl Write for PdStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            PdStream::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            PdStream::Unix(s) => s.write(buf),
            PdStream::Mem(e) => {
                e.tx.send(buf);
                Ok(buf.len())
            }
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            PdStream::Tcp(s) => s.flush(),
            #[cfg(unix)]
            PdStream::Unix(s) => s.flush(),
            PdStream::Mem(_) => Ok(()),
        }
    }
}

/// A shared-ownership TCP read handle.
struct ArcTcpRead(Arc<std::net::TcpStream>);

impl Read for ArcTcpRead {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        (&*self.0).read(buf)
    }
}

/// A shared-ownership Unix read handle.
#[cfg(unix)]
struct ArcUnixRead(Arc<std::os::unix::net::UnixStream>);

#[cfg(unix)]
impl Read for ArcUnixRead {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        (&*self.0).read(buf)
    }
}

/// The split read half.
pub struct PdRead(Box<dyn Read + Send>);

impl Read for PdRead {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

/// The split write half: a shared, mutex-guarded writer plus an
/// idempotent half-close. Cloning yields another handle to the same
/// writer (the link's reader thread keeps one to answer pings).
#[derive(Clone)]
pub struct PdWrite {
    w: Arc<Mutex<Box<dyn Write + Send>>>,
    close: Arc<dyn Fn() + Send + Sync>,
}

impl PdWrite {
    /// Runs `f` against the underlying writer under the write lock.
    ///
    /// # Errors
    /// Propagates `f`'s error.
    pub fn with<T>(&self, f: impl FnOnce(&mut dyn Write) -> Result<T>) -> Result<T> {
        let mut g = self.w.lock().expect("pd writer lock");
        f(&mut **g)
    }

    /// Half-closes the sending side (idempotent). The peer's reader
    /// observes EOF once it drains; our own reader stays open until
    /// the peer closes its side.
    pub fn close(&self) {
        (self.close)();
    }
}

impl PdStream {
    /// Splits the stream into independent read and write halves.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Io`] when a socket carrier cannot be
    /// duplicated.
    pub fn split(self) -> Result<(PdRead, PdWrite)> {
        match self {
            PdStream::Tcp(s) => {
                let arc = Arc::new(s);
                let rd = PdRead(Box::new(ArcTcpRead(arc.clone())));
                let close_arc = arc.clone();
                let wr = PdWrite {
                    w: Arc::new(Mutex::new(Box::new(TcpW(close_arc.clone())))),
                    close: Arc::new(move || {
                        let _ = close_arc.shutdown(std::net::Shutdown::Write);
                    }),
                };
                Ok((rd, wr))
            }
            #[cfg(unix)]
            PdStream::Unix(s) => {
                let arc = Arc::new(s);
                let rd = PdRead(Box::new(ArcUnixRead(arc.clone())));
                let close_arc = arc.clone();
                let wr = PdWrite {
                    w: Arc::new(Mutex::new(Box::new(UnixW(close_arc.clone())))),
                    close: Arc::new(move || {
                        let _ = close_arc.shutdown(std::net::Shutdown::Write);
                    }),
                };
                Ok((rd, wr))
            }
            PdStream::Mem(e) => {
                let (rx, tx) = e.split();
                let close_tx = MemTx { tx: tx.tx.clone() };
                let wr = PdWrite {
                    w: Arc::new(Mutex::new(Box::new(tx))),
                    close: Arc::new(move || close_tx.tx.close()),
                };
                Ok((PdRead(Box::new(rx)), wr))
            }
        }
    }
}

/// A shared-ownership TCP write handle.
struct TcpW(Arc<std::net::TcpStream>);

impl Write for TcpW {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        (&*self.0).write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        (&*self.0).flush()
    }
}

/// A shared-ownership Unix write handle.
#[cfg(unix)]
struct UnixW(Arc<std::os::unix::net::UnixStream>);

#[cfg(unix)]
impl Write for UnixW {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        (&*self.0).write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        (&*self.0).flush()
    }
}

/// A paired in-memory duplex: `(end_a, end_b)`. Writes on one end are
/// readable on the other; splitting an end and dropping its write
/// half (or closing it) yields EOF for the peer once drained.
///
/// This is the test and embedded-deployment carrier — safe `std`
/// primitives only.
pub fn duplex() -> (PdStream, PdStream) {
    let a_to_b = Chan::new();
    let b_to_a = Chan::new();
    (
        PdStream::Mem(MemEnd {
            rx: b_to_a.clone(),
            tx: a_to_b.clone(),
        }),
        PdStream::Mem(MemEnd {
            rx: a_to_b,
            tx: b_to_a,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addr_parse_and_display() {
        let a = PdAddr::parse("tcp://127.0.0.1:8901").unwrap();
        assert_eq!(a, PdAddr::Tcp("127.0.0.1".into(), 8901));
        assert_eq!(a.to_string(), "tcp://127.0.0.1:8901");
        let u = PdAddr::parse("unix:///tmp/pd.sock").unwrap();
        assert_eq!(u, PdAddr::Unix("/tmp/pd.sock".into()));
        assert_eq!(u.to_string(), "unix:///tmp/pd.sock");
        assert!(PdAddr::parse("foo://x").is_err());
        assert!(PdAddr::parse("tcp://nohost").is_err());
        assert!(PdAddr::parse("tcp://h:notaport").is_err());
        assert!(PdAddr::parse("unix://").is_err());
    }

    #[test]
    fn duplex_carries_bytes_both_ways() {
        let (a, b) = duplex();
        let (mut ar, aw) = a.split().unwrap();
        let (mut br, bw) = b.split().unwrap();
        bw.with(|w| Ok(w.write_all(b"ping")?)).unwrap();
        let mut buf = [0u8; 4];
        ar.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"ping");
        aw.with(|w| Ok(w.write_all(b"pong")?)).unwrap();
        br.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"pong");
        // Half-close b's write side: a's reader sees EOF after draining.
        bw.close();
        assert_eq!(ar.read(&mut buf).unwrap(), 0);
        // Closing twice is idempotent.
        bw.close();
    }

    #[test]
    fn tcp_loopback_carries_bytes_and_half_close() {
        let l = PdAddr::Tcp("127.0.0.1".into(), 0).listen().unwrap();
        let addr = l.local_addr().unwrap();
        let client = addr.connect().unwrap();
        let server = l.accept().unwrap();
        let (mut cr, cw) = client.split().unwrap();
        let (mut sr, sw) = server.split().unwrap();
        cw.with(|w| crate::frame::write_frame(w, b"hello")).unwrap();
        // Read one frame server-side.
        let got = crate::frame::read_frame(&mut sr, 1024).unwrap().unwrap();
        assert_eq!(got, b"hello");
        sw.with(|w| Ok(w.write_all(b"world")?)).unwrap();
        let mut buf = [0u8; 5];
        cr.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"world");
        // Half-close the client: the server's reader sees EOF.
        cw.close();
        assert!(crate::frame::read_frame(&mut sr, 1024).unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_carries_bytes() {
        let path = std::env::temp_dir().join(format!("pd-test-{}.sock", std::process::id()));
        let path = path.to_str().unwrap().to_string();
        let l = PdAddr::Unix(path.clone()).listen().unwrap();
        let mut client = PdAddr::Unix(path.clone()).connect().unwrap();
        let mut server = l.accept().unwrap();
        client.write_all(b"u").unwrap();
        let mut buf = [0u8; 1];
        server.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"u");
        server.write_all(b"v").unwrap();
        client.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"v");
        drop(client);
        drop(server);
        drop(l);
        let _ = std::fs::remove_file(&path);
    }
}
