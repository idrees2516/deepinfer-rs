//! Audited POSIX shared-memory FFI core — the unsafe boundary of this
//! crate (the counterpart of `deepinfer-gpu`'s `dl.rs` / `ffi/*`).
//!
//! # FFI choice: direct `extern "C"`, not dlopen
//!
//! `deepinfer-gpu` resolves vendor symbols with `dlopen`/`dlsym` because
//! its libraries (`libcuda`, `libamdhip64`, ...) are *optional* at
//! runtime — a machine may have no GPU stack at all. The six functions
//! this crate needs — `shm_open`, `shm_unlink`, `ftruncate`, `fstat`,
//! `mmap`, `munmap` — are POSIX interfaces of **libc itself**, which the
//! Rust standard library already links on every Linux target: since
//! glibc 2.34 they live in `libc.so.6` proper (and in musl always); the
//! resolved probe in the porting notes confirms a plain `extern "C"`
//! declaration links with no extra library. Declaring them directly adds
//! no dependency and no runtime library search — the opposite tradeoff
//! of the GPU crate, so that crate's dlopen pattern is deliberately not
//! used here.
//!
//! # Platform scope
//!
//! Linux on `x86_64`/`aarch64` (glibc struct-stat layout is recorded
//! below; the atomics requirement is asserted in `ring.rs`). Other
//! targets fail to compile here rather than silently misreading a
//! `struct stat`.
//!
//! Every unsafe block below carries a SAFETY proof; the module is the
//! only place raw libc symbols are touched (allowed at its declaration
//! in `lib.rs`, mirroring `deepinfer-gpu`'s audited-exception pattern).

use std::ffi::{c_int, c_void, CStr};

use crate::error::ShmError;

// shm_open(3) open flags (Linux, arch-independent values):
const O_RDWR: c_int = 0o2;
const O_CREAT: c_int = 0o100;
const O_EXCL: c_int = 0o200;

// mmap(2) protections and mapping kind (Linux, arch-independent values):
const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;

// errno values we special-case for descriptive messages (asm-generic,
// identical on x86_64/aarch64 Linux):
const ENOENT: c_int = 2;
const EEXIST: c_int = 17;

// The raw libc symbols, declared here and only here. They sit in a
// nested `sys` module so the safe wrappers below can keep the idiomatic
// names (`ftruncate`, `munmap`, `shm_unlink`) without colliding with the
// extern declarations — `deepinfer-gpu`'s `dl.rs` declares its externs
// at module top level, but it has no same-name wrappers to collide with.
mod sys {
    use std::ffi::{c_char, c_int, c_void};

    extern "C" {
        pub(super) fn shm_open(name: *const c_char, oflag: c_int, mode: u32) -> c_int;
        pub(super) fn shm_unlink(name: *const c_char) -> c_int;
        pub(super) fn ftruncate(fd: c_int, length: i64) -> c_int;
        pub(super) fn fstat(fd: c_int, buf: *mut u8) -> c_int;
        pub(super) fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub(super) fn munmap(addr: *mut c_void, length: usize) -> c_int;
        pub(super) fn close(fd: c_int) -> c_int;
    }
}

// `struct stat` layout (glibc, Linux):
//   x86_64   : st_size at byte offset 48, sizeof(struct stat) == 144.
//   aarch64  : st_size at byte offset 48, sizeof(struct stat) == 128
//              (asm-generic layout, __pad1 before st_size).
// Both fit inside a 256-byte buffer, so we hand the kernel one and read
// the `st_size` field at the arch-specific offset with `from_ne_bytes`
// (size- and alignment-safe). The cfg is explicit so a new port fails
// right here instead of silently reading a wrong field.
#[cfg(target_arch = "x86_64")]
const ST_SIZE_OFFSET: usize = 48;
#[cfg(target_arch = "aarch64")]
const ST_SIZE_OFFSET: usize = 48;
const STAT_BUFFER_LEN: usize = 256;

#[cfg(not(target_os = "linux"))]
compile_error!("deepinfer-shm requires Linux (POSIX shm_open/mmap + glibc struct-stat layout)");
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!(
    "deepinfer-shm has struct-stat offsets and lock-free 64-bit shared-memory atomics \
     proofs only for x86_64/aarch64 Linux"
);

/// The `strerror(errno)` text of the most recent libc failure on this
/// thread, read via the standard library (which owns the `__errno_location`
/// thread-local). Must be taken immediately after a call that returned a
/// failure value.
fn errno_text() -> String {
    std::io::Error::last_os_error().to_string()
}

/// Owns a successful `shm_open` descriptor and closes it on drop (the
/// Rust counterpart of the upstream C++ `CloseFd` RAII helper, which
/// guarantees no descriptor leak on the error paths between `shm_open`
/// and `mmap`).
pub(crate) struct FdGuard {
    fd: c_int,
}

impl std::fmt::Debug for FdGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdGuard").field("fd", &self.fd).finish()
    }
}

impl FdGuard {
    /// Takes ownership of a descriptor returned by a *successful*
    /// `shm_open` (callers never construct this from a negative fd).
    pub(crate) fn new(fd: c_int) -> FdGuard {
        FdGuard { fd }
    }

    /// The raw descriptor (for the `ftruncate`/`fstat`/`mmap` calls).
    pub(crate) fn fd(&self) -> c_int {
        self.fd
    }
}

impl Drop for FdGuard {
    fn drop(&mut self) {
        // SAFETY: `fd` was a successful `shm_open` return value that this
        // guard owns exclusively; it is closed exactly once here, and no
        // other use of the descriptor exists after `mmap` (upstream: the
        // fd may be closed as soon as mmap succeeded).
        unsafe { sys::close(self.fd) };
    }
}

/// Creator-side open: `shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600)`
/// (upstream ctor — `O_EXCL` refuses to attach to a stale leftover
/// segment; the conflict is surfaced with the upstream hint to pick a
/// unique name or remove the stale `/dev/shm` entry).
pub(crate) fn shm_open_create(name: &CStr) -> Result<FdGuard, ShmError> {
    // SAFETY: `name` is a valid NUL-terminated C string; the flag/mode
    // combination is the upstream one. Return value checked before use.
    let fd = unsafe { sys::shm_open(name.as_ptr(), O_CREAT | O_EXCL | O_RDWR, 0o600) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        let hint = if err.raw_os_error() == Some(EEXIST) {
            " (name already in use: pick a unique name, or remove the stale \
             /dev/shm entry first — upstream O_EXCL hygiene)"
        } else {
            ""
        };
        return Err(ShmError::CreateFailed(format!(
            "shm_open({}) failed: {err}{hint}",
            name.to_string_lossy()
        )));
    }
    Ok(FdGuard::new(fd))
}

/// Reader-side open: `shm_open(name, O_RDWR)` against an *existing*
/// segment (upstream ctor passes no create flags for readers — they
/// must construct only after rank 0 has created the segment).
pub(crate) fn shm_open_attach(name: &CStr) -> Result<FdGuard, ShmError> {
    // SAFETY: `name` is a valid NUL-terminated C string. Return value
    // checked before use.
    let fd = unsafe { sys::shm_open(name.as_ptr(), O_RDWR, 0o600) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(ShmError::AttachFailed(format!(
            "shm_open({}) failed: {err} (readers must attach only after rank 0 \
             has created the segment)",
            name.to_string_lossy()
        )));
    }
    Ok(FdGuard::new(fd))
}

/// Sizes the freshly created segment to `length` bytes (upstream: rank 0
/// ftruncates to `required_bytes`; a brand-new POSIX shared-memory
/// segment is zero-initialized, which is why all heads start at 0).
pub(crate) fn ftruncate(fd: c_int, length: i64) -> Result<(), ShmError> {
    // SAFETY: `fd` is a live descriptor owned by the caller-side guard;
    // `length >= 0` (ring.rs rejects configs whose required bytes do not
    // fit a positive off_t before calling). Return value checked.
    let r = unsafe { sys::ftruncate(fd, length) };
    if r != 0 {
        return Err(ShmError::Syscall(format!(
            "ftruncate({length} bytes) failed: {}",
            errno_text()
        )));
    }
    Ok(())
}

/// Returns `fstat(fd).st_size` — the readers' consistency check that
/// the segment is at least `required_bytes` long (upstream ctor).
pub(crate) fn fstat_size(fd: c_int) -> Result<i64, ShmError> {
    // 256 zeroed bytes: larger than `sizeof(struct stat)` on every
    // supported target (144 on x86_64, 128 on aarch64), so the kernel
    // never writes past the buffer.
    let mut st = [0u8; STAT_BUFFER_LEN];
    // SAFETY: `fd` is a live descriptor owned by the caller-side guard;
    // `st` is a valid, writable, kernel-sized buffer. Return value
    // checked before reading any field.
    let r = unsafe { sys::fstat(fd, st.as_mut_ptr()) };
    if r != 0 {
        return Err(ShmError::Syscall(format!("fstat failed: {}", errno_text())));
    }
    // SAFETY: STAT_BUFFER_LEN is at least 64 bytes and the read range
    // [ST_SIZE_OFFSET, ST_SIZE_OFFSET + 8) lies inside `st` (checked at
    // compile time by the offset constants above); `from_ne_bytes` is
    // alignment-free, so the raw byte copy is well-defined.
    let mut field = [0u8; 8];
    field.copy_from_slice(&st[ST_SIZE_OFFSET..ST_SIZE_OFFSET + 8]);
    Ok(i64::from_ne_bytes(field))
}

/// Maps `length` bytes of `fd` read/write shared at a kernel-chosen
/// page-aligned address (upstream ctor: `mmap(NULL, need, PROT_READ |
/// PROT_WRITE, MAP_SHARED, fd, 0)`).
pub(crate) fn mmap_shared_rw(fd: c_int, length: usize) -> Result<*mut u8, ShmError> {
    // SAFETY: `fd` is a live descriptor owned by the caller-side guard;
    // `length` is the exact `required_bytes` value (≤ off_t::MAX,
    // validated in ring.rs); offset 0 with a file-backed MAP_SHARED
    // mapping needs no alignment proof (the kernel picks the address).
    // The MAP_FAILED sentinel ((void *)-1) is checked before any use.
    let ptr = unsafe {
        sys::mmap(
            std::ptr::null_mut(),
            length,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            0,
        )
    };
    if ptr as isize == -1 {
        return Err(ShmError::Syscall(format!(
            "mmap({length} bytes) failed: {}",
            errno_text()
        )));
    }
    Ok(ptr as *mut u8)
}

/// Unmaps a mapping created by [`mmap_shared_rw`].
///
/// # Safety
/// `base`/`length` must be exactly the pointer/length returned earlier,
/// still mapped, and each mapping must be munmapped exactly once
/// (the `ShmBroadcast` owner guarantees this — upstream `~ShmBroadcast`).
pub(crate) unsafe fn munmap(base: *mut u8, length: usize) {
    // SAFETY: caller contract above (exclusive owner, exact parameters
    // from mmap, one unmap per mapping). Failures are ignored exactly as
    // upstream does (there is no recovery path out of a destructor).
    unsafe {
        sys::munmap(base as *mut c_void, length);
    }
}

/// Removes the `/dev/shm` name. Idempotent: `ENOENT` (already unlinked)
/// is `Ok(())` — the upstream destructor relies on that ("重复 unlink
/// 仅返回 ENOENT，无副作用"). Any other errno is an error with context.
pub(crate) fn shm_unlink(name: &CStr) -> Result<(), ShmError> {
    // SAFETY: `name` is a valid NUL-terminated C string. Return value
    // checked.
    let r = unsafe { sys::shm_unlink(name.as_ptr()) };
    if r == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(ENOENT) {
        return Ok(());
    }
    Err(ShmError::Syscall(format!(
        "shm_unlink({}) failed: {err}",
        name.to_string_lossy()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn create_size_unlink_lifecycle_round_trip() {
        let name = CString::new(format!(
            "/deepinfer_shm_ffi_probe_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
        .unwrap();
        let fd = shm_open_create(&name).expect("create");
        ftruncate(fd.fd(), 128).expect("ftruncate");
        assert_eq!(fstat_size(fd.fd()).expect("fstat"), 128);
        let ptr = mmap_shared_rw(fd.fd(), 128).expect("mmap");
        // SAFETY: ptr/128 are the exact mmap return parameters.
        unsafe { munmap(ptr, 128) };
        drop(fd);
        shm_unlink(&name).expect("unlink once");
        // Idempotent: the second unlink returns Ok (ENOENT path).
        shm_unlink(&name).expect("unlink twice is idempotent");
    }

    #[test]
    fn create_is_exclusive_and_attach_missing_fails() {
        let name = CString::new(format!(
            "/deepinfer_shm_ffi_excl_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
        .unwrap();
        let fd = shm_open_create(&name).expect("first create succeeds");
        let e = shm_open_create(&name).expect_err("second create conflicts");
        assert!(matches!(e, ShmError::CreateFailed(_)));
        assert!(e.to_string().contains("unique name"));
        drop(fd);
        shm_unlink(&name).expect("cleanup");

        let missing = CString::new("/deepinfer_shm_ffi_never_created_9x").unwrap();
        let e = shm_open_attach(&missing).expect_err("attach missing fails");
        assert!(matches!(e, ShmError::AttachFailed(_)));
        assert!(e.to_string().contains("after rank 0"));
    }
}
