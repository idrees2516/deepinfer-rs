//! NVTX range annotations — the vendor-tool interop lane of profiling.
//!
//! NVTX is the annotation API `nsys` / `Nsight Compute` / `nsight-systems`
//! render in their timelines: while `deepinfer-prof` records the portable
//! Chrome-trace lane, NVTX ranges mark the *same* phases in the vendor
//! captures. Following the crate's zero-build-dependency contract,
//! `libnvtx.so` is dlopen'd at runtime: when the library is absent (every
//! GPU-less machine, and any image without the NVTX shim) every call is a
//! no-op — the same graceful-degradation contract as the driver itself.
//!
//! Only the two stable C entry points are used:
//!
//! * `nvtxRangePushA(const char*)` — push a named range on the *current
//!   thread's* range stack;
//! * `nvtxRangePop()` — pop the innermost range.
//!
//! (The NVTX3 "domain" API is deliberately not used: it needs an
//! `nvtxDomainCreateA` handle per module and buys nothing over the
//! default domain for one engine's phases.)

use std::sync::OnceLock;

use crate::dl::Lib;

type FnRangePushA = unsafe extern "C" fn(*const std::ffi::c_char) -> i32;
type FnRangePop = unsafe extern "C" fn() -> i32;

/// The dlopen'd NVTX shim (`None` when the library is absent — the
/// no-op mode).
pub struct Nvtx {
    range_push_a: FnRangePushA,
    range_pop: FnRangePop,
    #[allow(dead_code)]
    lib: Lib,
}

static GLOBAL: OnceLock<Option<Nvtx>> = OnceLock::new();

impl Nvtx {
    /// Loads `libnvtx.so` and resolves the two range entry points.
    ///
    /// # Errors
    /// [`deepinfer_core::Error::Internal`] when the library is present
    /// but the (stable, decade-old) symbols are missing.
    pub fn load() -> Result<Nvtx, String> {
        let lib = Lib::open(&["libnvtx.so.1", "libnvtx.so"]).map_err(|e| e.to_string())?;
        // SAFETY: symbol resolution returns plain function pointers that
        // we never dereference as data; the signatures are the stable
        // NVTX C API (see nvToolsExt.h).
        unsafe {
            Ok(Nvtx {
                range_push_a: lib
                    .sym::<FnRangePushA>("nvtxRangePushA")
                    .map_err(|e| e.to_string())?,
                range_pop: lib
                    .sym::<FnRangePop>("nvtxRangePop")
                    .map_err(|e| e.to_string())?,
                lib,
            })
        }
    }

    fn global() -> Option<&'static Nvtx> {
        GLOBAL.get_or_init(|| Nvtx::load().ok()).as_ref()
    }

    /// Whether NVTX annotations are live (the library is present).
    pub fn available() -> bool {
        Self::global().is_some()
    }

    /// Pushes a named range on the current thread's NVTX stack.
    pub fn push(name: &str) {
        if let Some(nvtx) = Self::global() {
            // SAFETY: NUL-terminated buffer valid for the call; NVTX
            // copies the string before returning.
            if let Ok(c) = std::ffi::CString::new(name) {
                unsafe { (nvtx.range_push_a)(c.as_ptr()) };
            }
        }
    }

    /// Pops the innermost NVTX range on the current thread's stack.
    pub fn pop() {
        if let Some(nvtx) = Self::global() {
            // SAFETY: stateless pop of the thread's range stack.
            unsafe { (nvtx.range_pop)() };
        }
    }
}

/// A named NVTX range guard — pushes on creation, pops on drop
/// (a no-op pair when NVTX is absent).
///
/// ```no_run
/// let _range = deepinfer_gpu::nvtx::scope("decode_step");
/// ```
#[must_use]
pub fn scope(name: &str) -> NvtxScope {
    Nvtx::push(name);
    NvtxScope { pushed: true }
}

/// The RAII guard returned by [`scope`].
pub struct NvtxScope {
    pushed: bool,
}

impl Drop for NvtxScope {
    fn drop(&mut self) {
        if self.pushed {
            Nvtx::pop();
        }
    }
}
