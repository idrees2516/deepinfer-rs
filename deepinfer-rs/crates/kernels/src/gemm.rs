//! GEMM launchers (DeepGEMM semantics; see kernels/gemm.cu).

use deepinfer_core::{ensure, Error, Result};
use deepinfer_gpu::{
    Buffer, KernelArgs, Launch, Stream, TensorMapDType as TmDType, TensorMapSwizzle as TmSw,
};

use crate::Kernels;

const BM: usize = 64;
const BN: usize = 64;

/// Tile geometry of the tcgen05 kernel (must match kernels/gemm_sm100.cu).
pub(crate) const SM100_BM: usize = 128;
pub(crate) const SM100_BN: usize = 256;
/// Dynamic shared-memory bytes the tcgen05 kernel requests (SM100_SMEM_BYTES
/// from kernels/gemm_sm100.cu — the launcher and the kernel must agree).
pub(crate) const SM100_SMEM_BYTES: u32 = 152_144;
/// Tile geometry of the tcgen05 nvfp4 kernel (must match
/// kernels/gemm_sm100.cu).
pub(crate) const NVF4_SMEM_BYTES: u32 = 165_968;
/// Upper bound on cached (a, b) tensor-map pairs for the tcgen05 GEMM.
const SM100_TM_CACHE_CAP: usize = 256;

/// Kernel entry points defined in `kernels/gemm.cu` (used by the
/// source-name sanity test).
#[cfg(test)]
pub(crate) const KERNEL_NAMES: &[&str] = &[
    "di_gemm_nvfp4_nt_kernel",
    "di_gemm_bf16_nt_kernel",
    "di_gemm_f32_nt_kernel",
    "di_gemm_fp8_nt_kernel",
    "di_gemm_fp8_grouped_nt_kernel",
    "di_gemm_grouped_masked_nt_kernel",
    "di_gemm_grouped_nt_bound_kernel",
];

/// Kernel entry points defined in `kernels/gemm_sm100.cu`.
#[cfg(test)]
pub(crate) const KERNEL_NAMES_SM100: &[&str] = &[
    "di_gemm_fp8_nt_sm100a_kernel",
    "di_gemm_nvfp4_nt_sm100a_kernel",
    "di_gemm_fp8_grouped_nt_sm100a_kernel",
    "di_gemm_fp8_grouped_masked_nt_sm100a_kernel",
];

/// Kernel entry points defined in `kernels/gemm.cu` under the AMD MFMA
/// guard (present in the source on every backend; compiled only for
/// gfx940-class targets).
#[cfg(test)]
pub(crate) const KERNEL_NAMES_MFMA: &[&str] = &["di_gemm_fp8_nt_mfma_kernel"];

/// Operand dtype ids of the device GEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmDType {
    /// f32 operands, f32 accumulate (the reference-precision path).
    F32 = 0,
    /// bf16 operands (decoded during staging), f32 accumulate.
    Bf16 = 1,
    /// FP8 e4m3 operands with ue8m0 block scales (DeepGEMM recipe).
    Fp8 = 2,
    /// NVFP4 **weight-only** operands (P0-4): the B side is e2m1 nibbles
    /// with per-16 E4M3 scales
    /// (`deepinfer_fp8::quantize_weight_nvfp4`); the A side stays f32.
    Nvfp4 = 3,
}

impl Kernels {
    /// Dense BF16 NT GEMM: `D = C + A @ B^T`. `a`: `[m, k]` bf16 bits,
    /// `b`: `[n, k]` bf16 bits, `c`: optional `[m, n]` f32 addend,
    /// `d`: `[m, n]` f32 output.
    pub fn gemm_bf16_nt(
        &self,
        a: &Buffer,
        b: &Buffer,
        c: Option<&Buffer>,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        let f = self.f("di_gemm_bf16_nt_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m),
            &KernelArgs::new()
                .ptr(a)
                .ptr(b)
                .u64(c.map(|b| b.ptr()).unwrap_or(0))
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Dense F32 NT GEMM: `D = C + A @ B^T` — the reference-precision path
    /// (scalar core, k-ascending sequential f32 accumulation on both
    /// vendors; the association order matches the CPU `dot`).
    pub fn gemm_f32_nt(
        &self,
        a: &Buffer,
        b: &Buffer,
        c: Option<&Buffer>,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        let f = self.f("di_gemm_f32_nt_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m),
            &KernelArgs::new()
                .ptr(a)
                .ptr(b)
                .u64(c.map(|b| b.ptr()).unwrap_or(0))
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Dense FP8 block-scaled NT GEMM (activations 1x128 + weights 128x128,
    /// ue8m0 scales). Requires `k % 128 == 0` and `a_sf`/`b_sf` layouts per
    /// the DeepGEMM contract (see kernels/gemm.cu header).
    pub fn gemm_fp8_nt(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        ensure!(
            k % 128 == 0,
            InvalidArgument,
            "fp8 gemm requires k % 128 == 0"
        );
        let f = self.f("di_gemm_fp8_nt_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m),
            &KernelArgs::new()
                .ptr(a)
                .ptr(a_sf)
                .ptr(b)
                .ptr(b_sf)
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Dense FP8 block-scaled NT GEMM on the **5th-generation tensor cores**
    /// (`tcgen05.mma.kind::mxf8f6f4` + TMA + Tensor Memory), for CUDA
    /// devices with compute capability >= 10.0 (`sm_100a` / `sm_103a`).
    ///
    /// Identical numerics contract to [`Kernels::gemm_fp8_nt`]: the UE8M0
    /// scales are applied inside the MMA (block-scaled kind), so the result
    /// matches the portable kernel up to accumulation order (golden tests
    /// compare both against the CPU reference with tolerances). Tensor maps
    /// are cached per `(a_ptr, b_ptr, m, n, k)` — call sites with stable
    /// workspace buffers (the DeviceModel) hit the cache every step.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the module is unavailable (non-Blackwell
    /// or non-CUDA device) or shapes violate the fp8 contract;
    /// [`Error::Internal`] on driver/JIT failures.
    pub fn gemm_fp8_nt_sm100(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            self.tcgen05_available(),
            InvalidArgument,
            "tcgen05 GEMM unavailable (needs CUDA cc >= 10.0)"
        );
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        ensure!(
            k % 128 == 0,
            InvalidArgument,
            "fp8 gemm requires k % 128 == 0"
        );
        let f = self.f("di_gemm_fp8_nt_sm100a_kernel")?;
        // Raise the dynamic-smem ceiling once per function handle.
        {
            let mut set = self
                .sm100_smem_set
                .lock()
                .expect("sm100 smem flag poisoned");
            if !*set {
                f.set_max_dynamic_smem(self.device(), SM100_SMEM_BYTES)?;
                *set = true;
            }
        }
        // Tensor maps (cached; the workspace buffers are stable per site).
        let key = (a.ptr(), b.ptr(), m, n, k, 0usize, 0u8);
        let maps = {
            let mut cache = self.tm_cache.lock().expect("tensor-map cache poisoned");
            if !cache.contains_key(&key) {
                if cache.len() >= SM100_TM_CACHE_CAP {
                    cache.clear(); // bounded; stable working sets never hit this
                }
                let ta = self.device().encode_tensor_map_2d(
                    a,
                    TmDType::U8,
                    k,
                    m,
                    128, // inner box = one 128 B swizzle atom (BLOCK_K)
                    SM100_BM,
                    TmSw::Sw128,
                )?;
                let tb = self.device().encode_tensor_map_2d(
                    b,
                    TmDType::U8,
                    k,
                    n,
                    128,
                    SM100_BN,
                    TmSw::Sw128,
                )?;
                cache.insert(key, (ta, tb));
            }
            *cache.get(&key).expect("just inserted")
        };
        let grid = (
            (n as u64).div_ceil(SM100_BN as u64) as u32,
            (m as u64).div_ceil(SM100_BM as u64) as u32,
            1,
        );
        f.launch(
            self.device(),
            Launch {
                grid,
                block: (256, 1, 1),
                shared: SM100_SMEM_BYTES,
            },
            &KernelArgs::new()
                .tensor_map(&maps.0)
                .tensor_map(&maps.1)
                .ptr(a_sf)
                .ptr(b_sf)
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Dense NVFP4 NT GEMM on the **5th-generation tensor cores**
    /// (`tcgen05.mma.kind::mxf4nvf4.scale_vec::4X` + TMA + Tensor
    /// Memory), for CUDA devices with compute capability >= 10.0
    /// (`sm_100a` / `sm_103a`) — the P0-4 follow-up: both operands in
    /// e2m1 with per-16 E4M3 scales (the full NVFP4 recipe, ~2x the
    /// fp8 tensor-core rate at half the operand bytes).
    ///
    /// Numerics contract: the A side is the
    /// [`crate::elementwise::Kernels::quant_nvfp4_act`] output, the B
    /// side is `deepinfer_fp8::quantize_weight_nvfp4`'s payload; the
    /// result matches the portable weight-only kernel up to
    /// accumulation order AND the activation's 4-bit rounding
    /// (tolerance goldens, the tcgen05-vs-portable class). Requires
    /// `k % 256 == 0` (one 256-element k-block per stage); other
    /// shapes keep [`Kernels::gemm_nvfp4_nt`].
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the module is unavailable
    /// (non-Blackwell or non-CUDA device) or shapes violate the
    /// contract; [`Error::Internal`] on driver/JIT failures.
    pub fn gemm_nvfp4_nt_sm100(
        &self,
        a_q: &Buffer,
        a_sf: &Buffer,
        b_q: &Buffer,
        b_sf: &Buffer,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            self.tcgen05_available(),
            InvalidArgument,
            "tcgen05 NVFP4 GEMM unavailable (needs CUDA cc >= 10.0)"
        );
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        ensure!(
            k % 256 == 0,
            InvalidArgument,
            "nvfp4 tcgen05 gemm requires k % 256 == 0 (got {k})"
        );
        let f = self.f("di_gemm_nvfp4_nt_sm100a_kernel")?;
        {
            let mut set = self
                .sm100_nvfp4_smem_set
                .lock()
                .expect("sm100 nvfp4 smem flag poisoned");
            if !*set {
                f.set_max_dynamic_smem(self.device(), NVF4_SMEM_BYTES)?;
                *set = true;
            }
        }
        // Packed-operand tensor maps: the inner extent is k/2 BYTES
        // (two e2m1 nibbles each); the 128 B swizzle atoms and box
        // shapes are the fp8 path's.
        let key = (a_q.ptr(), b_q.ptr(), m, n, k, 0usize, 1u8);
        let maps = {
            let mut cache = self.tm_cache.lock().expect("tensor-map cache poisoned");
            if !cache.contains_key(&key) {
                if cache.len() >= SM100_TM_CACHE_CAP {
                    cache.clear();
                }
                let ta = self.device().encode_tensor_map_2d(
                    a_q,
                    TmDType::U8,
                    k / 2,
                    m,
                    128,
                    SM100_BM,
                    TmSw::Sw128,
                )?;
                let tb = self.device().encode_tensor_map_2d(
                    b_q,
                    TmDType::U8,
                    k / 2,
                    n,
                    128,
                    SM100_BN,
                    TmSw::Sw128,
                )?;
                cache.insert(key, (ta, tb));
            }
            *cache.get(&key).expect("just inserted")
        };
        let grid = (
            (n as u64).div_ceil(SM100_BN as u64) as u32,
            (m as u64).div_ceil(SM100_BM as u64) as u32,
            1,
        );
        f.launch(
            self.device(),
            Launch {
                grid,
                block: (256, 1, 1),
                shared: NVF4_SMEM_BYTES,
            },
            &KernelArgs::new()
                .tensor_map(&maps.0)
                .tensor_map(&maps.1)
                .ptr(a_sf)
                .ptr(b_sf)
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Dense FP8 block-scaled NT GEMM on the **AMD matrix cores**
    /// (`v_mfma_f32_32x32x16_fp8_fp8`, CDNA3+). Same numerics contract as
    /// [`Kernels::gemm_fp8_nt`]; fragment mappings transcribed from AMD's
    /// matrix-core documentation. Opt-in behind `DEEPINFER_AMD_MFMA=1`
    /// until the first on-hardware golden validation
    /// (`golden_run --record/--verify`); the scalar path stays the default.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the flag is unset, on a non-HIP
    /// backend, or on shape violations; [`Error::Internal`] on launch
    /// failures.
    pub fn gemm_fp8_nt_mfma(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            std::env::var("DEEPINFER_AMD_MFMA").ok().as_deref() == Some("1"),
            InvalidArgument,
            "the AMD MFMA path is opt-in (set DEEPINFER_AMD_MFMA=1 after \
             golden-validating it on this Instinct)"
        );
        ensure!(
            self.device().backend() == deepinfer_gpu::Backend::Hip,
            InvalidArgument,
            "the MFMA path is AMD-only"
        );
        ensure!(
            m > 0 && n > 0 && k > 0,
            InvalidArgument,
            "gemm needs m/n/k > 0"
        );
        ensure!(
            k % 128 == 0,
            InvalidArgument,
            "fp8 gemm requires k % 128 == 0"
        );
        let f = self.f("di_gemm_fp8_nt_mfma_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m),
            &KernelArgs::new()
                .ptr(a)
                .ptr(a_sf)
                .ptr(b)
                .ptr(b_sf)
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// Grouped-contiguous FP8 GEMM (MoE prefill; DeepGEMM
    /// `m_grouped_gemm_nt_contiguous` semantics). `m_offsets`: `[g+1]` i32
    /// cumulative segment starts (each segment a multiple of 128);
    /// `b`: `[g, n, k]`; `b_sf`: `[g, ceil(n/128), k/128]`; `d`:
    /// `[m_total, n]` f32.
    pub fn gemm_fp8_grouped_nt(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        m_offsets: &Buffer,
        d: &Buffer,
        m_total: usize,
        n: usize,
        k: usize,
        g: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            g > 0 && n > 0 && k > 0 && k % 128 == 0,
            InvalidArgument,
            "grouped gemm bad shape"
        );
        ensure!(
            m_total % 128 == 0,
            InvalidArgument,
            "m_total must be 128-aligned"
        );
        let f = self.f("di_gemm_fp8_grouped_nt_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m_total.max(1)),
            &KernelArgs::new()
                .ptr(a)
                .ptr(a_sf)
                .ptr(b)
                .ptr(b_sf)
                .ptr(m_offsets)
                .ptr(d)
                .i32(m_total as i32)
                .i32(n as i32)
                .i32(k as i32)
                .i32(g as i32),
            stream,
        )
    }

    /// **Bound-launched grouped-contiguous NT GEMM** (BF16/F32) — the
    /// graph-safe prefill-MoE path for unquantized checkpoints. Same
    /// segment contract as [`Kernels::gemm_fp8_grouped_nt`] (device
    /// `m_offsets`, cumulative 128-aligned segments) but the grid
    /// covers `m_bound` — a capture-time constant — and every CTA exits
    /// at or past its segment end, so replays never read the actual
    /// per-expert counts on the host.
    ///
    /// `a`: `[m_bound, k]`; `b`: `[g, n, k]`; `m_offsets`: `[g + 1]`
    /// i32 (device); `d`: `[m_bound, n]` f32. `dtype` picks bf16 (`1`)
    /// or f32 (`0`) operands.
    pub fn gemm_grouped_nt_bound(
        &self,
        a: &Buffer,
        b: &Buffer,
        b_sf: Option<&Buffer>,
        m_offsets: &Buffer,
        d: &Buffer,
        m_bound: usize,
        n: usize,
        k: usize,
        g: usize,
        dtype: GemmDType,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            g > 0 && n > 0 && k > 0 && m_bound > 0,
            InvalidArgument,
            "bound grouped gemm bad shape"
        );
        let dtype_id = match dtype {
            GemmDType::F32 => 0,
            GemmDType::Bf16 => 1,
            GemmDType::Fp8 => {
                return Err(Error::invalid(
                    "gemm_grouped_nt_bound: fp8 uses gemm_fp8_grouped_nt",
                ))
            }
            GemmDType::Nvfp4 => {
                ensure!(
                    k % 2 == 0,
                    InvalidArgument,
                    "nvfp4 grouped gemm needs an even K (got {k})"
                );
                3
            }
        };
        // The scale pointer is only dereferenced for nvfp4; other dtypes
        // pass the (never-read) A pointer to satisfy the ABI.
        let sf = b_sf.unwrap_or(a);
        let f = self.f("di_gemm_grouped_nt_bound_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m_bound),
            &KernelArgs::new()
                .ptr(a)
                .ptr(b)
                .ptr(sf)
                .ptr(m_offsets)
                .ptr(d)
                .i32(m_bound as i32)
                .i32(n as i32)
                .i32(k as i32)
                .i32(g as i32)
                .i32(dtype_id),
            stream,
        )
    }

    /// Dense **NVFP4 weight-only** NT GEMM: `D = C + A @ B^T` with the
    /// A side `[m, k]` f32 and the B side in the NVFP4 weight layout
    /// (`b_q`: `[n, k / 2]` e2m1 nibbles, low nibble = even `k`;
    /// `b_sf`: `[n, ceil(k / 16)]` E4M3 scales). Halves the weight
    /// traffic versus FP8; numerics golden-testable against
    /// `deepinfer_fp8::dequantize_weight_nvfp4`.
    pub fn gemm_nvfp4_nt(
        &self,
        a: &Buffer,
        b_q: &Buffer,
        b_sf: &Buffer,
        c: Option<&Buffer>,
        d: &Buffer,
        m: usize,
        n: usize,
        k: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            m > 0 && n > 0 && k > 0 && k % 2 == 0,
            InvalidArgument,
            "nvfp4 gemm needs m/n > 0 and an even k (got k={k})"
        );
        ensure!(
            b_q.len() >= n * (k / 2) && b_sf.len() >= n * k.div_ceil(16),
            InvalidArgument,
            "nvfp4 gemm: payload {} + scales {} too small for {n}x{k}",
            b_q.len(),
            b_sf.len()
        );
        let cc = c.unwrap_or(a);
        let f = self.f("di_gemm_nvfp4_nt_kernel")?;
        f.launch(
            self.device(),
            gemm_launch(n, m),
            &KernelArgs::new()
                .ptr(a)
                .ptr(b_q)
                .ptr(b_sf)
                .ptr(cc)
                .ptr(d)
                .i32(m as i32)
                .i32(n as i32)
                .i32(k as i32),
            stream,
        )
    }

    /// **Masked grouped NT GEMM** — the CUDA-graph / low-latency-EP MoE
    /// path (DeepGEMM `m_grouped_gemm_nt_masked` semantics).
    ///
    /// `a`: `[g * cap, k]` (capacity-strided groups); `a_sf`:
    /// `[g * cap, k / 128]` (fp8 only, else `None`); `b`: `[g, n, k]`;
    /// `b_sf`: `[g, ceil(n / 128), k / 128]` (fp8 only); `masked_m`:
    /// `[g]` i32 read **on device** (no host readback — capturable);
    /// `d`: `[g * cap, n]` f32. Only rows `r < min(masked_m[g], cap)` of
    /// each group are computed.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped_masked_nt(
        &self,
        a: &Buffer,
        a_sf: Option<&Buffer>,
        b: &Buffer,
        b_sf: Option<&Buffer>,
        masked_m: &Buffer,
        d: &Buffer,
        cap: usize,
        n: usize,
        k: usize,
        g: usize,
        dtype: GemmDType,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            g > 0 && n > 0 && k > 0 && cap > 0,
            InvalidArgument,
            "masked grouped gemm needs g/n/k/cap > 0"
        );
        ensure!(
            g.checked_mul(cap).is_some() && (g as u64) * (cap as u64) <= i32::MAX as u64,
            InvalidArgument,
            "g*cap overflows the i32 row space"
        );
        if dtype == GemmDType::Fp8 {
            ensure!(
                k % 128 == 0,
                InvalidArgument,
                "fp8 gemm requires k % 128 == 0"
            );
            ensure!(
                a_sf.is_some() && b_sf.is_some(),
                InvalidArgument,
                "fp8 needs scale buffers"
            );
        }
        if dtype == GemmDType::Nvfp4 {
            ensure!(
                k % 2 == 0,
                InvalidArgument,
                "nvfp4 gemm requires an even k (got {k})"
            );
            ensure!(
                b_sf.is_some(),
                InvalidArgument,
                "nvfp4 needs the weight-scale buffer"
            );
        }
        let m_tiles = cap.div_ceil(BM);
        let grid_y = g
            .checked_mul(m_tiles)
            .filter(|&v| v <= u32::MAX as usize)
            .ok_or_else(|| {
                deepinfer_core::Error::CapacityExceeded("masked gemm grid.y overflows".into())
            })?;
        let f = self.f("di_gemm_grouped_masked_nt_kernel")?;
        f.launch(
            self.device(),
            Launch {
                grid: (n.div_ceil(BN) as u32, grid_y as u32, 1),
                block: (256, 1, 1),
                shared: 0,
            },
            &KernelArgs::new()
                .ptr(a)
                .u64(a_sf.map(|s| s.ptr()).unwrap_or(0))
                .ptr(b)
                .u64(b_sf.map(|s| s.ptr()).unwrap_or(0))
                .ptr(masked_m)
                .ptr(d)
                .i32(cap as i32)
                .i32(n as i32)
                .i32(k as i32)
                .i32(g as i32)
                .i32(dtype as i32),
            stream,
        )
    }
    /// **Grouped-contiguous FP8 GEMM on the tcgen05 tensor cores** —
    /// [`Kernels::gemm_fp8_grouped_nt`] semantics (the MoE prefill hot
    /// path, DeepGEMM `m_grouped_gemm_nt_contiguous`): the per-expert B
    /// tiles ride one rank-3 TMA descriptor (`[g, n, k]`, expert-major),
    /// the scale factors are read per expert, and every CTA derives its
    /// expert from the 128-aligned `m_offsets` segments. Same tile shape,
    /// numerics contract (tolerance vs the portable grouped kernel) and
    /// determinism guarantees as [`Kernels::gemm_fp8_nt_sm100`].
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the module is unavailable
    /// (non-Blackwell or non-CUDA device) or shapes violate the grouped
    /// fp8 contract; [`Error::Internal`] on driver/JIT failures.
    pub fn gemm_fp8_grouped_nt_sm100(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        m_offsets: &Buffer,
        d: &Buffer,
        m_total: usize,
        n: usize,
        k: usize,
        g: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            self.tcgen05_available(),
            InvalidArgument,
            "tcgen05 grouped GEMM unavailable (needs CUDA cc >= 10.0)"
        );
        ensure!(
            g > 0 && n > 0 && k > 0 && k % 128 == 0,
            InvalidArgument,
            "grouped gemm bad shape"
        );
        ensure!(
            m_total % 128 == 0,
            InvalidArgument,
            "m_total must be 128-aligned (got {m_total})"
        );
        let f = self.f("di_gemm_fp8_grouped_nt_sm100a_kernel")?;
        {
            let mut set = self
                .sm100_grouped_smem_set
                .lock()
                .expect("sm100 grouped smem flag poisoned");
            if !*set {
                f.set_max_dynamic_smem(self.device(), SM100_SMEM_BYTES)?;
                *set = true;
            }
        }
        // A: the same 2D map as dense over [m_total, k]; B: rank-3 over
        // [g, n, k] (expert-major, box depth 1).
        let key = (a.ptr(), b.ptr(), m_total, n, k, g, 1u8);
        let maps = {
            let mut cache = self.tm_cache.lock().expect("tensor-map cache poisoned");
            if !cache.contains_key(&key) {
                if cache.len() >= SM100_TM_CACHE_CAP {
                    cache.clear();
                }
                let ta = self.device().encode_tensor_map_2d(
                    a,
                    TmDType::U8,
                    k,
                    m_total,
                    128,
                    SM100_BM,
                    TmSw::Sw128,
                )?;
                let tb = self.device().encode_tensor_map_3d(
                    b,
                    TmDType::U8,
                    k,
                    n,
                    g,
                    128,
                    SM100_BN,
                    TmSw::Sw128,
                )?;
                cache.insert(key, (ta, tb));
            }
            *cache.get(&key).expect("just inserted")
        };
        let grid = (
            (n as u64).div_ceil(SM100_BN as u64) as u32,
            (m_total as u64).div_ceil(SM100_BM as u64) as u32,
            1,
        );
        f.launch(
            self.device(),
            Launch {
                grid,
                block: (256, 1, 1),
                shared: SM100_SMEM_BYTES,
            },
            &KernelArgs::new()
                .tensor_map(&maps.0)
                .tensor_map(&maps.1)
                .ptr(a_sf)
                .ptr(b_sf)
                .ptr(m_offsets)
                .ptr(d)
                .i32(m_total as i32)
                .i32(n as i32)
                .i32(k as i32)
                .i32(g as i32),
            stream,
        )
    }

    /// **Grouped-masked FP8 GEMM on the tcgen05 tensor cores** —
    /// [`Kernels::gemm_grouped_masked_nt`] semantics at `GemmDType::Fp8`
    /// (the MoE decode hot path): grid `(ceil(N/BN), cap/BM, G)` with
    /// the expert on `blockIdx.z`, the A side a 2D map over `[g * cap,
    /// k]` at the expert's row base, `masked_m` read **on device** at
    /// epilogue time (graph replay picks up the current counts — no host
    /// readback), and only rows `r < min(masked_m[g], cap)` written.
    /// Requires `cap % 128 == 0` (the tile-pure expert contract); other
    /// capacities keep the portable masked kernel.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the module is unavailable, or on
    /// shape violations; [`Error::Internal`] on driver/JIT failures.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_grouped_masked_nt_sm100(
        &self,
        a: &Buffer,
        a_sf: &Buffer,
        b: &Buffer,
        b_sf: &Buffer,
        masked_m: &Buffer,
        d: &Buffer,
        cap: usize,
        n: usize,
        k: usize,
        g: usize,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            self.tcgen05_available(),
            InvalidArgument,
            "tcgen05 grouped GEMM unavailable (needs CUDA cc >= 10.0)"
        );
        ensure!(
            g > 0 && n > 0 && k > 0 && k % 128 == 0 && cap > 0,
            InvalidArgument,
            "masked grouped gemm bad shape"
        );
        ensure!(
            cap % 128 == 0,
            InvalidArgument,
            "the tcgen05 masked path needs cap % 128 == 0 (got {cap}); keep the portable kernel"
        );
        let f = self.f("di_gemm_fp8_grouped_masked_nt_sm100a_kernel")?;
        {
            let mut set = self
                .sm100_grouped_smem_set
                .lock()
                .expect("sm100 grouped smem flag poisoned");
            if !*set {
                f.set_max_dynamic_smem(self.device(), SM100_SMEM_BYTES)?;
                *set = true;
            }
        }
        let rows = g * cap;
        let key = (a.ptr(), b.ptr(), rows, n, k, g, 2u8);
        let maps = {
            let mut cache = self.tm_cache.lock().expect("tensor-map cache poisoned");
            if !cache.contains_key(&key) {
                if cache.len() >= SM100_TM_CACHE_CAP {
                    cache.clear();
                }
                let ta = self.device().encode_tensor_map_2d(
                    a,
                    TmDType::U8,
                    k,
                    rows,
                    128,
                    SM100_BM,
                    TmSw::Sw128,
                )?;
                let tb = self.device().encode_tensor_map_3d(
                    b,
                    TmDType::U8,
                    k,
                    n,
                    g,
                    128,
                    SM100_BN,
                    TmSw::Sw128,
                )?;
                cache.insert(key, (ta, tb));
            }
            *cache.get(&key).expect("just inserted")
        };
        let grid = (
            (n as u64).div_ceil(SM100_BN as u64) as u32,
            (cap / SM100_BM) as u32,
            g as u32,
        );
        f.launch(
            self.device(),
            Launch {
                grid,
                block: (256, 1, 1),
                shared: SM100_SMEM_BYTES,
            },
            &KernelArgs::new()
                .tensor_map(&maps.0)
                .tensor_map(&maps.1)
                .ptr(a_sf)
                .ptr(b_sf)
                .ptr(masked_m)
                .ptr(d)
                .i32(cap as i32)
                .i32(n as i32)
                .i32(k as i32)
                .i32(g as i32),
            stream,
        )
    }
}

fn gemm_launch(n: usize, m: usize) -> Launch {
    Launch {
        grid: (ceil_div(n, BN) as u32, ceil_div(m, BM) as u32, 1),
        block: (256, 1, 1),
        shared: 0,
    }
}

pub(crate) fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}
