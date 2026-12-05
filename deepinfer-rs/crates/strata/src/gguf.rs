//! The GGUF v3 container reader: header, metadata KV (every value
//! type incl. arrays), tensor directory, data-section layout and
//! split shards — the port of Strata's own reader contract
//! (`engine/include/strata/artifact/gguf_reader.hpp`, the
//! header-only reader generated from `src/artifact/gguf_reader.cpp`):
//!
//! * **v3 only** (`GGUF` magic, version 3 — `this reader handles
//!   v3`), default alignment 32 overridable by `general.alignment`;
//! * **multi-shard aware**: a split model carries the metadata
//!   (`general.architecture` and the family keys) in its **first
//!   shard only**; later shards declare `split.no` / `split.count` /
//!   `split.tensors.count`. Shard naming is llama.cpp's
//!   `<name>-NNNNN-of-MMMMM.gguf`, and a **missing shard is an
//!   error that names it** (`gguf_split.hpp`'s contract — never a
//!   silently truncated model);
//! * **the architecture guard**: `general.architecture` maps to the
//!   model families the engine knows ([`ModelFamily`]) — a family
//!   the reader recognises but the engine does not run gets the
//!   engine's own refusal, not a mis-run;
//! * **bounded, constant-memory**: metadata and the tensor directory
//!   are read through seek + fixed-size reads (the mirror of
//!   `strata-gguf-preflight`, the Terminal's bounded Rust reader);
//!   tensor *data* is never loaded — spans are computed
//!   ([`GgufFile::tensor_span`]) via the quant registry's row math.
//!
//! The reader has no ggml dependency (Strata's own rule for it) and
//! no unsafe code (ours).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use deepinfer_core::{ensure, Error, Result};

use crate::quant::GgmlType;

/// The GGUF magic, little-endian "GGUF".
pub const GGUF_MAGIC: u32 = 0x4655_4747;

/// The only GGUF version this reader handles (the engine's rule).
pub const GGUF_VERSION: u32 = 3;

/// Default section alignment.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Metadata value-type ids of GGUF v3 (`gguf_metadata_value_type`).
mod value_type {
    pub const U8: u32 = 0;
    pub const I8: u32 = 1;
    pub const U16: u32 = 2;
    pub const I16: u32 = 3;
    pub const U32: u32 = 4;
    pub const I32: u32 = 5;
    pub const F32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const U64: u32 = 10;
    pub const I64: u32 = 11;
    pub const F64: u32 = 12;
}

/// Hard sanity caps (a bounded reader refuses absurd counts before
/// it allocates; the preflight reader's rule).
pub const MAX_KV_PAIRS: u64 = 65_536;
/// Cap on the tensor directory.
pub const MAX_TENSORS: u64 = 131_072;
/// Cap on one metadata string.
pub const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// The maximum dimensionality of a tensor (`ne[0..4]`).
pub const MAX_DIMS: u32 = 4;

/// One metadata value (GGUF v3 types).
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    /// `u8`
    U8(u8),
    /// `i8`
    I8(i8),
    /// `u16`
    U16(u16),
    /// `i16`
    I16(i16),
    /// `u32`
    U32(u32),
    /// `i32`
    I32(i32),
    /// `f32`
    F32(f32),
    /// `bool`
    Bool(bool),
    /// UTF-8 string
    Str(String),
    /// Homogeneous array
    Arr(Vec<MetaValue>),
    /// `u64`
    U64(u64),
    /// `i64`
    I64(i64),
    /// `f64`
    F64(f64),
}

impl MetaValue {
    /// The value as a `&str` (`Str` only).
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The value as an integer (`U8`..`U64` widened).
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(u64::from(v)),
            MetaValue::I8(v) => Some(u64::try_from(v).ok()?),
            MetaValue::U16(v) => Some(u64::from(v)),
            MetaValue::I16(v) => Some(u64::try_from(v).ok()?),
            MetaValue::U32(v) => Some(u64::from(v)),
            MetaValue::I32(v) => Some(u64::try_from(v).ok()?),
            MetaValue::U64(v) => Some(v),
            MetaValue::I64(v) => Some(u64::try_from(v).ok()?),
            _ => None,
        }
    }
}

/// One tensor-directory entry: name, shape (row-major, `ne[0]` the
/// row length), type and data offset **relative to the data
/// section** (each tensor's data is aligned to the file alignment).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// The tensor name (ggml naming: `blk.<i>.attn_q.weight`, …).
    pub name: String,
    /// Dimensions (1..=4).
    pub n_dims: u32,
    /// Shape, row-major (index 0 = row length).
    pub dims: [u64; MAX_DIMS as usize],
    /// The quant type id (see [`TensorInfo::ty`]).
    pub ty: GgmlType,
    /// Data offset relative to the data section start.
    pub offset: u64,
}

impl TensorInfo {
    /// Total values (`dims` product).
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.dims[..self.n_dims as usize]
            .iter()
            .copied()
            .product::<u64>()
    }

    /// The tensor's byte size in the file (the quant registry's row
    /// math: `row_bytes(ne[0]) × ne[1] × …`).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when the row length is not a
    /// block multiple (a corrupt directory entry).
    pub fn nbytes(&self) -> Result<u64> {
        let row = self.ty.row_bytes(self.dims[0])?;
        Ok(self.dims[1..self.n_dims as usize]
            .iter()
            .copied()
            .product::<u64>()
            .saturating_mul(row))
    }
}

/// The split-model keys of a later shard (`split.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitInfo {
    /// This shard's 1-based number (`split.no`).
    pub no: u64,
    /// The total shard count (`split.count`).
    pub count: u64,
    /// How many tensors this shard carries (`split.tensors.count`).
    pub tensors: u64,
}

/// A parsed GGUF v3 file: metadata only (tensor data spans are
/// computed on demand).
#[derive(Debug)]
pub struct GgufFile {
    /// The file this was parsed from.
    pub path: PathBuf,
    /// The file's total length.
    pub file_len: u64,
    /// GGUF version (3).
    pub version: u32,
    /// Section alignment (default 32, `general.alignment` may raise).
    pub alignment: u64,
    /// Metadata key/value pairs, in file order.
    pub kv: Vec<(String, MetaValue)>,
    /// The tensor directory, in file order.
    pub tensors: Vec<TensorInfo>,
    /// The absolute offset the data section starts at.
    pub data_start: u64,
}

impl GgufFile {
    /// Opens and parses `path` (metadata + tensor directory; no
    /// tensor data is read).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on any malformed container — bad
    /// magic, wrong version, absurd counts, truncated sections,
    /// unknown type ids, misaligned data — each named.
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile> {
        let path = path.as_ref();
        let mut f =
            File::open(path).map_err(|e| Error::Io(format!("open {}: {e}", path.display())))?;
        let file_len = f
            .metadata()
            .map_err(|e| Error::Io(format!("stat {}: {e}", path.display())))?
            .len();
        let mut r = BoundedReader::new(&mut f);
        let magic = r.u32()?;
        ensure!(
            magic == GGUF_MAGIC,
            InvalidArgument,
            "{} is not a GGUF file (bad magic {magic:#x})",
            path.display()
        );
        let version = r.u32()?;
        ensure!(
            version == GGUF_VERSION,
            InvalidArgument,
            "{} is GGUF v{version}; this reader handles v3",
            path.display()
        );
        // The v3 header: tensor count first, then the metadata count
        // (the order the spec and every reader walks them in).
        let n_tensors = r.u64()?;
        ensure!(
            n_tensors <= MAX_TENSORS,
            InvalidArgument,
            "{} declares {n_tensors} tensors (cap {MAX_TENSORS})",
            path.display()
        );
        let n_kv = r.u64()?;
        ensure!(
            n_kv <= MAX_KV_PAIRS,
            InvalidArgument,
            "{} declares {n_kv} metadata pairs (cap {MAX_KV_PAIRS})",
            path.display()
        );

        let mut kv = Vec::new();
        for _ in 0..n_kv {
            let key = r.string(MAX_STRING_BYTES)?;
            let value = read_value(&mut r, 0)?;
            kv.push((key, value));
        }

        let mut tensors = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..n_tensors {
            let name = r.string(MAX_STRING_BYTES)?;
            // GGUF has no index to arbitrate between two tensors of
            // one name: find() is first-match, so a duplicate would
            // silently win by position — refuse the file, naming it.
            ensure!(
                seen.insert(name.clone()),
                InvalidArgument,
                "GGUF: duplicate tensor name {name:?}"
            );
            let n_dims = r.u32()?;
            ensure!(
                (1..=MAX_DIMS).contains(&n_dims),
                InvalidArgument,
                "tensor {name:?} has {n_dims} dimensions (1..={MAX_DIMS})"
            );
            let mut dims = [1u64; MAX_DIMS as usize];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = r.u64()?;
                ensure!(
                    *d > 0,
                    InvalidArgument,
                    "tensor {name:?} has a zero dimension"
                );
            }
            let ty_id = r.u32()?;
            let ty = GgmlType::from_id(ty_id).ok_or_else(|| {
                Error::invalid(format!("tensor {name:?} has unknown type id {ty_id}"))
            })?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                ty,
                offset,
            });
        }

        // The data section starts where the tensor directory ends,
        // aligned; every tensor's data offset is relative to it.
        let mut alignment = DEFAULT_ALIGNMENT;
        if let Some((_, a)) = kv.iter().find(|(k, _)| k == "general.alignment") {
            if let Some(a) = a.as_u64() {
                ensure!(
                    a.is_power_of_two() && a > 0,
                    InvalidArgument,
                    "general.alignment {a} is not a power of two"
                );
                alignment = a;
            }
        }
        let dir_end = r.pos;
        let mut data_start = align_up(dir_end, alignment);
        if data_start > file_len {
            // A file with tensors needs its data section. One without
            // (a split model's metadata-only first shard) may end at
            // its header, before the aligned start — clamp it.
            ensure!(
                n_tensors == 0,
                InvalidArgument,
                "{}: data section starts past EOF",
                path.display()
            );
            data_start = file_len;
        }
        for t in &tensors {
            let nb = t.nbytes()?;
            let end = t
                .offset
                .checked_add(nb)
                .ok_or_else(|| Error::invalid(format!("tensor {:?} size overflows", t.name)))?;
            ensure!(
                data_start + end <= file_len,
                InvalidArgument,
                "tensor {:?} ends past the end of the file (truncated file?)",
                t.name
            );
        }

        Ok(GgufFile {
            path: path.to_path_buf(),
            file_len,
            version,
            alignment,
            kv,
            tensors,
            data_start,
        })
    }

    /// A metadata value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// `general.architecture`, the family guard's input.
    #[must_use]
    pub fn arch(&self) -> Option<&str> {
        self.get("general.architecture").and_then(MetaValue::as_str)
    }

    /// The model family the architecture names.
    #[must_use]
    pub fn family(&self) -> ModelFamily {
        ModelFamily::from_arch(self.arch().unwrap_or_default())
    }

    /// The `split.*` keys of a later shard (`None` when this is not
    /// a split shard or the keys are absent).
    #[must_use]
    pub fn split(&self) -> Option<SplitInfo> {
        Some(SplitInfo {
            no: self.get("split.no")?.as_u64()?,
            count: self.get("split.count")?.as_u64()?,
            tensors: self.get("split.tensors.count")?.as_u64()?,
        })
    }

    /// One tensor's absolute byte span in the file.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on unknown tensor or bad row math.
    pub fn tensor_span(&self, name: &str) -> Result<(u64, u64)> {
        let t = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::invalid(format!("no tensor {name:?} in the directory")))?;
        let start = self.data_start + t.offset;
        Ok((start, t.nbytes()?))
    }

    /// Reads one small tensor's bytes (bounded: the tensor must fit
    /// `max` bytes — a weights tensor of a real model never does;
    /// this is for fixtures and small tables).
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] on unknown tensor, bad row math or
    /// a size above the cap; [`Error::Io`] on read failure.
    pub fn read_tensor(&self, name: &str, max: u64) -> Result<Vec<u8>> {
        let (start, n) = self.tensor_span(name)?;
        ensure!(
            n <= max,
            InvalidArgument,
            "tensor {name:?} is {n} bytes (cap {max})"
        );
        let mut buf = vec![0u8; n as usize];
        let mut f = File::open(&self.path)
            .map_err(|e| Error::Io(format!("open {}: {e}", self.path.display())))?;
        f.seek(SeekFrom::Start(start))
            .map_err(|e| Error::Io(format!("seek: {e}")))?;
        f.read_exact(&mut buf)
            .map_err(|e| Error::Io(format!("read tensor {name:?}: {e}")))?;
        Ok(buf)
    }
}

/// The shards of one split model, in split order (the metadata
/// shard, `00001`, first) — `gguf_split_paths`, ported: given any
/// shard's path, all shard paths; a file without the
/// `-NNNNN-of-MMMMM.gguf` suffix is a model of one shard; a missing
/// shard is an error that names it.
///
/// # Errors
/// [`Error::InvalidArgument`] naming the missing shard.
pub fn shard_paths(any: &Path) -> Result<Vec<PathBuf>> {
    let name = any
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::invalid(format!("{} is not a shard path", any.display())))?;
    let Some(at) = name.rfind("-of-") else {
        return Ok(vec![any.to_path_buf()]);
    };
    // "...-NNNNN-of-MMMMM.gguf": five digits before the tag, five
    // after it, then the extension — anything else is not a shard.
    if at < 6
        || name.as_bytes()[at - 6] != b'-'
        || name.len() != at + 4 + 5 + 5
        || !name[at + 9..].starts_with(".gguf")
    {
        return Ok(vec![any.to_path_buf()]);
    }
    let digits = |s: &str| -> Option<u64> {
        if s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()) {
            s.parse().ok()
        } else {
            None
        }
    };
    let (Some(no), Some(n)) = (digits(&name[at - 5..at]), digits(&name[at + 4..at + 9])) else {
        return Ok(vec![any.to_path_buf()]);
    };
    if !(1..=n).contains(&no) {
        return Ok(vec![any.to_path_buf()]);
    }
    let stem = &name[..at - 6];
    let mut out = Vec::new();
    for i in 1..=n {
        let shard_name = format!("{stem}-{:05}-of-{:05}.gguf", i, n);
        let p = any.with_file_name(&shard_name);
        if !p.is_file() {
            return Err(Error::invalid(format!(
                "missing model shard {} (shard {i} of {n}; is the download complete?)",
                p.display()
            )));
        }
        out.push(p);
    }
    Ok(out)
}

/// The model families Strata's reader guards on
/// (`model_family.hpp`): the GGUF architectures, their titles and
/// the recognises-but-does-not-run refusals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// Qwen3.8-Flash-Next and its fine-tunes / pruned variants
    /// (Swift 1.5, the Coder) — `qwen4exp`.
    Qwen4Exp,
    /// Qwen3.6-35B-A3B (Unsloth's MTP GGUFs) — `qwen35moe`.
    Qwen35Moe,
    /// Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool
    /// + 4-Module Engram + 5L DFly2) — `hy_v4_flash`.
    Hy4Flash,
    /// Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24→48
    /// Looped MoE + SITU + AttnRes + ShortConv + DSpark) —
    /// `inkling2*`.
    Inkling2Loop,
    /// inclusionAI Ling-3.2-Air 100B-A6B (35 KDA + 7 absorbed MLA,
    /// 40 × 512-expert ALF-LB MoE with FWHT-128 slabs, `.strata`
    /// v1.1) — `bailing_moe_v3*` / `ling_3_2_air`.
    Ling32Air,
    /// An architecture string the engine does not know.
    Unknown,
}

impl ModelFamily {
    /// The `general.architecture` string → family (the engine's
    /// mapping, alias for alias).
    #[must_use]
    pub fn from_arch(arch: &str) -> ModelFamily {
        match arch {
            "qwen4exp" => ModelFamily::Qwen4Exp,
            "qwen35moe" => ModelFamily::Qwen35Moe,
            "hy_v4_flash" => ModelFamily::Hy4Flash,
            "inkling2" | "inkling2_loop" | "inkling2_loop_text" => ModelFamily::Inkling2Loop,
            "bailing_moe_v3" | "bailing_moe_v3_vl" | "bailing_moe_v3_vision" | "ling_3_2_air" => {
                ModelFamily::Ling32Air
            }
            _ => ModelFamily::Unknown,
        }
    }

    /// The canonical architecture string (also the metadata key
    /// prefix: `<arch>.block_count`).
    #[must_use]
    pub fn arch(self) -> &'static str {
        match self {
            ModelFamily::Qwen4Exp => "qwen4exp",
            ModelFamily::Qwen35Moe => "qwen35moe",
            ModelFamily::Hy4Flash => "hy_v4_flash",
            ModelFamily::Inkling2Loop => "inkling2_loop",
            ModelFamily::Ling32Air => "bailing_moe_v3",
            ModelFamily::Unknown => "",
        }
    }

    /// The model's name for messages (`model_family_title`).
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            ModelFamily::Qwen4Exp => "Qwen3.8-Flash-Next",
            ModelFamily::Qwen35Moe => "Qwen3.6-35B-A3B",
            ModelFamily::Hy4Flash => "Tencent Hy4-Flash",
            ModelFamily::Inkling2Loop => "Thinking Machines Inkling 2 Mini",
            ModelFamily::Ling32Air => "Ling-3.2-Air",
            ModelFamily::Unknown => "an unknown model",
        }
    }

    /// Whether the engine's build runs the family
    /// (`model_family_runs`).
    #[must_use]
    pub fn runs(self) -> bool {
        self == ModelFamily::Qwen4Exp
    }

    /// The refusal for a recognised family the engine does not run
    /// (empty when it runs it) — the engine's own words.
    #[must_use]
    pub fn not_supported(self) -> Option<String> {
        if self.runs() {
            return None;
        }
        match self {
            ModelFamily::Unknown => Some("this is not a model family Strata knows".to_string()),
            ModelFamily::Hy4Flash => Some(format!(
                "{} (architecture '{}') needs a build made with -DSTRATA_BUILD_HY4_FLASH=ON; \
                 this build does not run it yet. `strata --families` lists what this build runs",
                self.title(),
                self.arch()
            )),
            _ => Some(format!(
                "{} (architecture '{}') is not a model family this build runs yet",
                self.title(),
                self.arch()
            )),
        }
    }
}

/// Seek + bounded fixed-size reads (no slurping; counts and string
/// lengths are checked against caps before allocation).
struct BoundedReader<'a> {
    f: &'a mut File,
    pos: u64,
}

impl<'a> BoundedReader<'a> {
    fn new(f: &'a mut File) -> Self {
        BoundedReader { f, pos: 0 }
    }

    fn take(&mut self, n: usize, what: &str) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.f
            .read_exact(&mut buf)
            .map_err(|e| Error::Io(format!("short read on the GGUF {what}: {e}")))?;
        self.pos += n as u64;
        Ok(buf)
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4, "u32")?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8, "u64")?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self, cap: u64) -> Result<String> {
        let n = self.u64()?;
        ensure!(
            n <= cap,
            InvalidArgument,
            "a GGUF string of {n} bytes (cap {cap})"
        );
        let b = self.take(n as usize, "string")?;
        String::from_utf8(b).map_err(|e| Error::invalid(format!("a GGUF string is not UTF-8: {e}")))
    }
}

/// One metadata value (arrays bounded to `depth` < 4, element count
/// capped).
fn read_value(r: &mut BoundedReader<'_>, depth: u32) -> Result<MetaValue> {
    ensure!(depth < 4, InvalidArgument, "GGUF arrays nested past 3");
    let ty = r.u32()?;
    Ok(match ty {
        value_type::U8 => MetaValue::U8(r.take(1, "u8")?[0]),
        value_type::I8 => MetaValue::I8(r.take(1, "i8")?[0] as i8),
        value_type::U16 => {
            MetaValue::U16(u16::from_le_bytes(r.take(2, "u16")?.try_into().expect("2")))
        }
        value_type::I16 => {
            MetaValue::I16(i16::from_le_bytes(r.take(2, "i16")?.try_into().expect("2")))
        }
        value_type::U32 => MetaValue::U32(r.u32()?),
        value_type::I32 => {
            MetaValue::I32(i32::from_le_bytes(r.take(4, "i32")?.try_into().expect("4")))
        }
        value_type::F32 => {
            MetaValue::F32(f32::from_le_bytes(r.take(4, "f32")?.try_into().expect("4")))
        }
        value_type::BOOL => MetaValue::Bool(r.take(1, "bool")?[0] != 0),
        value_type::STRING => MetaValue::Str(r.string(MAX_STRING_BYTES)?),
        value_type::U64 => MetaValue::U64(r.u64()?),
        value_type::I64 => {
            MetaValue::I64(i64::from_le_bytes(r.take(8, "i64")?.try_into().expect("8")))
        }
        value_type::F64 => {
            MetaValue::F64(f64::from_le_bytes(r.take(8, "f64")?.try_into().expect("8")))
        }
        value_type::ARRAY => {
            let elem_ty = r.u32()?;
            let n = r.u64()?;
            ensure!(
                n <= MAX_KV_PAIRS,
                InvalidArgument,
                "a GGUF array of {n} elements (cap {MAX_KV_PAIRS})"
            );
            let mut items = Vec::new();
            for _ in 0..n {
                items.push(read_typed(r, elem_ty, depth + 1)?);
            }
            MetaValue::Arr(items)
        }
        other => {
            return Err(Error::invalid(format!(
                "GGUF metadata value type {other} is not one of v3's (0..=12)"
            )))
        }
    })
}

/// One array element (the element type was already read).
fn read_typed(r: &mut BoundedReader<'_>, ty: u32, depth: u32) -> Result<MetaValue> {
    if ty == value_type::ARRAY {
        return read_value(r, depth);
    }
    // Reuse read_value by matching on the already-known type: read
    // the scalar with the same arms.
    Ok(match ty {
        value_type::U8 => MetaValue::U8(r.take(1, "u8")?[0]),
        value_type::I8 => MetaValue::I8(r.take(1, "i8")?[0] as i8),
        value_type::U16 => {
            MetaValue::U16(u16::from_le_bytes(r.take(2, "u16")?.try_into().expect("2")))
        }
        value_type::I16 => {
            MetaValue::I16(i16::from_le_bytes(r.take(2, "i16")?.try_into().expect("2")))
        }
        value_type::U32 => MetaValue::U32(r.u32()?),
        value_type::I32 => {
            MetaValue::I32(i32::from_le_bytes(r.take(4, "i32")?.try_into().expect("4")))
        }
        value_type::F32 => {
            MetaValue::F32(f32::from_le_bytes(r.take(4, "f32")?.try_into().expect("4")))
        }
        value_type::BOOL => MetaValue::Bool(r.take(1, "bool")?[0] != 0),
        value_type::STRING => MetaValue::Str(r.string(MAX_STRING_BYTES)?),
        value_type::U64 => MetaValue::U64(r.u64()?),
        value_type::I64 => {
            MetaValue::I64(i64::from_le_bytes(r.take(8, "i64")?.try_into().expect("8")))
        }
        value_type::F64 => {
            MetaValue::F64(f64::from_le_bytes(r.take(8, "f64")?.try_into().expect("8")))
        }
        other => {
            return Err(Error::invalid(format!(
                "GGUF array element type {other} is not one of v3's (0..=12)"
            )))
        }
    })
}

/// `align_up` (GGUF's `GGUF_PAD`).
fn align_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}
